"""Score saved PNG masks on CPU using a frozen, identically paired manifest."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from PIL import Image

from ..physics.shot_count import ShotConfig,count_shots,shot_contract


def write_json(path,value):
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def write_csv(path,rows):
    if not rows:return
    with path.open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def load_manifest(path):
    record=json.loads(path.read_text(encoding='utf-8'))
    cohort=record['cohort_ids']
    if not cohort or len(cohort)!=len(set(cohort)):raise ValueError('Require unique nonempty cohort IDs')
    seen=set();groups={}
    for row in record['records']:
        key=row['method'],row.get('budget'),row['sample_id']
        if key in seen:raise ValueError('Duplicate mask record')
        seen.add(key)
        group=key[:2]
        groups.setdefault(group,[]).append(row['sample_id'])
        file=Path(row['mask_path'])
        if not file.is_absolute():file=path.parent/file
        if not file.is_file() or sha256(file.read_bytes()).hexdigest()!=row['input_sha256']:
            raise ValueError(f'Mask hash mismatch: {file}')
        row['resolved_mask_path']=str(file.resolve())
    if not groups or any(set(ids)!=set(cohort) for ids in groups.values()):
        raise ValueError('Every method/budget must use the exact same cohort')
    return record


def summarize(rows,cohort_count):
    groups={}
    for row in rows:groups.setdefault((row['method'],row['budget'],row['mode']),[]).append(row)
    results=[]
    for (method,budget,mode),group in groups.items():
        valid=sum(r['shot_status']=='optimal' for r in group)
        complete=len(group)==cohort_count and valid==cohort_count
        times=[r['optimization_seconds'] for r in group]
        ious=[r['printed_iou'] for r in group]
        results.append(dict(method=method,budget=budget,mode=mode,samples=len(group),optimal_samples=valid,
                            mean_shots=float(np.mean([r['shot_count'] for r in group])) if complete else None,
                            mean_iou=float(np.mean(ious)) if len(group)==cohort_count and all(v is not None for v in ious) else None,
                            mean_optimization_seconds=float(np.mean(times)) if len(group)==cohort_count and all(v is not None for v in times) else None,
                            total_shot_seconds=float(sum(r['shot_seconds'] for r in group)),
                            masks_with_selected_clear_pixels=sum(bool(r['shot_selected_clear_pixels']) for r in group)))
    return results


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--size',type=int,default=256)
    parser.add_argument('--time-limit',type=float,default=30.)
    parser.add_argument('--modes',nargs='+',choices=('paper-valid','upstream-code'),default=['paper-valid'])
    args=parser.parse_args(argv)
    if len(args.modes)!=len(set(args.modes)):parser.error('Pass each mode once')
    configs=[ShotConfig(args.size,args.time_limit,mode) for mode in args.modes]
    record=load_manifest(args.manifest.resolve())
    output=args.output.resolve()
    manifest_path=args.manifest.resolve()
    protected=[Path(r['resolved_mask_path']) for r in record['records']]
    if output==manifest_path or output in manifest_path.parents or any(
            output==p or output in p.parents or p.parent in output.parents for p in protected):
        raise ValueError('Output must be separate from source files/directories')
    if output.exists() and any(output.iterdir()):raise ValueError('Output must be fresh')
    output.mkdir(parents=True,exist_ok=True)
    write_json(output/'run_config.json',dict(manifest_sha256=sha256(args.manifest.read_bytes()).hexdigest(),
                                            contracts=[shot_contract(c) for c in configs],source=record,
                                            device='cpu',gpu_started=False))
    rows=[]
    total=len(record['records'])*len(configs)
    write_json(output/'run_status.json',dict(status='running',completed=0,total=total))
    try:
        for item in record['records']:
            path=Path(item['resolved_mask_path'])
            if sha256(path.read_bytes()).hexdigest()!=item['input_sha256']:raise ValueError('Mask changed after preflight')
            with Image.open(path) as image:
                mask=np.asarray(image)
                if image.mode!='L' or set(np.unique(mask))-{0,255}:raise ValueError('Require binary grayscale PNG, black=feature')
            for config in configs:
                result=count_shots(mask==0,config)
                row=dict(sample_id=item['sample_id'],method=item['method'],budget=item.get('budget'),
                         mode=config.mode,size=config.size,input_sha256=item['input_sha256'],
                         printed_iou=item.get('printed_iou'),optimization_seconds=item.get('optimization_seconds'),**result)
                rows.append(row)
                write_csv(output/'per_mask.csv',rows)
                write_csv(output/'summary.csv',summarize(rows,len(record['cohort_ids'])))
                write_json(output/'run_status.json',dict(status='running',completed=len(rows),total=total))
                if len(rows)==1 or len(rows)%10==0 or len(rows)==total:
                    print(f'Shot CPU {len(rows)}/{total}: {row["method"]}/{row["sample_id"]}/{config.mode} '
                          f'count={result["shot_count"]} status={result["shot_status"]}',flush=True)
        exact=all(r['shot_status']=='optimal' for r in rows)
        write_json(output/'run_status.json',dict(status='complete' if exact else 'complete_with_nonoptimal',
                                                completed=len(rows),total=total))
    except BaseException as error:
        write_json(output/'run_status.json',dict(status='interrupted' if isinstance(error,KeyboardInterrupt) else 'failed',
                                                completed=len(rows),total=total,error=str(error)))
        raise


if __name__=='__main__':main()

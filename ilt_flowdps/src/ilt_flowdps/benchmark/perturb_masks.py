"""CPU perturbation/reprint study on immutable paired-study masks."""
import argparse
from collections import defaultdict
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
import torch

from ..data.validation import sha256
from ..physics.lithography import load_optics
from ..physics.shot_count import count_shots, ShotConfig, shot_contract
from .paper_report import binary, records, Reprint
from .paper_plan import ROOT
from .report import evaluate, save_binary, write_csv, write_json
from hopkins_surrogate.checkpoint import kernel_fingerprint

def small(x,limit,connectivity):
    lab,n=ndi.label(x,ndi.generate_binary_structure(2,connectivity))
    selected=np.bincount(lab.ravel(),minlength=n+1)<limit
    selected[0]=False
    selected[np.r_[lab[0],lab[-1],lab[:,0],lab[:,-1]]]=False
    return selected[lab]

def variants(x):
    if x.ndim!=2 or min(x.shape)<64:
        raise ValueError("Require a binary grid at least 64 pixels wide")
    yield "raw",x
    for size in (100,400,1600):
        yield f"island4_{size}",x & ~small(x,size,1)
    yield "island8_400",x & ~small(x,400,2)
    holes=small(~x,400,2)
    yield "holes8_400",x | holes
    yield "area_both_400",(x & ~small(x,400,1)) | holes
    z=np.pad(x,40,mode="wrap")
    core=np.s_[40:-40,40:-40]
    inside=ndi.distance_transform_edt(z)
    outside=ndi.distance_transform_edt(~z)
    for radius in (2,5,10):
        opened=ndi.distance_transform_edt(~(inside>radius))<=radius
        closed=ndi.distance_transform_edt(outside<=radius)>radius
        both=ndi.distance_transform_edt(ndi.distance_transform_edt(~opened)<=radius)>radius
        yield f"open_{radius}",opened[core]
        yield f"close_{radius}",closed[core]
        yield f"open_close_{radius}",both[core]
    for sigma in (1,2,3,5):
        yield f"gauss_{sigma}",ndi.gaussian_filter(x.astype(float),sigma,mode="wrap")>=.5
    for radius in (1,2,3):
        yield f"erode_{radius}",inside[core]>radius
        yield f"dilate_{radius}",outside[core]<=radius

@torch.inference_mode()
def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run",type=Path,required=True)
    cli.add_argument("--output",type=Path,required=True)
    cli.add_argument("--proxy",type=Path,default=ROOT/"Hopkins_surrogate/models/k8_cnn_default.pt")
    cli.add_argument("--methods",nargs="+",default=["sft-8x3","proxy-tv60","proxy-tv100","proxy-tv150","teacher"])
    cli.add_argument("--threads",type=int,default=4)
    args=cli.parse_args()
    if args.threads<1 or len(args.methods)!=len(set(args.methods)):
        raise ValueError("Positive threads and unique methods required")
    torch.set_num_threads(args.threads)
    run=args.run.resolve()
    proof=json.loads((run/"solved.json").read_text())
    assert sha256(run/"solutions.csv")==proof["solutions_sha256"]
    assert sha256(run/"run_config.json")==proof["config_sha256"]
    plan=json.loads((run/"run_config.json").read_text())
    if plan["sources"]["nominal"]["optics"]["pixel_size_nm"]!=1:
        raise ValueError("Perturbation radii require the 1 nm simulation grid")
    if sha256(args.proxy)!=plan["proxy_checkpoint_sha256"]:
        raise ValueError("Proxy differs from the solve")
    model=load_optics(args.proxy,"cpu",allow_basis_mismatch=not plan["strict_proxy"])
    if kernel_fingerprint(model["socs"],8)!=plan["sources"]["nominal"]["basis"]:
        raise ValueError("Reprint basis differs from nominal solve")
    op=Reprint(model["proxy"])
    sols=records(run/"solutions.csv")
    ids=[s["sample_id"] for s in plan["samples"]]
    indexed={(r["sample_id"],r["method"]):r for r in sols if r["source"]=="nominal"}
    for sid in ids:
        for method in args.methods:
            row=indexed[sid,method]
            if sha256(run/"nominal"/sid/method/"mask.png")!=row["mask_sha256"]:
                raise ValueError("Saved mask changed")
        if sha256(run/f"target_{sid}.png")!=plan["saved_target_hashes"][sid]:
            raise ValueError("Target changed")
    args.output.mkdir(parents=True,exist_ok=False)
    write_json(args.output/"status.json",dict(status="running",completed=0))
    rows=[]
    try:
        config=ShotConfig()
        write_json(args.output/"manifest.json",dict(device="cpu",shot=shot_contract(config),
            methods=args.methods,ids=ids,proxy_sha256=sha256(args.proxy),basis=plan["sources"]["nominal"]["basis"],
            pixel_nm=1,connectivity=dict(foreground=4,holes=8),border_components="preserved",morphology="periodic"))
        cache={}
        for sid in ids:
            truth=binary(run/f"target_{sid}.png")
            for method in args.methods:
                orig=binary(run/"nominal"/sid/method/"mask.png")
                for name,mask in variants(orig):
                    metrics,_,printed,_=evaluate(op,torch.from_numpy(mask.astype(np.float32)),truth)
                    key=np.packbits(mask).tobytes()
                    if key not in cache:
                        cache[key]=count_shots(mask,config)
                    shots=cache[key]
                    if name=="raw":
                        base_iou,base_shots=metrics["feature_iou"],shots["shot_count"]
                    row=dict(sample_id=sid,method=method,variant=name,feature_iou=metrics["feature_iou"],
                        delta_iou_pp=100*(metrics["feature_iou"]-base_iou),**shots,
                        delta_shots=shots["shot_count"]-base_shots if shots["shot_count"] is not None and base_shots is not None else None,
                        removed_px=int((orig & ~mask).sum()),added_px=int((mask & ~orig).sum()))
                    rows.append(row)
                    dest=args.output/sid/method/name
                    dest.mkdir(parents=True)
                    save_binary(dest/"mask.png",mask)
                    save_binary(dest/"printed.png",printed)
                write_csv(args.output/"per_sample.csv",rows)
                write_json(args.output/"status.json",dict(status="running",completed=len(rows)))
        groups=defaultdict(list)
        for row in rows:groups[row["method"],row["variant"]].append(row)
        summary=[]
        for (method,name),group in groups.items():
            entry=dict(method=method,variant=name,n=len(group))
            for field in ("feature_iou","delta_iou_pp","shot_count","delta_shots","removed_px","added_px"):
                vals=[r[field] for r in group]
                entry[field]=float(np.mean(vals)) if all(v is not None for v in vals) else None
            summary.append(entry)
        write_csv(args.output/"summary.csv",summary)
        write_json(args.output/"status.json",dict(status="complete",completed=len(rows)))
    except BaseException as exc:
        write_json(args.output/"status.json",dict(status="failed",completed=len(rows),error=str(exc)))
        raise

if __name__=="__main__":
    main()

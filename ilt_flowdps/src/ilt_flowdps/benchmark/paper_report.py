"""CPU reprints, paired statistics and figures from immutable saved masks."""
from collections import defaultdict
import csv
from datetime import datetime
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from hopkins.config import OpticsConfig
from hopkins.abbe.imaging import AbbeImaging
from ..data.validation import sha256
from ..physics.geometry import GeometryEvaluator, SUMMARY_FIELDS
from ..physics.lithography import load_optics
from ..physics.shot_count import count_shots, ShotConfig
from .paper_plan import BASE, CATALOG, WEIGHTS
from .report import evaluate, mismatch_rgb, write_csv, write_json, save_binary


def records(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def binary(path):
    with Image.open(path) as image:
        x = np.asarray(image)
        if image.mode != "L" or not ((x == 0) | (x == 255)).all():
            raise ValueError(f"Invalid binary mask {path}")
        return x == 0


class Reprint:
    def __init__(self,op):
        self.op = op
        self.threshold = op.config.resist_threshold
        self.pixel_size_nm = op.config.pixel_size_nm

    def __call__(self,mask):
        return self.op(mask)


def paired(delta, settings):
    values = np.asarray(delta,dtype=float)
    rng = np.random.default_rng(settings["bootstrap_seed"])
    draws = rng.choice(values,(settings["bootstrap_repeats"],len(values))).mean(axis=1)
    lo,hi = np.quantile(draws,[.025,.975])
    return dict(n=len(values),difference=float(values.mean()),low95=float(lo),high95=float(hi),
                positive=int((values>0).sum()),negative=int((values<0).sum()))


def aggregate(rows,settings):
    groups = defaultdict(dict)
    for row in rows:
        groups[row["source"],row["method"]][row["sample_id"]] = row
    summary,changes = [],[]
    k,j = settings["flow_steps"],settings["inner_steps"]
    main = f"sft-{k}x{j}"
    for (source,method),items in groups.items():
        first = next(iter(items.values()))
        row = {key:first[key] for key in ("source","method","family","scorer","nfe","optical_gradients","tv_steps")}
        row.update(samples=len(items),optimal=sum(v["shot_status"]=="optimal" for v in items.values()))
        for field in ("feature_iou","clear_iou","contour_mean_nm","pixel_error_fraction",
                      "seconds","shot_count","upstream_shots","shot_seconds",*SUMMARY_FIELDS):
            vals = [v[field] for v in items.values() if v[field] is not None]
            row[field] = float(np.mean(vals)) if len(vals)==len(items) else None
        summary.append(row)
        ref = groups[source,main]
        if set(items)!=set(ref):
            raise ValueError("Cannot pair different samples")
        if method != main:
            for field in ("feature_iou","shot_count","seconds","contour_mean_nm",*SUMMARY_FIELDS[:4]):
                if all(ref[i][field] is not None and items[i][field] is not None for i in items):
                    changes.append(dict(source=source,left=main,right=method,metric=field,
                                        **paired([ref[i][field]-items[i][field] for i in items],settings)))
        if source!="nominal":
            baseline = groups[source,f"socs-tv{settings['transfer_tv']}"]
            row["gain_over_socs_tv"] = float(np.mean([v["feature_iou"]-baseline[i]["feature_iou"]
                                                        for i,v in items.items()]))
            original = groups["A",method]
            row["delta_from_source_A"] = float(np.mean([v["feature_iou"]-original[i]["feature_iou"]
                                                        for i,v in items.items()]))
    return summary,changes


def trajectory_tables(run, output, rows, settings):
    # Trajectory IoU is measured by the optimization operator. Only match Proxy to Proxy.
    traces = defaultdict(list)
    baseline = "proxy-tv"+str(max(settings["nominal"]["proxy_tv"]))
    tv = {}
    for row in rows:
        src,method,sid = row["source"],row["method"],row["sample_id"]
        path = run/src/sid/method/"snapshots.csv"
        if not path.exists():
            continue
        snapshots = records(path)
        if src=="nominal" and method==baseline:
            tv[sid] = snapshots
        for r in snapshots:
            traces[src,method,int(r["step"])].append((r,row["prefix_seconds"] if row["tv_steps"] else 0))
    curves = []
    for (source,method,step),group in traces.items():
        point = dict(source=source,method=method,step=step,samples=len(group),
                     seconds=np.mean([float(r["optimization_seconds"])+p for r,p in group]))
        for field in ("iou","best_iou",*SUMMARY_FIELDS):
            vals = [float(r[field]) for r,_ in group if r.get(field)]
            point[field]=np.mean(vals) if len(vals)==len(group) else None
        curves.append(point)
    write_csv(output/"mean_curves.csv",curves)
    matched,stats = [],[]
    for r in rows:
        if r["source"]!="nominal" or r["family"] in ("teacher","target","proxy","socs","trajectory"):
            continue
        usable = [v for v in tv[r["sample_id"]] if float(v["optimization_seconds"])<=r["seconds"]]
        point = usable[-1] if usable else None
        matched.append(dict(sample_id=r["sample_id"],method=r["method"],seconds=r["seconds"],
                            feature_iou=r["feature_iou"],reference=baseline,step=int(point["step"]) if point else 0,
                            reference_best=float(point["best_iou"]) if point else None,
                            delta=r["feature_iou"]-float(point["best_iou"]) if point else None,
                            capped=bool(point and point==tv[r["sample_id"]][-1])))
    for method in dict.fromkeys(r["method"] for r in matched):
        group = [r for r in matched if r["method"]==method]
        valid = [r["delta"] for r in group if r["delta"] is not None]
        stats.append(dict(method=method,total=len(group),eligible=len(valid),
                          mean_step=np.mean([r["step"] for r in group]),capped=sum(r["capped"] for r in group),
                          **(paired(valid,settings) if valid else {})))
    if matched:
        write_csv(output/"time_matched.csv",matched)
        write_csv(output/"time_matched_summary.csv",stats)
    return curves


def trace_cuts(run, solutions, settings):
    # Only use masks actually saved at these steps. Keep the parent schedule in the label.
    for row in solutions:
        if row["source"] != "nominal" or row["family"] != "proxy":
            continue
        folder = Path("nominal")/row["sample_id"]/row["method"]
        for point in records(run/folder/"snapshots.csv"):
            step = int(point["step"])
            if step not in settings["trace_cuts"] or step >= int(row["tv_steps"]):
                continue
            if not point["mask_path"] or not point["mask_sha256"]:
                raise ValueError("Requested trace cut has no saved mask")
            yield dict(row, family="trajectory", method=f"{row['method']}-at{step}",
                       seconds=point["optimization_seconds"], tv_seconds=point["optimization_seconds"],
                       tv_steps=step, optical_gradients=step, best_step="", best_sha256="",
                       mask_sha256=point["mask_sha256"], saved_path=(folder/point["mask_path"]).as_posix())


def training_summary(out,catalog):
    source = BASE/"analyses/sft-final-20261210-122951/analysis_summary.json"
    runs = json.loads(source.read_text(encoding="utf-8")) if source.exists() else {}
    curves = []
    for mode in ("final","late-tv"):
        if mode in runs:
            for row in runs[mode]["validation"]:
                curves.append(dict(group="historical-15x10",mode=mode,step=row["step"],
                                   samples=row["samples"],feature_iou=row["hard_feature_iou"]))
    history = catalog/"history.jsonl"
    if history.is_file():
        with history.open(encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                if row.get("validation"):
                    val = row["validation"]
                    curves.append(dict(group="main-8x3",mode="late-tv",step=row["step"],
                        samples=val["samples"],feature_iou=val["hard_feature_iou"],elapsed_seconds=row["elapsed_seconds"]))
    if curves:
        write_csv(out/"training_validation.csv",curves)


def pictures(out,summary,curves,target_ids,settings):
    from matplotlib import pyplot as plt
    nominal = [r for r in summary if r["source"]=="nominal"]
    if nominal:
        fig,axes=plt.subplots(2,2,figsize=(13,9),layout="constrained")
        for ax,(x,y,xl,yl) in zip(axes.flat,[
                ("seconds","feature_iou","Optimization (s)","Printed IoU"),
                ("shot_count","feature_iou","Valid rectangle count","Printed IoU"),
                ("optical_gradients","feature_iou","Optical gradient updates","Printed IoU"),
                ("seconds","shot_count","Optimization (s)","Valid rectangle count")]):
            for family in dict.fromkeys(r["family"] for r in nominal):
                group=[r for r in nominal if r["family"]==family and r[x] is not None and r[y] is not None]
                if group:
                    ax.scatter([r[x] for r in group],[r[y] for r in group],s=38,label=family)
            if x=="seconds" and y=="feature_iou":
                budget=max(settings["nominal"]["proxy_tv"])
                line=[r for r in curves if r["source"]=="nominal" and r["method"]==f"proxy-tv{budget}"]
                ax.plot([r["seconds"] for r in line],[r["iou"] for r in line],color=".4",lw=1,
                        label=f"TV {budget} trajectory")
            ax.set(xlabel=xl,ylabel=yl)
            ax.grid(alpha=.2)
        axes[0,1].legend(fontsize=8,ncol=2)
        for ext in ("png","svg"):
            fig.savefig(out/f"tradeoffs.{ext}",dpi=180)
        plt.close(fig)
        fig,axes=plt.subplots(2,2,figsize=(12,8),layout="constrained")
        for ax,field,label in zip(axes.flat,SUMMARY_FIELDS,("Relative perimeter density",
                "Small island area (%)","Opening residual (%)","Closing residual (%)")):
            for budget in settings["nominal"]["proxy_tv"]:
                line=[r for r in curves if r["source"]=="nominal" and r["method"]==f"proxy-tv{budget}"]
                ax.plot([r["seconds"] for r in line],[r[field] for r in line],lw=1,label=f"TV {budget}")
            points=[r for r in nominal if r["family"]=="sft" and not r["tv_steps"]]
            ax.scatter([r["seconds"] for r in points],[r[field] for r in points],color="black",label="SFT")
            ax.set(xlabel="Optimization (s)",ylabel=label)
            ax.grid(alpha=.2)
        axes[0,0].legend(fontsize=8,ncol=2)
        fig.savefig(out/"time_geometry.png",dpi=180)
        plt.close(fig)
    transfer=[r for r in summary if r["source"]!="nominal"]
    if transfer:
        fig,ax=plt.subplots(figsize=(9,4.8),layout="constrained")
        for method in dict.fromkeys(r["method"] for r in transfer):
            group=[r for r in transfer if r["method"]==method]
            ax.plot([r["source"] for r in group],[r["feature_iou"] for r in group],
                    marker="o",label=method)
        ax.set(xlabel="Illumination",ylabel="Abbe printed IoU")
        ax.legend(loc="center left",bbox_to_anchor=(1,0.5),fontsize=8)
        ax.grid(alpha=.2)
        fig.savefig(out/"transfer.png",dpi=180)
        plt.close(fig)
    for source in dict.fromkeys(r["source"] for r in summary):
        group=[r for r in summary if r["source"]==source]
        for sid in target_ids:
            truth=binary(out.parent/f"target_{sid}.png")
            center=np.argwhere(truth)
            cy,cx=center[len(center)//2] if len(center) else np.array(truth.shape)//2
            y,x=[max(0,min(int(c)-48,n-96)) for c,n in zip((cy,cx),truth.shape)]
            # Fixed crop across methods for each layout.
            for offset in range(0,len(group),6):
                subset=group[offset:offset+6]
                fig,axes=plt.subplots(4,len(subset)+1,figsize=(2.35*(len(subset)+1),9),layout="constrained")
                for ax in axes.flat:
                    ax.set_axis_off()
                axes[0,0].imshow(truth,cmap="gray_r")
                axes[0,0].set_title(f"Layout {sid}")
                axes[1,0].text(.1,.5,group[0]["scorer"]+" print")
                axes[2,0].text(.1,.5,"Red = extra\nBlue = missing")
                axes[3,0].text(.1,.5,f"Mask crop\nx={x}, y={y}\n96 nm")
                for col,r in enumerate(subset,1):
                    folder=Path(source)/sid/r["method"]
                    mask=binary(out/folder/"mask.png")
                    printed=binary(out/folder/"printed.png")
                    axes[0,col].set_title(r["method"],fontsize=9)
                    for a,img in zip(axes[:,col],(mask,printed,mismatch_rgb(printed,truth),mask[y:y+96,x:x+96])):
                        a.imshow(img,cmap="gray_r",interpolation="nearest",vmin=0,vmax=1)
                fig.savefig(out/f"{source}_{sid}_{offset//6+1}.png",dpi=120)
                plt.close(fig)


def score(run, out, plan, solutions, catalog):
    from hopkins_surrogate.checkpoint import kernel_fingerprint
    settings=plan["settings"]
    ids=[s["sample_id"] for s in plan["samples"]]
    configs=[ShotConfig(settings["shot_size"],settings["shot_timeout"],mode)
             for mode in ("paper-valid","upstream-code")]
    expected={(v["source"],v["key"],sid) for v in plan["cases"] for sid in ids}
    if len(solutions)!=len(expected) or {(r["source"],r["method"],r["sample_id"]) for r in solutions}!=expected:
        raise ValueError("Unexpected method or sample coverage")
    solutions = solutions + list(trace_cuts(run,solutions,settings))
    cache,rows,best_rows,audits={},[],[],[]
    for src,meta in plan["sources"].items():
        optical=OpticsConfig(**meta["optics"])
        if src=="nominal":
            path=catalog/WEIGHTS["proxy"]
            if sha256(path)!=plan["proxy_checkpoint_sha256"]:
                raise ValueError("Proxy changed")
            models=load_optics(path,"cpu",allow_basis_mismatch=not plan["strict_proxy"])
            if kernel_fingerprint(models["socs"],8)!=meta["basis"]:
                raise ValueError("Analysis basis differs from nominal solve")
            primary=Reprint(models["proxy"])
            audit_ids=ids[:plan["scoring"]["nominal_abbe_samples"]]
            abbe=Reprint(AbbeImaging(optical,"cpu")) if audit_ids else None
        else:
            primary=Reprint(AbbeImaging(optical,"cpu"))
            audit_ids=[]
        for sid in ids:
            print(f"CPU {src} {sid}: reprint and rectangle counts",flush=True)
            target=binary(run/f"target_{sid}.png")
            if sha256(run/f"target_{sid}.png")!=plan["saved_target_hashes"][sid]:
                raise ValueError("Saved target changed")
            geometry=GeometryEvaluator(target,optical.pixel_size_nm)
            for raw in solutions:
                if raw["source"]!=src or raw["sample_id"]!=sid:
                    continue
                base=dict(raw)
                for key in ("prefix_seconds","tv_seconds","seconds"):
                    base[key]=float(raw[key]) if raw[key] else None
                for key in ("nfe","inner","tv_steps","optical_gradients"):
                    base[key]=int(raw[key])
                base["scorer"]="Proxy" if src=="nominal" else "Abbe"
                folder=Path(src)/sid/raw["method"]
                dest=out/folder
                dest.mkdir(parents=True)
                for which in (["last","best"] if base["best_sha256"] else ["last"]):
                    final=which=="last"
                    file=run/raw["saved_path"] if "saved_path" in raw else run/folder/("mask.png" if final else "best_mask.png")
                    digest=sha256(file)
                    if digest!=raw["mask_sha256" if final else "best_sha256"]:
                        raise ValueError(f"Changed mask {file}")
                    if not final and digest==raw["mask_sha256"]:
                        best_rows.append(dict(rows[-1],candidate="best"))
                        continue
                    mask=binary(file)
                    hard=torch.from_numpy(mask).float()
                    metrics,_,printed,aerial=evaluate(primary,hard,target)
                    if not np.isfinite(aerial).all():
                        raise FloatingPointError("Nonfinite aerial")
                    if digest not in cache:
                        cache[digest]=[count_shots(mask,c) for c in configs]
                    valid,upstream=cache[digest]
                    result=dict(**base,candidate=which,evaluated_sha256=digest,**metrics,**geometry(mask),
                                **valid,upstream_shots=upstream["shot_count"],upstream_status=upstream["shot_status"])
                    if final:
                        save_binary(dest/"mask.png",mask)
                        save_binary(dest/"printed.png",printed)
                        Image.fromarray(mismatch_rgb(printed,target)).save(dest/"error.png")
                        np.save(dest/"aerial.npy",aerial)
                        if sid in audit_ids:
                            ab,_,image,_=evaluate(abbe,hard,target)
                            save_binary(dest/"abbe.png",image)
                            audits.append(dict(sample_id=sid,method=raw["method"],proxy_iou=metrics["feature_iou"],
                                               abbe_iou=ab["feature_iou"],different_pixels=int((image!=printed).sum())))
                        rows.append(result)
                    else:
                        best_rows.append(result)
            write_csv(out/"per_sample.csv",rows)
            if best_rows:
                write_csv(out/"best_per_sample.csv",best_rows)
            if audits:
                write_csv(out/"abbe_audit.csv",audits)
            write_json(out/"status.json",dict(status="running",completed=len(rows)))
        del primary
    return rows,best_rows


@torch.inference_mode()
def analyze(run, catalog=CATALOG):
    plan=json.loads((run/"run_config.json").read_text(encoding="utf-8"))
    proof=json.loads((run/"solved.json").read_text(encoding="utf-8"))
    if sha256(run/"solutions.csv")!=proof["solutions_sha256"] or sha256(run/"run_config.json")!=proof["config_sha256"]:
        raise ValueError("Solve files changed")
    out=run/datetime.now().strftime("analysis-%Y%m%d-%H%M%S-%f")
    out.mkdir(exist_ok=False)
    print("Analysis:",out,flush=True)
    try:
        rows,best=score(run,out,plan,records(run/"solutions.csv"),catalog)
        settings=plan["settings"]
        summary,pairs=aggregate(rows,settings)
        write_csv(out/"summary.csv",summary)
        if best:
            selected={(r["source"],r["method"],r["sample_id"]):r for r in best}
            picked=[selected.get((r["source"],r["method"],r["sample_id"]),r)
                    for r in rows if r["family"]!="trajectory"]
            write_csv(out/"best_summary.csv",aggregate(picked,settings)[0])
        write_csv(out/"paired_ci.csv",pairs)
        curves=trajectory_tables(run,out,rows,settings)
        training_summary(out,catalog)
        pictures(out,summary,curves,[s["sample_id"] for s in plan["samples"]],settings)
        failed=sum(r["shot_status"]!="optimal" or r["upstream_status"]!="optimal" for r in rows+best)
        status="complete_with_nonoptimal_shots" if failed else "complete"
        write_json(out/"status.json",dict(status=status,completed=len(rows),nonoptimal_rows=failed))
        print(status,out/"summary.csv",flush=True)
    except BaseException as exc:
        write_json(out/"status.json",dict(status="interrupted" if isinstance(exc,KeyboardInterrupt)
                                          else "failed",error=str(exc)))
        raise

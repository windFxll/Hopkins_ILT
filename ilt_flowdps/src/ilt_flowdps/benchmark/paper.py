"""Run the paired nominal, budget, fine-tuning and source transfer experiments."""
import argparse
from collections import defaultdict
from dataclasses import asdict, replace
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np
import torch

from bbdm_ilt.model import sample as bridge
from hopkins.socs.imaging import SocsImaging
from hopkins_surrogate.checkpoint import kernel_fingerprint
from ..data.paired_png import read_png
from ..data.validation import sha256
from ..physics.pixel_ilt import optimize_mask
from .validation_config import evaluation_device as local_runtime
from .execution import pace, paced
from .validation_config import InferenceBudget
from ..sampling.proxy_tv import proxy_tv_config
from .validation_config import sample_sft_mask
from .compare_sft import ROOT
from .paper_plan import BASE, CATALOG, preflight
from .report import save_binary, write_csv, write_json
from .snapshots import SnapshotRecorder


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def check_device(device):
    if device.type not in ("cpu", "cuda"):
        raise ValueError("Choose one CPU or CUDA device")
    return None


def initialize(case, models, op, target, noise_seed, config, bbdm_seed, endpoint=None):
    with torch.no_grad():
        if case.method == "regression":
            return torch.sigmoid(models["regression"](target[None,None]))[0,0]
        if case.method == "bbdm":
            signed = bridge(models["bbdm"], (1-2*target)[None,None], seed=bbdm_seed, steps=case.nfe,
                            on_step=lambda _: pace(target.device))
            return ((1-signed[0,0])/2).clamp(0,1)
        generator = torch.Generator(device=target.device).manual_seed(noise_seed)
        noise = torch.randn((1,1,*target.shape), generator=generator, device=target.device)
        cfg = replace(config, flow_steps=case.nfe, inner_steps=case.inner, inference_budget=InferenceBudget())
        if case.method == "flowdps":
            from ..sampling.flowdps import FlowConfig, sample_flowdps
            from ..physics.lithography import LithographyObjective
            from ilt.config import OptimizationConfig
            objective = LithographyObjective(op, target, replace(OptimizationConfig(), boundary_radius_px=8, tv_weight=0.01))
            flow = FlowConfig(steps=case.nfe, inner_steps=case.inner, inner_solver="gradient",
                encoding="signed", polarity="feature-low", scale=cfg.dps_scale,
                max_guidance_rms=cfg.max_guidance_rms, min_clean_weight=cfg.min_clean_weight)
            return sample_flowdps(models["original"], objective, noise, flow, label="flowdps", show_progress=False)[0]
        cfg.validate(training=False)
        model = models["sft" if case.method == "sft" else "original"]
        mask, _ = sample_sft_mask(model, op, target, noise, cfg, on_endpoint=endpoint)
        return mask


def prefix(case, models, op, target, sample, config, plan, folder):
    snapshots = []
    diagnostic = 0.0
    device = target.device

    def endpoint(mask, time):
        nonlocal diagnostic
        sync(device)
        start = perf_counter()
        snapshots.append((time, start - began - diagnostic, mask.detach().cpu()))
        diagnostic += perf_counter() - start

    sync(device)
    began = perf_counter()
    seed = plan.get("bbdm", {}).get("seed", config.seed) + int(sample["sample_id"])
    mask = initialize(case, models, op, target, sample["noise_seed"], config, seed, endpoint)
    sync(device)
    seconds = perf_counter() - began - diagnostic
    if not torch.isfinite(mask).all() or mask.shape != target.shape or mask.min() < 0 or mask.max() > 1:
        raise ValueError("Invalid soft endpoint")
    if case.method in ("sft","original") and len(snapshots) != case.nfe:
        raise RuntimeError("Missing Flow endpoint")
    if snapshots:
        recorder = SnapshotRecorder(folder, target.cpu().numpy().astype(bool))
        for n, (time, elapsed, soft) in enumerate(snapshots, 1):
            hard = (soft >= 0.5).float().to(device)
            with torch.no_grad():
                printed = op(hard) < op.config.resist_threshold
            truth = target.bool()
            union = (truth | printed).sum().item()
            iou = (truth & printed).sum().item()/union if union else 1.
            recorder(dict(step=n, time=time, iou=iou, optimization_seconds=elapsed,
                          optical_gradient_evaluations=n*case.inner),hard,printed)
    np.save(folder/"soft.npy", mask.cpu().numpy())
    return mask, seconds


def run_tv(op, target, initial, steps, folder, save_every):
    cfg = proxy_tv_config(steps)
    recorder = SnapshotRecorder(folder, target.cpu().numpy().astype(bool),
                                save_every=save_every, final_step=steps)
    last = []

    def collect(row, hard, printed):
        if row["step"] == steps:
            last.append(hard)
        recorder(row, hard, printed)

    best, history, timing = optimize_mask(op, target, cfg, "tv", cfg.tv_weight, label="tv",
        initial_mask=initial, on_step=None, show_progress=False, record_every=1, on_snapshot=collect)
    if len(history) != steps or len(last) != 1 or not np.isfinite([r["loss"] for r in history]).all():
        raise RuntimeError("Incomplete or nonfinite TV trajectory")
    return last[0], best, timing


def run_case(case, folder, op, target, sample, models, config, plan, teachers, cache):
    sid = sample["sample_id"]
    folder.mkdir(parents=True, exist_ok=False)
    prefix_seconds = 0.0
    initial = None
    if case.method == "target":
        initial = target
    elif case.method == "teacher":
        if sha256(teachers[sid]) != plan["teacher_hashes"][sid]:
            raise ValueError("Teacher changed")
        initial = (1-read_png(teachers[sid],config.image_size,binary=True)[0]).to(target.device)
    elif case.nfe:
        key = (case.method, case.nfe, case.inner)
        if key not in cache:
            if case.post:
                raise ValueError("Zero-step network prediction must precede refinements")
            cache[key] = prefix(case,models,op,target,sample,config,plan,folder)
        initial,prefix_seconds = cache[key]
    best_step = None
    tv_seconds = 0.
    if case.post:
        hard, best, timing = run_tv(op,target,initial,case.post,folder,plan["settings"]["save_every"])
        tv_seconds = timing["optimization_seconds"]
        best_step = timing["best_step"]
        save_binary(folder/"best_mask.png", best.detach().cpu().numpy().astype(bool))
    else:
        hard = (initial > 0.5 if case.method == "regression" else initial >= 0.5).float()
    save_binary(folder/"mask.png",hard.detach().cpu().numpy().astype(bool))
    seconds = None if case.method == "teacher" else prefix_seconds + tv_seconds
    return dict(source=case.source, method=case.key, family=case.method, sample_id=sid,
                solver=case.solver, nfe=case.nfe, inner=case.inner, tv_steps=case.post,
                optical_gradients=case.gradients, prefix_seconds=prefix_seconds, tv_seconds=tv_seconds,
                seconds=seconds, best_step=best_step, mask_sha256=sha256(folder/"mask.png"),
                best_sha256=sha256(folder/"best_mask.png") if case.post else None)


def warmup(cases, models, operators, target, config):
    for name, op in operators.items():
        cfg = proxy_tv_config(1)
        optimize_mask(op,target,cfg,"tv",cfg.tv_weight,label=name,on_step=None,show_progress=False)
        pace(target.device,cooldown=True)
    seen = set()
    for case in cases:
        if not case.nfe or case.method in seen:
            continue
        seen.add(case.method)
        initialize(replace(case,nfe=1), models, operators[case.solver], target, 42, config, 42)
        pace(target.device,cooldown=True)


def compute(out, data, device):
    config, plan, cases, targets, teachers, models, optics = data
    plan.update(power=check_device(device), torch_version=str(torch.__version__),
                gpu_computation_started=device.type=="cuda", sources={},
                runtime=dict(precision="fp32",batch=1,local_pacing=False,
                             idle_seconds=0.0, cooldown_seconds=0.0))
    write_json(out/"run_config.json",plan)
    rows = []
    with local_runtime(device):
        if device.type == "cuda":
            torch.cuda.set_device(device)
            plan["gpu"] = torch.cuda.get_device_name(device)
        for k,model in models.items():
            model.to(device)
            if k == "bbdm":
                model.denoise_fn.register_forward_hook(lambda *_: pace(device))
            else:
                models[k] = paced(model,device)
        optics["proxy"].to(device)
        groups = defaultdict(list)
        for case in cases:
            groups[case.source].append(case)
        for source, group in groups.items():
            if source == "nominal":
                raw = optics
            else:
                si,so = plan["settings"]["transfer_sources"][source]
                optical = replace(optics["proxy"].config,sigma_in=si,sigma_out=so)
                # Construct the TCC on CPU, leaving only K=8 imaging on the accelerator.
                raw = {"socs":optics["socs"] if source=="A" else
                       SocsImaging(optical,"cpu",num_orders=8).eval().to(device)}
            socs = raw["socs"]
            plan["sources"][source] = dict(optics=asdict(socs.config),basis=kernel_fingerprint(socs,8))
            write_json(out/"run_config.json",plan)
            operators = {k:paced(v,device) for k,v in raw.items()}
            for number,sample in enumerate(plan["samples"]):
                sid = sample["sample_id"]
                if sha256(targets[sid]) != sample["target_sha256"]:
                    raise ValueError("Target changed")
                target = (1-read_png(targets[sid],config.image_size,binary=True)[0]).to(device)
                if number == 0:
                    warmup(group,models,operators,target,config)
                cache = {}
                for case in group:
                    print(f"[{len(rows)+1}/{len(cases)*len(plan['samples'])}] {source} {sid} {case.key}",flush=True)
                    write_json(out/"run_status.json",dict(status="running",phase="solve",completed=len(rows),
                                                          source=source,sample_id=sid,method=case.key))
                    row = run_case(case,out/source/sid/case.key,operators[case.solver],target,
                                   sample,models,config,plan,teachers,cache)
                    rows.append(row)
                    write_csv(out/"solutions.csv",rows)
                    pace(device,cooldown=True)
    write_json(out/"solved.json",dict(solutions_sha256=sha256(out/"solutions.csv"),
                                     config_sha256=sha256(out/"run_config.json"),count=len(rows)))


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--config",type=Path,default=BASE/"configs/paper.json")
    cli.add_argument("--catalog",type=Path,default=CATALOG)
    cli.add_argument("--bbdm-upstream",type=Path,default=ROOT/"external/BBDM")
    cli.add_argument("--without-bbdm",action="store_true")
    cli.add_argument("--target-dir",type=Path,default=ROOT/"data/layout/png")
    cli.add_argument("--teacher-dir",type=Path)
    cli.add_argument("--regression",type=Path,default=ROOT/"supervised_baseline/models/unet_base32_best.pt")
    cli.add_argument("--unet",type=Path,default=ROOT/"supervised_baseline/unet.py")
    cli.add_argument("--regression-split",type=Path)
    cli.add_argument("--without-regression",action="store_true")
    cli.add_argument("--suites",nargs="+",choices=("nominal","transfer"),default=["nominal","transfer"])
    cli.add_argument("--samples",type=int,default=5,help="Saved validation prefix (0 = all)")
    cli.add_argument("--device",default="cuda:0")
    cli.add_argument("--allow-proxy-basis-mismatch",action="store_true")
    cli.add_argument("--abbe-samples",type=int,default=1,help="Extra nominal Abbe audit prefix, 0 disables")
    cli.add_argument("--output",type=Path)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--run",action="store_true")
    mode.add_argument("--analyze",type=Path,help="CPU analysis of a solved run, creates a fresh subdirectory")
    return cli


def main():
    args = parser().parse_args()
    from .paper_report import analyze
    if args.analyze:
        analyze(args.analyze.resolve(),args.catalog)
        return
    if args.abbe_samples < 0 or args.samples < 0:
        raise ValueError("Negative sample count")
    data = preflight(args)
    plan = data[1]
    print("Cases per image:",flush=True)
    for source in dict.fromkeys(c.source for c in data[2]):
        print(source,", ".join(c.key for c in data[2] if c.source==source),flush=True)
    cases = data[2]
    nfe = sum(c.nfe for c in cases if not c.post)
    gradients = sum(c.post + (0 if c.post else c.nfe*c.inner) for c in cases)
    print(f"Per image excluding warmups: {nfe} network calls, {gradients} optical updates "
          "(network initialization reused across post-TV budgets).",flush=True)
    if not args.run:
        print("CPU preflight passed. No GPU work started.",flush=True)
        return
    out = (args.output or BASE/"runs"/datetime.now().strftime("paper-%Y%m%d-%H%M%S-%f")).resolve()
    for folder in (args.target_dir,args.catalog,args.teacher_dir):
        if folder and (out == folder.resolve() or folder.resolve() in out.parents):
            raise ValueError("Output inside input directory")
    out.mkdir(parents=True,exist_ok=False)
    print("Output",out,flush=True)
    write_json(out/"sample_manifest.json",plan["sample_selection"])
    write_json(out/"run_config.json",plan)
    try:
        plan["saved_target_hashes"] = {}
        for sample in plan["samples"]:
            sid = sample["sample_id"]
            target = 1-read_png(data[3][sid],data[0].image_size,binary=True)[0]
            save_binary(out/f"target_{sid}.png",target.numpy().astype(bool))
            plan["saved_target_hashes"][sid] = sha256(out/f"target_{sid}.png")
        compute(out,data,torch.device(args.device))
        del data
        write_json(out/"run_status.json",dict(status="complete",phase="solve"))
    except BaseException as exc:
        status = out/"run_status.json"
        state = json.loads(status.read_text()) if status.exists() else {}
        state.update(status="interrupted" if isinstance(exc,KeyboardInterrupt) else "failed",error=str(exc))
        write_json(status,state)
        raise
    analyze(out,args.catalog)

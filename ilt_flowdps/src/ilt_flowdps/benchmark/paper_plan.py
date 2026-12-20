"""Paired ILT study design, CPU validation and checkpoint loading."""
import csv
from dataclasses import dataclass, replace, asdict
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from bbdm_ilt.engine import checkpoint_config, load_checkpoint
from bbdm_ilt.model import build_model, sampling_indices
from hopkins_surrogate.checkpoint import kernel_fingerprint
from ..data.paired_png import read_png, _index_pngs
from ..data.validation import sha256
from ..physics.lithography import load_optics
from ..physics.shot_count import ShotConfig, shot_contract
from ..prior.checkpoint import load_prior
from .compare_sft import ROOT, prepare

BASE = ROOT / "ilt_flowdps"
CATALOG = BASE / "checkpoints/paper"
WEIGHTS = dict(original="rf-pretrain-step035000.pt", sft="sft-late-tv-8x3-grad01-best-step024000.pt",
               bbdm="bbdm-base32-best-step211000.pt", proxy="proxy-k8-cnn-default.pt")


def read(path):
    return path.read_text(encoding="utf-8-sig")


@dataclass(frozen=True)
class Case:
    source: str
    method: str
    solver: str
    nfe: int = 0
    inner: int = 0
    post: int = 0

    @property
    def key(self):
        name = self.method
        if self.nfe:
            name += f"-{self.nfe}" + (f"x{self.inner}" if self.inner else "")
        return name + (f"-tv{self.post}" if self.post else "")

    @property
    def gradients(self):
        return self.nfe * self.inner + self.post


def design(cfg, suites, supervised, teacher, bbdm=True):
    k, j, t = (cfg[x] for x in ("flow_steps", "inner_steps", "transfer_tv"))
    for value in (k, j, t, cfg["save_every"], cfg["bootstrap_repeats"]):
        if type(value) is not int or value < 1:
            raise ValueError("Positive integer budgets and intervals required")
    nominal = cfg["nominal"]
    for key, values in nominal.items():
        if (not values or len(set(values)) != len(values)
                or any(type(v) is not int or v < 0 for v in values)
                or (key in ("proxy_tv", "socs_tv", "sft_nfe", "bbdm_nfe") and 0 in values)):
            raise ValueError(f"Invalid budget list: {key}")
    if k not in nominal["sft_nfe"] or any(nominal[m][0] != 0 for m in
                                          ("sft_post_tv", "regression_tv", "bbdm_tv")):
        raise ValueError("Include the main SFT NFE and start each refinement list at zero")
    cuts = cfg["trace_cuts"]
    if (len(set(cuts)) != len(cuts) or any(type(c) is not int or c <= 0 or c % cfg["save_every"] for c in cuts)):
        raise ValueError("Trace cuts must be distinct positive multiples of save_every")
    if type(cfg["bootstrap_seed"]) is not int or cfg["bootstrap_seed"] < 0:
        raise ValueError("Invalid bootstrap seed")
    cases = []
    sources = cfg["transfer_sources"]
    if sources.get("A") != [0.6, 0.9]:
        raise ValueError("Source A must match the pretrained optics")
    for name, (si, so) in sources.items():
        if not name.isascii() or not name.isalnum() or name.lower() == "nominal" or not 0 <= si < so <= 1:
            raise ValueError("Invalid annular source")
    for source in (["nominal"] if "nominal" in suites else []) + (list(sources) if "transfer" in suites else []):
        main = source == "nominal"
        op = "proxy" if main else "socs"
        cases.append(Case(source, "target", op))
        if teacher and main:
            cases.append(Case(source, "teacher", op))
        if main:
            cases.extend(Case(source, "proxy", op, post=n) for n in nominal["proxy_tv"])
        cases.extend(Case(source, "socs", "socs", post=n) for n in (nominal["socs_tv"] if main else [t]))
        if supervised:
            cases.extend(Case(source, "regression", op, 1, post=n)
                         for n in (nominal["regression_tv"] if main else [0, t]))
        for b in (nominal["bbdm_nfe"] if main else nominal["bbdm_nfe"][:1]) if bbdm else []:
            cases.extend(Case(source, "bbdm", op, b, post=n)
                         for n in (nominal["bbdm_tv"] if main else [0, t]))
        if main:
            cases.append(Case(source, "flowdps", op, k, j))
        cases.append(Case(source, "original", op, k, j))
        for steps in (nominal["sft_nfe"] if main else [k]):
            post = nominal["sft_post_tv"] if main and steps == k else [0]
            cases.extend(Case(source, "sft", op, steps, j, n) for n in post)
    if len({(v.source.lower(), v.key) for v in cases}) != len(cases):
        raise ValueError("Case path collision")
    return cases


def regression_model(path, code):
    # Match the supervised_baseline evaluate.py contract and reject other networks.
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or not {"model_config", "model_state"} <= payload.keys():
        raise ValueError("Expected supervised_baseline model_config + model_state")
    if ("mapping" in payload and
            payload["mapping"] != "input=layout (1=feature) -> output=corrected_mask (1=feature)"):
        raise ValueError("Unknown supervised polarity or input mapping")
    cfg = payload["model_config"]
    if cfg.get("in_channels", 1) != 1 or cfg.get("out_channels", 1) != 1:
        raise ValueError("Expected one-channel layout and one-channel mask")
    spec = importlib.util.spec_from_file_location("ilt_supervised_unet", code)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = module.UNet(in_channels=1, out_channels=1, base_channels=cfg.get("base_channels", 32))
    model.load_state_dict(payload["model_state"], strict=True)
    if any(not torch.isfinite(v).all() for v in model.state_dict().values()):
        raise ValueError("Nonfinite regression weights")
    return model.eval().requires_grad_(False), dict(epoch=payload.get("epoch"), model_config=cfg)


def load_models(args, config, plan, paths):
    models = {}
    for key in ("original", "sft"):
        model, meta = load_prior(paths[key], torch.device("cpu"), config.image_size)
        if meta["weights"] != "ema" or meta["stage"] != "rf":
            raise ValueError("Expected RF EMA")
        models[key] = model
    split = json.loads(read(args.catalog / "run_config.json"))["contract"]
    if not args.without_bbdm:
        saved = load_checkpoint(paths["bbdm"])
        bc = replace(checkpoint_config(saved), upstream_dir=str(args.bbdm_upstream.resolve()))
        split = json.loads(read(args.catalog / "run_config.json"))["contract"]
        for field in ("train_ids", "validation_ids"):
            if split[field] != saved["contract"][field]:
                raise ValueError(f"BBDM/SFT split mismatch: {field}")
        from bbdm_ilt import model as bridge_module
        manifest = json.loads(read(Path(bridge_module.__file__).with_name("upstream.json")))
        digest = hashlib.sha256(json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        if saved["contract"]["upstream_manifest_sha256"] != digest or bc.image_size != config.image_size:
            raise ValueError("BBDM upstream or image size mismatch")
        for b in plan["settings"]["nominal"]["bbdm_nfe"]:
            sampling_indices(bc.num_timesteps, b)
        model = build_model(bc).eval().requires_grad_(False)
        model.load_state_dict(saved["ema"], strict=True)
        models["bbdm"] = model
        plan["bbdm"] = dict(step=saved["global_step"], seed=bc.seed, split_matches=True, weights="ema",
                            upstream=saved["upstream_commit"])
    if not args.without_regression:
        models["regression"], info = regression_model(args.regression, args.unet)
        info.update(sha256=sha256(args.regression), code_sha256=sha256(args.unet),
                    split="unknown", training_overlap=None)
        if args.regression_split:
            parts = json.loads(read(args.regression_split))
            groups = {key: set(parts[key]) for key in ("train", "val", "test")}
            if (any(len(groups[k]) != len(parts[k]) for k in groups)
                    or sum(map(len, groups.values())) != len(split["train_ids"] + split["validation_ids"])
                    or set.union(*groups.values()) != set(range(sum(map(len, groups.values()))))):
                raise ValueError("Expected disjoint zero-based supervised split")
            info.update(split=sha256(args.regression_split),
                        training_overlap=[s["sample_id"] for s in plan["samples"]
                                          if int(s["sample_id"]) - 1 in groups["train"]])
        print("Regression training overlap:", info["training_overlap"], flush=True)
        plan["regression"] = info
    return models


def preflight(args):
    settings = json.loads(read(args.config))
    cases = design(settings, args.suites, not args.without_regression, args.teacher_dir is not None, not args.without_bbdm)
    paths = {name: args.catalog / file for name, file in WEIGHTS.items()
             if name != "bbdm" or not args.without_bbdm}
    with (args.catalog / "manifest.csv").open(encoding="utf-8-sig") as f:
        index = {r["filename"]: r["sha256"] for r in csv.DictReader(f)}
    for path in [*paths.values(), args.catalog / "run_config.json"]:
        if sha256(path) != index[path.name]:
            raise ValueError(f"Catalog checksum mismatch for {path.name}")
    config, plan, targets, _ = prepare(SimpleNamespace(sft_run_dir=args.catalog, device=args.device,
        flow_steps=settings["flow_steps"], inner_steps=settings["inner_steps"], target_dir=args.target_dir,
        max_samples=args.samples, sft_checkpoint=paths["sft"], original_checkpoint=paths["original"],
        proxy_checkpoint=paths["proxy"], methods=["original","sft"], reuse_results_dir=None,
        allow_proxy_basis_mismatch=args.allow_proxy_basis_mismatch))
    for key in ("execution","reused_rows","reuse_environment","reuse_source_name","standalone_proxy_tv","methods"):
        plan.pop(key)
    plan["recording_contract"] = dict(tv_record_every=1,tv_save_every=settings["save_every"],
                                      flow_post_tv_every_nfe=True,post_tv_initialization="soft",
                                      vanilla_flowdps="final_only")
    plan.update(settings=settings, catalog_hashes=index,
                cases=[dict(**asdict(v), key=v.key, gradients=v.gradients) for v in cases],
                shot_contracts=[shot_contract(ShotConfig(settings["shot_size"], settings["shot_timeout"], mode))
                                for mode in ("paper-valid","upstream-code")],
                scoring={"nominal":"Proxy", "transfer":"Abbe CPU", "nominal_abbe_samples":args.abbe_samples},
                selection="last step primary, best optimizer IoU incl. network seed separately",
                timing="prefix + independent TV, includes checks and local pacing; excludes diagnostics, cooldown and scoring")
    teachers = {}
    if args.teacher_dir and "nominal" in args.suites:
        teachers = _index_pngs(args.teacher_dir, "", "number")
        for s in plan["samples"]:
            path = teachers[s["sample_id"]]
            read_png(path, config.image_size, binary=True)
        plan["teacher_hashes"] = {s["sample_id"]:sha256(teachers[s["sample_id"]]) for s in plan["samples"]}
    print(f"{len(plan['samples'])} validation images x {len(cases)} cases, "
          f"IDs {[s['sample_id'] for s in plan['samples']]}", flush=True)
    if not args.without_regression and not args.regression.is_file():
        raise FileNotFoundError(f"Missing supervised U-Net: {args.regression}. Supply --regression or explicitly use --without-regression")
    models = load_models(args, config, plan, paths)
    optics = load_optics(paths["proxy"], "cpu", allow_basis_mismatch=args.allow_proxy_basis_mismatch)
    basis = kernel_fingerprint(optics["socs"], optics["proxy"].num_orders)
    plan.update(runtime_basis=basis, basis_matches_training=basis == plan["training_basis"]["actual_basis"],
                basis_matches_checkpoint=basis == plan["training_basis"]["expected_basis"])
    if asdict(optics["proxy"].config) != plan["training_basis"]["optics"]:
        raise ValueError("Optical calibration differs from training")
    return config, plan, cases, targets, teachers, models, optics

"""Load the pinned official implementation; keep its numerical kernels intact."""

import hashlib
import importlib
from importlib.machinery import ModuleSpec
from importlib.util import module_from_spec
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import torch

from .config import ROOT, UPSTREAM_COMMIT, repo_path


class Namespace(SimpleNamespace):
    def __contains__(self, key):
        return hasattr(self, key)


def verify_upstream(upstream_dir):
    root = repo_path(upstream_dir)
    manifest = json.loads(Path(__file__).with_name("upstream.json").read_text(encoding="utf-8"))
    if manifest["commit"] != UPSTREAM_COMMIT:
        raise ValueError("Upstream manifest commit mismatch")
    for relative, expected in manifest["sha256"].items():
        path = root / relative
        if not path.is_file() or hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != expected:
            raise ValueError(f"Missing/modified official BBDM source: {path}")
    return root


def build_model(config):
    config.validate()
    root = verify_upstream(config.upstream_dir)
    if "model" in sys.modules:
        loaded = sys.modules["model"]
        locations = list(getattr(loaded, "__path__", []))
        if not locations or any(not Path(p).resolve().is_relative_to(root) for p in locations):
            raise RuntimeError("Another package named 'model' is already loaded; use a fresh process")
    else:
        # Upstream model/ is a namespace package (no __init__.py). Running our
        # entry script leaves bbdm_ilt/ on sys.path, where model.py would win
        # over that namespace. Bind the verified upstream namespace explicitly.
        spec = ModuleSpec("model", loader=None, is_package=True)
        spec.submodule_search_locations = [str(root / "model")]
        sys.modules["model"] = module_from_spec(spec)
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    module = importlib.import_module("model.BrownianBridge.BrownianBridgeModel")
    factor = 2 ** (len(config.channel_mult) - 1)
    unet = Namespace(image_size=config.image_size, in_channels=1, out_channels=1,
                     model_channels=config.model_channels, channel_mult=tuple(config.channel_mult),
                     num_res_blocks=config.num_res_blocks, attention_resolutions=(factor,),
                     num_heads=config.num_heads, num_head_channels=-1,
                     use_checkpoint=config.use_checkpoint, use_fp16=False,
                     use_scale_shift_norm=True, resblock_updown=True,
                     use_spatial_transformer=False, context_dim=None, condition_key="nocond")
    params = Namespace(num_timesteps=config.num_timesteps, mt_type="linear",
                       max_var=config.max_var, eta=1.0, skip_sample=False,
                       sample_type="linear", sample_step=config.sample_steps,
                       loss_type=config.loss_type, objective="grad", UNetParams=unet)
    model = module.BrownianBridgeModel(Namespace(BB=Namespace(params=params)))
    # The upstream floating arange can produce an unexpected count. Keep its
    # p_sample implementation but use exactly S distinct indices, including 0.
    model.steps = sampling_indices(config.num_timesteps, config.sample_steps)
    return model


def sampling_indices(timesteps, steps):
    if type(steps) is not int or timesteps < 2 or not 1 <= steps <= timesteps:
        raise ValueError("Require num_timesteps >= 2 and 1 <= sample_steps <= num_timesteps")
    return torch.linspace(timesteps - 1, 0, steps, dtype=torch.float64).round().long()


@torch.no_grad()
def sample(model, target, *, seed, steps, on_step=None):
    """Start at the layout, with a per-sample RNG independent of sample order."""
    model.eval()
    model.steps = sampling_indices(model.num_timesteps, steps)
    devices = [target.device.index or 0] if target.device.type == "cuda" else []
    # Official p_sample uses torch.randn_like and has no generator argument.
    # Fork only the selected device's RNG, preserving caller RNG states.
    with torch.random.fork_rng(devices=devices):
        torch.random.default_generator.manual_seed(seed)
        if devices:
            torch.cuda.default_generators[devices[0]].manual_seed(seed)
        state = target.clone()
        for i in range(len(model.steps)):
            if steps == 1:
                # A single evaluation predicts the clean endpoint directly from
                # y at T-1. Calling upstream p_sample at T-1 would need a next
                # index; evaluating at t=0 would use the wrong input marginal.
                times = torch.full((target.shape[0],), model.num_timesteps - 1,
                                   device=target.device, dtype=torch.long)
                residual = model.denoise_fn(state, timesteps=times, context=None)
                state = model.predict_x0_from_objective(state, target, times, residual).clamp(-1, 1)
            else:
                state, _ = model.p_sample(state, target, None, i, clip_denoised=True)
            if not torch.isfinite(state).all():
                raise FloatingPointError(f"Nonfinite BBDM state at NFE {i + 1}")
            if on_step is not None:
                on_step(i + 1)
    return state

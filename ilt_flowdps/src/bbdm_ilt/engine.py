"""Trusted checkpoint loading for the optional pixel-space BBDM baseline."""
from .config import Config, UPSTREAM_COMMIT, repo_path
import torch

def checkpoint_config(payload):
    values = dict(payload["config"])
    # The cloud runner adds an archive cadence; it changes checkpoint retention,
    # not the network, bridge or optimizer trajectory. Keep the payload intact.
    if "archive_every" in values:
        cadence = values.pop("archive_every")
        if type(cadence) is not int or cadence < 0:
            raise ValueError("Checkpoint archive_every must be a nonnegative integer")
    return Config(**values)


def load_checkpoint(path):
    # Only load a trusted local training artifact; checkpoints include RNG and Adam state.
    payload = torch.load(repo_path(path), map_location="cpu", weights_only=False)
    if (payload.get("process_type") != "bbdm_ilt_pixel_v1" or payload.get("version") != 1
            or payload.get("upstream_commit") != UPSTREAM_COMMIT):
        raise ValueError("Expected this adaptation's pixel BBDM checkpoint; RF/latent weights are incompatible")
    config = checkpoint_config(payload)
    config.validate()
    if payload["model_arch"] != config.architecture() or payload["process"] != config.process():
        raise ValueError("Checkpoint architecture/process metadata does not match its configuration")
    for key in ("model", "ema"):
        if not payload.get(key) or any(not torch.isfinite(v).all() for v in payload[key].values()):
            raise ValueError(f"Missing/nonfinite {key} checkpoint tensors")
    return payload

"""Explicit, JSON-serializable experiment configuration."""

from dataclasses import asdict, dataclass, field
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
UPSTREAM_COMMIT = "02c3b13c9f9dfab0853e32123100680a0640c4ed"


@dataclass(frozen=True)
class Config:
    mask_dir: str = ""
    target_dir: str = ""
    output_dir: str = ""
    upstream_dir: str = "external/BBDM"
    split_from: str = ""
    image_size: int = 800
    seed: int = 42
    validation_fraction: float = 0.01
    num_timesteps: int = 1000
    sample_steps: int = 200
    max_var: float = 1.0
    loss_type: str = "l1"
    model_channels: int = 64
    channel_mult: list = field(default_factory=lambda: [1, 2, 2, 4, 4, 4])
    num_res_blocks: int = 2
    num_heads: int = 4
    use_checkpoint: bool = True
    batch_size: int = 1
    accumulation_steps: int = 1
    max_updates: int = 400000
    learning_rate: float = 1e-4
    ema_decay: float = 0.995
    gradient_clip: float = 1.0
    log_every: int = 10
    validate_every: int = 1000
    save_every: int = 1000

    def validate(self):
        for key in ("image_size", "num_timesteps", "sample_steps", "model_channels",
                    "num_res_blocks", "num_heads", "batch_size", "accumulation_steps",
                    "max_updates", "log_every", "validate_every", "save_every"):
            if type(getattr(self, key)) is not int or getattr(self, key) <= 0:
                raise ValueError(f"{key} must be a positive integer")
        if not isinstance(self.channel_mult, list) or not self.channel_mult:
            raise ValueError("channel_mult must be a nonempty list")
        if any(type(v) is not int or v <= 0 for v in self.channel_mult):
            raise ValueError("channel_mult entries must be positive integers")
        factor = 2 ** (len(self.channel_mult) - 1)
        if self.image_size % factor:
            raise ValueError(f"image_size must be divisible by {factor}; no resizing is performed")
        if self.model_channels % 32 or any(self.model_channels * v % self.num_heads
                                           for v in self.channel_mult):
            raise ValueError("model_channels must be divisible by 32 and all widths by num_heads")
        if self.num_timesteps < 2 or not 1 <= self.sample_steps <= self.num_timesteps:
            raise ValueError("Require num_timesteps >= 2 and 1 <= sample_steps <= num_timesteps")
        if self.loss_type not in ("l1", "l2"):
            raise ValueError("loss_type must be l1 or l2")
        if type(self.use_checkpoint) is not bool:
            raise ValueError("use_checkpoint must be a boolean")
        if type(self.seed) is not int or not 0 <= self.seed < 2**63 - 1000000:
            raise ValueError("seed must be an integer in [0, 2**63-1000000)")
        for key in ("max_var", "learning_rate", "gradient_clip"):
            if not math.isfinite(getattr(self, key)) or getattr(self, key) <= 0:
                raise ValueError(f"{key} must be finite and positive")
        if not 0 <= self.validation_fraction < 1 or not 0 <= self.ema_decay < 1:
            raise ValueError("validation_fraction and ema_decay must lie in [0,1)")

    def architecture(self):
        return dict(image_size=self.image_size, model_channels=self.model_channels,
                    channel_mult=self.channel_mult, num_res_blocks=self.num_res_blocks,
                    num_heads=self.num_heads, use_checkpoint=self.use_checkpoint,
                    in_channels=1, out_channels=1, condition_key="nocond",
                    attention_downsample=2 ** (len(self.channel_mult) - 1))

    def process(self):
        return dict(num_timesteps=self.num_timesteps, mt_type="linear", max_var=self.max_var,
                    objective="grad", loss_type=self.loss_type, eta=1.0,
                    encoding="signed-feature-low", direction="layout-to-mask",
                    sampling_schedule="rounded-linspace-inclusive-v1")

    def asdict(self):
        return asdict(self)


def repo_path(value):
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()

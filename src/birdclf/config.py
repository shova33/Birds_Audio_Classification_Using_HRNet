"""One place for every setting. Values come from a YAML file and can be overridden on the CLI."""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import yaml


@dataclass
class AudioConfig:
    sample_rate: int = 32000
    n_fft: int = 1024
    hop_length: int = 320  # 100 frames per second at 32 kHz
    n_mels: int = 64
    fmin: float = 50.0
    fmax: float = 14000.0
    segment_frames: int = 512  # ~5.1 s crop fed to the network (divisible by 16 for HRNet)
    max_seconds: float = 30.0  # longer clips keep only their central part when preprocessing


@dataclass
class ModelConfig:
    widths: tuple[int, ...] = (32, 64, 128, 256)  # channels of the 4 resolution branches
    blocks_per_branch: int = 4
    stem_channels: int = 64
    stem_stride: int = 4  # 4 = standard HRNet stem; 2 = 2024 model (~3x slower)
    dropout: float = 0.3


@dataclass
class TrainConfig:
    epochs: int = 30
    batch_size: int = 32
    lr: float = 1e-3
    weight_decay: float = 1e-2
    warmup_epochs: int = 2
    label_smoothing: float = 0.1
    # Class sampling: weight per clip = count(species) ** -sampling_power.
    # 0 = natural frequencies, 1 = every species equally often, 0.5 = in between.
    sampling_power: float = 0.5
    mixup_alpha: float = 0.4  # 0 disables mixup
    spec_augment: bool = True
    patience: int = 10  # early stopping on val macro-F1
    num_workers: int = 6
    # fp16 mixed precision. Off by default: on GTX 16xx cards (no tensor cores) fp32 is ~2.5x
    # faster, and cuDNN 9.x fp16 3x3 convs return NaNs for some shapes. If enabled, train.py
    # first checks fp16 against fp32 and falls back to fp32 when the GPU gets it wrong.
    amp: bool = False
    eval_crops: int = 3  # crops averaged per clip at validation time
    max_steps_per_epoch: int = 0  # >0 caps batches per epoch (quick smoke tests)
    seed: int = 42


@dataclass
class Config:
    data_dir: str = "~/data/bird-audio-62"  # contains train/<species>/... and valid/<species>/...
    features_dir: str = "features"
    run_dir: str = "runs/hrnet"
    audio: AudioConfig = field(default_factory=AudioConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    @property
    def data_path(self) -> Path:
        return Path(os.path.expanduser(os.environ.get("DATA_DIR", self.data_dir)))

    def to_dict(self) -> dict:
        return asdict(self)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(yaml.safe_dump(self.to_dict(), sort_keys=False))


def _build(cls, values: dict):
    kwargs = {}
    names = {f.name: f for f in fields(cls)}
    for key, value in (values or {}).items():
        if key not in names:
            raise KeyError(f"Unknown config key {cls.__name__}.{key}")
        sub = {"audio": AudioConfig, "model": ModelConfig, "train": TrainConfig}.get(key)
        if sub is not None and cls is Config:
            value = _build(sub, value)
        elif isinstance(value, list):
            value = tuple(value)
        kwargs[key] = value
    return cls(**kwargs)


def _parse_scalar(text: str):
    return yaml.safe_load(text)


def load_config(path: str | Path | None = None, overrides: list[str] | None = None) -> Config:
    """Load YAML config, then apply `section.key=value` overrides (e.g. train.epochs=5)."""
    data: dict = {}
    if path:
        data = yaml.safe_load(Path(path).read_text()) or {}
    for item in overrides or []:
        key, _, raw = item.partition("=")
        if not _:
            raise ValueError(f"Override must look like section.key=value, got {item!r}")
        node = data
        parts = key.split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = _parse_scalar(raw)
    return _build(Config, data)

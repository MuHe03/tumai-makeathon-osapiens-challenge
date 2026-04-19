"""Configuration loading for the training framework."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, TypeVar

import yaml


T = TypeVar("T")


@dataclass
class DataConfig:
    root: str = "../data/makeathon-challenge"
    split: str = "train"
    years: list[int] | tuple[int, ...] = (2021, 2022, 2023, 2024, 2025)
    patch_size: int = 31
    train_stride: int = 8
    val_stride: int = 16
    tau_pos: float = 0.75
    tau_neg: float = 0.25
    weak_pos_threshold: float = 0.5
    weak_neg_threshold: float = 0.25
    min_sample_weight: float = 0.25
    min_valid_fraction: float = 0.05
    filter_aef_nan: bool = True
    max_pos_per_tile_year: int | None = 2000
    max_neg_per_tile_year: int | None = 500
    positive_oversample_factor: float = 4.0
    val_tiles: list[str] | tuple[str, ...] | None = None
    max_tiles: int | None = None
    max_samples: int | None = None
    val_fraction: float = 0.2
    seed: int = 42
    use_cache: bool = False
    cache_dir: str = "cache/patches/default"
    cache_dtype: str = "float32"


@dataclass
class ModelConfig:
    architecture: str = "resnet18_bilstm"
    s1_channels: int = 1
    s2_channels: int = 12
    aef_channels: int = 64
    s2_rgb_indices: list[int] | tuple[int, int, int] = (3, 2, 1)
    feature_dim: int = 128
    lstm_hidden: int = 128
    lstm_layers: int = 1
    dropout: float = 0.2
    resnet_pretrained: bool = True
    swin_pretrained: bool = True
    swin_pad_size: int = 32
    swin_patch_size: int = 2
    swin_embed_dim: int = 64
    swin_depths: list[int] | tuple[int, ...] = (2, 2, 2, 2)
    swin_num_heads: list[int] | tuple[int, ...] = (2, 4, 8, 16)
    swin_window_size: int = 4
    swin_stochastic_depth_prob: float = 0.1
    transformer_layers: int = 2
    transformer_heads: int = 4
    transformer_ff_dim: int = 512


@dataclass
class TrainConfig:
    batch_size: int = 16
    epochs: int = 50
    learning_rate: float = 3e-4
    weight_decay: float = 1e-4
    num_workers: int = 4
    amp: bool = True
    patience: int | None = 10
    grad_clip_norm: float | None = 1.0
    output_dir: str = "output"
    monitor: str = "iou"


@dataclass
class InferenceConfig:
    split: str = "test"
    year: int = 2025
    stride: int = 8
    threshold: float = 0.5
    output_dir: str = "output/predictions"


@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    inference: InferenceConfig = field(default_factory=InferenceConfig)


def _construct(cls: type[T], data: dict[str, Any] | None) -> T:
    data = data or {}
    allowed = {field.name for field in fields(cls)}
    unknown = sorted(set(data) - allowed)
    if unknown:
        raise ValueError(f"Unknown config keys for {cls.__name__}: {unknown}")
    return cls(**data)


def load_config(path: str | Path) -> Config:
    path = Path(path)
    with path.open("r") as f:
        raw = yaml.safe_load(f) or {}
    return Config(
        data=_construct(DataConfig, raw.get("data")),
        model=_construct(ModelConfig, raw.get("model")),
        train=_construct(TrainConfig, raw.get("train")),
        inference=_construct(InferenceConfig, raw.get("inference")),
    )


def config_to_dict(config: Config) -> dict[str, Any]:
    return asdict(config)


def ensure_path(path: str | Path) -> Path:
    return Path(path).expanduser().resolve()

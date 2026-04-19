"""Configuration objects for the deforestation training framework."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DataConfig:
    """Dataset and weak-label settings."""

    root: Path = Path("data/makeathon-challenge")
    split: str = "train"
    years: tuple[int, ...] = (2021, 2022, 2023, 2024, 2025)
    patch_size: int = 256
    patches_per_tile_year: int = 8
    include_aef_deltas: bool = True
    include_temporal_deltas: bool = True
    label_smoothing: float = 0.05
    conflict_threshold: float = 0.55
    low_agreement_weight: float = 0.25
    seed: int = 1337

    @property
    def aef_channels(self) -> int:
        # E_{Y-1}, E_Y, E_{Y+1}, E_Y - E_{Y-1}, E_{Y+1} - E_Y
        return 64 * (5 if self.include_aef_deltas else 3)


@dataclass(frozen=True)
class ModelConfig:
    """Model architecture settings."""

    aef_channels: int = 320
    temporal_channels: int = 26
    encoder_channels: tuple[int, int, int, int] = (96, 192, 384, 768)
    fusion_channels: int = 512
    attention_heads: int = 8
    temporal_layers: int = 2
    use_swin: bool = True
    pretrained_swin: bool = True
    swin_name: str = "swin_tiny_patch4_window7_224"
    clay_checkpoint: Path | None = None
    num_month_classes: int = 12


@dataclass(frozen=True)
class TrainConfig:
    """Training hyperparameters."""

    batch_size: int = 2
    epochs: int = 20
    learning_rate: float = 2e-4
    weight_decay: float = 1e-4
    num_workers: int = 4
    focal_alpha: float = 0.25
    focal_gamma: float = 2.0
    lambda_month: float = 0.25
    mu_consistency: float = 0.1
    amp: bool = True
    output_dir: Path = Path("outputs/deforestation")

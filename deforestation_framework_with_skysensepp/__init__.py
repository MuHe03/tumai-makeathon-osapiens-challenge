"""PyTorch framework for weakly supervised deforestation detection."""

from .config import DataConfig, ModelConfig, TrainConfig
from .model import DualBranchDeforestationModel
from .skysense_zero_shot import SkySenseS2ZeroShotSegmenter, SkySenseZeroShotResult

__all__ = [
    "DataConfig",
    "ModelConfig",
    "TrainConfig",
    "DualBranchDeforestationModel",
    "SkySenseS2ZeroShotSegmenter",
    "SkySenseZeroShotResult",
]

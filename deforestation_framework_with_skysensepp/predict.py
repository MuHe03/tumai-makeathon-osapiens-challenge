"""Sliding-window inference CLI for trained deforestation checkpoints."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import rasterio
import torch
from tqdm import tqdm

from .config import DataConfig, ModelConfig
from .dataset import TileInferenceDataset
from .model import DualBranchDeforestationModel


def _to_device(sample: dict[str, object], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    aef = sample["aef"].unsqueeze(0).to(device)
    temporal = sample["temporal"].unsqueeze(0).to(device)
    return aef, temporal


def _build_model_config(checkpoint: dict[str, object], dataset: TileInferenceDataset) -> ModelConfig:
    cfg = dict(checkpoint.get("model_config", {}))
    cfg["aef_channels"] = dataset.patch_dataset.aef_channels
    cfg["temporal_channels"] = dataset.patch_dataset.temporal_channels
    # For inference, checkpoint weights provide the trained parameters; avoid
    # downloading pretrained Swin weights again.
    cfg["pretrained_swin"] = False
    cfg["clay_checkpoint"] = None
    return ModelConfig(**cfg)


def predict(args: argparse.Namespace) -> None:
    device = torch.device(args.device)
    data_config = DataConfig(
        root=args.data_root,
        split=args.split,
        years=tuple(args.years),
        patch_size=args.patch_size,
        include_aef_deltas=True,
        include_temporal_deltas=True,
    )
    dataset = TileInferenceDataset(data_config, stride=args.stride)
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    model = DualBranchDeforestationModel(_build_model_config(checkpoint, dataset)).to(device)
    model.load_state_dict(checkpoint["model"], strict=True)
    model.eval()

    accumulators: dict[tuple[str, int], dict[str, object]] = {}
    with torch.no_grad():
        for sample in tqdm(dataset, desc="predict"):
            tile_id = str(sample["tile_id"])
            year = int(sample["year"])
            col, row, width, height = sample["window"]
            key = (tile_id, year)
            if key not in accumulators:
                with rasterio.open(sample["reference_path"]) as src:
                    accumulators[key] = {
                        "sum": np.zeros((src.height, src.width), dtype="float32"),
                        "count": np.zeros((src.height, src.width), dtype="float32"),
                        "profile": src.profile.copy(),
                    }

            aef, temporal = _to_device(sample, device)
            outputs = model(aef, temporal)
            prob = torch.sigmoid(outputs["year_logits"])[0, 0].cpu().numpy().astype("float32")
            acc = accumulators[key]
            acc["sum"][row : row + height, col : col + width] += prob[:height, :width]
            acc["count"][row : row + height, col : col + width] += 1.0

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for (tile_id, year), acc in accumulators.items():
        count = np.maximum(acc["count"], 1.0)
        prob = acc["sum"] / count
        profile = acc["profile"]
        profile.update(count=1, dtype="float32", nodata=0.0, compress="deflate")
        prob_path = args.output_dir / f"{tile_id}_{year}_prob.tif"
        with rasterio.open(prob_path, "w", **profile) as dst:
            dst.write(prob.astype("float32"), 1)

        binary_profile = profile.copy()
        binary_profile.update(dtype="uint8", nodata=0)
        binary_path = args.output_dir / f"{tile_id}_{year}_binary.tif"
        with rasterio.open(binary_path, "w", **binary_profile) as dst:
            dst.write((prob >= args.threshold).astype("uint8"), 1)


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run sliding-window deforestation inference")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path("data/makeathon-challenge"))
    parser.add_argument("--split", default="test", choices=["train", "test"])
    parser.add_argument("--years", type=int, nargs="+", default=[2021, 2022, 2023, 2024, 2025])
    parser.add_argument("--patch-size", type=int, default=256)
    parser.add_argument("--stride", type=int, default=128)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/deforestation/predictions"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser


def main() -> None:
    predict(build_argparser().parse_args())


if __name__ == "__main__":
    main()

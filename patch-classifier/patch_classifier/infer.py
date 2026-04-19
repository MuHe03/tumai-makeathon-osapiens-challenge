"""Inference entry point for full-tile probability rasters."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import rasterio
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from .config import load_config
from .dataset import InferencePatchDataset
from .model import MultimodalPatchClassifier
from .raster import full_grid, reference_s2_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run sliding-window inference.")
    parser.add_argument("--config", default="configs/resnet18_bilstm.yaml", help="Path to YAML config.")
    parser.add_argument("--checkpoint", required=True, help="Checkpoint path, usually outputs/best.pt.")
    parser.add_argument("--data-root", default=None, help="Override data root.")
    parser.add_argument("--split", default=None, help="Data split, default from config inference.split.")
    parser.add_argument("--year", type=int, default=None, help="Year to predict.")
    parser.add_argument("--stride", type=int, default=None, help="Center-pixel stride.")
    parser.add_argument("--tile", action="append", default=None, help="Limit to one tile; can be passed repeatedly.")
    parser.add_argument("--output-dir", default=None, help="Prediction output directory.")
    parser.add_argument("--write-binary", action="store_true", help="Also write thresholded uint8 rasters.")
    return parser.parse_args()


def move_inputs(batch: dict[str, object], device: torch.device) -> tuple[torch.Tensor, ...]:
    return (
        batch["s1"].to(device, non_blocking=True),  # type: ignore[index]
        batch["s2"].to(device, non_blocking=True),  # type: ignore[index]
        batch["aef"].to(device, non_blocking=True),  # type: ignore[index]
        batch["s1_mask"].to(device, non_blocking=True),  # type: ignore[index]
        batch["s2_mask"].to(device, non_blocking=True),  # type: ignore[index]
    )


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    if args.data_root is not None:
        config.data.root = args.data_root
    split = args.split or config.inference.split
    year = args.year if args.year is not None else config.inference.year
    stride = args.stride if args.stride is not None else config.inference.stride
    output_dir = Path(args.output_dir or config.inference.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset = InferencePatchDataset(
        config.data,
        config.model,
        split=split,
        year=year,
        stride=stride,
        tile_ids=args.tile,
    )
    if len(dataset) == 0:
        raise RuntimeError("No inference samples were indexed. Check split, year, tile, and data root.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MultimodalPatchClassifier(config.model).to(device)
    checkpoint = torch.load(args.checkpoint, map_location=device)
    state = checkpoint.get("model_state", checkpoint)
    model.load_state_dict(state)
    model.eval()

    maps: dict[str, np.ndarray] = {}
    profiles: dict[str, dict] = {}
    for tile_id in dataset.tile_ids:
        ref = reference_s2_path(config.data.root, split, tile_id, year)
        if ref is None:
            continue
        grid = full_grid(ref)
        maps[tile_id] = np.full((grid.height, grid.width), np.nan, dtype="float32")
        with rasterio.open(ref) as src:
            profile = src.profile.copy()
        profile.update(count=1, dtype="float32", nodata=np.nan)
        profiles[tile_id] = profile

    loader = DataLoader(
        dataset,
        batch_size=config.train.batch_size,
        shuffle=False,
        num_workers=config.train.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    with torch.no_grad():
        for batch in tqdm(loader, desc="infer"):
            logits = model(*move_inputs(batch, device))
            probs = torch.sigmoid(logits).detach().cpu().numpy().astype("float32")
            rows = batch["row"].numpy()  # type: ignore[index]
            cols = batch["col"].numpy()  # type: ignore[index]
            tile_ids = batch["tile_id"]  # type: ignore[index]
            for tile_id, row, col, prob in zip(tile_ids, rows, cols, probs):
                maps[str(tile_id)][int(row), int(col)] = float(prob)

    for tile_id, pred in maps.items():
        prob_path = output_dir / f"{tile_id}_{year}_prob.tif"
        with rasterio.open(prob_path, "w", **profiles[tile_id]) as dst:
            dst.write(pred, 1)
        print(f"wrote {prob_path}")
        if args.write_binary:
            binary = np.nan_to_num(pred >= config.inference.threshold, nan=False).astype("uint8")
            binary_profile = profiles[tile_id].copy()
            binary_profile.update(dtype="uint8", nodata=0)
            binary_path = output_dir / f"{tile_id}_{year}_binary.tif"
            with rasterio.open(binary_path, "w", **binary_profile) as dst:
                dst.write(binary, 1)
            print(f"wrote {binary_path}")


if __name__ == "__main__":
    main()

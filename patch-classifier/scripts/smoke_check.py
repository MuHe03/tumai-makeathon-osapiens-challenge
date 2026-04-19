"""Minimal data/model smoke check."""

from __future__ import annotations

import argparse

import torch
from torch.utils.data import DataLoader

from patch_classifier.config import load_config
from patch_classifier.dataset import PseudoLabelPatchDataset
from patch_classifier.model import MultimodalPatchClassifier
from patch_classifier.raster import load_tile_ids


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check one indexed batch and one model forward pass.")
    parser.add_argument("--config", default="configs/resnet18_bilstm.yaml")
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--year", type=int, default=2025)
    parser.add_argument("--samples", type=int, default=2)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    if args.data_root is not None:
        config.data.root = args.data_root
    config.data.years = [args.year]
    config.data.max_tiles = 1
    config.data.max_pos_per_tile_year = args.samples
    config.data.max_neg_per_tile_year = args.samples
    config.train.num_workers = 0

    tile_ids = load_tile_ids(config.data.root, config.data.split)[:1]
    dataset = PseudoLabelPatchDataset(
        config.data,
        config.model,
        tile_ids=tile_ids,
        training=False,
        max_samples=args.samples,
    )
    if len(dataset) == 0:
        raise RuntimeError("Smoke check indexed zero samples.")

    loader = DataLoader(dataset, batch_size=min(args.samples, len(dataset)), num_workers=0)
    batch = next(iter(loader))
    model = MultimodalPatchClassifier(config.model)
    with torch.no_grad():
        logits = model(batch["s1"], batch["s2"], batch["aef"], batch["s1_mask"], batch["s2_mask"])

    print(f"samples={len(dataset)}")
    print(f"s1={tuple(batch['s1'].shape)} s2={tuple(batch['s2'].shape)} aef={tuple(batch['aef'].shape)}")
    print(f"logits={tuple(logits.shape)}")


if __name__ == "__main__":
    main()

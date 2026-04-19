"""Build a preprocessed patch cache for training."""

from __future__ import annotations

import argparse
from pathlib import Path

from .cache import limit_samples, write_patch_cache
from .config import load_config
from .dataset import PseudoLabelPatchDataset
from .splits import split_tiles


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Preprocess raster patches into mmap tensor cache.")
    parser.add_argument("--config", default="configs/resnet18_bilstm.yaml", help="Path to YAML config.")
    parser.add_argument("--output-dir", default=None, help="Cache root. Defaults to data.cache_dir.")
    parser.add_argument("--splits", choices=("all", "train", "val"), default="all", help="Which cache split to build.")
    parser.add_argument("--batch-size", type=int, default=32, help="Preprocessing batch size.")
    parser.add_argument("--num-workers", type=int, default=8, help="Preprocessing workers.")
    parser.add_argument("--max-tiles", type=int, default=None, help="Debug limit for metadata tiles.")
    parser.add_argument("--max-train-samples", type=int, default=None, help="Debug limit for cached train base samples.")
    parser.add_argument("--max-val-samples", type=int, default=None, help="Debug limit for cached val samples.")
    parser.add_argument("--years", nargs="+", type=int, default=None, help="Override data.years for incremental preprocessing.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite an existing cache manifest.")
    return parser.parse_args()


def estimate_gib(sample_count: int, patch_size: int, s1_channels: int, s2_channels: int, aef_channels: int, dtype: str) -> float:
    itemsize = 2 if dtype == "float16" else 4
    pixels = patch_size * patch_size
    tensor_values = 12 * s1_channels * pixels + 12 * s2_channels * pixels + aef_channels * pixels
    mask_and_scalar_bytes = (24 + 3) * 4
    total_bytes = sample_count * (tensor_values * itemsize + mask_and_scalar_bytes)
    return total_bytes / (1024**3)


def build_split(
    *,
    name: str,
    config_path: str,
    output_dir: Path,
    batch_size: int,
    num_workers: int,
    max_tiles: int | None,
    max_samples: int | None,
    years: list[int] | None,
    overwrite: bool,
) -> None:
    config = load_config(config_path)
    if max_tiles is not None:
        config.data.max_tiles = max_tiles
    if years is not None:
        config.data.years = years
    train_tiles, val_tiles = split_tiles(config)
    if name == "train":
        tile_ids = train_tiles
        training = True
        seed = config.data.seed + 123
    else:
        tile_ids = val_tiles
        training = False
        seed = config.data.seed + 99991

    if not tile_ids:
        print(f"{name}: no tiles, skipping")
        return

    print(f"{name}: indexing {len(tile_ids)} tiles")
    source = PseudoLabelPatchDataset(
        config.data,
        config.model,
        tile_ids=tile_ids,
        training=training,
        max_samples=None,
    )
    samples = source.base_samples if training else source.samples
    samples = limit_samples(samples, max_samples, seed)
    pos = sum(1 for sample in samples if sample.label >= 0.5)
    neg = len(samples) - pos
    print(f"{name}: materializing {len(samples)} base samples | pos={pos} neg={neg}")
    print(
        f"{name}: estimated cache size {estimate_gib(len(samples), config.data.patch_size, config.model.s1_channels, config.model.s2_channels, config.model.aef_channels, config.data.cache_dtype):.2f} GiB"
    )

    write_patch_cache(
        output_dir / name,
        samples,
        config.data,
        config.model,
        training=training,
        batch_size=batch_size,
        num_workers=num_workers,
        overwrite=overwrite,
        desc=f"preprocess-{name}",
    )
    print(f"{name}: wrote {output_dir / name}")


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    output_dir = Path(args.output_dir or config.data.cache_dir)
    splits = ("train", "val") if args.splits == "all" else (args.splits,)
    for name in splits:
        build_split(
            name=name,
            config_path=args.config,
            output_dir=output_dir,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            max_tiles=args.max_tiles,
            max_samples=args.max_train_samples if name == "train" else args.max_val_samples,
            years=args.years,
            overwrite=args.overwrite,
        )


if __name__ == "__main__":
    main()

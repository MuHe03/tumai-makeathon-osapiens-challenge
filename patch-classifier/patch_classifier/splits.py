"""Train/validation tile split helpers."""

from __future__ import annotations

import numpy as np

from .config import Config
from .raster import load_tile_ids


def split_tiles(config: Config) -> tuple[list[str], list[str]]:
    tiles = load_tile_ids(config.data.root, config.data.split)
    if config.data.max_tiles is not None:
        tiles = tiles[: config.data.max_tiles]
    if config.data.val_tiles is not None:
        if len(config.data.val_tiles) == 0:
            return tiles, []
        requested_val = set(config.data.val_tiles)
        val_tiles = [tile for tile in tiles if tile in requested_val]
        train_tiles = [tile for tile in tiles if tile not in requested_val]
        if val_tiles and train_tiles:
            return train_tiles, val_tiles

    rng = np.random.default_rng(config.data.seed)
    rng.shuffle(tiles)
    if len(tiles) <= 1:
        return tiles, []
    if config.data.val_fraction <= 0:
        return tiles, []

    n_val = max(1, int(round(len(tiles) * config.data.val_fraction)))
    val_tiles = tiles[:n_val]
    train_tiles = tiles[n_val:]
    if not train_tiles:
        train_tiles, val_tiles = tiles, []
    return train_tiles, val_tiles

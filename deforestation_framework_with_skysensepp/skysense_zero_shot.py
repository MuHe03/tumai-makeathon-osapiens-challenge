"""SkySense++ Sentinel-2 zero-shot deforestation baseline."""

from __future__ import annotations

import math
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import matplotlib.pyplot as plt
import numpy as np
import rasterio
import torch
from rasterio.windows import Window
from scipy.ndimage import binary_fill_holes, gaussian_filter, label
from torch.nn import functional as F


DEFAULT_DATA_ROOT = Path("data/makeathon-challenge")
DEFAULT_BACKBONE_CHECKPOINT = Path(
    "SkySensePlusPlus/pretrained/skysensepp_release_s2.pth"
)
DEFAULT_SKYSENSE_FINETUNE_ROOT = Path("SkySensePlusPlus/finetune")

DEFAULT_REFERENCE_YEAR = 2020
DEFAULT_TARGET_YEARS = (2021, 2022, 2023, 2024, 2025)
DEFAULT_MODEL_BANDS = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10)

RED_BAND = 4
GREEN_BAND = 3
BLUE_BAND = 2
NIR_BAND = 8
SWIR2_BAND = 12


@dataclass(slots=True)
class SkySenseZeroShotResult:
    """Container returned by :class:`SkySenseS2ZeroShotSegmenter`."""

    tile_id: str
    split: str
    reference_year: int
    target_years: tuple[int, ...]
    score: np.ndarray
    binary: np.ndarray
    semantic_change: np.ndarray
    ndvi_drop: np.ndarray
    nbr_drop: np.ndarray
    forest_prior: np.ndarray
    reference_rgb: np.ndarray
    reference_profile: dict


def _ensure_skysense_finetune_path(root: Path) -> None:
    resolved = str(root.resolve())
    if resolved not in sys.path:
        sys.path.insert(0, resolved)


def _rescale_rgb(rgb: np.ndarray, p_lo: float = 2.0, p_hi: float = 98.0) -> np.ndarray:
    out = np.zeros_like(rgb, dtype=np.float32)
    for idx in range(rgb.shape[0]):
        band = rgb[idx]
        valid = np.isfinite(band) & (band > 0)
        if valid.any():
            lo, hi = np.percentile(band[valid], [p_lo, p_hi])
        else:
            lo, hi = 0.0, 1.0
        out[idx] = np.clip((band - lo) / (hi - lo + 1e-6), 0.0, 1.0)
    return np.moveaxis(out, 0, -1)


def _robust_rescale(
    array: np.ndarray,
    mask: np.ndarray | None = None,
    low_q: float = 0.50,
    high_q: float = 0.99,
) -> np.ndarray:
    valid = np.isfinite(array)
    if mask is not None:
        valid &= mask
    values = array[valid]
    if values.size == 0:
        return np.zeros_like(array, dtype=np.float32)
    lo = float(np.quantile(values, low_q))
    hi = float(np.quantile(values, high_q))
    if not math.isfinite(lo) or not math.isfinite(hi) or hi <= lo:
        return np.zeros_like(array, dtype=np.float32)
    return np.clip((array - lo) / (hi - lo + 1e-6), 0.0, 1.0).astype(np.float32)


def _remove_small_components(mask: np.ndarray, min_pixels: int) -> np.ndarray:
    if min_pixels <= 1:
        return mask.astype(bool)
    labels, num = label(mask.astype(np.uint8))
    if num == 0:
        return mask.astype(bool)
    keep = np.zeros(num + 1, dtype=bool)
    counts = np.bincount(labels.ravel(), minlength=num + 1)
    keep[np.where(counts >= min_pixels)[0]] = True
    keep[0] = False
    return keep[labels]


class SkySenseS2ZeroShotSegmenter:
    """Zero-shot deforestation detector built on the SkySense++ S2 backbone.

    The released checkpoint includes the Sentinel-2 ViT backbone but not the
    task-specific deforestation decoder. This baseline therefore uses the
    pretrained backbone as a semantic feature extractor and combines its change
    response with Sentinel-2 vegetation-loss cues.
    """

    def __init__(
        self,
        data_root: str | Path = DEFAULT_DATA_ROOT,
        checkpoint_path: str | Path = DEFAULT_BACKBONE_CHECKPOINT,
        skysense_finetune_root: str | Path = DEFAULT_SKYSENSE_FINETUNE_ROOT,
        device: str | torch.device | None = None,
        patch_size: int = 64,
        batch_size: int = 16,
        use_amp: bool = True,
        feature_months: Sequence[int] | None = None,
        model_band_indices: Sequence[int] = DEFAULT_MODEL_BANDS,
        s2_scale: float = 10000.0,
    ) -> None:
        self.data_root = Path(data_root)
        self.checkpoint_path = Path(checkpoint_path)
        self.skysense_finetune_root = Path(skysense_finetune_root)
        self.patch_size = int(patch_size)
        self.batch_size = int(batch_size)
        self.use_amp = bool(use_amp)
        self.feature_months = tuple(feature_months) if feature_months is not None else tuple(range(1, 13))
        self.model_band_indices = tuple(int(idx) for idx in model_band_indices)
        self.s2_scale = float(s2_scale)
        self.downsample = 4
        self.feature_channels = 1024

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)

        _ensure_skysense_finetune_path(self.skysense_finetune_root)
        from mmseg.models.backbones.vit import VisionTransformer

        self.model = VisionTransformer(
            img_size=(self.patch_size, self.patch_size),
            patch_size=self.downsample,
            in_channels=len(self.model_band_indices),
            embed_dims=self.feature_channels,
            num_layers=24,
            num_heads=16,
            mlp_ratio=4,
            out_indices=(23,),
            qkv_bias=True,
            drop_rate=0.1,
            attn_drop_rate=0.0,
            drop_path_rate=0.1,
            with_cls_token=False,
            output_cls_token=False,
            act_cfg=dict(type="GELU"),
            norm_cfg=dict(type="LN", eps=1e-6, requires_grad=True),
            norm_eval=False,
            interpolate_mode="bilinear",
            with_cp=False,
            init_cfg=dict(type="Pretrained", checkpoint=str(self.checkpoint_path)),
        )
        self.model.init_weights()
        self.model.to(self.device)
        self.model.eval()

    def _tile_dir(self, tile_id: str, split: str) -> Path:
        return self.data_root / "sentinel-2" / split / f"{tile_id}__s2_l2a"

    def _month_path(self, tile_id: str, split: str, year: int, month: int) -> Path | None:
        path = self._tile_dir(tile_id, split) / f"{tile_id}__s2_l2a_{year}_{month}.tif"
        return path if path.exists() else None

    def _month_paths(self, tile_id: str, split: str, year: int) -> list[Path | None]:
        return [self._month_path(tile_id, split, year, month) for month in range(1, 13)]

    def _reference_path(self, tile_id: str, split: str, reference_year: int) -> Path:
        for year in (reference_year, *DEFAULT_TARGET_YEARS):
            for path in self._month_paths(tile_id, split, year):
                if path is not None:
                    return path
        raise FileNotFoundError(f"No Sentinel-2 rasters found for tile {tile_id} in split {split}.")

    def _patch_plan(self, height: int, width: int) -> list[tuple[Window, int, int]]:
        plan: list[tuple[Window, int, int]] = []
        rows = list(range(0, height, self.patch_size))
        cols = list(range(0, width, self.patch_size))
        for row_idx, top in enumerate(rows):
            for col_idx, left in enumerate(cols):
                plan.append((Window(left, top, self.patch_size, self.patch_size), row_idx * 16, col_idx * 16))
        return plan

    def _read_model_patch(self, src: rasterio.DatasetReader, window: Window) -> np.ndarray:
        arr = src.read(
            self.model_band_indices,
            window=window,
            boundless=True,
            fill_value=0,
        ).astype(np.float32)
        arr = np.nan_to_num(arr / self.s2_scale, nan=0.0, posinf=0.0, neginf=0.0)
        return np.clip(arr, 0.0, 1.5)

    def _extract_patch_features(self, patches: np.ndarray) -> torch.Tensor:
        tensor = torch.from_numpy(patches).to(self.device, non_blocking=True)
        autocast_enabled = self.use_amp and self.device.type == "cuda"
        with torch.inference_mode():
            with torch.autocast(
                device_type=self.device.type,
                dtype=torch.bfloat16,
                enabled=autocast_enabled,
            ):
                feats = self.model(tensor)[-1]
        return F.normalize(feats.float(), dim=1)

    def _build_reference_features(
        self,
        month_paths: Iterable[Path | None],
        patch_plan: list[tuple[Window, int, int]],
        grid_shape: tuple[int, int],
    ) -> np.ndarray:
        grid_h, grid_w = grid_shape
        feature_sum = np.zeros((self.feature_channels, grid_h, grid_w), dtype=np.float32)
        feature_count = np.zeros((grid_h, grid_w), dtype=np.float32)

        usable_paths = [path for month, path in enumerate(month_paths, start=1) if path is not None and month in self.feature_months]
        if not usable_paths:
            raise FileNotFoundError("Reference year has no usable Sentinel-2 months for zero-shot extraction.")

        for path in usable_paths:
            with rasterio.open(path) as src:
                for start in range(0, len(patch_plan), self.batch_size):
                    chunk = patch_plan[start : start + self.batch_size]
                    patches = np.stack([self._read_model_patch(src, window) for window, _, _ in chunk], axis=0)
                    feats = self._extract_patch_features(patches).cpu().numpy()
                    for feat, (_, grid_top, grid_left) in zip(feats, chunk):
                        feature_sum[:, grid_top : grid_top + 16, grid_left : grid_left + 16] += feat
                        feature_count[grid_top : grid_top + 16, grid_left : grid_left + 16] += 1.0

        reference = feature_sum / np.maximum(feature_count[None, ...], 1.0)
        reference = reference / np.maximum(np.linalg.norm(reference, axis=0, keepdims=True), 1e-6)
        return reference.astype(np.float32)

    def _build_semantic_change(
        self,
        tile_id: str,
        split: str,
        target_years: Sequence[int],
        patch_plan: list[tuple[Window, int, int]],
        grid_shape: tuple[int, int],
        reference_features: np.ndarray,
    ) -> np.ndarray:
        grid_h, grid_w = grid_shape
        semantic_max = np.zeros((grid_h, grid_w), dtype=np.float32)

        for year in target_years:
            month_paths = self._month_paths(tile_id, split, year)
            usable_paths = [
                path
                for month, path in enumerate(month_paths, start=1)
                if path is not None and month in self.feature_months
            ]
            for path in usable_paths:
                with rasterio.open(path) as src:
                    for start in range(0, len(patch_plan), self.batch_size):
                        chunk = patch_plan[start : start + self.batch_size]
                        patches = np.stack(
                            [self._read_model_patch(src, window) for window, _, _ in chunk],
                            axis=0,
                        )
                        feat_batch = self._extract_patch_features(patches)
                        ref_batch = np.stack(
                            [
                                reference_features[:, grid_top : grid_top + 16, grid_left : grid_left + 16]
                                for _, grid_top, grid_left in chunk
                            ],
                            axis=0,
                        )
                        ref_batch_t = torch.from_numpy(ref_batch).to(self.device, non_blocking=True)
                        dist = 1.0 - F.cosine_similarity(feat_batch, ref_batch_t, dim=1)
                        dist_np = dist.cpu().numpy().astype(np.float32)
                        for dist_patch, (_, grid_top, grid_left) in zip(dist_np, chunk):
                            current = semantic_max[grid_top : grid_top + 16, grid_left : grid_left + 16]
                            semantic_max[grid_top : grid_top + 16, grid_left : grid_left + 16] = np.maximum(current, dist_patch)

        return semantic_max

    def _year_spectral_summary(
        self,
        tile_id: str,
        split: str,
        year: int,
        include_rgb: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        ndvi_stack = []
        nbr_stack = []
        rgb_stack = []
        for path in self._month_paths(tile_id, split, year):
            if path is None:
                continue
            with rasterio.open(path) as src:
                red = src.read(RED_BAND).astype(np.float32)
                nir = src.read(NIR_BAND).astype(np.float32)
                swir = src.read(min(SWIR2_BAND, src.count)).astype(np.float32)
                valid = (red > 0) & (nir > 0) & np.isfinite(red) & np.isfinite(nir)
                ndvi = np.full(red.shape, np.nan, dtype=np.float32)
                ndvi[valid] = (nir[valid] - red[valid]) / (nir[valid] + red[valid] + 1e-6)
                nbr = np.full(red.shape, np.nan, dtype=np.float32)
                nbr[valid] = (nir[valid] - swir[valid]) / (nir[valid] + swir[valid] + 1e-6)
                ndvi_stack.append(ndvi)
                nbr_stack.append(nbr)

                if include_rgb:
                    rgb = src.read((RED_BAND, GREEN_BAND, BLUE_BAND)).astype(np.float32)
                    rgb_stack.append(rgb)

        if not ndvi_stack:
            raise FileNotFoundError(f"No Sentinel-2 observations found for {tile_id} {year}.")

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            ndvi_year = np.nanmedian(np.stack(ndvi_stack, axis=0), axis=0).astype(np.float32)
            nbr_year = np.nanmedian(np.stack(nbr_stack, axis=0), axis=0).astype(np.float32)
        ndvi_year = np.nan_to_num(ndvi_year, nan=0.0)
        nbr_year = np.nan_to_num(nbr_year, nan=0.0)

        rgb_year = None
        if include_rgb and rgb_stack:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=RuntimeWarning)
                rgb_year = _rescale_rgb(np.nanmedian(np.stack(rgb_stack, axis=0), axis=0))

        return ndvi_year, nbr_year, rgb_year

    def predict_tile(
        self,
        tile_id: str,
        split: str = "train",
        reference_year: int = DEFAULT_REFERENCE_YEAR,
        target_years: Sequence[int] = DEFAULT_TARGET_YEARS,
        score_threshold: float = 0.58,
        gaussian_sigma: float = 1.0,
        min_component_pixels: int = 8,
    ) -> SkySenseZeroShotResult:
        reference_path = self._reference_path(tile_id, split, reference_year)
        with rasterio.open(reference_path) as src:
            height, width = src.height, src.width
            profile = src.profile.copy()

        patch_plan = self._patch_plan(height, width)
        grid_shape = (
            math.ceil(height / self.patch_size) * 16,
            math.ceil(width / self.patch_size) * 16,
        )
        feature_h = math.ceil(height / self.downsample)
        feature_w = math.ceil(width / self.downsample)

        reference_features = self._build_reference_features(
            self._month_paths(tile_id, split, reference_year),
            patch_plan,
            grid_shape,
        )
        semantic_change = self._build_semantic_change(
            tile_id=tile_id,
            split=split,
            target_years=tuple(int(year) for year in target_years),
            patch_plan=patch_plan,
            grid_shape=grid_shape,
            reference_features=reference_features,
        )[:feature_h, :feature_w]

        semantic_change = (
            F.interpolate(
                torch.from_numpy(semantic_change)[None, None, ...],
                size=(height, width),
                mode="bilinear",
                align_corners=False,
            )[0, 0]
            .cpu()
            .numpy()
            .astype(np.float32)
        )

        ref_ndvi, ref_nbr, ref_rgb = self._year_spectral_summary(
            tile_id, split, reference_year, include_rgb=True
        )
        min_future_ndvi = np.full_like(ref_ndvi, np.inf, dtype=np.float32)
        min_future_nbr = np.full_like(ref_nbr, np.inf, dtype=np.float32)

        for year in target_years:
            year_ndvi, year_nbr, _ = self._year_spectral_summary(tile_id, split, int(year))
            min_future_ndvi = np.minimum(min_future_ndvi, year_ndvi)
            min_future_nbr = np.minimum(min_future_nbr, year_nbr)

        ndvi_drop = np.clip(ref_ndvi - min_future_ndvi, 0.0, None).astype(np.float32)
        nbr_drop = np.clip(ref_nbr - min_future_nbr, 0.0, None).astype(np.float32)

        forest_mask = (ref_ndvi > 0.0) & np.isfinite(ref_ndvi)
        forest_ndvi = _robust_rescale(ref_ndvi, mask=forest_mask, low_q=0.45, high_q=0.95)
        forest_nbr = _robust_rescale(ref_nbr, mask=forest_mask, low_q=0.45, high_q=0.95)
        forest_prior = np.sqrt(np.clip(forest_ndvi * forest_nbr, 0.0, 1.0)).astype(np.float32)

        semantic_norm = _robust_rescale(
            semantic_change,
            mask=forest_prior > 0.10,
            low_q=0.50,
            high_q=0.99,
        )
        ndvi_norm = _robust_rescale(
            ndvi_drop,
            mask=forest_prior > 0.10,
            low_q=0.60,
            high_q=0.995,
        )
        nbr_norm = _robust_rescale(
            nbr_drop,
            mask=forest_prior > 0.10,
            low_q=0.60,
            high_q=0.995,
        )

        score = forest_prior * (0.55 * semantic_norm + 0.25 * ndvi_norm + 0.20 * nbr_norm)
        score = np.nan_to_num(score, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        if gaussian_sigma > 0:
            score = gaussian_filter(score, sigma=float(gaussian_sigma)).astype(np.float32)
        score = np.clip(score, 0.0, 1.0)

        binary = score >= float(score_threshold)
        binary = binary_fill_holes(binary)
        binary = _remove_small_components(binary, int(min_component_pixels))

        return SkySenseZeroShotResult(
            tile_id=tile_id,
            split=split,
            reference_year=int(reference_year),
            target_years=tuple(int(year) for year in target_years),
            score=score,
            binary=binary.astype(np.uint8),
            semantic_change=semantic_change,
            ndvi_drop=ndvi_drop,
            nbr_drop=nbr_drop,
            forest_prior=forest_prior,
            reference_rgb=ref_rgb if ref_rgb is not None else np.zeros((height, width, 3), dtype=np.float32),
            reference_profile=profile,
        )

    @staticmethod
    def write_raster(
        result: SkySenseZeroShotResult,
        output_path: str | Path,
        kind: str = "binary",
    ) -> Path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        profile = result.reference_profile.copy()
        if kind == "binary":
            profile.update(count=1, dtype="uint8", nodata=0, compress="deflate")
            array = result.binary.astype(np.uint8)
        elif kind == "score":
            profile.update(count=1, dtype="float32", nodata=0.0, compress="deflate")
            array = result.score.astype(np.float32)
        else:
            raise ValueError("kind must be 'binary' or 'score'.")
        with rasterio.open(output_path, "w", **profile) as dst:
            dst.write(array, 1)
        return output_path

    @staticmethod
    def plot_prediction(
        result: SkySenseZeroShotResult,
        figsize: tuple[float, float] = (18.0, 6.0),
    ):
        fig, axes = plt.subplots(1, 4, figsize=figsize)

        axes[0].imshow(result.reference_rgb)
        axes[0].set_title(f"Sentinel-2 RGB ({result.reference_year})")
        axes[0].axis("off")

        axes[1].imshow(result.semantic_change, cmap="magma")
        axes[1].set_title("SkySense++ semantic change")
        axes[1].axis("off")

        axes[2].imshow(result.score, cmap="inferno", vmin=0.0, vmax=1.0)
        axes[2].set_title("Zero-shot score")
        axes[2].axis("off")

        axes[3].imshow(result.reference_rgb)
        overlay = np.ma.masked_where(result.binary == 0, result.binary)
        axes[3].imshow(overlay, cmap="autumn", alpha=0.55, interpolation="nearest")
        axes[3].set_title("Binary prediction")
        axes[3].axis("off")

        fig.tight_layout()
        return fig, axes


__all__ = [
    "SkySenseS2ZeroShotSegmenter",
    "SkySenseZeroShotResult",
]

"""Preprocessed patch cache for faster training."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from .config import DataConfig, ModelConfig
from .dataset import PatchReader, PatchSample


CACHE_VERSION = 1
TENSOR_KEYS = ("s1", "s2", "aef", "s1_mask", "s2_mask")


class _MaterializePatchDataset(Dataset):
    def __init__(self, samples: list[PatchSample], data: DataConfig, model: ModelConfig) -> None:
        self.samples = samples
        self.reader = PatchReader(data.root, data.split, data, model)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, object]:
        return self.reader.read(self.samples[index], rng=None, augment=False)


def _storage_dtype(name: str) -> np.dtype:
    dtype = np.dtype(name)
    if dtype not in (np.dtype("float16"), np.dtype("float32")):
        raise ValueError(f"cache_dtype must be float16 or float32, got {name!r}")
    return dtype


def _sample_record(sample: PatchSample) -> dict[str, object]:
    return {
        "tile_id": sample.tile_id,
        "year": sample.year,
        "row": sample.row,
        "col": sample.col,
        "label": sample.label,
        "pseudo_score": sample.pseudo_score,
        "sample_weight": sample.sample_weight,
        "reference_path": sample.reference_path,
    }


def _positive_negative_counts(labels: np.ndarray) -> tuple[int, int]:
    pos = int((labels >= 0.5).sum())
    neg = int((labels < 0.5).sum())
    return pos, neg


def write_patch_cache(
    cache_dir: str | Path,
    samples: list[PatchSample],
    data: DataConfig,
    model: ModelConfig,
    *,
    training: bool,
    batch_size: int,
    num_workers: int,
    overwrite: bool = False,
    desc: str = "cache",
) -> None:
    cache_dir = Path(cache_dir)
    manifest_path = cache_dir / "manifest.json"
    if manifest_path.exists() and not overwrite:
        raise FileExistsError(f"{manifest_path} already exists. Pass --overwrite to rebuild it.")

    cache_dir.mkdir(parents=True, exist_ok=True)
    n_samples = len(samples)
    patch_size = int(data.patch_size)
    dtype = _storage_dtype(data.cache_dtype)

    shapes = {
        "s1": (n_samples, 12, int(model.s1_channels), patch_size, patch_size),
        "s2": (n_samples, 12, int(model.s2_channels), patch_size, patch_size),
        "aef": (n_samples, int(model.aef_channels), patch_size, patch_size),
        "s1_mask": (n_samples, 12),
        "s2_mask": (n_samples, 12),
        "label": (n_samples,),
        "pseudo_score": (n_samples,),
        "sample_weight": (n_samples,),
    }
    arrays = {
        "s1": np.lib.format.open_memmap(cache_dir / "s1.npy", mode="w+", dtype=dtype, shape=shapes["s1"]),
        "s2": np.lib.format.open_memmap(cache_dir / "s2.npy", mode="w+", dtype=dtype, shape=shapes["s2"]),
        "aef": np.lib.format.open_memmap(cache_dir / "aef.npy", mode="w+", dtype=dtype, shape=shapes["aef"]),
        "s1_mask": np.lib.format.open_memmap(cache_dir / "s1_mask.npy", mode="w+", dtype=np.float32, shape=shapes["s1_mask"]),
        "s2_mask": np.lib.format.open_memmap(cache_dir / "s2_mask.npy", mode="w+", dtype=np.float32, shape=shapes["s2_mask"]),
        "label": np.lib.format.open_memmap(cache_dir / "label.npy", mode="w+", dtype=np.float32, shape=shapes["label"]),
        "pseudo_score": np.lib.format.open_memmap(cache_dir / "pseudo_score.npy", mode="w+", dtype=np.float32, shape=shapes["pseudo_score"]),
        "sample_weight": np.lib.format.open_memmap(cache_dir / "sample_weight.npy", mode="w+", dtype=np.float32, shape=shapes["sample_weight"]),
    }

    materialize_dataset = _MaterializePatchDataset(samples, data, model)
    loader = DataLoader(
        materialize_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False,
        drop_last=False,
    )

    offset = 0
    for batch in tqdm(loader, desc=desc):
        count = int(batch["label"].shape[0])  # type: ignore[index]
        end = offset + count
        for key in TENSOR_KEYS:
            value = batch[key]  # type: ignore[index]
            if isinstance(value, torch.Tensor):
                value = value.numpy()
            arrays[key][offset:end] = np.asarray(value, dtype=arrays[key].dtype)
        arrays["label"][offset:end] = np.asarray(batch["label"], dtype=np.float32)  # type: ignore[index]
        arrays["pseudo_score"][offset:end] = np.asarray(batch["pseudo_score"], dtype=np.float32)  # type: ignore[index]
        arrays["sample_weight"][offset:end] = np.asarray(batch["sample_weight"], dtype=np.float32)  # type: ignore[index]
        offset = end

    for array in arrays.values():
        array.flush()

    labels = np.asarray(arrays["label"])
    pos, neg = _positive_negative_counts(labels)
    with (cache_dir / "samples.jsonl").open("w") as f:
        for sample in samples:
            f.write(json.dumps(_sample_record(sample)) + "\n")

    manifest = {
        "version": CACHE_VERSION,
        "training": bool(training),
        "split": data.split,
        "sample_count": n_samples,
        "positive_count": pos,
        "negative_count": neg,
        "cache_dtype": str(dtype),
        "patch_size": patch_size,
        "years": list(data.years),
        "tile_ids": sorted({sample.tile_id for sample in samples}),
        "s1_channels": int(model.s1_channels),
        "s2_channels": int(model.s2_channels),
        "aef_channels": int(model.aef_channels),
        "tensor_files": {key: f"{key}.npy" for key in arrays},
    }
    with manifest_path.open("w") as f:
        json.dump(manifest, f, indent=2)


class CachedPatchDataset(Dataset):
    """Patch dataset backed by preprocessed mmap arrays."""

    def __init__(
        self,
        data: DataConfig,
        model: ModelConfig,
        cache_dir: str | Path,
        *,
        training: bool,
        max_samples: int | None = None,
    ) -> None:
        self.data = data
        self.model = model
        self.cache_dir = Path(cache_dir)
        self.training = training
        self.max_samples = max_samples
        self.current_epoch = 0
        self._arrays: dict[str, np.ndarray] | None = None

        manifest_path = self.cache_dir / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(
                f"Missing patch cache at {manifest_path}. Run `python -m patch_classifier.preprocess` first."
            )
        with manifest_path.open("r") as f:
            self.manifest = json.load(f)
        self._validate_manifest()

        self.labels = np.load(self.cache_dir / "label.npy").astype("float32")
        self.pseudo_scores = np.load(self.cache_dir / "pseudo_score.npy").astype("float32")
        self.sample_weights = np.load(self.cache_dir / "sample_weight.npy").astype("float32")
        self.base_indices = np.arange(int(self.manifest["sample_count"]), dtype=np.int64)
        self.positive_indices = self.base_indices[self.labels >= 0.5]
        self.negative_indices = self.base_indices[self.labels < 0.5]

        if self.training:
            self.indices = np.empty(0, dtype=np.int64)
            self.set_epoch(0)
        else:
            rng = np.random.default_rng(self.data.seed + 99991)
            self.indices = self._limit_indices(rng, self.base_indices, self.max_samples)

    def __getstate__(self) -> dict[str, object]:
        state = self.__dict__.copy()
        state["_arrays"] = None
        return state

    def __len__(self) -> int:
        return int(len(self.indices))

    def __getitem__(self, index: int) -> dict[str, object]:
        cache_index = int(self.indices[index])
        arrays = self._open_arrays()
        s1 = self._read_array(arrays["s1"], cache_index)
        s2 = self._read_array(arrays["s2"], cache_index)
        aef = self._read_array(arrays["aef"], cache_index)

        if self.training and self.labels[cache_index] >= 0.5:
            rng = np.random.default_rng(self.data.seed + self.current_epoch * 100003 + index * 104729)
            s1, s2, aef = PatchReader._augment(rng, s1, s2, aef)

        return {
            "s1": torch.from_numpy(np.ascontiguousarray(s1)),
            "s2": torch.from_numpy(np.ascontiguousarray(s2)),
            "aef": torch.from_numpy(np.ascontiguousarray(aef)),
            "s1_mask": torch.from_numpy(self._read_array(arrays["s1_mask"], cache_index)),
            "s2_mask": torch.from_numpy(self._read_array(arrays["s2_mask"], cache_index)),
            "label": torch.tensor(float(self.labels[cache_index]), dtype=torch.float32),
            "pseudo_score": torch.tensor(float(self.pseudo_scores[cache_index]), dtype=torch.float32),
            "sample_weight": torch.tensor(float(self.sample_weights[cache_index]), dtype=torch.float32),
            "cache_index": cache_index,
        }

    def class_counts(self) -> tuple[int, int]:
        return _positive_negative_counts(self.labels[self.indices])

    def base_class_counts(self) -> tuple[int, int]:
        return _positive_negative_counts(self.labels[self.base_indices])

    def set_epoch(self, epoch: int) -> None:
        self.current_epoch = int(epoch)
        if not self.training:
            return

        rng = np.random.default_rng(self.data.seed + self.current_epoch * 100003 + 17)
        if len(self.positive_indices) == 0 or len(self.negative_indices) == 0:
            self.indices = self._limit_indices(rng, self.base_indices, self.max_samples)
            return

        target_pos = max(1, int(round(len(self.positive_indices) * float(self.data.positive_oversample_factor))))
        pos_indices = self._positive_repeat_indices(rng, self.positive_indices, target_pos)
        neg_indices = rng.choice(
            self.negative_indices,
            size=target_pos,
            replace=len(self.negative_indices) < target_pos,
        )
        self.indices = self._limit_balanced_epoch_indices(rng, pos_indices, neg_indices, self.max_samples)
        rng.shuffle(self.indices)

    def _open_arrays(self) -> dict[str, np.ndarray]:
        if self._arrays is None:
            self._arrays = {
                key: np.load(self.cache_dir / f"{key}.npy", mmap_mode="r")
                for key in TENSOR_KEYS
            }
        return self._arrays

    @staticmethod
    def _read_array(array: np.ndarray, index: int) -> np.ndarray:
        value = np.asarray(array[index])
        if value.dtype != np.float32:
            return value.astype("float32")
        return value.copy()

    def _validate_manifest(self) -> None:
        if int(self.manifest.get("version", -1)) != CACHE_VERSION:
            raise ValueError(f"Unsupported cache version in {self.cache_dir}: {self.manifest.get('version')}")
        expected = {
            "patch_size": int(self.data.patch_size),
            "s1_channels": int(self.model.s1_channels),
            "s2_channels": int(self.model.s2_channels),
            "aef_channels": int(self.model.aef_channels),
        }
        mismatches = {
            key: (expected_value, self.manifest.get(key))
            for key, expected_value in expected.items()
            if self.manifest.get(key) != expected_value
        }
        if mismatches:
            raise ValueError(f"Cache/config mismatch for {self.cache_dir}: {mismatches}")

    @staticmethod
    def _limit_indices(
        rng: np.random.Generator,
        indices: np.ndarray,
        limit: int | None,
    ) -> np.ndarray:
        if limit is None or len(indices) <= limit:
            return indices.copy()
        return rng.choice(indices, size=limit, replace=False).astype(np.int64)

    @staticmethod
    def _positive_repeat_indices(
        rng: np.random.Generator,
        indices: np.ndarray,
        target: int,
    ) -> np.ndarray:
        count = len(indices)
        repeats = target // count
        remainder = target % count
        parts: list[np.ndarray] = []
        if repeats:
            parts.append(np.tile(indices, repeats))
        if remainder:
            parts.append(rng.choice(indices, size=remainder, replace=False))
        repeated = np.concatenate(parts) if parts else np.empty(0, dtype=np.int64)
        rng.shuffle(repeated)
        return repeated.astype(np.int64)

    @staticmethod
    def _limit_balanced_epoch_indices(
        rng: np.random.Generator,
        positives: np.ndarray,
        negatives: np.ndarray,
        limit: int | None,
    ) -> np.ndarray:
        if limit is None or len(positives) + len(negatives) <= limit:
            return np.concatenate([positives, negatives]).astype(np.int64)
        per_class = max(1, limit // 2)
        pos_count = min(per_class, len(positives))
        neg_count = min(per_class, len(negatives))
        pos_idx = rng.choice(len(positives), size=pos_count, replace=False)
        neg_idx = rng.choice(len(negatives), size=neg_count, replace=False)
        limited = [positives[pos_idx], negatives[neg_idx]]
        current = pos_count + neg_count
        if current < limit:
            remaining = np.concatenate([positives, negatives])
            extra_count = min(limit - current, len(remaining))
            extra_idx = rng.choice(len(remaining), size=extra_count, replace=False)
            limited.append(remaining[extra_idx])
        return np.concatenate(limited).astype(np.int64)


class MultiCachedPatchDataset(Dataset):
    """Dataset wrapper for multiple independently materialized cache roots."""

    def __init__(self, datasets: list[CachedPatchDataset]) -> None:
        if not datasets:
            raise ValueError("MultiCachedPatchDataset requires at least one dataset.")
        self.datasets = datasets
        self._offsets = np.cumsum([0] + [len(dataset) for dataset in self.datasets])

    def __len__(self) -> int:
        return int(self._offsets[-1])

    def __getitem__(self, index: int) -> dict[str, object]:
        dataset_idx = int(np.searchsorted(self._offsets, index, side="right") - 1)
        local_index = int(index - self._offsets[dataset_idx])
        return self.datasets[dataset_idx][local_index]

    def class_counts(self) -> tuple[int, int]:
        counts = [dataset.class_counts() for dataset in self.datasets]
        return sum(pos for pos, _ in counts), sum(neg for _, neg in counts)

    def base_class_counts(self) -> tuple[int, int]:
        counts = [dataset.base_class_counts() for dataset in self.datasets]
        return sum(pos for pos, _ in counts), sum(neg for _, neg in counts)

    def set_epoch(self, epoch: int) -> None:
        for dataset in self.datasets:
            dataset.set_epoch(epoch)
        self._offsets = np.cumsum([0] + [len(dataset) for dataset in self.datasets])


def limit_samples(
    samples: Iterable[PatchSample],
    limit: int | None,
    seed: int,
) -> list[PatchSample]:
    samples = list(samples)
    if limit is None or len(samples) <= limit:
        return samples
    rng = np.random.default_rng(seed)
    chosen = rng.choice(len(samples), size=limit, replace=False)
    return [samples[int(idx)] for idx in chosen]

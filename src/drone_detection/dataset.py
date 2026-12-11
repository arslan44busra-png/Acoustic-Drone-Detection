"""PyTorch datasets and train/validation/test DataLoader construction."""

from __future__ import annotations

import random
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from .augmentation import AugmentationConfig, augment_waveform, spec_augment
from .features import FeatureCache, FeatureConfig, FeatureNormalizer, extract_features
from .preprocessing import load_audio
from .splits import read_jsonl


def _read_records(manifest: str | Path | Sequence[Mapping[str, object]]) -> list[dict[str, object]]:
    if isinstance(manifest, (str, Path)):
        return read_jsonl(manifest)
    return [dict(row) for row in manifest]


class AudioFeatureDataset(Dataset[tuple[Tensor, Tensor]]):
    """Load pre-segmented audio, cache features, and emit CNN-ready tensors."""

    def __init__(
        self,
        manifest: str | Path | Sequence[Mapping[str, object]],
        cache_dir: str | Path,
        feature_config: FeatureConfig | None = None,
        normalizer: FeatureNormalizer | None = None,
        waveform_augmentation: AugmentationConfig | None = None,
        use_specaugment: bool = False,
        sample_rate: int = 16_000,
    ) -> None:
        self.records = _read_records(manifest)
        self.feature_config = feature_config or FeatureConfig()
        self.cache = FeatureCache(cache_dir, self.feature_config)
        self.normalizer = normalizer
        self.waveform_augmentation = waveform_augmentation or AugmentationConfig(enabled=False)
        self.use_specaugment = use_specaugment
        self.sample_rate = sample_rate
        for row in self.records:
            if "segment_path" not in row and "audio_path" not in row:
                raise ValueError("Each manifest record needs segment_path or audio_path")
            if "label" not in row:
                raise ValueError("Each manifest record needs an integer label")

    def __len__(self) -> int:
        return len(self.records)

    def _audio_path(self, index: int) -> Path:
        row = self.records[index]
        return Path(str(row.get("segment_path") or row["audio_path"]))

    def raw_feature(self, index: int) -> Tensor:
        """Return a cached, unnormalized feature matrix for one record."""
        audio_path = self._audio_path(index)

        def compute() -> Tensor:
            audio = load_audio(audio_path, target_sample_rate=self.sample_rate)
            return extract_features(audio.waveform, self.feature_config)

        return self.cache.get_or_compute(audio_path, compute)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        record = self.records[index]
        if self.waveform_augmentation.enabled:
            audio = load_audio(self._audio_path(index), target_sample_rate=self.sample_rate)
            waveform = augment_waveform(audio.waveform, self.sample_rate, self.waveform_augmentation)
            feature = extract_features(waveform, self.feature_config)
        else:
            feature = self.raw_feature(index)
        if self.normalizer is not None:
            feature = self.normalizer.transform(feature)
        if self.use_specaugment:
            feature = spec_augment(
                feature,
                self.waveform_augmentation.specaugment_frequency_mask,
                self.waveform_augmentation.specaugment_time_mask,
            )
        feature = torch.nan_to_num(feature, nan=0.0, posinf=0.0, neginf=0.0).unsqueeze(0)
        label = torch.tensor(float(record["label"]), dtype=torch.float32)
        return feature, label


@dataclass
class DataLoaderBundle:
    """The three data loaders and train-only feature normalizer."""

    train: DataLoader
    validation: DataLoader
    test: DataLoader
    normalizer: FeatureNormalizer


def _seed_worker(worker_id: int) -> None:
    seed = torch.initial_seed() % (2**32)
    np.random.seed(seed)
    random.seed(seed)


def make_dataloaders(
    train_manifest: str | Path | Sequence[Mapping[str, object]],
    validation_manifest: str | Path | Sequence[Mapping[str, object]],
    test_manifest: str | Path | Sequence[Mapping[str, object]],
    cache_dir: str | Path,
    feature_config: FeatureConfig | None = None,
    batch_size: int = 64,
    seed: int = 42,
    num_workers: int = 0,
    normalizer_path: str | Path | None = None,
    augmentation: AugmentationConfig | None = None,
) -> DataLoaderBundle:
    """Create loaders and fit Z-score parameters from training rows only."""
    if batch_size <= 0 or num_workers < 0:
        raise ValueError("batch_size must be positive and num_workers non-negative")
    feature_config = feature_config or FeatureConfig()
    train_data = AudioFeatureDataset(
        train_manifest, cache_dir, feature_config, waveform_augmentation=augmentation,
    )
    training_hash = hashlib.sha256("".join(
        train_data.cache.audio_hash(train_data._audio_path(index)) for index in range(len(train_data))
    ).encode()).hexdigest()
    normalizer = None
    if normalizer_path is not None and Path(normalizer_path).exists():
        try:
            normalizer = FeatureNormalizer.load(
                normalizer_path,
                expected_config=feature_config,
                expected_training_data_hash=training_hash,
            )
        except ValueError:
            # Stale statistics are not reused; recompute against current train rows.
            normalizer = None
    if normalizer is None:
        normalizer = FeatureNormalizer.fit(train_data.raw_feature(i) for i in range(len(train_data)))
        if normalizer_path is not None:
            normalizer.save(normalizer_path, config=feature_config, training_data_hash=training_hash)
    train_data.normalizer = normalizer
    train_data.use_specaugment = bool(augmentation and augmentation.enabled)
    validation_data = AudioFeatureDataset(validation_manifest, cache_dir, feature_config, normalizer)
    test_data = AudioFeatureDataset(test_manifest, cache_dir, feature_config, normalizer)

    generator = torch.Generator().manual_seed(seed)
    common = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": torch.cuda.is_available(),
        "worker_init_fn": _seed_worker,
        "persistent_workers": num_workers > 0,
    }
    return DataLoaderBundle(
        train=DataLoader(train_data, shuffle=True, generator=generator, **common),
        validation=DataLoader(validation_data, shuffle=False, **common),
        test=DataLoader(test_data, shuffle=False, **common),
        normalizer=normalizer,
    )

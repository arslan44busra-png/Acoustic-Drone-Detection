from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

from drone_detection.augmentation import AugmentationConfig
from drone_detection.dataset import AudioFeatureDataset, make_dataloaders
from drone_detection.features import FeatureConfig
from drone_detection.splits import SPLIT_NAMES, split_records, validate_no_group_overlap


def _write_tone(path: Path, frequency: float) -> None:
    sample_rate = 16_000
    time = np.arange(sample_rate // 2, dtype=np.float32) / sample_rate
    sf.write(path, 0.2 * np.sin(2 * np.pi * frequency * time), sample_rate)


def test_split_records_groups_byte_identical_audio(tmp_path: Path) -> None:
    records = []
    for index in range(30):
        path = tmp_path / f"audio_{index}.wav"
        _write_tone(path, 300 + index * 20)
        records.append({"audio_path": str(path), "label": index % 2, "sample_id": str(index)})

    # A copied file with a different path and ID must remain in its source split.
    duplicate = tmp_path / "duplicate.wav"
    duplicate.write_bytes(Path(records[0]["audio_path"]).read_bytes())
    records.append({"audio_path": str(duplicate), "label": 0, "sample_id": "duplicate"})

    splits = split_records(records, seed=17)
    validate_no_group_overlap(splits)
    assert set(splits) == set(SPLIT_NAMES)
    assert sum(map(len, splits.values())) == len(records)
    locations = {
        str(row["sample_id"]): split_name
        for split_name, rows in splits.items()
        for row in rows
    }
    assert locations["0"] == locations["duplicate"]
    assert all(splits[name] for name in SPLIT_NAMES)


def test_audio_feature_dataset_and_loaders(tmp_path: Path) -> None:
    records = []
    for index in range(9):
        path = tmp_path / f"clip_{index}.wav"
        _write_tone(path, 400 + index * 100)
        records.append({"segment_path": str(path), "label": index % 2, "sample_id": str(index)})

    config = FeatureConfig(n_fft=256, hop_length=128, n_mels=24)
    dataset = AudioFeatureDataset(records, tmp_path / "cache", feature_config=config)
    features, label = dataset[0]
    assert features.shape[0] == 1
    assert features.shape[1] == config.n_mels
    assert torch.isfinite(features).all()
    assert label.item() in (0.0, 1.0)

    splits = split_records(records, seed=3)
    loaders = make_dataloaders(
        splits["train"], splits["validation"], splits["test"],
        tmp_path / "loader-cache", feature_config=config, batch_size=2,
        augmentation=AugmentationConfig(
            enabled=True,
            random_gain_db=(6.0, 6.0),
            gaussian_noise_std=0.0,
            max_time_shift_seconds=0.0,
            specaugment_frequency_mask=4,
            specaugment_time_mask=4,
        ),
    )
    batch_features, batch_labels = next(iter(loaders.train))
    assert batch_features.ndim == 4
    assert batch_features.shape[1:3] == (1, config.n_mels)
    assert batch_labels.ndim == 1
    assert all(torch.isfinite(batch_features.flatten()))
    validation_dataset = loaders.validation.dataset
    first_validation = validation_dataset[0][0]
    second_validation = validation_dataset[0][0]
    assert torch.equal(first_validation, second_validation)


def test_split_rejects_too_few_independent_groups() -> None:
    with pytest.raises(ValueError, match="three independent groups"):
        split_records([{"sample_id": "only", "label": 1}])


def test_default_split_ratios_are_70_15_15() -> None:
    records = [{"sample_id": str(index), "label": index % 2} for index in range(100)]
    splits = split_records(records, seed=42)
    assert len(splits["train"]) == 70
    assert len(splits["validation"]) == 15 or len(splits["validation"]) == 16
    assert len(splits["test"]) == 15 or len(splits["test"]) == 14

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

from drone_detection.augmentation import AugmentationConfig, augment_waveform, spec_augment
from drone_detection.dataset import AudioFeatureDataset, make_dataloaders
from drone_detection.features import FeatureCache, FeatureConfig, FeatureNormalizer, extract_features
from drone_detection.preprocessing import (
    InvalidAudioError,
    load_audio,
    resample_audio,
    segment_audio,
    to_mono,
)
from drone_detection.splits import split_records, validate_no_group_overlap, write_jsonl


def _tone(samples: int = 8_000, sample_rate: int = 16_000) -> torch.Tensor:
    time = torch.arange(samples) / sample_rate
    return torch.sin(2 * torch.pi * 440 * time)


def test_audio_load_resample_mono_and_fixed_segments(tmp_path: Path) -> None:
    stereo = np.stack([_tone().numpy(), (_tone() * 0.5).numpy()], axis=1)
    audio_path = tmp_path / "stereo.wav"
    sf.write(audio_path, stereo, 8_000)

    loaded = load_audio(audio_path, target_sample_rate=16_000)
    assert loaded.sample_rate == 16_000
    assert loaded.waveform.ndim == 1
    assert loaded.waveform.numel() == 16_000
    assert resample_audio(_tone(), 16_000, 8_000).numel() == 4_000
    assert to_mono(torch.stack([_tone(), _tone()])).numel() == 8_000

    segments = segment_audio(loaded.waveform, segment_samples=8_000, max_segments=1, seed=9)
    assert segments.shape == (1, 8_000)
    padded = segment_audio(torch.ones(7_000), segment_samples=8_000)
    assert padded.shape == (1, 8_000)
    assert torch.count_nonzero(padded[0, 7_000:]) == 0
    with pytest.raises(InvalidAudioError):
        segment_audio(torch.ones(100), segment_samples=8_000)


def test_stft_and_log_mel_shapes_and_finiteness() -> None:
    waveform = _tone()
    stft = extract_features(waveform, FeatureConfig(feature_type="stft_power"))
    mel = extract_features(waveform, FeatureConfig(feature_type="log_mel"))
    assert stft.shape == (257, 51)
    assert mel.shape == (64, 51)
    assert torch.isfinite(stft).all()
    assert torch.isfinite(mel).all()


def test_zscore_is_frequencywise_and_saved_with_config(tmp_path: Path) -> None:
    train_features = [torch.full((3, 4), float(value)) for value in (1, 3, 5)]
    normalizer = FeatureNormalizer.fit(train_features)
    transformed = normalizer.transform(torch.ones(3, 4))
    assert torch.isfinite(transformed).all()
    assert torch.allclose(normalizer.mean, torch.full((3, 1), 3.0))
    path = tmp_path / "normalization.json"
    config = FeatureConfig()
    normalizer.save(path, config=config)
    assert FeatureNormalizer.load(path, expected_config=config).mean.shape == (3, 1)
    with pytest.raises(ValueError, match="different feature configuration"):
        FeatureNormalizer.load(path, expected_config=FeatureConfig(n_mels=32))


def test_augmentation_changes_training_waveform_and_masks_features() -> None:
    waveform = _tone()
    settings = AugmentationConfig(
        enabled=True,
        random_gain_db=(6.0, 6.0),
        gaussian_noise_std=0.0,
        max_time_shift_seconds=0.0,
        specaugment_frequency_mask=4,
        specaugment_time_mask=5,
    )
    augmented = augment_waveform(waveform, 16_000, settings, torch.Generator().manual_seed(1))
    assert not torch.equal(waveform, augmented)
    feature = torch.ones(64, 51)
    masked = spec_augment(feature, 8, 8, torch.Generator().manual_seed(3))
    assert torch.count_nonzero(masked == 0) > 0
    assert torch.equal(feature, torch.ones_like(feature))
    assert torch.equal(augment_waveform(waveform, 16_000, AugmentationConfig()), waveform)


def test_group_split_has_no_overlap_and_approximate_ratios() -> None:
    records = [
        {"sample_id": f"{label}-{index}", "label": label, "group_id": f"{label}-{index}"}
        for label in (0, 1)
        for index in range(100)
    ]
    splits = split_records(records, seed=42)
    validate_no_group_overlap(splits)
    assert set(splits) == {"train", "validation", "test"}
    for split in splits.values():
        assert abs(sum(int(row["label"]) == 1 for row in split) / len(split) - 0.5) < 0.05
    assert len(splits["train"]) > len(splits["validation"]) > 0

    invalid = {key: list(value) for key, value in splits.items()}
    invalid["test"].append(dict(splits["train"][0]))
    with pytest.raises(ValueError, match="occurs in both"):
        validate_no_group_overlap(invalid)


def test_feature_cache_is_keyed_by_audio_and_config(tmp_path: Path) -> None:
    audio_path = tmp_path / "sample.wav"
    sf.write(audio_path, _tone().numpy(), 16_000)
    first = FeatureCache(tmp_path / "cache", FeatureConfig(n_mels=64))
    second = FeatureCache(tmp_path / "cache", FeatureConfig(n_mels=32))
    calls = 0

    def compute() -> torch.Tensor:
        nonlocal calls
        calls += 1
        return torch.ones(64, 51)

    a = first.get_or_compute(audio_path, compute)
    b = first.get_or_compute(audio_path, compute)
    assert calls == 1
    assert torch.equal(a, b)
    assert first._paths(first.audio_hash(audio_path))[0] != second._paths(second.audio_hash(audio_path))[0]


def test_dataset_and_dataloaders_emit_bce_compatible_batches(tmp_path: Path) -> None:
    records = []
    for index in range(8):
        label = index % 2
        audio_path = tmp_path / f"sample_{index}.wav"
        sf.write(audio_path, (_tone() * (1 + label)).numpy(), 16_000)
        records.append({
            "sample_id": str(index), "label": label, "group_id": str(index),
            "audio_sha256": str(index), "audio_path": str(audio_path),
            "segment_path": str(audio_path),
        })
    manifests = {}
    for name, rows in (("train", records[:4]), ("validation", records[4:6]), ("test", records[6:])):
        manifests[name] = tmp_path / f"{name}.jsonl"
        write_jsonl(rows, manifests[name])

    bundle = make_dataloaders(
        manifests["train"], manifests["validation"], manifests["test"],
        cache_dir=tmp_path / "features", batch_size=2, seed=42,
        normalizer_path=tmp_path / "norm.json",
    )
    inputs, labels = next(iter(bundle.train))
    assert inputs.shape == (2, 1, 64, 51)
    assert labels.shape == (2,)
    assert labels.dtype == torch.float32
    assert len(bundle.validation.dataset) == 2
    assert len(bundle.test.dataset) == 2
    assert json.loads((tmp_path / "norm.json").read_text(encoding="utf-8"))["config_hash"]


def test_raw_dataset_returns_expected_shapes_without_cache(tmp_path: Path) -> None:
    audio_path = tmp_path / "segment.wav"
    sf.write(audio_path, _tone().numpy(), 16_000)
    dataset = AudioFeatureDataset(
        [{"segment_path": str(audio_path), "label": 1}],
        cache_dir=tmp_path / "cache",
    )
    feature, label = dataset[0]
    assert feature.shape == (1, 64, 51)
    assert label.item() == 1.0

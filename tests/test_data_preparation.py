import io
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

import drone_detection.data_preparation as preparation
from drone_detection.data_preparation import (
    PreparationConfig,
    create_split_manifests,
    prepare_balanced_subset,
    save_feature_examples,
    segment_split_records,
    validate_dads_schema,
)
from drone_detection.features import FeatureConfig


def _audio_bytes(frequency: float, *, corrupt: bool = False) -> bytes:
    if corrupt:
        return b"not an audio file"
    rate = 16_000
    t = np.arange(rate, dtype=np.float32) / rate
    buffer = io.BytesIO()
    sf.write(buffer, 0.2 * np.sin(2 * np.pi * frequency * t), rate, format="WAV", subtype="PCM_16")
    return buffer.getvalue()


def test_dads_schema_checks_columns_and_label_mapping() -> None:
    class ClassLabel:
        names = ["0", "1"]

    class Dataset:
        features = {"audio": object(), "label": ClassLabel()}

    validate_dads_schema(Dataset())
    Dataset.features["label"].names = ["drone", "no_drone"]
    with pytest.raises(ValueError, match="Unexpected DADS label mapping"):
        validate_dads_schema(Dataset())


def test_stream_preparation_is_balanced_deduplicated_and_resumable(tmp_path: Path) -> None:
    rows = []
    for label in (0, 1):
        for index in range(6):
            rows.append({"audio": {"bytes": _audio_bytes(200 + label * 1000 + index * 30), "path": None}, "label": label})
    # Exact waveform duplicate, even when represented as a distinct row.
    rows.append(rows[0].copy())
    rows.append({"audio": {"bytes": _audio_bytes(0, corrupt=True), "path": None}, "label": 0})
    config = PreparationConfig(samples_per_class=4, seed=12)
    records, summary = prepare_balanced_subset(rows, tmp_path, config)
    assert len(records) == 8
    assert summary["selected_class_counts"] == {"0": 4, "1": 4}
    assert summary["exact_duplicate_excess_count"] == 1
    assert summary["invalid_or_empty_records"] == 1
    assert all(Path(str(record["audio_path"])).is_file() for record in records)

    cached, cached_summary = prepare_balanced_subset([], tmp_path, config)
    assert cached == records
    assert cached_summary["cache_reused"] is True


def test_splits_feature_examples_and_train_manifest(tmp_path: Path) -> None:
    rows = []
    for label in (0, 1):
        for index in range(8):
            rows.append({"audio": {"bytes": _audio_bytes(300 + label * 1000 + index * 37), "path": None}, "label": label})
    records, _ = prepare_balanced_subset(rows, tmp_path / "prepared", PreparationConfig(samples_per_class=6))
    splits = create_split_manifests(records, tmp_path / "splits", seed=42)
    assert sum(len(part) for part in splits.values()) == len(records)
    assert all((tmp_path / "splits" / f"{name}.jsonl").is_file() for name in ("train", "validation", "test"))
    figures = save_feature_examples(records, tmp_path / "figures", FeatureConfig(n_fft=256, hop_length=128, n_mels=16))
    assert len(figures) == 2
    assert all(Path(path).is_file() for path in figures)


def test_smoke_scan_limit_is_explicit(tmp_path: Path) -> None:
    rows = [
        {"audio": {"bytes": _audio_bytes(250 + index * 70), "path": None}, "label": index % 2}
        for index in range(12)
    ]
    config = PreparationConfig(samples_per_class=2, max_records_to_scan=8)
    records, summary = prepare_balanced_subset(rows, tmp_path, config)
    assert len(records) == 4
    assert summary["scope"] == "limited_smoke_scan"
    assert summary["records_scanned"] == 8
    assert summary["scan_limit"] == 8


def test_segmentation_happens_after_split_and_is_reused(tmp_path: Path) -> None:
    rows = []
    for label in (0, 1):
        for index in range(8):
            rows.append({"audio": {"bytes": _audio_bytes(250 + label * 900 + index * 41), "path": None}, "label": label})
    config = PreparationConfig(samples_per_class=6, segment_seconds=0.5)
    recordings, _ = prepare_balanced_subset(rows, tmp_path / "raw", config)
    assert all(sf.info(record["audio_path"]).duration == pytest.approx(1.0, abs=1e-3) for record in recordings)

    splits = create_split_manifests(recordings, tmp_path / "splits", seed=42)
    segments = segment_split_records(splits, tmp_path / "segments", config)
    assert sum(map(len, segments.values())) == len(recordings)
    assert all(sf.info(row["segment_path"]).frames == 8_000 for part in segments.values() for row in part)
    reused = segment_split_records(splits, tmp_path / "segments", config)
    assert [row["segment_path"] for row in reused["train"]] == [row["segment_path"] for row in segments["train"]]


def test_interrupted_stream_resumes_from_checkpoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rows = [
        {"audio": {"bytes": _audio_bytes(180 + label * 900 + index * 19), "path": None}, "label": label}
        for index in range(10)
        for label in (0, 1)
    ]
    config = PreparationConfig(samples_per_class=4, seed=9)
    monkeypatch.setattr(preparation, "_CHECKPOINT_INTERVAL", 5)

    def interrupted_stream():
        yield from rows[:8]
        raise RuntimeError("simulated interruption")

    with pytest.raises(RuntimeError, match="simulated interruption"):
        prepare_balanced_subset(interrupted_stream(), tmp_path / "resumable", config)
    assert (tmp_path / "resumable" / "partial_scan_state.json").exists()

    resumed, _ = prepare_balanced_subset(rows, tmp_path / "resumable", config)
    uninterrupted, _ = prepare_balanced_subset(rows, tmp_path / "uninterrupted", config)
    assert {row["audio_sha256"] for row in resumed} == {row["audio_sha256"] for row in uninterrupted}
    assert not (tmp_path / "resumable" / "partial_scan_state.json").exists()

"""Streaming DADS preparation, audit, balanced sampling, and split manifests."""

from __future__ import annotations

import hashlib
import io
import itertools
import json
import random
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np
import soundfile as sf
import torch

from .analysis import analyze_manifest
from .features import FeatureConfig, FeatureNormalizer, extract_features
from .preprocessing import InvalidAudioError, load_audio, segment_audio, to_mono
from .splits import SPLIT_NAMES, split_records, write_jsonl


DADS_DATASET_ID = "geronimobasso/drone-audio-detection-samples"
DADS_LABELS = {0: "no_drone", 1: "drone"}
_CHECKPOINT_INTERVAL = 5_000


@dataclass(frozen=True)
class PreparationConfig:
    samples_per_class: int = 5_000
    seed: int = 42
    sample_rate: int = 16_000
    segment_seconds: float = 0.5
    minimum_valid_fraction: float = 0.8
    split_ratios: tuple[float, float, float] = (0.70, 0.15, 0.15)
    dataset_id: str = DADS_DATASET_ID
    dataset_revision: str | None = None
    max_records_to_scan: int | None = None

    def __post_init__(self) -> None:
        if self.samples_per_class <= 0:
            raise ValueError("samples_per_class must be positive")
        if self.sample_rate <= 0 or self.segment_seconds <= 0:
            raise ValueError("sample_rate and segment_seconds must be positive")
        if self.max_records_to_scan is not None and self.max_records_to_scan <= 0:
            raise ValueError("max_records_to_scan must be positive when set")

    @property
    def segment_samples(self) -> int:
        return round(self.sample_rate * self.segment_seconds)


def validate_dads_schema(dataset: object) -> None:
    """Fail early if HF column or ClassLabel semantics differ from DADS."""
    features = getattr(dataset, "features", None)
    if features is None:
        return  # IterableDataset implementations may expose features only after load.
    if "audio" not in features or "label" not in features:
        raise ValueError(f"Expected DADS columns 'audio' and 'label'; found {list(features)}")
    label_feature = features["label"]
    names = getattr(label_feature, "names", None)
    if names is not None:
        actual = {index: str(name) for index, name in enumerate(names)}
        expected = {0: "0", 1: "1"}
        if actual != expected:
            raise ValueError(f"Unexpected DADS label mapping: {actual}; expected {expected}")


def _decode_audio_field(value: object) -> tuple[torch.Tensor, int]:
    """Decode datasets.Audio(decode=False) output without HF audio backends."""
    if isinstance(value, Mapping):
        payload = value.get("bytes")
        path = value.get("path")
        if payload is not None:
            decoded = load_audio(bytes(payload), target_sample_rate=None)
        elif path:
            decoded = load_audio(str(path), target_sample_rate=None)
        elif value.get("array") is not None and value.get("sampling_rate"):
            waveform = to_mono(torch.as_tensor(value["array"], dtype=torch.float32))
            decoded = type("Decoded", (), {"waveform": waveform, "sample_rate": int(value["sampling_rate"])})()
        else:
            raise InvalidAudioError("Audio record has neither bytes, path, nor decoded array")
        return decoded.waveform, int(decoded.sample_rate)
    raise InvalidAudioError(f"Unsupported audio field type: {type(value).__name__}")


def _content_hash(waveform: torch.Tensor, sample_rate: int) -> str:
    canonical = torch.as_tensor(waveform, dtype=torch.float32).contiguous().cpu().numpy()
    digest = hashlib.sha256()
    digest.update(str(sample_rate).encode("ascii"))
    digest.update(canonical.tobytes())
    return digest.hexdigest()


def _save_waveform(waveform: torch.Tensor, sample_rate: int, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    sf.write(destination, waveform.cpu().numpy(), sample_rate, subtype="PCM_16")


def _valid_existing_manifest(path: Path, config: PreparationConfig) -> list[dict[str, object]] | None:
    metadata_path = path.with_name("preparation_metadata.json")
    if not path.exists() or not metadata_path.exists():
        return None
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("config") != json.loads(json.dumps(asdict(config))):
            return None
        records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if len(records) != config.samples_per_class * 2:
            return None
        if any(not Path(str(row["audio_path"])).is_file() for row in records):
            return None
        return records
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
        return None


def prepare_balanced_subset(
    dataset: Iterable[Mapping[str, object]],
    output_dir: str | Path,
    config: PreparationConfig | None = None,
    *,
    resume: bool = True,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    """Scan a streaming HF split and keep a uniform, class-balanced reservoir.

    Only one decoded source waveform is held at once. Reservoir files are
    written to disk as they are admitted and replaced, avoiding retention of
    the full dataset or all candidate waveforms in RAM.
    """
    config = config or PreparationConfig()
    output = Path(output_dir)
    manifest_path = output / "balanced_manifest.jsonl"
    checkpoint_path = output / "partial_scan_state.json"
    if resume:
        cached = _valid_existing_manifest(manifest_path, config)
        if cached is not None:
            analysis_path = output / "source_analysis.json"
            summary = json.loads(analysis_path.read_text(encoding="utf-8")) if analysis_path.exists() else {}
            summary["cache_reused"] = True
            return cached, summary

    output.mkdir(parents=True, exist_ok=True)
    checkpoint: dict[str, object] = {}
    if resume and checkpoint_path.exists():
        checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        if checkpoint.get("config") != json.loads(json.dumps(asdict(config))):
            raise ValueError("Partial DADS scan uses a different config/revision; use a fresh output folder")

    if checkpoint:
        reservoirs = {label: list(checkpoint["reservoirs"][str(label)]) for label in (0, 1)}
        class_seen = Counter({int(k): int(v) for k, v in checkpoint["class_seen"].items()})
        class_valid = Counter({int(k): int(v) for k, v in checkpoint["class_valid"].items()})
        invalid_count = int(checkpoint["invalid_count"])
        duplicate_excess = int(checkpoint["duplicate_excess"])
        cross_label_duplicates = int(checkpoint["cross_label_duplicates"])
        hashes = {str(k): int(v) for k, v in checkpoint["hashes"].items()}
        rates = Counter({int(k): int(v) for k, v in checkpoint["rates"].items()})
        durations = {int(k): list(v) for k, v in checkpoint["durations"].items()}
        resume_offset = int(checkpoint["scanned"])
        if hasattr(dataset, "skip"):
            rows_to_scan = dataset.skip(resume_offset)
        else:
            rows_to_scan = itertools.islice(dataset, resume_offset, None)
        active = {str(Path(str(row["audio_path"])).resolve()) for bucket in reservoirs.values() for row in bucket}
        for path in (output / "audio").glob("class_*/*.wav"):
            if str(path.resolve()) not in active:
                path.unlink(missing_ok=True)
    else:
        reservoirs = {0: [], 1: []}
        class_seen = Counter()
        class_valid = Counter()
        invalid_count = 0
        duplicate_excess = 0
        cross_label_duplicates = 0
        hashes: dict[str, int] = {}
        rates = Counter()
        durations = {0: [], 1: []}
        resume_offset = 0
        rows_to_scan = dataset
    scanned = resume_offset

    def save_checkpoint() -> None:
        state = {
            "config": asdict(config), "scanned": scanned,
            "reservoirs": {str(label): reservoirs[label] for label in (0, 1)},
            "class_seen": {str(k): int(class_seen[k]) for k in (0, 1)},
            "class_valid": {str(k): int(class_valid[k]) for k in (0, 1)},
            "invalid_count": invalid_count, "duplicate_excess": duplicate_excess,
            "cross_label_duplicates": cross_label_duplicates, "hashes": hashes,
            "rates": {str(k): int(v) for k, v in rates.items()},
            "durations": {str(k): durations[k] for k in (0, 1)},
        }
        temp = checkpoint_path.with_suffix(".tmp")
        temp.write_text(json.dumps(state), encoding="utf-8")
        temp.replace(checkpoint_path)
        active_paths = {str(Path(str(row["audio_path"])).resolve()) for bucket in reservoirs.values() for row in bucket}
        for path in (output / "audio").glob("class_*/*.wav"):
            if str(path.resolve()) not in active_paths:
                path.unlink(missing_ok=True)

    for source_index, row in enumerate(rows_to_scan, start=resume_offset):
        # Persist a restart point every 5,000 rows. Candidate files and
        # reservoir state are checkpointed together before stale files are removed.
        if source_index > resume_offset and source_index % _CHECKPOINT_INTERVAL == 0:
            scanned = source_index
            save_checkpoint()
        if config.max_records_to_scan is not None and source_index >= config.max_records_to_scan:
            break
        scanned = source_index + 1
        if "audio" not in row or "label" not in row:
            raise ValueError("DADS rows must contain 'audio' and 'label'")
        label = int(row["label"])
        if label not in DADS_LABELS:
            raise ValueError(f"Unexpected DADS label {label}; expected 0 or 1")
        class_seen[label] += 1
        candidate_path: Path | None = None
        try:
            waveform, source_rate = _decode_audio_field(row["audio"])
            original_duration = waveform.numel() / source_rate
            digest = _content_hash(waveform, source_rate)
            if digest in hashes:
                duplicate_excess += 1
                if hashes[digest] != label:
                    cross_label_duplicates += 1
                continue
            hashes[digest] = label
            # Validate minimum audible content after conversion to the target rate.
            normalized = load_audio(
                _wave_to_bytes(waveform, source_rate), target_sample_rate=config.sample_rate,
            )
            if normalized.waveform.numel() < config.segment_samples * config.minimum_valid_fraction:
                raise InvalidAudioError("Recording is too short for the configured crop")
        except (OSError, RuntimeError, ValueError, InvalidAudioError, TypeError):
            invalid_count += 1
            continue

        class_valid[label] += 1
        rates[source_rate] += 1
        durations[label].append(float(original_duration))
        slot = class_valid[label] - 1
        bucket = reservoirs[label]
        if len(bucket) < config.samples_per_class:
            accepted = True
            replace_at = len(bucket)
        else:
            replace_at = random.Random(config.seed + source_index).randrange(slot + 1)
            accepted = replace_at < config.samples_per_class
        if not accepted:
            continue

        filename = f"label_{label}_{source_index:07d}.wav"
        candidate_path = output / "audio" / f"class_{label}" / filename
        # Keep the full mono/resampled source recording. Split assignment must
        # happen before a crop is selected or persisted.
        _save_waveform(normalized.waveform, config.sample_rate, candidate_path)
        record = {
            "sample_id": f"dads_{source_index:07d}",
            "label": label,
            "label_name": DADS_LABELS[label],
            "audio_path": str(candidate_path),
            "audio_sha256": digest,
            "group_id": digest,
            "source_index": source_index,
            "source_duration_seconds": float(original_duration),
            "source_sample_rate": source_rate,
            "sample_rate": config.sample_rate,
            "segment_seconds": config.segment_seconds,
            "segment_path": None,
            "source_recording_id": None,
        }
        if len(bucket) < config.samples_per_class:
            bucket.append(record)
        else:
            bucket[replace_at] = record

    shortfalls = {label: config.samples_per_class - len(reservoirs[label]) for label in (0, 1)}
    if any(shortfalls.values()):
        raise ValueError(f"Insufficient valid unique records for balanced target; class shortfalls: {shortfalls}")

    records = sorted((record for label in (0, 1) for record in reservoirs[label]), key=lambda item: str(item["sample_id"]))
    write_jsonl(records, manifest_path)
    summary: dict[str, object] = {
        "scope": "complete_stream_scan" if config.max_records_to_scan is None else "limited_smoke_scan",
        "dataset_id": config.dataset_id,
        "records_scanned": scanned,
        "scan_limit": config.max_records_to_scan,
        "class_counts_source": {str(label): class_seen[label] for label in (0, 1)},
        "valid_unique_counts_source": {str(label): class_valid[label] for label in (0, 1)},
        "selected_class_counts": {str(label): len(reservoirs[label]) for label in (0, 1)},
        "invalid_or_empty_records": invalid_count,
        "exact_duplicate_excess_count": duplicate_excess,
        "cross_label_duplicate_conflict_count": cross_label_duplicates,
        "sample_rates_hz": dict(sorted(rates.items())),
        "duration_seconds_by_label": {
            str(label): _describe(durations[label]) for label in (0, 1)
        },
        "source_recording_id_available": False,
        "leakage_risk": (
            "The source provides no recording_id/session_id. Exact decoded waveform duplicates "
            "were grouped across splits, but excerpts, re-encodes, and recordings from the same "
            "session may still cross splits."
        ),
        "cache_reused": False,
        "config": asdict(config),
    }
    (output / "source_analysis.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (output / "preparation_metadata.json").write_text(
        json.dumps({"config": asdict(config), "dataset_id": config.dataset_id,
                    "dataset_revision": config.dataset_revision}, indent=2), encoding="utf-8"
    )
    checkpoint_path.unlink(missing_ok=True)
    return records, summary


def _wave_to_bytes(waveform: torch.Tensor, sample_rate: int) -> bytes:
    buffer = io.BytesIO()
    sf.write(buffer, waveform.cpu().numpy(), sample_rate, format="WAV", subtype="PCM_16")
    return buffer.getvalue()


def _describe(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"count": 0, "min": None, "p25": None, "median": None, "mean": None, "p75": None, "max": None}
    data = np.asarray(values, dtype=np.float64)
    return {
        "count": int(data.size), "min": float(data.min()), "p25": float(np.quantile(data, .25)),
        "median": float(np.median(data)), "mean": float(data.mean()),
        "p75": float(np.quantile(data, .75)), "max": float(data.max()),
    }


def create_split_manifests(
    records: list[Mapping[str, object]],
    output_dir: str | Path,
    ratios: tuple[float, float, float] = (0.70, 0.15, 0.15),
    seed: int = 42,
) -> dict[str, list[dict[str, object]]]:
    """Use the project's group-aware splitter and persist each JSONL manifest."""
    splits = split_records(records, ratios=ratios, seed=seed)
    destination = Path(output_dir)
    for name in SPLIT_NAMES:
        write_jsonl(splits[name], destination / f"{name}.jsonl")
    return splits


def segment_split_records(
    splits: Mapping[str, list[Mapping[str, object]]],
    output_dir: str | Path,
    config: PreparationConfig | None = None,
) -> dict[str, list[dict[str, object]]]:
    """Create one fixed crop per recording after split assignment.

    Crop output is keyed by preprocessing settings and written under its
    assigned split. Re-running with the same settings reuses existing crops.
    """
    config = config or PreparationConfig()
    output = Path(output_dir)
    prep_key = hashlib.sha256(json.dumps({
        "sample_rate": config.sample_rate,
        "segment_samples": config.segment_samples,
        "minimum_valid_fraction": config.minimum_valid_fraction,
        "seed": config.seed,
    }, sort_keys=True).encode()).hexdigest()[:12]
    prepared: dict[str, list[dict[str, object]]] = {}
    for split_name, records in splits.items():
        prepared_rows: list[dict[str, object]] = []
        for row in records:
            item = dict(row)
            sample_id = str(item["sample_id"])
            destination = output / prep_key / split_name / f"{sample_id}.wav"
            if not destination.exists():
                try:
                    audio = load_audio(str(item["audio_path"]), target_sample_rate=config.sample_rate)
                    seed_value = config.seed + int(item.get("source_index", 0))
                    segment = segment_audio(
                        audio.waveform,
                        segment_samples=config.segment_samples,
                        max_segments=1,
                        seed=seed_value,
                        min_valid_fraction=config.minimum_valid_fraction,
                    )[0]
                    _save_waveform(segment, config.sample_rate, destination)
                except (OSError, RuntimeError, ValueError, InvalidAudioError) as exc:
                    item["preprocessing_error"] = str(exc)
                    continue
            item["segment_path"] = str(destination)
            item["segment_samples"] = config.segment_samples
            prepared_rows.append(item)
        prepared[split_name] = prepared_rows
        write_jsonl(prepared_rows, output / f"{split_name}_segments.jsonl")
    return prepared


def analyze_prepared_data(
    records: Iterable[Mapping[str, object]],
    output_dir: str | Path,
    *,
    feature_config: FeatureConfig | None = None,
    plots_per_class: int = 2,
) -> dict[str, object]:
    """Save subset distributions, durations, sample rates, and audio figures."""
    return analyze_manifest(records, output_dir, scope="balanced_prepared_subset", feature_config=feature_config,
                            plots_per_class=plots_per_class)


def save_feature_examples(
    records: Iterable[Mapping[str, object]], output_dir: str | Path,
    feature_config: FeatureConfig | None = None, examples_per_class: int = 1,
) -> list[str]:
    """Persist STFT power and Log-Mel examples for both label classes."""
    import matplotlib.pyplot as plt

    config = feature_config or FeatureConfig()
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []
    done: Counter[int] = Counter()
    stft_config = FeatureConfig("stft_power", config.sample_rate, config.n_fft, config.hop_length,
                                config.n_mels, config.center, config.eps)
    mel_config = FeatureConfig("log_mel", config.sample_rate, config.n_fft, config.hop_length,
                               config.n_mels, config.center, config.eps)
    for record in records:
        label = int(record["label"])
        if done[label] >= examples_per_class:
            continue
        audio = load_audio(str(record.get("segment_path") or record["audio_path"]), config.sample_rate)
        waveform = audio.waveform[: config.sample_rate * 5]
        stft = extract_features(waveform, stft_config).numpy()
        mel = extract_features(waveform, mel_config).numpy()
        fig, axes = plt.subplots(2, 1, figsize=(10, 7), constrained_layout=True)
        axes[0].imshow(10 * np.log10(np.maximum(stft, 1e-12)), origin="lower", aspect="auto")
        axes[0].set(title="STFT power (dB)", xlabel="Frame", ylabel="Frequency bin")
        axes[1].imshow(mel, origin="lower", aspect="auto")
        axes[1].set(title="Log-Mel", xlabel="Frame", ylabel="Mel bin")
        target = out / f"features_label_{label}_{done[label]}.png"
        fig.savefig(target, dpi=150)
        plt.close(fig)
        saved.append(str(target))
        done[label] += 1
        if all(done[c] >= examples_per_class for c in (0, 1)):
            break
    return saved


def fit_or_load_train_normalizer(
    train_records: Iterable[Mapping[str, object]],
    path: str | Path,
    feature_config: FeatureConfig | None = None,
) -> FeatureNormalizer:
    """Reuse matching train statistics or fit them from train manifests only."""
    from .dataset import AudioFeatureDataset

    config = feature_config or FeatureConfig()
    destination = Path(path)
    if destination.exists():
        return FeatureNormalizer.load(destination, expected_config=config)
    rows = list(train_records)
    if any(not row.get("segment_path") for row in rows):
        raise ValueError("Create splits and call segment_split_records before fitting train normalization")
    dataset = AudioFeatureDataset(rows, destination.parent / "feature_cache", config)
    normalizer = FeatureNormalizer.fit(dataset.raw_feature(index) for index in range(len(dataset)))
    normalizer.save(destination, config=config)
    return normalizer

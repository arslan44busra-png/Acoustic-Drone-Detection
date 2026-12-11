"""Small, explicit audio audits for sampled or complete manifests."""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Iterable, Mapping

import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import torch

from .features import FeatureConfig, log_mel_spectrogram, stft_power
from .preprocessing import InvalidAudioError, load_audio


def analyze_manifest(
    records: Iterable[Mapping[str, object]],
    output_dir: str | Path,
    scope: str = "manifest_subset",
    feature_config: FeatureConfig | None = None,
    plots_per_class: int = 1,
) -> dict[str, object]:
    """Write per-record CSV, JSON summary, and waveform/spectrogram PNGs.

    The summary scope is intentionally explicit. Auditing a balanced subset
    must never be mistaken for a complete-source audit.
    """
    output = Path(output_dir)
    figure_dir = output / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    feature_config = feature_config or FeatureConfig()
    rows: list[dict[str, object]] = []
    hashes: Counter[str] = Counter()
    durations: dict[int, list[float]] = {0: [], 1: []}
    sample_rates: Counter[int] = Counter()
    class_counts: Counter[int] = Counter()
    invalid_count = 0
    figures_done: Counter[int] = Counter()

    for record in records:
        label = int(record["label"])
        path = Path(str(record.get("audio_path") or record.get("segment_path")))
        sample_id = str(record.get("sample_id", path.stem))
        row: dict[str, object] = {"sample_id": sample_id, "label": label, "audio_path": str(path)}
        class_counts[label] += 1
        try:
            info = sf.info(path)
            audio = load_audio(path, target_sample_rate=None)
            file_hash = hashlib.sha256(path.read_bytes()).hexdigest()
            hashes[file_hash] += 1
            duration = audio.duration_seconds
            durations.setdefault(label, []).append(duration)
            sample_rates[int(info.samplerate)] += 1
            row.update(
                duration_seconds=duration,
                sample_rate=int(info.samplerate),
                channels=int(info.channels),
                frames=int(info.frames),
                audio_sha256=file_hash,
                valid=True,
                error="",
            )
            if figures_done[label] < plots_per_class:
                plot_audio_example(
                    audio.waveform.numpy(),
                    audio.sample_rate,
                    figure_dir / f"example_label_{label}_{figures_done[label]}.png",
                    feature_config,
                )
                figures_done[label] += 1
        except (OSError, RuntimeError, ValueError, InvalidAudioError) as exc:
            invalid_count += 1
            row.update(duration_seconds=None, sample_rate=None, channels=None, frames=None,
                       audio_sha256=None, valid=False, error=str(exc))
        rows.append(row)

    summary: dict[str, object] = {
        "scope": scope,
        "records_examined": len(rows),
        "class_counts": {str(label): class_counts.get(label, 0) for label in (0, 1)},
        "valid_records": len(rows) - invalid_count,
        "invalid_or_empty_records": invalid_count,
        "exact_duplicate_excess_count": sum(count - 1 for count in hashes.values() if count > 1),
        "sample_rates_hz": dict(sorted(sample_rates.items())),
        "duration_seconds_by_label": {
            str(label): _describe(values) for label, values in durations.items()
        },
        "source_recording_id_available": False,
        "duplicate_check_scope": "Exact file-byte SHA-256 only; not a near-duplicate or source-recording leakage guarantee.",
    }
    (output / "analysis.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if rows:
        with (output / "recordings.csv").open("w", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    return summary


def _describe(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"count": 0, "min": None, "p25": None, "median": None,
                "mean": None, "p75": None, "max": None}
    array = np.asarray(values, dtype=np.float64)
    return {
        "count": int(array.size),
        "min": float(array.min()),
        "p25": float(np.quantile(array, 0.25)),
        "median": float(np.median(array)),
        "mean": float(array.mean()),
        "p75": float(np.quantile(array, 0.75)),
        "max": float(array.max()),
    }


def plot_audio_example(
    waveform: np.ndarray,
    sample_rate: int,
    destination: str | Path,
    feature_config: FeatureConfig | None = None,
) -> None:
    """Save a waveform and log-Mel image for one real recording."""
    config = feature_config or FeatureConfig()
    # Keep plot memory bounded for source recordings that may last minutes.
    values = np.asarray(waveform, dtype=np.float32).reshape(-1)[: sample_rate * 5]
    waveform_tensor = torch.from_numpy(values)
    stft = stft_power(
        waveform_tensor,
        FeatureConfig("stft_power", sample_rate, config.n_fft, config.hop_length,
                      config.n_mels, config.center, config.eps),
    ).numpy()
    features = log_mel_spectrogram(
        waveform_tensor,
        FeatureConfig("log_mel", sample_rate, config.n_fft, config.hop_length,
                      config.n_mels, config.center, config.eps),
    ).numpy()
    time_axis = np.arange(values.size) / sample_rate
    fig, axes = plt.subplots(3, 1, figsize=(10, 9), constrained_layout=True)
    axes[0].plot(time_axis, values, linewidth=0.5)
    axes[0].set(xlabel="Time (s)", ylabel="Amplitude", title="Waveform")
    axes[1].imshow(10 * np.log10(np.maximum(stft, 1e-12)), origin="lower", aspect="auto", interpolation="nearest")
    axes[1].set(xlabel="Frame", ylabel="Frequency bin", title="STFT power (dB)")
    axes[2].imshow(features, origin="lower", aspect="auto", interpolation="nearest")
    axes[2].set(xlabel="Frame", ylabel="Mel bin", title="Log-Mel spectrogram")
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=150)
    plt.close(fig)

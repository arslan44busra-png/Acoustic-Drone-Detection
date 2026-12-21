"""CPU-friendly inference using the training preprocessing and feature pipeline."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import torch

from .decision import decide
from .features import FeatureConfig, FeatureNormalizer, extract_features
from .model import DroneNetCNN
from .preprocessing import InvalidAudioError, load_audio, pad_or_trim, to_mono


def inference_windows(waveform: torch.Tensor, segment_samples: int,
                      min_valid_fraction: float = 0.8):
    """Cover the recording in time order; report true sample offsets.

    A short final remainder below the training minimum uses the last complete
    window, overlapping the previous window rather than introducing excess
    zero padding. A sufficiently long remainder is right-padded.
    """
    waveform = to_mono(waveform)
    total = waveform.numel()
    if segment_samples <= 0 or not 0 < min_valid_fraction <= 1:
        raise ValueError("Invalid inference window configuration")
    if total < segment_samples * min_valid_fraction:
        raise InvalidAudioError(f"Ses kaydı en az {segment_samples * min_valid_fraction:.0f} örnek içermelidir.")
    for start in range(0, total, segment_samples):
        if total - start < segment_samples * min_valid_fraction:
            start = max(0, total - segment_samples)
        end = min(total, start + segment_samples)
        yield start, end, pad_or_trim(waveform[start:end], segment_samples)


class DroneInference:
    """Load a trained model and classify fixed-duration audio windows."""

    def __init__(self, weights_path: str | Path, normalizer_path: str | Path,
                 feature_config: FeatureConfig | None = None, *, segment_seconds: float = 0.5,
                 threshold: float = 0.5, device: str = "cpu") -> None:
        self.weights_path = Path(weights_path)
        self.normalizer_path = Path(normalizer_path)
        if not self.weights_path.is_file():
            raise FileNotFoundError(f"Model a??rl?klar? bulunamad?: {self.weights_path}")
        if not self.normalizer_path.is_file():
            raise FileNotFoundError(f"Normalizasyon dosyas? bulunamad?: {self.normalizer_path}")
        self.feature_config = feature_config or FeatureConfig()
        self.normalizer = FeatureNormalizer.load(self.normalizer_path, expected_config=self.feature_config)
        self.segment_seconds = segment_seconds
        self.threshold = threshold
        self.device = torch.device(device)
        self.model = DroneNetCNN().to(self.device)
        state: Any = torch.load(self.weights_path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(state.get("best_model_state_dict", state.get("model_state_dict", state)))
        self.model.eval()

    def predict(self, source: str | Path | bytes) -> dict[str, Any]:
        started = time.perf_counter()
        audio = load_audio(source, target_sample_rate=self.feature_config.sample_rate)
        segment_samples = round(self.segment_seconds * self.feature_config.sample_rate)
        segments = inference_windows(audio.waveform, segment_samples, min_valid_fraction=0.8)
        outputs = []
        with torch.inference_mode():
            for index, (start, end, waveform) in enumerate(segments):
                feature = extract_features(waveform, self.feature_config)
                normalized = self.normalizer.transform(feature).unsqueeze(0).unsqueeze(0).to(self.device)
                probability = float(torch.sigmoid(self.model(normalized).reshape(-1)[0]).cpu())
                outputs.append({"segment_index": index, "start_seconds": start / audio.sample_rate,
                                "end_seconds": end / audio.sample_rate,
                                "drone_probability": probability,
                                "prediction": "Drone" if probability >= self.threshold else "No Drone"})
        average = sum(item["drone_probability"] for item in outputs) / len(outputs)
        maximum = max(item["drone_probability"] for item in outputs)
        positive_count = sum(item["drone_probability"] >= self.threshold for item in outputs)
        label, longest, required = decide([item["drone_probability"] for item in outputs], self.threshold)
        return {"file_prediction": label,
                "longest_run": longest, "required_run": required,
                "drone_probability": average, "threshold": self.threshold, "segments": outputs,
                "maximum_segment_probability": maximum, "positive_segment_count": positive_count,
                "aggregation": "consecutive",
                "duration_seconds": audio.duration_seconds, "segment_count": len(outputs),
                "inference_seconds": time.perf_counter() - started,
                "feature_type": self.feature_config.feature_type,
                "weight_file_size_bytes": self.weights_path.stat().st_size}

"""Spectrogram feature extraction, train-only normalization, and disk cache."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Iterable, Mapping

import numpy as np
import torch
import torchaudio.functional as audio_functional
from torch import Tensor


@dataclass(frozen=True)
class FeatureConfig:
    """STFT/Log-Mel parameters used to identify cached feature arrays."""

    feature_type: str = "log_mel"
    sample_rate: int = 16_000
    n_fft: int = 512
    hop_length: int = 160
    n_mels: int = 64
    center: bool = True
    eps: float = 1e-10

    def __post_init__(self) -> None:
        if self.feature_type not in {"stft_power", "log_mel"}:
            raise ValueError("feature_type must be 'stft_power' or 'log_mel'")
        if min(self.sample_rate, self.n_fft, self.hop_length, self.n_mels) <= 0:
            raise ValueError("Feature dimensions and sample rate must be positive")

    @property
    def frequency_bins(self) -> int:
        return self.n_fft // 2 + 1 if self.feature_type == "stft_power" else self.n_mels


def stft_power(waveform: Tensor, config: FeatureConfig | None = None) -> Tensor:
    """Compute a finite STFT power spectrogram with shape [257, frames]."""
    config = config or FeatureConfig(feature_type="stft_power")
    audio = torch.as_tensor(waveform, dtype=torch.float32).flatten()
    if audio.numel() == 0 or not torch.isfinite(audio).all():
        raise ValueError("Waveform must be non-empty and finite")
    spectrum = torch.stft(
        audio,
        n_fft=config.n_fft,
        hop_length=config.hop_length,
        win_length=config.n_fft,
        window=torch.hann_window(config.n_fft, device=audio.device),
        center=config.center,
        return_complex=True,
    )
    power = spectrum.abs().square()
    return torch.nan_to_num(power, nan=0.0, posinf=0.0, neginf=0.0)


def log_mel_spectrogram(waveform: Tensor, config: FeatureConfig | None = None) -> Tensor:
    """Compute natural-log Mel power with shape [n_mels, frames]."""
    config = config or FeatureConfig(feature_type="log_mel")
    power_config = FeatureConfig(
        feature_type="stft_power",
        sample_rate=config.sample_rate,
        n_fft=config.n_fft,
        hop_length=config.hop_length,
        center=config.center,
        eps=config.eps,
    )
    power = stft_power(waveform, power_config)
    mel_filter = audio_functional.melscale_fbanks(
        n_freqs=config.n_fft // 2 + 1,
        f_min=0.0,
        f_max=config.sample_rate / 2,
        n_mels=config.n_mels,
        sample_rate=config.sample_rate,
        norm="slaney",
        mel_scale="htk",
    ).to(device=power.device, dtype=power.dtype)
    mel_power = mel_filter.transpose(0, 1) @ power
    log_mel = torch.log(mel_power.clamp_min(config.eps))
    return torch.nan_to_num(log_mel, nan=0.0, posinf=0.0, neginf=0.0)


def extract_features(waveform: Tensor, config: FeatureConfig) -> Tensor:
    """Extract the configured feature matrix and enforce finite values."""
    if config.feature_type == "stft_power":
        return stft_power(waveform, config)
    return log_mel_spectrogram(waveform, config)


class FeatureNormalizer:
    """Per-frequency Z-score statistics fitted exclusively on training data."""

    def __init__(self, mean: Tensor | np.ndarray, std: Tensor | np.ndarray) -> None:
        self.mean = torch.as_tensor(mean, dtype=torch.float32).reshape(-1, 1)
        self.std = torch.as_tensor(std, dtype=torch.float32).reshape(-1, 1).clamp_min(1e-8)
        if self.mean.shape != self.std.shape:
            raise ValueError("mean and std must have matching shapes")

    @classmethod
    def fit(cls, features: Iterable[Tensor]) -> "FeatureNormalizer":
        """Fit frequency-wise mean/std without retaining all matrices in RAM."""
        total = None
        total_sq = None
        count = 0
        for feature in features:
            array = torch.as_tensor(feature, dtype=torch.float64)
            if array.ndim != 2 or not torch.isfinite(array).all():
                raise ValueError("Each training feature must be a finite [frequency, time] matrix")
            sums = array.sum(dim=1)
            sums_sq = array.square().sum(dim=1)
            total = sums if total is None else total + sums
            total_sq = sums_sq if total_sq is None else total_sq + sums_sq
            count += array.shape[1]
        if not count or total is None or total_sq is None:
            raise ValueError("Cannot fit normalization without training features")
        mean = total / count
        variance = (total_sq / count - mean.square()).clamp_min(1e-12)
        return cls(mean.float(), variance.sqrt().float())

    def transform(self, feature: Tensor) -> Tensor:
        """Normalize a single [frequency, time] matrix."""
        matrix = torch.as_tensor(feature, dtype=torch.float32)
        if matrix.shape[0] != self.mean.shape[0]:
            raise ValueError("Feature frequency dimension does not match statistics")
        return torch.nan_to_num((matrix - self.mean) / self.std, nan=0.0, posinf=0.0, neginf=0.0)

    def save(
        self,
        path: str | Path,
        config: FeatureConfig | None = None,
        training_data_hash: str | None = None,
    ) -> None:
        """Save normalization statistics to JSON."""
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        payload = {"mean": self.mean.flatten().tolist(), "std": self.std.flatten().tolist()}
        if config is not None:
            payload["config"] = asdict(config)
            payload["config_hash"] = hashlib.sha256(_stable_json(asdict(config)).encode()).hexdigest()
        if training_data_hash is not None:
            payload["training_data_hash"] = training_data_hash
        destination.write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def load(
        cls,
        path: str | Path,
        expected_config: FeatureConfig | None = None,
        expected_training_data_hash: str | None = None,
    ) -> "FeatureNormalizer":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if expected_config is not None:
            expected_hash = hashlib.sha256(_stable_json(asdict(expected_config)).encode()).hexdigest()
            if payload.get("config_hash") != expected_hash:
                raise ValueError("Normalization statistics were fitted for a different feature configuration")
        if expected_training_data_hash is not None and payload.get("training_data_hash") != expected_training_data_hash:
            raise ValueError("Normalization statistics were fitted on a different training manifest")
        return cls(payload["mean"], payload["std"])


def _stable_json(value: Mapping[str, object]) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


class FeatureCache:
    """Config- and audio-hash keyed NumPy cache stored outside source control."""

    def __init__(self, root: str | Path, config: FeatureConfig) -> None:
        self.root = Path(root)
        self.config = config
        self.config_json = _stable_json(asdict(config))
        self.config_hash = hashlib.sha256(self.config_json.encode()).hexdigest()
        self.root.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def audio_hash(audio_path: str | Path) -> str:
        digest = hashlib.sha256()
        with Path(audio_path).open("rb") as audio_file:
            for chunk in iter(lambda: audio_file.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    def _paths(self, audio_hash: str) -> tuple[Path, Path]:
        key = hashlib.sha256(f"{audio_hash}:{self.config_hash}".encode()).hexdigest()
        return self.root / f"{key}.npy", self.root / f"{key}.json"

    def get_or_compute(self, audio_path: str | Path, compute: Callable[[], Tensor]) -> Tensor:
        """Load a valid feature cache entry or atomically compute and persist it."""
        audio_hash = self.audio_hash(audio_path)
        array_path, metadata_path = self._paths(audio_hash)
        if array_path.exists() and metadata_path.exists():
            try:
                metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                if metadata.get("audio_hash") == audio_hash and metadata.get("config_hash") == self.config_hash:
                    return torch.from_numpy(np.load(array_path, mmap_mode="r").copy()).float()
            except (OSError, ValueError, json.JSONDecodeError):
                pass

        feature = torch.as_tensor(compute(), dtype=torch.float32).cpu()
        if feature.ndim != 2 or not torch.isfinite(feature).all():
            raise ValueError("Cached features must be a finite 2D matrix")
        array_path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=self.root, suffix=".npy", delete=False) as tmp:
            temp_array = Path(tmp.name)
        try:
            np.save(temp_array, feature.numpy())
            os.replace(temp_array, array_path)
        finally:
            temp_array.unlink(missing_ok=True)
        metadata = {"audio_hash": audio_hash, "config_hash": self.config_hash, "config": json.loads(self.config_json)}
        metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
        return feature

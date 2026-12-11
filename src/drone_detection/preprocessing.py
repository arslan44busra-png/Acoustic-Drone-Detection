"""Audio loading and fixed-length waveform preparation."""

from __future__ import annotations

from dataclasses import dataclass
from math import gcd
from pathlib import Path
from typing import BinaryIO

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly
from torch import Tensor


class InvalidAudioError(ValueError):
    """Raised when an audio recording is empty, corrupt, or non-finite."""


@dataclass(frozen=True)
class AudioData:
    """A mono waveform and its sample rate."""

    waveform: Tensor
    sample_rate: int

    @property
    def duration_seconds(self) -> float:
        return self.waveform.numel() / self.sample_rate


def to_mono(waveform: Tensor | np.ndarray) -> Tensor:
    """Convert one or more channels to a single-channel float waveform.

    Two-dimensional input may be channel-first or sample-first. The smaller
    dimension (up to eight channels) is treated as the channel dimension.
    """
    audio = torch.as_tensor(waveform, dtype=torch.float32)
    if audio.ndim == 1:
        mono = audio
    elif audio.ndim == 2:
        if audio.shape[0] <= 8 and (audio.shape[0] <= audio.shape[1] or audio.shape[1] > 8):
            mono = audio.mean(dim=0)
        elif audio.shape[1] <= 8:
            mono = audio.mean(dim=1)
        else:
            raise InvalidAudioError(f"Cannot infer channel axis from shape {tuple(audio.shape)}")
    else:
        raise InvalidAudioError(f"Expected 1D or 2D audio, got {audio.ndim} dimensions")
    if mono.numel() == 0 or not torch.isfinite(mono).all():
        raise InvalidAudioError("Audio is empty or contains NaN/Inf values")
    return mono.contiguous()


def resample_audio(waveform: Tensor | np.ndarray, source_rate: int, target_rate: int) -> Tensor:
    """Resample a mono waveform with a polyphase anti-aliasing filter."""
    if source_rate <= 0 or target_rate <= 0:
        raise ValueError("Sample rates must be positive")
    mono = to_mono(waveform)
    if source_rate == target_rate:
        return mono
    common = gcd(source_rate, target_rate)
    values = resample_poly(mono.cpu().numpy(), target_rate // common, source_rate // common)
    result = torch.from_numpy(np.asarray(values, dtype=np.float32).copy())
    if not torch.isfinite(result).all():
        raise InvalidAudioError("Resampling produced NaN/Inf values")
    return result


def load_audio(
    source: str | Path | bytes | BinaryIO,
    target_sample_rate: int | None = 16_000,
) -> AudioData:
    """Read audio through SoundFile, convert to mono, and optionally resample."""
    try:
        if isinstance(source, bytes):
            import io

            source = io.BytesIO(source)
        samples, sample_rate = sf.read(source, dtype="float32", always_2d=True)
    except (RuntimeError, OSError, TypeError, ValueError) as exc:
        raise InvalidAudioError(f"Could not decode audio: {exc}") from exc
    if samples.size == 0 or sample_rate <= 0:
        raise InvalidAudioError("Audio file is empty or has an invalid sample rate")
    waveform = to_mono(torch.from_numpy(samples.T.copy()))
    if target_sample_rate is not None:
        waveform = resample_audio(waveform, int(sample_rate), target_sample_rate)
        sample_rate = target_sample_rate
    return AudioData(waveform=waveform, sample_rate=int(sample_rate))


def pad_or_trim(waveform: Tensor, target_samples: int) -> Tensor:
    """Right-pad a short waveform with zeros or trim a long one."""
    if target_samples <= 0:
        raise ValueError("target_samples must be positive")
    mono = to_mono(waveform)
    if mono.numel() >= target_samples:
        return mono[:target_samples].contiguous()
    return torch.nn.functional.pad(mono, (0, target_samples - mono.numel()))


def segment_audio(
    waveform: Tensor,
    segment_samples: int = 8_000,
    max_segments: int = 1,
    seed: int = 42,
    min_valid_fraction: float = 0.8,
) -> Tensor:
    """Select at most ``max_segments`` fixed windows, one source at a time.

    A seeded uniform crop avoids always taking the leading sound from long
    recordings. The per-recording cap prevents long recordings dominating the
    training set. Very short recordings are rejected rather than padded into a
    class-identifying silence pattern; accepted short clips are padded.
    """
    mono = to_mono(waveform)
    if segment_samples <= 0 or max_segments <= 0:
        raise ValueError("segment_samples and max_segments must be positive")
    if not 0.0 < min_valid_fraction <= 1.0:
        raise ValueError("min_valid_fraction must be in (0, 1]")
    if mono.numel() < segment_samples * min_valid_fraction:
        raise InvalidAudioError(
            f"Recording has {mono.numel()} samples; minimum is "
            f"{segment_samples * min_valid_fraction:.0f}"
        )
    if mono.numel() <= segment_samples:
        return pad_or_trim(mono, segment_samples).unsqueeze(0)

    rng = np.random.default_rng(seed)
    possible_starts = mono.numel() - segment_samples + 1
    count = min(max_segments, possible_starts)
    starts = rng.choice(possible_starts, size=count, replace=False)
    starts.sort()
    return torch.stack([mono[int(start) : int(start) + segment_samples] for start in starts])

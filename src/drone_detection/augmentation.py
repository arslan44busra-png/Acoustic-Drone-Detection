"""Optional waveform and spectrogram augmentation for training samples."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class AugmentationConfig:
    enabled: bool = False
    random_gain_db: tuple[float, float] = (-6.0, 6.0)
    gaussian_noise_std: float = 0.005
    max_time_shift_seconds: float = 0.05
    specaugment_frequency_mask: int = 8
    specaugment_time_mask: int = 8


def augment_waveform(
    waveform: Tensor,
    sample_rate: int,
    config: AugmentationConfig,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Apply random gain, additive Gaussian noise, and zero-filled time shift."""
    audio = torch.as_tensor(waveform, dtype=torch.float32).clone()
    if not config.enabled:
        return audio
    gain_db = torch.empty(1).uniform_(*config.random_gain_db, generator=generator).item()
    audio = audio * (10.0 ** (gain_db / 20.0))
    if config.gaussian_noise_std > 0:
        noise = torch.randn(audio.shape, dtype=audio.dtype, device=audio.device, generator=generator)
        audio = audio + noise * config.gaussian_noise_std
    max_shift = min(int(config.max_time_shift_seconds * sample_rate), audio.shape[-1] - 1)
    if max_shift > 0:
        shift = int(torch.randint(-max_shift, max_shift + 1, (1,), generator=generator).item())
        shifted = torch.zeros_like(audio)
        if shift > 0:
            shifted[..., shift:] = audio[..., :-shift]
        elif shift < 0:
            shifted[..., :shift] = audio[..., -shift:]
        else:
            shifted = audio
        audio = shifted
    return audio


def spec_augment(
    features: Tensor,
    frequency_mask_width: int = 8,
    time_mask_width: int = 8,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Mask random contiguous frequency and time bands in [frequency, time]."""
    output = torch.as_tensor(features, dtype=torch.float32).clone()
    if output.ndim != 2:
        raise ValueError("SpecAugment expects a [frequency, time] matrix")
    for axis, width in ((0, frequency_mask_width), (1, time_mask_width)):
        limit = min(max(0, width), output.shape[axis])
        if limit == 0:
            continue
        mask_width = int(torch.randint(0, limit + 1, (1,), generator=generator).item())
        if mask_width == 0:
            continue
        start = int(torch.randint(0, output.shape[axis] - mask_width + 1, (1,), generator=generator).item())
        slices = [slice(None), slice(None)]
        slices[axis] = slice(start, start + mask_width)
        output[tuple(slices)] = 0.0
    return output

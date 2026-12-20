"""Lightweight CNN for spectrogram-based binary classification."""

from __future__ import annotations

import torch
from torch import Tensor, nn


class DroneNetCNN(nn.Module):
    """Three-block CNN accepting [batch, 1, frequency, time] features."""

    def __init__(self, dropout: float = 0.3) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(16), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(64, 1))

    def forward(self, inputs: Tensor) -> Tensor:
        if inputs.ndim != 4 or inputs.shape[1] != 1:
            raise ValueError("Inputs must have shape [batch, 1, frequency, time]")
        return self.classifier(self.features(inputs)).squeeze(-1)


def count_parameters(model: nn.Module, trainable_only: bool = True) -> int:
    """Count model parameters, optionally restricting to trainable values."""
    return sum(p.numel() for p in model.parameters() if not trainable_only or p.requires_grad)

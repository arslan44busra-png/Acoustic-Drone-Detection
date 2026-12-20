"""Binary model evaluation, plots, and deployment-size/latency measurements."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Mapping

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    ConfusionMatrixDisplay, accuracy_score, average_precision_score,
    confusion_matrix, f1_score, precision_score, recall_score,
    roc_auc_score, roc_curve, precision_recall_curve,
)
from torch import nn
from torch.utils.data import DataLoader

from .model import count_parameters


def _safe_auc(metric: Any, targets: np.ndarray, scores: np.ndarray) -> float | None:
    if np.unique(targets).size < 2:
        return None
    return float(metric(targets, scores))


def calculate_metrics(targets: np.ndarray | torch.Tensor, probabilities: np.ndarray | torch.Tensor,
                      threshold: float = 0.5) -> dict[str, float | int | None | list[list[int]]]:
    """Calculate binary metrics with class 1 as the positive class."""
    y_true = np.asarray(torch.as_tensor(targets).detach().cpu()).astype(np.int64).reshape(-1)
    y_score = np.asarray(torch.as_tensor(probabilities).detach().cpu(), dtype=np.float64).reshape(-1)
    if y_true.size == 0 or y_true.size != y_score.size:
        raise ValueError("Targets and probabilities must have the same non-zero length")
    if not np.isin(y_true, (0, 1)).all():
        raise ValueError("Targets must contain only binary labels 0 and 1")
    if not np.isfinite(y_score).all() or ((y_score < 0) | (y_score > 1)).any():
        raise ValueError("Probabilities must be finite values between 0 and 1")
    predicted = (y_score >= threshold).astype(np.int64)
    matrix = confusion_matrix(y_true, predicted, labels=[0, 1])
    tn, fp, fn, tp = (int(value) for value in matrix.ravel())
    specificity = tn / (tn + fp) if tn + fp else None
    return {
        "accuracy": float(accuracy_score(y_true, predicted)),
        "precision": float(precision_score(y_true, predicted, zero_division=0)),
        "recall": float(recall_score(y_true, predicted, zero_division=0)),
        "f1_score": float(f1_score(y_true, predicted, zero_division=0)),
        "roc_auc": _safe_auc(roc_auc_score, y_true, y_score),
        "pr_auc": _safe_auc(average_precision_score, y_true, y_score),
        "specificity": specificity,
        "threshold": float(threshold),
        "sample_count": int(y_true.size),
        "confusion_matrix": matrix.astype(int).tolist(),
        "true_negative": tn, "false_positive": fp, "false_negative": fn, "true_positive": tp,
    }


def measure_cpu_latency(model: nn.Module, sample: torch.Tensor, *, warmup: int = 3,
                        repeats: int = 20) -> dict[str, float]:
    """Measure single-sample CPU forward latency in milliseconds."""
    if sample.ndim == 3:
        sample = sample.unsqueeze(0)
    if sample.shape[0] != 1 or warmup < 0 or repeats <= 0:
        raise ValueError("Provide one sample, non-negative warmup, and positive repeats")
    cpu_model = model.to("cpu").eval()
    cpu_sample = sample.detach().to("cpu")
    with torch.inference_mode():
        for _ in range(warmup):
            cpu_model(cpu_sample)
        timings = []
        for _ in range(repeats):
            start = time.perf_counter()
            cpu_model(cpu_sample)
            timings.append((time.perf_counter() - start) * 1000.0)
    values = np.asarray(timings)
    return {"mean_ms": float(values.mean()), "median_ms": float(np.median(values)),
            "p95_ms": float(np.percentile(values, 95)), "repeats": int(repeats)}


def _save_plots(targets: np.ndarray, probabilities: np.ndarray, metrics: Mapping[str, Any],
                output_dir: Path, name: str) -> dict[str, str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    y_pred = (probabilities >= float(metrics["threshold"])).astype(np.int64)
    paths: dict[str, str] = {}
    fig, axis = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay(confusion_matrix(targets, y_pred, labels=[0, 1]),
                           display_labels=["No-drone (0)", "Drone (1)"]).plot(ax=axis, colorbar=False)
    axis.set_title(f"Confusion matrix: {name}")
    fig.tight_layout()
    path = output_dir / f"{name}_confusion_matrix.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    paths["confusion_matrix"] = str(path)

    fig, axis = plt.subplots(figsize=(5, 4))
    if np.unique(targets).size == 2:
        false_positive_rate, true_positive_rate, _ = roc_curve(targets, probabilities)
        axis.plot(false_positive_rate, true_positive_rate,
                  label=f"ROC-AUC = {metrics['roc_auc']:.3f}")
    else:
        axis.text(0.5, 0.5, "ROC-AUC i?in iki s?n?f gerekir", ha="center", va="center")
    axis.plot([0, 1], [0, 1], "--", color="gray", label="Rastgele temel")
    axis.set(xlabel="False Positive Rate", ylabel="True Positive Rate", title=f"ROC: {name}", xlim=(0, 1), ylim=(0, 1))
    axis.legend(loc="lower right")
    fig.tight_layout()
    path = output_dir / f"{name}_roc.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    paths["roc"] = str(path)

    fig, axis = plt.subplots(figsize=(5, 4))
    if np.unique(targets).size == 2:
        precision, recall, _ = precision_recall_curve(targets, probabilities)
        axis.plot(recall, precision, label=f"PR-AUC = {metrics['pr_auc']:.3f}")
    else:
        axis.text(0.5, 0.5, "PR-AUC i?in iki s?n?f gerekir", ha="center", va="center")
    axis.set(xlabel="Recall", ylabel="Precision", title=f"Precision-Recall: {name}", xlim=(0, 1), ylim=(0, 1))
    axis.legend(loc="lower left")
    fig.tight_layout()
    path = output_dir / f"{name}_precision_recall.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    paths["precision_recall"] = str(path)
    return paths


def evaluate_model(model: nn.Module, loader: DataLoader, output_dir: str | Path, *,
                   model_path: str | Path | None = None, device: str | torch.device = "cpu",
                   threshold: float = 0.5, experiment_name: str = "evaluation",
                   latency_repeats: int = 20, metadata: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Evaluate a model on one explicitly supplied split and persist JSON/CSV/PNG."""
    if len(loader) == 0:
        raise ValueError("Evaluation DataLoader is empty")
    selected_device = torch.device(device)
    model = model.to(selected_device).eval()
    all_probabilities: list[torch.Tensor] = []
    all_targets: list[torch.Tensor] = []
    latency_sample = None
    with torch.inference_mode():
        for inputs, targets in loader:
            if latency_sample is None and inputs.shape[0]:
                latency_sample = inputs[0].detach().cpu()
            logits = model(inputs.to(selected_device, non_blocking=True)).reshape(-1)
            all_probabilities.append(torch.sigmoid(logits).cpu())
            all_targets.append(targets.reshape(-1).cpu())
    y_true = torch.cat(all_targets).numpy().astype(np.int64)
    y_probability = torch.cat(all_probabilities).numpy()
    metrics = calculate_metrics(y_true, y_probability, threshold)
    if latency_sample is None:
        raise ValueError("Evaluation DataLoader contains no samples")
    latency = measure_cpu_latency(model, latency_sample, repeats=latency_repeats)
    weight_size = Path(model_path).stat().st_size if model_path is not None else None
    metrics.update({
        "experiment": experiment_name,
        "parameter_count": count_parameters(model, trainable_only=False),
        "weight_file_size_bytes": int(weight_size) if weight_size is not None else None,
        "cpu_inference_latency": latency,
        "metadata": dict(metadata or {}),
    })
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    plots = _save_plots(y_true, y_probability, metrics, destination, experiment_name)
    metrics["plots"] = plots
    json_path = destination / f"{experiment_name}_metrics.json"
    json_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    csv_path = destination / f"{experiment_name}_metrics.csv"
    flat = {key: value for key, value in metrics.items() if not isinstance(value, (dict, list))}
    import csv
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(flat))
        writer.writeheader()
        writer.writerow(flat)
    metrics["json_path"] = str(json_path)
    metrics["csv_path"] = str(csv_path)
    return metrics

from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import torch
from torch.utils.data import DataLoader, TensorDataset

from drone_detection.evaluation import calculate_metrics, evaluate_model
from drone_detection.model import DroneNetCNN


def test_binary_metrics_values_and_single_class_auc() -> None:
    result = calculate_metrics([0, 0, 1, 1], [0.1, 0.8, 0.7, 0.9])
    assert result["confusion_matrix"] == [[1, 1], [0, 2]]
    assert result["accuracy"] == 0.75
    assert result["specificity"] == 0.5
    assert result["roc_auc"] == 0.75
    single = calculate_metrics([1, 1], [0.2, 0.9])
    assert single["roc_auc"] is None and single["pr_auc"] is None


def test_evaluate_writes_json_csv_png_on_synthetic_data(tmp_path: Path) -> None:
    torch.manual_seed(9)
    model = DroneNetCNN().eval()
    inputs = torch.randn(6, 1, 32, 24)
    labels = torch.tensor([0, 1, 0, 1, 0, 1], dtype=torch.float32)
    loader = DataLoader(TensorDataset(inputs, labels), batch_size=2)
    result = evaluate_model(model, loader, tmp_path, experiment_name="synthetic", latency_repeats=2)
    assert result["sample_count"] == 6
    assert result["parameter_count"] > 0
    assert result["cpu_inference_latency"]["mean_ms"] > 0
    for path in [tmp_path / "synthetic_metrics.json", tmp_path / "synthetic_metrics.csv", *[Path(p) for p in result["plots"].values()]]:
        assert path.exists() and path.stat().st_size > 0

"""Training, validation metrics, CSV history, and resumable checkpoints."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader


def binary_metrics(logits: torch.Tensor, targets: torch.Tensor) -> dict[str, float]:
    predictions = (torch.sigmoid(logits) >= 0.5).to(torch.int64).reshape(-1)
    truth = (targets >= 0.5).to(torch.int64).reshape(-1)
    tp = int(((predictions == 1) & (truth == 1)).sum().item())
    fp = int(((predictions == 1) & (truth == 0)).sum().item())
    fn = int(((predictions == 0) & (truth == 1)).sum().item())
    accuracy = float((predictions == truth).float().mean().item()) if truth.numel() else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
    return {"accuracy": accuracy, "f1": f1}


def _run_epoch(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device,
               optimizer: torch.optim.Optimizer | None = None) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    total_loss = total = 0.0
    logits_all, targets_all = [], []
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for inputs, targets in loader:
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True).float().reshape(-1)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(inputs).reshape(-1)
            loss = criterion(logits, targets)
            if training:
                loss.backward()
                optimizer.step()
            total_loss += float(loss.item()) * targets.numel()
            total += targets.numel()
            logits_all.append(logits.detach().cpu())
            targets_all.append(targets.detach().cpu())
    if not total:
        raise ValueError("DataLoader is empty")
    metrics = binary_metrics(torch.cat(logits_all), torch.cat(targets_all))
    return {"loss": total_loss / total, **metrics}


def save_checkpoint(path: str | Path, model: nn.Module, optimizer: torch.optim.Optimizer,
                    epoch: int, best_f1: float, epochs_without_improvement: int,
                    history: list[dict[str, float]], best_model_state: dict[str, torch.Tensor] | None = None) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    torch.save({"model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
                "epoch": epoch, "best_f1": best_f1,
                "epochs_without_improvement": epochs_without_improvement, "history": history,
                "best_model_state_dict": best_model_state or model.state_dict()}, temporary)
    temporary.replace(destination)


def load_checkpoint(path: str | Path, model: nn.Module,
                    optimizer: torch.optim.Optimizer | None = None,
                    map_location: str | torch.device = "cpu") -> dict[str, Any]:
    state = torch.load(path, map_location=map_location, weights_only=False)
    model.load_state_dict(state["model_state_dict"])
    if optimizer is not None:
        optimizer.load_state_dict(state["optimizer_state_dict"])
    return state


def _write_history(path: str | Path, history: list[dict[str, float]]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fields = list(history[0]) if history else []
    with destination.open("w", newline="", encoding="utf-8") as stream:
        if fields:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(history)


def train_model(model: nn.Module, train_loader: DataLoader, validation_loader: DataLoader,
                checkpoint_path: str | Path, history_path: str | Path, *, learning_rate: float = 0.001,
                max_epochs: int = 30, patience: int = 5, device: str | torch.device | None = None,
                resume: bool = False) -> list[dict[str, float]]:
    """Train with validation F1 checkpoint selection and optional resume."""
    if max_epochs <= 0 or patience <= 0:
        raise ValueError("max_epochs and patience must be positive")
    selected_device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model.to(selected_device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    criterion = nn.BCEWithLogitsLoss()
    start_epoch, best_f1, stale, history = 0, float("-inf"), 0, []
    best_model_state = None
    checkpoint = Path(checkpoint_path)
    if resume and checkpoint.exists():
        state = load_checkpoint(checkpoint, model, optimizer, selected_device)
        start_epoch = int(state["epoch"]) + 1
        best_f1 = float(state["best_f1"])
        stale = int(state["epochs_without_improvement"])
        history = list(state["history"])
        best_model_state = state.get("best_model_state_dict", model.state_dict())
    for epoch in range(start_epoch, max_epochs):
        train_metrics = _run_epoch(model, train_loader, criterion, selected_device, optimizer)
        val_metrics = _run_epoch(model, validation_loader, criterion, selected_device)
        row = {"epoch": float(epoch + 1), **{f"train_{k}": v for k, v in train_metrics.items()},
               **{f"validation_{k}": v for k, v in val_metrics.items()}}
        history.append(row)
        improved = val_metrics["f1"] > best_f1
        if improved:
            best_f1, stale = val_metrics["f1"], 0
            best_model_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        else:
            stale += 1
        save_checkpoint(checkpoint, model, optimizer, epoch, best_f1, stale, history, best_model_state)
        _write_history(history_path, history)
        print(f"Epoch {epoch + 1}/{max_epochs} | train loss {train_metrics['loss']:.4f}, "
              f"accuracy {train_metrics['accuracy']:.4f}, F1 {train_metrics['f1']:.4f} | "
              f"validation loss {val_metrics['loss']:.4f}, accuracy {val_metrics['accuracy']:.4f}, "
              f"F1 {val_metrics['f1']:.4f}")
        if stale >= patience:
            break
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
    return history

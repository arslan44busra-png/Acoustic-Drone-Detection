from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset

from drone_detection.model import DroneNetCNN, count_parameters
from drone_detection.training import load_checkpoint, train_model


def test_model_forward_backward_and_output_shapes() -> None:
    model = DroneNetCNN()
    for shape in ((3, 1, 64, 51), (2, 1, 257, 51)):
        inputs = torch.randn(*shape)
        outputs = model(inputs)
        assert outputs.shape == (shape[0],)
        loss = torch.nn.BCEWithLogitsLoss()(outputs, torch.randint(0, 2, (shape[0],)).float())
        loss.backward()
        assert any(parameter.grad is not None for parameter in model.parameters())
        model.zero_grad(set_to_none=True)
    assert count_parameters(model) < 100_000


def test_small_training_and_checkpoint_round_trip(tmp_path: Path) -> None:
    torch.manual_seed(7)
    x = torch.randn(12, 1, 32, 24)
    y = (x.mean(dim=(1, 2, 3)) > 0).float()
    loader = DataLoader(TensorDataset(x, y), batch_size=4, shuffle=False)
    model = DroneNetCNN()
    checkpoint = tmp_path / "checkpoint.pt"
    history_file = tmp_path / "history.csv"
    history = train_model(model, loader, loader, checkpoint, history_file, max_epochs=2, patience=2, device="cpu")
    assert len(history) == 2
    assert checkpoint.exists() and history_file.exists()
    expected = {key: value.clone() for key, value in model.state_dict().items()}
    restored = DroneNetCNN()
    state = load_checkpoint(checkpoint, restored)
    restored.load_state_dict(state["best_model_state_dict"])
    for key, value in expected.items():
        assert torch.equal(value, restored.state_dict()[key])
    more = train_model(restored, loader, loader, checkpoint, history_file, max_epochs=3, patience=2, device="cpu", resume=True)
    assert len(more) >= len(history)

from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from drone_detection.features import FeatureConfig, FeatureNormalizer
from drone_detection.inference import DroneInference
from drone_detection.model import DroneNetCNN


def test_inference_on_synthetic_audio_and_missing_weights(tmp_path: Path) -> None:
    weights = tmp_path / "weights.pt"
    normalizer_path = tmp_path / "normalizer.json"
    model = DroneNetCNN()
    torch.save(model.state_dict(), weights)
    config = FeatureConfig()
    FeatureNormalizer(np.zeros(64), np.ones(64)).save(normalizer_path, config=config)
    audio_path = tmp_path / "synthetic.wav"
    sf.write(audio_path, np.sin(np.arange(16_000) * 2 * np.pi * 220 / 16_000).astype(np.float32), 16_000)
    predictor = DroneInference(weights, normalizer_path, config, device="cpu")
    result = predictor.predict(audio_path)
    assert result["segment_count"] == 2
    assert result["file_prediction"] in {"Drone", "No Drone"}
    assert len(result["segments"]) == 2
    assert 0 <= result["drone_probability"] <= 1
    try:
        DroneInference(tmp_path / "absent.pt", normalizer_path, config)
    except FileNotFoundError as error:
        assert "a??rl?klar?" in str(error)
    else:
        raise AssertionError("Eksik a??rl?kta anla??l?r hata bekleniyordu")


def test_streamlit_demo_module_imports() -> None:
    import ast
    app_path = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"
    ast.parse(app_path.read_text(encoding="utf-8"))

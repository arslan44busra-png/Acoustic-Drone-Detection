from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from drone_detection.features import FeatureConfig, FeatureNormalizer
from drone_detection.inference import DroneInference, inference_windows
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
    assert result["segments"][0]["start_seconds"] == 0.0
    assert result["segments"][1]["start_seconds"] == 0.5
    assert result["segments"][1]["end_seconds"] == 1.0
    assert result["maximum_segment_probability"] >= result["drone_probability"]
    assert 0 <= result["positive_segment_count"] <= result["segment_count"]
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


def test_inference_windows_cover_entire_recording_in_order():
    waveform = torch.arange(19000, dtype=torch.float32)
    rows = list(inference_windows(waveform, 8000))
    assert [(s, e) for s, e, _ in rows] == [(0, 8000), (8000, 16000), (11000, 19000)]
    for start, end, segment in rows:
        assert segment.shape == (8000,)
        assert torch.equal(segment, waveform[start:end])


def test_inference_windows_pad_sufficient_final_fraction():
    waveform = torch.ones(15000)
    rows = list(inference_windows(waveform, 8000))
    assert [(s, e) for s, e, _ in rows] == [(0, 8000), (8000, 15000)]
    assert torch.all(rows[-1][2][:7000] == 1)
    assert torch.all(rows[-1][2][7000:] == 0)

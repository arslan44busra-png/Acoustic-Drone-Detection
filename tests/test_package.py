from pathlib import Path

import yaml

import drone_detection


ROOT = Path(__file__).resolve().parents[1]


def test_package_imports_with_version() -> None:
    assert drone_detection.__version__ == "0.1.0"


def test_baseline_config_has_expected_values() -> None:
    config_path = ROOT / "configs" / "baseline.yaml"
    with config_path.open(encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)

    assert config["audio"]["sample_rate"] == 16000
    assert config["audio"]["mono"] is True
    assert config["audio"]["segment_seconds"] == 0.5
    assert config["features"]["n_fft"] == 512
    assert config["features"]["hop_length"] == 160
    assert config["features"]["n_mels"] == 64
    assert config["training"]["seed"] == 42
    assert config["training"]["batch_size"] == 64
    assert config["training"]["learning_rate"] == 0.001
    assert config["training"]["epochs"] == 30
    assert config["training"]["early_stopping_patience"] == 5
    assert config["data"]["samples_per_class"] == 5000
    assert config["data"]["smoke_samples_per_class"] < config["data"]["samples_per_class"]
    assert config["data"]["split_ratios"] == [0.70, 0.15, 0.15]

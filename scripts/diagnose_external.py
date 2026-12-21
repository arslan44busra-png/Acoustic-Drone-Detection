"""Report unchanged-model results for independent audio files in two folders."""
from __future__ import annotations
import argparse
import csv
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from drone_detection.inference import DroneInference

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=ROOT / "external_test")
    parser.add_argument("--output", type=Path, default=ROOT / "external_diagnostics.csv")
    parser.add_argument("--weights", type=Path, default=ROOT / "results/training/dads/full/dronenet_best.pt")
    parser.add_argument("--normalizer", type=Path, default=ROOT / "app/assets/training_normalization.json")
    args = parser.parse_args()
    predictor = DroneInference(args.weights, args.normalizer)
    rows = []
    for folder, label in (("drone", "Drone"), ("no_drone", "No Drone")):
        for path in sorted((args.input / folder).rglob("*")):
            if not path.is_file() or path.suffix.lower() not in {".wav", ".flac", ".ogg", ".aiff", ".aif"}:
                continue
            try:
                r = predictor.predict(path)
                result = {
                    "file": str(path.relative_to(args.input)), "expected": label,
                    "prediction": r["file_prediction"], "mean_score": r["drone_probability"],
                    "max_score": r["maximum_segment_probability"],
                    "positive_segments": r["positive_segment_count"],
                    "segment_count": r["segment_count"],
                    "correct": int(r["file_prediction"] == label), "error": "",
                }
            except (OSError, RuntimeError, ValueError) as exc:
                result = {"file": str(path.relative_to(args.input)), "expected": label, "error": str(exc)}
            rows.append(result)
            print(result)
    if not rows:
        raise SystemExit("No audio. Add labeled files under external_test/drone and external_test/no_drone.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["file", "expected", "prediction", "mean_score", "max_score",
                    "positive_segments", "segment_count", "correct", "error"])
        writer.writeheader()
        writer.writerows(rows)
    print("Saved:", args.output)
if __name__ == "__main__":
    main()

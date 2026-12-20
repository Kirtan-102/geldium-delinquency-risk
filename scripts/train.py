"""Train, validate and save the delinquency model.

Usage:
    python scripts/train.py
    python scripts/train.py --data path/to/other.csv
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from geldium.training import run_training  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the Geldium delinquency-risk model.")
    parser.add_argument("--data", default=None, help="Path to a CSV (default: data/raw/delinquency_dataset.csv)")
    parser.add_argument("--no-save", action="store_true", help="Run without writing model files")
    args = parser.parse_args()

    meta = run_training(data_path=args.data, save=not args.no_save)
    gate = meta["gate"]
    print("\n" + "=" * 70)
    print(f"VALIDATION GATE: {gate['status']}")
    print(gate["message"])
    print("=" * 70)
    print(json.dumps({k: meta["test_metrics"][k] for k in
                      ("roc_auc", "recall", "precision", "f1", "accuracy", "flag_rate", "base_rate")}, indent=2))


if __name__ == "__main__":
    main()

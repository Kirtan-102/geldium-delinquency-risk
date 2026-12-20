"""Score a CSV of customers with the saved model.

Usage:
    python scripts/score.py --input customers.csv --output scored.csv [--reasons]

The input needs the columns listed in geldium.config.REQUIRED_SCORING_COLUMNS
(Income, Loan_Balance and Credit_Score may be blank).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from geldium.config import INTERVENTIONS  # noqa: E402
from geldium.predict import score  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="Score customers for delinquency risk.")
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", default="scored_customers.csv")
    ap.add_argument("--reasons", action="store_true", help="Add the top 3 reasons per customer")
    args = ap.parse_args()

    scored = score(pd.read_csv(args.input), with_reasons=args.reasons)
    scored["suggested_action"] = scored["risk_tier"].map(INTERVENTIONS)
    scored.to_csv(args.output, index=False)
    print(scored["risk_tier"].value_counts().to_string())
    print(f"\nSaved {len(scored)} scored customers -> {args.output}")
    print("NOTE: check the validation gate in models/metadata.json before acting on these scores.")


if __name__ == "__main__":
    main()

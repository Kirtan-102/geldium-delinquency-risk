"""Load the Geldium delinquency dataset."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from . import config
from .cleaning import clean


def load_raw(path: str | Path | None = None) -> pd.DataFrame:
    """Read the raw file exactly as supplied (no cleaning).

    CSV is the default (``data/raw/delinquency_dataset.csv``). The original workbook is saved in
    ``data/raw/original/`` but is written in the "strict" Open XML flavour, which pandas/openpyxl
    cannot always open. If you need to refresh the CSV, open the workbook in Excel and use
    *Save As -> CSV UTF-8*.
    """
    path = Path(path) if path else config.DATA_RAW_PATH
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Place the CSV at data/raw/delinquency_dataset.csv."
        )
    if path.suffix.lower() in {".xlsx", ".xlsm", ".xls"}:
        try:
            return pd.read_excel(path)
        except Exception as exc:  # noqa: BLE001 - give the user an actionable message
            raise RuntimeError(
                "Could not read the Excel file (it may use the 'strict' Open XML format). "
                "Open it in Excel and Save As CSV, then pass the CSV path."
            ) from exc
    return pd.read_csv(path)


def load_clean(path: str | Path | None = None) -> pd.DataFrame:
    """Load and standardise the dataset (labels, payment codes, numeric types). No imputation."""
    return clean(load_raw(path))


def split_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Return (features, target). All columns are kept in X (Age/Location stay available for
    fairness audits); the model pipeline itself only uses the columns listed in config."""
    y = df[config.TARGET].astype(int)
    X = df.drop(columns=[config.TARGET])
    return X, y

"""Shared serialization and path helpers for the FinSight AI FastAPI bridge."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

API_DIR = Path(__file__).resolve().parent
FRONTEND_DIR = API_DIR.parent
PROJECT_ROOT = FRONTEND_DIR.parent
OUTPUTS_DIR = PROJECT_ROOT / "outputs"


def clean_value(val: Any) -> Any:
    """Convert numpy/pandas scalars and NaN/Inf to JSON-safe Python primitives."""
    if val is None:
        return None
    if isinstance(val, (np.integer,)):
        return int(val)
    if isinstance(val, (np.floating, float)):
        f = float(val)
        return None if (math.isnan(f) or math.isinf(f)) else f
    if isinstance(val, (np.bool_, bool)):
        return bool(val)
    if isinstance(val, (pd.Timestamp,)):
        return val.isoformat()
    if isinstance(val, dict):
        return {str(k): clean_value(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [clean_value(v) for v in val]
    try:
        if pd.isna(val):
            return None
    except (TypeError, ValueError):
        pass
    return val


def df_to_records(df: pd.DataFrame | None) -> list[dict[str, Any]]:
    """Convert a DataFrame to a list of JSON-safe dictionaries."""
    if df is None or df.empty:
        return []
    records = df.replace({np.nan: None, np.inf: None, -np.inf: None}).to_dict(orient="records")
    return [clean_value(row) for row in records]


def read_csv_safe(path: Path) -> pd.DataFrame | None:
    """Read a CSV file if it exists, returning None on missing or parse errors."""
    if not path.is_file():
        return None
    try:
        return pd.read_csv(path, low_memory=False)
    except Exception:
        return None


def read_json_safe(path: Path) -> dict[str, Any] | None:
    """Read a JSON file if it exists, returning None on missing or parse errors."""
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return clean_value(data) if isinstance(data, dict) else {"data": clean_value(data)}
    except Exception:
        return None


def read_text_safe(path: Path) -> str | None:
    """Read a UTF-8 text/markdown file if it exists."""
    if not path.is_file():
        return None
    try:
        return path.read_text(encoding="utf-8")
    except Exception:
        return None

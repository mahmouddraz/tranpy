"""Boolean flag columns without pandas downcasting warnings."""

from __future__ import annotations

import pandas as pd

__all__ = ["as_flags"]


def as_flags(series: pd.Series, default: bool = False) -> pd.Series:
    """Missing values become ``default``, others ``bool(value)``."""
    out = series.astype(object)
    out[out.isna()] = default
    return out.astype(bool)

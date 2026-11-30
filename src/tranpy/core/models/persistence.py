"""Save and load fitted estimators safely with skops."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from tranpy.core.datasets.storage import verify_sha256
from tranpy.core.errors import ModelError
from tranpy.core.optional import require

__all__ = ["load_model", "save_model"]

_TRUSTED_PREFIXES = (
    "sklearn.",
    "numpy.",
    "scipy.",
    "tranpy.core.",
    "tranpy.",
    "builtins.",
    "collections.",
    "lightgbm.",
    "xgboost.",
)


def save_model(model: Any, path: str | Path) -> Path:
    """Write a fitted estimator to a skops file."""
    sio = require("skops.io", "persistence")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sio.dump(model, path)
    return path


def load_model(path: str | Path, *, sha256: str | None = None, trusted: Sequence[str] = ()) -> Any:
    """Load a skops estimator, verifying checksum and trusted types."""
    sio = require("skops.io", "persistence")
    if sha256 is not None:
        verify_sha256(path, sha256)
    untrusted = sio.get_untrusted_types(file=path)
    refused = [t for t in untrusted if not t.startswith(_TRUSTED_PREFIXES) and t not in trusted]
    if refused:
        raise ModelError(f"{path} contains untrusted types: {', '.join(refused)}")
    return sio.load(path, trusted=list(untrusted))

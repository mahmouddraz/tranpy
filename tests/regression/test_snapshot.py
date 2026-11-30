from __future__ import annotations

import json

import numpy as np
import pytest
from tests.regression.snapshot import SNAPSHOT, compute, current_platform

from tranpy.core.models import get_model_spec

RECORD = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
PINNED = RECORD["metrics"]
EXACT = RECORD.get("platform") == current_platform()
CROSS_PLATFORM_TOLERANCE = {"accuracy": 0.005, "roc_auc": 0.005}
CROSS_PLATFORM_CELL_FRACTION = 0.01
FAST = [k for k in PINNED if not k.endswith("/gaussian_process")]
SLOW = [k for k in PINNED if k.endswith("/gaussian_process")]


def _check(key: str) -> None:
    system, model = key.split("/")
    if not get_model_spec(model).is_available():
        pytest.skip(f"{model} backend not installed")
    actual = compute([model], (system,))[key]
    expected = PINNED[key]
    if EXACT:
        assert actual["confusion_matrix"] == expected["confusion_matrix"]
        for metric, value in expected.items():
            if metric != "confusion_matrix":
                assert actual[metric] == pytest.approx(value, rel=1e-9, abs=1e-12), metric
        return
    assert actual["n_samples"] == expected["n_samples"]
    cells = np.abs(np.array(actual["confusion_matrix"]) - np.array(expected["confusion_matrix"]))
    assert cells.max() <= CROSS_PLATFORM_CELL_FRACTION * expected["n_samples"], "confusion_matrix"
    for metric, tolerance in CROSS_PLATFORM_TOLERANCE.items():
        assert actual[metric] == pytest.approx(expected[metric], abs=tolerance), metric


@pytest.mark.parametrize("key", FAST)
def test_pinned_metrics(key: str) -> None:
    _check(key)


@pytest.mark.slow
@pytest.mark.parametrize("key", SLOW)
def test_pinned_metrics_slow_models(key: str) -> None:
    _check(key)

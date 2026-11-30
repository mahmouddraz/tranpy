"""Single-score threshold baselines evaluated like the ML benchmark."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.metrics import roc_curve
from sklearn.utils.validation import check_is_fitted

from tranpy.core.benchmark import Candidate
from tranpy.core.errors import ConfigurationError

__all__ = ["CRITERIA", "RuleCandidate", "ThresholdRule", "f1_threshold", "youden_threshold"]

CRITERIA = ("youden", "f1")


def youden_threshold(y: npt.ArrayLike, score: npt.ArrayLike) -> float:
    """Return the score threshold maximising Youden's J."""
    y_arr = np.asarray(y).astype(int)
    s = np.asarray(score, dtype=np.float64)
    if y_arr.shape != s.shape:
        raise ConfigurationError("one score per label")
    if not np.all(np.isfinite(s)):
        raise ConfigurationError("scores must be finite")
    classes = np.unique(y_arr)
    if classes.size < 2:
        return float("inf") if classes.size == 0 or classes[0] == 0 else float("-inf")
    fpr, tpr, thresholds = roc_curve(y_arr, s, drop_intermediate=False)
    j = tpr - fpr
    k = int(np.argmax(j))
    return float(thresholds[k])


def f1_threshold(y: npt.ArrayLike, score: npt.ArrayLike) -> float:
    """Return the score threshold maximising F1."""
    y_arr = np.asarray(y).astype(int)
    s = np.asarray(score, dtype=np.float64)
    if y_arr.shape != s.shape:
        raise ConfigurationError("one score per label")
    if not np.all(np.isfinite(s)):
        raise ConfigurationError("scores must be finite")
    classes = np.unique(y_arr)
    if classes.size < 2:
        return float("inf") if classes.size == 0 or classes[0] == 0 else float("-inf")
    order = np.argsort(-s, kind="stable")
    s_sorted, y_sorted = s[order], y_arr[order]
    tp = np.cumsum(y_sorted)
    fp = np.cumsum(1 - y_sorted)
    last = np.r_[s_sorted[1:] != s_sorted[:-1], True]
    tp, fp, cand = tp[last], fp[last], s_sorted[last]
    f1 = 2 * tp / (2 * tp + fp + (y_arr.sum() - tp))
    return float(cand[int(np.argmax(f1))])


class ThresholdRule(ClassifierMixin, BaseEstimator):  # type: ignore[misc]
    """Classify unstable when a signed score reaches a threshold."""

    def __init__(self, column: int = 0, direction: int = 1, criterion: str = "youden") -> None:
        self.column = column
        self.direction = direction
        self.criterion = criterion

    def _score(self, X: npt.ArrayLike) -> npt.NDArray[np.float64]:
        if self.direction not in (1, -1):
            raise ConfigurationError("direction must be +1 or -1")
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[:, None]
        return float(self.direction) * arr[:, self.column]

    def fit(self, X: npt.ArrayLike, y: npt.ArrayLike) -> ThresholdRule:
        if self.criterion not in CRITERIA:
            raise ConfigurationError(f"unknown criterion {self.criterion!r}; use {CRITERIA}")
        rule = youden_threshold if self.criterion == "youden" else f1_threshold
        self.threshold_ = rule(y, self._score(X))
        self.best_threshold_ = self.threshold_
        self.classes_ = np.array([0, 1])
        return self

    def decision_function(self, X: npt.ArrayLike) -> npt.NDArray[np.float64]:
        """Return the signed raw score without a threshold."""
        return self._score(X)

    def predict(self, X: npt.ArrayLike) -> npt.NDArray[np.int64]:
        check_is_fitted(self, "threshold_")
        return (self._score(X) >= self.threshold_).astype(np.int64)


@dataclass(frozen=True)
class RuleCandidate(Candidate):
    """Fixed estimator wrapped as a benchmark candidate."""

    estimator: Any = None

    @property
    def name(self) -> str:
        return self.model

    def build(self, seed: int, **params: Any) -> Any:
        if params:
            raise ConfigurationError(f"candidate {self.model!r} takes no tuned parameters")
        if self.estimator is None:
            raise ConfigurationError(f"candidate {self.model!r} has no estimator")
        return clone(self.estimator)

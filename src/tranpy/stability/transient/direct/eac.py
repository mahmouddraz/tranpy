"""Equal-area criterion and critical clearing time via SMIB reduction."""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from scipy.optimize import brentq

from tranpy.core.errors import ConfigurationError
from tranpy.core.types import FloatArray

__all__ = [
    "DirectPrediction",
    "EqualAreaCriterion",
    "SmibCurve",
    "SmibEvent",
    "critical_clearing_angle",
    "critical_clearing_time",
    "smib_curve",
]


@dataclass(frozen=True)
class SmibCurve:
    """Per-unit electrical power curve of the SMIB equivalent."""

    pc_pu: float
    pmax_pu: float
    phi_rad: float

    def power(self, delta: float) -> float:
        return self.pc_pu + self.pmax_pu * math.sin(delta + self.phi_rad)

    def integral(self, a: float, b: float) -> float:
        """Integral of the power curve from a to b."""
        return self.pc_pu * (b - a) + self.pmax_pu * (
            math.cos(a + self.phi_rad) - math.cos(b + self.phi_rad)
        )


def smib_curve(
    y_reduced: npt.ArrayLike, emf_pu: npt.ArrayLike, delta_rad: npt.ArrayLike, machine: int
) -> SmibCurve:
    """SMIB curve of a machine with others at given angles."""
    y = np.asarray(y_reduced, dtype=np.complex128)
    e = np.asarray(emf_pu, dtype=np.float64)
    d = np.asarray(delta_rad, dtype=np.float64)
    k = machine
    a = b = 0.0
    for j in range(e.size):
        if j == k:
            continue
        g_kj, b_kj = y[k, j].real, y[k, j].imag
        a += e[k] * e[j] * (g_kj * math.cos(d[j]) - b_kj * math.sin(d[j]))
        b += e[k] * e[j] * (g_kj * math.sin(d[j]) + b_kj * math.cos(d[j]))
    return SmibCurve(
        pc_pu=e[k] ** 2 * y[k, k].real, pmax_pu=math.hypot(a, b), phi_rad=math.atan2(a, b)
    )


def critical_clearing_angle(
    pm_pu: float, during: SmibCurve, post: SmibCurve, delta0_rad: float
) -> float:
    """Clearing angle at which accelerating and decelerating areas are equal."""
    if post.pmax_pu <= 0 or abs(pm_pu - post.pc_pu) > post.pmax_pu:
        return delta0_rad
    delta_u = math.pi - math.asin((pm_pu - post.pc_pu) / post.pmax_pu) - post.phi_rad
    if delta_u <= delta0_rad:
        return delta0_rad

    def balance(delta_c: float) -> float:
        accel = pm_pu * (delta_c - delta0_rad) - during.integral(delta0_rad, delta_c)
        decel = post.integral(delta_c, delta_u) - pm_pu * (delta_u - delta_c)
        return accel - decel

    low, high = balance(delta0_rad), balance(delta_u)
    if low >= 0:
        return delta0_rad
    if high <= 0:
        return math.inf
    return float(brentq(balance, delta0_rad, delta_u, xtol=1e-10))


def critical_clearing_time(
    delta0_rad: float,
    delta_c_rad: float,
    accelerating_power_pu: float,
    inertia_s: float,
    frequency_hz: float,
) -> float:
    """Critical clearing time from the clearing angle, constant accelerating power."""
    if inertia_s <= 0 or frequency_hz <= 0:
        raise ConfigurationError("inertia and frequency must be positive")
    if math.isinf(delta_c_rad) or accelerating_power_pu <= 0:
        return math.inf
    omega_s = 2 * math.pi * frequency_hz
    return math.sqrt(
        4 * inertia_s * max(delta_c_rad - delta0_rad, 0.0) / (omega_s * accelerating_power_pu)
    )


@dataclass(frozen=True)
class SmibEvent:
    """One fault event reduced to its SMIB equivalent."""

    event_id: int
    pm_pu: float
    delta0_rad: float
    inertia_s: float
    during: SmibCurve
    post: SmibCurve
    clearing_s: float


@dataclass(frozen=True)
class DirectPrediction:
    """Conventional method predictions; label 1 means unstable."""

    event_id: npt.NDArray[np.int64]
    label: npt.NDArray[np.int64]
    margin_s: FloatArray
    cct_s: FloatArray
    compute_s: FloatArray


@dataclass(frozen=True)
class EqualAreaCriterion:
    """Equal-area criterion predictor of critical clearing time."""

    nominal_frequency_hz: float = 50.0

    def __post_init__(self) -> None:
        if self.nominal_frequency_hz <= 0:
            raise ConfigurationError("nominal_frequency_hz must be positive")

    def cct(self, event: SmibEvent) -> float:
        delta_c = critical_clearing_angle(event.pm_pu, event.during, event.post, event.delta0_rad)
        pa = event.pm_pu - event.during.power(event.delta0_rad)
        return critical_clearing_time(
            event.delta0_rad, delta_c, pa, event.inertia_s, self.nominal_frequency_hz
        )

    def predict(self, events: Sequence[SmibEvent]) -> DirectPrediction:
        """Predict each event by a scalar root search."""
        cct = np.empty(len(events))
        spent = np.empty(len(events))
        for i, event in enumerate(events):
            start = time.perf_counter()
            cct[i] = self.cct(event)
            spent[i] = time.perf_counter() - start
        clearing = np.array([e.clearing_s for e in events], dtype=np.float64)
        margin = cct - clearing
        return DirectPrediction(
            event_id=np.array([e.event_id for e in events], dtype=np.int64),
            label=(margin <= 0).astype(np.int64),
            margin_s=margin,
            cct_s=cct,
            compute_s=spent,
        )

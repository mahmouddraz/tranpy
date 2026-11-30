"""SIME single-machine equivalent and transient stability margin."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import numpy.typing as npt

from tranpy.core.errors import ConfigurationError, DataError
from tranpy.core.types import BoolArray, FloatArray

__all__ = [
    "CriticalCluster",
    "OmibTrajectory",
    "SimeResult",
    "critical_cluster",
    "inertia_coefficient",
    "omib",
    "sime_margin",
]

Kind = Literal["unstable", "stable", "stable_extrapolated", "undecided"]
Margin = tuple[Kind, float, float, float, float, float, float, float]
Arrays = tuple[
    FloatArray, FloatArray | None, FloatArray | None, FloatArray | None, FloatArray, FloatArray
]


def inertia_coefficient(kinetic: npt.ArrayLike, f0_hz: float = 50.0) -> FloatArray:
    """Return inertia coefficient M in power s^2/rad from H S_n."""
    return np.asarray(2.0 * np.asarray(kinetic, dtype=np.float64) / (2.0 * np.pi * f0_hz))


@dataclass(frozen=True)
class OmibTrajectory:
    """OMIB equivalent along a trajectory, one entry per step."""

    delta_rad: FloatArray
    omega: FloatArray
    pm: FloatArray
    pe: FloatArray
    pa: FloatArray
    m_eq: float
    m_c: float
    m_n: float
    critical: BoolArray


@dataclass(frozen=True)
class CriticalCluster:
    """Critical machines retained by critical_cluster, and why."""

    critical: BoolArray
    kind: str
    t_index: int
    n_candidates: int
    gap_rad: float


@dataclass(frozen=True)
class SimeResult:
    """SIME stability margin of one event."""

    eta: float
    kind: Kind
    variant: str
    t_u: float
    delta_u_rad: float
    omega_u: float
    t_r: float
    delta_r_rad: float
    pa_r: float
    m_eq: float
    critical: BoolArray
    cluster: CriticalCluster
    omib: OmibTrajectory
    reason: str = ""

    @property
    def unstable(self) -> bool:
        return self.kind == "unstable"


def _arrays(
    delta_t: npt.ArrayLike,
    omega_t: npt.ArrayLike | None,
    pm: npt.ArrayLike | None,
    pe_t: npt.ArrayLike | None,
    m: npt.ArrayLike,
    time: npt.ArrayLike | None,
) -> Arrays:
    d = np.asarray(delta_t, dtype=np.float64)
    if d.ndim != 2:
        raise ConfigurationError("delta_t must be (time steps, machines)")
    n_t, n = d.shape
    if n_t < 2:
        raise DataError(f"trajectory needs at least 2 time steps, got {n_t}")
    mm = np.asarray(m, dtype=np.float64)
    if mm.shape != (n,):
        raise ConfigurationError(f"M must have one entry per machine ({n}), got {mm.shape}")
    if np.any(mm <= 0):
        raise ConfigurationError("inertia coefficients must be positive")
    t = np.arange(n_t, dtype=np.float64) if time is None else np.asarray(time, dtype=np.float64)
    if t.shape != (n_t,):
        raise ConfigurationError("time must have one entry per time step")
    w = None if omega_t is None else np.asarray(omega_t, dtype=np.float64)
    if w is not None and w.shape != d.shape:
        raise ConfigurationError("omega_t and delta_t differ in shape")
    pe = None if pe_t is None else np.asarray(pe_t, dtype=np.float64)
    if pe is not None and pe.shape != d.shape:
        raise ConfigurationError("pe_t and delta_t differ in shape")
    p = None
    if pm is not None:
        p = np.asarray(pm, dtype=np.float64)
        if p.shape == (n,):
            p = np.broadcast_to(p, d.shape)
        elif p.shape != d.shape:
            raise ConfigurationError("pm must be (machines,) or (time steps, machines)")
    if (p is None) != (pe is None):
        raise ConfigurationError("pm and pe_t go together: give both or neither")
    return d, w, p, pe, mm, t


def _omib_batch(
    d: FloatArray,
    w: FloatArray | None,
    p: FloatArray | None,
    pe: FloatArray | None,
    m: FloatArray,
    t: FloatArray,
    crit: BoolArray,
) -> list[OmibTrajectory]:
    c = crit.astype(np.float64)
    wc = c * m
    wn = (1.0 - c) * m
    m_c = wc.sum(axis=1)
    m_n = wn.sum(axis=1)
    if np.any(m_c <= 0) or np.any(m_n <= 0):
        raise DataError("a decomposition leaves one group empty")
    m_eq = m_c * m_n / (m_c + m_n)
    delta = d @ wc.T / m_c - d @ wn.T / m_n
    if (w is None or p is None) and np.any(np.diff(t) <= 0):
        raise ConfigurationError("time must be strictly increasing for the finite differences")
    omega = np.gradient(delta, t, axis=0) if w is None else w @ wc.T / m_c - w @ wn.T / m_n
    if p is None or pe is None:
        pa = m_eq[None, :] * np.gradient(omega, t, axis=0)
        pm_eq = np.full_like(pa, np.nan)
        pe_eq = np.full_like(pa, np.nan)
    else:
        cn = 1.0 - c
        pm_eq = m_eq[None, :] * (p @ c.T / m_c - p @ cn.T / m_n)
        pe_eq = m_eq[None, :] * (pe @ c.T / m_c - pe @ cn.T / m_n)
        pa = pm_eq - pe_eq
    return [
        OmibTrajectory(
            delta_rad=delta[:, k],
            omega=omega[:, k],
            pm=pm_eq[:, k],
            pe=pe_eq[:, k],
            pa=pa[:, k],
            m_eq=float(m_eq[k]),
            m_c=float(m_c[k]),
            m_n=float(m_n[k]),
            critical=crit[k].copy(),
        )
        for k in range(crit.shape[0])
    ]


def omib(
    delta_t: npt.ArrayLike,
    omega_t: npt.ArrayLike | None,
    pm: npt.ArrayLike | None,
    pe_t: npt.ArrayLike | None,
    M: npt.ArrayLike,
    critical: npt.ArrayLike,
    *,
    time: npt.ArrayLike | None = None,
) -> OmibTrajectory:
    """Return the OMIB equivalent for a given critical machine set."""
    d, w, p, pe, m, t = _arrays(delta_t, omega_t, pm, pe_t, M, time)
    crit = np.asarray(critical, dtype=bool)
    if crit.shape != (d.shape[1],):
        raise ConfigurationError("critical must have one entry per machine")
    return _omib_batch(d, w, p, pe, m, t, crit[None, :])[0]


def _first_sign_change(x: FloatArray, upward: bool, start: int = 0) -> int | None:
    s = x[start:] if upward else -x[start:]
    hit = np.flatnonzero((s[:-1] < 0) & (s[1:] >= 0))
    return int(hit[0]) + 1 + start if hit.size else None


def _interp_zero(x: FloatArray, k: int, *ys: FloatArray) -> tuple[float, ...]:
    x0, x1 = x[k - 1], x[k]
    f = 0.0 if x1 == x0 else float(x0 / (x0 - x1))
    return tuple(float(y[k - 1] + f * (y[k] - y[k - 1])) for y in ys)


def _unstable_step(o: OmibTrajectory, start: int = 0) -> int | None:
    k = _first_sign_change(o.pa, upward=True, start=start)
    while k is not None:
        if o.omega[k] > 0:
            return k
        k = _first_sign_change(o.pa, upward=True, start=k)
    return None


def _return_step(o: OmibTrajectory, start: int = 0) -> int | None:
    k = _first_sign_change(o.omega, upward=False, start=start)
    return k if k is not None and o.pa[k] < 0 else None


def _extrapolated_delta_u(o: OmibTrajectory, stop: int, n_fit: int) -> float:
    lo = max(0, stop - n_fit)
    x, y = o.delta_rad[lo : stop + 1], o.pa[lo : stop + 1]
    if x.size < 2 or np.ptp(x) <= 0:
        return float("nan")
    slope, intercept = np.polyfit(x, y, 1)
    if slope <= 0:
        return float("nan")
    return float(-intercept / slope)


def _margin(o: OmibTrajectory, t: FloatArray, n_fit: int, start: int = 0) -> Margin:
    nan = float("nan")
    ku = _unstable_step(o, start)
    kr = _return_step(o, start)
    if ku is not None and (kr is None or ku <= kr):
        t_u, d_u, w_u = _interp_zero(o.pa, ku, t, o.delta_rad, o.omega)
        return "unstable", -0.5 * o.m_eq * w_u**2, t_u, d_u, w_u, nan, nan, nan
    if kr is not None:
        t_r, d_r, pa_r = _interp_zero(o.omega, kr, t, o.delta_rad, o.pa)
        d_u = _extrapolated_delta_u(o, kr - 1, n_fit)
        eta = 0.5 * abs(pa_r) * (d_u - d_r) if np.isfinite(d_u) and d_u > d_r else nan
        return "stable", eta, nan, d_u, nan, t_r, d_r, pa_r
    last = o.pa.size - 1
    if o.omega[last] > 0 and o.pa[last] < 0:
        d_u = _extrapolated_delta_u(o, last, n_fit)
        if np.isfinite(d_u) and d_u > o.delta_rad[last]:
            eta = (
                0.5 * abs(o.pa[last]) * (d_u - o.delta_rad[last])
                - 0.5 * o.m_eq * o.omega[last] ** 2
            )
            if eta >= 0:
                return "stable_extrapolated", eta, nan, d_u, nan, nan, nan, nan
            w_e = float(o.omega[last])
            return "unstable", eta, float(t[last]), d_u, w_e, nan, nan, nan
    if o.omega[last] > 0 and np.all(o.pa >= 0):
        w_e = float(o.omega[last])
        eta = -0.5 * o.m_eq * w_e**2
        return "unstable", eta, float(t[last]), float(o.delta_rad[last]), w_e, nan, nan, nan
    return "undecided", nan, nan, nan, nan, nan, nan, nan


def _candidates(
    d: FloatArray, n_gaps: int
) -> tuple[BoolArray, npt.NDArray[np.int64], FloatArray, BoolArray]:
    n_t, n = d.shape
    order = np.argsort(-d, axis=1, kind="stable")
    ranked = np.take_along_axis(d, order, axis=1)
    gaps = ranked[:, :-1] - ranked[:, 1:]
    k_top = min(n_gaps, n - 1)
    top = np.argsort(-gaps, axis=1, kind="stable")[:, :k_top]
    seen: dict[bytes, int] = {}
    masks: list[BoolArray] = []
    steps: list[int] = []
    widths: list[float] = []
    active: list[list[int]] = []
    for it in range(n_t):
        for cut in top[it]:
            mask = np.zeros(n, dtype=bool)
            mask[order[it, : cut + 1]] = True
            key = np.packbits(mask).tobytes()
            if key not in seen:
                seen[key] = len(masks)
                masks.append(mask)
                steps.append(it)
                widths.append(float(gaps[it, cut]))
                active.append([])
            active[seen[key]].append(it)
    act = np.zeros((n_t, len(masks)), dtype=bool)
    for k, its in enumerate(active):
        act[its, k] = True
    return np.asarray(masks), np.asarray(steps, dtype=np.int64), np.asarray(widths), act


def _gap_at(d: FloatArray, mask: BoolArray, step: int) -> float:
    return float(d[step, mask].min() - d[step, ~mask].max())


def _select(
    d: FloatArray,
    w: FloatArray | None,
    p: FloatArray | None,
    pe: FloatArray | None,
    m: FloatArray,
    t: FloatArray,
    n_gaps: int,
    n_fit: int,
) -> tuple[CriticalCluster, OmibTrajectory, Margin]:
    if d.shape[1] < 2:
        raise DataError("SIME needs at least two machines")
    masks, steps, widths, active = _candidates(d, n_gaps)
    omibs = _omib_batch(d, w, p, pe, m, t, masks)
    margins = [_margin(o, t, n_fit) for o in omibs]
    unstable = []
    for k, mg in enumerate(margins):
        if mg[0] != "unstable":
            continue
        step_u = int(np.searchsorted(t, mg[2], side="right") - 1)
        if active[min(step_u + 1, active.shape[0] - 1), k] or active[step_u, k]:
            unstable.append((mg[2], k))
    if unstable:
        t_first = min(unstable)[0]
        tol = float(np.median(np.diff(t))) if t.size > 1 else 0.0
        tied = [k for t_u, k in unstable if t_u <= t_first + tol]
        step_u = int(np.searchsorted(t, t_first, side="right") - 1)
        k = max(tied, key=lambda k: _gap_at(d, masks[k], step_u))
        gap = _gap_at(d, masks[k], step_u)
        cluster = CriticalCluster(masks[k], "unstable", step_u, len(masks), gap)
        return cluster, omibs[k], margins[k]
    best: tuple[float, int] | None = None
    for k, mg in enumerate(margins):
        if mg[0] not in ("stable", "stable_extrapolated"):
            continue
        step = int(np.argmax(omibs[k].delta_rad)) if mg[0] == "stable" else d.shape[0] - 1
        gap = _gap_at(d, masks[k], step)
        if best is None or gap > best[0]:
            best = (gap, k)
    if best is None:
        k = int(np.argmax(widths))
        cluster = CriticalCluster(masks[k], "undecided", int(steps[k]), len(masks), widths[k])
        return cluster, omibs[k], margins[k]
    gap, k = best
    step = int(np.argmax(omibs[k].delta_rad)) if margins[k][0] == "stable" else d.shape[0] - 1
    cluster = CriticalCluster(masks[k], "stable", step, len(masks), gap)
    return cluster, omibs[k], margins[k]


def critical_cluster(
    delta_t: npt.ArrayLike,
    M: npt.ArrayLike,
    *,
    time: npt.ArrayLike | None = None,
    omega_t: npt.ArrayLike | None = None,
    pm: npt.ArrayLike | None = None,
    pe_t: npt.ArrayLike | None = None,
    n_gaps: int = 5,
    n_fit: int = 3,
) -> CriticalCluster:
    """Return the critical machines of a post-clearing trajectory."""
    d, w, p, pe, m, t = _arrays(delta_t, omega_t, pm, pe_t, M, time)
    cluster, _, _ = _select(d, w, p, pe, m, t, n_gaps, n_fit)
    return cluster


def sime_margin(
    delta_t: npt.ArrayLike,
    omega_t: npt.ArrayLike | None,
    pm: npt.ArrayLike | None,
    pe_t: npt.ArrayLike | None,
    M: npt.ArrayLike,
    *,
    time: npt.ArrayLike | None = None,
    critical: npt.ArrayLike | None = None,
    n_gaps: int = 5,
    n_fit: int = 3,
) -> SimeResult:
    """Return the SIME margin of a trajectory starting at clearing."""
    d, w, p, pe, m, t = _arrays(delta_t, omega_t, pm, pe_t, M, time)
    if critical is None:
        cluster, o, mg = _select(d, w, p, pe, m, t, n_gaps, n_fit)
    else:
        crit = np.asarray(critical, dtype=bool)
        if crit.shape != (d.shape[1],):
            raise ConfigurationError("critical must have one entry per machine")
        o = _omib_batch(d, w, p, pe, m, t, crit[None, :])[0]
        mg = _margin(o, t, n_fit)
        cluster = CriticalCluster(crit, "given", 0, 1, _gap_at(d, crit, 0))
    kind, eta, t_u, d_u, w_u, t_r, d_r, pa_r = mg
    reason = ""
    if kind == "stable" and not np.isfinite(eta):
        reason = "no_unstable_angle" if not np.isfinite(d_u) else "unstable_angle_before_return"
    return SimeResult(
        eta=eta,
        kind=kind,
        variant="trajectory" if p is None else "recorded_pm",
        t_u=t_u,
        delta_u_rad=d_u,
        omega_u=w_u,
        t_r=t_r,
        delta_r_rad=d_r,
        pa_r=pa_r,
        m_eq=o.m_eq,
        critical=cluster.critical,
        cluster=cluster,
        omib=o,
        reason=reason,
    )

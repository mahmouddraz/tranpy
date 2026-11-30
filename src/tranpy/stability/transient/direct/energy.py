"""Kinetic-energy terms of the transient energy function at clearing."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import numpy.typing as npt
import pandas as pd

from tranpy.core.errors import ConfigurationError, DataError
from tranpy.core.types import BoolArray, FloatArray

__all__ = [
    "cct_normalised_energy",
    "coi_kinetic_energy",
    "corrected_kinetic_energy",
    "critical_group_by_largest_gap",
    "kinetic_energy_features",
]


def _check(dw: npt.ArrayLike, weights: npt.ArrayLike) -> tuple[FloatArray, FloatArray]:
    d = np.atleast_2d(np.asarray(dw, dtype=np.float64))
    w = np.atleast_2d(np.asarray(weights, dtype=np.float64))
    if w.shape[0] == 1 and d.shape[0] > 1:
        w = np.broadcast_to(w, d.shape)
    if d.shape != w.shape:
        raise ConfigurationError(f"speeds {d.shape} and weights {w.shape} differ in shape")
    if np.any(w < 0) or np.any(w.sum(axis=1) <= 0):
        raise ConfigurationError("inertia weights must be non-negative with a positive sum")
    return d, w


def coi_kinetic_energy(dw: npt.ArrayLike, weights: npt.ArrayLike) -> FloatArray:
    """Centre-of-inertia kinetic energy per event, in MJ."""
    d, w = _check(dw, weights)
    coi = (d * w).sum(axis=1) / w.sum(axis=1)
    return np.asarray(((d - coi[:, None]) ** 2 * w).sum(axis=1), dtype=np.float64)


def critical_group_by_largest_gap(
    excursion: npt.ArrayLike, online: npt.ArrayLike | None = None
) -> BoolArray:
    """Mark machines above the largest gap of sorted excursions."""
    x = np.atleast_2d(np.asarray(excursion, dtype=np.float64))
    on = np.ones_like(x, dtype=bool) if online is None else np.atleast_2d(online).astype(bool)
    if on.shape != x.shape:
        raise ConfigurationError("online mask and excursions differ in shape")
    critical = np.zeros_like(x, dtype=bool)
    for r in range(x.shape[0]):
        idx = np.flatnonzero(on[r])
        if idx.size < 2:
            raise DataError(f"row {r}: fewer than two committed machines")
        order = idx[np.argsort(-x[r, idx], kind="stable")]
        gaps = x[r, order[:-1]] - x[r, order[1:]]
        cut = int(np.argmax(gaps))
        critical[r, order[: cut + 1]] = True
    return critical


def corrected_kinetic_energy(
    dw: npt.ArrayLike, weights: npt.ArrayLike, critical: npt.ArrayLike
) -> FloatArray:
    """Corrected two-group kinetic energy per event; NaN for empty groups."""
    d, w = _check(dw, weights)
    c = np.atleast_2d(np.asarray(critical, dtype=bool))
    if c.shape != d.shape:
        raise ConfigurationError("critical mask and speeds differ in shape")
    wc = (w * c).sum(axis=1)
    wn = (w * ~c).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        omega_c = (w * c * d).sum(axis=1) / wc
        omega_n = (w * ~c * d).sum(axis=1) / wn
        m_eq = wc * wn / (wc + wn)
    out = m_eq * (omega_c - omega_n) ** 2
    out[(wc <= 0) | (wn <= 0)] = np.nan
    return np.asarray(out, dtype=np.float64)


def _machine_block(
    aligned: pd.DataFrame,
    rows: npt.NDArray[np.int64],
    instant: str,
    ids: list[str],
    var: str,
    case: str,
) -> FloatArray:
    names = [f"{instant}|{m}|{var}" for m in ids]
    missing = [n for n in names if n not in aligned.columns]
    if missing:
        raise DataError(f"case {case!r}: aligned columns missing, e.g. {missing[0]}")
    return np.asarray(aligned.iloc[rows][names].to_numpy(np.float64), dtype=np.float64)


def kinetic_energy_features(
    aligned: pd.DataFrame,
    cases: pd.Series,
    weights_by_case: Mapping[str, Mapping[str, float]],
    *,
    instant: str = "clear",
    reference: str = "pre",
) -> pd.DataFrame:
    """Kinetic-energy indices of every event from aligned machine features."""
    if len(cases) != len(aligned):
        raise ConfigurationError("one case per row")
    case_arr = np.asarray(cases, dtype=object)
    out = pd.DataFrame(
        np.nan, index=aligned.index, columns=["ke_coi_mj", "ke_corr_mj", "n_critical"]
    )
    for case in sorted(set(case_arr.tolist()), key=str):
        if case not in weights_by_case:
            raise DataError(f"no machine weights for case {case!r}")
        rows = np.flatnonzero(case_arr == case)
        ids = list(weights_by_case[case])
        w = np.array([weights_by_case[case][m] for m in ids], dtype=np.float64)
        dw = _machine_block(aligned, rows, instant, ids, "dw", str(case))
        excursion = _machine_block(aligned, rows, instant, ids, "dangle", str(case))
        excursion = excursion - _machine_block(aligned, rows, reference, ids, "dangle", str(case))
        critical = critical_group_by_largest_gap(excursion)
        out.iloc[rows, 0] = coi_kinetic_energy(dw, w)
        out.iloc[rows, 1] = corrected_kinetic_energy(dw, w, critical)
        out.iloc[rows, 2] = critical.sum(axis=1)
    return out


def cct_normalised_energy(
    ke_at_clearing: npt.ArrayLike,
    cct_brackets: pd.DataFrame,
    case: npt.ArrayLike,
    fault_line: npt.ArrayLike,
    clearing_time_s: npt.ArrayLike,
    sweep: npt.ArrayLike,
) -> FloatArray:
    """Kinetic energy at clearing over energy at the bracketed CCT."""
    ke = np.asarray(ke_at_clearing, dtype=np.float64)
    cases = np.asarray(case, dtype=object)
    lines = np.asarray(fault_line, dtype=np.float64)
    t_cl = np.asarray(clearing_time_s, dtype=np.float64)
    is_sweep = np.asarray(sweep, dtype=bool)
    if not ke.shape == cases.shape == lines.shape == t_cl.shape == is_sweep.shape:
        raise ConfigurationError("one value of every argument per event")
    needed = {"case", "fault_line", "t_stable_max", "t_unstable_min", "status"}
    if missing := sorted(needed - set(cct_brackets.columns)):
        raise DataError(f"cct_brackets lacks columns {missing}")
    out = np.full(ke.shape, np.nan)
    bracketed = cct_brackets[cct_brackets["status"] == "bracketed"]
    b_case = bracketed["case"].to_numpy(dtype=object)
    b_line = bracketed["fault_line"].to_numpy(dtype=np.float64)
    b_cct = 0.5 * (
        bracketed["t_stable_max"].to_numpy(dtype=np.float64)
        + bracketed["t_unstable_min"].to_numpy(dtype=np.float64)
    )
    for c, line, t_cct in zip(b_case, b_line, b_cct, strict=True):
        on_line = (cases == c) & (lines == line)
        pts = np.flatnonzero(on_line & is_sweep & np.isfinite(ke))
        if pts.size < 2:
            continue
        order = pts[np.argsort(t_cl[pts], kind="stable")]
        ke_cct = float(np.interp(t_cct, t_cl[order], ke[order]))
        if ke_cct > 0:
            out[on_line] = ke[on_line] / ke_cct
    return out

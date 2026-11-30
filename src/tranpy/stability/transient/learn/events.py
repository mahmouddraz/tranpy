"""Machine-learning inputs from the compact fault-event store."""

from __future__ import annotations

import itertools
import re
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from tranpy.core.errors import DataError
from tranpy.stability.transient.learn.lines import (
    LINE_PREFIX,
    CaseGrid,
    line_features,
    read_case_grid,
)

__all__ = [
    "ANGLE_SEPARATION_CAP_DEG",
    "AT_CLEARING",
    "FEATURE_SETS",
    "GRID_FEATURE_SETS",
    "INSTANTS",
    "LEAKY_COLUMNS",
    "SCENARIO_COLUMNS",
    "aligned_features",
    "cap_angle_separation",
    "case_machines",
    "check_no_leakage",
    "complete_events",
    "event_frame",
    "feature_sets",
    "line_pre_features",
    "population_counts",
    "read_case_grid",
    "system_features",
]

INSTANTS = ("pre", "fault", "clear")
AT_CLEARING = ("pre", "clear")

SCENARIO_COLUMNS = (
    "clearing_time_s",
    "fault_line",
    "fault_position",
    "fault_resistance_ohm",
    "fault_reactance_ohm",
    "operating_point",
    "mean_load_factor",
    "tan_phi",
)

LEAKY_COLUMNS = (
    "label",
    "tsi",
    "angle_separation_deg",
    "n_out_of_step",
    "traced",
    "simulation_end_s",
)

DEFAULT_EVENT_TYPE = "line_fault_3ph"
CLEARING_BANDS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, np.inf)

ANGLE_SEPARATION_CAP_DEG = 720.0

_CASE = re.compile(r"^(?P<hour>.+)_t(?P<tan>\d+)$")
_SNAP = re.compile(r"^snap:(?P<inst>[^|]+)\|(?P<gen>[^|]+)\|(?P<var>[^|]+)$")


def check_no_leakage(columns: Iterable[str]) -> None:
    """Raise DataError if a feature column derives from the outcome."""
    bad = [
        c
        for c in columns
        if c in LEAKY_COLUMNS
        or str(c).startswith("unstable_")
        or str(c).removeprefix(LINE_PREFIX) in LEAKY_COLUMNS
    ]
    if bad:
        raise DataError(f"outcome-derived columns in the features: {sorted(bad)}")


def cap_angle_separation(
    separation_deg: pd.Series, cap_deg: float = ANGLE_SEPARATION_CAP_DEG
) -> pd.Series:
    """Angle separation clipped to the cap, NaN kept."""
    if cap_deg <= 360.0:
        raise ValueError(f"the cap must lie above the 360 degree label threshold, got {cap_deg}")
    return separation_deg.astype(float).clip(upper=cap_deg)


def event_frame(events: pd.DataFrame) -> pd.DataFrame:
    """Events with grouping columns added and angle separation capped."""
    out = events.copy()
    if "angle_separation_deg" in out:
        out["angle_separation_deg"] = cap_angle_separation(out["angle_separation_deg"])
    parsed = out["case"].astype(str).str.extract(_CASE)
    if parsed["hour"].isna().any():
        bad = sorted(out.loc[parsed["hour"].isna(), "case"].astype(str).unique())
        raise DataError(f"case names without a _t<tan> suffix: {bad}")
    out["hour"] = parsed["hour"]
    if "tan_phi" not in out:
        out["tan_phi"] = parsed["tan"].astype(int) / 100.0
    if "event_type" not in out:
        out["event_type"] = DEFAULT_EVENT_TYPE
    if "kind" not in out:
        out["kind"] = np.where(out["shard"].astype(str) == "grid", "grid", "random")
    out["clearing_band"] = pd.cut(
        out["clearing_time_s"], CLEARING_BANDS, right=False, labels=_band_labels()
    ).astype(str)
    return out


def _band_labels() -> list[str]:
    edges = CLEARING_BANDS
    return [
        f"{a:.1f}-{b:.1f}s" if np.isfinite(b) else f">={a:.1f}s"
        for a, b in itertools.pairwise(edges)
    ]


def population_counts(events: pd.DataFrame, by: str = "case") -> dict[tuple[Any, int], int]:
    """Events per group and label, for subsample inclusion weights."""
    counts = events.groupby([by, "label"]).size()
    return {(key[0], int(key[1])): int(n) for key, n in counts.items()}  # type: ignore[index]


def case_machines(
    gen_map: Sequence[Sequence[str]],
    machines: pd.DataFrame,
    dynamics: pd.DataFrame,
) -> pd.DataFrame:
    """Stable identity and inertia of one case's snapshot generators."""
    gm = pd.DataFrame([list(r)[:2] for r in gen_map], columns=["gen", "machine"])
    ids = machines.drop_duplicates("machine").set_index("machine")["bus"].astype(str)
    dyn = dynamics.drop_duplicates("idx").set_index("idx")
    missing = sorted(set(gm["machine"]) - set(ids.index) | set(gm["machine"]) - set(dyn.index))
    if missing:
        raise DataError(f"snapshot machines without identity or dynamics: {missing[:10]}")
    out = gm.assign(
        machine_id=gm["machine"].map(ids),
        sn_mva=gm["machine"].map(dyn["Sn"]).astype(float),
    )
    out["kinetic_mws"] = gm["machine"].map(dyn["M"]).astype(float) / 2.0 * out["sn_mva"]
    if out["machine_id"].duplicated().any():
        dup = out.loc[out["machine_id"].duplicated(), "machine_id"].tolist()
        raise DataError(f"two snapshot machines share a machine id: {dup[:5]}")
    return out


def _snapshots(frame: pd.DataFrame, instants: Sequence[str]) -> dict[tuple[str, str, str], str]:
    found: dict[tuple[str, str, str], str] = {}
    for c in frame.columns:
        m = _SNAP.match(str(c))
        if m and m["inst"] in instants:
            found[(m["inst"], m["gen"], m["var"])] = c
    return found


def _case_blocks(
    events: pd.DataFrame,
    machines_by_case: Mapping[str, pd.DataFrame],
    instants: Sequence[str],
) -> Iterable[tuple[pd.Index, pd.DataFrame, dict[str, dict[str, np.ndarray]]]]:
    unknown = set(instants) - set(INSTANTS)
    if unknown:
        raise DataError(f"unknown instants {sorted(unknown)}; use {INSTANTS}")
    for case, rows in events.groupby("case", sort=True):
        if case not in machines_by_case:
            raise DataError(f"no machine table for case {case!r}")
        mt = machines_by_case[str(case)]
        cols = _snapshots(rows.dropna(axis=1, how="all"), instants)
        weights = mt["kinetic_mws"].to_numpy(np.float64)
        per_instant: dict[str, dict[str, np.ndarray]] = {}
        gens = mt["gen"].tolist()
        for inst in instants:
            arrays = {}
            for var in ("delta", "omega", "P", "Q", "V"):
                try:
                    names = [cols[(inst, g, var)] for g in gens]
                except KeyError as exc:
                    raise DataError(f"case {case!r}: snapshot {exc.args[0]} missing") from exc
                arrays[var] = rows[names].to_numpy(np.float64)
            coi = arrays["delta"] @ weights / weights.sum()
            per_instant[inst] = {
                "dangle": arrays["delta"] - coi[:, None],
                "dw": arrays["omega"] - 1.0,
                "P": arrays["P"],
                "Q": arrays["Q"],
                "V": arrays["V"],
            }
        yield rows.index, mt, per_instant


def _scenario(events: pd.DataFrame) -> pd.DataFrame:
    frame = event_frame(events) if "tan_phi" not in events else events
    present = [c for c in SCENARIO_COLUMNS if c in frame]
    return frame[present].astype(float)


def aligned_features(
    events: pd.DataFrame,
    machines_by_case: Mapping[str, pd.DataFrame],
    *,
    instants: Sequence[str] = ("pre",),
) -> pd.DataFrame:
    """Per-machine features aligned by stable machine id across cases."""
    blocks = []
    incomplete: list[Any] = []
    for index, mt, per_instant in _case_blocks(events, machines_by_case, instants):
        data: dict[str, np.ndarray] = {}
        for k, mid in enumerate(mt["machine_id"]):
            data[f"online|{mid}"] = np.ones(len(index))
            for inst in instants:
                for var, arr in per_instant[inst].items():
                    data[f"{inst}|{mid}|{var}"] = arr[:, k]
        block = pd.DataFrame(data, index=index)
        incomplete.extend(block.index[block.isna().any(axis=1)])
        blocks.append(block)
    machine_cols = pd.concat(blocks).reindex(events.index)
    machine_cols = machine_cols[sorted(machine_cols.columns)].fillna(0.0)
    machine_cols.loc[incomplete] = np.nan
    out = pd.concat([_scenario(events), machine_cols], axis=1)
    check_no_leakage(out.columns)
    return out


def system_features(
    events: pd.DataFrame,
    machines_by_case: Mapping[str, pd.DataFrame],
    *,
    instants: Sequence[str] = ("pre",),
) -> pd.DataFrame:
    """System-level snapshot features, independent of the committed machine set."""
    blocks = []
    for index, mt, per_instant in _case_blocks(events, machines_by_case, instants):
        w = mt["kinetic_mws"].to_numpy(np.float64)
        wn = w / w.sum()
        data: dict[str, Any] = {
            "kinetic_energy_mws": np.full(len(index), w.sum()),
            "n_machines": np.full(len(index), float(len(mt))),
        }
        for inst in instants:
            a = per_instant[inst]
            data[f"{inst}|angle_max"] = np.abs(a["dangle"]).max(axis=1)
            data[f"{inst}|angle_spread"] = a["dangle"].max(axis=1) - a["dangle"].min(axis=1)
            data[f"{inst}|angle_std"] = np.sqrt((a["dangle"] ** 2) @ wn)
            data[f"{inst}|dw_max"] = np.abs(a["dw"]).max(axis=1)
            data[f"{inst}|dw_coi"] = a["dw"] @ wn
            data[f"{inst}|p_total"] = a["P"].sum(axis=1)
            data[f"{inst}|q_total"] = a["Q"].sum(axis=1)
            data[f"{inst}|v_min"] = a["V"].min(axis=1)
            data[f"{inst}|v_mean"] = a["V"].mean(axis=1)
        blocks.append(pd.DataFrame(data, index=index))
    system = pd.concat(blocks).reindex(events.index)
    out = pd.concat([_scenario(events), system], axis=1)
    check_no_leakage(out.columns)
    return out


def line_pre_features(
    events: pd.DataFrame,
    machines_by_case: Mapping[str, pd.DataFrame],
    *,
    instants: Sequence[str] = (),
    grids: Mapping[str, CaseGrid] | None = None,
) -> pd.DataFrame:
    """Faulted-line descriptors plus scenario inputs and optional system features."""
    if grids is None:
        raise DataError("line features need the CaseGrid of every case (grids=)")
    parts = [_scenario(events)]
    if instants:
        parts = [system_features(events, machines_by_case, instants=instants)]
    parts.append(line_features(events, grids))
    out = pd.concat(parts, axis=1)
    check_no_leakage(out.columns)
    return out


FEATURE_SETS = {
    "system_pre": (system_features, ("pre",)),
    "system_clear": (system_features, AT_CLEARING),
    "aligned_pre": (aligned_features, ("pre",)),
    "aligned_clear": (aligned_features, AT_CLEARING),
    "line_pre": (line_pre_features, ()),
    "system_line_pre": (line_pre_features, ("pre",)),
    "system_line_clear": (line_pre_features, AT_CLEARING),
}

GRID_FEATURE_SETS = ("line_pre", "system_line_pre", "system_line_clear")


def feature_sets(
    events: pd.DataFrame,
    machines_by_case: Mapping[str, pd.DataFrame],
    names: Sequence[str] | None = None,
    grids: Mapping[str, CaseGrid] | None = None,
) -> dict[str, pd.DataFrame]:
    """Named feature sets of the events, rows in event order."""
    if names is None:
        names = tuple(n for n in FEATURE_SETS if grids is not None or n not in GRID_FEATURE_SETS)
    unknown = sorted(set(names) - set(FEATURE_SETS))
    if unknown:
        raise DataError(f"unknown feature sets {unknown}; use {sorted(FEATURE_SETS)}")
    out = {}
    for name in names:
        builder, instants = FEATURE_SETS[name]
        if name in GRID_FEATURE_SETS:
            out[name] = line_pre_features(events, machines_by_case, instants=instants, grids=grids)
        else:
            out[name] = builder(events, machines_by_case, instants=instants)
    return out


def complete_events(sets: Mapping[str, pd.DataFrame]) -> pd.Series:
    """Events without a missing value in any feature set."""
    masks = [~X.isna().any(axis=1) for X in sets.values()]
    keep = masks[0]
    for m in masks[1:]:
        keep = keep & m
    return keep

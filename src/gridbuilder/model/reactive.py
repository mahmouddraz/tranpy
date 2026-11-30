"""Reactive power of embedded units, loads and TSO compensation."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

__all__ = [
    "COMPENSATION_COLUMNS",
    "RULES",
    "ReactiveRange",
    "embedded_reactive_capability",
    "load_tan_phi",
    "read_compensation",
    "with_load_tan_phi",
]


@dataclass(frozen=True)
class ReactiveRange:
    """Reactive range as Q / P_b,inst, negative absorbs."""

    under: float
    over: float
    source: str


def _tan(cos_phi: float) -> float:
    return float(np.tan(np.arccos(cos_phi)))


RULES: Mapping[str, ReactiveRange] = {
    "4110": ReactiveRange(-_tan(0.95), _tan(0.95), "VDE-AR-N 4110:2018-11 cl. 10.2.2.2"),
    "4120-1": ReactiveRange(-_tan(0.975), _tan(0.90), "VDE-AR-N 4120:2018-11 cl. 10.2.2.2 var. 1"),
    "4120-2": ReactiveRange(-_tan(0.95), _tan(0.925), "VDE-AR-N 4120:2018-11 cl. 10.2.2.2 var. 2"),
    "4120-3": ReactiveRange(-_tan(0.925), _tan(0.95), "VDE-AR-N 4120:2018-11 cl. 10.2.2.2 var. 3"),
}
_RENEWABLE = ("Windenergie (Onshore", "Solare Strahlungsenergie")
_OWN_LOADS_EXCLUDED = ("hvdc/", "pump/")


def embedded_reactive_capability(
    machines: pd.DataFrame,
    *,
    rule: str = "4110",
    control: Literal["q_u", "cos_phi"] = "q_u",
    cos_phi_share: float = 1.0,
    min_active_share: float = 0.1,
    prefix: str = "embedded/",
) -> pd.DataFrame:
    """Return machines with connection-rule reactive range for embedded renewables."""
    limits = RULES[rule]
    table = machines.copy()
    chosen = table["mrid"].astype(str).str.startswith(prefix) & table["fuel"].astype(
        str
    ).str.startswith(_RENEWABLE)
    installed = table["max_p_mw"].astype(float)
    active = table["p_mw"].astype(float)
    eligible = chosen & table["in_service"].astype(bool) & active.ge(min_active_share * installed)
    eligible &= installed.gt(0)
    q_max = np.where(eligible, limits.over * installed, 0.0)
    q_min = np.where(eligible, limits.under * installed, 0.0)
    if "target_q_mvar" not in table:
        table["target_q_mvar"] = 0.0
    table.loc[chosen, "q_max_mvar"] = q_max[chosen.to_numpy()]
    table.loc[chosen, "q_min_mvar"] = q_min[chosen.to_numpy()]
    if control == "q_u":
        table.loc[chosen, "voltage_control"] = eligible[chosen]
        table.loc[chosen, "target_q_mvar"] = 0.0
    else:
        share = float(cos_phi_share)
        fixed = np.where(share >= 0, share * q_max, -share * q_min)
        table.loc[chosen, "voltage_control"] = False
        table.loc[chosen, "target_q_mvar"] = fixed[chosen.to_numpy()]
    return table


def load_tan_phi(load_share: float, *, industry_share: float = 0.75) -> float:
    """Return load tan phi at a share of annual peak."""
    share = float(np.clip(load_share, 0.0, 1.0))
    industry = _tan(0.925 + (0.975 - 0.925) * share)
    return industry_share * industry + (1.0 - industry_share) * _tan(0.99)


def with_load_tan_phi(loads: pd.DataFrame, tan_phi: float) -> pd.DataFrame:
    """Set q = p * tan phi on own loads."""
    table = loads.copy()
    own = ~table["mrid"].astype(str).str.startswith(_OWN_LOADS_EXCLUDED)
    table.loc[own, "q_mvar"] = table.loc[own, "p_mw"].astype(float) * tan_phi
    return table


COMPENSATION_COLUMNS = ("mrid", "bus_mrid", "kind", "q_max_mvar", "q_min_mvar", "target_v_pu")
_CONTROLLED = {"STATCOM", "SVC", "synchronous_condenser"}


def read_compensation(
    path: str | Path,
    buses: pd.DataFrame,
    *,
    with_assumptions: bool = False,
    switching: Literal["raise", "lower", "all"] = "raise",
    target_v_pu: float = 1.02,
) -> pd.DataFrame:
    """Return in-service compensation units on the model buses."""
    units = pd.read_csv(path)
    keep = units["in_model_with_assumptions" if with_assumptions else "in_model"].astype(bool)
    units = units[keep].reset_index(drop=True)
    bus_of = dict(zip(buses["name"], buses["mrid"], strict=False))
    units["bus_mrid"] = units["node"].map(bus_of)
    units = units.dropna(subset=["bus_mrid"])
    controlled = units["type"].isin(_CONTROLLED)
    capacitive = ~controlled & units["q_max_mvar"].astype(float).gt(0)
    on = controlled | (capacitive if switching == "raise" else ~capacitive)
    if switching == "all":
        on = pd.Series(True, index=units.index)
    units = units[on]
    return pd.DataFrame(
        {
            "mrid": [
                f"comp/{i}/{n}/{t}"
                for i, n, t in zip(units.index, units["node"], units["type"], strict=True)
            ],
            "bus_mrid": units["bus_mrid"].to_numpy(),
            "kind": np.where(units["type"].isin(_CONTROLLED), "controlled", "shunt"),
            "q_max_mvar": units["q_max_mvar"].astype(float).to_numpy(),
            "q_min_mvar": units["q_min_mvar"].astype(float).to_numpy(),
            "target_v_pu": target_v_pu,
        }
    )


def boundary_q_limits(
    lines: pd.DataFrame,
    injections: pd.DataFrame,
    *,
    share: float = 0.33,
    floor_mvar: float = 50.0,
) -> dict[str, float]:
    """Return symmetric reactive limit in Mvar per boundary injection."""
    if "status" in lines:
        lines = lines[lines["status"].fillna("in_operation").eq("in_operation")]
    mva = (
        (lines["rated_current_a"].astype(float) * lines["nominal_voltage_kv"].astype(float))
        * np.sqrt(3)
        / 1000.0
    )
    limits = {}
    for mrid, bus in zip(injections["mrid"], injections["bus_mrid"], strict=True):
        at = lines["bus1_mrid"].eq(bus) | lines["bus2_mrid"].eq(bus)
        limits[mrid] = max(share * float(np.nansum(mva[at])), floor_mvar)
    return limits

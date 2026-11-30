"""Gold grid model in pandapower, to cross-check pypowsybl."""

from __future__ import annotations

import copy
import warnings
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np
import pandas as pd

from tranpy.core.errors import DataError
from tranpy.core.optional import require
from tranpy.grids.case import _main_component, fuel_class
from tranpy.solvers.powerflow.powsybl import operating_lines

if TYPE_CHECKING:
    from tranpy.grids.tables import GridTables

__all__ = [
    "RESERVE_FUELS",
    "line_loading",
    "network_from_cim_tables",
    "network_topology",
    "reserve_room",
    "reserve_shortfall",
    "slack_weights",
]

_TRANSFORMER_MVA = 100.0
_FREQUENCY_HZ = 50.0
_UNLIMITED_Q_RATIO = 1e3
_NEIGHBOUR_Q_MVAR = 1e6
RESERVE_FUELS = (
    "Braunkohle",
    "Steinkohle",
    "Erdgas",
    "Mineralölprodukte",
    "Wasser",
    "Pumpspeicher",
)


def _shift_degree(row: Any, first_high: bool) -> float:
    angle = getattr(row, "phase_shift_deg", 0.0)
    if angle is None or np.isnan(angle):
        return 0.0
    return -float(angle) if first_high else float(angle)


def _plants(
    machines: pd.DataFrame,
    voltage_control: str,
    inverter_cos_phi: float,
    min_pv_mw: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    table = machines[machines["in_service"].astype(bool)].copy()
    table["inverter"] = table["fuel"].map(fuel_class).eq("inverter")
    if voltage_control == "table":
        table["pv"] = table["voltage_control"].astype(bool)
    else:
        synchronous = table[~table["inverter"]].groupby("bus_mrid")["p_mw"].sum()
        table["pv"] = ~table["inverter"] & (
            table["bus_mrid"].map(synchronous).fillna(0.0).ge(min_pv_mw)
        )
    pv = (
        table[table["pv"]]
        .groupby("bus_mrid", as_index=False)
        .agg(
            p_mw=("p_mw", "sum"), max_p_mw=("max_p_mw", "sum"), target_v_pu=("target_v_pu", "first")
        )
    )
    rest = table[~table["pv"]].copy()
    tan_phi = float(np.tan(np.arccos(inverter_cos_phi)))
    rest["q_mvar"] = rest["p_mw"] * tan_phi * rest["inverter"].astype(float)
    if "target_q_mvar" in rest:
        rest["q_mvar"] += rest["target_q_mvar"].astype(float).fillna(0.0)
    static = rest.groupby("bus_mrid", as_index=False).agg(
        p_mw=("p_mw", "sum"), q_mvar=("q_mvar", "sum")
    )
    return pv, static


def slack_weights(
    machines: pd.DataFrame,
    pv: pd.DataFrame,
    mode: str = "max_p",
    reserve_fuels: tuple[str, ...] = RESERVE_FUELS,
    direction: str = "up",
) -> pd.Series:
    """Distributed-slack weight per voltage-controlling bus, by bus mrid."""
    if mode == "max_p":
        return pd.Series(pv["max_p_mw"].to_numpy(dtype=float), index=pv["bus_mrid"])
    if mode not in ("reserve_headroom", "reserve_directional"):
        raise DataError(f"unknown slack_weights {mode!r}")
    if direction not in ("up", "down"):
        raise DataError(f"unknown slack direction {direction!r}")
    table = machines[machines["in_service"].astype(bool) & machines["fuel"].isin(reserve_fuels)]
    if mode == "reserve_directional" and direction == "down":
        low = table["min_p_mw"].astype(float).fillna(0.0)
        room = (table["p_mw"].astype(float) - low).clip(lower=0.0)
    else:
        room = (table["max_p_mw"].astype(float) - table["p_mw"].astype(float)).clip(lower=0.0)
    room = room.groupby(table["bus_mrid"]).sum().reindex(pv["bus_mrid"]).fillna(0.0)
    if not room.sum() > 0:
        raise DataError("no reserve-providing unit has headroom")
    return room / room.sum()


_slack_weights = slack_weights


def reserve_room(
    machines: pd.DataFrame, reserve_fuels: tuple[str, ...] = RESERVE_FUELS
) -> tuple[float, float]:
    """Upward and downward room in MW of reserve units."""
    g = machines[
        machines["in_service"].astype(bool)
        & machines["voltage_control"].astype(bool)
        & machines["fuel"].isin(reserve_fuels)
    ]
    p = g["p_mw"].astype(float)
    up = (g["max_p_mw"].astype(float) - p).clip(lower=0.0).sum()
    down = (p - g["min_p_mw"].astype(float).fillna(0.0)).clip(lower=0.0).sum()
    return float(up), float(down)


def reserve_shortfall(machines: pd.DataFrame, imbalance_mw: float) -> tuple[bool, str, float]:
    """Whether an imbalance exceeds the reserve room in its direction."""
    up, down = reserve_room(machines)
    direction = "up" if imbalance_mw >= 0 else "down"
    room = up if direction == "up" else down
    return bool(abs(imbalance_mw) > room), direction, room


def network_topology(tables: GridTables) -> Any:
    """pandapower buses, lines and transformers without any injections."""
    pp = require("pandapower", "pandapower")
    net = pp.create_empty_network(f_hz=_FREQUENCY_HZ, sn_mva=100.0)
    kv_of = dict(
        zip(tables.voltage_level["mrid"], tables.voltage_level["nominal_voltage_kv"], strict=False)
    )
    index: dict[str, Any] = {}
    row: Any
    for row in tables.busbar_section.itertuples():
        index[row.mrid] = pp.create_bus(
            net, vn_kv=float(kv_of[row.voltage_level_mrid]), name=row.mrid
        )

    lines = operating_lines(tables)
    lines = lines[lines["bus1_mrid"] != lines["bus2_mrid"]]
    for row in lines.itertuples():
        km = float(row.length_km) if float(row.length_km) > 0 else 1.0
        pp.create_line_from_parameters(
            net,
            index[row.bus1_mrid],
            index[row.bus2_mrid],
            length_km=km,
            r_ohm_per_km=float(row.r_ohm) / km,
            x_ohm_per_km=float(row.x_ohm) / km,
            c_nf_per_km=float(row.bch_s) / (2 * np.pi * _FREQUENCY_HZ) * 1e9 / km,
            max_i_ka=float(row.rated_current_a) / 1000.0,
            name=row.mrid,
        )
    transformers = tables.power_transformer
    transformers = transformers[transformers["bus1_mrid"] != transformers["bus2_mrid"]]
    for row in transformers.itertuples():
        u1, u2 = float(row.rated_u1_kv), float(row.rated_u2_kv)
        first_high = u1 >= u2
        z_base = u1**2 / _TRANSFORMER_MVA
        vkr = 100.0 * float(row.r_ohm) / z_base
        vk = 100.0 * float(np.hypot(row.r_ohm, row.x_ohm)) / z_base
        y_pu = float(np.hypot(row.g_s, row.b_s)) * z_base
        pp.create_transformer_from_parameters(
            net,
            hv_bus=index[row.bus1_mrid if first_high else row.bus2_mrid],
            lv_bus=index[row.bus2_mrid if first_high else row.bus1_mrid],
            sn_mva=_TRANSFORMER_MVA,
            vn_hv_kv=max(u1, u2),
            vn_lv_kv=min(u1, u2),
            vkr_percent=vkr,
            vk_percent=vk,
            pfe_kw=float(row.g_s) * u1**2 * 1000.0,
            i0_percent=100.0 * y_pu,
            shift_degree=_shift_degree(row, first_high),
            name=row.mrid,
        )

    pairs = list(zip(lines["bus1_mrid"], lines["bus2_mrid"], strict=False))
    pairs += list(zip(transformers["bus1_mrid"], transformers["bus2_mrid"], strict=False))
    net["tranpy_main"] = set(_main_component(list(index), pairs))

    return net


def network_from_cim_tables(
    tables: GridTables,
    *,
    voltage_control: Literal["table", "fuel"] = "table",
    inverter_cos_phi: float = 1.0,
    min_pv_mw: float = 0.0,
    q_limit_ratio: float | None = None,
    compensation: pd.DataFrame | None = None,
    slack_weights: Literal["max_p", "reserve_headroom", "reserve_directional"] = "max_p",
    slack_direction: Literal["up", "down"] = "up",
    topology: Any = None,
) -> Any:
    """Build the pandapower network of the gold tables."""
    pp = require("pandapower", "pandapower")
    net = network_topology(tables) if topology is None else copy.deepcopy(topology)
    index = dict(zip(net.bus["name"], net.bus.index, strict=True))
    main = net["tranpy_main"]
    pv, static = _plants(tables.synchronous_machine, voltage_control, inverter_cos_phi, min_pv_mw)
    candidates = pv[pv["bus_mrid"].isin(main)]
    if candidates.empty:
        raise DataError("no bus of the main component holds voltage")
    demand = (
        float(tables.energy_consumer["p_mw"].sum()) if "p_mw" in tables.energy_consumer else 0.0
    )
    if demand > float(pv["max_p_mw"].sum()) + float(static["p_mw"].sum()):
        warnings.warn(
            "load exceeds generator capacity; slack units pass max_p", RuntimeWarning, stacklevel=2
        )
    slack = candidates.loc[cast(Any, candidates["max_p_mw"].idxmax()), "bus_mrid"]
    weight = _slack_weights(
        tables.synchronous_machine, pv, slack_weights, direction=slack_direction
    )
    limit = _UNLIMITED_Q_RATIO if q_limit_ratio is None else q_limit_ratio
    row: Any
    for row in pv.itertuples():
        if row.bus_mrid == slack:
            pp.create_ext_grid(
                net,
                index[row.bus_mrid],
                vm_pu=float(row.target_v_pu),
                slack_weight=float(weight[row.bus_mrid]),
                name="slack",
            )
            pp.create_sgen(net, index[row.bus_mrid], p_mw=float(row.p_mw), name="slack dispatch")
            continue
        q = float(row.max_p_mw) * limit
        pp.create_gen(
            net,
            index[row.bus_mrid],
            p_mw=float(row.p_mw),
            vm_pu=float(row.target_v_pu),
            slack_weight=float(weight[row.bus_mrid]),
            min_q_mvar=-q,
            max_q_mvar=q,
            name=row.bus_mrid,
        )
    for row in static.itertuples():
        pp.create_sgen(
            net, index[row.bus_mrid], p_mw=float(row.p_mw), q_mvar=float(row.q_mvar),
            name=row.bus_mrid,
        )  # fmt: skip
    held = dict(zip(pv["bus_mrid"], pv["target_v_pu"].astype(float), strict=True))
    for row in tables.external_network_injection.itertuples():
        if row.bus_mrid in held:
            pp.create_sgen(net, index[row.bus_mrid], p_mw=float(row.p_mw), name=row.mrid)
            continue
        held[row.bus_mrid] = float(row.target_v_pu)
        pp.create_gen(
            net,
            index[row.bus_mrid],
            p_mw=float(row.p_mw),
            vm_pu=float(row.target_v_pu),
            slack_weight=0.0,
            min_q_mvar=-_NEIGHBOUR_Q_MVAR,
            max_q_mvar=_NEIGHBOUR_Q_MVAR,
            name=row.mrid,
        )
    for row in tables.energy_consumer.itertuples():
        pp.create_load(net, index[row.bus_mrid], p_mw=float(row.p_mw), q_mvar=float(row.q_mvar))
    if compensation is not None:
        _add_compensation(pp, net, index, compensation, held)
    return net


def _add_compensation(
    pp: Any, net: Any, index: dict[str, int], units: pd.DataFrame, held: dict[str, float]
) -> None:
    columns = ("mrid", "bus_mrid", "kind", "q_max_mvar", "q_min_mvar", "target_v_pu")
    for mrid, bus_mrid, kind, q_max, q_min, target in units[list(columns)].to_numpy().tolist():
        bus = index[str(bus_mrid)]
        if kind == "shunt":
            pp.create_shunt(net, bus, q_mvar=-float(q_max), p_mw=0.0, name=mrid)
            continue
        vm = held.setdefault(str(bus_mrid), float(target))
        pp.create_gen(
            net, bus, p_mw=0.0, vm_pu=vm, slack_weight=0.0,
            min_q_mvar=float(q_min), max_q_mvar=float(q_max), name=mrid,
        )  # fmt: skip


def line_loading(net: Any) -> pd.Series:
    """Largest end current over rated current per line, by mrid."""
    current = net.res_line[["i_from_ka", "i_to_ka"]].max(axis=1)
    loading = (current / net.line["max_i_ka"]).dropna()
    return pd.Series(loading.to_numpy(), index=net.line.loc[loading.index, "name"], name="loading")

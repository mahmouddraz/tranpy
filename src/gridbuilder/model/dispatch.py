"""Dispatch of real hours from published generation, load and flows."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import pandas as pd

from tranpy.grids.tables import GridTables

FUEL_TYPES: Mapping[str, tuple[str, ...]] = {
    "Biomasse": ("B01",),
    "Klärschlamm": ("B01",),
    "Braunkohle": ("B02",),
    "Grubengas": ("B03", "B04"),
    "Erdgas": ("B03", "B04"),
    "andere Gase": ("B03", "B04"),
    "Wasserstoff": ("B03", "B04"),
    "Steinkohle": ("B05",),
    "Mineralölprodukte": ("B06",),
    "Geothermie": ("B09",),
    "Pumpspeicher": ("B10",),
    "Wasser": ("B11", "B12"),
    "Solarthermie": ("B15",),
    "Solare Strahlungsenergie": ("B16",),
    "nicht biogener Abfall": ("B17",),
    "Windenergie (Offshore-Anlage)": ("B18",),
    "Windenergie (Onshore-Anlage)": ("B19",),
    "Wärme": ("B20",),
    "Druck aus Gasleitungen": ("B20",),
    "Druck aus Wasserleitungen": ("B20",),
    "Speicher": ("B20",),
}

COUNTRY_ZONES: Mapping[str, str] = {
    "AUT": "AT",
    "BEL": "BE",
    "CHE": "CH",
    "CZE": "CZ",
    "DNK": "DK1",
    "FRA": "FR",
    "LUX": "LU",
    "NLD": "NL",
    "NOR": "NO2",
    "POL": "PL",
}

HVDC_CONVERTERS: Mapping[str, str] = {
    "BE": "oberzier|380",
    "DK2": "bentwisch|380",
    "NO2": "wilster/west|380",
    "SE4": "lubeck|220",
}

_RENEWABLE_WIND = ("B18", "B19")
_ADDED_CONSUMERS = ("hvdc/", "pump/")
FEED_IN_LABEL = "estimated: published balance gap"
INCOMPLETE_COVERAGE: Mapping[str, tuple[str, ...]] = {
    "Erdgas": ("Amprion",),
    "Steinkohle": ("Amprion", "TenneT"),
    "andere Gase": ("50Hertz", "Amprion", "TenneT"),
    "Biomasse": ("50Hertz",),
}
DISPERSED_FUELS = ("Erdgas", "andere Gase", "Biomasse")


@dataclass(frozen=True)
class HourData:
    """Published values of one hour, all in MW."""

    time: pd.Timestamp
    generation: pd.Series
    load: pd.Series
    exports: pd.Series
    pumping: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))
    tso_exports: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))


@dataclass
class Dispatch:
    """Dispatched model of one hour and its unplaced remainder."""

    tables: GridTables
    allocated_mw: pd.Series
    unallocated_mw: pd.Series
    unplaced_exports_mw: pd.Series
    info: dict[str, Any] = field(default_factory=dict)


PUMPED_STORAGE = "B10"


def hourly(frame: pd.DataFrame) -> pd.DataFrame:
    """Return hourly means per production type, pumping excluded."""
    if "consumption" in frame:
        frame = frame[~frame["consumption"].astype(bool)]
    table = frame.assign(hour=pd.to_datetime(frame["time"], utc=True).dt.floor("h"))
    return table.pivot_table(index="hour", columns="psr_type", values="mw", aggfunc="mean")


def hourly_pumping(frame: pd.DataFrame) -> pd.Series:
    """Return hourly mean pumped storage consumption in MW."""
    pumps = frame[frame["consumption"].astype(bool) & frame["psr_type"].eq(PUMPED_STORAGE)]
    hour = pd.to_datetime(pumps["time"], utc=True).dt.floor("h")
    return pumps.groupby(hour)["mw"].mean().rename_axis("hour")


def select_hours(generation: pd.DataFrame, load: pd.Series) -> dict[str, Any]:
    """Return extreme wind, solar and load hours, plus median load."""
    common = generation.index.intersection(load.index)
    frame = generation.loc[common].fillna(0.0)
    demand = load.loc[common]
    wind = frame.reindex(columns=_RENEWABLE_WIND, fill_value=0.0).sum(axis=1)
    return {
        "high_wind": wind.idxmax(),
        "high_solar": frame["B16"].idxmax(),
        "low_load": demand.idxmin(),
        "high_load": demand.idxmax(),
        "median_load": (demand - demand.median()).abs().idxmin(),
    }


def _capped_shares(total: float, capacity: pd.Series) -> pd.Series:
    if capacity.sum() <= 0 or total <= 0:
        return capacity * 0.0
    return capacity * min(total / float(capacity.sum()), 1.0)


def dispatch_hour(
    tables: GridTables, nodes: pd.DataFrame, areas: pd.Series, hour: HourData
) -> Dispatch:
    """Dispatch the model to the published values of one hour."""
    gen = tables.synchronous_machine.copy()
    capacity = gen["max_p_mw"].astype(float)
    zone = gen["node"].map(areas)
    p = pd.Series(0.0, index=gen.index)
    placed: dict[tuple[str, ...], float] = {}
    unallocated: dict[tuple[str, ...], float] = {}
    groups: dict[tuple[str, ...], pd.Index] = {}
    for fuel, types in FUEL_TYPES.items():
        members = gen.index[gen["fuel"].eq(fuel)]
        groups[types] = groups[types].union(members) if types in groups else members
    published = hour.generation.fillna(0.0)
    for types, index in groups.items():
        rest = 0.0
        for area in published.index.get_level_values(0).unique():
            total = float(sum(published.get((area, t), 0.0) for t in types))
            members = index[zone.loc[index].eq(area)]
            share = _capped_shares(total, capacity.loc[members])
            p.loc[members] = share
            rest += total - float(share.sum())
        if rest > 0:
            room = capacity.loc[index] - p.loc[index]
            extra = _capped_shares(rest, room)
            p.loc[index] += extra
            rest -= float(extra.sum())
        placed[types] = float(p.loc[index].sum())
        unallocated[types] = rest
    gen["p_mw"] = p
    gen["in_service"] = p > 0

    load = tables.energy_consumer.copy()
    load_area = load["node"].map(areas)
    base = load["p_mw"].astype(float)
    scale = load_area.map(hour.load) / base.groupby(load_area).transform("sum")
    load["p_mw"] = base * scale
    load["q_mvar"] = load["q_mvar"].astype(float) * scale
    load = pd.concat([load, _pump_loads(gen, zone, capacity, hour.pumping)], ignore_index=True)

    ext = tables.external_network_injection.copy()
    ext["p_mw"] = 0.0
    country = ext["node"].map(nodes.set_index("node")["country"])
    unplaced = {}
    border = country.map(COUNTRY_ZONES)
    converters = []
    for name, value in hour.exports.items():
        at = load[load["node"].eq(HVDC_CONVERTERS.get(str(name), ""))].head(1)
        if len(at):
            row = at[[c for c in ("node", "bus_mrid") if c in at]].assign(
                mrid=f"hvdc/{name}", p_mw=float(value), q_mvar=0.0
            )
            converters.append(row)
            continue
        chosen = border[border == name].index
        if len(chosen) == 0:
            unplaced[str(name)] = float(value)
            continue
        ext.loc[chosen, "p_mw"] = -border_split(
            float(value),
            _tso_border_weights(tables, ext.loc[chosen, "node"]),
            hour.tso_exports,
            str(name),
        )
    load = pd.concat([load, *converters], ignore_index=True)
    return Dispatch(
        replace(
            tables, synchronous_machine=gen, energy_consumer=load, external_network_injection=ext
        ),
        pd.Series(placed),
        pd.Series(unallocated),
        pd.Series(unplaced, dtype=float),
    )


def balance_gap_mw(tables: GridTables) -> float:
    """Return load plus net exports minus generation; positive means short."""
    exports = -float(tables.external_network_injection["p_mw"].sum())
    return float(
        tables.energy_consumer["p_mw"].sum() + exports - tables.synchronous_machine["p_mw"].sum()
    )


def domestic_load_mw(tables: GridTables, losses_mw: float = 0.0) -> float:
    """Return model load comparable with published Netzlast, losses added back."""
    load = tables.energy_consumer
    own = ~load["mrid"].astype(str).str.startswith(_ADDED_CONSUMERS)
    return float(load.loc[own, "p_mw"].sum()) + losses_mw


def with_unreported_feed_in(
    tables: GridTables, areas: pd.Series, gap_mw: float
) -> tuple[GridTables, float]:
    """Add a balance gap as separate feed-in machine rows."""
    gen = tables.synchronous_machine
    if gap_mw <= 0:
        return tables, 0.0
    room = (gen["max_p_mw"].astype(float) - gen["p_mw"].astype(float)).clip(lower=0.0)
    zone = gen["node"].map(areas)
    covered = pd.Series(
        [area in INCOMPLETE_COVERAGE.get(f, ()) for f, area in zip(gen["fuel"], zone, strict=True)],
        index=gen.index,
    )
    first = _capped_shares(gap_mw, room.where(covered, 0.0))
    second = _capped_shares(
        gap_mw - float(first.sum()),
        room.where(gen["fuel"].isin(DISPERSED_FUELS) & ~covered, 0.0),
    )
    p = first + second
    rows = gen[p > 0].copy()
    rows["p_mw"] = p[p > 0]
    rows["max_p_mw"] = p[p > 0]
    rows["in_service"] = True
    rows["data_quality"] = FEED_IN_LABEL
    if "voltage_control" in rows:
        rows["voltage_control"] = False
    if "mrid" in rows:
        rows["mrid"] = "feed_in/" + rows["mrid"].astype(str)
    placed = float(p.sum())
    return replace(tables, synchronous_machine=pd.concat([gen, rows], ignore_index=True)), placed


def without_losses(tables: GridTables, losses_mw: float, published: pd.DataFrame) -> GridTables:
    """Remove losses from published load, since Netzlast includes them."""
    table = published.copy()
    own = ~table["mrid"].astype(str).str.startswith(_ADDED_CONSUMERS)
    scale = 1.0 - losses_mw / float(table.loc[own, "p_mw"].sum())
    table.loc[own, "p_mw"] = table.loc[own, "p_mw"] * scale
    table.loc[own, "q_mvar"] = table.loc[own, "q_mvar"] * scale
    return replace(tables, energy_consumer=table)


def corrected_balance(
    tables: GridTables,
    areas: pd.Series,
    solved_losses_mw: Callable[[GridTables], float],
    iterations: int = 3,
) -> tuple[GridTables, float, float]:
    """Correct a dispatched model for balance gap and double-counted losses."""
    corrected, placed = with_unreported_feed_in(tables, areas, balance_gap_mw(tables))
    published = corrected.energy_consumer
    losses = 0.0
    for _ in range(iterations):
        corrected = without_losses(corrected, losses, published)
        losses = solved_losses_mw(corrected)
    return without_losses(corrected, losses, published), placed, losses


def _pump_loads(
    gen: pd.DataFrame, zone: pd.Series, capacity: pd.Series, pumping: pd.Series
) -> pd.DataFrame:
    plants = gen.index[gen["fuel"].eq("Pumpspeicher")]
    power = pd.Series(0.0, index=plants)
    rest = 0.0
    for area, total in pumping.fillna(0.0).items():
        members = plants[zone.loc[plants].eq(str(area))]
        if capacity.loc[members].sum() > 0:
            power.loc[members] = total * capacity.loc[members] / capacity.loc[members].sum()
        else:
            rest += float(total)
    if rest and capacity.loc[plants].sum() > 0:
        power += rest * capacity.loc[plants] / capacity.loc[plants].sum()
    active = power.index[power > 0]
    rows = gen.loc[active, [c for c in ("mrid", "node", "bus_mrid") if c in gen]].copy()
    if "mrid" in rows:
        rows["mrid"] = "pump/" + rows["mrid"].astype(str)
    return rows.assign(p_mw=power.loc[active], q_mvar=0.0)


GERMAN_TSOS: Mapping[str, str] = {
    "TENNET": "TenneT",
    "50HERTZ": "50Hertz",
    "AMPRION": "Amprion",
    "TRANSNETBW": "TransnetBW",
}


def _line_tso(text: Any) -> str:
    key = str(text).upper().replace(" ", "")
    return next((v for k, v in GERMAN_TSOS.items() if k in key), "other")


def _tso_border_weights(tables: GridTables, border_nodes: pd.Series) -> pd.DataFrame:
    line = tables.ac_line_segment
    if "status" in line:
        line = line[line["status"].fillna("in_operation").eq("in_operation")]
    bus = tables.external_network_injection.set_index("node")["bus_mrid"]
    mva = line["rated_current_a"].astype(float) * line["nominal_voltage_kv"].astype(float)
    owner = line["tso"].map(_line_tso) if "tso" in line else pd.Series("other", index=line.index)
    rows = {}
    for idx, node in border_nodes.items():
        at = line["bus1_mrid"].eq(bus[node]) | line["bus2_mrid"].eq(bus[node])
        rows[idx] = mva[at].groupby(owner[at]).sum()
    out = pd.DataFrame(rows).T.reindex(border_nodes.index).fillna(0.0)
    return out if len(out.columns) else pd.DataFrame({"other": 1.0}, index=border_nodes.index)


def border_split(
    total_mw: float, weights: pd.DataFrame, tso_flows: pd.Series, zone: str
) -> pd.Series:
    """Split zone export, positive out of Germany, over foreign nodes."""
    cap = weights.sum(axis=1).clip(lower=1.0)
    plain = total_mw * cap / cap.sum()
    if tso_flows is None or len(tso_flows) == 0:
        return plain
    measured = {}
    for tso in weights.columns:
        key = (zone, tso)
        if key in tso_flows.index and pd.notna(tso_flows[key]) and weights[tso].sum() > 0:
            measured[tso] = float(tso_flows[key])
    if len(measured) < 2:
        return plain
    split = pd.Series(0.0, index=weights.index)
    for tso, mw in measured.items():
        split += mw * weights[tso] / weights[tso].sum()
    rest = total_mw - sum(measured.values())
    return split + rest * cap / cap.sum()


def _border_weights(tables: GridTables, border_nodes: pd.Series) -> pd.Series:
    line = tables.ac_line_segment
    if "status" in line:
        line = line[line["status"].fillna("in_operation").eq("in_operation")]
    bus = tables.external_network_injection.set_index("node")["bus_mrid"]
    mva = line["rated_current_a"].astype(float) * line["nominal_voltage_kv"].astype(float)
    weights = []
    for node in border_nodes:
        at = line["bus1_mrid"].eq(bus[node]) | line["bus2_mrid"].eq(bus[node])
        weights.append(float(np.nansum(mva[at])))
    return pd.Series(weights, index=border_nodes.index).clip(lower=1.0)


WINTER_MONTHS = (11, 12, 1, 2, 3)
SUMMER_MONTHS = (6, 7, 8)
DAY_HOURS = (8, 20)
_SHOULDER = {4: 1 / 3, 5: 2 / 3, 9: 2 / 3, 10: 1 / 3}


def rating_weight(when: pd.Timestamp) -> float:
    """Return the dlr_max-to-dlr_min interpolation weight at a time."""
    local = when.tz_convert("Europe/Berlin") if when.tzinfo is not None else when
    if local.month in WINTER_MONTHS or not DAY_HOURS[0] <= local.hour < DAY_HOURS[1]:
        return 0.0
    return 1.0 if local.month in SUMMER_MONTHS else _SHOULDER[local.month]


def hourly_line_ratings(
    lines: pd.DataFrame, circuits: pd.DataFrame, when: pd.Timestamp, basis: str = "seasonal"
) -> pd.DataFrame:
    """Return lines rated from the JAO dynamic band per hour."""
    if basis not in ("seasonal", "dlr_min"):
        raise ValueError(f"unknown rating basis {basis!r}")
    band = circuits[circuits["rating_basis"].eq("dlr_min")].drop_duplicates("eic")
    band = band.set_index("eic")[["dlr_min_a", "dlr_max_a"]].dropna()
    out = lines.copy()
    key = out["eic"]
    if "rating_eic" in out:
        key = out["rating_eic"].where(out["rating_eic"].notna(), key)
    low = key.map(band["dlr_min_a"])
    high = key.map(band["dlr_max_a"])
    weight = 1.0 if basis == "dlr_min" else rating_weight(when)
    value = high - weight * (high - low)
    out["rated_current_a"] = value.where(value.notna(), out["rated_current_a"])
    return out

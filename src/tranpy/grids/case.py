"""ANDES cases of the German grid model with estimated dynamics."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

import pandas as pd

from tranpy.core.errors import DataError, SimulationError
from tranpy.core.optional import require
from tranpy.solvers.dynamics.andes import _load_openmp_libraries_first

__all__ = [
    "BORDER_SHORT_CIRCUIT",
    "CONTROLS",
    "DYNAMIC_VALUES",
    "FUEL_PRODUCTION_TYPE",
    "MACHINE_VALUES",
    "MACHINE_VALUES_V41",
    "NeighbourEquivalent",
    "border_shares",
    "border_short_circuit_gva",
    "build_connected_case",
    "build_grid_case",
    "bus_inertia_s",
    "continental_europe_equivalent",
    "entsoe_kinetic_energy_mws",
    "fuel_class",
    "hour_outages",
    "line_parameters",
    "neighbour_kinetic_energy_mws",
    "with_outages",
]

_BASE_MVA = 100.0
_LIMIT_FACTOR = 10.0
_NEIGHBOUR_LIMIT_PU = 999.0
_STUB_X_PU = 0.1
_MACHINE_LOADING = 0.8
_SOURCE = "estimate within the ranges of Kundur (1994), Tables 3.2 and 4.3"
DYNAMIC_VALUES = pd.DataFrame(
    [
        ("thermal", 4.5, 0.30, 2.0, _SOURCE),
        ("hydro", 3.0, 0.35, 2.0, _SOURCE),
        ("external", 5.0, 0.30, 2.0, "assumed equivalent of a neighbouring network"),
    ],
    columns=["machine_class", "h_s", "xd1_pu", "damping_pu", "source"],
).set_index("machine_class")

_DAMPING_PU = 2.0
_INVERTER = ("Solare Strahlungsenergie", "Windenergie", "Speicher")
_HYDRO = ("Wasser", "Pumpspeicher")
_EXTERNAL_MVA = 3000.0


MACHINE_VALUES_V41 = pd.DataFrame(
    [
        ("thermal", 4.5, 1.8, 1.7, 0.30, 0.55, 0.25, 0.15, 6.0, 0.8, 0.035, 0.05, 0.003),
        ("hydro", 3.0, 1.0, 0.65, 0.30, 0.65, 0.25, 0.15, 6.0, 0.5, 0.035, 0.05, 0.003),
    ],
    columns=[
        "machine_class", "h_s", "xd", "xq", "xd1", "xq1", "xd2", "xl",
        "td10", "tq10", "td20", "tq20", "ra",
    ],
).set_index("machine_class")  # fmt: skip

MACHINE_VALUES = pd.DataFrame(
    [
        ("thermal", 3.8, 1.81, 1.76, 0.30, 0.65, 0.23, 0.15, 8.0, 1.0, 0.03, 0.07, 0.003),
        ("hydro", 3.8, 1.0, 0.65, 0.30, 0.65, 0.25, 0.15, 6.0, 0.5, 0.035, 0.05, 0.003),
    ],
    columns=[
        "machine_class", "h_s", "xd", "xq", "xd1", "xq1", "xd2", "xl",
        "td10", "tq10", "td20", "tq20", "ra",
    ],
).set_index("machine_class")  # fmt: skip

FUEL_PRODUCTION_TYPE: Mapping[str, str] = {
    "Braunkohle": "B02",
    "Steinkohle": "B05",
    "Erdgas": "B04",
    "andere Gase": "B03",
    "Grubengas": "B03",
    "Mineralölprodukte": "B06",
    "nicht biogener Abfall": "B17",
    "Biomasse": "B01",
    "Klärschlamm": "B01",
    "Geothermie": "B09",
    "Wasser": "B11",
    "Pumpspeicher": "B10",
}
_OTHER_TYPE = "B20"


OUTAGE_EVIDENCE = "ENTSO-E A78 unavailability of transmission infrastructure, published outage"


def hour_outages(path: str | Path, when: pd.Timestamp) -> list[str]:
    """Return circuit mrids published as out in one UTC hour."""
    frame = pd.read_csv(path)
    at = pd.to_datetime(frame["time"], utc=True).eq(pd.Timestamp(when).tz_convert("UTC"))
    return sorted(frame.loc[at, "circuit"].astype(str).unique())


def with_outages(tables: Any, circuits: Iterable[str], evidence: str = OUTAGE_EVIDENCE) -> Any:
    """Return the model with given circuits set out of service."""
    wanted = set(map(str, circuits))
    lines = tables.ac_line_segment.copy()
    missing = wanted - set(lines["mrid"].astype(str))
    if missing:
        raise DataError(f"outage circuits not in the model: {sorted(missing)}")
    status = lines["status"].fillna("in_operation") if "status" in lines else "in_operation"
    hit = lines["mrid"].astype(str).isin(wanted) & pd.Series(status, index=lines.index).eq(
        "in_operation"
    )
    lines.loc[hit, "status"] = "out_of_service"
    if "status_evidence" in lines:
        lines.loc[hit, "status_evidence"] = evidence
    return replace(tables, ac_line_segment=lines)


def bus_inertia_s(plants: pd.DataFrame) -> float | None:
    """Return the rating-weighted ENTSO-E inertia H of one bus."""
    sync = plants[~plants["fuel"].astype(str).str.startswith(_INVERTER)]
    if sync.empty:
        return None
    rating = pd.Series(float("nan"), index=sync.index)
    if "rating_mva" in sync:
        rating = pd.to_numeric(sync["rating_mva"], errors="coerce")
    if "max_p_mw" in sync:
        rating = rating.fillna(pd.to_numeric(sync["max_p_mw"], errors="coerce") / _MACHINE_LOADING)
    rating = rating.where(rating > 0)
    weight = rating.fillna(1.0) if rating.isna().all() else rating.fillna(0.0)
    h = sync["fuel"].map(lambda f: ENTSOE_INERTIA[FUEL_PRODUCTION_TYPE.get(str(f), _OTHER_TYPE)][0])
    return float((h * weight).sum() / weight.sum())


CONTROLS: Mapping[str, Mapping[str, float]] = {
    "SEXS": {"TATB": 0.1, "TB": 10.0, "K": 100.0, "TE": 0.05, "EMIN": 0.0, "EMAX": 5.0},
    "TGOV1": {"R": 0.05, "T1": 0.5, "T2": 3.0, "T3": 10.0, "VMAX": 1.2, "VMIN": 0.0},
    "HYGOV": {
        "R": 0.05, "r": 1.0, "Tr": 1.0, "Tf": 0.05, "Tg": 0.05, "VELM": 0.3,
        "GMAX": 1.0, "GMIN": 0.0, "Tw": 1.0, "At": 1.0, "Dt": 0.0, "qNL": 0.1,
    },
}  # fmt: skip


def fuel_class(fuel: str) -> str:
    """Return the machine class of a plant register fuel."""
    if str(fuel).startswith(_INVERTER):
        return "inverter"
    return "hydro" if str(fuel) in _HYDRO else "thermal"


def line_parameters(
    r_ohm: float, x_ohm: float, vn_kv: float, base_mva: float = _BASE_MVA
) -> tuple[float, float]:
    """Return series impedance in per unit of the system base."""
    z_base = vn_kv**2 / base_mva
    return r_ohm / z_base, x_ohm / z_base


def _main_component(buses: list[str], pairs: list[tuple[str, str]]) -> set[str]:
    parent = {b: b for b in buses}

    def root(b: str) -> str:
        while parent[b] != b:
            parent[b] = parent[parent[b]]
            b = parent[b]
        return b

    for a, b in pairs:
        parent[root(a)] = root(b)
    groups: dict[str, set[str]] = {}
    for b in buses:
        groups.setdefault(root(b), set()).add(b)
    return max(groups.values(), key=len)


def _main_network(tables: Any) -> tuple[Any, Any, Any, set[str], dict[str, int], dict[str, float]]:
    """Return the in-service main component and its bus maps."""
    vl_kv = dict(
        zip(tables.voltage_level["mrid"], tables.voltage_level["nominal_voltage_kv"], strict=True)
    )
    bus = tables.busbar_section
    lines = tables.ac_line_segment
    lines = lines[lines["status"].fillna("in_operation").eq("in_operation")]
    lines = lines[lines["bus1_mrid"] != lines["bus2_mrid"]]
    transformers = tables.power_transformer
    transformers = transformers[transformers["bus1_mrid"] != transformers["bus2_mrid"]]
    pairs = list(zip(lines["bus1_mrid"], lines["bus2_mrid"], strict=True))
    pairs += list(zip(transformers["bus1_mrid"], transformers["bus2_mrid"], strict=True))
    keep = _main_component(list(bus["mrid"]), pairs)
    bus = bus[bus["mrid"].isin(keep)].reset_index(drop=True)
    lines = lines[lines["bus1_mrid"].isin(keep)]
    transformers = transformers[transformers["bus1_mrid"].isin(keep)]
    ids = {m: k + 1 for k, m in enumerate(bus["mrid"])}
    kv = {m: float(vl_kv[v]) for m, v in zip(bus["mrid"], bus["voltage_level_mrid"], strict=True)}
    return bus, lines, transformers, keep, ids, kv


def _add_lines(ss: Any, lines: Any, ids: Mapping[str, int], kv: Mapping[str, float]) -> None:
    """Add AC line segments as ANDES lines."""
    for k, row in enumerate(lines.itertuples()):
        vn = kv[row.bus1_mrid]
        r, x = line_parameters(float(row.r_ohm), float(row.x_ohm), vn)
        ss.add(
            "Line",
            {
                "idx": f"Line_{k}",
                "bus1": ids[row.bus1_mrid],
                "bus2": ids[row.bus2_mrid],
                "r": r,
                "x": x,
                "b": float(row.bch_s) * vn**2 / _BASE_MVA,
                "Vn1": vn,
                "Vn2": kv[row.bus2_mrid],
                "trans": 0,
            },
        )


def _add_transformers(
    ss: Any,
    transformers: Any,
    ids: Mapping[str, int],
    kv: Mapping[str, float],
    frequency_hz: float | None = None,
) -> None:
    """Add transformers, with magnetising shunts when frequency is given."""
    for k, row in enumerate(transformers.itertuples()):
        vn1, vn2 = kv[row.bus1_mrid], kv[row.bus2_mrid]
        u1, u2 = float(row.rated_u1_kv), float(row.rated_u2_kv)
        ratio2 = (u2 / u1) ** 2
        r, x = line_parameters(float(row.r_ohm) * ratio2, float(row.x_ohm) * ratio2, vn2)
        tap = (u1 / vn1) / (u2 / vn2)
        if frequency_hz is not None:
            g_s, b_s = (float(getattr(row, c, 0.0) or 0.0) for c in ("g_s", "b_s"))
            shunt = vn2**2 / _BASE_MVA / ratio2 / tap**2
            g_s = (0.0 if pd.isna(g_s) else g_s) * shunt
            b_s = (0.0 if pd.isna(b_s) else b_s) * shunt
            if g_s or b_s:
                ss.add(
                    "Shunt",
                    {
                        "idx": f"TrSh_{k}",
                        "bus": ids[row.bus1_mrid],
                        "Vn": vn1,
                        "g": g_s,
                        "b": b_s,
                        "fn": frequency_hz,
                    },
                )
        ss.add(
            "Line",
            {
                "idx": f"Tr_{k}",
                "bus1": ids[row.bus1_mrid],
                "bus2": ids[row.bus2_mrid],
                "r": r,
                "x": x,
                "Vn1": vn1,
                "Vn2": vn2,
                "tap": tap,
                "trans": 1,
            },
        )


def _limits_pu(sn: float, pmin_zero: bool = False) -> dict[str, float]:
    """Return generator power limits in per unit."""
    x = _LIMIT_FACTOR * sn / _BASE_MVA
    return {"pmax": x, "pmin": 0.0 if pmin_zero else -x, "qmax": x, "qmin": -x}


def _solve_and_write(
    andes: Any, ss: Any, out_path: str | Path, ids: Mapping[str, int], frequency_hz: float
) -> Path:
    """Solve power flow and write the case files."""
    _set_nominal_frequency(ss, frequency_hz)
    ss.setup()
    if not ss.PFlow.run():
        raise SimulationError("the AC power flow of the grid case does not converge")
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    andes.io.xlsx.write(ss, str(out), overwrite=True)
    pd.DataFrame({"bus": list(ids), "andes_bus": [ids[m] for m in ids]}).to_csv(
        out.with_suffix(".buses.csv"), index=False
    )
    return out


def build_grid_case(
    tables: Any,
    out_path: str | Path,
    *,
    dispatch: Mapping[str, float] | None = None,
    machine_loading: float = _MACHINE_LOADING,
    inverter_model: Literal["regca1", "pq"] = "regca1",
    min_machine_mva: float = 0.0,
    frequency_hz: float = 50.0,
) -> Path:
    """Write the model as an ANDES case with GENCLS machines."""
    _load_openmp_libraries_first()
    andes = require("andes", "andes")
    bus, lines, transformers, keep, ids, kv = _main_network(tables)

    machines = tables.synchronous_machine
    machines = machines[machines["bus_mrid"].isin(keep)].copy()
    if dispatch is not None:
        machines["p_mw"] = machines["mrid"].map(dispatch).fillna(0.0)
    machines["group"] = machines["fuel"].map(fuel_class)
    power = machines.pivot_table(
        index="bus_mrid", columns="group", values="p_mw", aggfunc="sum", fill_value=0.0
    )
    for name in ("thermal", "hydro", "inverter"):
        if name not in power:
            power[name] = 0.0
    external = tables.external_network_injection
    external = external[external["bus_mrid"].isin(keep)]
    consumers = tables.energy_consumer
    consumers = consumers[consumers["bus_mrid"].isin(keep)]
    if power[["thermal", "hydro"]].sum(axis=1).max() <= 0:
        raise DataError("no synchronous generation to hold the system")

    ss = andes.System()
    ss.config.freq = frequency_hz
    next_bus = len(ids) + 1
    for row in bus.itertuples():
        ss.add(
            "Bus",
            {
                "idx": ids[row.mrid],
                "name": str(row.name),
                "Vn": kv[row.mrid],
                "xcoord": float(row.lon),
                "ycoord": float(row.lat),
            },
        )
    for k, row in enumerate(consumers.itertuples()):
        ss.add(
            "PQ",
            {
                "idx": f"L{k}",
                "bus": ids[row.bus_mrid],
                "Vn": kv[row.bus_mrid],
                "p0": float(row.p_mw) / _BASE_MVA,
                "q0": float(row.q_mvar) / _BASE_MVA,
            },
        )
    _add_lines(ss, lines, ids, kv)
    _add_transformers(ss, transformers, ids, kv)
    v_set = 1.02
    sources: list[dict[str, Any]] = []
    for mrid, row in power.iterrows():
        for name in ("thermal", "hydro"):
            p = float(row[name])
            if p > 0:
                sources.append({"bus": mrid, "class": name, "p": p, "sn": p / machine_loading})
    for row in external.itertuples():
        sources.append(
            {"bus": row.bus_mrid, "class": "external", "p": float(row.p_mw), "sn": _EXTERNAL_MVA}
        )
    merged: dict[str, dict[str, Any]] = {}
    for item in sources:
        values = DYNAMIC_VALUES.loc[item["class"]]
        entry = merged.setdefault(item["bus"], {"p": 0.0, "sn": 0.0, "hs": 0.0, "xs": 0.0})
        entry["p"] += item["p"]
        entry["sn"] += item["sn"]
        entry["hs"] += float(values["h_s"]) * item["sn"]
        entry["xs"] += float(values["xd1_pu"]) * item["sn"]
    slack = max(merged, key=lambda m: merged[m]["sn"])
    small = [m for m, item in merged.items() if item["sn"] < min_machine_mva and m != slack]
    for k, mrid in enumerate(small):
        ss.add(
            "PQ",
            {
                "idx": f"S{k}",
                "bus": ids[mrid],
                "Vn": kv[mrid],
                "p0": -merged.pop(mrid)["p"] / _BASE_MVA,
                "q0": 0.0,
            },
        )
    for k, (mrid, item) in enumerate(merged.items()):
        vn, sn = kv[mrid], item["sn"]
        ss.add(
            "Slack" if mrid == slack else "PV",
            {
                "idx": f"G{k}",
                "bus": ids[mrid],
                "Vn": vn,
                "Sn": sn,
                "p0": item["p"] / _BASE_MVA,
                "v0": v_set,
            }
            | _limits_pu(sn),
        )
        ss.add(
            "GENCLS",
            {
                "idx": f"M{k}",
                "bus": ids[mrid],
                "gen": f"G{k}",
                "Sn": sn,
                "Vn": vn,
                "M": 2 * item["hs"] / sn,
                "D": _DAMPING_PU,
                "xd1": item["xs"] / sn,
                "ra": 0.0,
            },
        )
    inverters = power.loc[power["inverter"] > 0, "inverter"]
    for k, (mrid, p_mw) in enumerate(inverters.items()):
        vn = kv[str(mrid)]
        if inverter_model == "pq":
            ss.add(
                "PQ",
                {
                    "idx": f"I{k}",
                    "bus": ids[str(mrid)],
                    "Vn": vn,
                    "p0": -float(p_mw) / _BASE_MVA,
                    "q0": 0.0,
                },
            )
            continue
        sn = float(p_mw) / machine_loading
        stub = next_bus
        next_bus += 1
        ss.add("Bus", {"idx": stub, "name": f"inverter {ids[str(mrid)]}", "Vn": vn})
        ss.add(
            "Line",
            {
                "idx": f"Stub_{k}",
                "bus1": ids[str(mrid)],
                "bus2": stub,
                "r": 0.0,
                "x": _STUB_X_PU * _BASE_MVA / sn,
                "Vn1": vn,
                "Vn2": vn,
                "trans": 1,
            },
        )
        ss.add(
            "PV",
            {
                "idx": f"IG{k}",
                "bus": stub,
                "Vn": vn,
                "Sn": sn,
                "p0": float(p_mw) / _BASE_MVA,
                "v0": v_set,
            }
            | _limits_pu(sn, pmin_zero=True),
        )
        ss.add("REGCA1", {"idx": f"R{k}", "bus": stub, "gen": f"IG{k}", "Sn": sn})
    out = _solve_and_write(andes, ss, out_path, ids, frequency_hz)
    DYNAMIC_VALUES.to_csv(out.with_suffix(".dynamic_values.csv"))
    return out


def _set_nominal_frequency(ss: Any, frequency_hz: float) -> None:
    for model in ss.models.values():
        if model.n and "fn" in model.params:
            model.params["fn"].v[:] = [frequency_hz] * model.n


CE_FCR_MW = 3000.0
CE_FCR_FULL_HZ = 0.2
CE_SELF_REGULATION_PER_HZ = 0.01
CE_ACCELERATION_TIME_S: Mapping[str, float] = {"low": 5.0, "central": 10.0, "high": 17.0}
DE_LOAD_SHARE = 0.19
DE_FCR_MW = 564.0
DE_FCR_SHARE = DE_FCR_MW / CE_FCR_MW

ENTSOE_INERTIA: Mapping[str, tuple[float, float]] = {
    "B01": (3.3, 0.70),
    "B02": (3.8, 0.81),
    "B03": (4.2, 0.54),
    "B04": (4.2, 0.60),
    "B05": (4.2, 0.70),
    "B06": (4.3, 0.40),
    "B07": (4.3, 0.40),
    "B08": (3.8, 0.59),
    "B09": (3.5, 0.83),
    "B10": (3.5, 0.46),
    "B11": (2.7, 0.61),
    "B12": (3.7, 0.56),
    "B13": (3.8, 0.50),
    "B14": (5.9, 0.96),
    "B15": (3.5, 0.50),
    "B16": (0.0, 1.0),
    "B17": (3.8, 0.28),
    "B18": (0.0, 1.0),
    "B19": (0.0, 1.0),
    "B20": (3.8, 0.56),
    "B25": (0.0, 1.0),
}
CE_SELF_REGULATION_ENTSOE_PER_HZ = 0.02
NEIGHBOUR_INERTIA = (
    Path(__file__).resolve().parent.parent / "resources" / "neighbours" / "inertia.csv"
)
BORDER_ROUTE: Mapping[str, Mapping[str, float]] = {
    "BE": {"NL": 0.5, "FR": 0.5},
    "ES": {"FR": 1.0},
    "PT": {"FR": 1.0},
    "IT": {"FR": 1 / 3, "CH": 1 / 3, "AT": 1 / 3},
    "SK": {"CZ": 1.0},
    "LT": {"PL": 1.0},
    "LV": {"PL": 1.0},
    "EE": {"PL": 1.0},
    **{c: {"AT": 0.5, "CZ": 0.5} for c in ("HU", "SI", "HR", "BA", "RS", "ME", "MK", "AL", "XK",
                                          "GR", "BG", "RO", "MD")},
}  # fmt: skip


def entsoe_kinetic_energy_mws(generation_mw: Mapping[str, float]) -> float:
    """Return kinetic energy in MWs for generation per production type."""
    unknown = set(generation_mw) - set(ENTSOE_INERTIA)
    if unknown:
        raise DataError(f"no ENTSO-E inertia constant for production types {sorted(unknown)}")
    return sum(
        ENTSOE_INERTIA[k][0] * max(float(p), 0.0) / ENTSOE_INERTIA[k][1]
        for k, p in generation_mw.items()
    )


def neighbour_kinetic_energy_mws(
    hour: str, path: str | Path = NEIGHBOUR_INERTIA
) -> dict[str, float]:
    """Return neighbour kinetic energy in MWs per country and hour."""
    table = pd.read_csv(path)
    rows = table[table["hour"].eq(hour)]
    if rows.empty:
        raise DataError(f"no neighbour kinetic energy for hour {hour!r} in {path}")
    return dict(zip(rows["country"], rows["kinetic_energy_mws"].astype(float), strict=True))


def neighbour_generation_mw(hour: str, path: str | Path = NEIGHBOUR_INERTIA) -> float:
    """Return total generation of CE countries other than Germany."""
    table = pd.read_csv(path)
    return float(table.loc[table["hour"].eq(hour), "generation_mw"].sum())


BORDER_SHORT_CIRCUIT = (
    Path(__file__).resolve().parent.parent / "resources" / "neighbours" / "shortcircuit.csv"
)
BORDER_SK_GVA_BY_KV: Mapping[int, float] = {380: 30.0, 220: 10.0}


def border_short_circuit_gva(name: str, nominal_kv: float) -> float:
    """Return Sk'' of a border node, else the level default."""
    table = pd.read_csv(BORDER_SHORT_CIRCUIT).set_index("node")["sk_gva"]
    if name in table.index:
        return float(table[name])
    level = min(BORDER_SK_GVA_BY_KV, key=lambda kv: abs(kv - nominal_kv))
    return BORDER_SK_GVA_BY_KV[level]


@dataclass(frozen=True)
class NeighbourEquivalent:
    """Machines standing for the rest of the synchronous area."""

    kinetic_energy_mws: float
    h_s: float = 5.0
    damping_mw_per_hz: float = 0.0
    fcr_mw_per_hz: float = 0.0
    fcr_max_mw: float = 0.0
    t_valve_s: float = 0.5
    t_lead_s: float = 0.0
    t_lag_s: float = 8.0
    short_circuit_scale: float = 1.0
    includes_germany: bool = True
    country_energy_mws: Mapping[str, float] | None = None


def continental_europe_equivalent(
    german_load_mw: float,
    inertia: Literal["low", "central", "high", "entsoe_hourly"] = "central",
    *,
    hour: str | None = None,
    inertia_scale: float = 1.0,
    self_regulation_per_hz: float | None = None,
    short_circuit_scale: float = 1.0,
    split: Literal["voltage", "country"] = "voltage",
) -> NeighbourEquivalent:
    """Return the Continental Europe neighbour equivalent for one hour."""
    fcr = CE_FCR_MW * (1.0 - DE_FCR_SHARE)
    common = {
        "h_s": 5.0,
        "fcr_mw_per_hz": fcr / CE_FCR_FULL_HZ,
        "fcr_max_mw": fcr,
        "short_circuit_scale": short_circuit_scale,
    }
    if inertia == "entsoe_hourly":
        if hour is None:
            raise DataError("inertia='entsoe_hourly' needs the case hour")
        countries = {c: e * inertia_scale for c, e in neighbour_kinetic_energy_mws(hour).items()}
        ce_load = german_load_mw + neighbour_generation_mw(hour)
        regulation = (
            CE_SELF_REGULATION_ENTSOE_PER_HZ
            if self_regulation_per_hz is None
            else self_regulation_per_hz
        )
        return NeighbourEquivalent(
            kinetic_energy_mws=sum(countries.values()),
            damping_mw_per_hz=regulation * ce_load,
            includes_germany=False,
            country_energy_mws=countries if split == "country" else None,
            **common,
        )
    ce_load = german_load_mw / DE_LOAD_SHARE
    regulation = (
        CE_SELF_REGULATION_PER_HZ if self_regulation_per_hz is None else self_regulation_per_hz
    )
    return NeighbourEquivalent(
        kinetic_energy_mws=CE_ACCELERATION_TIME_S[inertia] * ce_load / 2.0 * inertia_scale,
        damping_mw_per_hz=regulation * ce_load,
        **common,  # type: ignore[arg-type]
    )


def border_shares(
    names: Mapping[str, str],
    nominal_kv: Mapping[str, float],
    country_energy_mws: Mapping[str, float] | None = None,
) -> dict[str, float]:
    """Return the neighbour equivalent share of each border node."""
    weight = {m: nominal_kv[m] ** 2 for m in names}
    if not country_energy_mws:
        total = sum(weight.values())
        return {m: w / total for m, w in weight.items()}
    country = pd.read_csv(BORDER_SHORT_CIRCUIT).set_index("node")["country"].to_dict()
    nodes: dict[str, list[str]] = {}
    for m, name in names.items():
        if name not in country:
            raise DataError(f"border node {name!r} has no country in {BORDER_SHORT_CIRCUIT.name}")
        nodes.setdefault(str(country[name]), []).append(m)
    energy = dict.fromkeys(names, 0.0)

    def spread(e: float, members: list[str]) -> None:
        w = sum(weight[m] for m in members)
        for m in members:
            energy[m] += e * weight[m] / w

    for c, e in country_energy_mws.items():
        if c in nodes:
            spread(e, nodes[c])
            continue
        route = {a: r for a, r in BORDER_ROUTE.get(c, {}).items() if a in nodes}
        if not route:
            spread(e, list(names))
            continue
        norm = sum(route.values())
        for a, r in route.items():
            spread(e * r / norm, nodes[a])
    total = sum(energy.values())
    return {m: e / total for m, e in energy.items()}


def _add_german_governors(
    ss: Any,
    governors: list[tuple[str, int, float, float]],
    frequency_hz: float,
    fcr_mw: float | None,
) -> None:
    if fcr_mw is None:
        for gov, k, sn, _ in governors:
            ss.add(gov, {"idx": f"T{k}", "syn": f"M{k}", "Tn": sn} | dict(CONTROLS[gov]))
        return
    total_sn = sum(sn for _, _, sn, _ in governors)
    if total_sn <= 0:
        return
    gain_total = fcr_mw / CE_FCR_FULL_HZ
    for gov, k, sn, p_mw in governors:
        share = sn / total_sn
        droop = sn / (frequency_hz * gain_total * share)
        reserve = fcr_mw * share
        values = dict(CONTROLS[gov]) | {"R": droop}
        if gov == "TGOV1":
            values |= {"VMAX": (p_mw + reserve) / sn, "VMIN": max(p_mw - reserve, 0.0) / sn}
        else:
            at, qnl = float(values["At"]), float(values["qNL"])
            gate = p_mw / sn / at + qnl
            values |= {
                "GMAX": gate + reserve / sn / at,
                "GMIN": max(gate - reserve / sn / at, 0.0),
            }
        ss.add(gov, {"idx": f"T{k}", "syn": f"M{k}", "Tn": sn} | values)


def _add_german_machines(
    ss: Any,
    tables: Any,
    machine_pq_mw_mvar: Mapping[str, tuple[float, float]],
    voltage_pu: Mapping[str, float],
    keep: set[str],
    ids: Mapping[str, int],
    kv: Mapping[str, float],
    *,
    machine_model: str,
    controls: bool,
    min_machine_mva: float,
    hydro_governor: str,
    machine_data: str,
    damping: float,
) -> tuple[list[dict[str, Any]], list[tuple[str, int, float, float]], float]:
    """Add German machines; return rows, governors, kinetic energy."""
    machines = tables.synchronous_machine
    machines = machines[machines["bus_mrid"].isin(machine_pq_mw_mvar)].copy()
    machines["group"] = machines["fuel"].map(fuel_class)
    rows: list[dict[str, Any]] = []
    machine_kinetic = 0.0
    governors: list[tuple[str, int, float, float]] = []
    values_table = MACHINE_VALUES_V41 if machine_data == "v41" else MACHINE_VALUES
    for k, (mrid, (p_mw, _)) in enumerate(machine_pq_mw_mvar.items()):
        if mrid not in keep:
            continue
        here = machines[machines["bus_mrid"].eq(mrid)]
        rated = pd.to_numeric(here["rating_mva"], errors="coerce")
        sn = float(rated.sum()) if rated.notna().any() else p_mw / _MACHINE_LOADING
        if sn < min_machine_mva:
            q_mvar = machine_pq_mw_mvar[mrid][1]
            ss.add(
                "PQ",
                {
                    "idx": f"S{k}",
                    "bus": ids[mrid],
                    "Vn": kv[mrid],
                    "p0": -p_mw / _BASE_MVA,
                    "q0": -q_mvar / _BASE_MVA,
                },
            )
            rows.append(
                {"machine": f"S{k}", "bus": mrid, "sn_mva": sn, "p_mw": p_mw, "small": True}
            )
            continue
        group = str(here["group"].mode().iloc[0]) if len(here) else "thermal"
        group = group if group in values_table.index else "thermal"
        vn = kv[mrid]
        ss.add(
            "PV",
            {
                "idx": f"G{k}",
                "bus": ids[mrid],
                "Vn": vn,
                "Sn": sn,
                "p0": p_mw / _BASE_MVA,
                "v0": float(voltage_pu[mrid]),
            }
            | _limits_pu(sn),
        )
        v: dict[Any, Any] = values_table.loc[group].to_dict()
        if machine_data != "v41":
            h_bus = bus_inertia_s(here)
            v["h_s"] = float(v["h_s"]) if h_bus is None else h_bus
        common = {
            "idx": f"M{k}",
            "bus": ids[mrid],
            "gen": f"G{k}",
            "Sn": sn,
            "Vn": vn,
            "M": 2 * float(v["h_s"]),
            "D": damping,
            "xd1": float(v["xd1"]),
            "ra": float(v["ra"]),
        }
        machine_kinetic += float(v["h_s"]) * sn
        if machine_model == "gencls":
            ss.add("GENCLS", common)
            rows.append(
                {"machine": f"M{k}", "bus": mrid, "sn_mva": sn, "p_mw": p_mw, "small": False}
            )
            continue
        ss.add(
            "GENROU",
            common
            | {
                "xd": float(v["xd"]),
                "xq": float(v["xq"]),
                "xq1": float(v["xq1"]),
                "xd2": float(v["xd2"]),
                "xq2": float(v["xd2"]),
                "xl": float(v["xl"]),
                "Td10": float(v["td10"]),
                "Tq10": float(v["tq10"]),
                "Td20": float(v["td20"]),
                "Tq20": float(v["tq20"]),
            },
        )
        if controls:
            ss.add("SEXS", {"idx": f"E{k}", "syn": f"M{k}"} | dict(CONTROLS["SEXS"]))
            gov = "HYGOV" if group == "hydro" and hydro_governor == "hygov" else "TGOV1"
            governors.append((gov, k, sn, p_mw))
        rows.append(
            {
                "machine": f"M{k}", "bus": mrid, "sn_mva": sn, "p_mw": p_mw, "small": False,
                "group": group,
            }
        )  # fmt: skip
    return rows, governors, machine_kinetic


def _add_neighbours(
    ss: Any,
    neighbour_power_mw: Mapping[str, float],
    voltage_pu: Mapping[str, float],
    bus: Any,
    keep: set[str],
    ids: Mapping[str, int],
    kv: Mapping[str, float],
    eq: NeighbourEquivalent | None,
    machine_kinetic: float,
    neighbour_mva: float,
    frequency_hz: float,
) -> list[dict[str, Any]]:
    """Add neighbour equivalent machines; return their rows."""
    foreign = [m for m in neighbour_power_mw if m in keep]
    largest = max(foreign, key=lambda m: abs(neighbour_power_mw[m]), default=None)
    if largest is None:
        raise DataError("no neighbouring network to hold the reference")
    external: dict[Any, Any] = DYNAMIC_VALUES.loc["external"].to_dict()
    names = dict(zip(bus["mrid"], bus["name"].astype(str), strict=True))
    shares = border_shares(
        {m: names[m] for m in foreign}, kv, None if eq is None else eq.country_energy_mws
    )
    neighbour_kinetic = 0.0
    if eq is not None:
        neighbour_kinetic = eq.kinetic_energy_mws - (
            machine_kinetic if eq.includes_germany else 0.0
        )
        if neighbour_kinetic <= 0:
            raise DataError("the German machines alone exceed the target kinetic energy")
    neighbour_rows: list[dict[str, Any]] = []
    for k, (mrid, p_mw) in enumerate(neighbour_power_mw.items()):
        if mrid not in keep:
            continue
        vn = kv[mrid]
        share = shares[mrid]
        if eq is None:
            h_s, damping = float(external["h_s"]), _DAMPING_PU
            sn = neighbour_mva
            xd1 = float(external["xd1_pu"])
        else:
            h_s = eq.h_s
            sn = neighbour_kinetic * share / h_s
            damping = eq.damping_mw_per_hz * share * frequency_hz / sn
            xd1 = sn / (1000.0 * border_short_circuit_gva(names[mrid], vn) * eq.short_circuit_scale)
        ss.add(
            "Slack" if mrid == largest else "PV",
            {
                "idx": f"X{k}",
                "bus": ids[mrid],
                "Vn": vn,
                "Sn": sn,
                "p0": p_mw / _BASE_MVA,
                "v0": float(voltage_pu[mrid]),
                "pmax": _NEIGHBOUR_LIMIT_PU,
                "pmin": -_NEIGHBOUR_LIMIT_PU,
                "qmax": _NEIGHBOUR_LIMIT_PU,
                "qmin": -_NEIGHBOUR_LIMIT_PU,
            },
        )
        ss.add(
            "GENCLS",
            {
                "idx": f"XM{k}",
                "bus": ids[mrid],
                "gen": f"X{k}",
                "Sn": sn,
                "Vn": vn,
                "M": 2 * h_s,
                "D": damping,
                "xd1": xd1,
                "ra": 0.0,
            },
        )
        if eq is not None and eq.fcr_mw_per_hz > 0:
            gain = eq.fcr_mw_per_hz * share
            reserve = eq.fcr_max_mw * share
            ss.add(
                "TGOV1",
                {
                    "idx": f"XT{k}",
                    "syn": f"XM{k}",
                    "Tn": sn,
                    "R": sn / (frequency_hz * gain),
                    "T1": eq.t_valve_s,
                    "T2": eq.t_lead_s,
                    "T3": eq.t_lag_s,
                    "VMAX": (p_mw + reserve) / sn,
                    "VMIN": (p_mw - reserve) / sn,
                    "Dt": 0.0,
                },
            )
        neighbour_rows.append(
            {
                "machine": f"XM{k}",
                "bus": mrid,
                "sn_mva": sn,
                "h_s": h_s,
                "damping_pu": damping,
                "xd1_pu": xd1,
            }
        )
    return neighbour_rows


def build_connected_case(
    tables: Any,
    voltage_pu: Mapping[str, float],
    machine_pq_mw_mvar: Mapping[str, tuple[float, float]],
    static_pq_mw_mvar: Mapping[str, tuple[float, float]],
    neighbour_power_mw: Mapping[str, float],
    out_path: str | Path,
    *,
    machine_model: Literal["genrou", "gencls"] = "genrou",
    controls: bool = True,
    neighbour_mva: float = _EXTERNAL_MVA,
    min_machine_mva: float = 0.0,
    frequency_hz: float = 50.0,
    hydro_governor: Literal["hygov", "tgov1"] = "hygov",
    neighbour_equivalent: NeighbourEquivalent | None = None,
    german_fcr_mw: float | None = DE_FCR_MW,
    machine_data: Literal["entsoe_kundur", "v41"] = "entsoe_kundur",
) -> Path:
    """Write connected tables at a solved operating point to ANDES."""
    if machine_data not in ("entsoe_kundur", "v41"):
        raise DataError(f"unknown machine_data {machine_data!r}")
    _load_openmp_libraries_first()
    andes = require("andes", "andes")
    bus, lines, transformers, keep, ids, kv = _main_network(tables)

    ss = andes.System()
    ss.config.freq = frequency_hz
    for row in bus.itertuples():
        ss.add("Bus", {"idx": ids[row.mrid], "name": str(row.name), "Vn": kv[row.mrid]})
    for k, row in enumerate(tables.energy_consumer.itertuples()):
        if row.bus_mrid in keep:
            ss.add(
                "PQ",
                {
                    "idx": f"L{k}",
                    "bus": ids[row.bus_mrid],
                    "Vn": kv[row.bus_mrid],
                    "p0": float(row.p_mw) / _BASE_MVA,
                    "q0": float(row.q_mvar) / _BASE_MVA,
                },
            )
    for k, (mrid, (p, q)) in enumerate(static_pq_mw_mvar.items()):
        if mrid in keep and (p or q):
            ss.add(
                "PQ",
                {
                    "idx": f"I{k}",
                    "bus": ids[mrid],
                    "Vn": kv[mrid],
                    "p0": -p / _BASE_MVA,
                    "q0": -q / _BASE_MVA,
                },
            )
    _add_lines(ss, lines, ids, kv)
    _add_transformers(ss, transformers, ids, kv, frequency_hz)
    fcr_mw = german_fcr_mw if neighbour_equivalent is not None else None
    rows, governors, machine_kinetic = _add_german_machines(
        ss,
        tables,
        machine_pq_mw_mvar,
        voltage_pu,
        keep,
        ids,
        kv,
        machine_model=machine_model,
        controls=controls,
        min_machine_mva=min_machine_mva,
        hydro_governor=hydro_governor,
        machine_data=machine_data,
        damping=_DAMPING_PU if machine_data == "v41" and fcr_mw is None else 0.0,
    )
    _add_german_governors(ss, governors, frequency_hz, fcr_mw)
    neighbour_rows = _add_neighbours(
        ss,
        neighbour_power_mw,
        voltage_pu,
        bus,
        keep,
        ids,
        kv,
        neighbour_equivalent,
        machine_kinetic,
        neighbour_mva,
        frequency_hz,
    )
    out = _solve_and_write(andes, ss, out_path, ids, frequency_hz)
    pd.DataFrame(rows).to_csv(out.with_suffix(".machines.csv"), index=False)
    pd.DataFrame(neighbour_rows).to_csv(out.with_suffix(".neighbours.csv"), index=False)
    return out

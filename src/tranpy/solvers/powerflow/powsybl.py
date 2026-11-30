"""The gold grid model in pypowsybl, an optional extra."""

from __future__ import annotations

import shutil
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from tranpy.core.optional import require

if TYPE_CHECKING:
    from tranpy.grids.tables import GridTables

__all__ = [
    "LoadFlowSummary",
    "export_cgmes",
    "line_ids",
    "line_loading",
    "network_from_cim_tables",
    "run_load_flow",
]


def _ids(prefix: str, mrids: pd.Series) -> list[str]:
    return [f"{prefix}_{m.replace('-', '')}" for m in mrids]


def network_from_cim_tables(
    tables: GridTables, name: str = "germany_hv", compensation: pd.DataFrame | None = None
) -> Any:
    """Build a pypowsybl network from the gold CIM tables."""
    pp = require("pypowsybl", "powsybl")
    network = pp.network.create_empty(name)
    sub = tables.substation
    german = sub["country"] == "DE"
    network.create_substations(
        id=_ids("S", sub.loc[german, "mrid"]),
        name=sub.loc[german, "site"].tolist(),
        country=["DE"] * int(german.sum()),
    )
    network.create_substations(
        id=_ids("S", sub.loc[~german, "mrid"]), name=sub.loc[~german, "site"].tolist()
    )
    vl = tables.voltage_level
    vl_id = dict(zip(vl["mrid"], _ids("VL", vl["mrid"]), strict=True))
    sub_id = dict(zip(sub["mrid"], _ids("S", sub["mrid"]), strict=True))
    network.create_voltage_levels(
        id=[vl_id[m] for m in vl["mrid"]],
        substation_id=[sub_id[m] for m in vl["substation_mrid"]],
        topology_kind=["BUS_BREAKER"] * len(vl),
        nominal_v=vl["nominal_voltage_kv"].tolist(),
        low_voltage_limit=(vl["nominal_voltage_kv"] * 0.9).tolist(),
        high_voltage_limit=(vl["nominal_voltage_kv"] * 1.1).tolist(),
    )
    bus = tables.busbar_section
    bus_id = dict(zip(bus["mrid"], _ids("B", bus["mrid"]), strict=True))
    bus_vl = dict(zip(bus["mrid"], [vl_id[m] for m in bus["voltage_level_mrid"]], strict=True))
    network.create_buses(
        id=[bus_id[m] for m in bus["mrid"]], voltage_level_id=[bus_vl[m] for m in bus["mrid"]]
    )

    line = operating_lines(tables)
    line = line[line["bus1_mrid"] != line["bus2_mrid"]]
    half_b = line["bch_s"].astype(float) / 2
    network.create_lines(
        id=_ids("L", line["mrid"]),
        voltage_level1_id=[bus_vl[m] for m in line["bus1_mrid"]],
        bus1_id=[bus_id[m] for m in line["bus1_mrid"]],
        voltage_level2_id=[bus_vl[m] for m in line["bus2_mrid"]],
        bus2_id=[bus_id[m] for m in line["bus2_mrid"]],
        r=line["r_ohm"].tolist(),
        x=line["x_ohm"].tolist(),
        g1=[0.0] * len(line),
        b1=half_b.tolist(),
        g2=[0.0] * len(line),
        b2=half_b.tolist(),
    )

    tr = tables.power_transformer
    tr = tr[tr["bus1_mrid"] != tr["bus2_mrid"]]
    ratio2 = (tr["rated_u2_kv"] / tr["rated_u1_kv"]) ** 2
    network.create_2_windings_transformers(
        id=_ids("T", tr["mrid"]),
        voltage_level1_id=[bus_vl[m] for m in tr["bus1_mrid"]],
        bus1_id=[bus_id[m] for m in tr["bus1_mrid"]],
        voltage_level2_id=[bus_vl[m] for m in tr["bus2_mrid"]],
        bus2_id=[bus_id[m] for m in tr["bus2_mrid"]],
        rated_u1=tr["rated_u1_kv"].tolist(),
        rated_u2=tr["rated_u2_kv"].tolist(),
        r=(tr["r_ohm"] * ratio2).tolist(),
        x=(tr["x_ohm"] * ratio2).tolist(),
        g=(tr["g_s"] / ratio2).tolist(),
        b=(tr["b_s"] / ratio2).tolist(),
    )
    if "phase_shift_deg" in tr:
        shifted = tr[tr["phase_shift_deg"].fillna(0.0).ne(0.0)]
        if len(shifted):
            ids = _ids("T", shifted["mrid"])
            network.create_phase_tap_changers(
                pd.DataFrame(
                    {"tap": 0, "low_tap": 0, "regulation_mode": "CURRENT_LIMITER", "regulating": False},  # noqa: E501
                    index=pd.Index(ids, name="id"),
                ),
                pd.DataFrame(
                    {"b": 0.0, "g": 0.0, "r": 0.0, "x": 0.0, "rho": 1.0,
                     "alpha": shifted["phase_shift_deg"].astype(float).to_numpy()},
                    index=pd.Index(ids, name="id"),
                ),
            )  # fmt: skip

    nominal = dict(
        zip(
            bus["mrid"],
            [vl.set_index("mrid").at[m, "nominal_voltage_kv"] for m in bus["voltage_level_mrid"]],
            strict=True,
        )
    )
    gen = tables.synchronous_machine
    ext = tables.external_network_injection
    network.create_generators(
        id=_ids("G", gen["mrid"]) + _ids("X", ext["mrid"]),
        voltage_level_id=[bus_vl[m] for m in gen["bus_mrid"]]
        + [bus_vl[m] for m in ext["bus_mrid"]],
        bus_id=[bus_id[m] for m in gen["bus_mrid"]] + [bus_id[m] for m in ext["bus_mrid"]],
        min_p=gen["min_p_mw"].tolist() + [-10_000.0] * len(ext),
        max_p=gen["max_p_mw"].tolist() + [10_000.0] * len(ext),
        target_p=gen["p_mw"].tolist() + ext["p_mw"].tolist(),
        target_v=[nominal[m] * v for m, v in zip(gen["bus_mrid"], gen["target_v_pu"], strict=True)]
        + [nominal[m] * v for m, v in zip(ext["bus_mrid"], ext["target_v_pu"], strict=True)],
        target_q=_target_q(gen) + [0.0] * len(ext),
        voltage_regulator_on=gen["voltage_control"].tolist() + [True] * len(ext),
    )
    if len(ext):
        network.create_extensions(
            "activePowerControl",
            id=_ids("X", ext["mrid"]),
            droop=[0.0] * len(ext),
            participate=[False] * len(ext),
        )
    load = tables.energy_consumer
    network.create_loads(
        id=_ids("C", load["mrid"]),
        voltage_level_id=[bus_vl[m] for m in load["bus_mrid"]],
        bus_id=[bus_id[m] for m in load["bus_mrid"]],
        p0=load["p_mw"].tolist(),
        q0=load["q_mvar"].tolist(),
    )
    out_of_service = _ids("G", gen.loc[~gen["in_service"].astype(bool), "mrid"])
    if out_of_service:
        network.update_generators(id=out_of_service, connected=[False] * len(out_of_service))
    if compensation is not None and len(compensation):
        _add_compensation(network, compensation, bus_id, bus_vl, nominal)
    return network


def _target_q(gen: pd.DataFrame) -> list[float]:
    if "target_q_mvar" not in gen:
        return [0.0] * len(gen)
    return gen["target_q_mvar"].astype(float).fillna(0.0).tolist()


def _add_compensation(
    network: Any,
    units: pd.DataFrame,
    bus_id: dict[str, str],
    bus_vl: dict[str, str],
    nominal: dict[str, float],
) -> None:
    controlled = units[units["kind"].eq("controlled")]
    if len(controlled):
        ids = _ids("Q", controlled["mrid"])
        network.create_generators(
            id=ids,
            voltage_level_id=[bus_vl[m] for m in controlled["bus_mrid"]],
            bus_id=[bus_id[m] for m in controlled["bus_mrid"]],
            min_p=[0.0] * len(ids),
            max_p=[0.0] * len(ids),
            target_p=[0.0] * len(ids),
            target_v=[
                nominal[m] * float(v)
                for m, v in zip(controlled["bus_mrid"], controlled["target_v_pu"], strict=True)
            ],
            target_q=[0.0] * len(ids),
            voltage_regulator_on=[True] * len(ids),
        )
        network.create_minmax_reactive_limits(
            pd.DataFrame(
                {
                    "min_q": controlled["q_min_mvar"].astype(float).to_numpy(),
                    "max_q": controlled["q_max_mvar"].astype(float).to_numpy(),
                },
                index=pd.Index(ids, name="id"),
            )
        )
    shunts = units[units["kind"].eq("shunt")]
    if len(shunts):
        ids = _ids("H", shunts["mrid"])
        kv = np.array([float(nominal[m]) for m in shunts["bus_mrid"]])
        network.create_shunt_compensators(
            pd.DataFrame(
                {
                    "voltage_level_id": [bus_vl[m] for m in shunts["bus_mrid"]],
                    "bus_id": [bus_id[m] for m in shunts["bus_mrid"]],
                    "model_type": "LINEAR",
                    "section_count": 1,
                    "target_v": 0.0,
                    "target_deadband": 0.0,
                },
                index=pd.Index(ids, name="id"),
            ),
            pd.DataFrame(
                {
                    "g_per_section": 0.0,
                    "b_per_section": shunts["q_max_mvar"].astype(float).to_numpy() / kv**2,
                    "max_section_count": 1,
                },
                index=pd.Index(ids, name="id"),
            ),
        )


@dataclass(frozen=True)
class LoadFlowSummary:
    """Load flow result of the main synchronous component."""

    status: str
    iterations: int
    slack_mismatch_mw: float
    v_min_pu: float
    v_max_pu: float
    max_line_loading_pu: float
    load_mw: float
    generation_mw: float
    buses_solved: int

    def as_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


def operating_lines(
    tables: GridTables, statuses: tuple[str, ...] = ("in_operation",)
) -> pd.DataFrame:
    """Return lines whose status is in the given statuses."""
    lines = tables.ac_line_segment
    if "status" not in lines:
        return lines
    return lines[lines["status"].fillna("in_operation").isin(statuses)]


def line_ids(tables: GridTables) -> dict[str, str]:
    """Map pypowsybl line ids to segment mrids."""
    return dict(
        zip(_ids("L", tables.ac_line_segment["mrid"]), tables.ac_line_segment["mrid"], strict=True)
    )


def line_loading(network: Any, tables: GridTables) -> pd.Series:
    """Return largest end current over rated current per line."""
    lines = network.get_lines()
    rated = dict(
        zip(
            _ids("L", tables.ac_line_segment["mrid"]),
            tables.ac_line_segment["rated_current_a"].astype(float),
            strict=True,
        )
    )
    current = lines[["i1", "i2"]].abs().max(axis=1)
    loading = (current / lines.index.map(rated)).dropna()
    ids = line_ids(tables)
    return pd.Series(loading.to_numpy(), index=[ids[i] for i in loading.index], name="loading")


def run_load_flow(network: Any, tables: GridTables) -> LoadFlowSummary:
    """Run AC power flow with slack distributed over generation."""
    pp = require("pypowsybl", "powsybl")
    parameters = pp.loadflow.Parameters(
        distributed_slack=True,
        balance_type=pp.loadflow.BalanceType.PROPORTIONAL_TO_GENERATION_P_MAX,
    )
    results = pp.loadflow.run_ac(network, parameters)
    main = results[0]
    buses = network.get_buses()
    vls = network.get_voltage_levels()
    solved = buses.dropna(subset=["v_mag"])
    v_pu = solved["v_mag"] / solved["voltage_level_id"].map(vls["nominal_v"])
    values = line_loading(network, tables)
    loading = float(values.max()) if len(values) else np.nan
    loads = network.get_loads()
    gens = network.get_generators()
    return LoadFlowSummary(
        status=str(main.status.name),
        iterations=int(main.iteration_count),
        slack_mismatch_mw=float(sum(s.active_power_mismatch for s in main.slack_bus_results)),
        v_min_pu=float(v_pu.min()) if len(v_pu) else np.nan,
        v_max_pu=float(v_pu.max()) if len(v_pu) else np.nan,
        max_line_loading_pu=loading,
        load_mw=float(loads["p"].sum()),
        generation_mw=float(-gens["p"].sum()),
        buses_solved=len(solved),
    )


def export_cgmes(network: Any, path: str | Path) -> Path:
    """Write the network as a CGMES zip archive."""
    out = Path(path).with_suffix(".zip")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp) / out.stem
        network.save(str(base), format="CGMES")
        profiles = sorted(Path(tmp).glob(f"{out.stem}_*.xml"))
        local = Path(tmp) / out.name
        with zipfile.ZipFile(local, "w", zipfile.ZIP_DEFLATED) as archive:
            for profile in profiles:
                archive.write(profile, profile.name)
        shutil.copyfile(local, out)
    return out

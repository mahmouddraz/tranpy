from __future__ import annotations

from types import SimpleNamespace

import pandas as pd
import pytest

pytest.importorskip("pypowsybl")

from tranpy.solvers.powerflow.powsybl import (
    network_from_cim_tables,
    run_load_flow,
)

pytestmark = pytest.mark.requires_powsybl


def _tables() -> SimpleNamespace:
    return SimpleNamespace(
        substation=pd.DataFrame({"mrid": ["s", "n"], "site": ["s", "n"], "country": ["DE", "FR"]}),
        voltage_level=pd.DataFrame(
            {"mrid": ["v", "w"], "substation_mrid": ["s", "n"], "nominal_voltage_kv": [380.0] * 2}
        ),
        busbar_section=pd.DataFrame({"mrid": ["a", "b"], "voltage_level_mrid": ["v", "w"]}),
        ac_line_segment=pd.DataFrame(
            {
                "mrid": ["l1"],
                "bus1_mrid": ["a"],
                "bus2_mrid": ["b"],
                "r_ohm": [1.0],
                "x_ohm": [10.0],
                "bch_s": [0.0],
                "rated_current_a": [1000.0],
            }
        ),
        power_transformer=pd.DataFrame(
            columns=[
                *("mrid", "bus1_mrid", "bus2_mrid", "rated_u1_kv", "rated_u2_kv"),
                *("r_ohm", "x_ohm", "g_s", "b_s"),
            ]
        ),
        synchronous_machine=pd.DataFrame(
            {
                "mrid": ["g1", "g2"],
                "bus_mrid": ["a", "a"],
                "p_mw": [100.0, 100.0],
                "min_p_mw": [0.0, 0.0],
                "max_p_mw": [500.0, 500.0],
                "target_v_pu": [1.0, 1.0],
                "voltage_control": [True, True],
                "in_service": [True, True],
            }
        ),
        external_network_injection=pd.DataFrame(
            {"mrid": ["x"], "bus_mrid": ["b"], "p_mw": [50.0], "target_v_pu": [1.0]}
        ),
        energy_consumer=pd.DataFrame(
            {"mrid": ["c"], "bus_mrid": ["a"], "p_mw": [300.0], "q_mvar": [0.0]}
        ),
    )


def test_neighbour_keeps_its_exchange_and_plants_take_the_slack() -> None:
    tables = _tables()
    network = network_from_cim_tables(tables)
    summary = run_load_flow(network, tables)
    p = -network.get_generators()["p"]
    assert summary.status == "CONVERGED"
    assert p["X_x"] == pytest.approx(50.0, abs=1e-3)
    assert p["G_g1"] == pytest.approx(p["G_g2"]) and p["G_g1"] > 125.0


def test_summary_reads_slack_mismatch_and_keeps_unit_names() -> None:
    tables = _tables()
    summary = run_load_flow(network_from_cim_tables(tables), tables)
    assert abs(summary.slack_mismatch_mw) < 1.0
    assert set(summary.as_dict()) == set(summary.__dict__)
    assert 0 < summary.as_dict()["max_line_loading_pu"] < 1

from __future__ import annotations

from types import SimpleNamespace

import pandas as pd
import pytest

pp = pytest.importorskip("pandapower")

from tranpy.solvers.powerflow.pandapower import line_loading, network_from_cim_tables  # noqa: E402


def _tables(wind_mw: float = 40.0) -> SimpleNamespace:
    machine = {"in_service": True, "min_p_mw": 0.0, "target_v_pu": 1.02}
    return SimpleNamespace(
        voltage_level=pd.DataFrame({"mrid": ["v"], "nominal_voltage_kv": [380.0]}),
        busbar_section=pd.DataFrame({"mrid": ["a", "b"], "voltage_level_mrid": ["v", "v"]}),
        ac_line_segment=pd.DataFrame(
            {
                "mrid": ["l1", "out"],
                "bus1_mrid": ["a", "a"],
                "bus2_mrid": ["b", "b"],
                "length_km": [10.0, 10.0],
                "r_ohm": [1.0, 1.0],
                "x_ohm": [10.0, 10.0],
                "bch_s": [0.0, 0.0],
                "rated_current_a": [1000.0, 1000.0],
                "status": ["in_operation", "under_construction"],
            }
        ),
        power_transformer=pd.DataFrame(
            columns=[
                "mrid",
                "bus1_mrid",
                "bus2_mrid",
                "rated_u1_kv",
                "rated_u2_kv",
                "r_ohm",
                "x_ohm",
                "g_s",
                "b_s",
            ]
        ),
        synchronous_machine=pd.DataFrame(
            [
                {
                    **machine,
                    "bus_mrid": "a",
                    "fuel": "Erdgas",
                    "p_mw": 60.0,
                    "max_p_mw": 500.0,
                    "voltage_control": True,
                },
                {
                    **machine,
                    "bus_mrid": "b",
                    "fuel": "Windenergie (Onshore-Anlage)",
                    "p_mw": wind_mw,
                    "max_p_mw": 100.0,
                    "voltage_control": False,
                },
            ]
        ),
        external_network_injection=pd.DataFrame(
            columns=["mrid", "bus_mrid", "p_mw", "target_v_pu"]
        ),
        energy_consumer=pd.DataFrame({"bus_mrid": ["b"], "p_mw": [100.0], "q_mvar": [0.0]}),
    )


def test_only_operating_lines_and_wind_is_static() -> None:
    net = network_from_cim_tables(_tables(), voltage_control="fuel")
    assert net.line["name"].tolist() == ["l1"]
    assert len(net.gen) == 0
    wind = net.sgen[net.sgen["name"].ne("slack dispatch")]
    assert wind["p_mw"].tolist() == [40.0]
    assert wind["q_mvar"].tolist() == [0.0]


def test_inverter_power_factor_gives_reactive_power() -> None:
    net = network_from_cim_tables(_tables(), voltage_control="fuel", inverter_cos_phi=0.8)
    wind = net.sgen[net.sgen["name"].ne("slack dispatch")]
    assert wind["q_mvar"].iloc[0] == pytest.approx(30.0)


def test_flow_and_loading_match_a_hand_calculation() -> None:
    net = network_from_cim_tables(_tables())
    pp.runpp(net)
    slack_dispatch = net.sgen.loc[net.sgen["name"].eq("slack dispatch"), "p_mw"].sum()
    assert net.res_ext_grid["p_mw"].iloc[0] + slack_dispatch == pytest.approx(60.0, abs=0.1)
    assert line_loading(net)["l1"] == pytest.approx(0.089, abs=0.003)


def test_distributed_slack_keeps_the_dispatch_of_the_slack_bus() -> None:
    pp = pytest.importorskip("pandapower")
    tables = _tables()
    net = network_from_cim_tables(tables, voltage_control="table")
    pp.runpp(net, distributed_slack=True)
    total = net.res_ext_grid.p_mw.sum() + net.res_gen.p_mw.sum() + net.res_sgen.p_mw.sum()
    assert total == pytest.approx(net.res_load.p_mw.sum() + net.res_line.pl_mw.sum(), abs=1e-3)
    assert net.sgen["name"].eq("slack dispatch").any()


def _slack_tables() -> SimpleNamespace:
    t = _tables()
    t.busbar_section = pd.DataFrame({"mrid": ["a", "b", "c", "d"], "voltage_level_mrid": ["v"] * 4})
    line = t.ac_line_segment.iloc[0].to_dict()
    t.ac_line_segment = pd.DataFrame(
        [
            {**line, "mrid": m, "bus1_mrid": "a", "bus2_mrid": b}
            for m, b in zip("xyz", "bcd", strict=True)
        ]
    )
    rows = [
        ("a", "Erdgas", 200.0, 500.0, True),
        ("b", "Steinkohle", 100.0, 400.0, True),
        ("c", "Solare Strahlungsenergie", 50.0, 300.0, True),
        ("c", "Pumpspeicher", 0.0, 200.0, False),
        ("c", "Biomasse", 10.0, 20.0, True),
    ]
    t.synchronous_machine = pd.DataFrame(
        [
            {"bus_mrid": b, "fuel": f, "p_mw": p, "max_p_mw": m, "in_service": s,
             "min_p_mw": 0.0, "target_v_pu": 1.02, "voltage_control": True}
            for b, f, p, m, s in rows
        ]
    )  # fmt: skip
    t.external_network_injection = pd.DataFrame(
        {"mrid": ["n"], "bus_mrid": ["d"], "p_mw": [-50.0], "target_v_pu": [1.0]}
    )
    t.energy_consumer = pd.DataFrame({"bus_mrid": ["b"], "p_mw": [300.0], "q_mvar": [0.0]})
    return t


def _weights(net: object) -> dict[str, float]:
    w = {"a": float(net.ext_grid.slack_weight.iloc[0])}
    w.update(zip(net.gen["name"], net.gen["slack_weight"].astype(float), strict=True))
    return w


def test_default_slack_weights_are_max_p_unchanged() -> None:
    t = _slack_tables()
    default = network_from_cim_tables(t)
    explicit = network_from_cim_tables(t, slack_weights="max_p")
    assert _weights(default) == {"a": 500.0, "b": 400.0, "c": 320.0, "n": 0.0}
    for k in ("ext_grid", "gen", "sgen", "load", "line"):
        pd.testing.assert_frame_equal(getattr(default, k), getattr(explicit, k))


def test_reserve_headroom_weights() -> None:
    net = network_from_cim_tables(_slack_tables(), slack_weights="reserve_headroom")
    w = _weights(net)
    assert sum(w.values()) == pytest.approx(1.0)
    assert w == pytest.approx({"a": 0.5, "b": 0.5, "c": 0.0, "n": 0.0})
    pp.runpp(net, distributed_slack=True)
    assert net.res_gen.p_mw[net.gen["name"].eq("c")].iloc[0] == pytest.approx(60.0)
    assert net.res_gen.p_mw[net.gen["name"].eq("n")].iloc[0] == pytest.approx(-50.0)


def test_unknown_slack_weights_raise() -> None:
    from tranpy.core.errors import DataError

    with pytest.raises(DataError):
        network_from_cim_tables(_slack_tables(), slack_weights="nope")  # type: ignore[arg-type]


def test_reserve_directional_weights() -> None:
    t = _slack_tables()
    t.synchronous_machine.loc[t.synchronous_machine.fuel.eq("Steinkohle"), "min_p_mw"] = 40.0
    up = network_from_cim_tables(t, slack_weights="reserve_directional")
    head = network_from_cim_tables(t, slack_weights="reserve_headroom")
    assert _weights(up) == pytest.approx(_weights(head))
    down = network_from_cim_tables(t, slack_weights="reserve_directional", slack_direction="down")
    assert _weights(down) == pytest.approx({"a": 200 / 260, "b": 60 / 260, "c": 0.0, "n": 0.0})


def test_unknown_slack_direction_raises() -> None:
    from tranpy.core.errors import DataError

    with pytest.raises(DataError):
        network_from_cim_tables(
            _slack_tables(),
            slack_weights="reserve_directional",
            slack_direction="sideways",  # type: ignore[arg-type]
        )


def test_topology_reuse_equals_full_build() -> None:
    from tranpy.solvers.powerflow.pandapower import network_topology

    t = _slack_tables()
    topo = network_topology(t)
    t.energy_consumer = pd.DataFrame({"bus_mrid": ["b"], "p_mw": [350.0], "q_mvar": [5.0]})
    full = network_from_cim_tables(t, slack_weights="reserve_headroom")
    reuse = network_from_cim_tables(t, slack_weights="reserve_headroom", topology=topo)
    assert len(topo.gen) == len(topo.load) == 0
    for k in ("bus", "line", "trafo", "ext_grid", "gen", "sgen", "load", "shunt"):
        pd.testing.assert_frame_equal(getattr(full, k), getattr(reuse, k))


def _down_tables() -> SimpleNamespace:
    t = _slack_tables()
    m = t.synchronous_machine
    m.loc[m.fuel.eq("Steinkohle"), "min_p_mw"] = 40.0
    m.loc[m.fuel.eq("Erdgas"), "max_p_mw"] = 2000.0
    m.loc[m.fuel.eq("Erdgas"), "p_mw"] = 50.0
    t.energy_consumer = pd.DataFrame({"bus_mrid": ["b"], "p_mw": [80.0], "q_mvar": [0.0]})
    return t


def _unit_p(net: object) -> dict[str, float]:
    p = {
        "a": float(
            net.res_ext_grid.p_mw.sum()
            + net.res_sgen.p_mw[net.sgen.name.eq("slack dispatch")].sum()
        )
    }
    p.update(zip(net.gen["name"], net.res_gen.p_mw.astype(float), strict=True))
    return p


def test_downward_imbalance_keeps_units_above_min_p() -> None:
    t = _down_tables()
    head = network_from_cim_tables(t, slack_weights="reserve_headroom")
    pp.runpp(head, distributed_slack=True)
    down = network_from_cim_tables(t, slack_weights="reserve_directional", slack_direction="down")
    pp.runpp(down, distributed_slack=True)
    assert _unit_p(head)["a"] < 0.0
    p = _unit_p(down)
    assert p["a"] >= 0.0
    assert p["b"] >= 40.0


def test_reserve_shortfall_is_flagged() -> None:
    from tranpy.solvers.powerflow.pandapower import reserve_room, reserve_shortfall

    m = _down_tables().synchronous_machine
    up, down = reserve_room(m)
    assert (up, down) == pytest.approx((1950.0 + 300.0, 50.0 + 60.0))
    assert reserve_shortfall(m, -100.0) == (False, "down", pytest.approx(110.0))
    assert reserve_shortfall(m, -120.0)[0] is True
    assert reserve_shortfall(m, 2000.0) == (False, "up", pytest.approx(2250.0))
    assert reserve_shortfall(m, 2300.0)[0] is True

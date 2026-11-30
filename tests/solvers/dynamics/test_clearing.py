from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from tranpy.solvers.dynamics import FaultScenario

pytestmark = [pytest.mark.requires_andes, pytest.mark.slow]
pytest.importorskip("andes")
pytest.importorskip("openpyxl")

FAULT_START = 1.0
WINDOW_S = 6.0
WIDTH_S = 0.004
X_FAULT = 1e-4
X_GEN, X_FEED, X_PARALLEL = 0.245, 0.15, 0.4
V_GEN, P_BASE, M_GEN, FREQ = 1.05, 0.9, 5.7512, 50.0
FAULT_LINE = 1


def _write_smib(path: Path) -> None:
    import pandas as pd

    bus = {"Vn": 110, "vmax": 1.5, "vmin": 0.5, "a0": 0, "area": 1, "zone": 1, "owner": 1}
    gen = {"Vn": 110, "fn": FREQ, "ra": 1e-8, "kp": 0, "kw": 0, "S10": 0, "S12": 0}
    line = {"Sn": 100, "fn": FREQ, "Vn1": 110, "Vn2": 110, "r": 0, "b": 0, "trans": 0, "tap": 1}
    sheets = {
        "Bus": [dict(bus, idx=i, u=1, name=str(i), v0=v) for i, v in ((1, 1.05), (2, 1), (3, 1))],
        "Area": [{"idx": 1, "u": 1, "name": "AREA1"}],
        "PQ": [{"idx": "PQ_1", "u": 1, "bus": 3, "Vn": 110, "p0": 0, "q0": 0}],
        "PV": [
            {
                "idx": "PV_1",
                "u": 1,
                "Sn": 100,
                "Vn": 110,
                "bus": 1,
                "p0": P_BASE,
                "q0": 0,
                "v0": V_GEN,
                "pmax": 999,
                "pmin": -1,
                "qmax": 999,
                "qmin": -999,
                "xs": 0.3,
            }
        ],
        "Slack": [
            {
                "idx": "Slack_1",
                "u": 1,
                "Sn": 100,
                "Vn": 110,
                "bus": 2,
                "p0": 0,
                "q0": 0,
                "v0": 1,
                "a0": 0,
                "pmax": 999,
                "pmin": -1,
                "qmax": 999,
                "qmin": -999,
                "xs": 0.3,
            }
        ],
        "Line": [
            dict(line, idx=f"Line_{k}", u=1, name=f"Line {k}", bus1=b1, bus2=b2, x=x)
            for k, b1, b2, x in ((1, 1, 3, X_FEED), (2, 2, 3, X_PARALLEL), (3, 2, 3, X_PARALLEL))
        ],
        "GENCLS": [
            dict(
                gen,
                idx="GENCLS_1",
                u=1,
                bus=1,
                gen="PV_1",
                Sn=100,
                D=0,
                M=M_GEN,
                xl=0.15,
                xd1=X_GEN,
            ),
            dict(
                gen, idx="GENCLS_2", u=1, bus=2, gen="Slack_1", Sn=1e9, D=2, M=6, xl=1e-8, xd1=0.01
            ),
        ],
    }
    with pd.ExcelWriter(path) as writer:
        for name, rows in sheets.items():
            pd.DataFrame(rows).to_excel(writer, sheet_name=name, index=False)


def equal_area_cct(operating_point: float, *, trip: bool) -> float:
    from scipy.integrate import solve_ivp
    from scipy.optimize import brentq

    pm = P_BASE * operating_point
    x_pre = X_FEED + X_PARALLEL / 2
    theta = math.asin(pm * x_pre / V_GEN)
    v1 = V_GEN * complex(math.cos(theta), math.sin(theta))
    e1 = v1 + 1j * X_GEN * (v1 - 1.0) / (1j * x_pre)
    e, d0 = abs(e1), math.atan2(e1.imag, e1.real)
    xa, xb = X_GEN + X_FEED, X_PARALLEL / 2
    p_fault = e / (xa + xb + xa * xb / X_FAULT)
    p_post = e / (xa + (X_PARALLEL if trip else xb))
    du = math.pi - math.asin(pm / p_post)

    def excess(dc: float) -> float:
        acc = pm * (dc - d0) + p_fault * (math.cos(dc) - math.cos(d0))
        dec = p_post * (math.cos(dc) - math.cos(du)) - pm * (du - dc)
        return acc - dec

    dcr = brentq(excess, d0, du, xtol=1e-12)
    ws = 2 * math.pi * FREQ

    def reach(t: float, x: list[float]) -> float:
        return x[0] - dcr

    reach.terminal = True  # type: ignore[attr-defined]
    s = solve_ivp(
        lambda t, x: [ws * x[1], (pm - p_fault * math.sin(x[0])) / M_GEN],
        (0, 2.0),
        [d0, 0.0],
        events=reach,
        rtol=1e-10,
        atol=1e-12,
        max_step=1e-3,
    )
    return float(s.t_events[0][0])


@pytest.fixture(scope="module")
def smib_case(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("smib") / "smib_D0.xlsx"
    _write_smib(path)
    return path


def _engine(case: Path, *, trip: bool):  # type: ignore[no-untyped-def]
    from tranpy.solvers.dynamics.andes import AndesEngine

    class Engine(AndesEngine):
        def _load(self, *, setup: bool):  # type: ignore[no-untyped-def]
            ss = super()._load(setup=setup)
            if not setup and not trip:
                add = ss.add

                def add_except_line_toggle(model, params):  # type: ignore[no-untyped-def]
                    if model == "Toggle" and params.get("model") == "Line":
                        return None
                    return add(model, params)

                ss.add = add_except_line_toggle
            return ss

    return Engine(
        system_name="smib",
        case=case,
        simulation_time_s=FAULT_START + WINDOW_S,
        step_s=0.01,
        record_buses="all",
        shift_governor_limits=False,
    )


def _unstable(engine, op: float, clearing_s: float) -> bool:  # type: ignore[no-untyped-def]
    sc = FaultScenario(
        scenario_id=0,
        fault_line=FAULT_LINE,
        fault_start_s=FAULT_START,
        clearing_duration_s=clearing_s,
        fault_resistance_ohm=0.0,
        fault_reactance_ohm=0.0,
        load_index=0,
        operating_point=op,
        fault_position=1.0,
    )
    r = engine._simulate_one(sc)
    assert r.completed, f"op {op}, clearing {clearing_s:.4f} s: simulation failed"
    oos = [j for j, c in enumerate(r.channel_names) if c.endswith("s:outofstep")]
    return bool((r.values[:, oos] > 0.5).any())


def _engine_cct(engine, op: float, lo: float = 0.05, hi: float = 0.6) -> tuple[float, float]:  # type: ignore[no-untyped-def]
    assert not _unstable(engine, op, lo) and _unstable(engine, op, hi)
    while hi - lo > WIDTH_S:
        mid = round((lo + hi) / 2, 6)
        if _unstable(engine, op, mid):
            hi = mid
        else:
            lo = mid
    return lo, hi


@pytest.mark.parametrize("trip", [True, False], ids=["line_trip", "self_clearing"])
@pytest.mark.parametrize("op", [0.4, 0.5, 0.7, 1.0])
def test_cct_matches_equal_area(smib_case: Path, op: float, trip: bool) -> None:
    lo, hi = _engine_cct(_engine(smib_case, trip=trip), op)
    eac = equal_area_cct(op, trip=trip)
    assert lo - WIDTH_S <= eac <= hi + WIDTH_S, (op, trip, lo, hi, eac)


def test_short_cct_labels_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    import tranpy.solvers.dynamics.andes as andes_engine

    engine = andes_engine.AndesEngine("new_england", simulation_time_s=4.0, step_s=0.01)
    points = [(line, t) for line in (15, 16, 17) for t in (0.1, 0.15, 0.175, 0.2)]

    def labels() -> list[int | None]:
        out: list[int | None] = []
        for line, t in points:
            r = engine._simulate_one(
                FaultScenario(
                    scenario_id=0, fault_line=line, fault_start_s=0.5, clearing_duration_s=t
                )
            )
            oos = [j for j, c in enumerate(r.channel_names) if c.endswith("s:outofstep")]
            out.append(int((r.values[:, oos] > 0.5).any()) if r.completed else None)
        return out

    fixed = labels()
    monkeypatch.setattr(andes_engine, "install_fault_restore", lambda ss: None)
    monkeypatch.setattr(andes_engine, "NEWTON_MAX_ITER", 15)
    stock = labels()
    assert fixed == stock == [0, 0, 0, 1] * 3


def test_fault_restore_shifts_angles_by_coi_advance(smib_case: Path) -> None:
    from tranpy.solvers.dynamics.andes import install_fault_restore

    ss = _engine(smib_case, trip=True)._load(setup=False)
    ss.add("Fault", {"bus": 3, "tf": 0.1, "tc": 0.2, "xf": X_FAULT, "rf": 0.0})
    ss.setup()
    ss.PFlow.run()
    ss.TDS.init()
    install_fault_restore(ss)
    pre = np.array(ss.dae.y)
    gen = ss.GENCLS
    assert ss.Fault.tf.callback(np.array([1]))
    ss.dae.x[gen.delta.a] += np.array([0.3, 0.0])
    ss.dae.y[:] = 0.0
    assert ss.Fault.tc.callback(np.array([1]))
    m = np.asarray(gen.M.v, dtype=float)
    shift = 0.3 * m[0] / m.sum()
    expected = pre.copy()
    expected[ss.Bus.a.a] += shift
    np.testing.assert_allclose(ss.dae.y, expected)
    assert ss.Fault.uf.v[0] == 0

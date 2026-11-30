from __future__ import annotations

import numpy as np
import pytest

from tranpy.stability.transient.direct.pebs import (
    ClassicalSystem,
    classical_cct_bisection,
    electrical_power,
    fault_on_trajectory,
    pebs_cct,
    post_fault_sep,
    potential_energy,
    reduce_to_internal,
    transient_energy,
)


def _smib(
    pm: float = 0.8, x: float = 0.5, m_gen: float = 0.1, m_inf: float = 1e6
) -> ClassicalSystem:
    xd = 0.2
    y = np.array([[1 / (1j * x), -1 / (1j * x)], [-1 / (1j * x), 1 / (1j * x)]])
    xt = xd + x + 1e-4
    pmax = 1.0 * 1.0 / xt
    d0 = np.arcsin(pm / pmax)
    return ClassicalSystem(
        y_bus=y,
        gen_bus=np.array([0, 1]),
        z_int=np.array([1j * xd, 1j * 1e-4]),
        e_mag_pu=np.array([1.0, 1.0]),
        theta0_rad=np.array([d0, 0.0]),
        pm_pu=np.array([pm, -pm]),
        m=np.array([m_gen, m_inf]),
        d=np.zeros(2),
        f0_hz=50.0,
    )


def test_smib_pebs_equals_equal_area():
    s = _smib()
    y_pre = reduce_to_internal(s)
    y_fault = reduce_to_internal(s, s.y_bus + np.diag([1e6 + 0j, 0]))
    r = pebs_cct(s, y_fault, y_pre, t_max_s=1.0)
    pm, pmax = s.pm_pu[0], abs(np.imag(y_pre[0, 1]))
    d0 = np.arcsin(pm / pmax)
    dcr = np.arccos((np.pi - 2 * d0) * np.sin(d0) - np.cos(d0))
    tcr = np.sqrt(2 * s.m[0] * (dcr - d0) / (s.ws * pm))
    assert r.status == "bracketed"
    assert r.cct_s == pytest.approx(tcr, rel=2e-3)


def test_smib_classical_bisection_brackets_equal_area():
    s = _smib(m_gen=10.0)
    y_pre = reduce_to_internal(s)
    y_fault = reduce_to_internal(s, s.y_bus + np.diag([1e6 + 0j, 0]))
    lo, hi, st = classical_cct_bisection(s, y_fault, y_pre, width_s=0.002)
    pm, pmax = s.pm_pu[0], abs(np.imag(y_pre[0, 1]))
    d0 = np.arcsin(pm / pmax)
    tcr = np.sqrt(
        2 * s.m[0] * (np.arccos((np.pi - 2 * d0) * np.sin(d0) - np.cos(d0)) - d0) / (s.ws * pm)
    )
    assert st == "bracketed" and lo - 1e-3 <= tcr <= hi + 1e-3


def _three_machine(lossy: bool) -> ClassicalSystem:
    r = 0.01 if lossy else 0.0
    br = [(0, 1, r, 0.1), (1, 2, r, 0.12), (0, 2, r, 0.15), (2, 3, r, 0.08)]
    y = np.zeros((4, 4), dtype=complex)
    for a, b, rr, xx in br:
        ys = 1 / complex(rr, xx)
        y[a, a] += ys
        y[b, b] += ys
        y[a, b] -= ys
        y[b, a] -= ys
    y[3, 3] += 0.9 - 0.3j if lossy else -0.3j
    gen_bus = np.array([0, 1, 2])
    z = 1j * np.array([0.2, 0.25, 0.15])
    e = np.array([1.08, 1.05, 1.03])
    s0 = ClassicalSystem(
        y_bus=y,
        gen_bus=gen_bus,
        z_int=z,
        e_mag_pu=e,
        theta0_rad=np.zeros(3),
        pm_pu=np.zeros(3),
        m=np.array([0.12, 0.08, 0.2]),
        d=np.zeros(3),
    )
    th = np.array([0.25, 0.1, 0.0])
    pm = electrical_power(th, e, reduce_to_internal(s0))
    return ClassicalSystem(
        y_bus=y, gen_bus=gen_bus, z_int=z, e_mag_pu=e, theta0_rad=th, pm_pu=pm, m=s0.m, d=s0.d
    )


def test_energy_conserved_lossless_post_fault():
    s = _three_machine(lossy=False)
    y_post = reduce_to_internal(s)
    th_s = post_fault_sep(s, y_post)
    kick = ClassicalSystem(
        **{**s.__dict__, "theta0_rad": s.theta0_rad + np.array([0.6, -0.2, 0.0])}
    )
    _t, th, w = fault_on_trajectory(kick, y_post, 0.5)
    vke, vpe = transient_energy(th, w, th_s, s, y_post)
    v = vke + vpe
    assert np.ptp(v) < 1e-6 * max(1.0, abs(v).max())


def test_potential_gradient_exact_along_ray():
    s = _three_machine(lossy=True)
    y_post = reduce_to_internal(s)
    th_s = post_fault_sep(s, y_post)
    delta = np.array([0.4, -0.1, 0.0])
    delta -= (s.m @ delta) / s.m.sum()
    for sc in (0.2, 0.7, 1.3):
        th = th_s + sc * delta
        h = 1e-6
        dv = (
            potential_energy(th_s + (sc + h) * delta, th_s, s, y_post)
            - potential_energy(th_s + (sc - h) * delta, th_s, s, y_post)
        ) / (2 * h)
        mis = s.pm_pu - electrical_power(th, s.e_mag_pu, y_post)
        expect = -(mis - s.m / s.m.sum() * mis.sum()) @ delta
        assert dv == pytest.approx(expect, rel=1e-5, abs=1e-8)


def test_sep_is_equilibrium_in_coi():
    s = _three_machine(lossy=True)
    y_post = reduce_to_internal(s)
    th = post_fault_sep(s, y_post)
    mis = s.pm_pu - electrical_power(th, s.e_mag_pu, y_post)
    assert np.allclose(mis - s.m / s.m.sum() * mis.sum(), 0, atol=1e-9)
    assert abs(s.m @ th) < 1e-9


def test_classical_from_andes_requires_initialised_system():
    from types import SimpleNamespace

    from tranpy.core.errors import ConfigurationError
    from tranpy.stability.transient.direct.pebs import classical_from_andes

    with pytest.raises(ConfigurationError, match="not initialised"):
        classical_from_andes(SimpleNamespace(TDS=SimpleNamespace(initialized=False)))


def test_pebs_names_exported():
    import tranpy.stability.transient as tr

    for name in (
        "pebs_cct",
        "classical_cct_bisection",
        "ClassicalSystem",
        "PebsResult",
        "classical_from_andes",
        "reduce_to_internal",
    ):
        assert hasattr(tr, name) and name in tr.__all__

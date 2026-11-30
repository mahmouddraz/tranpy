"""Critical clearing time by PEBS; tends to overestimate it."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, cast

import numpy as np
import numpy.typing as npt
from scipy.integrate import solve_ivp
from scipy.optimize import root

from tranpy.core.errors import ConfigurationError, DataError
from tranpy.core.types import FloatArray
from tranpy.stability.transient.direct.network import kron_reduce

__all__ = [
    "ClassicalSystem",
    "PebsResult",
    "classical_cct_bisection",
    "classical_from_andes",
    "electrical_power",
    "fault_on_trajectory",
    "pebs_cct",
    "post_fault_sep",
    "potential_energy",
    "reduce_to_internal",
    "transient_energy",
]

ComplexArray = npt.NDArray[np.complex128]


@dataclass(frozen=True)
class ClassicalSystem:
    """Classical multi-machine model with machines in fixed order."""

    y_bus: ComplexArray
    gen_bus: npt.NDArray[np.int64]
    z_int: ComplexArray
    e_mag_pu: FloatArray
    theta0_rad: FloatArray
    pm_pu: FloatArray
    m: FloatArray
    d: FloatArray
    f0_hz: float = 50.0
    names: tuple[str, ...] = field(default=())

    @property
    def ws(self) -> float:
        return 2.0 * np.pi * self.f0_hz


def reduce_to_internal(sys_: ClassicalSystem, y_bus: ComplexArray | None = None) -> ComplexArray:
    """Reduce the network to machine internal nodes, dropping isolated buses."""
    y = sys_.y_bus if y_bus is None else y_bus
    n, g = y.shape[0], sys_.gen_bus.size
    full = np.zeros((n + g, n + g), dtype=np.complex128)
    full[g:, g:] = y
    yi = 1.0 / sys_.z_int
    for k, (b, yk) in enumerate(zip(sys_.gen_bus, yi, strict=True)):
        full[k, k] += yk
        full[g + b, g + b] += yk
        full[k, g + b] -= yk
        full[g + b, k] -= yk
    keep = _connected_to_machines(full, g)
    full = full[np.ix_(keep, keep)]
    return kron_reduce(full, np.arange(g))


def _connected_to_machines(full: ComplexArray, g: int) -> npt.NDArray[np.int64]:
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    adj = csr_matrix(np.abs(full) > 0)
    _, lab = connected_components(adj, directed=False)
    gen_labels = set(lab[:g].tolist())
    return np.flatnonzero(np.isin(lab, list(gen_labels)))


def electrical_power(theta: FloatArray, e_mag: FloatArray, y_red: ComplexArray) -> FloatArray:
    """Electrical power of each machine for given internal angles."""
    e = e_mag * np.exp(1j * theta)
    return np.real(e * np.conj(y_red @ e))


def _coi(theta: FloatArray, m: FloatArray) -> FloatArray:
    return cast(
        FloatArray,
        theta - (m @ theta) / m.sum()
        if theta.ndim == 1
        else theta - (theta @ m)[:, None] / m.sum(),
    )


def post_fault_sep(
    sys_: ClassicalSystem, y_post: ComplexArray, guess: FloatArray | None = None
) -> FloatArray:
    """Solve the post-fault stable equilibrium in the COI frame."""
    m, mt = sys_.m, sys_.m.sum()
    th0 = _coi(sys_.theta0_rad if guess is None else guess, m)

    def f(th: FloatArray) -> FloatArray:
        mis = sys_.pm_pu - electrical_power(th, sys_.e_mag_pu, y_post)
        r: FloatArray = mis - m / mt * mis.sum()
        r[-1] = m @ th
        return r

    sol = root(f, th0, method="hybr", options={"xtol": 1e-12})
    if not sol.success or np.max(np.abs(f(sol.x))) > 1e-8:
        raise DataError(f"post-fault equilibrium not found: {sol.message}")
    th: FloatArray = sol.x
    if np.max(np.abs(np.angle(np.exp(1j * (th - th0))))) > np.pi / 2:
        raise DataError("post-fault equilibrium more than 90 degrees from the pre-fault point")
    return th


def potential_energy(
    theta: FloatArray, theta_s: FloatArray, sys_: ClassicalSystem, y_post: ComplexArray
) -> FloatArray:
    """Potential energy of COI angles, one or many states."""
    th = np.atleast_2d(theta)
    e = sys_.e_mag_pu
    g, b = np.real(y_post), np.imag(y_post)
    p = sys_.pm_pu - e**2 * np.diag(g)
    c = np.outer(e, e) * b
    dm = np.outer(e, e) * g
    iu, ju = np.triu_indices(e.size, 1)
    out = -(th - theta_s) @ p
    ths = theta_s[iu] - theta_s[ju]
    thij = th[:, iu] - th[:, ju]
    out -= (c[iu, ju] * (np.cos(thij) - np.cos(ths))).sum(axis=1)
    num = th[:, iu] + th[:, ju] - theta_s[iu] - theta_s[ju]
    den = thij - ths
    small = np.abs(den) < 1e-9
    ratio = np.where(small, 0.0, num / np.where(small, 1.0, den))
    ray = np.where(small, num * np.cos(ths), ratio * (np.sin(thij) - np.sin(ths)))
    out += (dm[iu, ju] * ray).sum(axis=1)
    return out if np.ndim(theta) == 2 else out[0]


def transient_energy(
    theta: FloatArray,
    omega: FloatArray,
    theta_s: FloatArray,
    sys_: ClassicalSystem,
    y_post: ComplexArray,
) -> tuple[FloatArray, FloatArray]:
    """Kinetic and potential energy along a trajectory, any frame."""
    m = sys_.m
    th = _coi(np.atleast_2d(theta), m)
    w = np.atleast_2d(omega)
    w = w - (w @ m)[:, None] / m.sum()
    vke = 0.5 * sys_.ws * (w**2 @ m)
    return vke, potential_energy(th, theta_s, sys_, y_post)


def _rhs(sys_: ClassicalSystem, y_red: ComplexArray) -> Callable[[float, FloatArray], FloatArray]:
    n = sys_.m.size

    def f(_t: float, x: FloatArray) -> FloatArray:
        th, w = x[:n], x[n:]
        pe = electrical_power(th, sys_.e_mag_pu, y_red)
        return np.concatenate([sys_.ws * w, (sys_.pm_pu - pe - sys_.d * w) / sys_.m])

    return f


def fault_on_trajectory(
    sys_: ClassicalSystem, y_fault: ComplexArray, t_end_s: float, dt: float = 1e-3
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Simulate the sustained-fault classical trajectory from the pre-fault point."""
    n = sys_.m.size
    t = np.arange(0.0, t_end_s + dt / 2, dt)
    sol = solve_ivp(
        _rhs(sys_, y_fault),
        (0.0, t[-1]),
        np.concatenate([sys_.theta0_rad, np.zeros(n)]),
        t_eval=t,
        method="DOP853",
        rtol=1e-8,
        atol=1e-10,
        max_step=dt,
    )
    if not sol.success:
        raise DataError(f"fault-on integration failed: {sol.message}")
    return sol.t, sol.y[:n].T, sol.y[n:].T


@dataclass(frozen=True)
class PebsResult:
    """PEBS outcome for one fault; cct inf means always stable."""

    cct_s: float
    v_cr: float
    t_exit_s: float
    status: str
    theta_s: FloatArray


def pebs_cct(
    sys_: ClassicalSystem,
    y_fault: ComplexArray,
    y_post: ComplexArray,
    t_max_s: float = 1.0,
    t_scan_s: float = 3.0,
    dt_s: float = 1e-3,
) -> PebsResult:
    """PEBS critical clearing time of one fault."""
    if t_scan_s < t_max_s:
        raise ConfigurationError("t_scan_s must cover t_max_s")
    th_s = post_fault_sep(sys_, y_post)
    t, th, w = fault_on_trajectory(sys_, y_fault, t_scan_s, dt_s)
    vke, vpe = transient_energy(th, w, th_s, sys_, y_post)
    dv = np.diff(vpe)
    k = next((i for i in range(1, dv.size) if dv[i - 1] > 0 >= dv[i]), None)
    if k is None:
        return PebsResult(np.inf, np.nan, np.nan, "no_exit", th_s)
    v_cr = float(vpe[k])
    v = vke + vpe
    above = np.flatnonzero(v >= v_cr)
    if above.size == 0 or t[above[0]] > t_max_s:
        return PebsResult(np.inf, v_cr, float(t[k]), "above", th_s)
    i = int(above[0])
    if i == 0:
        return PebsResult(0.0, v_cr, float(t[k]), "below", th_s)
    tc = t[i - 1] + (v_cr - v[i - 1]) * (t[i] - t[i - 1]) / (v[i] - v[i - 1])
    return PebsResult(float(tc), v_cr, float(t[k]), "bracketed", th_s)


def _unstable_after_clearing(
    sys_: ClassicalSystem,
    y_fault: ComplexArray,
    y_post: ComplexArray,
    tc: float,
    t_post: float,
    dt: float,
) -> bool:
    n = sys_.m.size
    x0 = np.concatenate([sys_.theta0_rad, np.zeros(n)])

    def ev(_t: float, x: FloatArray) -> float:
        d = _coi(x[:n], sys_.m)
        return cast(float, np.pi - np.max(np.abs(d)))

    ev.terminal = True  # type: ignore[attr-defined]
    a = solve_ivp(
        _rhs(sys_, y_fault),
        (0.0, tc),
        x0,
        method="DOP853",
        rtol=1e-8,
        atol=1e-10,
        max_step=dt,
        events=ev,
    )
    if a.status == 1 or ev(tc, a.y[:, -1]) <= 0:
        return True
    b = solve_ivp(
        _rhs(sys_, y_post),
        (tc, tc + t_post),
        a.y[:, -1],
        method="DOP853",
        rtol=1e-8,
        atol=1e-10,
        max_step=dt * 10,
        events=ev,
    )
    return cast(bool, b.status == 1)


def classical_cct_bisection(
    sys_: ClassicalSystem,
    y_fault: ComplexArray,
    y_post: ComplexArray,
    lo_s: float = 0.05,
    hi_s: float = 1.0,
    width_s: float = 0.01,
    t_post_s: float = 5.0,
    dt: float = 1e-3,
) -> tuple[float, float, str]:
    """Bisect classical CCT; unstable is beyond 180 degrees from COI."""
    if _unstable_after_clearing(sys_, y_fault, y_post, lo_s, t_post_s, dt):
        return np.nan, lo_s, "below"
    if not _unstable_after_clearing(sys_, y_fault, y_post, hi_s, t_post_s, dt):
        return hi_s, np.nan, "above"
    a, b = lo_s, hi_s
    while b - a > width_s + 1e-9:
        mid = 0.5 * (a + b)
        if _unstable_after_clearing(sys_, y_fault, y_post, mid, t_post_s, dt):
            b = mid
        else:
            a = mid
    return a, b, "bracketed"


def classical_from_andes(ss: Any) -> ClassicalSystem:
    """Build the classical model of an initialised ANDES system."""
    if not getattr(getattr(ss, "TDS", None), "initialized", False):
        raise ConfigurationError("ANDES system is not initialised; run ss.TDS.init() first")
    if not (ss.PQ.config.p2z == 1 and ss.PQ.config.q2z == 1):
        raise ConfigurationError(
            "PQ loads are not constant impedance in TDS; the classical load model would differ"
        )
    from kvxopt import matrix  # type: ignore[attr-defined]

    nb = ss.Bus.n
    y = np.array(matrix(ss.build_ybus()), dtype=np.complex128).reshape(nb, nb)
    v = np.asarray(ss.Bus.v.v) * np.exp(1j * np.asarray(ss.Bus.a.v))
    pq_bus = np.asarray(ss.PQ.a.a, dtype=np.int64)
    u = np.asarray(ss.PQ.u.v)
    yl = u * (np.asarray(ss.PQ.p0.v) - 1j * np.asarray(ss.PQ.q0.v)) / np.abs(v[pq_bus]) ** 2
    np.add.at(y, (pq_bus, pq_bus), yl)
    parts: list[dict[str, Any]] = []
    for name in ("GENROU", "GENCLS"):
        mdl = getattr(ss, name, None)
        if mdl is None or mdl.n == 0:
            continue
        parts.append(
            {
                "bus": np.array([ss.Bus.idx2uid(b) for b in mdl.bus.v], dtype=np.int64),
                "pe": np.asarray(mdl.Pe.v),
                "qe": np.asarray(mdl.Qe.v),
                "tm": np.asarray(mdl.tm.v),
                "ra": np.asarray(mdl.ra.v),
                "xd1": np.asarray(mdl.xd1.v),
                "m": np.asarray(mdl.M.v),
                "d": np.asarray(mdl.D.v),
                "u": np.asarray(mdl.u.v),
                "names": [f"{name}:{i}" for i in mdl.idx.v],
            }
        )
    if not parts:
        raise DataError("no GENROU or GENCLS machines in the case")
    cat = {
        k: np.concatenate([p[k] for p in parts])
        for k in ("bus", "pe", "qe", "tm", "ra", "xd1", "m", "d", "u")
    }
    if np.any(cat["u"] != 1):
        raise DataError("offline machines in the case")
    vt = v[cat["bus"]]
    i = np.conj((cat["pe"] + 1j * cat["qe"]) / vt)
    z = cat["ra"] + 1j * cat["xd1"]
    e = vt + z * i
    return ClassicalSystem(
        y_bus=y,
        gen_bus=cat["bus"],
        z_int=z,
        e_mag_pu=np.abs(e),
        theta0_rad=np.angle(e),
        pm_pu=np.real(e * np.conj(i)),
        m=cat["m"],
        d=cat["d"],
        f0_hz=float(ss.config.freq),
        names=tuple(n for p in parts for n in p["names"]),
    )

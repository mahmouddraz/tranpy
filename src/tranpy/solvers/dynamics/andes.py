"""ANDES engine for open-source RMS fault simulation."""

from __future__ import annotations

import importlib
import importlib.util
import logging
import warnings
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, ClassVar, Literal, cast

import numpy as np
import numpy.typing as npt

from tranpy.core.errors import ConfigurationError, SimulationError
from tranpy.core.optional import require
from tranpy.datasets.vocabulary import Variable
from tranpy.grids.systems import SYSTEMS, PowerSystem, get_system
from tranpy.solvers.dynamics.engine import FaultScenario, SimulationResult

__all__ = [
    "DEFAULT_CASES",
    "MIN_FAULT_REACTANCE_PU",
    "NEWTON_MAX_ITER",
    "AndesEngine",
    "clamped_governors",
    "install_fault_restore",
    "shift_governor_limits",
]

logger = logging.getLogger(__name__)

DEFAULT_CASES: dict[str, str] = {"new_england": "ieee39/ieee39_full.xlsx", "germany": "germany"}

_CASE_FREQUENCY_HZ: dict[str, float] = {"germany": 50.0}

_MACHINES = ("GENROU", "GENCLS")

_LEGACY_NAMES = {s.legacy_name for s in SYSTEMS.values()}

MIN_PREFAULT_VOLTAGE_PU = 0.9

MIN_FAULT_REACTANCE_PU = 1e-4

NEWTON_MAX_ITER = 50

_FaultArgs = dict[str, Any]


def _load_openmp_libraries_first() -> None:
    for name in ("xgboost", "lightgbm"):
        if importlib.util.find_spec(name) is not None:
            importlib.import_module(name)


_GOVERNOR_LIMITS = {"TGOV1": ("VMAX", "VMIN"), "HYGOV": ("GMAX", "GMIN")}


def shift_governor_limits(ss: Any, pv_base: npt.ArrayLike, *, slack: bool = False) -> None:
    """Shift each governor's limits by its unit's setpoint change."""
    if slack:
        solved = np.asarray(ss.Slack.p.v, dtype=float) - np.asarray(ss.Slack.p0.v, dtype=float)
        dp = dict(zip(ss.Slack.idx.v, solved, strict=True))
    else:
        base = np.asarray(pv_base, dtype=float)
        dp = dict(zip(ss.PV.idx.v, np.asarray(ss.PV.p0.v, dtype=float) - base, strict=True))
    gen_of: dict[Any, Any] = {}
    for name in _MACHINES:
        model = getattr(ss, name)
        gen_of.update(zip(model.idx.v, model.gen.v, strict=True))
    for name, (upper, lower) in _GOVERNOR_LIMITS.items():
        gov = getattr(ss, name, None)
        if gov is None or not gov.n:
            continue
        hi, lo = gov.params[upper].v, gov.params[lower].v
        at = np.asarray(gov.At.v, dtype=float) if name == "HYGOV" else np.ones(gov.n)
        for k, syn in enumerate(gov.syn.v):
            d = dp.get(gen_of.get(syn), 0.0) / at[k]
            if d:
                hi[k] += d
                lo[k] = lo[k] + d if lo[k] < 0 else max(lo[k] + d, 0.0)


def clamped_governors(ss: Any) -> list[tuple[str, Any, str]]:
    """Return each governor variable held at a limit after init."""
    out: list[tuple[str, Any, str]] = []
    for name in _GOVERNOR_LIMITS:
        gov = getattr(ss, name, None)
        if gov is None or not gov.n:
            continue
        for item in gov.discrete.values():
            for row in item.get_limit_report():
                out.append((name, row["idx"], str(row["limit_name"])))
    return out


def _record_init_clamps(ss: Any) -> list[tuple[str, Any, str]]:
    found: list[tuple[str, Any, str]] = []
    test_init = ss.TDS.test_init

    def checked() -> bool:
        ok = bool(test_init())
        found.extend(clamped_governors(ss))
        return ok

    ss.TDS.test_init = checked
    return found


def install_fault_restore(ss: Any) -> None:
    """Replace ANDES fault callbacks so clearing restarts from pre-fault state."""
    fault = ss.Fault
    if not fault.n:
        return
    machines = [getattr(ss, name) for name in _MACHINES if getattr(ss, name).n]
    inertia = np.hstack([m.M.v for m in machines]).astype(float)
    saved: dict[str, Any] = {}

    def rotor_angles() -> npt.NDArray[np.float64]:
        return np.hstack([ss.dae.x[m.delta.a] for m in machines])

    def apply(is_time: np.ndarray) -> bool:
        action = False
        for i in range(fault.n):
            if is_time[i] and fault.u.v[i] == 1:
                fault.uf.v[i] = 1
                saved["y"] = np.array(ss.dae.y)
                saved["delta"] = rotor_angles()
                action = True
        return action

    def clear(is_time: np.ndarray) -> bool:
        action = False
        for i in range(fault.n):
            if is_time[i] and fault.u.v[i] == 1:
                fault.uf.v[i] = 0
                if "y" in saved:
                    y = saved["y"].copy()
                    advance = (rotor_angles() - saved["delta"]) @ inertia / inertia.sum()
                    y[ss.Bus.a.a] += advance
                    ss.dae.y[:] = y
                action = True
        return action

    fault.tf.callback = apply
    fault.tc.callback = clear


@dataclass
class AndesEngine:
    """Run fault scenarios with the ANDES simulator."""

    system_name: str | None = None
    case: str | Path | None = None
    simulation_time_s: float = 10.0
    step_s: float = 0.01
    name_width: int = 2
    n_jobs: int = 1
    record_buses: Literal["all", "generators"] = "all"
    shift_governor_limits: bool = True
    _lines: list[Any] = field(default_factory=list, init=False, repr=False)
    _loads: list[Any] = field(default_factory=list, init=False, repr=False)
    _frequency_hz: float | None = field(default=None, init=False, repr=False)
    _branches: list[tuple[Any, Any, Any, bool]] = field(
        default_factory=list, init=False, repr=False
    )
    _bus_ids: list[Any] = field(default_factory=list, init=False, repr=False)
    _gen_buses: set[Any] = field(default_factory=set, init=False, repr=False)
    _system: PowerSystem | None = field(default=None, init=False, repr=False)
    fault_types: ClassVar[tuple[str, ...]] = ("three_phase",)

    def __post_init__(self) -> None:
        if self.step_s <= 0 or self.simulation_time_s <= self.step_s:
            raise ConfigurationError("need 0 < step_s < simulation_time_s")
        if self.record_buses not in ("all", "generators"):
            raise ConfigurationError(f"unknown record_buses {self.record_buses!r}")
        if self.case is None:
            self._system = get_system(self.system_name or "new_england")
            if self._system.key not in DEFAULT_CASES:
                raise ConfigurationError(
                    f"no built-in ANDES case for {self._system.key!r} (the bundled WSCC 9-bus "
                    f"case has no dynamic models); built-in: {', '.join(DEFAULT_CASES)}; "
                    "or pass case=<ANDES file>"
                )
        elif self.system_name in SYSTEMS or self.system_name in _LEGACY_NAMES:
            self._system = get_system(self.system_name)
        ss = self._load(setup=True)
        self._lines = [
            i for i, trans in zip(ss.Line.idx.v, ss.Line.trans.v, strict=True) if not trans
        ]
        self._loads = list(ss.PQ.idx.v)
        fn = [f for name in _MACHINES for f in getattr(ss, name).fn.v]
        if self.case is None or not fn or len(set(fn)) > 1:
            self._frequency_hz = float(ss.config.freq)
        else:
            self._frequency_hz = float(fn[0])
        self._bus_ids = list(ss.Bus.idx.v)
        self._gen_buses = set(ss.PV.bus.v) | set(ss.Slack.bus.v)
        for name in _MACHINES:
            self._gen_buses |= set(getattr(ss, name).bus.v)
        self._branches = [
            (idx, b1, b2, bool(u))
            for idx, b1, b2, u in zip(
                ss.Line.idx.v, ss.Line.bus1.v, ss.Line.bus2.v, ss.Line.u.v, strict=True
            )
        ]
        if self._system is not None:
            self._system = replace(self._system, nominal_frequency_hz=self._frequency_hz)
        else:
            self._system = PowerSystem(
                key=self.system_name or "custom",
                name=f"custom ANDES case {Path(str(self.case)).name}",
                n_buses=len(self._bus_ids),
                n_generators=sum(getattr(ss, name).n for name in _MACHINES),
                nominal_frequency_hz=self._frequency_hz,
                legacy_name="",
            )

    @property
    def system(self) -> PowerSystem:
        """Known system, or a custom one for other case files."""
        assert self._system is not None
        return self._system

    @property
    def case_path(self) -> str:
        andes = require("andes", "andes")
        if self.case is not None:
            return str(self.case)
        if self.system.key == "germany":
            from tranpy.grids.pantagruel import germany_case_path

            return str(germany_case_path())
        return str(andes.get_case(DEFAULT_CASES[self.system.key]))

    @property
    def n_lines(self) -> int:
        return len(self._lines)

    @property
    def n_loads(self) -> int:
        return len(self._loads)

    @property
    def nominal_frequency_hz(self) -> float:
        assert self._frequency_hz is not None
        return self._frequency_hz

    @property
    def line_neighbours(self) -> tuple[tuple[int, ...], ...]:
        """Candidate lines sharing a bus with each fault-candidate line."""
        ends = {idx: {b1, b2} for idx, b1, b2, _ in self._branches}
        return tuple(
            tuple(j for j, other in enumerate(self._lines) if j != i and ends[line] & ends[other])
            for i, line in enumerate(self._lines)
        )

    def _components(self, removed: set[Any]) -> list[list[Any]]:
        parent = {b: b for b in self._bus_ids}

        def root(b: Any) -> Any:
            while parent[b] != b:
                parent[b] = parent[parent[b]]
                b = parent[b]
            return b

        for idx, b1, b2, in_service in self._branches:
            if in_service and idx not in removed:
                parent[root(b1)] = root(b2)
        groups: dict[Any, list[Any]] = {}
        for b in self._bus_ids:
            groups.setdefault(root(b), []).append(b)
        return list(groups.values())

    def _recorded(self, bus: Any) -> bool:
        return self.record_buses == "all" or bus in self._gen_buses

    def islands(self, scenario: FaultScenario) -> bool:
        """Whether opening the scenario's lines splits the network."""
        return self._separation(scenario) is not None

    def _separation(self, scenario: FaultScenario) -> tuple[float, list[Any], bool] | None:
        removed = {self._lines[scenario.fault_line]}
        t_split = scenario.fault_clear_s
        parts = self._components(removed)
        if len(parts) == 1 and scenario.trip_line is not None:
            removed.add(self._lines[scenario.trip_line])
            t_split = scenario.fault_clear_s + scenario.trip_delay_s
            parts = self._components(removed)
        if len(parts) == 1:
            return None
        main = max(parts, key=lambda part: (len(self._gen_buses & set(part)), len(part)))
        cut = [b for part in parts if part is not main for b in part]
        return t_split, cut, bool(self._gen_buses & set(cut))

    def _load(self, *, setup: bool) -> Any:
        _load_openmp_libraries_first()
        andes = require("andes", "andes")
        andes.config_logger(stream_level=logging.ERROR)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=DeprecationWarning, module=r"andes(\.|$)")
            warnings.filterwarnings("ignore", category=FutureWarning, module=r"andes(\.|$)")
            frequency = (
                _CASE_FREQUENCY_HZ.get(self.system.key)
                if self.case is None
                else getattr(self, "_frequency_hz", None)
            )
            options = [f"System.freq={frequency}"] if frequency else None
            ss = andes.load(
                self.case_path,
                setup=False,
                no_output=True,
                default_config=True,
                config_option=options,
            )
            if frequency and self.case is not None:
                rated = {f for name in _MACHINES for f in getattr(ss, name).fn.v}
                if rated and rated != {frequency}:
                    raise ConfigurationError(
                        f"case machines are rated {sorted(rated)} Hz, "
                        f"engine frequency is {frequency} Hz"
                    )
            if frequency:
                for model in ss.models.values():
                    if model.n and "fn" in model.params:
                        model.params["fn"].v[:] = [frequency] * model.n
            if setup:
                ss.setup()
            return ss

    def simulate(self, scenarios: Sequence[FaultScenario]) -> list[SimulationResult]:
        """Simulate the scenarios, in parallel if ``n_jobs > 1``."""
        bad = [s.scenario_id for s in scenarios if s.fault_type not in self.fault_types]
        if bad:
            raise ConfigurationError(
                f"ANDES models three-phase faults only; {len(bad)} scenario(s) are not "
                f"(ids {bad[:10]}); pass single_phase_share=0 to NormalOperationSampler"
            )
        if self.n_jobs <= 1 or len(scenarios) < 2:
            return [self._simulate_one(s) for s in scenarios]
        with ProcessPoolExecutor(self.n_jobs) as pool:
            return list(pool.map(self._simulate_one, scenarios, chunksize=1))

    def _simulate_one(self, scenario: FaultScenario) -> SimulationResult:
        lines = self._lines
        for index in (scenario.fault_line, scenario.trip_line):
            if index is not None and not 0 <= index < len(lines):
                raise ConfigurationError(
                    f"scenario {scenario.scenario_id}: line {index} outside the network"
                )
        if not 0 <= scenario.load_index < len(self._loads):
            raise ConfigurationError(f"scenario {scenario.scenario_id}: load outside the network")
        separation = self._separation(scenario)
        if separation is not None and separation[2]:
            logger.info(
                "scenario %d: a part with a generator is cut off; not simulated",
                scenario.scenario_id,
            )
            return SimulationResult(
                scenario=scenario,
                time_s=np.array([0.0, self.step_s]),
                values=np.zeros((2, 1)),
                channel_names=("not simulated|generator island",),
                completed=False,
            )
        ss = self._load(setup=False)
        n_case_toggles = ss.Toggle.n
        if scenario.fault_type != "three_phase":
            raise ConfigurationError(
                f"scenario {scenario.scenario_id}: ANDES models three-phase faults only"
            )
        line = lines[scenario.fault_line]
        terminals = ss.Line.bus2 if scenario.fault_position >= 0.5 else ss.Line.bus1
        bus = terminals.v[ss.Line.idx.v.index(line)]
        vn_kv = ss.Bus.Vn.v[ss.Bus.idx.v.index(bus)]
        z_base = vn_kv**2 / ss.config.mva
        ss.add(
            "Fault",
            {
                "bus": bus,
                "tf": scenario.fault_start_s,
                "tc": scenario.fault_clear_s,
                "rf": scenario.fault_resistance_ohm / z_base,
                "xf": max(scenario.fault_reactance_ohm / z_base, MIN_FAULT_REACTANCE_PU),
            },
        )
        ss.add("Toggle", {"model": "Line", "dev": line, "t": scenario.fault_clear_s})
        if scenario.trip_line is not None:
            ss.add(
                "Toggle",
                {
                    "model": "Line",
                    "dev": lines[scenario.trip_line],
                    "t": scenario.fault_clear_s + scenario.trip_delay_s,
                },
            )
        if separation is not None:
            t_split, cut, _ = separation
            for model in ("PQ", "Shunt"):
                devices = ss.models[model]
                for idx, bus in zip(devices.idx.v, devices.bus.v, strict=True):
                    if bus in cut:
                        ss.add("Toggle", {"model": model, "dev": idx, "t": t_split})
            for bus in cut:
                ss.add("Toggle", {"model": "Bus", "dev": bus, "t": t_split})
        monitored = set(ss.BusFreq.bus.v)
        for b in ss.Bus.idx.v:
            if b not in monitored and self._recorded(b):
                ss.add("BusFreq", {"bus": b, "fn": self._frequency_hz})
        ss.setup()
        for k in range(n_case_toggles):
            ss.Toggle.u.v[k] = 0
        load_pos = ss.PQ.idx.v.index(self._loads[scenario.load_index])
        pv_base = np.array(ss.PV.p0.v, dtype=float)
        if scenario.load_factors is not None:
            if len(scenario.load_factors) != len(self._loads):
                raise ConfigurationError(
                    f"scenario {scenario.scenario_id}: {len(scenario.load_factors)} load factors "
                    f"for {len(self._loads)} loads"
                )
            base_demand = float(np.sum(ss.PQ.p0.v))
            for idx, factor in zip(self._loads, scenario.load_factors, strict=True):
                k = ss.PQ.idx.v.index(idx)
                ss.PQ.p0.v[k] *= factor
                ss.PQ.q0.v[k] *= factor
            ss.PV.p0.v[:] *= float(np.sum(ss.PQ.p0.v)) / base_demand
        else:
            ss.PQ.p0.v[:] *= scenario.operating_point
            ss.PQ.q0.v[:] *= scenario.operating_point
            ss.PV.p0.v[:] *= scenario.operating_point
        ss.PQ.p0.v[load_pos] *= 1.0 + scenario.load_change_pct / 100.0
        ss.PQ.q0.v[load_pos] *= 1.0 + scenario.load_change_pct / 100.0
        if self.shift_governor_limits:
            shift_governor_limits(ss, pv_base)
        if not ss.PFlow.run() or float(np.min(ss.Bus.v.v)) < MIN_PREFAULT_VOLTAGE_PU:
            logger.info("scenario %d: infeasible pre-fault operating point", scenario.scenario_id)
            return SimulationResult(
                scenario=scenario,
                time_s=np.array([0.0, self.step_s]),
                values=np.zeros((2, 1)),
                channel_names=("not simulated|infeasible operating point",),
                completed=False,
            )
        if self.shift_governor_limits:
            shift_governor_limits(ss, pv_base, slack=True)
        ss.TDS.config.tf = self.simulation_time_s
        ss.TDS.config.tstep = self.step_s
        ss.TDS.config.no_tqdm = 1
        ss.TDS.config.criteria = 0
        ss.TDS.config.max_iter = NEWTON_MAX_ITER
        install_fault_restore(ss)
        clamped = _record_init_clamps(ss)
        ss.TDS.run()
        if clamped:
            logger.warning(
                "scenario %d: %d governor(s) clamped at a limit at initialisation: %s",
                scenario.scenario_id,
                len(clamped),
                ", ".join(f"{m} {i} {lim}" for m, i, lim in clamped[:5]),
            )
        return self._result(ss, scenario)

    def _result(self, ss: Any, scenario: FaultScenario) -> SimulationResult:
        ts = ss.dae.ts
        time = np.asarray(ts.t, dtype=np.float64)
        keep = np.isfinite(ts.y).all(axis=1) & np.isfinite(ts.x).all(axis=1)
        if keep.sum() < 2:
            raise SimulationError(f"scenario {scenario.scenario_id}: no valid simulation output")
        x, y, time = ts.x[keep], ts.y[keep], time[keep]
        f0, sb = cast(float, self._frequency_hz), float(ss.config.mva)
        bus_order = np.argsort(np.asarray(ss.Bus.idx.v, dtype=float))
        freq_by_bus = {b: i for i, b in enumerate(ss.BusFreq.bus.v)}
        v = y[:, np.asarray(ss.Bus.v.a)][:, bus_order]
        a = np.degrees(y[:, np.asarray(ss.Bus.a.a)][:, bus_order])
        f_all = y[:, np.asarray(ss.BusFreq.f.a)]
        recorded = [k for k, i in enumerate(bus_order) if self._recorded(ss.Bus.idx.v[i])]
        bus_order, v, a = bus_order[recorded], v[:, recorded], a[:, recorded]
        bus_ids = [ss.Bus.idx.v[i] for i in bus_order]
        f = f_all[:, [freq_by_bus[b] for b in bus_ids]] * f0
        machines = [getattr(ss, name) for name in _MACHINES if getattr(ss, name).n]
        delta = np.hstack([x[:, np.asarray(m.delta.a)] for m in machines])
        omega = np.hstack([x[:, np.asarray(m.omega.a)] for m in machines])
        inertia = np.concatenate([np.asarray(m.M.v, dtype=np.float64) for m in machines])
        relative = delta - (delta * inertia).sum(axis=1, keepdims=True) / inertia.sum()
        out_of_step = np.maximum.accumulate(np.abs(relative) > np.pi, axis=0).astype(np.float64)
        pe = np.hstack([y[:, np.asarray(m.Pe.a)] for m in machines]) * sb
        qe = np.hstack([y[:, np.asarray(m.Qe.a)] for m in machines]) * sb
        w = self.name_width
        names: list[str] = []
        columns: list[npt.NDArray[np.float64]] = []
        for k, b in enumerate(bus_ids):
            bus = f"Bus {int(b):0{w}d}" if str(b).isdigit() else f"Bus {k + 1:0{w}d}"
            for var, data in (
                (Variable.BUS_VOLTAGE_PU, v[:, k]),
                (Variable.BUS_ANGLE_DEG, a[:, k]),
                (Variable.BUS_FREQUENCY_HZ, f[:, k]),
            ):
                names.append(f"{bus}|{var.value}")
                columns.append(data)
        for g in range(delta.shape[1]):
            gen = f"G {g + 1:0{w}d}"
            for var, data in (
                (Variable.ROTOR_SPEED_PU, omega[:, g]),
                (Variable.ACTIVE_POWER_MW, pe[:, g]),
                (Variable.REACTIVE_POWER_MVAR, qe[:, g]),
                (Variable.OUT_OF_STEP, out_of_step[:, g]),
                (Variable.ROTOR_ANGLE_DEG, np.degrees(relative[:, g])),
                (Variable.ROTOR_FREQUENCY_DEVIATION_HZ, (omega[:, g] - 1.0) * f0),
            ):
                names.append(f"{gen}|{var.value}")
                columns.append(data)
        values = np.column_stack(columns)
        finished = time[-1] >= self.simulation_time_s - 1.5 * self.step_s
        decided = finished or bool(out_of_step.any())
        if not finished:
            logger.info(
                "scenario %d: solver stopped at %.2f s (outcome decided: %s)",
                scenario.scenario_id,
                time[-1],
                decided,
            )
        return SimulationResult(
            scenario=scenario,
            time_s=time,
            values=values,
            channel_names=tuple(names),
            completed=decided,
        )

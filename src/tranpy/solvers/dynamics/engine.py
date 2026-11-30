"""Simulation interface: fault scenarios in, trajectories out."""

from __future__ import annotations

import logging
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Protocol, cast, runtime_checkable

import numpy as np
import numpy.typing as npt

from tranpy.core.datasets import SignalDataset
from tranpy.core.errors import ConfigurationError, SimulationError
from tranpy.core.random import Seed, make_rng
from tranpy.datasets.loaders import (
    FAULT_CLEAR,
    FAULT_START,
    LabelCriterion,
    rotor_angle_separation,
    stability_labels,
    transient_stability_index,
)
from tranpy.datasets.vocabulary import LABEL_NAMES, Variable
from tranpy.grids.systems import PowerSystem

logger = logging.getLogger(__name__)

__all__ = [
    "PROTOCOL_CRITERIA",
    "FaultScenario",
    "ScenarioSampler",
    "SimulationEngine",
    "SimulationResult",
    "generate_events",
]

PROTOCOL_CRITERIA: dict[str, LabelCriterion] = {
    "baseline": "out_of_step",
    "stress_test": "angle_360",
    "normal_operation": "angle_360",
}


@dataclass(frozen=True)
class FaultScenario:
    """One line fault contingency, cleared by opening that line."""

    scenario_id: int
    fault_line: int
    fault_start_s: float
    clearing_duration_s: float
    fault_resistance_ohm: float = 0.01
    fault_reactance_ohm: float = 0.01
    load_index: int = 0
    load_change_pct: float = 0.0
    trip_line: int | None = None
    trip_delay_s: float = 0.08
    operating_point: float = 1.0
    load_factors: tuple[float, ...] | None = None
    fault_type: Literal["three_phase", "single_phase"] = "three_phase"
    fault_position: float = 0.0

    def __post_init__(self) -> None:
        problems = []
        if self.load_factors is not None and any(f <= 0 for f in self.load_factors):
            problems.append("load_factors must be > 0")
        if self.fault_type not in ("three_phase", "single_phase"):
            problems.append(f"unknown fault_type {self.fault_type!r}")
        if not 0.0 <= self.fault_position <= 1.0:
            problems.append(f"fault_position must lie in [0, 1], got {self.fault_position}")
        if self.operating_point <= 0:
            problems.append(f"operating_point must be > 0, got {self.operating_point}")
        if self.fault_line < 0:
            problems.append(f"fault_line must be >= 0, got {self.fault_line}")
        if self.fault_start_s < 0:
            problems.append(f"fault_start_s must be >= 0, got {self.fault_start_s}")
        if self.clearing_duration_s <= 0:
            problems.append(f"clearing_duration_s must be > 0, got {self.clearing_duration_s}")
        if self.fault_resistance_ohm < 0 or self.fault_reactance_ohm < 0:
            problems.append("fault impedance must be non-negative")
        if self.trip_line is not None and self.trip_line == self.fault_line:
            problems.append("trip_line must differ from fault_line")
        if problems:
            raise ConfigurationError(f"invalid scenario {self.scenario_id}:", tuple(problems))

    @property
    def fault_clear_s(self) -> float:
        return self.fault_start_s + self.clearing_duration_s


@dataclass(frozen=True)
class ScenarioSampler:
    """Random fault scenario sampler for one engine's network."""

    n_lines: int
    n_loads: int
    simulation_time_s: float = 10.0
    clearing_cycles: float = 10.0
    nominal_frequency_hz: float = 50.0
    max_load_change_pct: int = 60
    fault_start_fraction: tuple[float, float] = (0.0, 0.5)
    trip_adjacent_line: bool = False
    fault_resistance_ohm: tuple[float, float] = (0.01, 0.01)
    fault_reactance_ohm: tuple[float, float] = (0.01, 0.01)
    operating_point: tuple[float, float] = (1.0, 1.0)
    line_neighbours: tuple[tuple[int, ...], ...] | None = None

    def __post_init__(self) -> None:
        problems = []
        if self.line_neighbours is not None and len(self.line_neighbours) != self.n_lines:
            problems.append(f"line_neighbours needs one entry per line ({self.n_lines})")
        if self.n_lines < 1 + int(self.trip_adjacent_line):
            problems.append("not enough lines")
        if self.n_loads < 1:
            problems.append("at least one load is required")
        if (
            self.clearing_cycles <= 0
            or self.nominal_frequency_hz <= 0
            or self.simulation_time_s <= 0
        ):
            problems.append(
                "clearing_cycles, nominal_frequency_hz and simulation_time_s must be > 0"
            )
        lo, hi = self.fault_start_fraction
        if not 0.0 <= lo <= hi < 1.0:
            problems.append(
                "fault_start_fraction must satisfy 0 <= low <= high < 1, "
                f"got {self.fault_start_fraction}"
            )
        if not 0.0 < self.operating_point[0] <= self.operating_point[1]:
            problems.append(
                f"operating_point must satisfy 0 < low <= high, got {self.operating_point}"
            )
        for name in ("fault_resistance_ohm", "fault_reactance_ohm"):
            a, b = getattr(self, name)
            if not 0.0 <= a <= b:
                problems.append(f"{name} must satisfy 0 <= low <= high, got {(a, b)}")
        if self.max_load_change_pct < 0:
            problems.append("max_load_change_pct must be >= 0")
        if problems:
            raise ConfigurationError("invalid scenario sampler:", tuple(problems))

    def sample(self, n: int, *, seed: Seed, first_id: int = 0) -> tuple[FaultScenario, ...]:
        """Draw n reproducible scenarios for a given seed."""
        rng = make_rng(seed)
        lo, hi = self.fault_start_fraction
        lines = rng.integers(0, self.n_lines, size=n)
        starts = rng.uniform(lo, hi, size=n) * self.simulation_time_s
        loads = rng.integers(0, self.n_loads, size=n)
        changes = rng.integers(
            -self.max_load_change_pct, self.max_load_change_pct, size=n, endpoint=True
        )
        r_f = rng.uniform(*self.fault_resistance_ohm, size=n)
        x_f = rng.uniform(*self.fault_reactance_ohm, size=n)
        loading = rng.uniform(*self.operating_point, size=n)
        picks = rng.random(n) if self.line_neighbours is not None else np.zeros(n)
        duration = self.clearing_cycles / self.nominal_frequency_hz
        out = []
        for i in range(n):
            trip = None
            if self.trip_adjacent_line and self.line_neighbours is not None:
                neighbours = self.line_neighbours[int(lines[i])]
                trip = int(neighbours[int(picks[i] * len(neighbours))]) if neighbours else None
            elif self.trip_adjacent_line:
                trip = int(lines[i] + 1) if lines[i] + 1 < self.n_lines else int(lines[i] - 1)
            out.append(
                FaultScenario(
                    scenario_id=first_id + i,
                    fault_line=int(lines[i]),
                    fault_start_s=float(starts[i]),
                    clearing_duration_s=duration,
                    fault_resistance_ohm=float(r_f[i]),
                    fault_reactance_ohm=float(x_f[i]),
                    load_index=int(loads[i]),
                    load_change_pct=float(changes[i]),
                    trip_line=trip,
                    operating_point=float(loading[i]),
                )
            )
        return tuple(out)


@dataclass(frozen=True, eq=False)
class SimulationResult:
    """Trajectories of one scenario, one column per channel."""

    scenario: FaultScenario
    time_s: npt.NDArray[np.float64]
    values: npt.NDArray[np.float64]
    channel_names: tuple[str, ...]
    completed: bool = True

    def __post_init__(self) -> None:
        if self.values.shape != (self.time_s.shape[0], len(self.channel_names)):
            raise SimulationError(
                f"scenario {self.scenario.scenario_id}: values {self.values.shape} do not match "
                f"{self.time_s.shape[0]} steps x {len(self.channel_names)} channels"
            )


@runtime_checkable
class SimulationEngine(Protocol):
    """What dataset generation needs from a simulator."""

    @property
    def system(self) -> PowerSystem: ...

    @property
    def n_lines(self) -> int: ...

    @property
    def n_loads(self) -> int: ...

    @property
    def simulation_time_s(self) -> float: ...

    def simulate(self, scenarios: Sequence[FaultScenario]) -> list[SimulationResult]: ...


def _check_scenarios(
    engine: SimulationEngine, scenarios: Sequence[FaultScenario], post_fault_s: float
) -> None:
    if post_fault_s < 0:
        raise ConfigurationError(f"post_fault_s must be >= 0, got {post_fault_s}")
    end = engine.simulation_time_s
    late = [s.scenario_id for s in scenarios if s.fault_clear_s + post_fault_s >= end]
    if late:
        raise ConfigurationError(
            f"{len(late)} scenario(s) leave less than post_fault_s={post_fault_s} s after "
            f"clearing before simulation_time_s={end} s (ids {late[:10]}); lengthen the simulation"
        )
    supported = getattr(engine, "fault_types", None)
    if supported is not None:
        bad = [s.scenario_id for s in scenarios if s.fault_type not in supported]
        if bad:
            raise ConfigurationError(
                f"{type(engine).__name__} simulates {', '.join(supported)} faults only; "
                f"{len(bad)} scenario(s) are not (ids {bad[:10]}); "
                "pass single_phase_share=0 to NormalOperationSampler"
            )


def generate_events(
    engine: SimulationEngine,
    scenarios: Sequence[FaultScenario],
    *,
    name: str | None = None,
    criterion: LabelCriterion | None = None,
    protocol: str = "baseline",
    post_fault_s: float = 0.0,
) -> SignalDataset:
    """Simulate and label events; criterion defaults to the protocol's."""
    if not scenarios:
        raise ConfigurationError("no scenarios to simulate")
    if protocol not in PROTOCOL_CRITERIA:
        raise ConfigurationError(
            f"unknown protocol {protocol!r}; known: {', '.join(PROTOCOL_CRITERIA)}"
        )
    if criterion is None:
        criterion = PROTOCOL_CRITERIA[protocol]
    _check_scenarios(engine, scenarios, post_fault_s)
    results = engine.simulate(scenarios)
    if len(results) != len(scenarios):
        raise SimulationError(
            f"engine returned {len(results)} results for {len(scenarios)} scenarios"
        )
    failed_runs = [r for r in results if not r.completed]
    failed = [r.scenario.scenario_id for r in failed_runs]
    if failed:
        message = (
            f"{len(failed)} of {len(results)} simulations ({len(failed) / len(results):.1%}) "
            f"failed and are left out: {failed[:20]}"
        )
        logger.warning(message)
        warnings.warn(message, RuntimeWarning, stacklevel=2)
        results = [r for r in results if r.completed]
        scenarios = [r.scenario for r in results]
        if not results:
            reasons = sorted(
                {r.channel_names[0].partition("|")[2] or "unknown" for r in failed_runs}
            )
            raise SimulationError(f"all simulations failed: {', '.join(reasons)}")
    channels = results[0].channel_names
    if any(r.channel_names != channels for r in results):
        raise SimulationError("results have inconsistent channels")
    spec = engine.system
    dataset = SignalDataset.from_samples(
        [r.time_s for r in results],
        [r.values for r in results],
        channel_names=channels,
        labels=np.zeros(len(results), dtype=np.int64),
        label_names=LABEL_NAMES,
        name=name or f"{spec.key}_simulated",
        sample_ids=np.array([s.scenario_id for s in scenarios], dtype=np.int64),
        description=f"{spec.name}: events simulated with {type(engine).__name__}",
        metadata={
            "system": spec.key,
            "engine": type(engine).__name__,
            "nominal_frequency_hz": float(
                getattr(engine, "nominal_frequency_hz", spec.nominal_frequency_hz)
            ),
            "failed_scenarios": failed,
        },
    )
    annotated = dataset.with_annotations(
        **cast(
            dict[str, npt.ArrayLike],
            {
                FAULT_START: [s.fault_start_s for s in scenarios],
                FAULT_CLEAR: [s.fault_clear_s for s in scenarios],
                "fault_line": [s.fault_line for s in scenarios],
                "load_index": [s.load_index for s in scenarios],
                "load_change_pct": [s.load_change_pct for s in scenarios],
                "fault_resistance_ohm": [s.fault_resistance_ohm for s in scenarios],
                "fault_reactance_ohm": [s.fault_reactance_ohm for s in scenarios],
                "trip_line": [np.nan if s.trip_line is None else s.trip_line for s in scenarios],
                "operating_point": [s.operating_point for s in scenarios],
                "simulation_end_s": [float(r.time_s[-1]) for r in results],
                "fault_position": [s.fault_position for s in scenarios],
                "single_phase_fault": [float(s.fault_type == "single_phase") for s in scenarios],
                "mean_load_factor": [
                    float(np.mean(s.load_factors)) if s.load_factors else s.operating_point
                    for s in scenarios
                ],
            },
        )
    )
    extra: dict[str, npt.NDArray[np.float64]] = {}
    if annotated.channel_index("G*|" + Variable.ROTOR_ANGLE_DEG.value).size:
        separation = rotor_angle_separation(annotated)
        extra = {
            "angle_separation_deg": separation,
            "tsi": transient_stability_index(separation),
            "unstable_angle_360": stability_labels(annotated, criterion="angle_360").astype(float),
            "unstable_coi_180": stability_labels(annotated, criterion="coi_180").astype(float),
        }
    if annotated.channel_index("G*|" + Variable.OUT_OF_STEP.value).size:
        extra["unstable_out_of_step"] = stability_labels(annotated).astype(float)
    labelled = annotated.replace(
        labels=stability_labels(annotated, criterion=criterion),
        metadata={**annotated.metadata, "protocol": protocol, "label_criterion": criterion},
    )
    return labelled.with_annotations(**extra)

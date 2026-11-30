"""Test systems for which datasets are available."""

from __future__ import annotations

from dataclasses import dataclass

from tranpy.core.errors import ConfigurationError

__all__ = ["GERMANY", "IEEE_9BUS", "NEW_ENGLAND", "SYSTEMS", "PowerSystem", "get_system"]


@dataclass(frozen=True)
class PowerSystem:
    """Static description of one test system."""

    key: str
    name: str
    n_buses: int
    n_generators: int
    nominal_frequency_hz: float
    legacy_name: str


NEW_ENGLAND = PowerSystem(
    key="new_england",
    name="IEEE 39-bus New England system",
    n_buses=39,
    n_generators=10,
    nominal_frequency_hz=50.0,
    legacy_name="NewEngland",
)
IEEE_9BUS = PowerSystem(
    key="ieee_9bus",
    name="IEEE 9-bus (WSCC) system",
    n_buses=9,
    n_generators=3,
    nominal_frequency_hz=50.0,
    legacy_name="NineBusSystem",
)
GERMANY = PowerSystem(
    key="germany",
    name="German transmission grid (PanTaGruEl, 220/380 kV)",
    n_buses=553,
    n_generators=86,
    nominal_frequency_hz=50.0,
    legacy_name="Germany",
)
SYSTEMS: dict[str, PowerSystem] = {s.key: s for s in (NEW_ENGLAND, IEEE_9BUS, GERMANY)}


def get_system(system: str | PowerSystem) -> PowerSystem:
    """Look up a system by key or legacy name."""
    if isinstance(system, PowerSystem):
        return system
    for s in SYSTEMS.values():
        if system in (s.key, s.legacy_name):
            return s
    raise ConfigurationError(f"unknown system {system!r}; available: {', '.join(SYSTEMS)}")

"""Grid tables in the CIM class layout, shared by all solvers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd

__all__ = ["GridTables"]


@dataclass
class GridTables:
    """Gold tables of the grid, named after CIM classes."""

    substation: pd.DataFrame
    voltage_level: pd.DataFrame
    busbar_section: pd.DataFrame
    ac_line_segment: pd.DataFrame
    power_transformer: pd.DataFrame
    synchronous_machine: pd.DataFrame
    energy_consumer: pd.DataFrame
    external_network_injection: pd.DataFrame
    model_info: dict[str, Any] = field(default_factory=dict)

    def tables(self) -> dict[str, pd.DataFrame]:
        return {
            "cim_substation": self.substation,
            "cim_voltage_level": self.voltage_level,
            "cim_busbar_section": self.busbar_section,
            "cim_ac_line_segment": self.ac_line_segment,
            "cim_power_transformer": self.power_transformer,
            "cim_synchronous_machine": self.synchronous_machine,
            "cim_energy_consumer": self.energy_consumer,
            "cim_external_network_injection": self.external_network_injection,
        }

"""Machine learning for power-system transient stability."""

from importlib.metadata import PackageNotFoundError, version

from tranpy.datasets import (
    LABEL_NAMES,
    Stability,
    list_datasets,
    list_pretrained,
    load_events,
    load_ieee_9bus,
    load_new_england,
    load_pretrained,
    load_snapshots,
    open_event_shards,
)
from tranpy.grids.systems import IEEE_9BUS, NEW_ENGLAND, PowerSystem, get_system
from tranpy.stability.transient.learn.features import TrajectoryFeatures

try:
    __version__ = version("tranpy-ai")
except PackageNotFoundError:  # pragma: no cover - source checkout without install
    __version__ = "0+unknown"

__all__ = [
    "IEEE_9BUS",
    "LABEL_NAMES",
    "NEW_ENGLAND",
    "PowerSystem",
    "Stability",
    "TrajectoryFeatures",
    "__version__",
    "get_system",
    "list_datasets",
    "list_pretrained",
    "load_events",
    "load_ieee_9bus",
    "load_new_england",
    "load_pretrained",
    "load_snapshots",
    "open_event_shards",
]

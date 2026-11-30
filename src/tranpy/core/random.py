"""Explicit randomness: never touch NumPy's global random state."""

from __future__ import annotations

import numpy as np

__all__ = ["Seed", "make_rng", "spawn_seed"]

Seed = int | np.random.Generator

_MAX_SEED = 2**31 - 1


def make_rng(seed: Seed) -> np.random.Generator:
    """Return a generator for a seed, passing Generators through."""
    if isinstance(seed, np.random.Generator):
        return seed
    if isinstance(seed, bool) or not isinstance(seed, int | np.integer):
        raise TypeError(f"seed must be an int or numpy.random.Generator, got {type(seed).__name__}")
    return np.random.default_rng(int(seed))


def spawn_seed(seed: Seed) -> int:
    """Return an int seed: the int itself, or drawn."""
    if isinstance(seed, np.random.Generator):
        return int(seed.integers(0, _MAX_SEED))
    make_rng(seed)
    return int(seed)

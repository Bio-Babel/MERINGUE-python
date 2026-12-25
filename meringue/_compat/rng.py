"""R-compatible MT19937 and rejection-sampling helpers used by MERINGUE."""

from __future__ import annotations

import numpy as np

from .stats import _DEFAULT_RNG, r_sample as _r_sample, r_rng_state, r_set_seed

__all__ = ["set_seed", "r_runif", "r_sample", "r_permute", "r_randint"]


def set_seed(seed: int) -> None:
    """Reset R's process-wide MT19937 generator.

    Parameters
    ----------
    seed : int
        Integer seed, interpreted as in R's ``set.seed``.
    """
    r_set_seed(seed)


def r_runif(n: int = 1) -> np.ndarray:
    """Return R ``runif`` draws under the current seed."""
    return np.array([_DEFAULT_RNG.uniform() for _ in range(n)], dtype=float)


def r_sample(size: int, replace: bool = False) -> np.ndarray:
    """Return zero-based R ``sample(size)`` positions."""
    return _r_sample(size, size, replace=replace) - 1


def r_permute(size: int) -> np.ndarray:
    """Return R ``sample(size)`` without replacement."""
    return r_sample(size, replace=False)


def r_randint(n: int, size: int) -> np.ndarray:
    """Return one-based R ``sample.int(n, size, replace=TRUE)`` values."""
    return _DEFAULT_RNG.sample(n, size, replace=True)

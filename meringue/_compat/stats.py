"""Small, dependency-local shims for the base-R statistics used by MERINGUE.

The implementations intentionally follow R's defaults rather than SciPy's
convenience defaults.  In particular, ranks average ties, quantiles use type 7,
``scale`` uses the sample standard deviation, and ``bh_adjust`` can operate on
log p-values without underflow.  The narrow Mersenne-Twister helpers reproduce
R 4.4's seeded uniform stream and rejection-based ``sample`` so that mgcv's
fixed-seed knot subsample and ``max.col`` ties are reproducible.
"""

from __future__ import annotations

from typing import TypeAlias

import numpy as np
import pandas as pd
from scipy import stats

__all__ = [
    "bh_adjust",
    "norm_logsf",
    "norm_ppf",
    "norm_sf",
    "r_max_col",
    "r_pnorm_log",
    "r_quantile",
    "r_rank",
    "r_rng_state",
    "r_sample",
    "r_scale",
    "r_set_seed",
    "r_uniform",
    "r_runif",
]

ArrayLike: TypeAlias = np.ndarray | pd.Series | pd.DataFrame | list[float] | tuple[float, ...]


def _array(x: ArrayLike) -> np.ndarray:
    """Return numeric values as a floating NumPy array."""
    return np.asarray(x, dtype=float)


def _restore_like(x: ArrayLike, values: np.ndarray, *, order: str = "C") -> ArrayLike:
    """Restore pandas labels after a numerical operation."""
    values = np.asarray(values, dtype=float).reshape(np.shape(_array(x)), order=order)
    if isinstance(x, pd.Series):
        return pd.Series(values, index=x.index, name=x.name)
    if isinstance(x, pd.DataFrame):
        return pd.DataFrame(values, index=x.index, columns=x.columns)
    if isinstance(x, tuple):
        return tuple(values.tolist())
    if isinstance(x, list):
        return values.tolist()
    return values


def r_rank(
    x: ArrayLike,
    *,
    na_last: bool | str = True,
    ties_method: str = "average",
    rng: RMersenneTwister | None = None,
) -> ArrayLike:
    """Compute R ``rank`` values with R's missing-value numbering.

    Parameters
    ----------
    x
        Numeric vector or array.
    na_last
        R's logical/``"keep"`` option.  ``True`` numbers missing values after
        nonmissing values, ``False`` numbers them first, and ``"keep"``
        preserves missing ranks.
    ties_method
        One of ``"average"``, ``"first"``, ``"last"``, ``"random"``,
        ``"max"``, or ``"min"``.
    rng
        R-compatible generator required by random tie breaking.

    Returns
    -------
    ArrayLike
        Ranks with the same shape and labels as ``x``.
    """
    arr = _array(x)
    valid = ~np.isnan(arr)
    values = arr[valid]
    if ties_method == "average":
        ranks = stats.rankdata(values, method="average")
    elif ties_method in {"first", "last", "min", "max"}:
        ranks = stats.rankdata(values, method=ties_method)
    elif ties_method == "random":
        if rng is None:
            raise ValueError("random rank ties require an R-compatible rng")
        order = np.argsort(values, kind="stable")
        uniforms = np.array([rng.uniform() for _ in values])
        sorted_order = order[np.argsort(uniforms[order], kind="stable")]
        ranks = np.empty(len(values), dtype=float)
        ranks[sorted_order] = np.arange(1, len(values) + 1)
    else:
        raise ValueError(f"invalid ties_method: {ties_method!r}")
    out = np.full(arr.shape, np.nan)
    if na_last is False:
        n_missing = int((~valid).sum())
        out[valid] = ranks + n_missing
        out[~valid] = np.arange(1, n_missing + 1)
    elif na_last == "keep":
        out[valid] = ranks
    else:
        # R's default na.last=TRUE numbers missing observations after all
        # nonmissing values, in their original order (it does not return NA).
        n_valid = int(valid.sum())
        out[valid] = ranks
        out[~valid] = np.arange(n_valid + 1, n_valid + int((~valid).sum()) + 1)
    return _restore_like(x, out)


def r_quantile(
    x: ArrayLike,
    probs: ArrayLike = (0.0, 0.25, 0.5, 0.75, 1.0),
    *,
    na_rm: bool = False,
    names: bool = True,
    type_: int = 7,
) -> pd.Series | np.ndarray | float:
    """Compute R's type-7 sample quantiles without silently dropping ``NA``.

    Parameters
    ----------
    x
        Numeric input.  Data frames and matrices are flattened, as in R.
    probs
        Probabilities in ascending or arbitrary order.
    na_rm
        Whether to remove missing values.  Defaults to R's ``FALSE``.
    names
        Whether to name scalar input results by percentage.
    type_ : int
        Only R's default quantile type 7 is supported.

    Returns
    -------
    pandas.Series, numpy.ndarray, or float
        Quantiles, with R-style percentage names for scalar probabilities.
    """
    if type_ != 7:
        raise ValueError("only R quantile type 7 is supported")
    arr = _array(x)
    if arr.size == 0:
        return pd.Series(index=pd.Index(np.asarray(probs, dtype=float), name="probs"), dtype=float)
    if na_rm:
        arr = arr[~np.isnan(arr)]
    elif np.isnan(arr).any():
        raise ValueError("missing values and NaN are not allowed; R quantile has na.rm=FALSE")
    p = _array(probs)
    scalar = p.ndim == 0
    p1 = np.atleast_1d(p)
    out = np.quantile(arr, p1, method="linear")
    if names:
        labels = [f"{v * 100:g}%" for v in p1]
    else:
        labels = p1
    result = pd.Series(out, index=pd.Index(labels, name="probs"), name=None)
    return float(result.iloc[0]) if scalar else result


def r_scale(
    x: ArrayLike,
    *,
    center: bool | ArrayLike = True,
    scale: bool | ArrayLike = True,
) -> ArrayLike:
    """Apply R's default ``scale`` using sample standard deviations.

    Parameters
    ----------
    x
        Numeric vector, array, or data frame.
    center
        Center each column, or a value/vector of centers.
    scale
        Divide by the sample standard deviation, or supplied scales.

    Returns
    -------
    ArrayLike
        Scaled values with labels preserved.  Missing input or moments remain
        missing, matching R's default ``na.rm=FALSE``.
    """
    arr = _array(x)
    is_vector = arr.ndim == 1
    work = arr.reshape(-1, 1) if is_vector else arr
    center_flag = isinstance(center, (bool, np.bool_))
    scale_flag = isinstance(scale, (bool, np.bool_))
    centers = np.mean(work, axis=0) if center_flag and bool(center) else np.zeros(work.shape[1]) if center_flag else np.asarray(center, dtype=float)
    if scale_flag and bool(scale):
        scales = np.std(work, axis=0, ddof=1)
    elif scale_flag:
        scales = np.ones(work.shape[1])
    else:
        scales = np.asarray(scale, dtype=float)
    out = (work - np.broadcast_to(centers, work.shape)) / np.broadcast_to(scales, work.shape)
    if is_vector:
        out = out[:, 0]
    return _restore_like(x, out)


def norm_sf(x: ArrayLike) -> ArrayLike:
    """Return standard-normal upper-tail probabilities with labels preserved."""
    return _restore_like(x, stats.norm.sf(_array(x)))


def norm_logsf(x: ArrayLike) -> ArrayLike:
    """Return log standard-normal upper-tail probabilities."""
    return _restore_like(x, stats.norm.logsf(_array(x)))


def norm_ppf(x: ArrayLike) -> ArrayLike:
    """Return standard-normal quantiles, including infinite tails."""
    return _restore_like(x, stats.norm.ppf(_array(x)))


def r_pnorm_log(q: ArrayLike, *, lower_tail: bool = True) -> ArrayLike:
    """Evaluate R ``pnorm(..., log.p=TRUE)``."""
    if lower_tail:
        values = stats.norm.logcdf(_array(q))
    else:
        values = stats.norm.logsf(_array(q))
    return _restore_like(q, values)


def bh_adjust(p: ArrayLike, *, log: bool = False, n: int | None = None) -> ArrayLike:
    """Apply Benjamini-Hochberg adjustment, optionally in log space.

    Parameters
    ----------
    p
        P-values or log p-values.  Missing entries remain missing; infinities
        participate in the adjustment just as they do in R.
    log
        Interpret ``p`` as natural-log p-values.
    n
        Original p-vector length used as the BH multiplier.  Defaults to the
        number of nonmissing values, while missing entries are still excluded
        from ordering and cumulative calculations.

    Returns
    -------
    ArrayLike
        Adjusted values with the original shape and labels.
    """
    arr = _array(p)
    flat = arr.ravel(order="F")
    valid = ~np.isnan(flat)
    out = flat.copy()
    selected = flat[valid]
    multiplier_n = len(selected) if n is None else int(n)
    if multiplier_n < len(selected):
        raise ValueError("n must be at least the number of nonmissing p-values")
    if len(selected):
        order = np.argsort(selected, kind="stable")
        sorted_p = selected[order]
        multipliers = multiplier_n / np.arange(1, len(selected) + 1, dtype=float)
        adjusted_sorted = sorted_p + np.log(multipliers) if log else sorted_p * multipliers
        adjusted_sorted = np.minimum.accumulate(adjusted_sorted[::-1])[::-1]
        restored = np.empty(len(selected), dtype=float)
        restored[order] = adjusted_sorted
        out[valid] = restored
    return _restore_like(p, out.reshape(arr.shape, order="F"), order="F")


class RMersenneTwister:
    """R 4.4's Mersenne-Twister stream and uniform rejection sampler.

    R seeds its MT state with a legacy LCG rather than the reference MT
    initialization.  This small implementation follows R's state layout,
    tempering, 32-bit uniform output, and ``sample.kind="Rejection"``.
    """

    def __init__(self, seed: int = 1) -> None:
        self.set_seed(seed)

    def set_seed(self, seed: int) -> None:
        """Set the R-compatible state from an integer seed."""
        seed = int(seed) & 0xFFFFFFFF
        if seed > 0x7FFFFFFF:
            seed -= 0x100000000
        for _ in range(50):
            seed = (69069 * seed + 1) & 0xFFFFFFFF
        self._state = np.empty(624, dtype=np.uint32)
        for i in range(625):
            seed = (69069 * seed + 1) & 0xFFFFFFFF
            if i:
                self._state[i - 1] = seed
        self._index = 624

    def _next_u32(self) -> int:
        """Return the next tempered MT word."""
        if self._index >= 624:
            mt = self._state
            for k in range(624):
                y = (int(mt[k]) & 0x80000000) | (int(mt[(k + 1) % 624]) & 0x7FFFFFFF)
                mt[k] = (int(mt[(k + 397) % 624]) ^ (y >> 1) ^ (0x9908B0DF if y & 1 else 0)) & 0xFFFFFFFF
            self._index = 0
        y = int(self._state[self._index])
        self._index += 1
        y ^= y >> 11
        y ^= (y << 7) & 0x9D2C5680
        y ^= (y << 15) & 0xEFC60000
        y ^= y >> 18
        return y & 0xFFFFFFFF

    def uniform(self) -> float:
        """Draw one R ``runif`` value."""
        return self._next_u32() * (1.0 / 4294967296.0)

    def _uniform_index(self, n: int) -> int:
        """Draw R's rejection-sampled zero-based uniform index."""
        bits = int(np.ceil(np.log2(n)))
        mask = (1 << bits) - 1
        while True:
            value = 0
            for chunk in range(0, bits + 1, 16):
                word = int(np.floor(self.uniform() * 65536.0))
                value = (value << 16) | word
            value &= mask
            if value < n:
                return value

    def sample(self, n: int, size: int | None = None, *, replace: bool = False) -> np.ndarray:
        """Reproduce R ``sample.int`` for the uniform rejection sampler."""
        if size is None:
            size = n
        if n < 0 or size < 0 or (not replace and size > n):
            raise ValueError("invalid sample size")
        if replace or size < 2:
            return np.array([self._uniform_index(n) + 1 for _ in range(size)], dtype=int)
        pool = np.arange(n, dtype=int)
        out = np.empty(size, dtype=int)
        remaining = n
        for i in range(size):
            j = self._uniform_index(remaining)
            out[i] = pool[j] + 1
            pool[j] = pool[remaining - 1]
            remaining -= 1
        return out


_DEFAULT_RNG = RMersenneTwister(1)


def r_set_seed(seed: int) -> None:
    """Reset the module-local R RNG used by parity-sensitive helpers."""
    _DEFAULT_RNG.set_seed(seed)


def r_rng_state() -> tuple[np.ndarray, int]:
    """Copy the module-local R RNG state for save/restore."""
    return _DEFAULT_RNG._state.copy(), _DEFAULT_RNG._index


def r_sample(n: int, size: int | None = None, *, replace: bool = False) -> np.ndarray:
    """Draw a sample from the module-local R-compatible generator."""
    return _DEFAULT_RNG.sample(n, size, replace=replace)


def r_uniform() -> float:
    """Draw one value from the module-local R-compatible generator."""
    return _DEFAULT_RNG.uniform()


def r_runif(n: int = 1) -> np.ndarray:
    """Return R ``runif(n)`` under the current module-local seed."""
    if n < 0:
        raise ValueError("invalid number of uniform draws")
    return np.array([_DEFAULT_RNG.uniform() for _ in range(n)], dtype=float)


def r_max_col(matrix: ArrayLike, *, ties_method: str = "random") -> np.ndarray:
    """Repduce R ``max.col`` including its tolerance and reservoir ties.

    Parameters
    ----------
    matrix
        Numeric matrix whose row maxima are required.
    ties_method
        ``"random"`` (R's default), ``"first"``, or ``"last"``.

    Returns
    -------
    numpy.ndarray
        Zero-based selected columns; rows containing missing values yield -1.
    """
    arr = _array(matrix)
    if arr.ndim != 2:
        raise ValueError("max.col expects a matrix")
    if ties_method not in {"random", "first", "last"}:
        raise ValueError("invalid ties.method")
    out = np.full(arr.shape[0], -1, dtype=int)
    for r, row in enumerate(arr):
        if np.isnan(row).any():
            continue
        finite = row[np.isfinite(row)]
        large = float(np.max(np.abs(finite))) if finite.size else 0.0
        tolerance = 1e-5 * large
        m = 0
        current = row[0]
        n_ties = 1
        for c in range(1, arr.shape[1]):
            value = row[c]
            if ties_method == "random":
                if value > current + tolerance:
                    current, m, n_ties = value, c, 1
                elif value >= current - tolerance:
                    n_ties += 1
                    if n_ties * _DEFAULT_RNG.uniform() < 1.0:
                        m = c
            elif ties_method == "first":
                if current < value:
                    current, m = value, c
            elif current <= value:
                current, m = value, c
        out[r] = m
    return out

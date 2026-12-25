"""Spatial autocorrelation and cross-correlation statistics (R source: correlationStatistics.R)."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy.special import ndtr

from ._compat.matrix import align_to_weight_names, as_dense, as_frame, check_square, unitize
from ._compat.rng import r_permute, r_sample, set_seed
from ._compat.stats import bh_adjust
from ._kernels import get_spatial_patterns_c, moran_test_c, spatial_cross_cor_matrix_c
from ._types import Alternative, MatrixLike, VectorLike

__all__ = [
    "get_pv", "moran_test", "moran_permutation_test", "spatial_cross_cor_matrix",
    "spatial_cross_cor", "inter_cell_type_spatial_cross_cor", "lisa_test",
    "signed_lisa", "spatial_cross_cor_test", "spatial_cross_cor_tor_test",
    "moran_test_deprecated", "moran_simple",
]


def _normal_cdf(obs: np.ndarray | float, mean: np.ndarray | float, sd: np.ndarray | float) -> np.ndarray:
    """Evaluate R pnorm, including its zero- and negative-SD behavior."""
    obs, mean, sd = np.broadcast_arrays(np.asarray(obs, float), np.asarray(mean, float), np.asarray(sd, float))
    with np.errstate(all="ignore"):
        result = ndtr((obs - mean) / sd)
    result = np.where(sd < 0, np.nan, result)
    zero = sd == 0
    result = np.where(zero & (obs < mean), 0.0, result)
    result = np.where(zero & (obs == mean), 1.0, result)
    result = np.where(zero & (obs > mean), 1.0, result)
    result = np.where(np.isnan(sd), np.nan, result)
    return result


_ALTERNATIVES = ("two.sided", "less", "greater")


def _validate_alternative(alternative: str | None) -> str:
    """Apply R ``match.arg`` exact/unique-prefix matching."""
    if alternative is None:
        return _ALTERNATIVES[0]
    if not isinstance(alternative, str):
        raise ValueError("'arg' must be one of 'two.sided', 'less', 'greater'")
    if alternative in _ALTERNATIVES:
        return alternative
    matches = [choice for choice in _ALTERNATIVES if choice.startswith(alternative)]
    if len(matches) == 1:
        return matches[0]
    raise ValueError("'arg' must be one of 'two.sided', 'less', 'greater'")


def _validate_ncores(ncores: object) -> int:
    """Coerce like R ``as.integer`` and enforce ``mclapply``'s minimum."""
    message = "'mc.cores' must be >= 1"
    try:
        if isinstance(ncores, str):
            # R's as.integer("2.5") is NA (unlike as.integer(2.5)).
            text = ncores.strip()
            if not text or any(char not in "+-0123456789" for char in text):
                raise ValueError(message)
            value = int(text)
        else:
            value = int(ncores)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(message) from error
    if value < -(2**31) or value > 2**31 - 1 or value < 1:
        raise ValueError(message)
    return value


def _draw_r_hist(values: np.ndarray, **options: object) -> None:
    """Draw the supported R ``hist`` arguments through Matplotlib."""
    import matplotlib.pyplot as plt

    options = dict(options)
    breaks = options.pop("breaks", None)
    sub = options.pop("sub", None)
    main = options.pop("main", None)
    xlab = options.pop("xlab", None)
    ylab = options.pop("ylab", None)
    xlim = options.pop("xlim", None)
    ylim = options.pop("ylim", None)
    axes = options.pop("axes", True)
    labels = options.pop("labels", False)
    do_plot = options.pop("plot", True)
    options.pop("warn.unused", None)
    freq = options.pop("freq", None)
    probability = options.pop("probability", None)
    nclass = options.pop("nclass", None)

    hist_kwargs: dict[str, object] = {}
    aliases = {"col": "color", "border": "edgecolor", "lwd": "linewidth", "lty": "linestyle"}
    matplotlib_keys = {
        "color", "edgecolor", "linewidth", "linestyle", "alpha", "label",
        "histtype", "align", "orientation", "rwidth", "log", "stacked",
        "cumulative", "bottom", "range", "antialiased",
    }
    for key in list(options):
        if key in aliases:
            hist_kwargs[aliases[key]] = options.pop(key)
        elif key in matplotlib_keys:
            hist_kwargs[key] = options.pop(key)

    if freq is not None and probability is not None and bool(probability) == bool(freq):
        raise ValueError("'probability' is an alias for '!freq', however they differ.")
    if freq is not None:
        hist_kwargs["density"] = not bool(freq)
    elif probability is not None:
        hist_kwargs["density"] = bool(probability)

    if breaks is None:
        breaks = nclass
    if breaks is not None:
        if isinstance(breaks, str):
            algorithms = {"sturges": "sturges", "fd": "fd", "freedman-diaconis": "fd", "scott": "scott"}
            key = breaks.lower()
            if key not in algorithms:
                raise ValueError("unknown histogram breaks algorithm")
            hist_kwargs["bins"] = algorithms[key]
        else:
            break_array = np.asarray(breaks, dtype=float)
            if break_array.size == 1:
                number = float(break_array)
                if not np.isfinite(number) or number < 1:
                    raise ValueError("invalid number of 'breaks'")
                hist_kwargs["bins"] = min(int(number), 1_000_000)
            else:
                hist_kwargs["bins"] = break_array

    # These R histogram controls either have no direct Matplotlib analogue
    # or are represented by the explicit mappings above.  Consume them so
    # they are never forwarded as unsupported ``Axes.hist`` keywords.
    for key in (
        "include.lowest", "right", "fuzz", "density", "angle", "add",
    ):
        options.pop(key, None)
    # R's hist.default consumes unrecognized ... arguments without using them.
    # The adapter likewise ignores unsupported presentation-only options.
    options.clear()

    if do_plot:
        hist_result = plt.hist(values, **hist_kwargs)
        if labels:
            counts, _, patches = hist_result
            for count, patch in zip(counts, patches):
                plt.text(
                    patch.get_x() + patch.get_width() / 2,
                    patch.get_height(),
                    str(int(count)),
                    ha="center",
                    va="bottom",
                )
    if main is not None:
        plt.title(main)
    if sub is not None:
        plt.suptitle(sub)
    if xlab is not None:
        plt.xlabel(xlab)
    if ylab is not None:
        plt.ylabel(ylab)
    if xlim is not None:
        plt.xlim(xlim)
    if ylim is not None:
        plt.ylim(ylim)
    if not axes:
        plt.axis("off")


def get_pv(obs: float | np.ndarray | pd.Series, ei: float | np.ndarray | pd.Series, sdi: float | np.ndarray | pd.Series, alternative: Alternative) -> float | np.ndarray | pd.Series:
    """Compute normal-tail p-values with R's two-sided branch.

    Parameters
    ----------
    obs : float | np.ndarray | pd.Series
        Observed statistic.
    ei : float | np.ndarray | pd.Series
        Expected value.
    sdi : float | np.ndarray | pd.Series
        Standard deviation.
    alternative : {'two.sided', 'less', 'greater'}
        Alternative hypothesis.

    Returns
    -------
    float | np.ndarray | pd.Series
        P-value(s), retaining Series names for vector input.
    """
    alternative = _validate_alternative(alternative)
    series = obs if isinstance(obs, pd.Series) else None
    values = obs.to_numpy() if series is not None else obs
    if alternative == "two.sided":
        # R evaluates the recycled logical condition inside ``if`` before
        # selecting a tail.  A scalar observation recycled against a vector
        # expectation therefore errors just like any other vector condition.
        left = np.asarray(values) <= np.asarray(ei)
        if left.size == 0:
            raise ValueError("argument is of length zero")
        if left.size > 1:
            raise ValueError("the condition has length > 1")
        left_value = left.item()
        if pd.isna(left_value) or pd.isna(np.asarray(values).item()) or pd.isna(np.asarray(ei).item()):
            raise ValueError("missing value where TRUE/FALSE needed")
    cdf = _normal_cdf(values, ei, sdi)
    if alternative == "less":
        result = cdf
    elif alternative == "greater":
        result = 1 - cdf
    else:
        result = np.where(left, 2 * cdf, 2 * (1 - cdf))
    if series is not None:
        return pd.Series(result, index=series.index)
    array = np.asarray(result)
    return float(array) if array.ndim == 0 else result


def moran_test(x: VectorLike, weight: pd.DataFrame, alternative: Alternative = "greater") -> pd.Series:
    """Compute Moran's I using the native kernel and R wrapper semantics.

    Parameters
    ----------
    x : pd.Series | np.ndarray
        Named feature values.
    weight : pd.DataFrame
        Named square adjacency matrix.
    alternative : {'two.sided', 'less', 'greater'}
        Alternative hypothesis.

    Returns
    -------
    pd.Series
        ``observed``, ``expected``, ``sd``, and ``p.value``.
    """
    weight = as_frame(weight)
    check_square(weight)
    if len(x) != weight.shape[0]:
        raise ValueError("'weight' must have as many rows as observations in 'x'")
    values = align_to_weight_names(x, weight)
    result = moran_test_c(values, weight)
    output = pd.Series([*result, get_pv(result[0], result[1], result[2], alternative)], index=["observed", "expected", "sd", "p.value"])
    return output


def moran_test_deprecated(x: VectorLike, weight: pd.DataFrame, alternative: Alternative = "greater") -> pd.Series:
    """Pure-R Moran oracle corresponding to ``moranTest_DEPRECATED``.

    Parameters
    ----------
    x, weight : pd.Series | np.ndarray, pd.DataFrame
        Feature vector and named square adjacency.
    alternative : {'two.sided', 'less', 'greater'}
        Alternative hypothesis.

    Returns
    -------
    pd.Series
        Four Moran statistic components.
    """
    weight = as_frame(weight)
    check_square(weight)
    n = len(x)
    if weight.shape[0] != n:
        raise ValueError("'weight' must have as many rows as observations in 'x'")
    values = align_to_weight_names(x, weight)
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        ei = float(np.divide(-1.0, n - 1))
        w = unitize(weight)
        total = w.sum()
        z = values - np.mean(values)
        variance = np.sum(z**2)
        observed = (n / total) * np.sum(w * z[:, None] * z[None, :]) / variance
        s1 = 0.5 * np.sum((w + w.T) ** 2)
        s2 = np.sum((w.sum(axis=1) + w.sum(axis=0)) ** 2)
        s3 = (np.sum(z**4) / n) / (variance / n) ** 2
        s4 = (n**2 - 3 * n + 3) * s1 - n * s2 + 3 * total**2
        s5 = (n**2 - n) * s1 - 2 * n * s2 + 6 * total**2
        ei2 = (n * s4 - s3 * s5) / ((n - 1) * (n - 2) * (n - 3) * total**2)
        sd = np.sqrt(ei2 - ei**2)
    return pd.Series([observed, ei, sd, get_pv(observed, ei, sd, alternative)], index=["observed", "expected", "sd", "p.value"])


def moran_simple(x: VectorLike, weight: pd.DataFrame) -> float:
    """Compute R's permutation-test Moran statistic without a p-value.

    Parameters
    ----------
    x : pd.Series | np.ndarray
        Feature vector.
    weight : pd.DataFrame
        Named square adjacency.

    Returns
    -------
    float
        Moran's I, or NaN for degenerate inputs.
    """
    weight = as_frame(weight)
    check_square(weight)
    n = len(x)
    if weight.shape[0] != n:
        raise ValueError("'weight' must have as many rows as observations in 'x'")
    values = align_to_weight_names(x, weight)
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        w = unitize(weight)
        z = values - np.mean(values)
        return float((n / w.sum()) * np.sum(w * z[:, None] * z[None, :]) / np.sum(z**2))


def moran_permutation_test(z: VectorLike, w: pd.DataFrame, alternative: Alternative = "greater", n: int = 10000, seed: int = 0, ncores: int = 1, plot: bool = False, **plot_kwargs: object) -> pd.Series:
    """Test Moran's I against R-seeded replacement permutations.

    Parameters
    ----------
    z : pd.Series | np.ndarray
        Feature vector.
    w : pd.DataFrame
        Named square adjacency.
    alternative : {'two.sided', 'less', 'greater'}
        Alternative hypothesis.
    n : int
        Number of permutations.
    seed : int
        R-compatible seed.
    ncores : int
        Retained for API parity; sequential execution preserves the exact stream.
    plot : bool
        Whether to draw the null histogram.
    **plot_kwargs : object
        Additional histogram options.

    Returns
    -------
    pd.Series
        Observed statistic, null moments, p-value, and requested ``N``.
    """
    alternative = _validate_alternative(alternative)
    if n < 0:
        raise ValueError("invalid 'N'")
    _validate_ncores(ncores)
    set_seed(seed)
    stat = moran_simple(z, w)
    source = np.asarray(z, dtype=float)
    # R re-attaches names(z) after every sample(z, replace=TRUE).  Keeping
    # those names is essential: moranSimple indexes x by rownames(w).
    names = z.index if isinstance(z, pd.Series) else None
    if names is None:
        raise ValueError("Names in feature vector and adjacency weight matrix do not agree.")
    sim = np.array(
        [
            moran_simple(pd.Series(source[r_sample(len(z), replace=True)], index=names), w)
            for _ in range(n)
        ],
        dtype=float,
    )
    sim[np.isnan(sim)] = np.nan
    sim = sim[~np.isnan(sim)]
    all_values = np.r_[stat, sim]
    if np.isnan(all_values).any():
        pvalue = float("nan")
    elif alternative == "greater":
        pvalue = np.mean(all_values >= stat)
    elif alternative == "less":
        pvalue = np.mean(all_values <= stat)
    else:
        pvalue = np.mean(np.abs(all_values) >= abs(stat))
    if plot:
        import matplotlib.pyplot as plt
        hist_options = {
            "sub": f"p = {round(float(pvalue), 4)}",
            "xlim": (np.nanmin(all_values), np.nanmax(all_values)),
            **plot_kwargs,
        }
        _draw_r_hist(sim, **hist_options)
        plt.axvline(stat, color="red", linestyle=":", linewidth=2)
    expected = float(np.mean(sim)) if sim.size else float("nan")
    sd = float(np.std(sim, ddof=1)) if sim.size > 1 else float("nan")
    return pd.Series([stat, expected, sd, pvalue, n], index=["observed", "expected", "sd", "p.value", "N"])


def spatial_cross_cor_matrix(mat: MatrixLike, weight: pd.DataFrame) -> pd.DataFrame:
    """Compute the native genes-by-genes spatial cross-correlation matrix.

    Parameters
    ----------
    mat : pd.DataFrame | np.ndarray
        Genes × cells matrix with cell column names.
    weight : pd.DataFrame
        Named square cells × cells weights.

    Returns
    -------
    pd.DataFrame
        Genes × genes matrix with gene names on both axes.
    """
    weight = as_frame(weight)
    check_square(weight)
    frame = as_frame(mat)
    if frame.shape[1] != weight.shape[0]:
        raise ValueError("'weight' must have as many rows as observations in 'x'")
    if weight.shape[0] == 0:
        result = spatial_cross_cor_matrix_c(frame, weight)
        return pd.DataFrame(result, index=frame.index, columns=frame.index)
    if isinstance(frame.columns, pd.RangeIndex) or not weight.index.isin(frame.columns).all():
        raise ValueError("Names in feature vector and adjacency weight matrix do not agree.")
    frame = as_dense(frame.loc[:, weight.index])
    result = spatial_cross_cor_matrix_c(frame, weight)
    if weight.shape[0] == 1:
        # Live R drops dimnames in this degenerate native-result path.
        return pd.DataFrame(result)
    return pd.DataFrame(result, index=frame.index, columns=frame.index)


def _scc_formula(xv: np.ndarray, yv: np.ndarray, weight: pd.DataFrame) -> np.ndarray:
    """Evaluate R's positional SCC formula without name realignment."""
    n = len(xv)
    with np.errstate(all="ignore"):
        w = unitize(weight)
        dx = xv - np.nanmean(xv)
        dy = yv - np.nanmean(yv)
        cv1 = dx[:, None] * dy[None, :]
        cv2 = dy[:, None] * dx[None, :]
        cv1[np.isnan(cv1)] = 0
        cv2[np.isnan(cv2)] = 0
        cv = np.nansum(w * (cv1 + cv2))
        v = np.sqrt(np.nansum(dx**2) * np.nansum(dy**2))
        result = (n / w.sum()) * (cv / v) / 2.0
    return np.asarray(result)


def _scc_positional(x: pd.Series | np.ndarray, y: pd.Series | np.ndarray, weight: pd.DataFrame) -> float:
    """Validate dimensions and evaluate SCC in the vectors' current order."""
    if len(x) != len(y):
        raise ValueError("'x', and 'y' must be equal in length")
    check_square(weight)
    n = len(x)
    if weight.shape[0] != n:
        raise ValueError("'weight' must have as many rows as observations in 'x' and 'y'")
    return float(_scc_formula(np.asarray(x, dtype=float), np.asarray(y, dtype=float), weight))


def _scc_arrays(x: pd.Series | np.ndarray, y: pd.Series | np.ndarray, weight: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if len(x) != len(y):
        raise ValueError("'x', and 'y' must be equal in length")
    check_square(weight)
    n = len(x)
    if weight.shape[0] != n:
        raise ValueError("'weight' must have as many rows as observations in 'x' and 'y'")
    xv = align_to_weight_names(x, weight)
    # Unlike x, R does not validate y's names before character indexing.
    yv = align_to_weight_names(y, weight, strict=False)
    return xv, yv, _scc_formula(xv, yv, weight)


def spatial_cross_cor(x: VectorLike, y: VectorLike, weight: pd.DataFrame) -> float:
    """Compute scalar SCC with R's public ``na.rm=TRUE`` algorithm.

    Parameters
    ----------
    x, y : pd.Series | np.ndarray
        Equal-length named vectors.
    weight : pd.DataFrame
        Named square adjacency.

    Returns
    -------
    float
        Scalar SCC.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return float(_scc_arrays(x, y, as_frame(weight))[2])


def _mask_by_group(values: pd.Series, groups: pd.Series | list[str] | np.ndarray) -> pd.Series:
    """Apply R's ``x[group] <- NA`` positional or name-based assignment."""
    result = values.copy()
    group_values = groups.to_numpy() if isinstance(groups, pd.Series) else np.asarray(groups)
    group_values = np.atleast_1d(group_values)
    if group_values.size == 0:
        return result
    kind = pd.api.types.infer_dtype(group_values, skipna=True)
    if kind in {"integer", "floating", "mixed-integer-float", "decimal"}:
        indices = [int(value) for value in group_values if not pd.isna(value)]
        if any(index < 0 for index in indices) and any(index > 0 for index in indices):
            raise ValueError("only 0's may be mixed with negative subscripts")
        if any(index < 0 for index in indices):
            excluded = {-index - 1 for index in indices if -index <= len(result)}
            mask = np.ones(len(result), dtype=bool)
            if excluded:
                mask[list(excluded)] = False
            result.iloc[mask] = np.nan
            return result
        for index in indices:
            if index == 0:
                continue
            if index > len(result):
                if isinstance(result.index, pd.RangeIndex):
                    result = result.reindex(range(index))
                else:
                    result = result.reindex([*result.index, *([""] * (index - len(result)))])
            result.iloc[index - 1] = np.nan
        return result
    if kind == "boolean":
        flags = [False if pd.isna(value) else bool(value) for value in group_values]
        mask = np.resize(np.asarray(flags, dtype=bool), len(result))[: len(result)]
        result.iloc[mask] = np.nan
        return result

    # Character subscripts use names, not the index class.  Duplicate names
    # are assigned at their first occurrence, as in R's ``[<-``.
    for name in group_values:
        if pd.isna(name):
            continue
        positions = np.flatnonzero(result.index == name)
        if positions.size:
            result.iloc[positions[0]] = np.nan
        else:
            # R appends unmatched character names during subassignment.
            result.loc[name] = np.nan
    return result


def inter_cell_type_spatial_cross_cor(gexp_a: VectorLike, gexp_b: VectorLike, group_a: pd.Series | list[str] | np.ndarray, group_b: pd.Series | list[str] | np.ndarray, weight: pd.DataFrame) -> float:
    """Compute SCC after masking nonparticipating cell types with missing values.

    Parameters
    ----------
    gexp_a, gexp_b : pd.Series | np.ndarray
        Expression vectors for genes A and B.
    group_a, group_b : pd.Series | list[str] | np.ndarray
        Cell identifiers in the two groups.
    weight : pd.DataFrame
        Named square adjacency.

    Returns
    -------
    float
        Inter-cell-type SCC using scalar ``na.rm=TRUE`` semantics.
    """
    x = gexp_a.copy() if isinstance(gexp_a, pd.Series) else pd.Series(gexp_a)
    y = gexp_b.copy() if isinstance(gexp_b, pd.Series) else pd.Series(gexp_b)
    x = _mask_by_group(x, group_b)
    y = _mask_by_group(y, group_a)
    # This R function never reorders by weight names: its outer products use
    # the masked vectors in their original positional order.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return _scc_positional(x, y, as_frame(weight))


def lisa_test(x: VectorLike, weight: pd.DataFrame, alternative: Alternative = "greater") -> pd.DataFrame:
    """Compute one local Moran statistic per cell.

    Parameters
    ----------
    x : pd.Series | np.ndarray
        Named feature values.
    weight : pd.DataFrame
        Named square adjacency.
    alternative : {'two.sided', 'less', 'greater'}
        Alternative hypothesis.

    Returns
    -------
    pd.DataFrame
        ``observed``, ``expected``, ``sd``, and ``p.value`` in weight order.

    Notes
    -----
    A cell without neighbors has ``observed``, ``expected``, and ``sd`` equal
    to zero.  As in R MERINGUE, its p-value is then 0 for ``alternative =
    'greater'``, so it is counted as significant although it has no local
    pattern.  Use ``weight.sum(axis=1) > 0`` to exclude such cells when
    counting hotspots.
    """
    weight = as_frame(weight)
    check_square(weight)
    n = len(x)
    if weight.shape[0] != n:
        raise ValueError("'weight' must have as many rows as observations in 'x'")
    values = align_to_weight_names(x, weight)
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        w = unitize(weight)
        z = values - np.nanmean(values)
        s2 = np.nansum(z**2) / n
        wi = w.sum(axis=1)
        observed = (z / s2) * (w @ z)
        expected = -wi / (n - 1)
        b2 = (np.nansum(z**4) / n) / s2**2
        wi2 = np.sum(w**2, axis=1)
        a = (n - b2) / (n - 1)
        b = (2 * b2 - n) / ((n - 1) * (n - 2))
        sd = np.sqrt(a * wi2 + b * (wi**2 - wi2) - expected**2)
    pvalue = get_pv(observed, expected, sd, alternative)
    return pd.DataFrame({"observed": observed, "expected": expected, "sd": sd, "p.value": pvalue}, index=weight.index)


def signed_lisa(x: VectorLike, weight: pd.DataFrame, alternative: Alternative = "greater") -> pd.Series:
    """Multiply local Moran statistics by the sign of centered expression.

    Parameters
    ----------
    x : pd.Series | np.ndarray
        Named feature values.
    weight : pd.DataFrame
        Named square adjacency.
    alternative : {'two.sided', 'less', 'greater'}
        Alternative hypothesis for LISA p-values.

    Returns
    -------
    pd.Series
        Signed LISA values in weight order.
    """
    lisa = lisa_test(x, weight, alternative)
    values = align_to_weight_names(x, as_frame(weight))
    with np.errstate(all="ignore"):
        if np.isnan(values).any():
            scale = np.full(values.shape, np.nan, dtype=float)
        else:
            scale = (values - np.mean(values)) / np.std(values, ddof=1)
        return pd.Series(np.sign(scale) * lisa["observed"].to_numpy(), index=as_frame(weight).index)


def spatial_cross_cor_test(x: VectorLike, y: VectorLike, w: pd.DataFrame, n: int = 1000, ncores: int = 1, plot: bool = False, **plot_kwargs: object) -> float:
    """Test SCC with R-seeded random-label permutations.

    Parameters
    ----------
    x, y : pd.Series | np.ndarray
        Named expression vectors.
    w : pd.DataFrame
        Named square adjacency.
    n : int
        Number of permutations.
    ncores : int
        Retained for parity; per-iteration seeds are core-independent.
    plot : bool
        Whether to draw the null histogram.
    **plot_kwargs : object
        Histogram options.

    Returns
    -------
    float
        Two-sided permutation p-value.
    """
    if n < 0:
        raise ValueError("invalid 'n'")
    _validate_ncores(ncores)
    observed = spatial_cross_cor(x, y, w)
    source = np.asarray(x, dtype=float)
    names = x.index if isinstance(x, pd.Series) else None
    if names is None:
        raise ValueError("Names in feature vector and adjacency weight matrix do not agree.")
    background = []
    for i in range(1, n + 1):
        set_seed(i)
        # R's sample(x) permutes values, then names(xbg) is reset to names(x).
        xbg = pd.Series(source[r_permute(len(x))], index=names)
        background.append(spatial_cross_cor(xbg, y, w))
    values = np.r_[background, observed]
    if plot:
        if "breaks" in plot_kwargs:
            raise TypeError('hist() got multiple values for argument "breaks"')
        import matplotlib.pyplot as plt
        _draw_r_hist(values, **{"breaks": n / 10, **plot_kwargs})
        plt.axvline(observed, color="red")
    if np.isnan(values).any():
        return float("nan")
    return float(np.sum(np.abs(values) >= abs(observed)) / (n + 1))


def spatial_cross_cor_tor_test(x: VectorLike, y: VectorLike, pos: pd.DataFrame, k: int = 4, n: int = 1000, ncores: int = 1, plot: bool = False, **plot_kwargs: object) -> float:
    """Test SCC against toroidal shifts with rebuilt Delaunay weights.

    Parameters
    ----------
    x, y : pd.Series | np.ndarray
        Named expression vectors.
    pos : pd.DataFrame
        Cell positions.
    k : int
        Number of toroidal boxes per axis.
    n : int
        Number of shifts.
    ncores : int
        Retained for parity; shifts have fixed iteration seeds.
    plot : bool
        Whether to draw the null histogram.
    **plot_kwargs : object
        Histogram options.

    Returns
    -------
    float
        Two-sided toroidal-shift p-value.
    """
    if n < 0:
        raise ValueError("invalid 'n'")
    _validate_ncores(ncores)
    from ._compat.toroidal import rtor_shift
    from .spatial import get_spatial_neighbors
    observed = spatial_cross_cor(x, y, get_spatial_neighbors(pos))
    background = [spatial_cross_cor(x, y, get_spatial_neighbors(rtor_shift(pos, k=k, seed=i))) for i in range(1, n + 1)]
    values = np.r_[background, observed]
    if plot:
        if "breaks" in plot_kwargs:
            raise TypeError('hist() got multiple values for argument "breaks"')
        import matplotlib.pyplot as plt
        _draw_r_hist(values, **{"breaks": n / 10, **plot_kwargs})
        plt.axvline(observed, color="red")
    if np.isnan(values).any():
        return float("nan")
    return float(np.sum(np.abs(values) >= abs(observed)) / (n + 1))

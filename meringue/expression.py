"""R ``external.R`` expression-statistics functions for MERINGUE.

This module implements zero-aware one-versus-all Wilcoxon differential
expression, winsorization, and the overdispersion trend used for variance
normalization.  The overdispersion path uses the local TPRS/GCV.Cp shim rather
than pygam or statsmodels, and retains upstream naming traps and strict tail
thresholds.
"""

from __future__ import annotations

import logging
import warnings
from typing import TypeAlias

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import ndtri_exp

from ._compat.mgcv import GaussianSmoothFit, fit_linear, fit_tprs_gcv
from ._compat.stats import bh_adjust, r_max_col, r_rank
from .preprocessing import _as_frame, _dense_values, _sparse_frame

__all__ = ["get_differential_genes", "get_overdispersed_genes", "winsorize"]

logger = logging.getLogger(__name__)
CountsInput: TypeAlias = pd.DataFrame | object
VectorLike: TypeAlias = pd.Series | pd.DataFrame | np.ndarray


def _groups_for_cells(
    cell_names: pd.Index, groups: pd.Series
) -> tuple[pd.Categorical, pd.Series]:
    """Drop missing/unnamed cells and reconstruct R's observed factor levels."""
    if not isinstance(groups, pd.Series):
        raise TypeError("groups must be a named pandas Series")
    named_values = groups[~groups.isna()]
    valid_names = cell_names.isin(named_values.index)
    if not bool(np.all(valid_names)):
        warnings.warn(
            "Cluster vector doesn't specify groups for all of the cells, dropping missing cells from comparison",
            UserWarning,
            stacklevel=3,
        )
    cells = cell_names[valid_names]
    first_positions = pd.Series(np.arange(len(groups)), index=groups.index)
    first_positions = first_positions[~first_positions.index.duplicated(keep="first")]
    positions = first_positions.reindex(cells).to_numpy(dtype=int)
    matched = groups.iloc[positions].copy()
    matched.index = cells
    if len(matched) == 0:
        raise ValueError("no cells remain after matching group annotations")
    # as.factor() preserves an existing factor's level set and order, including
    # unused levels; a plain vector is sorted into new factor levels.
    if isinstance(groups.dtype, pd.CategoricalDtype):
        levels = list(groups.dtype.categories)
    else:
        observed = list(pd.unique(matched.to_numpy()))
        try:
            levels = sorted(observed)
        except TypeError:
            levels = observed
    factor = pd.Categorical(matched.to_numpy(), categories=levels, ordered=bool(groups.dtype.ordered) if isinstance(groups.dtype, pd.CategoricalDtype) else False)
    if np.any(pd.isna(factor)):
        raise ValueError("group annotations contain missing values")
    return factor, matched


def _wilcoxon_zero_ranks(counts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return zero-aware ranks and R's first-entry zero rank per gene."""
    n_cells, n_genes = counts.shape
    ranks = np.empty((n_cells, n_genes), dtype=float)
    zero_ranks = np.zeros(n_genes, dtype=float)
    for gene in range(n_genes):
        values = counts[:, gene]
        ranked = np.asarray(r_rank(values), dtype=float)
        zero_positions = np.flatnonzero(values == 0)
        missing_positions = np.flatnonzero(np.isnan(values))
        selected_positions = np.sort(np.concatenate((zero_positions, missing_positions)))
        if selected_positions.size:
            position = selected_positions[0]
            selected_rank = np.nan if np.isnan(values[position]) else ranked[position]
            if np.isfinite(selected_rank):
                zero_ranks[gene] = selected_rank
        ranked[values == 0] = 0.0
        ranks[:, gene] = ranked
    return ranks, zero_ranks


def get_differential_genes(
    counts: CountsInput,
    groups: pd.Series,
    verbose: bool = True,
) -> dict[object, pd.DataFrame]:
    """Run one-versus-all differential expression for every factor level.

    Parameters
    ----------
    counts
        Genes-by-cells read counts.  Sparse-backed data frames are accepted.
    groups
        Named cell annotations.  Cells absent from this Series or annotated
        with a missing value are dropped.  Remaining labels become observed,
        lexicographically ordered factor levels.
    verbose
        Emit progress messages through Python logging.

    Returns
    -------
    dict
        One gene-row data frame per group, with columns ``p.adj``, ``Z``,
        ``M``, ``highest``, and ``fe``.  Gene identifiers form the index.

    Notes
    -----
    Zero counts receive rank zero.  Group rank sums add back the zero
    contribution, and the variance includes R's zero-tie correction.  BH
    adjustment is performed across the complete genes-by-groups matrix in log
    space.  As in R's ``max.col`` default, approximate ties in fold change are
    broken using the module-local R RNG; :func:`meringue._compat.stats.r_set_seed`
        makes parity probes deterministic.
    """
    frame = _as_frame(counts)
    values = _dense_values(frame).T
    factor, _ = _groups_for_cells(frame.columns, groups)
    valid_cells = pd.Index(frame.columns).isin(groups[~groups.isna()].index)
    values = values[np.asarray(valid_cells, dtype=bool), :]
    factor_codes = factor.codes
    levels = list(factor.categories)
    n_cells, n_genes = values.shape
    if verbose:
        logger.info("Running differential expression with %d clusters", len(levels))
    ranks, zero_ranks = _wilcoxon_zero_ranks(values)
    group_sizes = np.asarray([np.sum(factor_codes == i) for i in range(len(levels))], dtype=float)
    if np.any(group_sizes == 1):
        raise ValueError("'x' must be an array of at least two dimensions")
    rank_sums = np.vstack([np.sum(ranks[factor_codes == i, :], axis=0) for i in range(len(levels))])
    nonzeros = np.vstack([np.sum(ranks[factor_codes == i, :] > 0, axis=0) for i in range(len(levels))])
    zeros = group_sizes[:, None] - nonzeros
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        u_stat = zeros * zero_ranks[None, :] + rank_sums - group_sizes[:, None] * (group_sizes[:, None] + 1) / 2
        n1n2 = group_sizes * (n_cells - group_sizes)
        variance = (
            n_cells + 1 - (zeros**3 - zeros) / (n_cells * (n_cells - 1))
        ) * n1n2[:, None] / 12
        z_scores = ((u_stat - n1n2[:, None] / 2) / np.sqrt(variance)).T
    log_p = np.asarray(stats.norm.logsf(np.abs(z_scores)), dtype=float)
    adjusted_log = np.asarray(bh_adjust(log_p, log=True), dtype=float)
    signed_log = adjusted_log * np.sign(z_scores)
    with np.errstate(over="ignore", invalid="ignore"):
        adjusted_p = np.exp(signed_log)
    adjusted_p[adjusted_p > 1] = 1.0
    adjusted_z = -ndtri_exp(adjusted_log) * np.sign(z_scores)
    with np.errstate(divide="ignore", invalid="ignore"):
        gene_average = np.log2(np.sum(values, axis=0) / n_cells)
        expressing_fraction = nonzeros.T / group_sizes
        group_average = np.vstack(
            [np.sum(values[factor_codes == i, :] > 0, axis=0) for i in range(len(levels))]
        ) / (group_sizes[:, None] + 1)
        fold_change = np.log2(group_average.T) - gene_average[:, None]
    highest_indices = r_max_col(fold_change, ties_method="random")
    results: dict[object, pd.DataFrame] = {}
    for group_index, level in enumerate(levels):
        result = pd.DataFrame(
            {
                "p.adj": adjusted_p[:, group_index],
                "Z": adjusted_z[:, group_index],
                "M": fold_change[:, group_index],
                "highest": pd.array(
                    [pd.NA if index < 0 else bool(index == group_index) for index in highest_indices],
                    dtype="boolean",
                ),
                "fe": expressing_fraction[:, group_index],
            },
            index=frame.index,
        )
        results[level] = result
    if verbose:
        logger.info("Summarizing results")
    return results


def winsorize(x: VectorLike, qt: float = 0.05) -> VectorLike:
    """Clip values outside R's type-7 quantiles to the nearest limit.

    Parameters
    ----------
    x
        Numeric Series, data frame, or array.  Data frames and arrays are
        flattened when computing the two limits, as in R.
    qt
        Scalar tail probability in the closed interval ``[0, 0.5]``.

    Returns
    -------
    VectorLike
        Values with the same shape and labels as ``x``.  Input is not mutated.

    Raises
    ------
    ValueError
        If ``qt`` is invalid or any input value is missing, matching R's
        default ``quantile(..., na.rm=FALSE)`` error.
    """
    from ._compat.stats import r_quantile

    if np.ndim(qt) != 0 or np.isnan(qt) or qt < 0 or qt > 0.5:
        raise ValueError("bad value for quantile threashold")
    values = np.asarray(x, dtype=float)
    if values.size == 0:
        clipped = values
    else:
        limits = np.asarray(r_quantile(values, probs=(qt, 1 - qt)), dtype=float)
        clipped = np.clip(values, limits[0], limits[1])
    if isinstance(x, pd.Series):
        return pd.Series(clipped, index=x.index, name=x.name)
    if isinstance(x, pd.DataFrame):
        return pd.DataFrame(clipped, index=x.index, columns=x.columns)
    return clipped


def _fit_variance_trend(m: np.ndarray, v: np.ndarray, gam_k: int, verbose: bool) -> tuple[GaussianSmoothFit, bool]:
    """Fit the LM or TPRS branch and report whether GAM was used."""
    if gam_k < 2:
        if verbose:
            logger.info("Using lm")
        return fit_linear(m, v), False
    if verbose:
        logger.info("Using gam with k=%s", gam_k)
    return fit_tprs_gcv(m, v, k=gam_k), True


def _overdispersion_plot(
    m: np.ndarray,
    v: np.ndarray,
    qv: np.ndarray,
    selected: np.ndarray,
    fit: GaussianSmoothFit,
    finite: np.ndarray,
    max_variance: float,
) -> None:
    """Draw the two upstream trend panels using Matplotlib."""
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError("plot=True requires matplotlib; install the plotting extra") from exc
    figure, axes = plt.subplots(1, 2)
    axes[0].scatter(m, v, s=5)
    axes[0].set_xlabel("log10[ magnitude ]")
    axes[0].set_ylabel("log10[ variance ]")
    if finite.any():
        grid = np.linspace(np.min(m[finite]), np.max(m[finite]), 1000)
        axes[0].plot(grid, fit.predict(grid), color="blue")
    if selected.any():
        axes[0].scatter(m[selected], v[selected], s=5, color="red")
    axes[1].scatter(m[finite], qv[finite], s=5)
    axes[1].axhline(1, linestyle="--", color="grey")
    if np.isfinite(max_variance):
        axes[1].axhline(max_variance, linestyle="--", color="black")
    if selected.any():
        axes[1].scatter(m[selected], qv[selected], s=5, color="red")
    axes[1].set_xlabel("log10[ magnitude ]")
    axes[1].set_ylabel("adjusted")
    figure.tight_layout()


def get_overdispersed_genes(
    counts: CountsInput,
    gam_k: int = 5,
    alpha: float = 0.05,
    plot: bool = False,
    use_unadjusted_pvals: bool = False,
    do_par: bool = True,
    max_adjusted_variance: float = 1e3,
    min_adjusted_variance: float = 1e-3,
    verbose: bool = True,
    details: bool = False,
) -> pd.Series | dict[str, object]:
    """Find genes whose variance exceeds a transcriptome-wide smooth trend.

    Parameters
    ----------
    counts
        Genes-by-cells count matrix.
    gam_k
        TPRS basis dimension.  Values below two, or too few finite-variance
        genes (``n < 1.5 * gam_k``), select the linear-model fallback.
    alpha
        Strict significance cutoff applied to adjusted or unadjusted log
        p-values according to ``use_unadjusted_pvals``.
    plot
        Plot magnitude/variance and adjusted-variance trends.
    use_unadjusted_pvals
        Select using unadjusted log p-values.  The R documentation is
        reversed; the implementation uses this source-faithful meaning.
    do_par
        Accepted for R signature compatibility; Matplotlib layout is managed
        automatically when plotting.
    max_adjusted_variance, min_adjusted_variance
        Clamp adjusted variances before computing scale factors.
    verbose
        Emit progress messages through Python logging.
    details
        Return all normalization details instead of selected gene names.

    Returns
    -------
    pandas.Series or dict
        By default, selected gene names in input order.  With ``details``,
        returns ``{"mat": sparse_dataframe, "ods": Series, "df": DataFrame}``.

    Notes
    -----
    Upstream's names are intentionally preserved numerically: ``n.obs`` is the
    number of cells and supplies both F degrees of freedom, while ``n.cells``
    is the number of genes and supplies the chi-square degrees of freedom and
    divisor.  Constant and missing-variance genes receive residual ``-Inf``
    and nonfinite scale factor zero.  The >2,000-unique covariate branch uses
    mgcv's fixed R seed 1 and local RNG state.

    The non-details branch returns gene names, matching ``details$ods``.  This
    is an approved intentional deviation from upstream R 1.0, whose
    ``rownames(mat)[ods]`` returns cell barcodes and mostly ``NA`` after
    ``mat <- t(counts)``.
    """
    del do_par  # Matplotlib does not expose R's par() state.
    frame = _as_frame(counts)
    values = _dense_values(frame)
    mat = values.T
    n_cells, n_genes = mat.shape
    if verbose:
        logger.info("Calculating variance fit")
    with np.errstate(divide="ignore", invalid="ignore"):
        log_mean = np.log(np.sum(mat, axis=0) / n_cells)
        if n_cells < 2:
            log_variance = np.full(n_genes, np.nan, dtype=float)
        else:
            log_variance = np.log(np.var(mat, axis=0, ddof=1))
    finite_variance = np.isfinite(log_variance)
    n_finite = int(finite_variance.sum())
    if n_finite < gam_k * 1.5:
        gam_k = 1
    fit_m = log_mean[finite_variance]
    fit_v = log_variance[finite_variance]
    # model.frame/gam omit NA predictors; retain their positions so residuals
    # can be scattered back with R's vector recycling behavior.
    fit_valid = ~np.isnan(fit_m)
    if not fit_valid.any():
        raise ValueError("no finite genes available for variance fit")
    fit, _ = _fit_variance_trend(fit_m[fit_valid], fit_v[fit_valid], gam_k, verbose)
    compact_residuals = fit.residuals
    fitted_residuals = compact_residuals[np.arange(n_finite) % len(compact_residuals)]
    residuals = np.full(n_genes, -np.inf, dtype=float)
    residuals[finite_variance] = fitted_residuals
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        log_p = stats.f.logsf(np.exp(residuals), n_cells, n_cells)
        log_p_adjusted = np.asarray(bh_adjust(log_p, log=True), dtype=float)
        if n_genes == 1:
            qv = np.where(np.isnan(log_p), np.nan, 0.0)
        else:
            qv = stats.chi2.isf(np.exp(log_p), n_genes - 1) / n_genes
    selection = log_p if use_unadjusted_pvals else log_p_adjusted
    selected = np.flatnonzero(selection < np.log(alpha))
    if verbose:
        logger.info("%d overdispersed genes", len(selected))
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        clamped = np.maximum(min_adjusted_variance, np.minimum(max_adjusted_variance, qv))
        scale_factors = np.sqrt(clamped / np.exp(log_variance))
    scale_factors[~np.isfinite(scale_factors)] = 0.0
    if plot:
        _overdispersion_plot(log_mean, log_variance, qv, selected, fit, finite_variance, max_adjusted_variance)
    norm_values = values * scale_factors[:, None]
    genes = pd.Index(frame.index)
    if not details:
        return pd.Series(genes[selected].to_numpy(), name=None)
    detail_frame = pd.DataFrame(
        {
            "m": log_mean,
            "v": log_variance,
            "res": residuals,
            "lp": log_p,
            "lpa": log_p_adjusted,
            "qv": qv,
            "gsf": scale_factors,
        },
        index=genes,
    )
    return {
        "mat": _sparse_frame(norm_values, genes, frame.columns),
        "ods": pd.Series(genes[selected].to_numpy(), name=None),
        "df": detail_frame,
    }

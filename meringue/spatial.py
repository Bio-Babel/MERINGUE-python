"""Spatial neighbors, Moran patterns, filtering, and grouping (R source: main.R)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial import Delaunay, QhullError

from ._compat.matrix import as_dense, as_frame
from ._compat.stats import bh_adjust, r_scale
from ._kernels import get_spatial_patterns_c
from ._types import Alternative, MatrixLike

__all__ = ["get_spatial_neighbors", "get_spatial_patterns", "filter_spatial_patterns", "group_sig_spatial_patterns"]


def get_spatial_neighbors(pos: pd.DataFrame, filter_dist: float | None = None, binary: bool = True, verbose: bool = False) -> pd.DataFrame:
    """Build a dense Delaunay adjacency matrix in two or three dimensions.

    Parameters
    ----------
    pos : pd.DataFrame
        Cells × 2/3 positions. Duplicate rows receive R's one-time 1e-6 shift.
    filter_dist : float | None
        Remove edges strictly farther than this distance.
    binary : bool
        Binarize positive edge weights.
    verbose : bool
        Print progress messages.

    Returns
    -------
    pd.DataFrame
        Symmetric cells × cells adjacency with position identifiers.
    """
    frame = pos.copy()
    if isinstance(frame.index, pd.RangeIndex):
        frame.index = pd.Index([str(i) for i in range(1, len(frame) + 1)])
    if frame.shape[1] not in (2, 3):
        raise ValueError("pos must have two or three coordinate columns")
    duplicated = frame.duplicated(keep="first")
    if duplicated.any():
        if verbose:
            print(f"Duplicated points found: {int(duplicated.sum())}...")
        # R evaluates the right-hand side against the original positions.
        frame.loc[duplicated, :] = frame.loc[duplicated, :] + 1e-6
    if filter_dist is not None and verbose:
        print(f"Filtering by distance: {filter_dist}...")
    coords = frame.to_numpy(dtype=float)
    # geometry::delaunayn(output.options=FALSE) uses Qbb Qc Qz Qt.
    triangulation = Delaunay(coords, qhull_options="Qbb Qc Qz Qt")
    simplices = triangulation.simplices
    n = len(frame)
    weights = np.zeros((n, n), dtype=float)
    dimension = frame.shape[1]
    for simplex in simplices:
        for i in range(dimension + 1):
            for j in range(i + 1, dimension + 1):
                a, b = int(simplex[i]), int(simplex[j])
                distance = float(np.linalg.norm(coords[a] - coords[b]))
                weights[a, b] = weights[b, a] = distance
    if filter_dist is not None and not pd.isna(filter_dist):
        weights[weights > filter_dist] = 0
    if binary:
        weights[weights > 0] = 1
    if verbose:
        print("Done!")
    return pd.DataFrame(weights, index=frame.index, columns=frame.index)


def get_spatial_patterns(mat: MatrixLike, weight: pd.DataFrame, alternative: Alternative = "greater", verbose: bool = True) -> pd.DataFrame:
    """Calculate native Moran moments, p-values, and BH values per gene.

    Parameters
    ----------
    mat : pd.DataFrame | np.ndarray
        Genes × cells matrix with cell column names.
    weight : pd.DataFrame
        Named square cells × cells adjacency.
    alternative : {'two.sided', 'less', 'greater'}
        Alternative hypothesis.
    verbose : bool
        Print progress.

    Returns
    -------
    pd.DataFrame
        ``observed``, ``expected``, ``sd``, ``p.value``, and ``p.adj``.
    """
    from .correlation import get_pv
    weight = as_frame(weight)
    if weight.shape[0] != weight.shape[1]:
        raise ValueError("'weight' must be a square matrix")
    frame = as_frame(mat)
    if weight.shape[0] != frame.shape[1]:
        raise ValueError("'weight' must have as many rows as observations in 'x'")
    if isinstance(frame.columns, pd.RangeIndex) or not weight.index.isin(frame.columns).all():
        raise ValueError("Names in feature vector and adjacency weight matrix do not agree.")
    frame = as_dense(frame.loc[:, weight.index])
    if verbose:
        print(f"Calculating spatial patterns for {len(frame)} genes...")
    result = get_spatial_patterns_c(frame, as_dense(weight))
    pattern_index = [str(i + 1) for i in range(len(frame))] if weight.shape[0] == 1 else frame.index
    values = pd.DataFrame(result, index=pattern_index, columns=["observed", "expected", "sd"])
    values["p.value"] = [get_pv(row.observed, row.expected, row.sd, alternative) for row in values.itertuples()]
    values["p.adj"] = bh_adjust(values["p.value"].to_numpy())
    return values


def filter_spatial_patterns(mat: MatrixLike, results: pd.DataFrame, w: pd.DataFrame, adjust_pv: bool = True, alpha: float = 0.05, min_percent_cells: float = 0.05, verbose: bool = True, details: bool = False) -> pd.Series | pd.DataFrame:
    """Filter spatial patterns by significance and LISA-supporting cell fraction.

    Parameters
    ----------
    mat : pd.DataFrame | np.ndarray
        Genes × cells expression matrix.
    results : pd.DataFrame
        Output of :func:`get_spatial_patterns`.
    w : pd.DataFrame
        Named square adjacency.
    adjust_pv : bool
        Use adjusted rather than raw p-values.
    alpha : float
        Strict significance cutoff.
    min_percent_cells : float
        Strict lower bound on significant LISA fraction.
    verbose : bool
        Print progress messages.
    details : bool
        Return selected rows with their LISA fractions.

    Returns
    -------
    pd.Series | pd.DataFrame
        Gene names, or detailed selected result rows.

    Notes
    -----
    When both thresholds are nonpositive, R skips LISA.  Its non-details
    branch still indexes the initially significant names with the original
    significance mask, while the details branch fails because ``lisa`` was
    never created.  An empty details result omits ``minPercentCells``.

    Cells without neighbors have a LISA p-value of 0 (see
    :func:`meringue.lisa_test`) and therefore count towards
    ``min_percent_cells``, as in R MERINGUE.  If more than this fraction of the
    cells has no neighbors, every significant gene passes the filter.
    """
    from .correlation import lisa_test
    significant = results["p.adj" if adjust_pv else "p.value"] < alpha
    significant = significant.fillna(False)
    names = results.index[significant]
    initial_selection = significant.to_numpy(dtype=bool)
    if verbose:
        print(f"Number of significantly autocorrelated genes: {len(names)}")
    lisa = pd.Series(index=names, dtype=float)
    if alpha > 0 or min_percent_cells > 0:
        for gene in names:
            pvalues = lisa_test(as_frame(mat).loc[gene], w)["p.value"]
            # R's comparisons retain NA, and sum propagates it to the fraction.
            if pvalues.isna().any():
                lisa.loc[gene] = np.nan
            else:
                lisa.loc[gene] = np.sum(pvalues.to_numpy() < alpha) / len(pvalues)
        selected = (lisa > min_percent_cells).astype("boolean")
        # R's NA logical index yields missing names and all-NA detail rows.
        selected[lisa.isna()] = pd.NA
    elif details:
        # ``lisa`` is never defined in R before the details branch reads it.
        raise ValueError("object 'lisa' not found")
    else:
        # R's non-details branch still evaluates ``results.sig[vi]`` using
        # the original full-length significance mask.  Logical indexing
        # beyond results.sig yields NA rather than truncating the mask.
        output = np.full(len(results), np.nan, dtype=object)
        available = min(len(names), len(results))
        output[:available] = names[:available]
        return pd.Series(output[initial_selection], index=None, name=None)
    if verbose:
        count = "NA" if selected.isna().any() else str(int(selected.sum()))
        print(f"...driven by > {min_percent_cells * as_frame(mat).shape[1]} cells: {count}")
    if details:
        selected_rows = results.loc[names].copy()
        # cbind(data.frame[0,], minPercentCells=list()) drops the new column
        # when no genes were initially significant in live R.
        if len(names):
            selected_rows["minPercentCells"] = lisa
        keep = selected.fillna(True).to_numpy(dtype=bool)
        output = selected_rows.iloc[np.flatnonzero(keep)].copy()
        selected_kept = selected.iloc[np.flatnonzero(keep)]
        missing_rows = selected_kept.isna().to_numpy(dtype=bool)
        # R's df[c(NA, TRUE),] keeps an all-NA row, not the original values.
        output.iloc[missing_rows, :] = np.nan
        output.index = pd.Index(
            [np.nan if pd.isna(value) else name for value, name in zip(selected_kept, output.index)],
            name=output.index.name,
        )
        return output
    keep = selected.fillna(True).to_numpy(dtype=bool)
    selected_names = names[keep].to_numpy(dtype=object, copy=True)
    selected_names[selected.iloc[np.flatnonzero(keep)].isna().to_numpy(dtype=bool)] = np.nan
    return pd.Series(selected_names, index=None, name=None)


def group_sig_spatial_patterns(pos: pd.DataFrame, mat: MatrixLike, scc: pd.DataFrame, hclust_method: str = "complete", trim: float = 0, deep_split: int = 0, min_cluster_size: int = 0, power: float = 1, plot: bool = True, verbose: bool = True, **plot_kwargs: Any) -> dict[str, Any]:
    """Group significant patterns by R-compatible hierarchical clustering.

    Parameters
    ----------
    pos : pd.DataFrame
        Cell positions for optional pattern interpolation.
    mat : pd.DataFrame | np.ndarray
        Genes × cells expression.
    scc : pd.DataFrame
        Gene × gene spatial cross-correlation.
    hclust_method : str
        R ``hclust`` linkage method.
    trim : float
        Winsorization quantile passed to pattern summarization.
    deep_split : int
        dynamicTreeCut deepSplit parameter.
    min_cluster_size : int
        Minimum dynamicTreeCut cluster size.
    power : float
        Power applied to shifted negative SCC distances.
    plot : bool
        Plot each pattern through interpolation.
    verbose : bool
        Print group counts.
    **plot_kwargs : Any
        Interpolation plotting options.

    Returns
    -------
    dict[str, Any]
        ``hc``, categorical ``groups``, and named pattern ``prs``.
    """
    from ._compat.dynamictreecut import cutree_dynamic
    from ._compat.hclust import as_dist, hclust
    from .expression import winsorize
    distance = np.asarray(-scc.to_numpy() - np.min(-scc.to_numpy()), dtype=float) ** power
    condensed = as_dist(distance)
    hc = hclust(condensed, method=hclust_method, labels=scc.index)
    dist_matrix = distance.copy()
    np.fill_diagonal(dist_matrix, 0)
    group_values = cutree_dynamic(hc, dist_matrix, method="hybrid", min_cluster_size=min_cluster_size, deep_split=deep_split)
    categories = pd.CategoricalDtype(categories=sorted(np.unique(group_values)), ordered=False)
    groups = pd.Series(pd.Categorical(group_values, dtype=categories), index=hc["labels"], name=None)
    if verbose:
        print("Patterns detected:")
        print(groups.value_counts(sort=False))
    frame = as_dense(as_frame(mat))
    patterns = {}
    for group in groups.cat.categories:
        genes = groups.index[groups == group]
        values = frame.loc[genes].to_numpy(dtype=float)
        if len(genes) > 1:
            matrix = r_scale(values.T).T
            matrix = winsorize(pd.DataFrame(matrix), trim).to_numpy()
            profile = np.mean(matrix, axis=0)
        else:
            profile = winsorize(pd.Series(values[0]), trim).to_numpy()
        pattern = r_scale(profile)
        if plot:
            from .plotting import interpolate
            interpolate(pos, pd.Series(pattern, index=frame.columns), main=f"Pattern {group} : {len(genes)} genes", plot=True, trim=trim, **plot_kwargs)
        patterns[str(group)] = pd.Series(pattern, index=frame.columns)
    return {"hc": hc, "groups": groups, "prs": patterns}

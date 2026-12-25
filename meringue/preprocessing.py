"""R ``process.R`` preprocessing functions for genes-by-cells count matrices.

The public API uses pandas objects.  Sparse-backed data frames are converted to
SciPy-backed ``SparseDtype`` columns on output from :func:`clean_counts`, while
:func:`normalize_counts` deliberately returns a dense data frame like R's
``dgeMatrix`` result.  Filtering and normalization retain MERINGUE's strict
thresholds, missing-value propagation, and column-wise recycling behavior.
"""

from __future__ import annotations

import logging
from typing import TypeAlias

import numpy as np
import pandas as pd
from scipy import sparse

__all__ = ["clean_counts", "normalize_counts"]

logger = logging.getLogger(__name__)
CountsInput: TypeAlias = pd.DataFrame | sparse.spmatrix


def _as_frame(counts: CountsInput) -> pd.DataFrame:
    """Attach deterministic default identifiers to raw sparse input."""
    if isinstance(counts, pd.DataFrame):
        return counts
    if sparse.issparse(counts):
        array = counts.toarray()
        return pd.DataFrame(
            array,
            index=pd.RangeIndex(array.shape[0]),
            columns=pd.RangeIndex(array.shape[1]),
        )
    raise TypeError("counts must be a pandas DataFrame or SciPy sparse matrix")


def _dense_values(frame: pd.DataFrame) -> np.ndarray:
    """Materialize a sparse-backed frame, including explicit missing entries."""
    dense = np.empty(frame.shape, dtype=float)
    for position in range(frame.shape[1]):
        series = frame.iloc[:, position]
        if isinstance(series.dtype, pd.SparseDtype):
            if series.dtype.fill_value != 0:
                raise ValueError("count matrices must use sparse fill value zero")
            dense[:, position] = series.to_numpy(dtype=float)
        else:
            dense[:, position] = pd.to_numeric(series).to_numpy(dtype=float)
    return dense


def _sparse_frame(values: np.ndarray, index: pd.Index, columns: pd.Index) -> pd.DataFrame:
    """Build a float sparse data frame while retaining explicit NaNs."""
    result = pd.DataFrame(index=index, columns=columns, dtype=float)
    for position in range(values.shape[1]):
        result.iloc[:, position] = values[:, position]
    return result.astype(pd.SparseDtype(float, 0.0))


def _plot_depths(row_sums: np.ndarray, column_sums: np.ndarray) -> None:
    """Draw the two upstream depth histograms without importing at module load."""
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError("plot=True requires matplotlib; install the plotting extra") from exc
    _, axes = plt.subplots(1, 2)
    axes[0].hist(np.log10(column_sums + 1), bins=20)
    axes[0].set_title("Genes Per Dataset")
    axes[1].hist(np.log10(row_sums + 1), bins=20)
    axes[1].set_title("Datasets Per Gene")


def clean_counts(
    counts: CountsInput,
    min_lib_size: float = 1,
    max_lib_size: float = np.inf,
    min_reads: float = 1,
    min_detected: float = 1,
    verbose: bool = False,
    plot: bool = True,
) -> pd.DataFrame:
    """Filter genes and cells using MERINGUE's strict count thresholds.

    Parameters
    ----------
    counts
        Genes-by-cells counts.  Sparse-backed pandas data frames and SciPy
        sparse matrices are accepted.
    min_lib_size, max_lib_size
        Strict lower and upper bounds on each cell's count sum.
    min_reads
        Strict lower bound on each gene's count sum.
    min_detected
        Strict lower bound on the number of cells with a positive count.
        Despite the historical R documentation, this uses ``rowSums(counts >
        0)`` rather than counting detected genes.
    verbose
        Emit progress messages through Python logging.
    plot
        Plot post-filter cell and gene depth histograms.

    Returns
    -------
    pandas.DataFrame
        Filtered genes-by-cells matrix with sparse float columns.  Rows or
        columns whose sums are missing are excluded because their filter
        comparisons are missing.

    Notes
    -----
    The strict comparisons are intentional upstream behavior: the default
    thresholds remove cells with exactly one read and genes with exactly one
    read or detected in exactly one cell.
    """
    frame = _as_frame(counts)
    values = _dense_values(frame)
    if values.shape[0] == 0:
        raise ValueError("'x' must be an array of at least two dimensions")
    if np.isnan(values).any():
        raise ValueError("NA subscripts in x[i,j] not supported for sparse matrices")
    if verbose:
        logger.info("Converting and filtering matrix with %d cells and %d genes", frame.shape[1], frame.shape[0])
    column_sums = np.sum(values, axis=0)
    keep_columns = (column_sums > min_lib_size) & (column_sums < max_lib_size)
    if int(keep_columns.sum()) == 1:
        raise ValueError("'x' must be an array of at least two dimensions")
    values = values[:, keep_columns]
    columns = frame.columns[keep_columns]
    keep_reads = np.sum(values, axis=1) > min_reads
    values = values[keep_reads, :]
    index = frame.index[keep_reads]
    if values.shape[0] == 1:
        raise ValueError("'x' must be an array of at least two dimensions")
    keep_detected = np.sum(values > 0, axis=1) > min_detected
    values = values[keep_detected, :]
    index = index[keep_detected]
    if verbose:
        logger.info("Resulting matrix has %d cells and %d genes", values.shape[1], values.shape[0])
    if plot:
        _plot_depths(np.sum(values, axis=1), np.sum(values, axis=0))
    return _sparse_frame(values, index, columns)


def _r_recycle(
    values: object,
    shape: tuple[int, int],
    *,
    name: str = "object",
    warn_row_recycling: bool = False,
) -> np.ndarray:
    """Recycle scalar/vector values over an R matrix in column-major order."""
    array = np.asarray(values, dtype=float)
    if array.ndim == 2:
        if array.shape != shape:
            raise ValueError("non-conformable arrays")
        return array
    if array.ndim > 2:
        raise ValueError("non-conformable arrays")
    flat = array.ravel()
    total = shape[0] * shape[1]
    if flat.size == 0:
        return np.empty(shape if total == 0 else (0, 0), dtype=float)
    if total == 0:
        return np.empty(shape, dtype=float)
    if flat.size > total:
        logger.warning("longer %s length is not a multiple of matrix length; truncating", name)
        flat = flat[:total]
    elif warn_row_recycling and shape[0] % flat.size == 0:
        if flat.size != shape[0]:
            logger.warning("%s recycled to the number of cells", name)
    elif total % flat.size:
        logger.warning("%s length is not a multiple of matrix length; recycling with truncation", name)
    return np.resize(flat, total).reshape(shape, order="F")


def _norm_factor_matrix(norm_factor: object, n_cells: int, n_genes: int) -> np.ndarray | None:
    """Reproduce R matrix/vector recycling on the transposed count matrix.

    Matrix factors must already have cells-by-genes dimensions and are used
    directly.  Scalar and vector factors recycle down the transposed columns,
    or over the complete column-major matrix when their length is partial.
    """
    if norm_factor is None:
        return None
    values = np.asarray(norm_factor, dtype=float)
    if values.ndim == 2:
        if values.shape != (n_cells, n_genes):
            raise ValueError("non-conformable arrays")
        return values
    if values.ndim > 2:
        raise ValueError("non-conformable arrays")
    return _r_recycle(
        values,
        (n_cells, n_genes),
        name="normFactor",
        warn_row_recycling=True,
    )


def normalize_counts(
    counts: CountsInput,
    norm_factor: object = None,
    depth_scale: float = 1e6,
    pseudo: float = 1,
    log: bool = True,
    verbose: bool = True,
) -> pd.DataFrame:
    """Normalize genes-by-cells counts to (log) counts per depth unit.

    Parameters
    ----------
    counts
        Genes-by-cells counts as a pandas or SciPy sparse matrix.
    norm_factor
        Cell depths.  Matrix factors must be conformable cells-by-genes and
        are used directly.  If ``None``, column sums are used.  R transposes
        before division: scalar and vector factors recycle down each transposed
        column, or over the complete column-major matrix when partial.
    depth_scale
        Multiplicative depth scale, normally one million.
    pseudo
        Pseudocount added before the log transform.  As in R, this argument is
        unused when ``log=False``.
    log
        Apply base-10 logarithm when true.
    verbose
        Emit progress messages through Python logging.

    Returns
    -------
    pandas.DataFrame
        Dense normalized values with the original gene and cell order.

    Notes
    -----
    Division is performed after materialization so zero depths reproduce R's
    IEEE results: nonzero/zero becomes infinity and implicit zero/zero becomes
    missing.  Supplying an empty norm factor returns R's empty ``0 x 0`` result.
    """
    frame = _as_frame(counts)
    values = _dense_values(frame)
    if verbose:
        logger.info("Normalizing matrix with %d cells and %d genes", frame.shape[1], frame.shape[0])
    factors = _norm_factor_matrix(norm_factor, frame.shape[1], frame.shape[0])
    if factors is None:
        if verbose:
            logger.info("norm_factor not provided; normalizing by library size")
        factors = _r_recycle(np.sum(values, axis=0), (frame.shape[1], frame.shape[0]))
    elif factors.size == 0:
        return pd.DataFrame(index=pd.RangeIndex(0), columns=pd.RangeIndex(0), dtype=float)
    if np.asarray(depth_scale).size == 0 or (log and np.asarray(pseudo).size == 0):
        # R arithmetic with an empty operand drops the matrix to numeric(0).
        return pd.DataFrame(index=pd.RangeIndex(0), columns=pd.RangeIndex(0), dtype=float)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        normalized = (values.T / factors).T
        normalized = normalized * _r_recycle(depth_scale, values.shape)
        if log:
            normalized = np.log10(normalized + _r_recycle(pseudo, values.shape))
    return pd.DataFrame(normalized, index=frame.index, columns=frame.columns)

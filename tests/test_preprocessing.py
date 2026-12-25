"""Tests for MERINGUE's R-faithful count preprocessing."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from meringue.preprocessing import clean_counts, normalize_counts


def _sparse(frame: pd.DataFrame) -> pd.DataFrame:
    """Build the zero-filled sparse representation used by R dgCMatrix."""
    result = pd.DataFrame(index=frame.index, columns=frame.columns, dtype=float)
    for column in frame.columns:
        result[column] = pd.arrays.SparseArray(frame[column].to_numpy(dtype=float), fill_value=0.0)
    return result


def _dense(frame: pd.DataFrame) -> pd.DataFrame:
    """Materialize sparse columns for value assertions."""
    return pd.DataFrame(frame.to_numpy(dtype=float), index=frame.index, columns=frame.columns)


def test_clean_counts_strict_thresholds_and_sparse_output() -> None:
    """Default filters are strict and count reads rather than detected genes."""
    counts = pd.DataFrame(
        [[2, 0, 3, 1, 0, 0, 5], [0, 2, 0, 4, 1, 1, 0], [1, 1, 1, 1, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0]],
        index=["g1", "g2", "g3", "g4"],
        columns=["c1", "c2", "c3", "c4", "c5", "c6", "c7"],
    )
    # Columns have sums 3, 3, 4, 6, 1, 1, 5. Defaults remove sums <= 1;
    # genes need row sum > 1 and positivity in more than one cell.
    expected = pd.DataFrame(
        [[2.0, 0.0, 3.0, 1.0, 5.0], [0.0, 2.0, 0.0, 4.0, 0.0], [1.0, 1.0, 1.0, 1.0, 0.0]],
        index=["g1", "g2", "g3"],
        columns=["c1", "c2", "c3", "c4", "c7"],
    )
    for source in (counts, _sparse(counts)):
        actual = clean_counts(source, plot=False)
        assert all(isinstance(dtype, pd.SparseDtype) for dtype in actual.dtypes)
        assert_frame_equal(_dense(actual), expected)


def test_clean_counts_custom_thresholds_preserve_single_row() -> None:
    """A one-row result remains a named DataFrame in the Python API."""
    counts = pd.DataFrame(
        [[2, 0, 3, 1, 0, 0, 5], [0, 2, 0, 4, 1, 1, 0], [1, 1, 1, 1, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0]],
        index=["g1", "g2", "g3", "g4"],
        columns=["c1", "c2", "c3", "c4", "c5", "c6", "c7"],
    )
    actual = clean_counts(counts, 2, 7, 2, 2, plot=False)
    assert list(actual.index) == ["g1", "g3"]
    assert list(actual.columns) == ["c1", "c2", "c3", "c4", "c7"]


def test_clean_counts_empty_single_and_na_errors_match_r() -> None:
    """Degenerate sparse subscripting and NA filters fail visibly as in R."""
    with pytest.raises(ValueError, match="at least two dimensions"):
        clean_counts(pd.DataFrame([[3.0]], index=["g"], columns=["c"]), plot=False)
    with pytest.raises(ValueError, match="at least two dimensions"):
        clean_counts(pd.DataFrame(columns=["a", "b"], dtype=float), plot=False)
    with pytest.raises(ValueError, match="NA subscripts"):
        clean_counts(pd.DataFrame([[1.0, np.nan], [2.0, 3.0]], index=["g1", "g2"], columns=["a", "b"]), plot=False)


def test_clean_counts_accepts_raw_scipy_sparse() -> None:
    """Raw sparse input receives deterministic positional identifiers."""
    from scipy import sparse

    matrix = sparse.csr_matrix(np.array([[2.0, 0.0], [0.0, 3.0]]))
    actual = clean_counts(matrix, min_reads=0, min_detected=0, plot=False)
    assert actual.shape == (2, 2)
    # pandas 2 returns an integer Index, pandas 3 a RangeIndex, after filtering.
    assert actual.index.tolist() == [0, 1]
    assert actual.columns.tolist() == [0, 1]


def test_normalize_counts_default_and_transposed_recycling() -> None:
    """Normalization divides the transpose and recycles in column-major order."""
    counts = pd.DataFrame(
        [[1.0, 0.0, 2.0, 3.0], [0.0, 2.0, 0.0, 4.0], [1.0, 1.0, 1.0, 1.0]],
        index=["g1", "g2", "g3"],
        columns=["c1", "c2", "c3", "c4"],
    )
    # Default depths are column sums. This fixture has no zero depth or NA.
    expected = np.log10(counts.to_numpy() / counts.sum(axis=0).to_numpy() * 1e6 + 1)
    assert_frame_equal(normalize_counts(counts, verbose=False), pd.DataFrame(expected, index=counts.index, columns=counts.columns))

    # A length-two factor does not divide the four transposed rows, so R
    # recycles it over the entire 4x3 matrix rather than down each column.
    actual = normalize_counts(counts, [2, 4], depth_scale=100, pseudo=0.5, log=False, verbose=False)
    transposed = counts.to_numpy().T
    factors = np.resize([2.0, 4.0], transposed.size).reshape(transposed.shape, order="F")
    expected = (transposed / factors).T * 100
    assert_frame_equal(actual, pd.DataFrame(expected, index=counts.index, columns=counts.columns))


def test_normalize_counts_zero_depth_materializes_inf_and_nan() -> None:
    """Implicit zero divided by zero is NaN; nonzero divided by zero is Inf."""
    counts = _sparse(pd.DataFrame([[1.0, 0.0], [0.0, 0.0]], index=["a", "b"], columns=["zero", "positive"]))
    actual = normalize_counts(counts, [0, 2], log=False, verbose=False)
    expected = pd.DataFrame([[np.inf, 0.0], [np.nan, 0.0]], index=counts.index, columns=counts.columns)
    assert_frame_equal(actual, expected)


def test_normalize_counts_empty_and_recycling_truncation() -> None:
    """Empty factors return R's 0x0 result; long/partial vectors recycle."""
    counts = pd.DataFrame([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], index=["a", "b"], columns=["x", "y", "z"])
    assert normalize_counts(counts, [], verbose=False).shape == (0, 0)
    assert normalize_counts(pd.DataFrame(dtype=float), verbose=False).shape == (0, 0)
    actual = normalize_counts(counts, [10, 20, 30, 40], depth_scale=1, pseudo=0, log=False, verbose=False)
    transposed = counts.to_numpy().T
    factors = np.array([10.0, 20.0, 30.0, 40.0, 10.0, 20.0]).reshape(transposed.shape, order="F")
    expected = pd.DataFrame((transposed / factors).T, index=counts.index, columns=counts.columns)
    assert_frame_equal(actual, expected)


def test_clean_counts_plot_branch() -> None:
    """The plot branch creates two histograms without changing the result."""
    import matplotlib.pyplot as plt

    counts = pd.DataFrame([[2.0, 3.0], [1.0, 4.0]], index=["a", "b"], columns=["x", "y"])
    before = plt.get_fignums()
    result = clean_counts(counts, min_reads=0, min_detected=0, plot=True)
    assert len(plt.get_fignums()) == len(before) + 1
    assert len(plt.gcf().axes) == 2
    assert result.shape == (2, 2)
    plt.close("all")

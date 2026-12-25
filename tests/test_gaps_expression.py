"""Regression tests for supervisor-detected R/Python parity gaps."""

from __future__ import annotations

from types import SimpleNamespace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal, assert_series_equal

from meringue._compat.mgcv import fit_tprs_gcv
from meringue._compat.stats import bh_adjust
from meringue.expression import (
    _groups_for_cells,
    _overdispersion_plot,
    _wilcoxon_zero_ranks,
    get_differential_genes,
    get_overdispersed_genes,
    winsorize,
)
from meringue.preprocessing import (
    _dense_values,
    _sparse_frame,
    clean_counts,
    normalize_counts,
)


def test_clean_counts_errors_when_first_gene_filter_leaves_one_row() -> None:
    """R's sparse row subscript drops to a vector before the next rowSums."""
    counts = pd.DataFrame(
        [[3.0, 3.0], [0.0, 0.0]],
        index=["kept", "filtered"],
        columns=["cell1", "cell2"],
    )
    with pytest.raises(ValueError, match="at least two dimensions"):
        clean_counts(counts, plot=False)


def test_normalize_counts_recycles_depth_and_pseudo_column_major() -> None:
    """Depth and pseudocount vectors recycle down genes-by-cells columns."""
    counts = pd.DataFrame(
        [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]],
        index=["g1", "g2", "g3"],
        columns=["c1", "c2"],
    )
    actual = normalize_counts(
        counts,
        norm_factor=1,
        depth_scale=[10.0, 100.0],
        pseudo=[1.0, 10.0],
        log=True,
        verbose=False,
    )
    expected = pd.DataFrame(
        np.log10([[11.0, 210.0], [310.0, 41.0], [51.0, 610.0]]),
        index=counts.index,
        columns=counts.columns,
    )
    assert_frame_equal(actual, expected)
    assert normalize_counts(counts, depth_scale=[], log=False, verbose=False).empty
    assert normalize_counts(counts, pseudo=[], log=True, verbose=False).empty
    # pseudo is not evaluated on R's log=FALSE path.
    assert_frame_equal(
        normalize_counts(counts, norm_factor=1, depth_scale=1, pseudo=[], log=False, verbose=False),
        counts,
    )


def test_normalize_counts_uses_conformable_matrix_factor_directly() -> None:
    """A normFactor matrix is cells-by-genes, not a flattened recycle source."""
    counts = pd.DataFrame(
        [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
        index=["g1", "g2"],
        columns=["c1", "c2", "c3"],
    )
    factors = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    actual = normalize_counts(
        counts,
        norm_factor=factors,
        depth_scale=1,
        log=False,
        verbose=False,
    )
    expected = pd.DataFrame(
        (counts.to_numpy().T / factors).T,
        index=counts.index,
        columns=counts.columns,
    )
    assert_frame_equal(actual, expected)
    with pytest.raises(ValueError, match="non-conformable arrays"):
        normalize_counts(counts, norm_factor=np.ones((2, 3)), verbose=False)


def test_wilcoxon_zero_rank_uses_first_zero_at_any_position() -> None:
    """The zero-rank lookup searches the whole vector, not only its first item."""
    counts = np.array(
        [[5.0, 1.0, 2.0], [0.0, 3.0, 4.0], [0.0, 3.0, 5.0], [2.0, 3.0, 6.0]]
    )
    ranks, zero_ranks = _wilcoxon_zero_ranks(counts)
    np.testing.assert_allclose(zero_ranks, [1.5, 0.0, 0.0])
    np.testing.assert_allclose(ranks[counts == 0], 0.0)


def test_wilcoxon_zero_rank_matches_r_na_logical_subscript() -> None:
    """R selects NA positions before later zeros, then replaces NA ranks by zero."""
    na_first = np.array([[1.0], [1.0], [np.nan], [0.0], [4.0]])
    _, na_first_zero_ranks = _wilcoxon_zero_ranks(na_first)
    np.testing.assert_allclose(na_first_zero_ranks, [0.0])

    zero_first = np.array([[0.0], [1.0], [np.nan], [4.0]])
    _, zero_first_zero_ranks = _wilcoxon_zero_ranks(zero_first)
    np.testing.assert_allclose(zero_first_zero_ranks, [1.0])


def test_groups_for_cells_matches_first_duplicate_positionally() -> None:
    """R match() uses first occurrences and retains categorical level metadata."""
    cell_names = pd.Index(["c2", "c1", "c2", "c3"])
    groups = pd.Series(
        pd.Categorical(
            ["g1", "g2", "g3", "g3"],
            categories=["g3", "unused", "g1", "g2"],
            ordered=True,
        ),
        index=["c1", "c2", "c1", "c3"],
    )
    factor, matched = _groups_for_cells(cell_names, groups)
    assert matched.index.equals(cell_names)
    assert list(matched) == ["g2", "g1", "g2", "g3"]
    assert list(factor.categories) == ["g3", "unused", "g1", "g2"]
    assert factor.ordered
    np.testing.assert_array_equal(factor.codes, [3, 2, 3, 0])


def test_differential_genes_duplicate_annotations_match_live_r() -> None:
    """Public DE uses R's first-match name lookup with duplicate annotations."""
    counts = pd.DataFrame(
        [[5, 1, 2, 3, 1, 4], [0, 3, 4, 6, 2, 1],
         [2, 0, 5, 1, 3, 0], [4, 2, 1, 0, 5, 2]],
        index=[f"g{i}" for i in range(1, 5)],
        columns=[f"c{i}" for i in range(1, 7)],
    )
    groups = pd.Series(
        pd.Categorical(["A", "B", "A", "A", "B", "B"], categories=["B", "unused", "A"]),
        index=["c1", "c2", "c1", "c3", "c4", "c5"],
    )
    with pytest.warns(UserWarning, match="doesn't specify groups"):
        actual = get_differential_genes(counts, groups, verbose=False)
    root = Path(__file__).resolve().parent / "data" / "step8_gaps" / "reverify"
    for group in ("A", "B"):
        expected = pd.read_csv(root / f"gap6_{group}.csv", index_col=0)
        assert_frame_equal(actual[group], expected, check_dtype=False, rtol=1e-12, atol=1e-12)


def test_differential_genes_extreme_log_p_has_finite_z() -> None:
    """qnorm(log.p=TRUE) avoids underflow before inverse-survival evaluation."""
    n_cells = 5000
    # R's apply() drops a one-gene matrix and errors; include a second gene
    # so the public path has the same two-dimensional input as live R.
    counts = pd.DataFrame(
        np.vstack(
            [
                np.r_[np.zeros(n_cells // 2), np.ones(n_cells // 2)],
                np.arange(n_cells, dtype=float),
            ]
        ),
        index=["extreme", "other"],
        columns=[f"cell{i}" for i in range(n_cells)],
    )
    groups = pd.Series(
        ["low"] * (n_cells // 2) + ["high"] * (n_cells // 2),
        index=counts.columns,
    )
    result = get_differential_genes(counts, groups, verbose=False)
    z_score = result["high"].loc["extreme", "Z"]
    assert np.isfinite(z_score)
    assert z_score == pytest.approx(61.23112076, rel=1e-10)


def test_winsorize_empty_numeric_inputs_return_empty() -> None:
    """Empty inputs bypass quantile-limit indexing while retaining shape."""
    series = pd.Series([], dtype=float, name="expression", index=pd.Index([], name="cell"))
    assert_series_equal(winsorize(series), series)

    frame = pd.DataFrame({"a": pd.Series(dtype=float), "b": pd.Series(dtype=float)})
    assert_frame_equal(winsorize(frame), frame)

    array = np.empty((0, 3), dtype=float)
    result = winsorize(array)
    assert isinstance(result, np.ndarray)
    assert result.shape == (0, 3)


def test_dense_and_sparse_helpers_preserve_duplicate_column_labels() -> None:
    """Column access and assignment are positional when labels are duplicated."""
    index = pd.Index(["g1", "g2"])
    columns = pd.Index(["cell", "cell"])
    values = np.array([[1.0, np.nan], [3.0, 4.0]])

    dense = pd.DataFrame(values, index=index, columns=columns)
    np.testing.assert_allclose(_dense_values(dense), values, equal_nan=True)

    sparse_frame = _sparse_frame(values, index, columns)
    assert sparse_frame.columns.equals(columns)
    assert all(isinstance(dtype, pd.SparseDtype) for dtype in sparse_frame.dtypes)
    np.testing.assert_allclose(_dense_values(sparse_frame), values, equal_nan=True)


def test_gaussian_smooth_prediction_centers_raw_basis() -> None:
    """Predicting at training values reproduces fitted values after centering."""
    x = np.array([0.0, 1.0, 2.0, 4.0, 7.0, 11.0])
    y = np.array([1.0, 2.0, 0.0, 4.0, 3.0, 8.0])
    fit = fit_tprs_gcv(x, y, k=5)
    assert fit.basis_mean is not None
    np.testing.assert_allclose(fit.predict(x), fit.fitted, rtol=1e-10, atol=1e-10)


def test_overdispersed_genes_single_gene_uses_zero_chisquare_quantile() -> None:
    """R qchisq(df=0) gives zero for nonmissing log p-values."""
    counts = pd.DataFrame(
        [[1.0, 2.0, 3.0]],
        index=["gene"],
        columns=["c1", "c2", "c3"],
    )
    with np.errstate(invalid="ignore"):
        result = get_overdispersed_genes(
            counts,
            gam_k=1,
            min_adjusted_variance=0.01,
            details=True,
            verbose=False,
        )
    assert result["df"].loc["gene", "qv"] == 0.0
    assert result["df"].loc["gene", "gsf"] == pytest.approx(0.1)


def test_overdispersion_plot_marks_selected_genes_on_both_panels() -> None:
    """The adjusted-variance panel receives the same red selected points."""
    import matplotlib.pyplot as plt

    m = np.array([0.0, 1.0, 2.0])
    v = np.array([0.0, -1.0, 1.0])
    qv = np.array([0.5, 1.5, 2.5])
    fit = SimpleNamespace(predict=lambda values: values)
    try:
        _overdispersion_plot(m, v, qv, np.array([1]), fit, np.ones(3, dtype=bool), 10.0)
        axis = plt.gcf().axes[1]
        assert len(axis.collections) == 2
        np.testing.assert_allclose(axis.collections[-1].get_offsets(), [[1.0, 1.5]])
        np.testing.assert_allclose(axis.collections[-1].get_facecolors()[0, :3], [1.0, 0.0, 0.0])
    finally:
        plt.close("all")


def test_bh_adjust_explicit_n_matches_r_p_adjust() -> None:
    """Explicit n matches p.adjust(..., n=2); the default excludes missing values."""
    p_values = pd.Series([np.nan, 0.01], index=["missing", "signal"])
    assert_series_equal(
        bh_adjust(p_values),
        pd.Series([np.nan, 0.01], index=p_values.index),
    )
    assert_series_equal(
        bh_adjust(p_values, n=2),
        pd.Series([np.nan, 0.02], index=p_values.index),
    )
    assert bh_adjust(np.log(p_values), log=True, n=2).iloc[1] == pytest.approx(np.log(0.02))

"""Tests for differential expression, winsorization, and overdispersion."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal, assert_series_equal

from meringue._compat.stats import RMersenneTwister, bh_adjust, r_rank, r_set_seed
from meringue.expression import get_differential_genes, get_overdispersed_genes, winsorize


def _sparse(frame: pd.DataFrame) -> pd.DataFrame:
    """Build a zero-filled sparse DataFrame."""
    result = pd.DataFrame(index=frame.index, columns=frame.columns, dtype=float)
    for column in frame.columns:
        result[column] = pd.arrays.SparseArray(frame[column].to_numpy(dtype=float), fill_value=0.0)
    return result


def _de_fixture() -> tuple[pd.DataFrame, pd.Series]:
    """Return the fixed live-R Wilcoxon fixture with an unused level."""
    counts = pd.DataFrame(
        [
            [0, 2, 1, 1, 0, 3, 4],
            [0, 0, 1, 2, 3, 3, 4],
            [0, 1, 1, 3, 3, 3, 0],
            [1, 1, 1, np.nan, 3, 0, 4],
            [0, 1, 0, 5, 3, 0, 0],
        ],
        index=[f"gene{i}" for i in range(1, 6)],
        columns=[f"cell{i}" for i in range(1, 8)],
    )
    groups = pd.Series(
        pd.Categorical(["zeta", "zeta", "alpha", "alpha", None, "zeta", "alpha"], categories=["zeta", "unused", "alpha"]),
        index=counts.columns,
    )
    return counts, groups


def test_differential_genes_matches_live_r_with_unused_level() -> None:
    """Zero-aware ranks, signed BH results, and max.col ties match R."""
    counts, groups = _de_fixture()
    expected_zeta = pd.DataFrame(
        {
            "p.adj": [1.0, 1.0, 1.0, 1.0, 1.0],
            "Z": [0.0, -0.40145683757186301, 0.0, -0.68183050256019906, 0.0],
            "M": [-1.874469117916141, -2.7369655941662061, -1.4150374992788437, np.nan, -2.0],
            "highest": pd.array([False, False, True, pd.NA, False], dtype="boolean"),
            "fe": [2 / 3, 1 / 3, 2 / 3, 2 / 3, 1 / 3],
        },
        index=counts.index,
    )
    expected_unused = pd.DataFrame(
        {
            "p.adj": [np.nan] * 5,
            "Z": [np.nan] * 5,
            "M": [-np.inf, -np.inf, -np.inf, np.nan, -np.inf],
            "highest": pd.array([False, False, False, pd.NA, False], dtype="boolean"),
            "fe": [np.nan] * 5,
        },
        index=counts.index,
    )
    expected_alpha = pd.DataFrame(
        {
            "p.adj": [0.5, 0.34404190509354282, 1.0, 0.31657614486904295, 0.5],
            "Z": [0.0, 0.40145683757186301, 0.0, 0.47729469263127428, 0.0],
            "M": [-1.2895066171949847, -1.15200309344505, -1.4150374992788437, np.nan, -2.0],
            "highest": pd.array([True, True, False, pd.NA, True], dtype="boolean"),
            "fe": [1.0, 1.0, 2 / 3, 1.0, 1 / 3],
        },
        index=counts.index,
    )
    for source in (counts, _sparse(counts)):
        r_set_seed(2024)
        with pytest.warns(UserWarning, match="dropping missing cells"):
            actual = get_differential_genes(source, groups, verbose=False)
        assert list(actual) == ["zeta", "unused", "alpha"]
        assert_frame_equal(actual["zeta"], expected_zeta, rtol=1e-12, atol=1e-12)
        assert_frame_equal(actual["unused"], expected_unused, rtol=1e-12, atol=1e-12)
        assert_frame_equal(actual["alpha"], expected_alpha, rtol=1e-12, atol=1e-12)


def test_differential_genes_single_observation_group_errors() -> None:
    """R's sparse row subscript drops a one-cell group and then errors."""
    counts = pd.DataFrame([[0.0, 2.0], [3.0, 4.0]], index=["x", "y"], columns=["a", "b"])
    groups = pd.Series(pd.Categorical(["solo", "other"]), index=counts.columns)
    with pytest.raises(ValueError, match="at least two dimensions"):
        get_differential_genes(counts, groups, verbose=False)


def test_winsorize_type7_endpoints_matrix_and_errors() -> None:
    """Winsorization uses type-7 quantiles and preserves shape/names."""
    values = pd.Series([-10.0, -1.0, 0.0, 0.0, 1.0, 2.0, 3.0, 3.0, 20.0], name="expression")
    expected = pd.Series([-0.4, -0.4, 0.0, 0.0, 1.0, 2.0, 3.0, 3.0, 3.0], name="expression")
    assert_series_equal(winsorize(values, 0.2), expected)
    assert_series_equal(winsorize(values, 0.0), values)
    assert_series_equal(winsorize(values, 0.5), pd.Series([1.0] * 9, name="expression"))
    matrix = values.to_numpy().reshape(3, 3, order="F")
    expected_matrix = np.array([[-0.4, 0.0, 3.0], [-0.4, 1.0, 3.0], [0.0, 2.0, 3.0]])
    np.testing.assert_allclose(winsorize(matrix, 0.2), expected_matrix, rtol=0, atol=1e-15)
    with pytest.raises(ValueError, match="quantile threashold"):
        winsorize(values, -0.1)
    with pytest.raises(ValueError, match="quantile threashold"):
        winsorize(values, 0.6)
    with pytest.raises(ValueError, match="missing values"):
        winsorize(pd.Series([1.0, np.nan]), 0.1)


def _small_overdispersion_counts() -> pd.DataFrame:
    """Return the compact live-R GAM/LM fixture."""
    return pd.DataFrame(
        [
            [1, 3, 5, 6, 7, 11],
            [2, 5, 3, 6, 7, 10],
            [1, 4, 6, 5, 9, 9],
            [3, 3, 7, 7, 6, 11],
            [2, 3, 6, 6, 10, 10],
            [1, 3, 8, 6, 11, 10],
            [3, 4, 7, 6, 10, 12],
            [4, 4, 6, 8, 12, 9],
        ],
        index=[f"g{i}" for i in range(1, 9)],
        columns=[f"c{i}" for i in range(1, 7)],
        dtype=float,
    )


def test_overdispersed_genes_gam_and_lm_fallbacks() -> None:
    """Both variance-trend branches reproduce fixed live-R residuals."""
    counts = _small_overdispersion_counts()
    expected_residuals = np.array([0.17948162, -0.18080126, -0.06828407, -0.17637545, 0.06079564, 0.33743801, 0.03432812, -0.18658262])
    for kwargs in ({}, {"gam_k": 1}):
        result = get_overdispersed_genes(_sparse(counts), details=True, verbose=False, **kwargs)
        np.testing.assert_allclose(result["df"]["res"], expected_residuals, rtol=0, atol=1e-6)
        assert list(result["df"].columns) == ["m", "v", "res", "lp", "lpa", "qv", "gsf"]
        assert all(isinstance(dtype, pd.SparseDtype) for dtype in result["mat"].dtypes)
        assert result["ods"].empty
    # Seven finite genes force the LM fallback even with default gam_k.
    seven = get_overdispersed_genes(_sparse(counts.iloc[:7]), details=True, verbose=False)
    np.testing.assert_allclose(seven["df"]["res"], [0.21354208, -0.14674081, -0.05324877, -0.21522819, 0.02194291, 0.26503567, -0.08530289], rtol=0, atol=1e-6)


def test_overdispersed_genes_nonfinite_scale_factors_and_errors() -> None:
    """Constant/NA genes receive zero scale factors; empty fits fail."""
    counts = _small_overdispersion_counts()
    extra = pd.DataFrame([[0.0] * 6, [3.0] * 6, [np.nan] * 6], index=["zero", "constant", "missing"], columns=counts.columns)
    combined = pd.concat([extra, counts])
    result = get_overdispersed_genes(_sparse(combined), gam_k=1, details=True, verbose=False)
    assert result["df"].loc[["zero", "constant", "missing"], "res"].eq(-np.inf).all()
    assert result["df"].loc[["zero", "constant", "missing"], "gsf"].eq(0).all()
    assert result["mat"].loc["missing"].isna().all()
    with pytest.raises(ValueError, match="no finite genes"):
        get_overdispersed_genes(pd.DataFrame([[1.0]]), verbose=False)
    with pytest.raises(ValueError, match="no finite genes"):
        get_overdispersed_genes(pd.DataFrame(dtype=float), verbose=False)


def test_stats_helpers_match_fixed_r_streams() -> None:
    """Protect the R RNG, na.last ranking, and log-BH compatibility helpers."""
    rng = RMersenneTwister(0)
    np.testing.assert_array_equal(rng.sample(10), [9, 4, 7, 1, 2, 5, 3, 10, 6, 8])
    np.testing.assert_array_equal(RMersenneTwister(1).sample(2002, 2000)[:5], [1017, 1860, 679, 129, 930])
    np.testing.assert_allclose(r_rank(pd.Series([3.0, np.nan, 1.0, 1.0])), [3.0, 4.0, 1.5, 1.5])
    np.testing.assert_allclose(r_rank(pd.Series([3.0, np.nan, 1.0, 1.0]), na_last="keep"), [3.0, np.nan, 1.5, 1.5])
    values = pd.Series([-3.0, -2.0, -1.0, np.nan])
    expected = pd.Series([-1.9013877113318902, -1.5945348918918356, -1.0, np.nan])
    assert_series_equal(bh_adjust(values, log=True), expected)


def test_overdispersed_genes_plot_branch() -> None:
    """Both do.par settings retain the two-panel GAM diagnostic plot."""
    import matplotlib.pyplot as plt

    for do_par in (False, True):
        get_overdispersed_genes(_small_overdispersion_counts(), plot=True, do_par=do_par, verbose=False)
        assert len(plt.gcf().axes) == 2
        plt.close("all")

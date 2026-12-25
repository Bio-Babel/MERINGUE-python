"""Regression tests for the supervisor-detected correlation parity gaps."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from meringue import correlation
from meringue._compat.matrix import align_to_weight_names


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


@pytest.fixture
def weight() -> pd.DataFrame:
    names = ["a", "b", "c"]
    return pd.DataFrame(
        [[0.0, 1.0, 0.0], [1.0, 0.0, 1.0], [0.0, 1.0, 0.0]],
        index=names,
        columns=names,
    )


def _positional_scc(x, y, weight: pd.DataFrame) -> float:
    """Independent scalar implementation of the R positional SCC formula."""
    xv = np.asarray(x, dtype=float)
    yv = np.asarray(y, dtype=float)
    w = np.asarray(weight, dtype=float)
    sums = w.sum(axis=1)
    sums[sums == 0] = 1
    w = w / sums[:, None]
    dx = xv - np.nanmean(xv)
    dy = yv - np.nanmean(yv)
    cv1 = dx[:, None] * dy[None, :]
    cv2 = dy[:, None] * dx[None, :]
    cv1[np.isnan(cv1)] = 0
    cv2[np.isnan(cv2)] = 0
    cv = np.nansum(w * (cv1 + cv2))
    variance = np.sqrt(np.nansum(dx**2) * np.nansum(dy**2))
    return float((len(xv) / w.sum()) * (cv / variance) / 2.0)


@pytest.mark.parametrize("alternative", ["less", "greater", "two.sided"])
def test_gap12_negative_sd_returns_nan(alternative: str) -> None:
    assert np.isnan(correlation.get_pv(1.0, 0.0, -1.0, alternative))


def test_gap12_negative_sd_only_invalidates_its_vector_element() -> None:
    actual = correlation.get_pv(
        np.array([-1.0, 0.0, 0.0]),
        0.0,
        np.array([1.0, -1.0, 0.0]),
        "less",
    )
    np.testing.assert_allclose(actual, [0.15865525393145707, np.nan, 1.0], equal_nan=True)


@pytest.mark.parametrize(
    ("raw", "canonical"),
    [
        (None, "two.sided"),
        ("t", "two.sided"),
        ("tw", "two.sided"),
        ("l", "less"),
        ("g", "greater"),
        ("gr", "greater"),
    ],
)
def test_gap13_match_arg_accepts_null_and_unique_prefixes(raw, canonical: str) -> None:
    assert correlation._validate_alternative(raw) == canonical
    expected = correlation.get_pv(1.0, 0.0, 1.0, canonical)
    assert correlation.get_pv(1.0, 0.0, 1.0, raw) == pytest.approx(expected)


@pytest.mark.parametrize("invalid", ["", "x", "lesser", "gx", 1])
def test_gap13_invalid_or_nonunique_alternative_still_errors(invalid) -> None:
    with pytest.raises(ValueError, match="must be one of"):
        correlation.get_pv(1.0, 0.0, 1.0, invalid)


def test_gap14_scalar_obs_with_vector_ei_errors() -> None:
    with pytest.raises(ValueError, match="condition has length > 1"):
        correlation.get_pv(0.0, [0.0, 1.0], 1.0, "two.sided")


def test_gap14_vector_obs_with_scalar_ei_still_errors() -> None:
    with pytest.raises(ValueError, match="condition has length > 1"):
        correlation.get_pv([0.0, 1.0], 0.0, 1.0, "two.sided")


@pytest.mark.parametrize(("obs", "ei"), [(np.nan, 0.0), (0.0, np.nan), ([np.nan], [0.0])])
def test_gap14_one_element_missing_condition_errors(obs, ei) -> None:
    with pytest.raises(ValueError, match="missing value where TRUE/FALSE needed"):
        correlation.get_pv(obs, ei, 1.0, "two.sided")


def test_gap14_scalar_two_sided_and_vector_one_sided_behavior_is_preserved() -> None:
    assert correlation.get_pv(-1.0, 0.0, 1.0, "tw") == pytest.approx(0.31731050786291415)
    actual = correlation.get_pv(np.array([-1.0, 1.0]), 0.0, 1.0, "greater")
    np.testing.assert_allclose(actual, [0.8413447460685429, 0.15865525393145707])


def test_gap15_duplicate_names_use_first_occurrence_and_preserve_length() -> None:
    weight = pd.DataFrame(np.eye(2), index=["b", "a"], columns=["b", "a"])
    vector = pd.Series([10.0, 20.0, 30.0], index=["a", "a", "b"])
    actual = align_to_weight_names(vector, weight)
    np.testing.assert_array_equal(actual, [30.0, 10.0])
    assert len(actual) == len(weight)


def test_gap15_strict_alignment_still_rejects_missing_and_unnamed_vectors() -> None:
    weight = pd.DataFrame(np.eye(2), index=["a", "b"], columns=["a", "b"])
    with pytest.raises(ValueError, match="do not agree"):
        align_to_weight_names(pd.Series([1.0], index=["a"]), weight)
    with pytest.raises(ValueError, match="do not agree"):
        align_to_weight_names(pd.Series([1.0, 2.0]), weight)


def test_gap15_nonstrict_alignment_substitutes_na_for_unmatched_names() -> None:
    weight = pd.DataFrame(np.eye(3), index=["a", "b", "c"], columns=["a", "b", "c"])
    vector = pd.Series([1.0, 2.0], index=["a", "b"])
    np.testing.assert_allclose(align_to_weight_names(vector, weight, strict=False), [1.0, 2.0, np.nan], equal_nan=True)


def test_gap16_spatial_cross_cor_validates_only_x_names(weight: pd.DataFrame) -> None:
    x = pd.Series([1.0, 2.0, 4.0], index=["a", "b", "c"])
    y = pd.Series([3.0, 2.0, 99.0], index=["a", "b", "b"])
    expected = _positional_scc(x, [3.0, 2.0, np.nan], weight)
    assert correlation.spatial_cross_cor(x, y, weight) == pytest.approx(expected)
    with pytest.raises(ValueError, match="do not agree"):
        correlation.spatial_cross_cor(pd.Series([1.0, 2.0, 3.0], index=["a", "b", "d"]), pd.Series([1.0, 2.0, 3.0], index=["a", "b", "d"]), weight)


def test_gap16_spatial_cross_cor_y_uses_first_duplicate_name() -> None:
    names = ["a", "b", "c"]
    weight = pd.DataFrame([[0.0, 1.0, 0.0], [1.0, 0.0, 1.0], [0.0, 1.0, 0.0]], index=names, columns=names)
    x = pd.Series([1.0, 2.0, 4.0], index=names)
    y = pd.Series([9.0, 3.0, 2.0], index=["a", "a", "b"])
    expected = _positional_scc(x, [9.0, 2.0, np.nan], weight)
    assert correlation.spatial_cross_cor(x, y, weight) == pytest.approx(expected)


def test_gap16_unnamed_y_produces_na_not_a_name_error(weight: pd.DataFrame) -> None:
    x = pd.Series([1.0, 2.0, 4.0], index=["a", "b", "c"])
    assert np.isnan(correlation.spatial_cross_cor(x, pd.Series([1.0, 2.0, 4.0]), weight))


def test_gap17_zero_by_zero_scc_matrix_is_accepted() -> None:
    mat = pd.DataFrame(index=[], columns=[])
    weight = pd.DataFrame(index=[], columns=[])
    actual = correlation.spatial_cross_cor_matrix(mat, weight)
    assert isinstance(actual, pd.DataFrame)
    assert actual.shape == (0, 0)
    numpy_actual = correlation.spatial_cross_cor_matrix(np.empty((0, 0)), np.empty((0, 0)))
    assert numpy_actual.shape == (0, 0)


def test_gap17_nonempty_unnamed_matrix_still_errors(weight: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="do not agree"):
        correlation.spatial_cross_cor_matrix(pd.DataFrame([[1.0, 2.0, 3.0]]), weight)


def test_gap18_moran_plot_maps_r_hist_arguments(weight: pd.DataFrame) -> None:
    z = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0], index=["a", "b", "c", "d", "e"])
    w = pd.DataFrame(
        [[0.0, 1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 1.0, 0.0, 0.0], [0.0, 1.0, 0.0, 1.0, 0.0], [0.0, 0.0, 1.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0, 0.0]],
        index=z.index,
        columns=z.index,
    )
    correlation.moran_permutation_test(
        z,
        w,
        n=20,
        plot=True,
        main="Moran null",
        xlab="statistic",
        ylab="count",
        col="red",
        lwd=2,
        **{"include.lowest": False, "warn.unused": False},
    )
    axis = plt.gca()
    assert axis.get_title() == "Moran null"
    assert axis.get_xlabel() == "statistic"
    assert axis.get_ylabel() == "count"
    assert plt.gcf()._suptitle.get_text().startswith("p =")
    assert axis.patches
    assert axis.patches[0].get_linewidth() == 2


def test_gap18_random_label_plot_rejects_duplicate_breaks(weight: pd.DataFrame) -> None:
    x = pd.Series([1.0, 2.0, 4.0], index=weight.index)
    y = pd.Series([4.0, 3.0, 2.0], index=weight.index)
    # R calls hist(bg, breaks=n/10, ...), so a forwarded breaks is a
    # duplicate formal argument rather than a histogram-bin hint.
    with pytest.raises(TypeError, match="multiple values.*breaks"):
        correlation.spatial_cross_cor_test(
            x, y, weight, n=20, plot=True, breaks=2,
        )


def test_gap18_toroidal_plot_supports_labels(weight: pd.DataFrame, monkeypatch: pytest.MonkeyPatch) -> None:
    import meringue.spatial as spatial

    monkeypatch.setattr(spatial, "get_spatial_neighbors", lambda pos: weight.copy())
    monkeypatch.setattr("meringue._compat.toroidal.rtor_shift", lambda pos, k, seed: pos)
    x = pd.Series([1.0, 2.0, 4.0], index=weight.index)
    y = pd.Series([4.0, 3.0, 2.0], index=weight.index)
    pos = pd.DataFrame({"x": [0.0, 1.0, 0.0], "y": [0.0, 0.0, 1.0]}, index=weight.index)
    correlation.spatial_cross_cor_tor_test(
        x, y, pos, n=20, plot=True, main="Toroidal null", labels=True,
    )
    axis = plt.gca()
    assert axis.get_title() == "Toroidal null"
    assert len(axis.patches) == 2
    assert axis.texts


def test_gap18_unknown_plot_kwargs_are_silently_ignored(weight: pd.DataFrame) -> None:
    import warnings

    x = pd.Series([1.0, 2.0, 4.0], index=weight.index)
    y = pd.Series([4.0, 3.0, 2.0], index=weight.index)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        correlation.spatial_cross_cor_test(x, y, weight, n=20, plot=True, not_a_hist_arg=1)
    assert not [warning for warning in caught if "not used" in str(warning.message)]


@pytest.mark.parametrize("bad", [0, -1, 0.9, "0", "foo", None, np.nan, np.inf, 2**31])
def test_gap19_all_permutation_tests_validate_ncores(bad, weight: pd.DataFrame) -> None:
    x = pd.Series([1.0, 2.0, 4.0], index=weight.index)
    y = pd.Series([4.0, 3.0, 2.0], index=weight.index)
    with pytest.raises(ValueError, match="mc.cores"):
        correlation.moran_permutation_test(x, weight, n=0, ncores=bad)
    with pytest.raises(ValueError, match="mc.cores"):
        correlation.spatial_cross_cor_test(x, y, weight, n=0, ncores=bad)
    with pytest.raises(ValueError, match="mc.cores"):
        correlation.spatial_cross_cor_tor_test(x, y, pd.DataFrame(), n=0, ncores=bad)


def test_gap19_ncores_uses_r_integer_coercion(weight: pd.DataFrame) -> None:
    assert correlation._validate_ncores(1.9) == 1
    assert correlation._validate_ncores("2") == 2
    assert correlation._validate_ncores(True) == 1
    with pytest.raises(ValueError, match="mc.cores"):
        correlation._validate_ncores("2.5")
    x = pd.Series([1.0, 2.0, 4.0], index=weight.index)
    y = pd.Series([4.0, 3.0, 2.0], index=weight.index)
    assert correlation.spatial_cross_cor_test(x, y, weight, n=0, ncores="2") == 1.0


def test_gap20_signed_lisa_propagates_any_aligned_na(weight: pd.DataFrame) -> None:
    x = pd.Series([1.0, np.nan, 4.0], index=weight.index)
    actual = correlation.signed_lisa(x, weight)
    assert actual.isna().all()


def test_gap20_signed_lisa_uses_sample_standard_deviation(weight: pd.DataFrame) -> None:
    x = pd.Series([1.0, 2.0, 4.0], index=weight.index)
    lisa = correlation.lisa_test(x, weight)
    values = x.to_numpy(dtype=float)
    expected = np.sign((values - np.mean(values)) / np.std(values, ddof=1)) * lisa["observed"].to_numpy()
    pd.testing.assert_series_equal(
        correlation.signed_lisa(x, weight),
        pd.Series(expected, index=weight.index),
        check_names=False,
    )


def test_gap21_integer_groups_are_positional_for_range_index(weight: pd.DataFrame) -> None:
    weight4 = pd.DataFrame(
        [[0.0, 1.0, 0.0, 0.0], [1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 1.0], [0.0, 0.0, 1.0, 0.0]],
        index=list("abcd"),
        columns=list("abcd"),
    )
    x = pd.Series([1.0, 2.0, 3.0, 4.0])
    y = pd.Series([4.0, 3.0, 2.0, 1.0])
    expected = _positional_scc([1.0, np.nan, 3.0, np.nan], [np.nan, 3.0, np.nan, 1.0], weight4)
    assert correlation.inter_cell_type_spatial_cross_cor(x, y, [1, 3], [2, 4], weight4) == pytest.approx(expected)


def test_gap21_integer_groups_remain_positional_with_named_index(weight: pd.DataFrame) -> None:
    weight4 = pd.DataFrame(
        [[0.0, 1.0, 0.0, 0.0], [1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 1.0], [0.0, 0.0, 1.0, 0.0]],
        index=list("abcd"),
        columns=list("abcd"),
    )
    x = pd.Series([1.0, 2.0, 3.0, 4.0], index=list("abcd"))
    y = pd.Series([4.0, 3.0, 2.0, 1.0], index=list("abcd"))
    expected = _positional_scc([1.0, np.nan, 3.0, np.nan], [np.nan, 3.0, np.nan, 1.0], weight4)
    assert correlation.inter_cell_type_spatial_cross_cor(x, y, [1, 3], [2, 4], weight4) == pytest.approx(expected)


def test_gap21_character_groups_mask_only_first_duplicate_name(weight: pd.DataFrame) -> None:
    weight4 = pd.DataFrame(
        [[0.0, 1.0, 0.0, 0.0], [1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 1.0], [0.0, 0.0, 1.0, 0.0]],
        index=["a", "a", "b", "c"],
        columns=["a", "a", "b", "c"],
    )
    x = pd.Series([1.0, 2.0, 3.0, 4.0], index=["a", "a", "b", "c"])
    y = pd.Series([4.0, 3.0, 2.0, 1.0], index=["a", "a", "b", "c"])
    expected = _positional_scc([np.nan, 2.0, 3.0, 4.0], [4.0, 3.0, np.nan, 1.0], weight4)
    assert correlation.inter_cell_type_spatial_cross_cor(x, y, ["b"], ["a"], weight4) == pytest.approx(expected)


def test_gap22_inter_cell_type_scc_never_realigns_to_weight_names() -> None:
    x = pd.Series([0.1257302210933933, -0.1321048632913019, 0.6404226504432821], index=["a", "b", "c"])
    y = pd.Series([0.10490011715303971, -0.535669373161111, 0.36159505490948474], index=["a", "b", "c"])
    weight = pd.DataFrame(
        [
            [1.3040000451301372, 0.9470809631292422, -0.7037352358069926],
            [-1.2654214710460525, -0.6232744625373522, 0.0413259793472436],
            [-2.3250307746388343, -0.21879166393254573, -1.2459109472530652],
        ],
        index=["c", "a", "b"],
        columns=["c", "a", "b"],
    )
    positional = _positional_scc(x, y, weight)
    realigned = _positional_scc(x.loc[weight.index], y.loc[weight.index], weight)
    assert positional != pytest.approx(realigned)
    assert correlation.inter_cell_type_spatial_cross_cor(x, y, [], [], weight) == pytest.approx(positional)
    assert correlation.spatial_cross_cor(x, y, weight) == pytest.approx(realigned)

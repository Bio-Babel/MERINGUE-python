"""Regression tests for supervisor-identified spatial/neighbor parity gaps."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pandas.testing as pdt
import pytest

from meringue import correlation, neighbors, plotting, spatial
from meringue._compat._dtc_impl import cutreeHybrid
from meringue._compat._dtc_r import get_merges


def test_mnn_rejects_excluded_positions_during_final_reorder() -> None:
    pos = pd.DataFrame(
        {"x": [0.0, 1.0, 2.0, 3.0, 100.0], "y": [0.0, 0.0, 0.0, 0.0, 100.0]},
        index=["a", "b", "c", "d", "excluded"],
    )
    # R constructs only the four-cell union, then adj[rownames(pos),] fails.
    with pytest.raises(ValueError, match="subscript out of bounds"):
        neighbors.get_mnn(["a", "c"], ["b", "d"], pos, k=1)


def test_mnn_ignores_nonfinite_unselected_search_positions_but_reorder_fails() -> None:
    pos = pd.DataFrame(
        {"x": [0.0, 1.0, 2.0, 3.0, np.nan], "y": [0.0, 0.0, 0.0, 0.0, np.inf]},
        index=["a", "b", "c", "d", "unselected"],
    )
    with pytest.raises(ValueError, match="subscript out of bounds"):
        neighbors.get_mnn(["a", "b"], ["c", "d"], pos, k=1)


def test_bnn_ignores_nonfinite_unselected_positions() -> None:
    pos = pd.DataFrame(
        {"x": [0.0, 1.0, 2.0, 3.0, np.nan], "y": [0.0, 0.0, 0.0, 0.0, np.inf]},
        index=["a", "b", "c", "d", "unselected"],
    )

    result = neighbors.get_bnn(["a", "b"], ["c", "d"], pos, k=1)

    assert result.loc["unselected"].eq(0).all()
    assert result["unselected"].eq(0).all()


def test_cross_layer_binds_coordinates_positionally_with_first_labels() -> None:
    layer_a = pd.DataFrame(
        [[0.0, 0.0], [0.1, 0.0]], index=["a", "b"], columns=["x", "y"]
    )
    layer_b = pd.DataFrame(
        [[0.0, 10.0], [0.0, 10.1]], index=["c", "d"], columns=["y", "x"]
    )
    positional_b = pd.DataFrame(
        [[0.0, 10.0], [0.0, 10.1]], index=["c", "d"], columns=["x", "y"]
    )
    expected_pair = neighbors.get_mnn(
        layer_a.index, layer_b.index, pd.concat([layer_a, positional_b]), k=1
    )

    result = neighbors.get_cross_layer_neighbors([layer_a, layer_b], k=1)
    block = ["a", "b", "c", "d"]

    pdt.assert_frame_equal(result.loc[block, block], expected_pair)


def test_cross_layer_rejects_different_column_counts() -> None:
    layer_a = pd.DataFrame([[0.0, 0.0]], index=["a"], columns=["x", "y"])
    layer_b = pd.DataFrame(
        [[1.0, 1.0, 1.0]], index=["b"], columns=["x", "y", "z"]
    )

    with pytest.raises(ValueError, match="columns"):
        neighbors.get_cross_layer_neighbors([layer_a, layer_b], k=1)


def test_inter_cell_type_weight_singleton_overlays_use_coordinate_columns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pos = pd.DataFrame(
        [[1.0, 2.0], [10.0, 20.0]],
        index=["a", "b"],
        columns=["x", "y"],
    )
    weight = pd.DataFrame(0.0, index=pos.index, columns=pos.index)
    calls: list[tuple[np.ndarray, np.ndarray, str]] = []

    class Axes:
        def scatter(self, x: np.ndarray, y: np.ndarray, **kwargs: object) -> None:
            calls.append((x, y, str(kwargs["color"])))

    axes = Axes()
    monkeypatch.setattr(plotting, "plot_network", lambda *args, **kwargs: axes)

    neighbors.get_inter_cell_type_weight(["a"], ["b"], weight, pos, plot=True)

    assert [call[2] for call in calls] == ["blue", "green"]
    np.testing.assert_array_equal(calls[0][0], [10.0])
    np.testing.assert_array_equal(calls[0][1], [20.0])
    np.testing.assert_array_equal(calls[1][0], [1.0])
    np.testing.assert_array_equal(calls[1][1], [2.0])


def test_spatial_patterns_bh_excludes_missing_before_counting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mat = pd.DataFrame([[0.0, 1.0], [1.0, 0.0]], index=["g1", "g2"], columns=["c1", "c2"])
    weight = pd.DataFrame(np.eye(2), index=mat.columns, columns=mat.columns)
    monkeypatch.setattr(
        spatial,
        "get_spatial_patterns_c",
        lambda *args: np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]),
    )
    pvalues = iter([np.nan, 0.01])
    monkeypatch.setattr(correlation, "get_pv", lambda *args: next(pvalues))

    result = spatial.get_spatial_patterns(mat, weight, verbose=False)

    assert np.isnan(result.loc["g1", "p.adj"])
    assert result.loc["g2", "p.adj"] == pytest.approx(0.01)


def _filter_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    mat = pd.DataFrame(
        [[0.0, 1.0], [1.0, 0.0], [0.5, 0.5]],
        index=["na_lisa", "kept", "rejected"],
        columns=["c1", "c2"],
    )
    results = pd.DataFrame(
        {"p.value": [0.01, 0.01, 0.01], "p.adj": [0.01, 0.01, 0.01]},
        index=mat.index,
    )
    weight = pd.DataFrame(np.eye(2), index=mat.columns, columns=mat.columns)
    return mat, results, weight


def test_filter_spatial_patterns_propagates_lisa_na_in_both_modes(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    mat, results, weight = _filter_inputs()
    lisa_pvalues = {
        "na_lisa": [0.01, np.nan],
        "kept": [0.01, 0.2],
        "rejected": [0.2, 0.2],
    }
    monkeypatch.setattr(
        correlation,
        "lisa_test",
        lambda gene, w: pd.DataFrame({"p.value": lisa_pvalues[gene.name]}, index=w.index),
    )

    names = spatial.filter_spatial_patterns(
        mat, results, weight, min_percent_cells=0.1, verbose=True
    )
    details = spatial.filter_spatial_patterns(
        mat, results, weight, min_percent_cells=0.1, verbose=False, details=True
    )

    assert pd.isna(names.iloc[0])
    assert names.iloc[1] == "kept"
    assert pd.isna(details.index[0])
    assert details.index[1] == "kept"
    assert details.iloc[0].isna().all()
    assert details.loc["kept", "minPercentCells"] == pytest.approx(0.5)
    assert "cells: NA" in capsys.readouterr().out


@pytest.mark.parametrize("details", [False, True])
def test_filter_spatial_patterns_zero_thresholds_match_r_modes(
    monkeypatch: pytest.MonkeyPatch, details: bool
) -> None:
    mat, results, weight = _filter_inputs()

    def unexpected_lisa(*args: object) -> None:
        raise AssertionError("LISA should be skipped when both thresholds are zero")

    monkeypatch.setattr(correlation, "lisa_test", unexpected_lisa)
    if details:
        with pytest.raises(ValueError, match="object 'lisa' not found"):
            spatial.filter_spatial_patterns(
                mat, results, weight, alpha=0, min_percent_cells=0,
                verbose=False, details=True,
            )
    else:
        result = spatial.filter_spatial_patterns(
            mat, results, weight, alpha=0, min_percent_cells=0,
            verbose=False, details=False,
        )
        assert result.empty


def test_filter_spatial_patterns_empty_details_omits_lisa_column() -> None:
    mat, results, weight = _filter_inputs()
    results["p.adj"] = 0.5

    result = spatial.filter_spatial_patterns(
        mat, results, weight, verbose=False, details=True
    )

    assert result.empty
    assert "minPercentCells" not in result.columns


def test_dynamic_tree_merge_codes_distinguish_leaves_and_internal_nodes() -> None:
    linkage = np.array(
        [
            [0, 1, 0.1, 2],
            [2, 3, 0.2, 2],
            [4, 5, 0.3, 4],
            [6, 7, 0.4, 5],
        ],
        dtype=float,
    )

    np.testing.assert_array_equal(
        get_merges(linkage), [[-1, -2], [-3, -4], [-5, 1], [2, 3]]
    )


def test_dynamic_tree_default_pam_stage_checks_last_real_cluster() -> None:
    linkage = np.array(
        [
            [0, 1, 0.1, 2],
            [2, 3, 0.1, 2],
            [4, 5, 100.0, 3],
            [6, 7, 100.0, 5],
        ],
        dtype=float,
    )
    distances = np.full((5, 5), 10.0)
    np.fill_diagonal(distances, 0.0)
    for i, j in [(0, 1), (2, 3)]:
        distances[i, j] = distances[j, i] = 0.2
    for i in [2, 3]:
        distances[4, i] = distances[i, 4] = 0.1

    result = cutreeHybrid(
        linkage,
        distances,
        cutHeight=0.5,
        minClusterSize=0,
        deepSplit=0,
        pamRespectsDendro=False,
        respectSmallClusters=False,
        maxPamDist=0,
        verbose=0,
    )

    # Live R at cutHeight=.5 relabels the largest PAM-assigned cluster first.
    np.testing.assert_array_equal(result["labels"], [2, 2, 1, 1, 1])

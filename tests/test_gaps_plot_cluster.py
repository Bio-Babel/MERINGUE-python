"""Regression coverage for supervisor-detected plot/cluster parity gaps 23-33."""

from __future__ import annotations

from matplotlib.colors import to_rgba
import igraph as ig
import matplotlib
import numpy as np
import pandas as pd
import pytest
from matplotlib.colors import to_rgba

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from meringue import clustering, plotting
from meringue._compat.colors import color_ramp_palette, map2col
from meringue.app import make_app


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def facecolors(axis) -> np.ndarray:
    return axis.collections[0].get_facecolors()


def test_signed_lisa_plot_uses_observed_and_one_expression_order_sign(monkeypatch):
    # Weight-order signs are [-, +, +, -], expression-order signs are [+, -, -, +].
    # Signing in weight order first would cancel all four scores.
    expression_order = pd.Index(["a", "b", "c", "d"])
    weight_order = pd.Index(["b", "d", "a", "c"])
    gexp = pd.Series([2.0, 0.0, 1.0, 3.0], index=expression_order)
    weight = pd.DataFrame(np.eye(4), index=weight_order, columns=weight_order)
    observed = pd.DataFrame({"observed": [10.0, 20.0, 30.0, 40.0]}, index=weight_order)
    calls = []
    captured = {}

    def fake_lisa_test(values, adjacency):
        calls.append((values, adjacency))
        return observed

    def fake_embedding(pos, **kwargs):
        captured.update(kwargs)
        return "axis"

    monkeypatch.setattr("meringue.correlation.lisa_test", fake_lisa_test)
    monkeypatch.setattr(plotting, "plot_embedding", fake_embedding)
    assert plotting.signed_lisa_plot(gexp, pd.DataFrame(index=expression_order), weight) == "axis"
    assert len(calls) == 1 and calls[0] == (gexp, weight)
    expected = pd.Series([10.0, -20.0, -30.0, 40.0], index=expression_order)
    pd.testing.assert_series_equal(captured["colors"], expected, check_names=False)


def test_make_app_defers_main_conflict_until_rendering_and_allows_cex():
    pos = pd.DataFrame({"x": [0, 1, 2], "y": [2, 1, 0]}, index=list("abc"))
    gexp = pd.DataFrame([[1, 2, 4], [2, 4, 8]], index=["g1", "g2"], columns=pos.index)
    results = pd.DataFrame({"p.value": [0.1]}, index=["g1"])
    # Noninteractive R accepts ... during construction; the duplicate main
    # only fails if the inner reactive plot is actually rendered.
    app = make_app(pos, gexp, results, "Explorer", main="override")
    with pytest.raises(TypeError, match="multiple actual arguments"):
        app._meringue["draw"]([0])
    app = make_app(pos, gexp, results, "Explorer", cex=2)
    figure = app._meringue["draw"]([0])
    assert figure.axes[0].get_title() == "g1"
    np.testing.assert_allclose(figure.axes[0].collections[0].get_sizes(), [(2 * 12) ** 2])


@pytest.mark.filterwarnings("ignore:provided cluster vector")
def test_plot_embedding_numeric_colors_keep_input_order_and_reject_only_short_vectors():
    emb = pd.DataFrame({"x": [0, 1, 2], "y": [2, 1, 0]}, index=list("abc"))
    numeric = pd.Series([0.0, 2.0, 4.0], index=list("cab"))
    palette = color_ramp_palette(["blue", "grey", "red"])(5)
    expected = map2col(numeric, pal=palette, limits=(0, 4))
    axis = plotting.plot_embedding(emb, colors=numeric, gradient_palette=palette, zlim=(0, 4), show=False)
    np.testing.assert_allclose(facecolors(axis), np.asarray([to_rgba(color, 0.4) for color in expected]))
    longer = pd.concat([numeric, numeric.iloc[:1]])
    longer.index = ["c", "a", "b", "outside"]
    axis = plotting.plot_embedding(emb, colors=longer, gradient_palette=palette, zlim=(0, 4), show=False)
    np.testing.assert_allclose(facecolors(axis), np.asarray([to_rgba(color, 0.4) for color in expected]))
    with pytest.raises(ValueError, match="'names' attribute"):
        plotting.plot_embedding(emb, colors=numeric.iloc[:2], gradient_palette=palette, show=False)


@pytest.mark.parametrize("categorical", [False, True])
def test_plot_embedding_preserves_group_levels_outside_embedding(categorical):
    emb = pd.DataFrame({"x": [0, 1], "y": [1, 0]}, index=["b", "a"])
    groups = pd.Series(["C", "B", "A"], index=["outside", "b", "a"])
    if categorical:
        groups = pd.Series(pd.Categorical(groups, categories=["C", "B", "A", "unused"]), index=groups.index)
    axis = plotting.plot_embedding(
        emb,
        groups=groups,
        group_level_colors=["blue", "green", "red", "black"],
        show_legend=True,
        show=False,
    )
    expected_colors = ["green", "red"] if categorical else ["green", "blue"]
    np.testing.assert_allclose(facecolors(axis), np.asarray([to_rgba(color, 0.4) for color in expected_colors]))
    expected_levels = ["C", "B", "A", "unused"] if categorical else ["A", "B", "C"]
    assert [text.get_text() for text in axis.get_legend().get_texts()] == expected_levels


@pytest.mark.parametrize("values", [[0.0, np.nan, 2.0], [np.nan, np.nan, 0.0]])
def test_plot_embedding_default_gradient_errors_only_when_all_is_na(values):
    emb = pd.DataFrame({"x": [0, 1, 2], "y": [0, 1, 2]}, index=list("abc"))
    colors = pd.Series(values, index=emb.index)
    with pytest.raises(ValueError, match="missing value where TRUE/FALSE needed"):
        plotting.plot_embedding(emb, colors=colors, show=False)


def test_plot_embedding_default_gradient_negative_value_resolves_na_condition():
    emb = pd.DataFrame({"x": [0, 1, 2], "y": [0, 1, 2]}, index=list("abc"))
    # R's all(c(FALSE, NA, TRUE)) is FALSE, selecting the blue gradient;
    # map2col then assigns its lightgrey NA color.
    axis = plotting.plot_embedding(
        emb, colors=pd.Series([-1.0, np.nan, 2.0], index=emb.index), show=False
    )
    np.testing.assert_allclose(
        facecolors(axis)[1, :3], to_rgba("lightgrey")[:3]
    )
    assert not np.allclose(facecolors(axis)[0, :3], to_rgba("red")[:3])


def test_plot_network_per_point_colors_follow_reordered_positions():
    pos = pd.DataFrame({"x": [0, 1, 2], "y": [2, 1, 0]}, index=list("abc"))
    adj = pd.DataFrame(np.zeros((3, 3)), index=list("bac"), columns=list("bac"))
    axis = plotting.plot_network(pos, adj, col=["red", "green", "blue"], show=False)
    np.testing.assert_allclose(facecolors(axis), np.asarray([to_rgba(color) for color in ["red", "green", "blue"]]))
    for invalid, expected in (
        (["red", "blue"], ["red", "blue", "red"]),
        (["red", "blue", "green", "black"], ["red", "blue", "green"]),
    ):
        axis = plotting.plot_network(pos, adj, col=invalid, show=False)
        np.testing.assert_allclose(facecolors(axis), np.asarray([to_rgba(color) for color in expected]))
    scalar = plotting.plot_network(pos, adj, col="grey", show=False)
    np.testing.assert_allclose(facecolors(scalar), np.asarray([[190 / 255] * 3 + [1.0]]))
    recycled = plotting.plot_network(pos, adj, col=["grey"], show=False)
    np.testing.assert_allclose(facecolors(recycled), np.tile(np.asarray([[190 / 255] * 3 + [1.0]]), (3, 1)))


def test_plot_network_cex_overrides_one_effective_marker_size():
    pos = pd.DataFrame({"x": [0, 1], "y": [1, 0]}, index=["a", "b"])
    adj = pd.DataFrame(np.zeros((2, 2)), index=pos.index, columns=pos.index)
    default = plotting.plot_network(pos, adj, show=False)
    np.testing.assert_allclose(default.collections[0].get_sizes(), [144.0])
    overridden = plotting.plot_network(pos, adj, cex=2.5, show=False)
    np.testing.assert_allclose(overridden.collections[0].get_sizes(), [(2.5 * 12) ** 2])


def test_plot_network_3d_per_point_and_scalar_colors():
    pos = pd.DataFrame([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], index=list("abcd"), columns=list("xyz"))
    adj = pd.DataFrame(np.zeros((4, 4)), index=pos.index, columns=pos.index)
    figure = plotting.plot_network_3d(pos, adj, col=["red", "green", "blue", "grey"])
    np.testing.assert_allclose(figure.data[0].marker.color, np.asarray([to_rgba(color)[:3] for color in ["red", "green", "blue", [190 / 255] * 3]]))
    scalar = plotting.plot_network_3d(pos, adj, col="grey")
    np.testing.assert_allclose(scalar.data[0].marker.color, np.asarray([190 / 255] * 3))
    recycled = plotting.plot_network_3d(pos, adj, col=["grey"])
    np.testing.assert_allclose(recycled.data[0].marker.color, np.tile(np.asarray([190 / 255] * 3), (4, 1)))
    recycled_short = plotting.plot_network_3d(pos, adj, col=["red", "blue"])
    np.testing.assert_allclose(
        recycled_short.data[0].marker.color,
        np.asarray([to_rgba(color)[:3] for color in ["red", "blue", "red", "blue"]]),
    )


def spatial_fixture(monkeypatch):
    pcs = pd.DataFrame({"PC1": [0.0, 1.0, 2.0]}, index=["p0", "p1", "p2"])
    indices = np.asarray([[0, 1], [1, 2], [2, 1]], dtype=np.int64)
    monkeypatch.setattr(clustering, "_nearest_neighbors", lambda pcs, k, verbose: (indices, np.zeros_like(indices, dtype=float)))
    return pcs, indices


def test_spatial_clusters_use_all_distances(monkeypatch):
    pcs, _ = spatial_fixture(monkeypatch)
    weight = pd.DataFrame(
        [[0, 1, 0], [0, 0, 1], [0, 0, 0]],
        index=list("abc"), columns=list("abc"), dtype=float,
    )
    result = clustering.get_spatially_informed_clusters(
        pcs, weight, 2, method=lambda graph: np.zeros(graph.vcount(), dtype=np.int64), verbose=True, details=True,
    )
    # R's default distances mode is "all": c->b is reachable as b->c,
    # so both directed KNN entries have distance 1 and simplify to weight 3.
    edges = {tuple(sorted(edge)): value for edge, value in zip(result["g"].get_edgelist(), result["g"].es["weight"], strict=True)}
    assert edges == {(0, 1): pytest.approx(1.5), (1, 2): pytest.approx(3.0)}


def test_spatial_clusters_resolve_permuted_row_and_column_labels(monkeypatch):
    pcs, _ = spatial_fixture(monkeypatch)
    weight = pd.DataFrame(
        [[0, 0, 1], [1, 0, 0], [0, 1, 0]],
        index=list("cab"), columns=list("bca"), dtype=float,
    )
    captured = {}
    original = clustering.graph_from_knn

    def capture(indices, distances, **kwargs):
        captured["edge_weights"] = kwargs["edge_weights"].copy()
        return original(indices, distances, **kwargs)

    monkeypatch.setattr(clustering, "graph_from_knn", capture)
    clustering.get_spatially_informed_clusters(
        pcs, weight, 2, method=lambda graph: np.zeros(graph.vcount(), dtype=np.int64),
    )
    expected = np.asarray([[2.0, 2.0], [2.0, 2.0], [2.0, 1.5]])
    np.testing.assert_allclose(captured["edge_weights"], expected)
    misaligned = weight.rename(index={"c": "absent"})
    with pytest.raises(ValueError, match="invalid vertex names"):
        clustering.get_spatially_informed_clusters(
            pcs, misaligned, 2, method=lambda graph: np.zeros(graph.vcount(), dtype=np.int64),
        )


def test_cluster_uses_stored_community_modularity_and_recomputes_membership_only():
    graph = ig.Graph(n=6, edges=[(0, 1), (1, 2), (3, 4), (4, 5)], directed=False)
    graph.es["weight"] = [1.0] * 4
    pcs = pd.DataFrame({"PC1": range(6)}, index=list("abcdef"))
    captured = {}

    def louvain_resolution_two(current):
        result = current.community_multilevel(weights="weight", resolution=2)
        captured["result"] = result
        return result

    details = clustering._cluster(pcs, graph, method=louvain_resolution_two, verbose=True, details=True)
    result = captured["result"]
    assert details["mod"] == result.modularity == pytest.approx(0.0, abs=1e-15)
    assert graph.modularity(result.membership, weights="weight", resolution=1) == pytest.approx(0.5)
    membership_only = clustering._cluster(
        pcs, graph, method=lambda current: result.membership, verbose=True, details=True,
    )
    assert membership_only["mod"] == pytest.approx(0.5)

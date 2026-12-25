"""Differential tests for MERINGUE plotting against live R references."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import pytest
from matplotlib.colors import to_rgba
from matplotlib.collections import LineCollection

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from meringue._compat import colors as color_helpers
from meringue.plotting import (
    interpolate,
    plot_embedding,
    plot_inter_cell_type_spatial_cross_cor,
    plot_network,
    plot_network_3d,
    rotate_pos,
    signed_lisa_plot,
)

REFERENCE = Path(__file__).resolve().parent / "data" / "step8_plotting" / "reference"


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def read_reference(name: str, index: bool = False) -> pd.DataFrame:
    return pd.read_csv(REFERENCE / name, index_col=0 if index else None)


@pytest.fixture
def pos() -> pd.DataFrame:
    frame = read_reference("pos.csv")
    frame.index = pd.Index(list("decba"))
    return frame


@pytest.fixture
def groups(pos: pd.DataFrame) -> pd.Series:
    return pd.Series(
        pd.Categorical(["A", "B", "A", "B", "tiny"], categories=["B", "A", "unused", "tiny"], ordered=False),
        index=pos.index,
    )


@pytest.fixture
def adj() -> pd.DataFrame:
    return read_reference("adj.csv", index=True)


@pytest.fixture
def interp_pos() -> pd.DataFrame:
    frame = read_reference("interp_pos.csv")
    frame.index = pd.Index([f"p{i}" for i in range(1, len(frame) + 1)])
    return frame


@pytest.fixture
def interp_values() -> pd.Series:
    return read_reference("interp_values.csv", index=True)["value"]


def test_are_colors_matches_live_r():
    reference = json.loads((REFERENCE / "are_colors.json").read_text())
    for name, value in {
        "red": "red",
        "hex": "#FFFFFF",
        "rgb": "rgb(100%,0%,0%)",
        "notacolor": "notacolor",
        "blank": "",
        "number": 1,
        "mixed": pd.Series(["red", pd.NA]),
        "short": "#fff",
        "grey0": "grey0",
        "missing": pd.NA,
    }.items():
        actual = color_helpers.are_colors(value)
        if isinstance(actual, np.ndarray):
            np.testing.assert_array_equal(actual, np.asarray(reference[name]))
        else:
            assert actual == reference[name]
    np.testing.assert_array_equal(
        color_helpers.are_colors(pd.Series(["red", "notacolor", "blue"])),
        np.asarray(reference["vector"]),
    )


def test_r_ramps_and_rainbow_match_live_r():
    np.testing.assert_array_equal(color_helpers.rainbow(2, s=0.5, v=0.7), read_reference("fac_palette.csv", index=True)["palette"])
    np.testing.assert_array_equal(color_helpers.color_ramp_palette(["blue", "grey", "red"])(5), read_reference("ramp_bgr.csv")["value"])
    np.testing.assert_array_equal(color_helpers.color_ramp_palette(["grey", "red"])(5), read_reference("ramp_gr.csv")["value"])
    np.testing.assert_array_equal(color_helpers.rainbow(3), np.asarray(["#FF0000", "#00FF00", "#0000FF"]))


def test_fac2col_palette_shuffle_and_custom_colors_match_live_r(groups):
    color_helpers._r_set_seed(42)
    details = color_helpers.fac2col(
        groups,
        s=0.5,
        v=0.7,
        shuffle=True,
        min_group_size=2,
        unclassified_cell_color="pink",
        return_details=True,
    )
    pd.testing.assert_series_equal(details["colors"], read_reference("fac_colors.csv", index=True)["value"], check_names=False, check_dtype=False)
    pd.testing.assert_series_equal(details["palette"], read_reference("fac_palette.csv", index=True)["palette"], check_names=False, check_dtype=False)
    custom = color_helpers.fac2col(groups, min_group_size=2, level_colors=["red", "green", "blue", "black"], return_details=True)
    pd.testing.assert_series_equal(custom["colors"], read_reference("fac_custom_colors.csv", index=True)["value"], check_names=False, check_dtype=False)
    pd.testing.assert_series_equal(custom["palette"], read_reference("fac_custom_palette.csv", index=True)["value"], check_names=False, check_dtype=False)


def test_fac2col_four_level_shuffle_preserves_r_sample_stream():
    values = pd.Series(pd.Categorical(list("ABCD"), categories=list("DCBA")))
    color_helpers._r_set_seed(42)
    details = color_helpers.fac2col(values, shuffle=True, return_details=True)
    pd.testing.assert_series_equal(details["palette"], read_reference("fac4_palette.csv", index=True)["value"], check_names=False, check_dtype=False)
    np.testing.assert_array_equal(details["colors"].to_numpy(), read_reference("fac4_colors.csv")["value"].to_numpy())


def test_fac2col_na_level_quirk_and_unused_levels(groups):
    with_na = groups.astype(object)
    with_na.iloc[4] = np.nan
    with_na = pd.Series(pd.Categorical(with_na, categories=groups.cat.categories), index=groups.index)
    details = color_helpers.fac2col(with_na, min_group_size=2, v=0.8, return_details=True)
    assert list(details["palette"].index[:2]) == ["B", "A"]
    assert pd.isna(details["palette"].index[2])
    assert details["colors"].loc["a"] == "#0000CC"
    all_levels = color_helpers.fac2col(groups, v=0.8, return_details=True)
    assert len(all_levels["palette"]) == 4
    assert all_levels["colors"].loc["a"] == "#6600CC"
    only_na_level = pd.Series(pd.Categorical(["A", "B", None, None], categories=["B", "A"]))
    details = color_helpers.fac2col(only_na_level, min_group_size=2, return_details=True)
    assert details["colors"].tolist() == read_reference("fac_na_colors.csv")["value"].tolist()
    assert pd.isna(details["palette"].index[0])


def test_map2col_matches_live_r(pos):
    values = pd.Series([0, 1, 2, 3, 4], index=pos.index, dtype=float)
    palette = color_helpers.color_ramp_palette(["blue", "grey", "red"])(100)
    expected = read_reference("map2col_default.csv", index=True)["value"]
    pd.testing.assert_series_equal(color_helpers.map2col(values, pal=palette), expected, check_names=False, check_dtype=False)
    missing = pd.Series([0, np.nan, 4, -1, 5], index=pos.index)
    expected = read_reference("map2col_limits_na.csv", index=True)["value"]
    pd.testing.assert_series_equal(color_helpers.map2col(missing, pal=palette, limits=(0, 4)), expected, check_names=False, check_dtype=False)
    unnamed = color_helpers.map2col(pd.Series([0, 1, 2]), pal=palette)
    assert unnamed.tolist() == ["lightgrey"] * 3
    constant = color_helpers.map2col(pd.Series([2, 2], index=["a", "b"]), pal=palette)
    assert constant.tolist() == [palette[-1], palette[-1]]
    duplicate_names = color_helpers.map2col(pd.Series([1, 2, 3], index=["a", "a", "b"]), pal=palette)
    assert duplicate_names.tolist() == read_reference("map2col_duplicate.csv")["value"].tolist()
    with pytest.raises(ValueError, match="finite"):
        color_helpers.map2col(pd.Series([np.nan, np.nan], index=["a", "b"]), pal=palette)
    with pytest.raises(ValueError, match="finite"):
        color_helpers.map2col(pd.Series([], dtype=float), pal=palette)


def test_plot_embedding_factor_artist_matches_live_r(pos, groups):
    axis = plot_embedding(pos, groups=groups, min_group_size=2, show_legend=True, mark_clusters=True, cex=1.3, alpha=0.7, xlab="X", ylab="Y", show=False)
    expected = read_reference("embedding_colors.csv", index=True)["col"]
    facecolors = axis.collections[0].get_facecolors()
    np.testing.assert_allclose(facecolors, np.asarray([to_rgba(color, 0.7) for color in expected]), atol=1e-14)
    np.testing.assert_allclose(axis.collections[0].get_offsets(), pos.iloc[:, :2])
    np.testing.assert_allclose(axis.collections[0].get_sizes(), [(1.3 * 12) ** 2])
    assert axis.get_xlabel() == "X"
    assert axis.get_ylabel() == "Y"
    assert not axis.axison
    assert [text.get_text() for text in axis.texts] == ["B", "A"]
    assert [text.get_text() for text in axis.get_legend().get_texts()] == ["B", "A", "NA"]
    centers = pos.loc[["e", "b"], ["x", "y"]].median(), pos.loc[["d", "c"], ["x", "y"]].median()
    np.testing.assert_allclose(axis.texts[0].get_position(), centers[0])
    np.testing.assert_allclose(axis.texts[1].get_position(), centers[1])


def test_plot_embedding_literal_and_gradient_artists_match_live_r(pos):
    literal = pd.Series(["red", pd.NA, "blue", "red", "red"], index=pos.index)
    axis = plot_embedding(pos, colors=literal, alpha=0.5, show=False)
    expected = read_reference("literal_colors.csv", index=True)["col"]
    np.testing.assert_allclose(axis.collections[0].get_facecolors(), np.asarray([to_rgba(color, 0.5) for color in expected]))
    numeric = pd.Series([0, 1, 2, 3, 4], index=pos.index)
    palette = color_helpers.color_ramp_palette(["blue", "grey", "red"])(100)
    axis = plot_embedding(pos, colors=numeric, gradient_palette=palette, zlim=(0, 4), show=False)
    expected = read_reference("gradient_colors.csv", index=True)["col"]
    np.testing.assert_allclose(axis.collections[0].get_facecolors(), np.asarray([to_rgba(color, 0.4) for color in expected]))


def test_plot_embedding_default_gradients_unmatched_and_partial_col(pos):
    positive = pd.Series([0, 1, 2, 3, 4], index=pos.index)
    axis = plot_embedding(pos, col=positive, show=False)
    first = axis.collections[0].get_facecolors()[0, :3]
    np.testing.assert_allclose(first, [190 / 255] * 3, atol=1e-14)
    mixed = pd.Series([-1, 0, 1, 2, 3], index=pos.index)
    axis = plot_embedding(pos, col=mixed, show=False)
    assert axis.collections[0].get_facecolors()[0, 2] > axis.collections[0].get_facecolors()[0, 0]
    with pytest.warns(UserWarning, match="unmatched cells"):
        axis = plot_embedding(pos, colors=pd.Series(["red"], index=["d"]), show=False)
    np.testing.assert_allclose(axis.collections[0].get_facecolors()[1:, :3], np.tile(to_rgba("lightgrey")[:3], (4, 1)))
    with pytest.raises(TypeError, match="both"):
        plot_embedding(pos, colors=positive, col=positive, show=False)
    # Unnamed atomic vectors have no R names and therefore do not match cells.
    axis = plot_embedding(pos, colors=["red"] * 5, show=False)
    np.testing.assert_allclose(axis.collections[0].get_facecolors()[:, :3], np.tile(to_rgba("lightgrey")[:3], (5, 1)))
    axis = plot_embedding(pos, groups=list("ABABB"), show=False)
    np.testing.assert_allclose(axis.collections[0].get_facecolors()[:, :3], np.tile(to_rgba("lightgrey")[:3], (5, 1)))
    with pytest.raises(ValueError, match="TRUE/FALSE"):
        plot_embedding(pos, colors=pd.Series([0, np.nan, 2, 3, 4], index=pos.index), show=False)
    # R's all(c(FALSE, NA, TRUE, TRUE, TRUE)) is FALSE, so the negative
    # value selects the blue-grey-red gradient despite the missing value.
    axis = plot_embedding(pos, colors=pd.Series([-1, np.nan, 2, 3, 4], index=pos.index), show=False)
    assert axis.collections[0].get_facecolors()[0, 2] > axis.collections[0].get_facecolors()[0, 0]


def test_plot_embedding_groups_reordering_and_legend_error(pos, groups):
    reordered = pd.Series(pd.Categorical(["B", "A", "B", "A", "tiny"], categories=["B", "A", "unused", "tiny"]), index=list("abcde"))
    axis = plot_embedding(pos, groups=reordered, show=False)
    np.testing.assert_allclose(axis.collections[0].get_facecolors()[0], axis.collections[0].get_facecolors()[3])
    with pytest.raises(NameError, match="factor.mapping"):
        plot_embedding(pos, colors=pd.Series(["red"] * 5, index=pos.index), show_legend=True, show=False)
    axis = plot_embedding(pos, groups=groups, show_legend=True, show=False)
    assert [text.get_text() for text in axis.get_legend().get_texts()] == ["B", "A", "unused", "tiny"]


def test_plot_network_every_directed_edge_matches_live_r(pos, adj):
    axis = plot_network(pos, adj, col="purple", line_col="orange", line_power=2, show=False)
    expected = read_reference("network_edges.csv")
    collection = next(artist for artist in axis.collections if isinstance(artist, LineCollection))
    np.testing.assert_allclose(np.asarray(collection.get_segments()), expected[["x", "y", "xend", "yend"]].to_numpy().reshape(-1, 2, 2))
    np.testing.assert_allclose(collection.get_linewidths(), expected["weight"].to_numpy() ** 2)
    np.testing.assert_allclose(axis.collections[0].get_facecolors(), np.asarray([to_rgba("purple")]))
    # A symmetric two-node matrix still draws both directed entries.
    symmetric = pd.DataFrame([[0, 2], [2, 0]], index=["a", "b"], columns=["a", "b"])
    axis = plot_network(pos.loc[["a", "b"]], symmetric, show=False)
    assert len(next(a for a in axis.collections if isinstance(a, LineCollection)).get_segments()) == 2
    zero = pd.DataFrame(np.zeros((5, 5)), index=pos.index, columns=pos.index)
    assert len(plot_network(pos, zero, show=False).collections) == 1
    with pytest.warns(UserWarning, match="dimensions inconsistent"):
        plot_network(pos, adj.loc[pos.index[:4], pos.index[:4]], show=False)


def test_plot_network_3d_scene_contains_nodes_and_all_edges():
    pos3 = pd.DataFrame(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0.2, 0.2, 0.2]],
        index=list("abcde"),
        columns=["x", "y", "z"],
    )
    weights = pd.DataFrame(
        [[0, 2, 0, 0, 0], [0, 0, 0, 3, 0], [1, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 0, 0, 1, 0]],
        index=pos3.index,
        columns=pos3.index,
    )
    figure = plot_network_3d(pos3, weights, col="purple", line_col="grey", alpha=0.25, line_power=3, size=7, title="scene")
    assert len(figure.data) == 2
    np.testing.assert_allclose(np.column_stack([figure.data[0].x, figure.data[0].y, figure.data[0].z]), pos3)
    assert figure.data[0].marker.size == 7
    assert figure.data[1].line.width == 3
    assert figure.data[1].line.color == "rgba(190,190,190,0.25)"
    columns, rows = np.where(weights.to_numpy().T > 0)
    assert len(figure.data[1].x) == 3 * len(rows)
    for i, (row, column) in enumerate(zip(rows, columns)):
        np.testing.assert_allclose([figure.data[1].x[3 * i], figure.data[1].y[3 * i], figure.data[1].z[3 * i]], pos3.iloc[row])
        np.testing.assert_allclose([figure.data[1].x[3 * i + 1], figure.data[1].y[3 * i + 1], figure.data[1].z[3 * i + 1]], pos3.iloc[column])
        assert np.isnan(figure.data[1].x[3 * i + 2])
    assert figure.layout.title.text == "scene"
    assert figure.layout.scene.aspectmode == "data"
    # Unlike plotNetwork, R's 3D function does not reorder positions by names.
    reordered = plot_network_3d(pos3, weights.iloc[::-1, ::-1])
    np.testing.assert_allclose(np.column_stack([reordered.data[0].x, reordered.data[0].y, reordered.data[0].z]), pos3)
    columns, rows = np.where(weights.iloc[::-1, ::-1].to_numpy().T > 0)
    np.testing.assert_allclose([reordered.data[1].x[0], reordered.data[1].y[0], reordered.data[1].z[0]], pos3.iloc[rows[0]])


def test_interpolate_non_cocircular_grid_matches_live_r():
    pos = read_reference("scatter_pos.csv")
    pos.index = pd.Index([f"s{i}" for i in range(1, len(pos) + 1)])
    values = read_reference("scatter_values.csv", index=True)["value"]
    result = interpolate(pos, values, bin_size=12, plot=False)
    assert list(result) == ["x", "y", "z"]
    pd.testing.assert_series_equal(result["x"], read_reference("scatter_x.csv")["x"], check_names=False, check_dtype=False, rtol=0, atol=1e-14)
    pd.testing.assert_series_equal(result["y"], read_reference("scatter_y.csv")["x"], check_names=False, check_dtype=False, rtol=0, atol=1e-14)
    reference = read_reference("scatter_z.csv")
    reference.index = result["z"].index
    reference.columns = result["z"].columns
    pd.testing.assert_frame_equal(result["z"], reference, check_names=False, check_exact=False, rtol=1e-12, atol=1e-12)
    assert result["z"].isna().any().any()


def test_interpolate_cocircular_fixture_axes_shape_and_approved_deviation(interp_pos, interp_values):
    result = interpolate(interp_pos, interp_values, bin_size=12, plot=False)
    reference = read_reference("interp_z.csv")
    assert result["z"].shape == reference.shape == (12, 12)
    pd.testing.assert_series_equal(result["x"], read_reference("interp_x.csv")["x"], check_names=False, check_dtype=False, rtol=0, atol=1e-14)
    pd.testing.assert_series_equal(result["y"], read_reference("interp_y.csv")["x"], check_names=False, check_dtype=False, rtol=0, atol=1e-14)
    # R jitters cocircular points; the full-square fixture still has a fully
    # finite grid, but interior values need not choose the same triangles.
    assert result["z"].notna().all().all()
    # Jitter changes the hull-boundary mask as well as interior triangles.
    assert not np.array_equal(result["z"].isna(), reference.isna())
    assert not np.allclose(result["z"].to_numpy(), reference.to_numpy(), equal_nan=True)


def test_interpolate_remove_fill_small_quirk_and_image(interp_pos, interp_values):
    removed = interpolate(interp_pos, interp_values.iloc[1:-1], fill=False, bin_size=12, plot=False)
    assert removed["z"].shape == (12, 12)
    small_pos = interp_pos.iloc[[0, 1, 5, 6, 11]]
    small = interpolate(small_pos, interp_values.iloc[[0, 1, 5, 6, 11]], bin_size=7, plot=False)
    small_reference = read_reference("interp_small_z.csv")
    small_reference.index = small["z"].index
    small_reference.columns = small["z"].columns
    pd.testing.assert_frame_equal(small["z"], small_reference, check_names=False, check_dtype=False, check_exact=True)
    axis = plot_embedding(interp_pos, show=False)
    axis.clear()
    result = interpolate(interp_pos, interp_values, bin_size=12, ax=axis, show=False)
    np.testing.assert_allclose(axis.images[0].get_array(), result["z"].to_numpy().T)
    assert len(axis.images[0].cmap.colors) == 100


def test_interpolate_errors_and_clipping(interp_pos, interp_values):
    with pytest.raises(NameError, match="z"):
        interpolate(interp_pos, interp_values, scale=False, plot=False)
    for trim in (-0.1, 0.6, [0, 1]):
        with pytest.raises(ValueError, match="quantile"):
            interpolate(interp_pos, interp_values, trim=trim, plot=False)
    with pytest.raises(ValueError, match="positive integer"):
        interpolate(interp_pos, interp_values, bin_size=0, plot=False)
    with pytest.raises(ValueError, match="replacement has length zero"):
        interpolate(interp_pos, interp_values.to_numpy(), plot=False)
    with pytest.raises(ValueError, match="missing values"):
        interpolate(interp_pos, interp_values.mask(interp_values.index == "p2"), plot=False)
    duplicate_pos = interp_pos.copy()
    duplicate_pos.iloc[1] = duplicate_pos.iloc[0]
    with pytest.raises(ValueError, match="duplicate points"):
        interpolate(duplicate_pos, interp_values, plot=False)
    clipped = interpolate(interp_pos, interp_values, zlim=(-0.1, 0.1), bin_size=12, plot=False)["z"]
    assert clipped.min().min() >= -0.1 - 1e-14
    assert clipped.max().max() <= 0.1 + 1e-14


@pytest.mark.parametrize(
    ("theta", "filename"),
    [
        (0, "rotate_0.csv"),
        (np.pi / 2, "rotate_1.5707963267949.csv"),
        (-np.pi / 4, "rotate_-0.785398163397448.csv"),
        (2 * np.pi, "rotate_6.28318530717959.csv"),
        (np.nan, "rotate_NA.csv"),
    ],
)
def test_rotate_pos_matches_live_r(pos, theta, filename):
    result = rotate_pos(pos, theta)
    reference = read_reference(filename)
    reference.index = result.index
    pd.testing.assert_frame_equal(result, reference, check_names=False, check_dtype=False, check_exact=False, rtol=0, atol=1e-14)
    assert result.index.equals(pos.index)
    assert result.columns.equals(pos.columns)
    with pytest.raises(ValueError, match="exactly two"):
        rotate_pos(pos.assign(z=1), theta)


def test_inter_cell_type_plot_matches_live_r_and_custom_fun(pos):
    weight = read_reference("icc_weight.csv", index=True)
    gene_a = read_reference("icc_ga.csv", index=True)["value"]
    gene_b = read_reference("icc_gb.csv", index=True)["value"]
    axis = plot_inter_cell_type_spatial_cross_cor(gene_a, gene_b, ["a", "c", "d"], ["b"], weight, fun=np.mean, show=False)
    reference = read_reference("icc_values.csv", index=True)
    np.testing.assert_allclose(axis.collections[0].get_offsets(), reference[["x", "y"]].to_numpy())
    assert axis.get_xlabel() == "gene A expression for cells in group A"
    assert axis.get_ylabel() == "gene B expression for neighbors in group B"
    axis = plot_inter_cell_type_spatial_cross_cor(gene_a, gene_b, ["a"], ["b"], weight, fun=np.max, show=False)
    assert axis.collections[0].get_offsets()[0, 1] == 7


def test_signed_lisa_plot_matches_live_r_with_weight_order_quirk(pos):
    weight = read_reference("signed_weight.csv", index=True)
    values = read_reference("signed_values.csv", index=True)["value"]
    axis = signed_lisa_plot(values, pos, weight, show=False)
    expected = read_reference("signed_colors.csv", index=True)["value"]
    np.testing.assert_allclose(axis.collections[0].get_facecolors(), np.asarray([to_rgba(color, 0.4) for color in expected]), atol=1e-14)


def test_empty_and_single_cell_inputs(pos):
    empty = pos.iloc[:0]
    axis = plot_embedding(empty, groups=pd.Series(pd.Categorical([], categories=["B", "A"]), index=empty.index), show=False)
    assert axis.collections[0].get_offsets().shape == (0, 2)
    with pytest.raises(ValueError, match="finite"):
        plot_embedding(pos, colors=pd.Series([], dtype=float), show=False)
    rotated = rotate_pos(pos.iloc[[0]], 0.0)
    pd.testing.assert_frame_equal(rotated, pos.iloc[[0]].astype(float))
    with pytest.raises(ValueError, match="missing values"):
        interpolate(pos.iloc[:1], pd.Series([1.0], index=[pos.index[0]]), plot=False)


def test_missing_plotting_extras_have_informative_errors(pos, adj, monkeypatch):
    monkeypatch.setitem(__import__("sys").modules, "plotly", None)
    with pytest.raises(ImportError, match="plot3d"):
        plot_network_3d(pos.assign(z=0), adj)
    monkeypatch.setitem(__import__("sys").modules, "matplotlib", None)
    monkeypatch.setitem(__import__("sys").modules, "matplotlib.pyplot", None)
    with pytest.raises(ImportError, match="plot"):
        plot_embedding(pos, show=False)

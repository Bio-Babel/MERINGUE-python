"""Tests for server-free Python Shiny construction of the MERINGUE explorer."""

from __future__ import annotations

import sys
from types import SimpleNamespace

import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shiny

from meringue.app import make_app
from meringue._compat.colors import color_ramp_palette, map2col


@pytest.fixture
def app_inputs():
    pos = pd.DataFrame({"x": [0, 1, 2, 3], "y": [3, 1, 2, 0]}, index=["d", "a", "c", "b"])
    expression = pd.DataFrame(
        {
            "extra": [100, 100, 100, 100],
            "d": [1, 0, 2, 3],
            "a": [2, 1, 4, 5],
            "c": [3, 2, 6, 7],
            "b": [4, 3, 8, 9],
        },
        index=["g2", "unused", "g1", "g3"],
    )
    results = pd.DataFrame({"p.value": [0.2, 0.1], "Z": [2.0, 3.0]}, index=["g2", "g1"])
    return pos, expression, results


def test_make_app_constructs_without_server_and_subsets(app_inputs):
    pos, expression, results = app_inputs
    app = make_app(pos, expression, results, "Explorer", description="Spatial results")
    assert isinstance(app, shiny.App)
    assert app._sessions == {}
    assert app._meringue["gexp"].index.tolist() == ["g2", "g1"]
    assert app._meringue["gexp"].columns.tolist() == ["d", "a", "c", "b"]
    pd.testing.assert_frame_equal(app._meringue["gexp"], expression.loc[["g2", "g1"], pos.index])
    assert "Explorer" in str(app.ui)
    assert "Spatial results" in str(app.ui)


def test_app_selection_scaling_clipping_and_palette(app_inputs):
    pos, expression, results = app_inputs
    app = make_app(pos, expression, results, "Explorer", zlim=(-0.5, 0.5))
    assert app._meringue["selected_gene"]([1]) == "g1"
    values, colors = app._meringue["plot_values"]([1])
    raw = expression.loc["g1", pos.index].to_numpy(dtype=float)
    expected = np.clip((raw - raw.mean()) / raw.std(ddof=1), -0.5, 0.5)
    np.testing.assert_allclose(values.to_numpy(), expected)
    pd.testing.assert_series_equal(
        pd.Series(colors, index=values.index, dtype=object),
        map2col(values, pal=color_ramp_palette(["blue", "grey", "red"])(100)),
        check_names=False,
    )
    # No-selection fallback is available to the server helper, while the
    # reactive output itself validates that a row was selected.
    assert app._meringue["selected_gene"](None) == "g2"
    with pytest.raises(ValueError, match="exactly one"):
        app._meringue["plot_values"]([0, 1])


def test_app_unscaled_constant_and_missing_expression(app_inputs):
    pos, expression, results = app_inputs
    app = make_app(pos, expression, results, "Explorer", scale=False, pal=["black", "white"])
    values, colors = app._meringue["plot_values"]([0])
    np.testing.assert_allclose(values, np.clip([1, 2, 3, 4], -1.5, 1.5))
    assert colors.tolist() == map2col(values, pal=["black", "white"]).tolist()
    constant_expression = expression.copy()
    constant_expression.loc["g2", pos.index] = 2
    app = make_app(pos, constant_expression, results, "Explorer")
    with pytest.raises(ValueError, match="finite"):
        app._meringue["plot_values"]([0])
    missing_expression = expression.copy()
    missing_expression.loc["g2", "a"] = np.nan
    app = make_app(pos, missing_expression, results, "Explorer")
    with pytest.raises(ValueError, match="finite"):
        app._meringue["plot_values"]([0])


def test_app_draw_returns_figure_and_is_repeatable(app_inputs):
    pos, expression, results = app_inputs
    app = make_app(pos, expression, results, "Explorer", cex=1.5)
    figure = app._meringue["draw"]([1])
    try:
        assert isinstance(figure, matplotlib.figure.Figure)
        assert figure.axes[0].get_title() == "g1"
        np.testing.assert_allclose(figure.axes[0].collections[0].get_sizes(), [(1.5 * 12) ** 2])
        assert not figure.axes[0].axison
        # Reusing the app must not consume or mutate plot options.
        again = app._meringue["draw"]([0])
        assert again.axes[0].get_title() == "g2"
        assert app._meringue["plot_kwargs"] == {"cex": 1.5}
    finally:
        plt.close("all")


def test_app_table_selection_wiring(app_inputs, monkeypatch):
    captured = {}

    def table_decorator(fn):
        captured["table"] = fn
        return lambda: fn()

    def plot_decorator(fn):
        captured["plot"] = fn
        return lambda: fn()

    monkeypatch.setattr(shiny.render, "data_frame", table_decorator)
    monkeypatch.setattr(shiny.render, "plot", plot_decorator)
    monkeypatch.setattr(shiny, "req", lambda value, message=None: value)
    pos, expression, results = app_inputs
    app = make_app(pos, expression, results, "Explorer")
    fake_input = SimpleNamespace(table_rows_selected=lambda: [1])
    app.server(fake_input, SimpleNamespace(), None)
    table = captured["table"]()
    pd.testing.assert_frame_equal(table.data, results)
    assert table.selection_modes.row == "single"
    figure = captured["plot"]()
    try:
        assert figure.axes[0].get_title() == "g1"
    finally:
        plt.close("all")


def test_app_validates_subset_and_options(app_inputs):
    pos, expression, results = app_inputs
    missing_gene_results = results.rename(index={"g2": "absent"})
    with pytest.raises(KeyError):
        make_app(pos, expression, missing_gene_results, "Explorer")
    missing_cell = expression.drop(columns="a")
    with pytest.raises(KeyError):
        make_app(pos, missing_cell, results, "Explorer")
    with pytest.raises(TypeError, match="DataFrame"):
        make_app(pos, expression.to_numpy(), results, "Explorer")
    with pytest.raises(ValueError, match="pch"):
        make_app(pos, expression, results, "Explorer", pch=16)
    empty_results = results.iloc[:0]
    app = make_app(pos, expression, empty_results, "Explorer")
    assert app._meringue["gexp"].shape == (0, len(pos))
    with pytest.raises(IndexError):
        app._meringue["plot_values"](None)


def test_missing_app_extras_are_lazy_and_informative(app_inputs, monkeypatch):
    pos, expression, results = app_inputs
    monkeypatch.setitem(sys.modules, "shiny", None)
    with pytest.raises(ImportError, match="app"):
        make_app(pos, expression, results, "Explorer")
    monkeypatch.setitem(sys.modules, "shiny", shiny)
    monkeypatch.setitem(sys.modules, "matplotlib", None)
    monkeypatch.setitem(sys.modules, "matplotlib.pyplot", None)
    with pytest.raises(ImportError, match="plot"):
        make_app(pos, expression, results, "Explorer")

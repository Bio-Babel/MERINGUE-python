"""Regression tests for vignette plot titles forwarded through ``main``."""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import pytest

from meringue import interpolate, plot_embedding, plot_inter_cell_type_spatial_cross_cor, plot_network


@pytest.fixture
def positions() -> pd.DataFrame:
    return pd.DataFrame({"x": [0.0, 1.0, 2.0], "y": [0.0, 1.0, 0.0]},
                        index=["a", "b", "c"])


@pytest.fixture
def weights(positions: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame([[0, 1, 0], [1, 0, 1], [0, 1, 0]],
                        index=positions.index, columns=positions.index)


@pytest.mark.parametrize("plotter", ["embedding", "network", "intercell", "interpolate"])
def test_main_is_applied_as_axes_title(positions, weights, plotter):
    """R forwards ``main`` to plot; Matplotlib must not send it to scatter."""
    if plotter == "embedding":
        axis = plot_embedding(positions, main="Embedding title", show=False)
    elif plotter == "network":
        axis = plot_network(positions, weights, main="Network title", show=False)
    elif plotter == "intercell":
        x = pd.Series([1.0, 2.0, 3.0], index=positions.index)
        axis = plot_inter_cell_type_spatial_cross_cor(
            x, x, ["a", "b"], ["c"], weights, main="Intercell title", show=False,
        )
    else:
        # Three non-collinear points avoid degenerate interpolation geometry.
        x = pd.Series([1.0, 2.0, 4.0], index=positions.index)
        interpolate(positions, x, bin_size=5, main="Interpolate title", show=False)
        axis = plt.gca()
    assert axis.get_title() == f"{plotter.capitalize()} title"
    plt.close(axis.figure)

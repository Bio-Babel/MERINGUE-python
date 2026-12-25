"""Construct the optional Python Shiny explorer for MERINGUE results (R source: app.R)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from ._compat.colors import _named_rgb, color_ramp_palette, map2col

__all__ = ["make_app"]


def make_app(
    pos: pd.DataFrame,
    gexp: pd.DataFrame,
    results: pd.DataFrame,
    title: str,
    description: str | None = None,
    pal: Sequence[str] | None = None,
    scale: bool = True,
    zlim: tuple[float, float] = (-1.5, 1.5),
    **plot_kwargs: Any,
) -> Any:
    """Construct, but do not start, a Python Shiny result-exploration app.

    Parameters
    ----------
    pos : pd.DataFrame
        Cell coordinates in the first two columns, with cell row names.
    gexp : pd.DataFrame
        Genes-by-cells expression matrix containing every result gene and
        position cell.
    results : pd.DataFrame
        Analysis table whose row names select genes from ``gexp``.
    title : str
        Page and plot title.
    description : str, optional
        Introductory page text.
    pal : sequence of str, optional
        Expression color ramp; defaults to blue-grey-red.
    scale : bool
        Center and sample-standard-deviation scale each selected gene.
    zlim : tuple of float
        Lower and upper clipping limits.
    **plot_kwargs
        Additional Matplotlib scatter options; ``cex`` sets marker size.
        As in R, ``main`` is accepted during construction but conflicts with
        the inner plot's selected-gene title when the reactive plot renders.

    Returns
    -------
    shiny.App
        A fully constructed app with a single-row selectable results table and
        a reactive spatial plot. No server is started.

    Raises
    ------
    ImportError
        If the optional ``app`` extra (Python Shiny) or Matplotlib is absent.
    KeyError
        If result genes or position cells are absent from ``gexp``.
    TypeError
        If ``main`` reaches the inner plot and conflicts with its explicit title.
    """
    try:
        from shiny import App, render, req, ui
    except ImportError as exc:  # pragma: no cover - depends on optional install
        raise ImportError(
            "make_app requires Python Shiny; install the 'app' extra with "
            "`pip install MERINGUE-python[app]`."
        ) from exc
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover - depends on optional install
        raise ImportError(
            "make_app requires matplotlib; install the 'plot' extra with "
            "`pip install MERINGUE-python[plot]`."
        ) from exc

    if not isinstance(gexp, pd.DataFrame):
        raise TypeError("gexp must be a genes-by-cells pandas DataFrame")
    expression = gexp.loc[results.index, pos.index].copy()
    if pal is None:
        pal = color_ramp_palette(["blue", "grey", "red"])(100)
    palette = tuple(pal)
    kwargs = dict(plot_kwargs)
    if "cex" in kwargs:
        kwargs["s"] = (float(kwargs.pop("cex")) * 12.0) ** 2
    if "pch" in kwargs and kwargs["pch"] != 19:
        raise ValueError("only circular markers (pch=19) are supported")
    kwargs.pop("pch", None)

    def selected_index(selection: Any) -> int:
        if selection is None or (isinstance(selection, (list, tuple, np.ndarray)) and len(selection) == 0):
            return 0
        if isinstance(selection, (list, tuple, np.ndarray)):
            if len(selection) != 1:
                raise ValueError("select exactly one gene row")
            selection = selection[0]
        return int(selection)

    def selected_gene(selection: Any) -> str:
        return str(results.index[selected_index(selection)])

    def plot_values(selection: Any) -> tuple[pd.Series, np.ndarray]:
        gene = selected_gene(selection)
        values = expression.loc[gene].astype(float).copy()
        if scale:
            raw = values.to_numpy(dtype=float)
            if np.isnan(raw).any() or raw.std(ddof=1) == 0:
                values.iloc[:] = np.nan
            else:
                values.iloc[:] = (raw - raw.mean()) / raw.std(ddof=1)
        values.iloc[values > zlim[1]] = zlim[1]
        values.iloc[values < zlim[0]] = zlim[0]
        return values, map2col(values, pal=palette).to_numpy()

    def draw(selection: Any) -> Any:
        if "main" in kwargs:
            raise TypeError("formal argument 'main' matched by multiple actual arguments")
        values, colors = plot_values(selection)
        figure, axis = plt.subplots()
        scatter_kwargs = dict(kwargs)
        axis.scatter(
            pos.iloc[:, 0].to_numpy(),
            pos.iloc[:, 1].to_numpy(),
            s=scatter_kwargs.pop("s", 144.0),
            c=[_named_rgb(color) for color in colors],
            marker="o",
            **scatter_kwargs,
        )
        axis.set_title(selected_gene(selection))
        axis.set_axis_off()
        for spine in axis.spines.values():
            spine.set_visible(True)
        return figure

    intro = [] if description is None else [ui.markdown(description), ui.hr()]
    sidebar = ui.sidebar(ui.output_data_frame("table"), title="Genes")
    page = ui.page_sidebar(
        sidebar,
        ui.h2(title),
        *intro,
        ui.output_plot("plot", height="600px"),
        title=title,
    )

    def server(input: Any, output: Any, session: Any) -> None:
        @render.data_frame
        def table() -> Any:
            return render.DataTable(
                results,
                width=None,
                height=None,
                summary=False,
                selection_mode="row",
            )

        @render.plot
        def plot() -> Any:
            req(input.table_rows_selected(), message="Select a Gene (Click on a Data Table Row)")
            return draw(input.table_rows_selected())

    app = App(page, server)
    # Private inspection surface for no-server tests and interactive embedding.
    app._meringue = {
        "pos": pos,
        "gexp": expression,
        "results": results,
        "palette": palette,
        "scale": scale,
        "zlim": zlim,
        "plot_kwargs": dict(plot_kwargs),
        "selected_index": selected_index,
        "selected_gene": selected_gene,
        "plot_values": plot_values,
        "draw": draw,
    }
    return app

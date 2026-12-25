"""Plotting, interpolation, rotation, and signed-LISA visualization (R source: plot.R)."""

from __future__ import annotations

import math
import warnings
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from ._compat.colors import _named_rgb, are_colors, color_ramp_palette, fac2col, map2col
from ._compat.interpolation import interpolate_grid

__all__ = [
    "interpolate",
    "plot_embedding",
    "plot_inter_cell_type_spatial_cross_cor",
    "plot_network",
    "plot_network_3d",
    "rotate_pos",
    "signed_lisa_plot",
]

_UNSET = object()


def _pyplot() -> Any:
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover - depends on optional install
        raise ImportError(
            "MERINGUE plotting requires matplotlib; install the 'plot' extra "
            "with `pip install MERINGUE-python[plot]`."
        ) from exc
    return plt


def _axes(ax: Any) -> Any:
    if ax is not None:
        return ax
    _, axis = _pyplot().subplots()
    return axis


def _finish(ax: Any, show: bool) -> Any:
    if show:
        _pyplot().show()
    return ax


def _position_frame(pos: pd.DataFrame | np.ndarray) -> pd.DataFrame:
    frame = pos if isinstance(pos, pd.DataFrame) else pd.DataFrame(pos)
    if frame.shape[1] < 2:
        raise ValueError("positions must have at least two columns")
    return frame


def _rename_plot_kwargs(plot_kwargs: dict[str, Any]) -> dict[str, Any]:
    kwargs = dict(plot_kwargs)
    if "main" in kwargs:
        kwargs["title"] = kwargs.pop("main")
    if "cex" in kwargs:
        kwargs["s"] = (float(kwargs.pop("cex")) * 12.0) ** 2
    if "pch" in kwargs and kwargs["pch"] != 19:
        raise ValueError("only circular markers (pch=19) are supported")
    kwargs.pop("pch", None)
    return kwargs


def plot_embedding(
    emb: pd.DataFrame,
    groups: pd.Series | None = None,
    colors: pd.Series | np.ndarray | Sequence[Any] | None = None,
    cex: float = 0.6,
    alpha: float = 0.4,
    gradient_palette: Sequence[str] | None = None,
    zlim: tuple[float, float] | None = None,
    s: float = 1,
    v: float = 0.8,
    min_group_size: int = 1,
    show_legend: bool = False,
    mark_clusters: bool = False,
    mark_cluster_cex: float = 2,
    shuffle_colors: bool = False,
    legend_x: str = "topright",
    gradient_range_quantile: float = 0.95,
    verbose: bool = False,
    unclassified_cell_color: str = "lightgrey",
    group_level_colors: Sequence[str] | None = None,
    xlab: str | None = None,
    ylab: str | None = None,
    *,
    col: Any = _UNSET,
    ax: Any = None,
    show: bool = True,
    **plot_kwargs: Any,
) -> Any:
    """Draw a two-dimensional embedding with R MERINGUE aesthetics.

    Parameters
    ----------
    emb : pd.DataFrame
        Cell coordinates in the first two columns, with cell row names.
    groups : pd.Series, optional
        Factor-like cluster annotations.
    colors : pd.Series or array-like, optional
        Cell-named literal colors or numeric values. ``col`` is an explicit
        keyword-only partial-match alias for this argument.
    cex : float
        R character-size unit; converted to Matplotlib point area.
    alpha : float
        Point opacity in [0, 1].
    gradient_palette : sequence of str, optional
        Palette for numeric colors. The default is grey-red for nonnegative
        values and blue-grey-red otherwise.
    zlim : tuple of float, optional
        Numeric color limits.
    s, v : float
        Rainbow saturation and value for factor colors.
    min_group_size : int
        Levels with fewer cells are unclassified and removed from the palette.
    show_legend : bool
        Show the factor color legend.
    mark_clusters : bool
        Mark factor levels at their median coordinates.
    mark_cluster_cex : float
        Cluster-label character size.
    shuffle_colors : bool
        Shuffle factor colors using R's default sample RNG stream.
    legend_x : str
        Matplotlib legend location or a two-dimensional coordinate.
    gradient_range_quantile : float
        Accepted for R compatibility; unused upstream.
    verbose : bool
        Print color-selection information.
    unclassified_cell_color : str
        Color for missing, unmatched, or filtered cells.
    group_level_colors : sequence of str, optional
        Explicit colors in factor-level order.
    xlab, ylab : str, optional
        Axis labels; None corresponds to R's NA default (empty).
    col : object, optional
        Keyword-only alias for ``colors``; supplying both is an error.
    ax : matplotlib.axes.Axes, optional
        Existing axes to draw on.
    show : bool
        Call pyplot.show before returning.
    **plot_kwargs
        Additional Matplotlib scatter options; ``main`` maps to ``title``.

    Returns
    -------
    matplotlib.axes.Axes
        The axes containing the embedding.
    """
    if col is not _UNSET:
        if colors is not None:
            raise TypeError("colors and its partial-match alias col cannot both be supplied")
        colors = col
    frame = _position_frame(emb)
    if colors is not None:
        series = colors if isinstance(colors, pd.Series) else pd.Series(colors)
        series_is_named = not isinstance(series.index, pd.RangeIndex)
        unmatched = series_is_named and not frame.index.isin(series.index).all()
        if unmatched:
            warnings.warn(
                "provided cluster vector doesn't list colors for all of the cells; unmatched cells will be shown in gray. ",
                UserWarning,
                stacklevel=2,
            )
        valid_colors = are_colors(series)
        if bool(valid_colors) if np.ndim(valid_colors) == 0 else bool(np.all(valid_colors)):
            if verbose:
                print("using supplied colors as is")
            aligned = series.reindex(frame.index) if series_is_named else pd.Series(np.nan, index=frame.index)
            cols = aligned.where(aligned.notna(), unclassified_cell_color)
        elif pd.api.types.is_numeric_dtype(series.dtype):
            if verbose:
                print("treating colors as a gradient")
            numeric = series.astype(float)
            if gradient_palette is None:
                # R's all(c(FALSE, NA, TRUE)) is FALSE; NA only errors when
                # no nonnegative comparison has already made the result FALSE.
                if numeric.lt(0).any():
                    palette = ["blue", "grey", "red"]
                elif numeric.isna().any():
                    raise ValueError("missing value where TRUE/FALSE needed")
                else:
                    palette = ["grey", "red"]
                gradient_palette = color_ramp_palette(palette)(100)
            cols = map2col(numeric, pal=gradient_palette, limits=zlim)
            if len(cols) < len(frame):
                raise ValueError("'names' attribute must have the same length as the vector")
            # R permits a longer numeric color vector: names<- truncates the
            # names and plot recycles/truncates the supplied colors.
            cols = cols.iloc[: len(frame)].copy()
            # map2col preserves input order; R assigns embedding row names
            # positionally rather than matching the input names again.
            cols.index = frame.index
            cols = cols.where(cols.notna(), unclassified_cell_color)
        else:
            raise ValueError(
                "colors argument must be a cell-named vector of either character colors or numeric values to be mapped to a gradient"
            )
        factor_mapping = False
    elif groups is not None:
        factor = groups if isinstance(groups, pd.Series) else pd.Series(groups)
        if isinstance(factor.index, pd.RangeIndex):
            factor = pd.Series(np.nan, index=factor.index, name=factor.name)
        if not isinstance(factor.dtype, pd.CategoricalDtype):
            # R calls as.factor before subsetting, so categories occurring only
            # outside emb remain levels of the reindexed factor.
            factor = factor.astype("category")
        if min_group_size > 1:
            counts = factor.value_counts(sort=False)
            small_levels = [level for level in factor.cat.categories if counts.get(level, 0) < min_group_size]
            factor = factor.copy()
            factor.loc[factor.isin(small_levels)] = np.nan
            factor = factor.cat.remove_unused_categories()
        factor = factor.reindex(frame.index)
        if verbose:
            print("using provided groups as a factor")
        details = fac2col(
            factor,
            s=s,
            v=v,
            shuffle=shuffle_colors,
            min_group_size=min_group_size,
            return_details=True,
            unclassified_cell_color=unclassified_cell_color,
            level_colors=group_level_colors,
        )
        cols = details["colors"]
        factor_mapping = True
    else:
        cols = pd.Series([unclassified_cell_color] * len(frame), index=frame.index)
        factor_mapping = False
    if show_legend and not factor_mapping:
        # Upstream references factor.mapping outside the branch that defines it.
        raise NameError("name 'factor.mapping' is not defined")
    from matplotlib.colors import to_rgba

    rgba = np.asarray([to_rgba(_named_rgb(color), alpha=alpha) for color in cols])
    axis = _axes(ax)
    kwargs = _rename_plot_kwargs(plot_kwargs)
    title = kwargs.pop("title", None)
    axis.scatter(
        frame.iloc[:, 0].to_numpy(),
        frame.iloc[:, 1].to_numpy(),
        s=(float(cex) * 12.0) ** 2,
        c=rgba,
        marker="o",
        **kwargs,
    )
    if title is not None:
        axis.set_title(title)
    axis.set_axis_off()
    axis.set_xlabel("" if xlab is None else xlab)
    axis.set_ylabel("" if ylab is None else ylab)
    for spine in axis.spines.values():
        spine.set_visible(True)
    if mark_clusters and groups is not None:
        labels: list[str] = []
        centers: list[tuple[float, float]] = []
        for level in factor.cat.categories:
            selected = factor == level
            if selected.any():
                center = frame.loc[selected, frame.columns[:2]].median().to_numpy(dtype=float)
                if not np.isnan(center).any():
                    labels.append(str(level))
                    centers.append((center[0], center[1]))
        if centers:
            for label, center in zip(labels, centers):
                axis.text(center[0], center[1], label, size=float(mark_cluster_cex) * 12.0, ha="center", va="center")
    if show_legend and factor_mapping:
        from matplotlib.lines import Line2D

        palette = details["palette"]
        handles = [Line2D([0], [0], marker="o", linestyle="none", color=color, markersize=math.sqrt(cex) * 4) for color in palette]
        legend_locations = {"topright": "upper right", "topleft": "upper left", "bottomright": "lower right", "bottomleft": "lower left"}
        axis.legend(handles, ["NA" if pd.isna(level) else str(level) for level in palette.index], loc=legend_locations.get(legend_x, legend_x), frameon=False)
    return _finish(axis, show)


def _point_colors(color: Any, n_points: int) -> Any:
    """Convert colors using R graphics' truncate-and-recycle semantics."""
    if isinstance(color, (str, bytes)) or not isinstance(color, (Sequence, np.ndarray, pd.Series, pd.Index)):
        converted = _named_rgb(color)
        return converted if converted is not None else color
    values = [_named_rgb(value) for value in color]
    if not values:
        return []
    return [values[i % len(values)] for i in range(n_points)]


def plot_network(
    pos: pd.DataFrame,
    adj: pd.DataFrame,
    col: str | Sequence[str] = "black",
    line_col: str = "grey",
    line_power: float = 1,
    *,
    ax: Any = None,
    show: bool = True,
    **plot_kwargs: Any,
) -> Any:
    """Draw every positive directed adjacency entry as a network edge.

    Parameters
    ----------
    pos : pd.DataFrame
        Cell coordinates, named by cell.
    adj : pd.DataFrame
        Cell-by-cell adjacency weights.
    col : str or sequence of str
        One node color, recycled by R, or one color per adjacency row.
    line_col : str
        Edge color.
    line_power : float
        Exponent applied to each positive weight for line width.
    ax : matplotlib.axes.Axes, optional
        Existing axes.
    show : bool
        Call pyplot.show before returning.
    **plot_kwargs
        Additional Matplotlib scatter options; ``main`` maps to ``title`` and
        ``cex`` overrides the default marker size of one R character unit.

    Returns
    -------
    matplotlib.axes.Axes
        Axes with one line segment per positive directed matrix entry.
    """
    from matplotlib.collections import LineCollection

    positions = _position_frame(pos)
    weights = adj if isinstance(adj, pd.DataFrame) else pd.DataFrame(adj)
    if len(positions) != len(weights):
        warnings.warn("Position and Adjacency matrix dimensions inconsistent", UserWarning, stacklevel=2)
    positions = positions.loc[weights.index]
    axis = _axes(ax)
    kwargs = _rename_plot_kwargs(plot_kwargs)
    title = kwargs.pop("title", None)
    kwargs.setdefault("s", 144.0)
    axis.scatter(
        positions.iloc[:, 0].to_numpy(),
        positions.iloc[:, 1].to_numpy(),
        color=_point_colors(col, len(positions)),
        marker="o",
        **kwargs,
    )
    columns, rows = np.where(weights.to_numpy(dtype=float).T > 0)
    values = weights.to_numpy(dtype=float)
    segments = [
        np.asarray(
            [
                positions.iloc[rows[i], :2].to_numpy(dtype=float),
                positions.iloc[columns[i], :2].to_numpy(dtype=float),
            ]
        )
        for i in range(len(rows))
    ]
    if segments:
        collection = LineCollection(
            segments,
            colors=[_named_rgb(line_col)] * len(segments),
            linewidths=values[rows, columns] ** line_power,
            zorder=2,
        )
        axis.add_collection(collection)
    if title is not None:
        axis.set_title(title)
    axis.set_axis_off()
    for spine in axis.spines.values():
        spine.set_visible(True)
    return _finish(axis, show)


def plot_network_3d(
    pos: pd.DataFrame,
    adj: pd.DataFrame,
    col: str | Sequence[str] = "black",
    line_col: str = "grey",
    alpha: float = 0.5,
    line_power: float = 1,
    **scene_kwargs: Any,
) -> Any:
    """Draw a three-dimensional directed network as a Plotly figure.

    Parameters
    ----------
    pos : pd.DataFrame
        Three-dimensional cell coordinates, named by cell.
    adj : pd.DataFrame
        Cell-by-cell adjacency weights.
    col, line_col : str or sequence of str
        Node color (scalar or per point) and scalar edge color.
    alpha : float
        Edge opacity.
    line_power : float
        Constant Plotly line width, matching R's ``lwd=line.power`` quirk.
    **scene_kwargs
        Plotly layout options. ``size`` is an alias for marker size.

    Returns
    -------
    plotly.graph_objects.Figure
        A scene with one point per cell and one segment per positive entry.

    Notes
    -----
    Requires the optional ``plot3d`` extra. The upstream discarded Delaunay
    call is retained for validation/error parity.
    """
    try:
        import plotly.graph_objects as go
    except ImportError as exc:  # pragma: no cover - depends on optional install
        raise ImportError(
            "plot_network_3d requires Plotly; install the 'plot3d' extra with "
            "`pip install MERINGUE-python[plot3d]`."
        ) from exc
    from scipy.spatial import Delaunay

    positions = _position_frame(pos)
    if positions.shape[1] < 3:
        raise ValueError("pos must contain three coordinate columns")
    weights = adj if isinstance(adj, pd.DataFrame) else pd.DataFrame(adj)
    Delaunay(positions.iloc[:, :3].to_numpy(dtype=float))  # upstream discards the mesh
    kwargs = dict(scene_kwargs)
    marker_size = kwargs.pop("size", 4)
    if "scene" in kwargs:
        scene_options = dict(kwargs.pop("scene"))
    else:
        scene_options = {}
    scene_options.setdefault("aspectmode", "data")
    figure = go.Figure()
    figure.update_layout(scene=scene_options, **kwargs)
    edge_rgb = _named_rgb(line_col)
    rgba_string = f"rgba({int(edge_rgb[0]*255)},{int(edge_rgb[1]*255)},{int(edge_rgb[2]*255)},{alpha})"
    figure.add_trace(
        go.Scatter3d(
            x=positions.iloc[:, 0],
            y=positions.iloc[:, 1],
            z=positions.iloc[:, 2],
            mode="markers",
            marker={"color": _point_colors(col, len(positions)), "size": marker_size},
            name="cells",
        )
    )
    columns, rows = np.where(weights.to_numpy(dtype=float).T > 0)
    if len(rows):
        source = positions.iloc[rows, :3].to_numpy(dtype=float)
        target = positions.iloc[columns, :3].to_numpy(dtype=float)
        figure.add_trace(
            go.Scatter3d(
                x=np.column_stack([source[:, 0], target[:, 0], np.full(len(rows), np.nan)]).ravel(),
                y=np.column_stack([source[:, 1], target[:, 1], np.full(len(rows), np.nan)]).ravel(),
                z=np.column_stack([source[:, 2], target[:, 2], np.full(len(rows), np.nan)]).ravel(),
                mode="lines",
                line={"color": rgba_string, "width": line_power},
                name="edges",
            )
        )
    return figure


def interpolate(
    pos: pd.DataFrame,
    gexp: pd.Series | np.ndarray,
    scale: bool = True,
    trim: float = 0,
    zlim: tuple[float, float] | None = None,
    fill: bool = True,
    bin_size: int = 100,
    col: Sequence[str] | None = None,
    plot: bool = True,
    *,
    ax: Any = None,
    show: bool = True,
    **plot_kwargs: Any,
) -> dict[str, Any]:
    """Interpolate a spatial feature and optionally render its grid.

    Parameters
    ----------
    pos : pd.DataFrame
        Cell coordinates in the first two columns.
    gexp : pd.Series or np.ndarray
        Named feature values, optionally covering only a subset of cells.
    scale : bool
        Center and sample-standard-deviation scale values before clipping.
    trim : float
        Quantile winsorization threshold in [0, 0.5].
    zlim : tuple of float, optional
        Clipping range; defaults to the unscaled feature range.
    fill : bool
        Fill unobserved cells with zero instead of removing them.
    bin_size : int
        Number of grid bins per axis.
    col : sequence of str, optional
        Blue-white-red palette by default.
    plot : bool
        Render the grid as an image.
    ax : matplotlib.axes.Axes, optional
        Existing axes.
    show : bool
        Call pyplot.show before returning.
    **plot_kwargs
        Additional Matplotlib imshow options; ``main`` maps to ``title``.

    Returns
    -------
    dict
        Grid axes ``x`` and ``y`` and grid DataFrame ``z`` (x rows, y columns).
    """
    if col is None:
        col = color_ramp_palette(["blue", "white", "red"])(100)
    result = interpolate_grid(pos, gexp, scale=scale, trim=trim, zlim=zlim, fill=fill, bin_size=bin_size)
    if plot:
        from matplotlib.colors import ListedColormap

        axis = _axes(ax)
        kwargs = _rename_plot_kwargs(plot_kwargs)
        title = kwargs.pop("title", None)
        grid = result["z"].to_numpy().T
        axis.imshow(
            grid,
            origin="lower",
            extent=(result["x"].iloc[0], result["x"].iloc[-1], result["y"].iloc[0], result["y"].iloc[-1]),
            aspect="auto",
            interpolation="nearest",
            cmap=ListedColormap(list(col)),
            vmin=float(np.nanmin(grid)),
            vmax=float(np.nanmax(grid)),
            **kwargs,
        )
        if title is not None:
            axis.set_title(title)
        axis.set_axis_off()
        _finish(axis, show)
    return result


def plot_inter_cell_type_spatial_cross_cor(
    gexp_a: pd.Series,
    gexp_b: pd.Series,
    group_a: Sequence[str],
    group_b: Sequence[str],
    weight: pd.DataFrame,
    fun: Any = np.mean,
    *,
    ax: Any = None,
    show: bool = True,
    **plot_kwargs: Any,
) -> Any:
    """Plot gene A against aggregated neighboring gene B expression.

    Parameters
    ----------
    gexp_a, gexp_b : pd.Series
        Named gene-expression vectors.
    group_a : sequence of str
        Cells used as scatter observations.
    group_b : sequence of str
        Accepted for API compatibility; upstream does not use this argument
        when selecting neighbors (all weight-one neighbors contribute).
    weight : pd.DataFrame
        Cell adjacency matrix; entries exactly equal to one are neighbors.
    fun : callable
        Aggregator applied to each neighbor's gene-B vector, default mean.
    ax : matplotlib.axes.Axes, optional
        Existing axes.
    show : bool
        Call pyplot.show before returning.
    **plot_kwargs
        Additional Matplotlib scatter options; ``main`` maps to ``title``.

    Returns
    -------
    matplotlib.axes.Axes
        Axes containing the group-A scatter plot.
    """
    weights = weight if isinstance(weight, pd.DataFrame) else pd.DataFrame(weight)
    neighbors = [[str(name) for name in weights.columns[weights.loc[cell].to_numpy(dtype=float) == 1]] for cell in group_a]
    foo = gexp_a.reindex(group_a).to_numpy(dtype=float)
    bar = np.asarray([fun(gexp_b.reindex(names).to_numpy(dtype=float)) for names in neighbors], dtype=float)
    axis = _axes(ax)
    kwargs = _rename_plot_kwargs(plot_kwargs)
    title = kwargs.pop("title", None)
    axis.set_xlabel("gene A expression for cells in group A")
    axis.set_ylabel("gene B expression for neighbors in group B")
    axis.scatter(foo, bar, **kwargs)
    if title is not None:
        axis.set_title(title)
    return _finish(axis, show)


def rotate_pos(pos: pd.DataFrame, theta: float) -> pd.DataFrame:
    """Rotate two-dimensional positions counterclockwise by radians.

    Parameters
    ----------
    pos : pd.DataFrame
        Exactly two coordinate columns with cell row names.
    theta : float
        Rotation angle in radians.

    Returns
    -------
    pd.DataFrame
        Rotated positions with the original row and column names.
    """
    positions = _position_frame(pos)
    if positions.shape[1] != 2:
        raise ValueError("pos must have exactly two columns")
    cosine, sine = math.cos(theta), math.sin(theta)
    rotation = np.asarray([[cosine, -sine], [sine, cosine]])
    rotated = positions.to_numpy(dtype=float) @ rotation.T
    return pd.DataFrame(rotated, index=positions.index, columns=positions.columns)


def signed_lisa_plot(
    gexp: pd.Series,
    pos: pd.DataFrame,
    weight: pd.DataFrame,
    zlim: tuple[float, float] = (-2, 2),
    *,
    ax: Any = None,
    show: bool = True,
    **plot_kwargs: Any,
) -> Any:
    """Plot signed local Moran scores over a spatial embedding.

    Parameters
    ----------
    gexp : pd.Series
        Named feature values.
    pos : pd.DataFrame
        Cell coordinates.
    weight : pd.DataFrame
        Cell adjacency matrix.
    zlim : tuple of float
        Clipping range for scaled expression before taking its sign.
    ax : matplotlib.axes.Axes, optional
        Existing axes.
    show : bool
        Call pyplot.show before returning.
    **plot_kwargs
        Options forwarded to :func:`plot_embedding`.

    Returns
    -------
    matplotlib.axes.Axes
        Axes containing the signed-LISA embedding.
    """
    from .correlation import lisa_test

    # R uses the observed weight-order LISA statistics directly, names them in
    # expression order, and applies the clipped expression-order sign once.
    observed = lisa_test(gexp, weight)["observed"].to_numpy(dtype=float)
    raw = gexp.to_numpy(dtype=float)
    scaled = (raw - raw.mean()) / raw.std(ddof=1)
    clipped = np.clip(scaled, zlim[0], zlim[1])
    signed = pd.Series(observed * np.sign(clipped), index=gexp.index)
    return plot_embedding(
        pos,
        colors=signed,
        gradient_palette=color_ramp_palette(["darkgreen", "white", "darkorange"])(100),
        ax=ax,
        show=show,
        **plot_kwargs,
    )

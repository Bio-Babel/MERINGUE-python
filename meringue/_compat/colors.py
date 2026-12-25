"""R-compatible color helpers for MERINGUE plotting (R source: plot.R)."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

__all__ = [
    "are_colors",
    "color_ramp_palette",
    "fac2col",
    "map2col",
    "rainbow",
]


def _require_matplotlib() -> Any:
    try:
        import matplotlib
    except ImportError as exc:  # pragma: no cover - depends on optional install
        raise ImportError(
            "MERINGUE plotting requires matplotlib; install the 'plot' extra "
            "with `pip install MERINGUE-python[plot]`."
        ) from exc
    return matplotlib


def _rgb_hex(rgb: np.ndarray) -> str:
    values = np.clip(np.floor(np.asarray(rgb, dtype=float) * 255.0 + 0.5 + 1e-12), 0, 255)
    return "#" + "".join(f"{int(value):02X}" for value in values[:3])


def _named_rgb(color: str) -> np.ndarray | None:
    """Convert one R color to sRGB in [0, 1], or return None."""
    _require_matplotlib()
    from matplotlib.colors import is_color_like, to_rgb

    try:
        if not isinstance(color, str) or color == "":
            return None
        if re.fullmatch(r"#[0-9a-fA-F]{3,4}|#[0-9a-fA-F]{6}|#[0-9a-fA-F]{8}", color):
            return np.asarray(to_rgb(color), dtype=float)
        if re.fullmatch(r"(?:rgb|hsv|hcl)\([^)]*\)", color):
            return None
        # R's named "grey"/"gray" is 190, unlike CSS/matplotlib's 128.
        grey_match = re.fullmatch(r"gr[ae]y(\d{1,3})", color)
        if color in {"grey", "gray"}:
            return np.full(3, 190.0 / 255.0)
        if grey_match:
            level = int(grey_match.group(1))
            if 0 <= level <= 100:
                value = round(255 * level / 100) / 255.0
                return np.full(3, value)
        # R accepts a small set of aliases not present in CSS.
        if color == "transparent":
            return np.zeros(3)
        if is_color_like(color):
            return np.asarray(to_rgb(color), dtype=float)
    except (ValueError, TypeError):
        return None
    return None


def are_colors(x: Any) -> bool | np.ndarray:
    """Check whether values are valid R color strings.

    Parameters
    ----------
    x : object
        A scalar or sequence of putative colors.

    Returns
    -------
    bool or np.ndarray
        A boolean for scalar input and a boolean array for sequence input.
        Missing values return ``False``.
    """
    _require_matplotlib()
    if isinstance(x, (str, bytes)) or not isinstance(x, (Sequence, np.ndarray, pd.Series, pd.Index)):
        return bool(pd.isna(x) or (isinstance(x, str) and _named_rgb(x) is not None))
    values = list(x)
    if not values and isinstance(x, pd.Series) and pd.api.types.is_numeric_dtype(x.dtype):
        return False
    return np.asarray([pd.isna(value) or (isinstance(value, str) and _named_rgb(value) is not None) for value in values], dtype=bool)


def rainbow(n: int, s: float = 1, v: float = 1) -> np.ndarray:
    """Generate R's ``rainbow`` palette (HSV hues).

    Parameters
    ----------
    n : int
        Number of colors.
    s : float
        Chroma scale in [0, 1].
    v : float
        Lightness scale in [0, 1].

    Returns
    -------
    np.ndarray
        Uppercase hexadecimal color strings.
    """
    if n < 0:
        raise ValueError("invalid number of colors")
    if n == 0:
        return np.asarray([], dtype=object)
    hues = np.linspace(0.0, (n - 1.0) / n, n)
    import colorsys

    return np.asarray([_rgb_hex(colorsys.hsv_to_rgb(h, s, v)) for h in hues], dtype=object)


def color_ramp_palette(colors: Sequence[str] | np.ndarray) -> Any:
    """Return an R-style interpolating color-ramp function.

    Parameters
    ----------
    colors : sequence of str
        Two or more R colors defining the ramp anchors.

    Returns
    -------
    callable
        Function of an integer size returning hexadecimal colors.
    """
    anchors = list(colors)
    if len(anchors) < 2:
        raise ValueError("must have at least two colors in colorRampPalette")
    rgb = np.asarray([_named_rgb(color) for color in anchors], dtype=float)
    if rgb.shape != (len(anchors), 3) or not np.isfinite(rgb).all():
        raise ValueError("invalid color in colorRampPalette")
    # R's colorRamp defaults to linear RGB (not Lab), and rgb() truncates.
    def ramp(n: int) -> np.ndarray:
        if n < 0:
            raise ValueError("invalid number of colors")
        if n == 0:
            return np.asarray([], dtype=object)
        grid = np.linspace(0, 1, n)
        left = np.minimum((grid * (len(anchors) - 1)).astype(int), len(anchors) - 2)
        fraction = grid * (len(anchors) - 1) - left
        interpolated = rgb[left] * (1 - fraction[:, None]) + rgb[left + 1] * fraction[:, None]
        return np.asarray(["#" + "".join(f"{int(value * 255):02X}" for value in color) for color in interpolated], dtype=object)

    return ramp


def _r_set_seed(seed: int) -> None:
    """Set R's default Mersenne-Twister/Inversion/Rejection stream."""
    global _R_MT_STATE, _R_MT_INDEX
    value = int(seed) & 0xFFFFFFFF
    for _ in range(50):
        value = (69069 * value + 1) & 0xFFFFFFFF
    state = []
    for _ in range(625):
        value = (69069 * value + 1) & 0xFFFFFFFF
        state.append(value)
    # R's historical MT initialization leaves its first generated word as mti.
    _R_MT_STATE = state[1:]
    _R_MT_INDEX = 624


_R_MT_STATE: list[int] = []
_R_MT_INDEX = 624


def _r_unif() -> float:
    global _R_MT_INDEX
    if _R_MT_INDEX >= 624:
        state = _R_MT_STATE
        for i in range(624):
            y = (state[i] & 0x80000000) | (state[(i + 1) % 624] & 0x7FFFFFFF)
            state[i] = state[(i + 397) % 624] ^ (y >> 1) ^ (0x9908B0DF if y & 1 else 0)
        _R_MT_INDEX = 0
    y = _R_MT_STATE[_R_MT_INDEX]
    _R_MT_INDEX += 1
    y ^= y >> 11
    y ^= (y << 7) & 0x9D2C5680
    y ^= (y << 15) & 0xEFC60000
    y ^= y >> 18
    value = (y & 0xFFFFFFFF) / 2**32
    return 2**-33 if value <= 0 else 1.0 - 2**-33 if 1.0 - value <= 0 else value


def _r_unif_index(n: int) -> int:
    bits = int(math.ceil(math.log2(n)))
    while True:
        value = 0
        for _ in range(0, bits + 1, 16):
            value = 65536 * value + int(_r_unif() * 65536)
        value &= (1 << bits) - 1
        if value < n:
            return value


def _r_sample(values: np.ndarray) -> np.ndarray:
    remaining = list(values)
    result = []
    while remaining:
        index = _r_unif_index(len(remaining))
        result.append(remaining[index])
        remaining[index] = remaining[-1]
        remaining.pop()
    return np.asarray(result, dtype=values.dtype)


def _factor_levels(x: pd.Series) -> list[Any]:
    if isinstance(x.dtype, pd.CategoricalDtype):
        levels = list(x.cat.categories)
    else:
        values = x.dropna().unique()
        if pd.api.types.is_numeric_dtype(x.dtype):
            levels = sorted(values.tolist())
        else:
            levels = sorted(values.tolist(), key=str)
    return levels


def fac2col(
    x: pd.Series,
    s: float = 1,
    v: float = 1,
    shuffle: bool = False,
    min_group_size: int = 1,
    return_details: bool = False,
    unclassified_cell_color: str = "lightgrey",
    level_colors: Sequence[str] | None = None,
) -> pd.Series | dict[str, Any]:
    """Map factor values to R rainbow colors.

    Parameters
    ----------
    x : pd.Series
        Factor-like cell labels.
    s, v : float
        Rainbow chroma and lightness scales.
    shuffle : bool
        Shuffle the palette using R's default sample RNG stream.
    min_group_size : int
        Levels with fewer cells become unclassified and are dropped.
    return_details : bool
        Return ``{"colors", "palette"}`` instead of only cell colors.
    unclassified_cell_color : str
        Color for missing and filtered levels.
    level_colors : sequence of str, optional
        Explicit level colors; extra entries are ignored.

    Returns
    -------
    pd.Series or dict
        Cell colors, optionally together with the level palette.
    """
    series = x if isinstance(x, pd.Series) else pd.Series(x)
    levels = _factor_levels(series)
    all_levels_removed = False
    if min_group_size > 1:
        counts = series.value_counts(sort=False)
        levels = [level for level in levels if counts.get(level, 0) >= min_group_size]
        all_levels_removed = not levels
        # R's logical level subscript runs past levels(x) when a small NA
        # group exists, yielding an explicit NA level that receives a color.
        if series.isna().any() and (int(series.isna().sum()) < min_group_size or all_levels_removed):
            levels.append(np.nan)
    if level_colors is None:
        palette_values = rainbow(len(levels), s=s, v=v)
    else:
        supplied = list(level_colors)[: len(levels)]
        palette_values = np.asarray(supplied + [None] * (len(levels) - len(supplied)), dtype=object)
    original_levels = list(levels)
    if shuffle:
        permutation = _r_sample(np.arange(len(levels)))
        palette_values = palette_values[permutation]
        levels = [levels[index] for index in permutation]
    palette = pd.Series(palette_values, index=pd.Index(levels, name=series.index.name), dtype=object)
    mapped = pd.Series(np.asarray([unclassified_cell_color] * len(series), dtype=object), index=series.index, name=series.name)
    # R indexes the shuffled palette positionally by the original factor codes.
    for level, color in zip(original_levels, palette_values):
        selected = series.isna() if pd.isna(level) else series == level
        if pd.isna(level) and all_levels_removed:
            selected = pd.Series(True, index=series.index)
        mapped.loc[selected] = color if color is not None else unclassified_cell_color
    if return_details:
        return {"colors": mapped, "palette": palette}
    return mapped


def map2col(
    x: pd.Series,
    pal: Sequence[str] | np.ndarray | None = None,
    na_col: str = "lightgrey",
    limits: Sequence[float] | None = None,
) -> pd.Series:
    """Map numeric values through a palette using R's ``findInterval``.

    Parameters
    ----------
    x : pd.Series
        Named numeric values.
    pal : sequence of str, optional
        Palette; defaults to blue-grey-red.
    na_col : str
        Color for missing or unnamed values.
    limits : sequence of float, optional
        Two-value color limits; defaults to the observed range.

    Returns
    -------
    pd.Series
        Colors aligned to ``x``'s names and order.
    """
    series = x if isinstance(x, pd.Series) else pd.Series(x)
    if pal is None:
        pal = color_ramp_palette(["blue", "grey", "red"])(100)
    palette = np.asarray(list(pal), dtype=object)
    result = pd.Series([na_col] * len(series), index=series.index, dtype=object, name=series.name)
    observed = series.dropna().to_numpy(dtype=float)
    if limits is None:
        if len(observed) == 0:
            raise ValueError("'from' must be a finite number")
        limits = [np.min(observed), np.max(observed)]
    if len(limits) != 2 or limits[0] > limits[1]:
        raise ValueError("limits must contain an ordered lower and upper bound")
    # Upstream assigns through names(y); a wholly unnamed vector stays gray.
    if series.index.isna().all() or len(series.index) == 0 or isinstance(series.index, pd.RangeIndex):
        return result
    breaks = np.linspace(limits[0], limits[1], len(palette) + 1)
    for position, (name, value) in enumerate(series.items()):
        if pd.isna(value):
            continue
        interval = int(np.clip(np.searchsorted(breaks, value, side="right") - 1, 0, len(palette) - 1))
        matches = np.flatnonzero(series.index == name)
        if len(matches):
            result.iloc[matches[0]] = palette[interval]
    return result

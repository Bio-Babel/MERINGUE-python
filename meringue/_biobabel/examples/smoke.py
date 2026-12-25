"""Tiny offline smoke path for the MERINGUE spatial-analysis contract."""

from __future__ import annotations

import numpy as np
import pandas as pd


def main() -> None:
    import meringue

    cells = [f"cell_{i}" for i in range(8)]
    counts = pd.DataFrame(
        [
            [5, 2, 1, 4, 3, 2, 5, 1],
            [1, 4, 6, 2, 1, 5, 2, 4],
            [3, 1, 2, 5, 6, 1, 4, 2],
            [2, 5, 1, 3, 2, 4, 1, 5],
        ],
        index=[f"gene_{i}" for i in range(4)],
        columns=cells,
    )
    pos = pd.DataFrame(
        {
            "x": [0.0, 1.0, 2.0, 3.0, 0.0, 1.0, 2.0, 3.0],
            "y": [0.0, 0.0, 0.0, 0.0, 1.0, 1.2, 1.0, 1.3],
        },
        index=cells,
    )

    clean = meringue.clean_counts(counts, plot=False)
    normalized = meringue.normalize_counts(clean, log=False, verbose=False)
    weight = meringue.get_spatial_neighbors(pos.loc[clean.columns], verbose=False)
    patterns = meringue.get_spatial_patterns(normalized, weight, verbose=False)
    selected = meringue.filter_spatial_patterns(
        normalized,
        patterns,
        weight,
        alpha=1.0,
        min_percent_cells=0.0,
        verbose=False,
    )

    assert clean.shape == counts.shape
    assert weight.shape == (len(cells), len(cells))
    assert list(patterns.columns) == ["observed", "expected", "sd", "p.value", "p.adj"]
    assert len(selected) == len(patterns)
    print("meringue smoke OK:", clean.shape, weight.shape, len(selected))


if __name__ == "__main__":
    main()

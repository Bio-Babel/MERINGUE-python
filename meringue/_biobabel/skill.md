---
name: use-meringue
description: Use MERINGUE-python for spatial transcriptomics graphs, spatial autocorrelation, cross-correlation, clustering, and R-compatible visualization.
---

# meringue

MERINGUE-python ports the R MERINGUE toolkit for spatially resolved
transcriptomics. Expression matrices are **genes × cells**, positions are
**cells × coordinates**, and named adjacency rows/columns identify cells.

## When to use

Use it to build Delaunay or nearest-neighbor graphs, test Moran's I and LISA,
compare spatial cross-correlation, cluster cells with or without spatial edge
weights, find marker genes, and render spatial networks or expression maps.
Do not use it as a general non-spatial differential-expression package, as an R
runtime, or for interactive app/3D work without the optional `app`/`plot3d`
extras.

## Entry points

Start with `clean_counts` → `normalize_counts` →
`get_spatial_neighbors` → `get_spatial_patterns` →
`filter_spatial_patterns`. Use `get_clusters` or
`get_spatially_informed_clusters` for cell communities,
`get_differential_genes` for markers, and `spatial_cross_cor_matrix` plus
`group_sig_spatial_patterns` for spatial modules.

```python
import meringue

clean = meringue.clean_counts(counts, plot=False)
pos = pos.loc[clean.columns]
normalized = meringue.normalize_counts(clean, log=False, verbose=False)
weight = meringue.get_spatial_neighbors(pos, verbose=False)
patterns = meringue.get_spatial_patterns(normalized, weight, verbose=False)
selected = meringue.filter_spatial_patterns(normalized, patterns, weight, verbose=False)
```

For details: `biobabel.describe_package(import_name="meringue")`.

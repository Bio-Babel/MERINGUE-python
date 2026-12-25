# API Reference

MERINGUE-python exports 34 R-derived functions and two data loaders from the `meringue` package root. The reference below groups them by module. Signatures, parameter descriptions, return types, and compatibility notes are rendered from the implementation docstrings.

See [Python API conventions](index.md#python-api-conventions) for naming, container, identifier, and plotting conventions. Optional Plotly and Shiny dependencies are loaded only by the functions that need them.

## Data Access

Load bundled example/test assets or staged tutorial/reference assets.

::: meringue.data
    options:
        members:
            - load_bundled_dataset
            - load_staged_dataset

## Preprocessing

Filter count matrices and normalize library depth.

::: meringue.preprocessing
    options:
        members:
            - clean_counts
            - normalize_counts

## Expression Statistics

Wilcoxon differential expression, winsorization, and overdispersion detection.

::: meringue.expression
    options:
        members:
            - get_differential_genes
            - winsorize
            - get_overdispersed_genes

## Spatial Statistics

Moran's I, spatial cross-correlation, LISA, and permutation tests.

::: meringue.correlation
    options:
        members:
            - get_pv
            - moran_test
            - moran_permutation_test
            - spatial_cross_cor_matrix
            - spatial_cross_cor
            - inter_cell_type_spatial_cross_cor
            - lisa_test
            - signed_lisa
            - spatial_cross_cor_test
            - spatial_cross_cor_tor_test

## Spatial Patterns

Spatial neighbor construction, gene-level spatial patterns, filtering, and pattern grouping.

::: meringue.spatial
    options:
        members:
            - get_spatial_neighbors
            - get_spatial_patterns
            - filter_spatial_patterns
            - group_sig_spatial_patterns

## Nearest Neighbors

KNN, MNN, background-neighbor, cross-layer, and inter-cell-type graphs.

::: meringue.neighbors
    options:
        members:
            - get_knn
            - get_mnn
            - get_bnn
            - get_cross_layer_neighbors
            - get_inter_cell_type_weight

## Clustering

Transcriptional and spatially informed Louvain clustering.

::: meringue.clustering
    options:
        members:
            - get_clusters
            - get_spatially_informed_clusters

## Plotting and Interpolation

Embeddings, networks, interpolation, signed-LISA maps, and coordinate rotation. Matplotlib functions return `Axes`; the 3D network function returns a Plotly `Figure`.

::: meringue.plotting
    options:
        members:
            - plot_embedding
            - plot_network
            - plot_network_3d
            - interpolate
            - plot_inter_cell_type_spatial_cross_cor
            - rotate_pos
            - signed_lisa_plot

## Shiny App

Construct an interactive Python Shiny app without starting a server. Requires the `app` extra.

::: meringue.app
    options:
        members:
            - make_app

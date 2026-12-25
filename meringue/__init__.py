"""MERINGUE-python: a pandas-native port of the R MERINGUE package."""

from __future__ import annotations

from .app import make_app
from .clustering import get_clusters, get_spatially_informed_clusters
from .correlation import (
    get_pv,
    inter_cell_type_spatial_cross_cor,
    lisa_test,
    moran_permutation_test,
    moran_test,
    signed_lisa,
    spatial_cross_cor,
    spatial_cross_cor_matrix,
    spatial_cross_cor_test,
    spatial_cross_cor_tor_test,
)
from .data import load_bundled_dataset, load_staged_dataset
from .expression import get_differential_genes, get_overdispersed_genes, winsorize
from .neighbors import (
    get_bnn,
    get_cross_layer_neighbors,
    get_inter_cell_type_weight,
    get_knn,
    get_mnn,
)
from .plotting import (
    interpolate,
    plot_embedding,
    plot_inter_cell_type_spatial_cross_cor,
    plot_network,
    plot_network_3d,
    rotate_pos,
    signed_lisa_plot,
)
from .preprocessing import clean_counts, normalize_counts
from .spatial import (
    filter_spatial_patterns,
    get_spatial_neighbors,
    get_spatial_patterns,
    group_sig_spatial_patterns,
)

__version__ = "0.1.0"

__all__ = [
    "clean_counts", "filter_spatial_patterns", "get_bnn", "get_clusters",
    "get_cross_layer_neighbors", "get_differential_genes",
    "get_inter_cell_type_weight", "get_knn", "get_mnn",
    "get_overdispersed_genes", "get_pv", "get_spatial_neighbors",
    "get_spatial_patterns", "get_spatially_informed_clusters",
    "group_sig_spatial_patterns", "inter_cell_type_spatial_cross_cor",
    "interpolate", "lisa_test", "make_app", "moran_permutation_test",
    "moran_test", "normalize_counts", "plot_embedding",
    "plot_inter_cell_type_spatial_cross_cor", "plot_network",
    "plot_network_3d", "rotate_pos", "signed_lisa", "signed_lisa_plot",
    "spatial_cross_cor", "spatial_cross_cor_matrix", "spatial_cross_cor_test",
    "spatial_cross_cor_tor_test", "winsorize", "load_bundled_dataset",
    "load_staged_dataset",
]

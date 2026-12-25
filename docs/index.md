# MERINGUE-python

MERINGUE-python is a Python port of [MERINGUE](https://github.com/JEFworks-Lab/MERINGUE), an R toolkit for spatially resolved transcriptomics. It provides MERINGUE's count preprocessing, differential expression, spatial autocorrelation, spatial cross-correlation, nearest-neighbor graphs, clustering, and visualization workflows.

The port targets **MERINGUE 1.0** and covers all **34 R exports**. Computations use pandas and SciPy arrays, compiled C++/Armadillo kernels, and an ANN-compatible nearest-neighbor implementation. R, Rcpp, and rpy2 are not runtime dependencies.

## Installation

From a source checkout:

```bash
git clone https://github.com/Bio-Babel/MERINGUE-python.git
cd MERINGUE-python
python -m pip install .
```

Building the native extension requires Python 3.10 or newer and a C++17 compiler. CMake, pybind11 and scikit-build-core are fetched automatically as build dependencies. The Armadillo headers are vendored in `third_party/armadillo` and used header-only. To build against another copy, set `ARMADILLO_INCLUDE_DIR` to a directory that contains `<armadillo>`. Installed wheels include the compiled statistical and nearest-neighbor kernels and do not need a compiler at runtime.

Optional features are installed as extras:

```bash
python -m pip install -e ".[plot3d]"     # 3D Plotly networks
python -m pip install -e ".[app]"        # Shiny app
python -m pip install -e ".[tutorials]"  # notebook dependencies
```

To build or preview this documentation:

```bash
python -m pip install -e ".[docs]"
mkdocs build
mkdocs serve
```

## Quick Start

This example uses the small mOB subset bundled with the package, so it needs no external data download. Expression matrices keep MERINGUE's **genes × cells** orientation; positions contain one row per cell. The bundled subset is intended as a runnable demonstration, not a substitute for a full analysis dataset.

```python
import meringue

# Load bundled Python-native data (genes x cells expression, cells x 2 positions).
dataset = meringue.load_bundled_dataset("reduced_datasets")["mOB"]
counts = dataset["expression"].fillna(0)

# Filter low-quality genes/cells, then normalize counts.
clean = meringue.clean_counts(counts, plot=False)
pos = dataset["pos"].loc[clean.columns]  # keep cells retained by clean_counts
normalized = meringue.normalize_counts(clean, verbose=False)

# Build a spatial neighbor graph and calculate Moran's I per gene.
weight = meringue.get_spatial_neighbors(pos, verbose=False)
patterns = meringue.get_spatial_patterns(normalized, weight, verbose=False)
significant = meringue.filter_spatial_patterns(
    normalized, patterns, weight, verbose=False,
)

# Draw the graph; Matplotlib and Plotly plotting functions return figure objects.
ax = meringue.plot_network(pos, weight, show=False)
ax.set_title("mOB spatial neighbors")
ax.figure.savefig("mOB_neighbors.png", dpi=150, bbox_inches="tight")
```

The two public data loaders return dictionaries of pandas objects:

- `load_bundled_dataset(name)` reads a package resource, such as `purkinje`, `receptorLigandInfo`, `test_fixtures`, `reduced_datasets`, or `schema_edge_cases`.
- `load_staged_dataset(name)` resolves tutorial/reference assets through the generated local-staging → cache → registry resolver, such as `mOB`, `BCL`, `drosophila`, `mouseCoronal`, `simulation`, or `spatial_clustering`.

Names passed to loaders are bundle stems without `.zip` or path components. The full tutorials use the remote datasets, which are downloaded on first use from [Zenodo record 25498370](https://zenodo.org/records/25498370), checked against a SHA-256 digest, and cached in `~/.cache/MERINGUE-python/`.

## Tutorials

Each notebook ports the complete corresponding R vignette, with executed outputs and explanatory notes. Open the [API Reference](api.md) for signatures and return contracts.

- [mOB analysis](tutorials/mOB_analysis.ipynb): quality control, clustering, differential expression, spatial patterns, cross-correlation, pattern grouping, and signed LISA.
- [BCL analysis](tutorials/BCL_analysis.ipynb): per-section and cross-layer neighbors, spatial patterns, filtering, and visualization.
- [drosophila 3D analysis](tutorials/drosophila_3D_analysis.ipynb): 3D spatial graphs, patterns, projections, grouping, and optional Plotly networks.
- [mouse coronal analysis](tutorials/mouseCoronal.ipynb): transcriptional and spatial clustering, marker expression, spatial patterns, and pattern grouping.
- [Spatial cross-correlation simulations](tutorials/simulation.ipynb): controlled examples comparing Pearson correlation with SCC and permutation tests.
- [Spatially informed transcriptional clustering](tutorials/spatial_clustering.ipynb): transcriptional versus spatially informed clustering and differential expression.

## Python API conventions

Public functions use `snake_case`; R camelCase and dotted argument names become snake_case. Notable mappings include `N` → `n`, `W` → `w`, and `filterDist` → `filter_dist`. Primary operands retain their R order. R `...` arguments become explicit plotting keyword arguments or `**plot_kwargs` where the port forwards them.

- **Inputs:** pandas `DataFrame` for matrices/data frames, `Series` for vectors/categoricals, and SciPy-backed sparse DataFrame columns for sparse counts.
- **Identifiers:** rows and columns preserve R names and order. Expression stays genes × cells; positions and weights align by cell identifier.
- **Results:** R lists become dictionaries; factors become categorical Series with their level order retained.
- **Plots:** Matplotlib functions return `Axes`; `plot_network_3d` returns a Plotly `Figure`. R's invisible `NULL` is not reproduced.

## Compatibility and scope

The Python API is intentionally idiomatic while preserving R's numerical semantics and upstream quirks. It is not a bit-for-bit port of every backend:

- SciPy `griddata` replaces akima interpolation; cocircular/degenerate triangulations can differ.
- The local TPRS/GCV.Cp implementation reproduces fitted values and gene selection within documented tolerances, not raw mgcv optimizer state.
- Moran permutations match R's random stream at `ncores=1`; cross-core Moran streams are not reproduced.
- Louvain communities are compared as seed distributions (Python-vs-R adjusted Rand index and modularity over 30 seeds) because backend RNG streams differ; the kNN graph itself matches R exactly.
- `get_overdispersed_genes(details=False)` returns gene names rather than R's cell-barcode/`NA` output, matching R's `details$ods`.
- `make_app` constructs a Python Shiny app without starting a server, unlike noninteractive R's `NULL` return.

No MERINGUE export is deferred. See the port's `08_validation.md` validation report for quantitative tolerances, deliberate deviations, and data-build evidence.

# meringue-python

Python port of the R [**MERINGUE**](https://github.com/JEFworks-Lab/MERINGUE) package — characterizing spatial gene expression heterogeneity in spatially resolved transcriptomics data.

This port tracks MERINGUE 1.0 (`JEFworks-Lab/MERINGUE@c0d28fe`) and covers all 34 R exports:
- spatial neighbor graphs (Delaunay, cross-layer, mutual and bipartite kNN);
- Moran's I and permutation tests;
- LISA filtering and signed LISA;
- spatial cross-correlation and inter-cell-type spatial cross-correlation;
- spatial pattern grouping;
- transcriptional and spatially informed clustering;
- differential expression;
- the plotting helpers.

Numerical kernels from the R package's Rcpp code are compiled C++ (pybind11 and Armadillo). R, Rcpp and rpy2 are not runtime dependencies.

## Installation

Install from source. A C++17 compiler is required. The Armadillo headers are vendored in `third_party/`.

```bash
git clone https://github.com/Bio-Babel/MERINGUE-python.git
cd MERINGUE-python
pip install .
```

On systems with an old glibc (older than 2.28, such as CentOS 7 clusters), PyPI has no matching `igraph` wheel. Install the dependencies from conda-forge first, then the package:

```bash
conda create -n meringue -c conda-forge python=3.12 pip "numpy>=2" scipy "pandas>=2.2" "python-igraph>=1.0" matplotlib-base
conda activate meringue
pip install .
```

For local development:

```bash
pip install -e ".[dev]"
pytest
```

## Tutorials

Runnable notebooks under [`tutorials/`](tutorials/) reproduce the R MERINGUE vignettes. Install the extra dependencies with `pip install -e ".[tutorials]"`.

| Notebook | Topic |
|---|---|
| `mOB_analysis.ipynb` | Spatially unaware and spatially aware analysis of mouse olfactory bulb Spatial Transcriptomics data |
| `BCL_analysis.ipynb` | Single-section and multi-section (cross-layer) analysis of breast cancer lymph node sections |
| `drosophila_3D_analysis.ipynb` | Spatial patterning genes in the 3D *Drosophila* embryo (BDTNP) |
| `mouseCoronal.ipynb` | Intra-cluster spatial heterogeneity in a 10x Visium mouse coronal brain section |
| `simulation.ipynb` | Understanding spatial cross-correlation through simulations |
| `spatial_clustering.ipynb` | Spatially informed transcriptional clustering |

The example datasets are downloaded on first use and cached in `~/.cache/MERINGUE-python/`.

## Documentation

```bash
pip install -e ".[docs]"
mkdocs serve
```

## License

GPL-3.0-only, matching the upstream R MERINGUE. Vendored components keep their own licenses:
- Armadillo headers: Apache-2.0, see `third_party/armadillo/`.
- ANN library from RANN: see `meringue/_compat/_ann_vendor/COPYRIGHT`.

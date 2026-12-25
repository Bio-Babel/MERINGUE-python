# Vendored Armadillo headers

- Upstream: https://arma.sourceforge.net/ (Armadillo C++ linear algebra library)
- Version: 15.8.1. `include/` is copied unmodified from the upstream source
  tarball `armadillo-15.8.1.tar.xz`
  (sha256 `16f3248cb9c6479ee99e0e7e8e50a1b2f9597b1a0a7190861a7552b8516263a2`,
  the same checksum pinned by the conda-forge `armadillo` recipe), including
  the default `armadillo_bits/config.hpp`. The CMake-only template
  `config.hpp.cmake` is omitted.
- License: Apache-2.0. `LICENSE.txt` and `NOTICE.txt` are the upstream files.

MERINGUE-python's native extension uses Armadillo header-only. The build
defines `ARMA_DONT_USE_WRAPPER`, `ARMA_DONT_USE_BLAS`, `ARMA_DONT_USE_LAPACK`,
`ARMA_DONT_USE_SUPERLU` and `ARMA_DONT_USE_ARPACK`, so no external library is
linked or required. The headers are compiled into the extension and are not
installed with the wheel. To build against a different copy instead, set
`ARMADILLO_INCLUDE_DIR`.

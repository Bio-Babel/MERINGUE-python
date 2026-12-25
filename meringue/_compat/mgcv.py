"""Narrow NumPy/SciPy implementation of mgcv's Gaussian 1-D TPRS path.

Only the model used by :func:`meringue.expression.get_overdispersed_genes` is
implemented: ``v ~ s(m, k=k)`` with an intercept, the default thin-plate
regression spline, an absorbed sum-to-zero constraint, and GCV.Cp smoothing
parameter selection.  No general formula parser or external GAM dependency is
used.  The TPRS kernel, truncated eigenspace, constraint absorption, penalty
rescaling, and fixed-seed 2,000-knot subsample follow mgcv 1.9.4.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from scipy import linalg, optimize

from .stats import RMersenneTwister

__all__ = ["GaussianSmoothFit", "fit_linear", "fit_tprs_gcv"]


@dataclass
class GaussianSmoothFit:
    """Fitted values and diagnostics for MERINGUE's Gaussian smooth trend.

    Attributes
    ----------
    fitted
        Model fitted values at the supplied observations.
    residuals
        Response residuals, ``y - fitted``.
    edf
        Effective degrees of freedom (the trace of the smoother matrix).
    sp
        Selected smoothing parameter, or ``None`` for a linear model.
    gcv
        Generalized cross-validation score.
    rank
        Rank of the fitted design.
    knots
        TPRS knot locations after centering.
    coefficients
        Fitted coefficients in the shim's design parameterization.
    basis_mean
        Training means of the scaled raw TPRS basis, or ``None`` for a linear
        model.  Prediction centers new basis values on these means.
    """

    fitted: np.ndarray
    residuals: np.ndarray
    edf: float
    sp: float | None
    gcv: float
    rank: int
    knots: np.ndarray | None
    coefficients: np.ndarray
    _predictor: Callable[[np.ndarray], np.ndarray] = field(repr=False, compare=False)
    basis_mean: np.ndarray | None = field(default=None, repr=False, compare=False)

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Predict the fitted trend at new covariate values."""
        return self._predictor(np.asarray(x, dtype=float))


def fit_linear(m: np.ndarray, y: np.ndarray) -> GaussianSmoothFit:
    """Fit R's Gaussian ``lm(y ~ m)`` fallback using a least-squares solve.

    Parameters
    ----------
    m, y
        Finite predictor and response arrays of equal length.

    Returns
    -------
    GaussianSmoothFit
        Fitted values and residuals.  Rank-deficient fits use a minimum-norm
        least-squares solution; R's aliased coefficient reporting is not part
        of the returned MERINGUE object.
    """
    x = np.asarray(m, dtype=float)
    response = np.asarray(y, dtype=float)
    if x.ndim != 1 or response.ndim != 1 or len(x) != len(response):
        raise ValueError("m and y must be equal-length vectors")
    design = np.column_stack((np.ones(len(x)), x))
    coefficients, _, rank, _ = np.linalg.lstsq(design, response, rcond=None)
    fitted = design @ coefficients
    residuals = response - fitted
    edf = float(np.trace(np.linalg.pinv(design) @ design))
    gcv = float(len(x) * np.sum(residuals**2) / (len(x) - edf) ** 2)
    return GaussianSmoothFit(
        fitted=fitted,
        residuals=residuals,
        edf=edf,
        sp=None,
        gcv=gcv,
        rank=int(rank),
        knots=None,
        coefficients=coefficients,
        _predictor=lambda new_x: coefficients[0] + coefficients[1] * np.asarray(new_x, dtype=float),
    )


def _tp_kernel(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Evaluate mgcv's order-2, one-dimensional TPRS radial kernel."""
    distance = np.asarray(a, dtype=float)[:, None] - np.asarray(b, dtype=float)[None, :]
    r2 = distance * distance
    out = np.zeros_like(r2)
    positive = r2 > 0.0
    out[positive] = (r2[positive] ** 1.5) / 12.0
    return out


def _lanczos_largest_magnitude(
    matrix: np.ndarray,
    k: int,
    *,
    tolerance: float = np.finfo(float).eps**0.7,
    max_iter: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the largest-magnitude eigenpairs using mgcv-style Lanczos.

    The deterministic starting vector and twice-applied full reorthogonalization
    mirror mgcv's ``Rlanczos``.  Only the converged Ritz subspace is needed by
    the smoother; signs and rotations within that subspace do not alter fits.
    """
    n = matrix.shape[0]
    if matrix.shape != (n, n):
        raise ValueError("Lanczos matrix must be square")
    if not 0 < k <= n:
        raise ValueError("invalid Lanczos subspace dimension")
    if max_iter is None:
        max_iter = n
    q = np.zeros((n, max_iter + 1), dtype=float)
    state = 1
    for i in range(n):
        state = (state * 106 + 1283) % 6075
        q[i, 0] = state / 6075.0 - 0.5
    q[:, 0] /= np.linalg.norm(q[:, 0])
    alpha = np.zeros(max_iter, dtype=float)
    beta = np.zeros(max_iter, dtype=float)
    for j in range(max_iter):
        z = matrix @ q[:, j]
        alpha[j] = q[:, j] @ z
        z -= alpha[j] * q[:, j]
        if j:
            z -= beta[j - 1] * q[:, j - 1]
            for _ in range(2):
                for i in range(j + 1):
                    z -= (q[:, i] @ z) * q[:, i]
        beta[j] = np.linalg.norm(z)
        if j + 1 < max_iter:
            if beta[j] == 0.0:
                max_iter = j + 1
                break
            q[:, j + 1] = z / beta[j]
        if j >= k:
            tridiagonal = np.diag(alpha[: j + 1])
            if j:
                tridiagonal += np.diag(beta[:j], 1) + np.diag(beta[:j], -1)
            values, vectors = np.linalg.eigh(tridiagonal)
            order = np.argsort(values, kind="stable")
            left, right = 0, len(order) - 1
            selected: list[int] = []
            while len(selected) < min(k, len(order)):
                if abs(values[order[left]]) >= abs(values[order[right]]):
                    selected.append(int(order[left]))
                    left += 1
                else:
                    selected.append(int(order[right]))
                    right -= 1
            selected_arr = np.asarray(selected, dtype=int)
            norm_t = max(abs(values[0]), abs(values[-1]))
            errors = beta[j] * np.abs(vectors[-1, selected_arr])
            if np.all(errors <= norm_t * tolerance):
                basis = q[:, : j + 1] @ vectors[:, selected_arr]
                return basis, values[selected_arr]
    values, vectors = np.linalg.eigh(matrix)
    selected = np.argsort(np.abs(values), kind="stable")[-k:]
    return vectors[:, selected], values[selected]


@dataclass
class _TPRSModel:
    """Internal TPRS prediction representation."""

    center: float
    knots: np.ndarray
    u: np.ndarray
    z: np.ndarray
    eigenvalues: np.ndarray
    column_scale: np.ndarray
    coefficient_map: np.ndarray = field(default_factory=lambda: np.empty((0, 0)))

    def basis(self, x: np.ndarray) -> np.ndarray:
        """Build the raw truncated basis at ``x``."""
        centered = np.asarray(x, dtype=float) - self.center
        radial = _tp_kernel(centered, self.knots)
        spline = radial @ self.u
        truncated = spline @ self.z
        return np.column_stack((truncated, np.ones(len(centered)), centered))

    def predict(self, x: np.ndarray, smooth_coef: np.ndarray, intercept: float) -> np.ndarray:
        """Predict from the constrained smooth coefficients."""
        raw = self.basis(x) / self.column_scale
        return intercept + raw @ (self.coefficient_map @ smooth_coef)


def _build_tprs(m: np.ndarray, k: int, *, max_knots: int, seed: int) -> tuple[_TPRSModel, np.ndarray, np.ndarray]:
    """Construct mgcv's constrained and rescaled one-dimensional TPRS design."""
    n = len(m)
    center = float(np.mean(m))
    x = m - center
    unique = np.unique(x)
    supplied_knots = n > max_knots and len(unique) > max_knots
    if supplied_knots:
        # mgcv samples zero-based R indices and restores the caller's RNG.
        rng = RMersenneTwister(seed)
        indices = rng.sample(len(unique), max_knots) - 1
        knots = np.sort(unique[indices])
    else:
        knots = unique
    if len(knots) < k:
        raise ValueError("a term has fewer unique covariate combinations than specified maximum degrees of freedom")
    # In the no-explicit-knot branch mgcv uses the sorted unique data points.
    if not supplied_knots:
        lookup = None
    penalty_kernel = _tp_kernel(knots, knots)
    u, eigenvalues = _lanczos_largest_magnitude(penalty_kernel, k)
    polynomial = np.column_stack((np.ones(len(knots)), knots))
    # Null space of T'U: remove the two unpenalized polynomial directions.
    constraint = polynomial.T @ u
    z = linalg.null_space(constraint)
    if z.shape[1] != k - 2:
        raise np.linalg.LinAlgError("failed to construct TPRS identifiability constraint")
    model = _TPRSModel(
        center=center,
        knots=knots,
        u=u,
        z=z,
        eigenvalues=eigenvalues,
        column_scale=np.ones(k),
    )
    raw = model.basis(m)
    column_scale = np.sqrt(np.mean(raw * raw, axis=0))
    if np.any(column_scale == 0.0):
        raise np.linalg.LinAlgError("zero-width TPRS basis column")
    model.column_scale = column_scale
    raw /= column_scale
    basis_mean = np.mean(raw, axis=0)
    penalty = np.zeros((k, k), dtype=float)
    penalty[: k - 2, : k - 2] = z.T @ (eigenvalues[:, None] * z)
    penalty /= column_scale[:, None] * column_scale[None, :]
    norm_x_squared = float(np.sum(raw * raw))
    norm_s = float(np.linalg.norm(penalty, ord=2))
    penalty *= norm_x_squared / norm_s
    # Absorb mgcv's sum-to-zero constraint into the model intercept.  The QR
    # gives an equivalent k-1 dimensional smooth basis and transports penalty.
    centered = raw - np.mean(raw, axis=0)
    u_centered, singular, vh = np.linalg.svd(centered, full_matrices=False)
    reduced_rank = k - 1
    reduced_map = singular[:reduced_rank, None] * vh[:reduced_rank, :]
    model.coefficient_map = np.linalg.pinv(reduced_map)
    penalty = model.coefficient_map.T @ penalty @ model.coefficient_map
    design = np.column_stack((np.ones(n), u_centered[:, :reduced_rank]))
    return model, design, basis_mean


def fit_tprs_gcv(
    m: np.ndarray,
    y: np.ndarray,
    *,
    k: int = 5,
    max_knots: int = 2000,
    seed: int = 1,
) -> GaussianSmoothFit:
    """Fit a Gaussian 1-D TPRS trend with mgcv-compatible GCV.Cp selection.

    Parameters
    ----------
    m, y
        Covariate and response arrays.
    k
        Requested TPRS basis dimension.  As in mgcv, values below the
        one-dimensional minimum are increased to three.
    max_knots, seed
        mgcv's knot cap and its fixed RNG seed for the >2,000-unique branch.

    Returns
    -------
    GaussianSmoothFit
        Fitted values, residuals, effective degrees of freedom, smoothing
        parameter, and a prediction callable.
    """
    x = np.asarray(m, dtype=float)
    response = np.asarray(y, dtype=float)
    if x.ndim != 1 or response.ndim != 1 or len(x) != len(response):
        raise ValueError("m and y must be equal-length vectors")
    requested_k = max(int(k), 3)
    model, design, basis_mean = _build_tprs(x, requested_k, max_knots=max_knots, seed=seed)
    n, p = design.shape
    # Recover the smooth penalty by rebuilding from model internals.
    penalty = np.zeros((p, p), dtype=float)
    penalty_smooth = np.zeros((requested_k, requested_k), dtype=float)
    penalty_smooth[: requested_k - 2, : requested_k - 2] = model.z.T @ (model.eigenvalues[:, None] * model.z)
    penalty_smooth /= model.column_scale[:, None] * model.column_scale[None, :]
    norm_x_squared = float(np.sum(design[:, 1:] ** 2))
    penalty_smooth *= norm_x_squared / float(np.linalg.norm(penalty_smooth, ord=2))
    penalty_smooth = model.coefficient_map.T @ penalty_smooth @ model.coefficient_map
    penalty[1:, 1:] = penalty_smooth
    xtx = design.T @ design
    xty = design.T @ response

    def evaluate(log_sp: float) -> tuple[float, np.ndarray, float, np.ndarray]:
        lam = np.exp(log_sp)
        system = xtx + lam * penalty
        try:
            coef = np.linalg.solve(system, xty)
            influence = np.linalg.solve(system, xtx)
        except np.linalg.LinAlgError:
            coef = np.linalg.lstsq(system, xty, rcond=None)[0]
            influence = np.linalg.pinv(system) @ xtx
        fitted = design @ coef
        rss = float(np.sum((response - fitted) ** 2))
        edf = float(np.trace(influence))
        score = n * rss / (n - edf) ** 2
        return score, fitted, edf, coef

    result = optimize.minimize_scalar(
        lambda value: evaluate(value)[0],
        bounds=(-25.0, 25.0),
        method="bounded",
        options={"xatol": 1e-11, "maxiter": 1000},
    )
    log_sp = float(result.x)
    score, fitted, edf, coefficients = evaluate(log_sp)
    # The GCV objective can attain its infimum at lambda=0.
    zero_score, zero_fitted, zero_edf, zero_coef = evaluate(-745.0)
    if zero_score < score:
        log_sp, score, fitted, edf, coefficients = -745.0, zero_score, zero_fitted, zero_edf, zero_coef
    rank = int(np.linalg.matrix_rank(design))
    mapped_coefficients = model.coefficient_map @ coefficients[1:]
    predictor = lambda new_x: float(coefficients[0]) + (
        model.basis(new_x) / model.column_scale - basis_mean
    ) @ mapped_coefficients
    return GaussianSmoothFit(
        fitted=fitted,
        residuals=response - fitted,
        edf=edf,
        sp=float(np.exp(log_sp)),
        gcv=score,
        rank=rank,
        knots=model.knots.copy(),
        coefficients=coefficients,
        basis_mean=basis_mean,
        _predictor=predictor,
    )

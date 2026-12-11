"""Numerical helpers for the chi-square of mapping residuals."""

import hashlib

import numpy as np
from wums import logging

logger = logging.child_logger(__name__)

# Relative cutoff of chi2_pseudo_inverse: a direction of the residual correlation
# matrix whose eigenvalue is at most this times the largest one has no variance.
CHI2_RTOL = 1e-10


def chi2_pseudo_inverse(
    res, res_cov, ndf_reduction=0, rtol=CHI2_RTOL, *, reference_variance=None
):
    """chi2 = r^T C^+ r of residuals r with covariance C, and ndf = rank C.

    Residuals can obey exact linear identities: two projections of one channel
    have the same total, a normalized distribution sums to one, and the postfit
    residuals of the ABCD model sum to zero over each pair of A and B bins and
    over all bins. C is then exactly singular: its null eigenvalues are rounding
    noise of either sign, and so are the components of r along them. A solve
    divides one by the other, so its chi2 depends on the last bits of the
    inputs, or it fails. These directions carry no information and are dropped:

    * C is symmetrized and scaled to unit diagonal, so that the cutoff is
      relative to the variances of the residuals themselves, whatever their
      units (a composite of a normalized distribution and event counts spans
      many orders of magnitude). Variances below eps times the largest one are
      not scaled up beyond it: they are rounding noise of a zero variance.
    * Directions with an eigenvalue at most max(rtol, 100 n eps) times the
      largest one are dropped.
    * For a fit response, reference_variance is the diagonal of the covariance
      before the fitted directions are projected out. Scale by those variances
      and use at least one as the reference eigenvalue: even when the fit
      absorbs the entire mapping, projection roundoff stays below the cutoff.
    * chi2 sums the squared components of r over the eigenvalues of the kept
      directions, and ndf is their number: a Gaussian r with a covariance of
      rank k has r^T C^+ r ~ chi2(k), whatever its size. For a regular C this
      is r^T C^-1 r with ndf = n.

    The identities a mapping declares (ndf_reduction, e.g. the normalization of
    Normalize) are null directions and found as such; the argument is only
    compared with what is found.

    Non-finite residuals or covariance raise: they are a bug or an ill-defined
    mapping (e.g. 0/0 in a ratio), not a singular covariance, and a NaN chi2
    would pass unnoticed into the output.

    The decomposition runs on the host (LAPACK): for 500 to 5000 residuals
    tf.linalg.eigh is 15 to 60 times slower, while numpy's takes 6 to 1.2 times
    as long as tf.linalg.solve (0.24 s for 2000).
    """
    r = np.asarray(res).reshape(-1)
    n = r.size
    if n == 0:
        return 0.0, 0
    cov = np.asarray(res_cov).reshape(n, n)
    inputs = [("residuals are", r), ("residual covariance is", cov)]
    if reference_variance is not None:
        reference_variance = np.asarray(reference_variance).reshape(n)
        inputs.append(("unprojected residual variance is", reference_variance))
    for what, value in inputs:
        if not np.all(np.isfinite(value)):
            raise ValueError(
                f"chi2: the {what} not finite "
                f"({np.count_nonzero(~np.isfinite(value))} of {value.size} entries); "
                "--noChi2 skips the chi2 of the mappings"
            )

    cov = 0.5 * (cov + cov.T)
    var = np.diag(cov) if reference_variance is None else reference_variance
    vmax = np.max(var)
    if vmax <= 0:
        # No fluctuation scale is available even before projection. Fully
        # absorbed fits with a nonzero reference use the scaled check below.
        if np.any(r != 0):
            logger.warning("chi2: residuals without any variance, left out.")
        return 0.0, 0

    eps = np.finfo(cov.dtype).eps
    if reference_variance is None:
        var = np.maximum(var, eps * vmax)
    else:
        # Each positive reference is a squared row norm, free of cancellation.
        # Preserve its units even alongside arbitrarily larger variances.
        var = np.where(var > 0, var, eps * vmax)
    scale = 1.0 / np.sqrt(var)
    lam, vecs = np.linalg.eigh(scale[:, None] * cov * scale[None, :])
    z = vecs.T @ (scale * r)

    eigenvalue_scale = lam[-1] if reference_variance is None else max(1.0, lam[-1])
    tol = max(rtol, 100 * n * eps) * eigenvalue_scale
    keep = lam > tol
    ndf = int(np.count_nonzero(keep))

    if lam[0] < -tol:
        logger.warning(
            "chi2: the residual covariance has an eigenvalue of "
            f"{lam[0] / eigenvalue_scale:.3g} relative to the cutoff scale, so it is not "
            "positive semi-definite to the precision of the rank cutoff, and the "
            "chi2 may not be stable."
        )
    if np.any(np.square(z[~keep]) > 1.0):
        logger.warning(
            "chi2: the residuals have a component of up to "
            f"{np.max(np.abs(z[~keep])):.3g} (in units of their own standard "
            "deviations) along directions without variance, which is left out: "
            "they violate an exact identity of their covariance."
        )
    if n - ndf < ndf_reduction:
        logger.debug(
            f"chi2: {ndf_reduction} identities declared, but the residual "
            f"covariance has rank {ndf} of {n}"
        )

    chi2_value = float(np.sum(np.square(z[keep]) / lam[keep]))
    return chi2_value, ndf


def covariance_outside_scores(B, K, score=None, *, cache=None):
    """B (1 - U U^T) B^T, with U an orthonormal basis of the row space of K.

    B [m, N] and K [p, N] are derivatives with respect to N whitened inputs
    (independent, unit variance): of m residuals at fixed parameters, and of the
    scores of p fitted parameters. This is the covariance of the residuals once
    the fit has absorbed their component along its scores. The rank of K is
    taken after scaling its rows to unit norm, so it does not depend on the
    units of the parameters. When supplied, the likelihood score at the
    evaluation point must be compatible with a minimum in this same metric.
    """
    if cache is None:
        basis = _score_basis(K, score)
    else:
        # Reuse the last factorization across mappings. Key on its actual
        # inputs because toys, external fits and direct Variable.assign calls
        # can change them without going through the minimizer.
        key = (
            K.shape,
            K.dtype,
            hashlib.sha256(np.ascontiguousarray(K).ravel()).digest(),
            (
                None
                if score is None
                else hashlib.sha256(np.ascontiguousarray(score)).digest()
            ),
        )
        if key not in cache:
            cache.clear()
            cache[key] = _score_basis(K, score)
        basis = cache[key]
    if basis is not None:
        B = B - (B @ basis) @ basis.T
    return B @ B.T


def _score_basis(K, score):
    norms = np.linalg.norm(K, axis=1)
    K = K[norms > 0] / norms[norms > 0, None]
    if K.shape[0]:
        u, s, vt = np.linalg.svd(K.T, full_matrices=False)
        keep = s > max(K.shape) * np.finfo(K.dtype).eps * s[0]
        if score is not None:
            # K K^T is the Fisher information. The existing SVD gives
            # sqrt(g^T (K K^T)^+ g), the distance in standard deviations.
            g = score[norms > 0] / norms[norms > 0]
            distance = np.linalg.norm((vt[keep] @ g) / s[keep])
            # Allow minimizer rounding at the 0.01 sigma level. A projection
            # farther from the minimum would discard genuine residuals.
            if not distance <= 0.01:
                raise ValueError(
                    "The postfit mapping chi2 requires a minimum of this likelihood. "
                    f"The Fisher-scaled score is {distance:.3g} sigma. "
                    "Refit this dataset or use --noChi2 to skip mapping chi2."
                )
        return u[:, keep]
    return None

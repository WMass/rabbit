"""Asymptotic CLs limits for a scalar parameter or mapping."""

from functools import lru_cache

import numpy as np
from scipy.optimize import brentq
from scipy.special import log_ndtr, ndtri
from wums import logging

logger = logging.child_logger(__name__)


def _log_cls(qmu, q_asimov):
    """Log CLs for the bounded one-sided profile statistic (CCGV, Eq. 16)."""
    sqrt_qa = np.sqrt(q_asimov)
    if qmu > q_asimov:
        if sqrt_qa == 0:
            raise ValueError("Background Asimov profile has zero sensitivity")
        # In the downward-fluctuation branch, the reference likelihood is
        # evaluated at the physical boundary. Both tails change accordingly.
        z = (qmu + q_asimov) / (2 * sqrt_qa)
    else:
        z = np.sqrt(qmu)
    return log_ndtr(-z) - log_ndtr(sqrt_qa - z)


def _upper_crossing(residual, lower, sigma, r_init=None):
    """Bracket the upper crossing, using the uncertainty to scale the search."""
    if not np.all(np.isfinite([lower, sigma])) or sigma <= 0:
        raise ValueError("Expected finite best fits and a positive uncertainty")

    @lru_cache(maxsize=None)
    def scaled_residual(step):
        value = residual(lower + step * sigma)
        if not np.isfinite(value):
            raise ValueError("Non-finite profile test statistic during CLs inversion")
        return value

    if scaled_residual(0.0) <= 0:
        return lower
    upper = 2.0
    if r_init is not None and np.isfinite(r_init) and r_init > lower:
        upper = (r_init - lower) / sigma
    for _ in range(50):
        if scaled_residual(upper) <= 0:
            return lower + sigma * brentq(scaled_residual, 0.0, upper, xtol=1e-7)
        upper *= 2.0
    raise RuntimeError("Could not bracket the upper CLs limit")


def _validate_threshold(cl_s):
    if not 0 < cl_s < 1:
        raise ValueError("CLs threshold must be between zero and one")


def _validate_factors(*factors):
    if not np.all(np.isfinite(factors)) or min(factors) <= 0:
        raise ValueError("Profile calibration factors must be finite and positive")


def _profile_q(fitter, nll_min, param, mu, mapping, factor):
    nll = fitter.profiled_nll_at_poi(param, mu, mapping=mapping)
    difference = nll - nll_min
    if difference < -1e-4:
        raise ValueError(
            f"Conditional NLL below the reference minimum for {param} at {mu}"
        )
    return factor * np.maximum(0.0, 2.0 * difference)


def compute_expected_likelihood_limit(
    fitter, nll_min, param, cl_s, cl_b, *, mu0, sigma, mapping=None, contour_factor=1.0
):
    """Find the upper Asimov profile crossing for background quantile cl_b."""
    _validate_threshold(cl_s)
    _validate_factors(contour_factor)
    if not 0 < cl_b < 1:
        raise ValueError("Expected quantile must be between zero and one")
    sqrt_target = ndtri(cl_b) - ndtri(cl_s * cl_b)

    def residual(mu):
        if mu == mu0:
            return sqrt_target**2
        q = _profile_q(fitter, nll_min, param, mu, mapping, contour_factor)
        return sqrt_target**2 - q

    return _upper_crossing(residual, mu0, sigma, r_init=mu0 + sigma * sqrt_target)


def compute_likelihood_limit(
    fitter,
    fitter_asimov,
    nllvalreduced,
    nllvalreduced_asimov,
    param,
    cl_s,
    *,
    muhat,
    sigma,
    mu0=0.0,
    mapping=None,
    r_init=None,
    contour_factor=1.0,
    contour_factor_asimov=1.0,
):
    """Invert the observed and background-Asimov profiles in reported units.

    The scalar being limited is the parameter or, when supplied, the mapping
    itself. Its background value ``mu0`` sets the lower physical boundary.
    Curvature-to-reported variance ratios calibrate each de-biased profile.
    """
    _validate_threshold(cl_s)
    _validate_factors(contour_factor, contour_factor_asimov)
    if not np.all(np.isfinite([muhat, mu0])):
        raise ValueError("Expected finite best fits for data and Asimov")
    log_alpha = np.log(cl_s)
    lower = max(mu0, muhat)
    ref = nllvalreduced
    if muhat < mu0:
        ref = fitter.profiled_nll_at_poi(param, mu0, mapping=mapping)

    def residual(mu):
        qmu = qa = 0.0
        if mu > lower:
            qmu = _profile_q(fitter, ref, param, mu, mapping, contour_factor)
        if mu > mu0:
            qa = _profile_q(
                fitter_asimov,
                nllvalreduced_asimov,
                param,
                mu,
                mapping,
                contour_factor_asimov,
            )
        return _log_cls(qmu, qa) - log_alpha

    limit = _upper_crossing(residual, lower, sigma, r_init)
    logger.info(f"Observed (Likelihood): {param} < {limit}")
    return limit


def compute_gaussian_limit(param, xobs, xobs_err, xerr, cl_s, mu0=0.0):
    """Observed CLs limit with quadratic data and background-Asimov profiles."""
    _validate_threshold(cl_s)
    log_alpha = np.log(cl_s)
    if not np.all(np.isfinite([mu0, xobs])):
        raise ValueError("Expected finite best fits for data and Asimov")
    if not np.isfinite(xobs_err) or xobs_err <= 0:
        raise ValueError("Observed Gaussian uncertainty must be finite and positive")

    def residual(mu):
        if xobs < mu0:
            # Subtract the NLL at the background boundary. Factoring the
            # difference of squares retains precision near that boundary.
            qmu = (mu - mu0) * ((mu - mu0) + 2 * (mu0 - xobs)) / xobs_err**2
        else:
            qmu = (max(0.0, mu - xobs) / xobs_err) ** 2
        qa = ((mu - mu0) / xerr) ** 2
        return _log_cls(qmu, qa) - log_alpha

    limit = _upper_crossing(residual, max(xobs, mu0), xerr)
    logger.info(f"Observed (Gaussian): {param} < {limit}")
    return limit

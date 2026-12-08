"""Diagnostics for a limit fit with an unidentified combination of rates."""

import subprocess

import numpy as np
import pytest

from rabbit import fitter, inputdata
from rabbit.param_models.helpers import load_model
from tests.test_limit_boundary import _limits
from tests.test_sparse_fit import make_options, make_test_tensor


def test_mixed_signal_sensitivities_name_flat_observed_direction(tmp_path):
    # The empty-bin contributions to the observed Poisson NLL are linear and
    # sum to sig1 + sig2. The populated bin also sees only that sum. Neither
    # signal belongs at an empty-only boundary, and the Asimov information
    # has full rank since the two empty bins have distinct signal templates.
    with pytest.raises(subprocess.CalledProcessError) as error:
        _limits(
            tmp_path,
            [0.0, 0.0, 30.0],
            [3.0, 3.0, 25.0],
            {"sig1": [1.0, 0.0, 5.0], "sig2": [0.0, 1.0, 5.0]},
            targets=("sig1", "sig2"),
        )
    assert "combination of floating parameters: sig1, sig2" in error.value.stderr


def test_limit_covariance_classification_is_invariant_to_parameter_units(tmp_path):
    data = inputdata.FitInputData(make_test_tensor(str(tmp_path)))
    fit = fitter.Fitter(data, load_model("Mu", data), make_options())
    fit.freeze_params("bkg_norm")
    # These widely separated curvatures represent equally well-determined,
    # independent parameters expressed in different units.
    scales = np.geomspace(1e-8, 1e8, len(fit.parms))
    hess = np.diag(scales**2)
    cov = np.diag(scales**-2)
    fit.check_limit_covariance(hess, cov)

    # Replace two independent rates by a rank-one block. A Cholesky solver
    # that rounds its last pivot up can return finite but spurious variances.
    i, j = fit.floating_indices[:2]
    hess[i, j] = hess[j, i] = scales[i] * scales[j]
    cov[i, i] *= 1 / np.finfo(cov.dtype).eps
    with pytest.raises(ValueError, match="combination of floating parameters") as err:
        fit.check_limit_covariance(hess, cov)
    assert ", ".join(fit.parms[[i, j]].astype(str)) in str(err.value)
    assert "bkg_norm" not in str(err.value)

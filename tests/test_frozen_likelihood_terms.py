"""Frozen coordinates in likelihood terms expressed in raw fit parameters."""

import numpy as np
import pytest

from rabbit import fitter, inputdata
from rabbit.param_models.helpers import load_model
from tests.mcstat_helpers import LINEAR_CHISQ, fit_toy, make_mcstat_moment_toy
from tests.test_external_term import (
    build_writer,
    make_grad_hist,
    make_hess_hist,
    make_options,
)


def _check_freeze(fit, name):
    idx = list(fit.parms.astype(str)).index(name)
    x = fit.x.numpy()
    x[idx] += 0.25
    fit.x.assign(x)
    value, grad, hess = fit.loss_val_grad_hess()
    assert abs(float(grad[idx])) > 1e-6
    fit.freeze_params(name)
    fixed_value, fixed_grad, fixed_hess = fit.loss_val_grad_hess()
    assert float(fixed_value) == float(value)
    assert float(fixed_grad[idx]) == 0.0
    np.testing.assert_array_equal(fixed_hess[idx], np.zeros(len(x)))
    np.testing.assert_array_equal(fixed_hess[:, idx], np.zeros(len(x)))
    floating = fit.floating_indices
    np.testing.assert_allclose(fixed_grad.numpy()[floating], grad.numpy()[floating])
    np.testing.assert_allclose(
        fixed_hess.numpy()[np.ix_(floating, floating)],
        hess.numpy()[np.ix_(floating, floating)],
    )


@pytest.mark.parametrize("ndevices", [1, 2])
def test_freeze_external_likelihood(tmp_path, ndevices):
    names = ["bkg", "shape"]
    writer = build_writer(
        make_grad_hist([2, 3], names), make_hess_hist([[1, 0.5], [0.5, 2]], names)
    )
    writer.write(outfolder=str(tmp_path), outfilename="external")
    data = inputdata.FitInputData(
        str(tmp_path / "external.hdf5"), host_memory=ndevices > 1
    )
    model = load_model("Mu", data, allowNegativeParam=True)
    fit = fitter.make_fitter(data, model, make_options(nDevices=ndevices))
    fit.set_nobs(data.data_obs)
    _check_freeze(fit, "bkg")


def test_freeze_mcstat_moment_and_asimov_recentering(tmp_path):
    filename, _ = make_mcstat_moment_toy(tmp_path)
    fit = fit_toy(filename, tmp_path, *LINEAR_CHISQ, "--mcStatDebias", "continuousM")
    fit.defaultassign()
    fit.set_nobs(fit.expected_yield())
    fit.set_mcstat_asimov(True)
    assert abs(float(fit.mcstat_asimov_g0[0])) > 1e-6
    _check_freeze(fit, fit.parms.astype(str)[0])

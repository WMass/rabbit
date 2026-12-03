"""External auxiliary likelihoods and blinding in physical parameter profiles."""

import hist
import numpy as np
import pytest
from scipy.optimize import brentq, minimize_scalar
from scipy.special import ndtr, ndtri

from rabbit import fitter, inputdata, io_tools, tensorwriter
from rabbit.param_models.helpers import load_model
from tests.test_chisq_data_variances import _run_driver
from tests.test_external_term import make_hess_hist, make_hess_sparsehist
from tests.test_sparse_fit import make_options, make_test_tensor


@pytest.mark.parametrize("hessian", [make_hess_hist, make_hess_sparsehist])
def test_observed_and_asimov_external_gaussian_measurements(
    tmp_path, monkeypatch, hessian
):
    # Two independent unit-width measurements of mu, one from the channel
    # (30 - 25) / 5 = 1, and one from an external Gaussian centered at 2.
    writer = tensorwriter.TensorWriter()
    writer.add_channel([hist.axis.Integer(0, 1, name="bin")], "ch0")
    writer.add_data(np.array([30.0]), "ch0", variances=np.array([25.0]))
    writer.add_process(np.array([25.0]), "bkg", "ch0")
    writer.add_process(np.array([5.0]), "sig", "ch0", signal=True)
    writer.add_external_likelihood_term(hess=hessian([[1.0]], ["sig"]), mean=[2.0])
    writer.write(outfolder=str(tmp_path), outfilename="external")

    _run_driver(
        monkeypatch,
        "rabbit_limit",
        tmp_path / "external.hdf5",
        "-o",
        tmp_path,
        "--asymptoticLimits",
        "sig",
        "--chisqFit",
        "--unblind",
        "--noBinByBinStat",
        "-t",
        "0",
    )
    result = io_tools.get_fitresult(str(tmp_path / "limits.hdf5"))
    sigma, muhat = 1 / np.sqrt(2), 1.5
    for mode in ("gaussian", "likelihood"):
        observed = result[f"{mode}_asymptoticLimits_observed"].get().values().item()
        expected = result[f"{mode}_asymptoticLimits_expected"].get().values()[0, 0, 2]
        assert expected == pytest.approx(-sigma * ndtri(0.025), rel=1e-6)
        assert observed == pytest.approx(
            muhat - sigma * ndtri(0.05 * ndtr(muhat / sigma)), rel=1e-6
        )


def test_physical_profile_requires_an_unblinded_target(tmp_path):
    data = inputdata.FitInputData(make_test_tensor(str(tmp_path)))
    model = load_model("Mu", data, allowNegativeParam=True)
    fit = fitter.Fitter(data, model, make_options(), do_blinding=True)
    # A known positive offset keeps the signal evaluable while armed.
    fit.blinding.values_poi_add[:] = 0.5
    fit.set_blinding_offsets(True)
    saved = fit.x.numpy()
    assert fit.blinding.blinded_parameter_mask()[0]
    with pytest.raises(ValueError, match="unblinded"):
        fit.profiled_nll_at_poi("sig", 1.0)
    # A mapped output can also depend on the blinded signal while naming
    # an unblinded nuisance as the signal defining the background hypothesis.
    with pytest.raises(ValueError, match="unblinded"):
        fit.profiled_nll_at_poi("bkg_norm", 1.0, mapping=object())
    np.testing.assert_array_equal(saved, fit.x.numpy())
    fit.set_blinding_offsets(False)
    assert not np.any(fit.blinding.blinded_parameter_mask())


def test_poisson_limit_conditions_external_auxiliary_data(tmp_path, monkeypatch):
    # A 10% background rate nuisance has its native N(0,1) constraint and
    # an independent external measurement N(0.5,0.5). Their combined
    # precision is 5 and their combined observed center is 0.4.
    bkg, sig, count, rate = 25.0, 5.0, 30.0, 1.1
    writer = tensorwriter.TensorWriter()
    writer.add_channel([hist.axis.Integer(0, 1, name="bin")], "ch0")
    writer.add_data(np.array([count]), "ch0")
    writer.add_process(np.array([bkg]), "bkg", "ch0")
    writer.add_process(np.array([sig]), "sig", "ch0", signal=True)
    writer.add_norm_systematic("bkg_norm", "bkg", "ch0", rate)
    writer.add_external_likelihood_term(
        hess=make_hess_hist([[4.0]], ["bkg_norm"]), mean=[0.5]
    )
    writer.write(outfolder=str(tmp_path), outfilename="nuisance")

    # At zero signal the Poisson count also pulls the conditional nuisance.
    conditional = brentq(
        lambda theta: np.log(rate) * (bkg * rate**theta - count) + 5 * (theta - 0.4),
        -5,
        5,
    )

    def profile_q(mu, n, center):
        def nll(theta):
            predicted = bkg * rate**theta + sig * mu
            return (
                predicted - n - n * np.log(predicted / n) + 2.5 * (theta - center) ** 2
            )

        return 2 * minimize_scalar(nll, bounds=(-8, 8), method="bounded").fun

    for toy, theta_a in ((-1, 0.0), (0, conditional)):
        _run_driver(
            monkeypatch,
            "rabbit_limit",
            tmp_path / "nuisance.hdf5",
            "-o",
            tmp_path,
            "--postfix",
            str(toy),
            "--asymptoticLimits",
            "sig",
            "--unblind",
            "--noBinByBinStat",
            "-t",
            str(toy),
        )
        result = io_tools.get_fitresult(str(tmp_path / f"limits_{toy}.hdf5"))
        n_a = bkg * rate**theta_a
        expected = result["likelihood_asymptoticLimits_expected"].get()
        for q, mu in zip(expected.axes["clb"], expected.values().ravel()):
            target = ndtri(float(q)) - ndtri(0.05 * float(q))
            assert profile_q(mu, n_a, theta_a) == pytest.approx(target**2, rel=1e-5)
        if toy == 0:
            mu = result["likelihood_asymptoticLimits_observed"].get().values().item()
            z = np.sqrt(profile_q(mu, count, 0.4))
            z_a = np.sqrt(profile_q(mu, n_a, theta_a))
            assert z <= z_a
            assert ndtr(-z) / ndtr(z_a - z) == pytest.approx(0.05, rel=1e-5)

"""Asymptotic CLs limits against quadratic and Poisson likelihoods."""

import subprocess
import sys
from pathlib import Path

import hist
import numpy as np
import pytest
from scipy.stats import norm

from rabbit import asymptotic_limits, fitter, inputdata, io_tools, tensorwriter
from rabbit.mappings.helpers import load_mapping
from rabbit.mappings.mapping import CompositeMapping
from rabbit.param_models.helpers import load_model

from .test_chisq_data_variances import _driver
from .test_sparse_fit import make_options, make_test_tensor


class QuadraticProfile:
    def __init__(self, best, sigma, minimum):
        self.best = best
        self.sigma = sigma
        self.minimum = minimum

    def profiled_nll_at_poi(self, param, value, mapping=None):
        return self.minimum + 0.5 * ((value - self.best) / self.sigma) ** 2


@pytest.mark.parametrize("pull", [-2, 0, 1.5])
@pytest.mark.parametrize("alpha", [0.05, 0.1])
def test_normal_measurement_has_closed_form_limit(pull, alpha):
    # For a normal measurement both tails can be computed directly from the
    # measured value, including for a deficit below the physical boundary.
    null, sigma = 7.0, 2.5
    observed = null + pull * sigma
    exact = observed - sigma * norm.ppf(alpha * norm.cdf(pull))

    gaussian = asymptotic_limits.compute_gaussian_limit(
        "mu", observed, sigma, sigma, alpha, mu0=null
    )
    assert gaussian == pytest.approx(exact, rel=1e-7)

    # Curvature and reported variances can differ for each of the two fits.
    # Applying the respective adjustment should recover the same CLs limit.
    data = QuadraticProfile(observed, sigma / 2, 3.5)
    asimov = QuadraticProfile(null, sigma * 1.5, -1.0)
    profile = asymptotic_limits.compute_likelihood_limit(
        data,
        asimov,
        data.minimum,
        asimov.minimum,
        "mu",
        alpha,
        muhat=observed,
        mu0=null,
        sigma=sigma,
        contour_factor=0.25,
        contour_factor_asimov=2.25,
    )
    assert profile == pytest.approx(exact, rel=1e-7)


@pytest.mark.parametrize("fail", [False, True], ids=["converged", "failed"])
def test_conditional_fit_restores_the_unconditional_state(tmp_path, monkeypatch, fail):
    indata = inputdata.FitInputData(make_test_tensor(str(tmp_path)))
    model = load_model("Mu", indata, allowNegativeParam=False)
    f = fitter.Fitter(indata, model, make_options(earlyStopping=20))
    f.set_nobs(indata.data_obs)
    f.freeze_params("bkg_norm")
    f.minimize()
    original_x = f.x.numpy()
    original_frozen = list(f.frozen_params)
    original_result = f.minimizer_result
    minimize = f.minimize
    target = 1.44

    def conditional_minimize():
        # Here the POI is stored as sqrt(mu). The profile API takes mu.
        assert f.get_poi().numpy()[0] == pytest.approx(target)
        assert b"sig" in f.frozen_params and b"bkg_norm" in f.frozen_params
        if fail:
            raise RuntimeError("conditional minimization failed")
        return minimize()

    monkeypatch.setattr(f, "minimize", conditional_minimize)
    if fail:
        with pytest.raises(RuntimeError, match="conditional minimization failed"):
            f.profiled_nll_at_poi("sig", target)
    else:
        assert f.profiled_nll_at_poi("sig", target) > float(f.reduced_nll())
    np.testing.assert_array_equal(f.x.numpy(), original_x)
    assert f.frozen_params == original_frozen
    assert f.minimizer_result is original_result


def _counting_tensor(tmp_path, bkg, sig, count, bkg_uncertainty=None):
    writer = tensorwriter.TensorWriter()
    writer.add_channel([hist.axis.Integer(0, 1, name="bin")], "ch0")
    writer.add_data(np.array([count]), "ch0")
    writer.add_process(np.array([bkg]), "bkg", "ch0")
    writer.add_process(np.array([sig]), "sig", "ch0", signal=True)
    if bkg_uncertainty is not None:
        writer.add_norm_systematic("bkg_norm", "bkg", "ch0", bkg_uncertainty)
    writer.write(outfolder=str(tmp_path), outfilename="counting")
    return str(tmp_path / "counting.hdf5")


def test_profile_holds_the_mapped_yield_while_the_background_floats(tmp_path):
    # Both the signal strength and the background nuisance change the mapped
    # yield. At fixed total yield, the signal can absorb the whole change,
    # leaving the nuisance at the center of its Gaussian constraint.
    bkg, sig, count = 25.0, 5.0, 30.0
    filename = _counting_tensor(tmp_path, bkg, sig, count, bkg_uncertainty=1.25)
    indata = inputdata.FitInputData(filename)
    model = load_model("Mu", indata, allowNegativeParam=True)
    f = fitter.Fitter(
        indata, model, make_options(noBinByBinStat=True, earlyStopping=20)
    )
    f.set_nobs(indata.data_obs)
    f.minimize()
    nll_min = float(f.reduced_nll())

    mapping = load_mapping("Select", indata, "ch0")
    target = 40.0
    mapped = f.profiled_nll_at_poi("sig", target, mapping=mapping)
    expected = target - count - count * np.log(target / count)
    assert mapped - nll_min == pytest.approx(expected, rel=1e-6)

    # With mu fixed to its nominal conversion, the background can pull down
    # and improve the NLL by moving the prediction away from 40 events.
    fixed_mu = f.profiled_nll_at_poi("sig", (target - bkg) / sig)
    assert nll_min < fixed_mu < mapped - 0.1

    # Selecting just the signal measures s*mu, even though the same channel
    # contains a larger background. This constraint is equivalent to fixing mu.
    signal = load_mapping("Select", indata, "ch0", "sig")
    selected = f.profiled_nll_at_poi("sig", target - bkg, mapping=signal)
    assert selected - nll_min == pytest.approx(fixed_mu - nll_min, rel=1e-6)

    # Poisson information fixes the total variance to n. Inferring the signal
    # alone adds the independent log-normal background uncertainty in quadrature.
    driver = _driver("rabbit_limit")
    driver._postfit_cov(f)
    np.testing.assert_allclose(driver._estimate(f, 0, mapping), [count, np.sqrt(count)])
    np.testing.assert_allclose(
        driver._estimate(f, 0, signal),
        [sig, np.sqrt(count + (bkg * np.log(1.25)) ** 2)],
        rtol=1e-6,
    )
    # A mixed composite still supplies the process-resolved yields to its
    # signal selection after evaluating the inclusive mapping.
    value, _ = f.expected_events(
        CompositeMapping([mapping, signal]), compute_variance=False
    )
    np.testing.assert_allclose(value, [count, sig])


def test_counting_experiment_cli(tmp_path):
    """A known background and a downward fluctuation exercise the bounded tail."""
    bkg, sig, count = 25.0, 5.0, 16.0
    filename = _counting_tensor(tmp_path, bkg, sig, count)

    driver = Path(__file__).resolve().parents[1] / "bin" / "rabbit_limit.py"
    subprocess.run(
        [
            sys.executable,
            str(driver),
            filename,
            "-o",
            str(tmp_path),
            "-t",
            "0",
            "-1",
            "--unblind",
            "--allowNegativeParam",
            "--noBinByBinStat",
            "--asymptoticLimits",
            "sig",
            "--levels",
            "0.05",
            "0.1",
        ],
        check=True,
    )
    result = io_tools.get_fitresult(str(tmp_path / "limits.hdf5"))
    asimov = io_tools.get_fitresult(str(tmp_path / "limits.hdf5"), result="asimov")
    for mode in ("likelihood", "gaussian"):
        assert f"{mode}_asymptoticLimits_observed" not in asimov
        key = f"{mode}_asymptoticLimits_expected"
        # This model has no nuisance parameters to condition on the data.
        np.testing.assert_allclose(
            asimov[key].get().values(), result[key].get().values()
        )

    expected = result["likelihood_asymptoticLimits_expected"].get()
    observed = result["likelihood_asymptoticLimits_observed"].get()
    assert list(observed.axes["parms"]) == ["sig"]
    np.testing.assert_allclose(np.array(observed.axes["cls"], dtype=float), [0.05, 0.1])
    quantiles = np.array(expected.axes["clb"], dtype=float)
    np.testing.assert_allclose(quantiles, [0.025, 0.16, 0.5, 0.84, 0.975])

    def q(mu, n):
        # -2 log[L(mu)/L(0)] for a Poisson mean bkg + sig*mu.
        return 2 * (sig * mu - n * np.log1p(sig * mu / bkg))

    for i, alpha in enumerate([0.05, 0.1]):
        mu_obs = observed.values()[0, i]
        assert mu_obs > 0
        q_a, q_obs = q(mu_obs, bkg), q(mu_obs, count)
        assert q_obs > q_a
        denom = 2 * np.sqrt(q_a)
        cl_s = norm.sf((q_obs + q_a) / denom) / norm.cdf((q_a - q_obs) / denom)
        assert cl_s == pytest.approx(alpha, rel=1e-4)

        mu_exp = expected.values()[0, i, :]
        z = norm.ppf(quantiles) - norm.ppf(alpha * quantiles)
        np.testing.assert_allclose(q(mu_exp, bkg), z**2, rtol=1e-4)


def test_untested_signal_strength_profiles_through_zero(tmp_path):
    # The second signal can fit the second bin exactly, including as the
    # tested signal increases. Its best-fit strength is then negative.
    writer = tensorwriter.TensorWriter()
    writer.add_channel([hist.axis.Integer(0, 2, name="bin")], "ch0")
    writer.add_data(np.array([30.0, 20.0]), "ch0")
    writer.add_process(np.array([25.0, 30.0]), "bkg", "ch0")
    writer.add_process(np.array([5.0, 2.0]), "tested", "ch0", signal=True)
    writer.add_process(np.array([0.0, 4.0]), "other", "ch0", signal=True)
    writer.write(outfolder=str(tmp_path), outfilename="two_signals")

    driver = Path(__file__).resolve().parents[1] / "bin" / "rabbit_limit.py"
    subprocess.run(
        [
            sys.executable,
            str(driver),
            str(tmp_path / "two_signals.hdf5"),
            "-o",
            str(tmp_path),
            "-t",
            "0",
            "--unblind",
            "--asymptoticLimits",
            "tested",
            "--modes",
            "likelihood",
            "--noBinByBinStat",
        ],
        check=True,
    )
    result = io_tools.get_fitresult(str(tmp_path / "limits.hdf5"))
    mu = result["likelihood_asymptoticLimits_observed"].get().values().item()
    # Only the first bin contributes to either profile likelihood ratio.
    mean = 25 + 5 * mu
    q_obs = 2 * (mean - 30 - 30 * np.log(mean / 30))
    q_asimov = 2 * (mean - 25 - 25 * np.log(mean / 25))
    cls = norm.sf(np.sqrt(q_obs)) / norm.cdf(np.sqrt(q_asimov) - np.sqrt(q_obs))
    assert cls == pytest.approx(0.05, rel=1e-4)

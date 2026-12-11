"""The postfit chi2 of a mapping from the fit's response to its inputs.

The residual covariance is B (1 - P) B^T in the whitened inputs (observations,
constraint centres, bin-by-bin stat centres), with P the projector on the scores
of the fitted parameters (Fitter._fit_response_covariance). It nulls exactly the
directions an unconstrained parameter absorbs, which a propagation through the
fit's covariance only nearly does, so the ndf of the chi2 of a mapping of all
bins is the saturated one, nbins - nfreeparms, and its value agrees with the
saturated 2 dNLL.
"""

import logging
import os
import subprocess
import sys
import tempfile

import hist
import numpy as np
import pytest
import tensorflow as tf

from rabbit import fitter, inputdata, tensorwriter
from rabbit.chi2 import chi2_pseudo_inverse
from rabbit.mappings import helpers as mh
from rabbit.param_models.helpers import load_models
from rabbit.tfhelpers import edmval_cov
from tests.test_chi2_rank import make_abcd_tensor
from tests.test_external_term import make_hess_hist
from tests.test_sparse_fit import make_options, make_test_tensor

TESTS = os.path.dirname(os.path.abspath(__file__))

ABCD = ["nonprompt", "ch_A", "ch_B", "ch_C", "ch_D"]
EXTENDED_ABCD = ["nonprompt", "ch_Ax", "ch_Bx", "ch_A", "ch_B", "ch_C", "ch_D"]
# the CI fits (.github/workflows/main.yml) and a 2000-bin ABCD fit
CI_FITS = {
    "abcd": ("abcd", [["Mu"], ["ABCD", *ABCD]]),
    "smooth_abcd": ("abcd", [["Mu"], ["SmoothABCD", "pt", *ABCD]]),
    "extended_abcd": ("extended_abcd", [["Mu"], ["ExtendedABCD", *EXTENDED_ABCD]]),
    "smooth_extended_abcd": (
        "extended_abcd",
        [["Mu"], ["SmoothExtendedABCD", "pt", *EXTENDED_ABCD]],
    ),
    "nominal": ("nominal", [["Mu"]]),
    "abcd_2000_bins": ("abcd2000", [["Mu"], ["ABCD", *ABCD]]),
}


@pytest.fixture(scope="module")
def tensors():
    with tempfile.TemporaryDirectory() as d:
        for script in ["make_tensor.py", "make_abcd_tensor.py"]:
            subprocess.run(
                [sys.executable, os.path.join(TESTS, script), "-o", d], check=True
            )
        subprocess.run(
            [sys.executable, os.path.join(TESTS, "make_extended_abcd_tensor.py")]
            + ["-o", d],
            check=True,
        )
        yield {
            "nominal": os.path.join(d, "test_tensor.hdf5"),
            "abcd": os.path.join(d, "test_abcd_tensor", "rabbit_input.hdf5"),
            "extended_abcd": os.path.join(
                d, "test_extended_abcd_tensor", "rabbit_input.hdf5"
            ),
            "abcd2000": make_abcd_tensor(d, n_pt=500),
        }


def fit(path, models=(("Mu",),), nobs=None, **options):
    indata = inputdata.FitInputData(path)
    model = load_models([list(m) for m in models], indata)
    f = fitter.Fitter(indata, model, make_options(**options))
    f.defaultassign()
    f.set_nobs(indata.data_obs if nobs is None else nobs)
    f.minimize()
    if f.bbstat.enabled:
        f._profile_beta()
    return f


def with_covariance(f):
    """The parameter covariance, for the covariance propagated through it."""
    _, grad, hess = f.loss_val_grad_hess()
    _, cov = edmval_cov(grad, hess)
    f.cov.assign(cov)
    return f


def postfit_chi2(f, mapping=("BaseMapping",)):
    m = mh.load_mapping(mapping[0], f.indata, *mapping[1:])
    _, aux = f.expected_events(
        m, compute_variance=False, compute_chi2=True, profile=True
    )
    return aux[-2:]


def propagated_chi2(f, mapping=("BaseMapping",)):
    m = mh.load_mapping(mapping[0], f.indata, *mapping[1:])
    res, cov = f._residual_terms(m.compute_flat, m._get_data, True)
    return chi2_pseudo_inverse(res.numpy(), cov.numpy())


def saturated(f):
    """2 dNLL and ndf of the saturated test, as bin/rabbit_fit.py has them."""
    return 2 * float(f.reduced_nll()), int(f.nobs.shape[0]) - f.nfreeparms


@pytest.mark.parametrize("case", list(CI_FITS))
def test_the_postfit_ndf_is_the_saturated_one(tensors, case):
    """The propagated covariance's rank was 14 instead of 4 for the CI ABCD fit
    (20 bins, 16 free parameters), 60 instead of 57 for the nominal one."""
    tensor, models = CI_FITS[case]
    f = fit(tensors[tensor], models)
    chi2, ndf = postfit_chi2(f)
    dnll2, ndfsat = saturated(f)
    assert ndf == ndfsat
    np.testing.assert_allclose(chi2, dnll2, rtol=1e-2)


VARIANTS = {
    "no_bin_by_bin_stat": dict(noBinByBinStat=True),
    "gamma": dict(),
    "normal_multiplicative": dict(binByBinStatType="normal-multiplicative"),
    "normal_additive": dict(binByBinStatType="normal-additive"),
    "full": dict(binByBinStatMode="full"),
    "full_gamma": dict(binByBinStatMode="full", binByBinStatType="gamma"),
    "full_normal_additive": dict(
        binByBinStatMode="full", binByBinStatType="normal-additive"
    ),
    "dynamic": dict(binByBinStatDynamic=True),
    "chisq_gamma": dict(chisqFit=True),
    "chisq_normal_additive": dict(chisqFit=True, binByBinStatType="normal-additive"),
}


@pytest.mark.parametrize("variant", list(VARIANTS))
def test_bin_by_bin_stat_modes_and_types(tensors, variant):
    """Profiling the bin-by-bin stat parameters makes the coefficients of the
    other scores depend on the data, except for multiplicative ones with a
    Poisson likelihood or additive ones with a Gaussian one; held at their
    profiled values and projected out per bin, they leave the free directions
    null in every mode. The closed form is the dense projection."""
    f = fit(tensors["abcd"], CI_FITS["abcd"][1], **VARIANTS[variant])
    chi2, ndf = postfit_chi2(f)
    dnll2, ndfsat = saturated(f)
    assert ndf == ndfsat
    np.testing.assert_allclose(chi2, dnll2, rtol=1e-2)
    if f.bbstat.enabled:
        fun = mh.load_mapping("BaseMapping", f.indata).compute_flat
        _, cov, reference = f._fit_response_covariance(f._fit_response_terms(fun))
        _, cov_dense, reference_dense = f._fit_response_covariance(
            f._fit_response_terms(fun, dense_beta=True), dense_beta=True
        )
        np.testing.assert_allclose(reference, reference_dense)
        np.testing.assert_allclose(cov, cov_dense, rtol=0, atol=1e-10 * cov.max())


@pytest.mark.parametrize("bin_by_bin_stat", [True, False])
def test_data_covariance(tensors, bin_by_bin_stat):
    """With a data covariance the bin-by-bin stat parameters see all bins: the
    dense projection. The likelihood is Gaussian, and so the chi2 is 2 dNLL."""
    f = fit(
        tensors["nominal"],
        covarianceFit=True,
        noBinByBinStat=not bin_by_bin_stat,
    )
    chi2, ndf = postfit_chi2(f)
    dnll2, ndfsat = saturated(f)
    assert ndf == ndfsat
    np.testing.assert_allclose(chi2, dnll2, rtol=1e-4)


@pytest.fixture(scope="module")
def nominal_fit(tensors):
    return with_covariance(fit(tensors["nominal"]))


@pytest.mark.parametrize(
    "mapping",
    [
        ("Select", "ch0", "x:rebin(-5,-2,2,5)"),
        ("Project", "ch1", "a"),
        ("Project", "ch1", "b"),
        ("Normalize", "ch0", "x"),
        ("Ratio", "ch0", "ch1", "None:None", "b:slice(0,2),b:sum"),
    ],
)
def test_mappings_without_free_directions_barely_change(nominal_fit, mapping):
    """The two covariances agree in the linear limit; for the CI nominal fit the
    chi2 of the mappings that do not resolve a free direction moves by < 1%."""
    f = nominal_fit
    chi2, ndf = postfit_chi2(f, mapping)
    chi2_prop, ndf_prop = propagated_chi2(f, mapping)
    assert ndf == ndf_prop
    np.testing.assert_allclose(chi2, chi2_prop, rtol=1e-2)


def write_tensor(path, bkg_free=True, external_sig_prior=False):
    """One channel of 20 bins, signal and background, no bin-by-bin stat
    variances; the background normalization unconstrained."""
    rng = np.random.default_rng(11)
    ax = hist.axis.Regular(20, -5, 5, name="x")
    h_sig = hist.Hist(ax, storage=hist.storage.Double())
    h_bkg = hist.Hist(ax, storage=hist.storage.Double())
    h_sig.fill(rng.normal(0, 1, 4000))
    h_bkg.fill(rng.uniform(-5, 5, 2000))
    h_data = hist.Hist(ax, storage=hist.storage.Double())
    h_data.values()[...] = rng.poisson(h_sig.values() + h_bkg.values())
    w = tensorwriter.TensorWriter()
    w.add_channel([ax], "ch0")
    w.add_data(h_data, "ch0")
    w.add_process(h_sig, "sig", "ch0", signal=True)
    w.add_process(h_bkg, "bkg", "ch0")
    if bkg_free:
        w.add_norm_systematic("bkg_norm", "bkg", "ch0", 1.1, constrained=False)
    if external_sig_prior:
        w.add_external_likelihood_term(
            hess=make_hess_hist([[1.0 / 0.05**2]], ["sig"]), mean=[1.0]
        )
    w.write(outfolder=os.path.dirname(path), outfilename=os.path.basename(path))
    return path + ".hdf5"


def pearson(f):
    mu = f.expected_yield().numpy()
    n = f.nobs.numpy()
    return float(np.sum((n - mu) ** 2 / mu))


def test_pearson():
    """A Poisson likelihood, all bins, only free parameters: the chi2 is
    sum (n - mu)^2 / mu exactly, with ndf nbins - nfree."""
    with tempfile.TemporaryDirectory() as d:
        f = fit(write_tensor(os.path.join(d, "pearson")), noBinByBinStat=True)
        chi2, ndf = postfit_chi2(f)
        assert f.nfreeparms == 2
        assert ndf == 20 - 2
        np.testing.assert_allclose(chi2, pearson(f), rtol=1e-9)


def test_fully_absorbed_mappings(tmp_path, caplog):
    # Two independent floating yields span both bins, and hence also the
    # one-bin total. Nonorthogonal templates exercise roundoff in the SVD.
    axis = hist.axis.Regular(2, 0, 2, name="x")
    writer = tensorwriter.TensorWriter()
    writer.add_channel([axis], "ch0")
    h = hist.Hist(axis, storage=hist.storage.Double())
    h.values()[...] = [30.0, 42.0]
    writer.add_data(h, "ch0")
    for name, values in [("signal1", [17.0, 6.0]), ("signal2", [10.0, 29.0])]:
        template = h.copy()
        template.values()[...] = values
        writer.add_process(template, name, "ch0", signal=True)
    writer.write(outfolder=str(tmp_path), outfilename="saturated")
    f = fit(str(tmp_path / "saturated.hdf5"), noBinByBinStat=True)
    assert f.nfreeparms == 2
    with caplog.at_level(logging.WARNING):
        for mapping in [("BaseMapping",), ("Project", "ch0")]:
            assert postfit_chi2(f, mapping) == [0.0, 0]
    assert not [r for r in caplog.records if "chi2:" in r.getMessage()]


@pytest.mark.parametrize("sigma", [0.1, 10.0])
def test_nonunit_parameter_prior(tmp_path, sigma):
    """The fit response and propagation agree exactly in a linear Gaussian fit."""
    path = write_tensor(str(tmp_path / "prior"), bkg_free=False)
    indata = inputdata.FitInputData(path)
    model = load_models([["Mu"]], indata, allowNegativeParam=True)
    model.prior_sigmas = [sigma]
    f = fitter.Fitter(indata, model, make_options(chisqFit=True, noBinByBinStat=True))
    f.defaultassign()
    f.set_nobs(indata.data_obs)
    f.minimize()
    with_covariance(f)

    chi2, ndf = postfit_chi2(f)
    expected, expected_ndf = propagated_chi2(f)
    assert ndf == expected_ndf == indata.nbins
    np.testing.assert_allclose(chi2, expected, rtol=1e-8)


def test_postfit_chi2_rejects_an_off_minimum_point(tmp_path):
    """An external fit point can carry tension along the POI score."""
    path = write_tensor(str(tmp_path / "off_minimum"))
    f = with_covariance(fit(path, noBinByBinStat=True))
    best = f.x.numpy()
    shifted = best.copy()
    shifted[0] += 3 * np.sqrt(f.cov.numpy()[0, 0])
    f.x.assign(shifted)
    with pytest.raises(ValueError, match="minimum of this likelihood.*--noChi2"):
        postfit_chi2(f)
    # Loading the minimum of the same fit is valid even without a refit.
    f.x.assign(best)
    chi2, ndf = postfit_chi2(f)
    assert ndf == 18
    np.testing.assert_allclose(chi2, pearson(f), rtol=1e-9)


def test_an_empty_bin(caplog):
    """The prediction, not the observation, is the variance: an empty bin keeps
    its degree of freedom."""
    with tempfile.TemporaryDirectory() as d:
        path = write_tensor(os.path.join(d, "empty"))
        nobs = inputdata.FitInputData(path).data_obs.numpy().copy()
        nobs[0] = 0.0
        with caplog.at_level(logging.WARNING):
            f = fit(path, nobs=tf.constant(nobs), noBinByBinStat=True)
            chi2, ndf = postfit_chi2(f)
        assert ndf == 20 - 2
        np.testing.assert_allclose(chi2, pearson(f), rtol=1e-9)
        assert not [r for r in caplog.records if "chi2" in r.getMessage()]


def test_a_frozen_parameter_is_not_fitted():
    with tempfile.TemporaryDirectory() as d:
        path = write_tensor(os.path.join(d, "frozen"))
        f = fit(path, noBinByBinStat=True, freezeParameters=["sig"])
        chi2, ndf = postfit_chi2(f)
        assert f.nfreeparms == 1
        assert ndf == 20 - 1
        np.testing.assert_allclose(chi2, pearson(f), rtol=1e-9)


def test_a_gamma_centre_at_zero(tensors):
    """A frequentist toy can draw a bin-by-bin stat centre beta0 = 0, where the
    gamma constraint has zero curvature. Here the profiled parameter is
    positive and takes the bin in the fit-response projection."""
    f = fit(tensors["abcd"], CI_FITS["abcd"][1])
    beta0 = f.bbstat.beta0.numpy().copy()
    beta0[3] = 0.0
    f.bbstat.set_beta0(beta0)
    f.minimize()
    f._profile_beta()
    chi2, ndf = postfit_chi2(f)
    assert np.isfinite(chi2)
    assert ndf == saturated(f)[1] - 1


@pytest.mark.parametrize("mode", ["lite", "full"])
def test_pinned_gamma_preserves_data_variance(tmp_path, mode):
    """At zero centre, a fixed yield 10 and a signal with N=k=1 give
    beta_hat = max(0, n/2 - 10). Near n=9 the prediction stays at 10,
    so the residual 10-n has Poisson variance 10 even after profiling."""
    axis = hist.axis.Regular(1, 0, 1, name="x")
    data = hist.Hist(axis, storage=hist.storage.Double())
    data.values()[...] = 9
    writer = tensorwriter.TensorWriter()
    writer.add_channel([axis], "ch0")
    writer.add_data(data, "ch0")
    for name, value, variance in [("sig", 1, 1), ("bkg", 10, 0)]:
        h = hist.Hist(axis, storage=hist.storage.Weight())
        h.values()[...] = value
        h.variances()[...] = variance
        writer.add_process(h, name, "ch0", signal=name == "sig")
    writer.write(outfolder=str(tmp_path), outfilename="pinned")

    indata = inputdata.FitInputData(str(tmp_path / "pinned.hdf5"))
    options = make_options(
        binByBinStatType="gamma", binByBinStatMode=mode, freezeParameters=["sig"]
    )
    f = fitter.Fitter(indata, load_models([["Mu"]], indata), options)
    f.defaultassign()
    f.set_nobs(indata.data_obs)
    f.bbstat.set_beta0(tf.cast(f.bbstat.betamask, indata.dtype))
    fun = mh.load_mapping("BaseMapping", indata).compute_flat
    for dense in (False, True):
        terms = f._fit_response_terms(fun, dense_beta=dense)
        res, cov, reference = f._fit_response_covariance(terms, dense_beta=dense)
        np.testing.assert_allclose(res, [1.0])
        np.testing.assert_allclose(cov, [[10.0]])
        chi2, ndf = chi2_pseudo_inverse(res, cov, reference_variance=reference)
        assert ndf == 1
        np.testing.assert_allclose(chi2, 0.1)


def test_external_terms_fall_back_to_the_propagated_covariance(caplog):
    """Curvature without a fluctuating input: the response is not a projection,
    so the covariance is propagated through the fit's, as before."""
    with tempfile.TemporaryDirectory() as d:
        path = write_tensor(os.path.join(d, "external"), external_sig_prior=True)
        f = with_covariance(fit(path, noBinByBinStat=True))
        assert f._fit_response_unsupported() == "external likelihood terms"
        with caplog.at_level(logging.INFO):
            chi2, ndf = postfit_chi2(f)
        assert any(
            "propagated through the fit" in r.getMessage() for r in caplog.records
        )
        assert (chi2, ndf) == propagated_chi2(f)


def test_the_other_fallbacks(tensors):
    f = fit(tensors["abcd"], CI_FITS["abcd"][1])
    assert f._fit_response_unsupported() is None
    f.postfit_faces = {"jacobian": None, "hess_constraints": None}
    assert f._fit_response_unsupported() == "active constraint faces"
    f.postfit_faces = None
    f.regularizers = [object()]
    assert f._fit_response_unsupported() == "regularization"
    f.regularizers = []


def test_sharded():
    """The derivatives are all-bins computations, host-pinned like the chi2."""
    from tests.test_sharded_fit import _make_fitter

    with tempfile.TemporaryDirectory() as d:
        path = make_test_tensor(d)
        out = []
        for ndevices in (1, 2):
            f = _make_fitter(path, ndevices)
            f.minimize()
            f._profile_beta()
            out.append(postfit_chi2(f))
    (chi2_1, ndf_1), (chi2_2, ndf_2) = out
    assert ndf_1 == ndf_2 == 20 - 1
    np.testing.assert_allclose(chi2_2, chi2_1, rtol=1e-8)


def test_squared_poi_boundary_minimum_and_guards(tmp_path):
    """A non-negative POI (mu = x^2) pinned at its physical boundary mu = 0
    must not trigger the off-minimum guard or absorb a degree of freedom,
    while true off-minimum points and saddle points are still refused."""
    import pytest

    from rabbit import inputdata, tensorwriter
    from rabbit.param_models.helpers import load_models
    from tests.test_sparse_fit import make_options

    # 1. One-bin downward fluctuations: b = 10, s = 1, n in {5, 8, 9}
    axis1 = hist.axis.Integer(0, 1, name="bin")
    for obs in (5.0, 8.0, 9.0):
        w = tensorwriter.TensorWriter()
        w.add_channel([axis1], "ch0")
        w.add_data(np.array([obs]), "ch0")
        w.add_process(np.array([1.0]), "sig", "ch0", signal=True)
        w.add_process(np.array([10.0]), "bkg", "ch0")
        w.write(outfolder=str(tmp_path), outfilename=f"onebin_{int(obs)}")
        indata = inputdata.FitInputData(str(tmp_path / f"onebin_{int(obs)}.hdf5"))
        opts = make_options(noBinByBinStat=True, allowNegativeParam=False)
        f = fitter.Fitter(indata, load_models([["Mu"]], indata), opts)
        f.defaultassign()
        f.set_nobs(indata.data_obs)
        f.minimize()
        chi2, ndf = postfit_chi2(f)
        assert ndf == 1
        np.testing.assert_allclose(chi2, (10.0 - obs) ** 2 / 10.0, rtol=1e-6)
        # Also verify when x is explicitly nudged to a tiny nonzero boundary value
        f.x.assign(np.array([1e-8], dtype=f.x.numpy().dtype))
        chi2_tiny, ndf_tiny = postfit_chi2(f)
        assert ndf_tiny == 1
        np.testing.assert_allclose(chi2_tiny, (10.0 - obs) ** 2 / 10.0, rtol=1e-6)

        # Off-minimum point away from the boundary is still refused
        f.x.assign(np.array([0.5], dtype=f.x.numpy().dtype))
        with pytest.raises(ValueError, match="minimum of this likelihood"):
            postfit_chi2(f)

    # 2. Saddle point (data above bkg, evaluated near x = 0) is still refused,
    #    and a small positive interior minimum (n = 10.01) is NOT pinned.
    w_up = tensorwriter.TensorWriter()
    w_up.add_channel([axis1], "ch0")
    w_up.add_data(np.array([15.0]), "ch0")
    w_up.add_process(np.array([1.0]), "sig", "ch0", signal=True)
    w_up.add_process(np.array([10.0]), "bkg", "ch0")
    w_up.write(outfolder=str(tmp_path), outfilename="onebin_up")
    indata_up = inputdata.FitInputData(str(tmp_path / "onebin_up.hdf5"))
    f_up = fitter.Fitter(
        indata_up,
        load_models([["Mu"]], indata_up),
        make_options(noBinByBinStat=True, allowNegativeParam=False),
    )
    f_up.defaultassign()
    f_up.set_nobs(indata_up.data_obs)
    f_up.x.assign(np.array([1e-8], dtype=f_up.x.numpy().dtype))
    with pytest.raises(ValueError, match="minimum of this likelihood"):
        postfit_chi2(f_up)

    f_up.set_nobs(np.array([10.01], dtype=np.float64))
    f_up.defaultassign()
    f_up.minimize()
    chi2_int, ndf_int = postfit_chi2(f_up)
    assert ndf_int == 0
    np.testing.assert_allclose(chi2_int, 0.0, atol=1e-12)

    # 3. Two-bin card with 5% bkg lnN: data [5, 18], bkg [10, 20], sig [1, 0.5]
    axis2 = hist.axis.Integer(0, 2, name="bin")
    w2 = tensorwriter.TensorWriter()
    w2.add_channel([axis2], "ch0")
    w2.add_data(np.array([5.0, 18.0]), "ch0")
    w2.add_process(np.array([1.0, 0.5]), "sig", "ch0", signal=True)
    w2.add_process(np.array([10.0, 20.0]), "bkg", "ch0")
    w2.add_norm_systematic("bkg_lnN", "bkg", "ch0", 1.05)
    w2.write(outfolder=str(tmp_path), outfilename="twobin")
    indata2 = inputdata.FitInputData(str(tmp_path / "twobin.hdf5"))
    f2 = fitter.Fitter(
        indata2,
        load_models([["Mu"]], indata2),
        make_options(noBinByBinStat=True, allowNegativeParam=False),
    )
    f2.defaultassign()
    f2.set_nobs(indata2.data_obs)
    f2.minimize()
    chi2_2, ndf_2 = postfit_chi2(f2)

    # Must match the same card with sig frozen at 0
    f2_frz = fitter.Fitter(
        indata2,
        load_models([["Mu"]], indata2),
        make_options(
            noBinByBinStat=True,
            allowNegativeParam=False,
            freezeParameters=["sig"],
        ),
    )
    f2_frz.defaultassign()
    f2_frz.set_nobs(indata2.data_obs)
    x_frz = f2_frz.x.numpy()
    x_frz[0] = 0.0
    f2_frz.x.assign(x_frz)
    f2_frz.minimize()
    chi2_frz, ndf_frz = postfit_chi2(f2_frz)
    assert ndf_2 == ndf_frz == 2
    np.testing.assert_allclose(chi2_2, chi2_frz, rtol=1e-6)

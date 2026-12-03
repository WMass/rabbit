"""Discovery significance of a POI: Fitter.significance and --significance.

q0 = 2 (NLL(POI = 0) - NLL_min), other parameters profiled, one-sided.
Checked against

  * closed forms for counting experiments without systematics:
    Asimov (any number of bins, true POI 1)
        q0 = 2 sum_i [(s_i + b_i) ln(1 + s_i / b_i) - s_i]
    one bin with n observed and n > b
        q0 = 2 [n ln(n / b) - (n - b)],  and q0 = 0 for n < b;
  * an explicit pair of fits (POI free, POI frozen at 0) with systematics,
    for both POI parametrisations, and with a second POI that is profiled;

and that the fit's own results do not change, that rabbit_fit.py stores it
under results['significance'][POI], and that a blinded POI is refused before
the fit.
"""

import math
import os
import subprocess
import sys

import hist
import numpy as np
import pytest
import tensorflow as tf

from rabbit import fitter as rfitter
from rabbit import inputdata, io_tools, parsing, tensorwriter
from rabbit.callbacks import NoAcceptedStepError
from rabbit.param_models import helpers as ph

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RABBIT_FIT = os.path.join(REPO, "bin", "rabbit_fit.py")


def _write(path, name, sig, bkg, data, systematics=False):
    ax = hist.axis.Regular(len(sig), 0.0, 1.0, name="x")

    def h(values):
        out = hist.Hist(ax, storage=hist.storage.Weight())
        out.values()[...] = values
        out.variances()[...] = np.asarray(values) / 10.0
        return out

    hdata = hist.Hist(ax, storage=hist.storage.Double())
    hdata.values()[...] = data
    w = tensorwriter.TensorWriter()
    w.add_channel([ax], "ch0")
    w.add_data(hdata, "ch0")
    w.add_process(h(sig), "sig", "ch0", signal=True)
    w.add_process(h(bkg), "bkg", "ch0")
    if systematics:
        x = ax.centers
        w.add_systematic(
            [h(bkg * (1 + 0.2 * (x - 0.5))), h(bkg * (1 - 0.15 * (x - 0.5)))],
            "bkg_tilt",
            "bkg",
            "ch0",
            symmetrize=None,
        )
        w.add_norm_systematic("bkg_norm", "bkg", "ch0", 1.10)
    w.write(outfolder=str(path), outfilename=f"{name}.hdf5")
    return str(path / f"{name}.hdf5")


def _fitter(tensor, asimov, *options, freeze=None):
    args = parsing.common_parser().parse_args([tensor, *options])
    indata = inputdata.FitInputData(tensor)
    pm = ph.load_models([["Mu"]], indata, **vars(args))
    f = rfitter.make_fitter(indata, pm, args, do_blinding=False)
    f.defaultassign()
    if freeze is not None:
        f.freeze_params(freeze)
    if asimov:
        # as rabbit_fit.py -t -1: the expectation is the minimum
        f.set_nobs(f.expected_yield())
    else:
        f.set_nobs(indata.data_obs)
        f.minimize()
    return f


NOSYST = ["--noBinByBinStat"]
POI_MODES = {"squared": [], "linear": ["--allowNegativeParam"]}


@pytest.mark.parametrize("mode", POI_MODES)
def test_asimov_counting_closed_form(tmp_path, mode):
    s = np.array([5.0, 12.0, 20.0, 8.0])
    b = np.array([50.0, 40.0, 30.0, 60.0])
    tensor = _write(tmp_path, "asimov", s, b, s + b)
    f = _fitter(tensor, True, *NOSYST, *POI_MODES[mode])
    res = f.significance("sig")
    q0 = 2 * np.sum((s + b) * np.log1p(s / b) - s)
    assert res["q0"] == pytest.approx(q0, rel=1e-6)
    assert res["Z"] == pytest.approx(math.sqrt(q0), rel=1e-6)
    assert res["p0"] == pytest.approx(0.5 * math.erfc(math.sqrt(q0 / 2)), rel=1e-5)
    assert res["poi_hat"] == pytest.approx(1.0)


@pytest.mark.parametrize("mode", POI_MODES)
def test_one_bin_excess_closed_form(tmp_path, mode):
    s, b, n = 10.0, 25.0, 41.0
    tensor = _write(tmp_path, "excess", [s], [b], [n])
    res = _fitter(tensor, False, *NOSYST, *POI_MODES[mode]).significance("sig")
    q0 = 2 * (n * math.log(n / b) - (n - b))
    assert res["q0"] == pytest.approx(q0, rel=1e-6)
    assert res["poi_hat"] == pytest.approx((n - b) / s, rel=1e-5)


@pytest.mark.parametrize("mode", POI_MODES)
def test_one_bin_deficit_is_not_significant(tmp_path, mode):
    tensor = _write(tmp_path, "deficit", [10.0], [25.0], [18.0])
    res = _fitter(tensor, False, *NOSYST, *POI_MODES[mode]).significance("sig")
    assert res["q0"] == 0.0 and res["Z"] == 0.0 and res["p0"] == 0.5


def _toy(tmp_path):
    x = (np.arange(15) + 0.5) / 15
    sig = 15.0 * np.exp(-0.5 * ((x - 0.5) / 0.12) ** 2)
    bkg = 80.0 * (1.2 - x)
    data = np.random.default_rng(5).poisson(0.8 * sig + bkg * (1 + 0.05 * (x - 0.5)))
    return _write(tmp_path, "toy", sig, bkg, data, systematics=True)


@pytest.mark.parametrize("mode", POI_MODES)
def test_matches_a_fit_with_the_poi_frozen_at_zero(tmp_path, mode):
    tensor = _toy(tmp_path)
    f = _fitter(tensor, False, *POI_MODES[mode])
    nll_free = f.reduced_nll().numpy()
    x_free = f.x.numpy().copy()
    status = f.minimizer_status()
    res = f.significance("sig")
    # the fitter is back at its minimum, with its own minimizer outcome and
    # nothing frozen
    np.testing.assert_array_equal(f.x.numpy(), x_free)
    assert f.reduced_nll().numpy() == nll_free
    assert f.minimizer_status() == status
    assert not f.frozen_params_mask.numpy().any()

    # the background-only fit: the POI starts at 0 and stays there
    g = _fitter(
        tensor, False, *POI_MODES[mode], "--expectSignal", "sig", "0", freeze="sig"
    )
    assert g.get_poi().numpy()[0] == 0.0
    q0 = 2 * (g.reduced_nll().numpy() - nll_free)
    assert q0 > 1
    assert res["q0"] == pytest.approx(q0, rel=1e-5)


def test_parametrisations_agree(tmp_path):
    tensor = _toy(tmp_path)
    squared = _fitter(tensor, False).significance("sig")
    linear = _fitter(tensor, False, "--allowNegativeParam").significance("sig")
    assert squared["q0"] == pytest.approx(linear["q0"], rel=1e-5)
    assert squared["poi_hat"] == pytest.approx(linear["poi_hat"], rel=1e-4)


def test_other_pois_are_profiled(tmp_path):
    ax = hist.axis.Regular(12, 0.0, 1.0, name="x")
    x = ax.centers

    def h(values):
        out = hist.Hist(ax, storage=hist.storage.Weight())
        out.values()[...] = values
        out.variances()[...] = values / 10.0
        return out

    s1 = 20.0 * np.exp(-0.5 * ((x - 0.3) / 0.1) ** 2)
    s2 = 15.0 * np.exp(-0.5 * ((x - 0.6) / 0.15) ** 2)
    b = 60.0 * (1.3 - x)
    hdata = hist.Hist(ax, storage=hist.storage.Double())
    hdata.values()[...] = np.random.default_rng(1).poisson(s1 + 0.7 * s2 + b)
    w = tensorwriter.TensorWriter()
    w.add_channel([ax], "ch0")
    w.add_data(hdata, "ch0")
    w.add_process(h(s1), "s1", "ch0", signal=True)
    w.add_process(h(s2), "s2", "ch0", signal=True)
    w.add_process(h(b), "b", "ch0")
    w.add_norm_systematic("b_norm", "b", "ch0", 1.10)
    w.write(outfolder=str(tmp_path), outfilename="two.hdf5")
    tensor = str(tmp_path / "two.hdf5")

    f = _fitter(tensor, False)
    nll_free = f.reduced_nll().numpy()
    for i, param in enumerate(("s1", "s2")):
        res = f.significance(param)
        g = _fitter(tensor, False, "--expectSignal", param, "0", freeze=param)
        # the other POI moved away from its best fit in the reference (by 0.08
        # for s1 when s2 is at 0, and to 0 for s2 when s1 is)
        other = 1 - i
        assert abs(g.get_poi().numpy()[other] - f.get_poi().numpy()[other]) > 0.05
        q0 = 2 * (g.reduced_nll().numpy() - nll_free)
        assert res["q0"] == pytest.approx(q0, rel=1e-5)


def test_a_failed_background_only_fit_gives_nan(tmp_path, monkeypatch):
    f = _fitter(_toy(tmp_path), False)
    x_free = f.x.numpy().copy()
    status = f.minimizer_status()

    def never_accepts(*args, **kwargs):
        f.x.assign_add(tf.ones_like(f.x))
        raise NoAcceptedStepError("it never accepted a step.")

    monkeypatch.setattr(f, "minimize", never_accepts)
    res = f.significance("sig")
    assert math.isnan(res["q0"]) and math.isnan(res["Z"]) and math.isnan(res["p0"])
    assert res["poi_hat"] > 0
    np.testing.assert_array_equal(f.x.numpy(), x_free)
    assert f.minimizer_status() == status
    assert not f.frozen_params_mask.numpy().any()


def test_only_pois(tmp_path):
    f = _fitter(_toy(tmp_path), False)
    with pytest.raises(ValueError, match="not a POI"):
        f.significance("bkg_norm")


def test_not_a_frozen_poi(tmp_path):
    # e.g. caught by a --freezeParameters regex: the test would be meaningless,
    # and the POI must not come back unfrozen
    f = _fitter(_toy(tmp_path), False, freeze="sig")
    with pytest.raises(ValueError, match="is frozen"):
        f.significance("sig")
    assert bool(f.frozen_params_mask.numpy()[0])


def _rabbit_fit(*argv, check=True):
    return subprocess.run(
        [sys.executable, RABBIT_FIT, *argv], check=check, capture_output=True, text=True
    )


def test_rabbit_fit_stores_it_and_leaves_the_fit_alone(tmp_path):
    tensor = _toy(tmp_path)
    common = [tensor, "-o", str(tmp_path), "-t", "0", "--unblind", "--doImpacts"]
    _rabbit_fit(*common, "--postfix", "plain")
    _rabbit_fit(*common, "--significance", "--postfix", "signif")
    plain = io_tools.get_fitresult(str(tmp_path / "fitresults_plain.hdf5"))
    signif = io_tools.get_fitresult(str(tmp_path / "fitresults_signif.hdf5"))

    res = signif["significance"]["sig"]
    assert set(res) == {"q0", "Z", "p0", "poi_hat"}
    assert res["q0"] > 1 and res["Z"] == pytest.approx(math.sqrt(res["q0"]))
    assert "significance" not in plain
    for key in ("parms", "cov", "impacts"):
        np.testing.assert_array_equal(
            signif[key].get().values(), plain[key].get().values()
        )


def test_rabbit_fit_expected_and_toys(tmp_path):
    tensor = _toy(tmp_path)
    _rabbit_fit(tensor, "-o", str(tmp_path), "-t", "-1", "2", "--significance", "sig")
    fn = str(tmp_path / "fitresults.hdf5")
    for result in ("asimov", "toy1", "toy2"):
        res = io_tools.get_fitresult(fn, result=result)["significance"]["sig"]
        assert np.isfinite(res["q0"]) and res["q0"] >= 0


def test_rabbit_fit_refuses_a_blinded_poi_before_fitting(tmp_path):
    out = _rabbit_fit(
        _toy(tmp_path), "-o", str(tmp_path), "-t", "0", "--significance", check=False
    )
    assert out.returncode != 0
    assert "--unblind sig" in out.stderr
    assert "Perform iterative fit" not in out.stderr
    assert not list(tmp_path.glob("fitresults*"))


def test_rabbit_fit_refuses_a_frozen_poi_before_fitting(tmp_path):
    out = _rabbit_fit(
        _toy(tmp_path),
        "-o",
        str(tmp_path),
        "-t",
        "-1",
        "--freezeParameters",
        "sig",
        "--significance",
        check=False,
    )
    assert out.returncode != 0
    assert "sig is frozen in this fit" in out.stderr
    assert "Perform iterative fit" not in out.stderr
    assert not list(tmp_path.glob("fitresults*"))


def test_rabbit_fit_names_unknown_pois(tmp_path):
    out = _rabbit_fit(
        _toy(tmp_path),
        "-o",
        str(tmp_path),
        "-t",
        "-1",
        "--significance",
        "bkg",
        check=False,
    )
    assert out.returncode != 0
    assert "are not POIs" in out.stderr

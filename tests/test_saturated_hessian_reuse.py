"""The saturated sub-fit's first preconditioner reuses the post-fit Hessian.

``--computeSaturatedProjectionTests --precondition`` builds the saturated
sub-fit's first preconditioner from the exact Hessian of the composite
(analysis model + one bin scale per projected bin) at its start: the main
fit's minimum with every bin scale at 1. There the composite loss equals the
main loss on the analysis parameters, so that Hessian IS the post-fit one on
those parameters, plus the bin-scale rows and columns.
``Fitter.seed_fit_hess_from`` embeds the post-fit Hessian by parameter NAME
(the composite inserts the bin scales between the POUs and the systematics),
computes the bin-scale rows exactly from HVPs, and arms the composite's
``_cached_fit_hess`` (WMass/rabbit#244), which the next
``loss_val_grad_hess()`` at exactly that state takes.

Pinned here:

* the reused matrix equals a fresh ``loss_val_grad_hess()`` of the composite,
  to round-off, for a template fit (bin-by-bin stat on, Mu squared storage),
  with blinding, with a frozen parameter, and for an ABCD model;
* it is never seeded when it is not the same matrix (source moved, bin scales
  off their identity, data, tau, frozen set or de-biasing different), and a
  seeded one is never taken at another state;
* the tests are sensitive: a stale Hessian, or a positional instead of a
  by-name embedding, fails the comparison;
* end to end (bin/rabbit_fit.py, blinded data fit, trust-krylov and
  trust-constr with --constraints), the reuse happens, and the saturated test
  gives the same q, ndf and sub-fit parameters as with
  --noSaturatedHessianReuse, to the minimiser's resolution.
"""

import copy
import os
import subprocess
import sys
from types import SimpleNamespace

import hist
import numpy as np
import pytest
import tensorflow as tf

from rabbit import fitter, inputdata, tensorwriter
from rabbit.param_models import helpers as pmh
from rabbit.param_models import param_model as pm

NBINS = 12
NGROUP = 4
GROUPS = np.repeat(np.arange(NGROUP), NBINS // NGROUP)

# The reused and the fresh matrix are two evaluations of the same Hessian
# through different graphs (the main loss vs the composite with the bin scales
# multiplying by exactly 1): equal to round-off, not bitwise.
RTOL = 1e-10
ATOL = 1e-9


def make_tensor(path):
    rng = np.random.default_rng(1234)
    ax = hist.axis.Regular(NBINS, -3, 3, name="x")
    h_data = hist.Hist(ax, storage=hist.storage.Double())
    h_sig = hist.Hist(ax, storage=hist.storage.Weight())
    h_bkg = hist.Hist(ax, storage=hist.storage.Weight())
    h_data.fill(np.concatenate([rng.normal(0, 1, 6000), rng.uniform(-3, 3, 3000)]))
    h_sig.fill(rng.normal(0.05, 1, 6000))
    h_bkg.fill(rng.uniform(-3, 3, 3000))
    h_up = h_sig.copy()
    h_up.values()[...] *= np.linspace(0.95, 1.05, NBINS)
    h_dn = h_sig.copy()
    h_dn.values()[...] *= np.linspace(1.04, 0.96, NBINS)

    w = tensorwriter.TensorWriter()
    w.add_channel(h_data.axes, "ch0")
    w.add_data(h_data, "ch0")
    w.add_process(h_sig, "sig", "ch0", signal=True)
    w.add_process(h_bkg, "bkg", "ch0", signal=False)
    w.add_norm_systematic("bkgNorm", ["bkg"], "ch0", 1.05)
    w.add_systematic([h_up, h_dn], "sigShape", "sig", "ch0", symmetrize="average")
    w.write(outfolder=os.path.dirname(path), outfilename=os.path.basename(path))


def make_abcd_tensor(path):
    ax_pt = hist.axis.Regular(4, 26, 46, name="pt")
    ax_iso = hist.axis.Variable([0, 0.15, np.inf], name="relIso")
    ax_mt = hist.axis.Variable([0, 40, np.inf], name="mt")
    rng = np.random.default_rng(123)

    def h3(scale):
        h = hist.Hist(ax_pt, ax_iso, ax_mt, storage=hist.storage.Weight())
        v = rng.uniform(0.5, 2.0, size=(4, 2, 2)) * scale
        h.values()[...] = v
        h.variances()[...] = v * 0.2
        return h

    w = tensorwriter.TensorWriter()
    w.add_channel([ax_pt, ax_iso, ax_mt], "ch0")
    h_sig, h_fake = h3(100.0), h3(40.0)
    h_data = hist.Hist(ax_pt, ax_iso, ax_mt, storage=hist.storage.Weight())
    # not the exact sum: a real residual, so the bin scales have a gradient
    h_data.values()[...] = np.round(
        (h_sig.values() + h_fake.values()) * rng.uniform(0.9, 1.1, size=(4, 2, 2))
    )
    h_data.variances()[...] = h_data.values()
    w.add_data(h_data, "ch0")
    w.add_process(h_sig, "Sig", "ch0", signal=True)
    w.add_process(h_fake, "Fake", "ch0")
    w.add_norm_systematic("sig_norm", "Sig", "ch0", 1.05)
    w.add_norm_systematic("fake_norm", "Fake", "ch0", 1.03)
    w.write(outfolder=os.path.dirname(path), outfilename=os.path.basename(path))


def make_options(**kwargs):
    defaults = dict(
        earlyStopping=-1,
        noBinByBinStat=False,
        binByBinStatMode="lite",
        binByBinStatType="automatic",
        covarianceFit=False,
        chisqFit=False,
        diagnostics=False,
        minimizerMethod="trust-krylov",
        prefitUnconstrainedNuisanceUncertainty=0.0,
        freezeParameters=[],
        setConstraintMinimum=[],
        unblind=[],
        blindingGroup=[],
        maxRestarts=-1,
        precondition=True,
    )
    defaults.update(kwargs)
    return SimpleNamespace(**defaults)


@pytest.fixture(scope="module")
def template_path(tmp_path_factory):
    p = str(tmp_path_factory.mktemp("reuse") / "template.hdf5")
    make_tensor(p)
    return p


@pytest.fixture(scope="module")
def abcd_path(tmp_path_factory):
    p = str(tmp_path_factory.mktemp("reuse") / "abcd.hdf5")
    make_abcd_tensor(p)
    return p


def main_fit(path, model="Mu", blind=False, freeze=(), **opts):
    """The main fit at its minimum, plus its post-fit Hessian entry, the way
    bin/rabbit_fit.py::fit computes it."""
    ind = inputdata.FitInputData(path)
    if model == "Mu":
        model = pm.Mu(ind)
    else:
        model = pmh.load_models([model], ind)
    options = make_options(freezeParameters=list(freeze), **opts)
    f = fitter.Fitter(ind, model, options, do_blinding=blind)
    f.set_nobs(ind.data_obs, variances=ind.data_var)
    f.defaultassign()
    if blind:
        f.set_blinding_offsets(True)
    f.minimize()
    if f.bbstat.enabled:
        f._profile_beta()
    val, grad, hess = f.loss_val_grad_hess()
    return f, f.fit_hess_entry(val, grad, hess)


def saturated_fitter(f, freeze=()):
    """Mirror of the composite set-up in bin/rabbit_fit.py::save_hists (a
    script, so not importable), up to the point where it seeds the cache."""
    ind = f.indata
    if ind.channel_info["ch0"]["axes"][0].name == "x":
        groups = {"ch0": GROUPS}
        info = {"ch0": {"axes": [hist.axis.Regular(NGROUP, 0, NGROUP, name="g")]}}
    else:
        # ABCD: project onto pt, summing iso and mt
        groups = {"ch0": np.repeat(np.arange(4), 4)}
        info = {"ch0": {"axes": [hist.axis.Regular(4, 26, 46, name="pt")]}}
    sat = pm.SaturatedProjectModel(ind, info, groups)
    orig = f.param_model
    composite = pm.CompositeParamModel([orig, sat])

    fs = copy.deepcopy(f)
    toy_x0 = tf.identity(fs.x0.value())
    regs, tau = fs.regularizers, float(fs.tau.numpy())
    fs.init_fit_parms(
        composite, [], unblind=[], blinding_group=[], freeze_parameters=list(freeze)
    )
    fs.x0[composite.nparams :].assign(toy_x0[orig.nparams :])
    fs.x0[: orig.nparams].assign(toy_x0[: orig.nparams])
    fs.regularizers = regs
    fs.tau.assign(tau)
    fs.xdefaultassign()
    fs.arm_regularizers()
    if fs.do_blinding:
        fs.set_blinding_offsets(blind=True)
    x_main = f.x.numpy()
    fs.x[: orig.nparams].assign(x_main[: orig.nparams])
    fs.x[composite.nparams :].assign(x_main[orig.nparams :])
    fs.arm_regularizers()
    return fs, np.arange(orig.nparams, composite.nparams)


def take_seeded(fs):
    """The matrix the preconditioner's loss_val_grad_hess() gets, asserting
    that it is the seeded one, then a fresh computation at the same state."""
    seeded = fs._cached_fit_hess[3]
    # what Fitter._reference_matrix ("hessian") calls
    _, _, got = fs.loss_val_grad_hess()
    assert got is seeded, "the seeded Hessian was not taken"
    assert fs._cached_fit_hess is None, "a cache entry is single use"
    _, _, fresh = fs.loss_val_grad_hess()
    assert fresh is not seeded
    return np.asarray(got), np.asarray(fresh)


CASES = {
    "template_bbstat": dict(),
    "template_nobbstat": dict(noBinByBinStat=True),
    "blinded": dict(blind=True),
    "frozen": dict(freeze=("bkgNorm",)),
    "hvp_batch": dict(hvpBatch=4),
    "abcd": dict(model=["ABCDIsoMT", "Fake", "ch0"]),
}


@pytest.mark.parametrize("case", list(CASES))
def test_reused_hessian_equals_a_fresh_one(case, template_path, abcd_path):
    kw = dict(CASES[case])
    path = abcd_path if "model" in kw else template_path
    freeze = kw.get("freeze", ())
    f, entry = main_fit(path, **kw)
    fs, sat_idx = saturated_fitter(f, freeze=freeze)
    if case == "frozen":
        assert len(f.frozen_indices) == 1
    assert fs.seed_fit_hess_from(f, entry)
    got, fresh = take_seeded(fs)
    np.testing.assert_allclose(got, fresh, rtol=RTOL, atol=ATOL)
    # the bin-scale block is not trivially zero: the test covers it
    assert np.abs(fresh[np.ix_(sat_idx, sat_idx)]).max() > 1.0
    # and it is not one by accident of layout: a positional embedding differs
    n = len(f.parms)
    naive = fresh.copy()
    naive[:n, :n] = np.asarray(entry[3])
    assert not np.allclose(naive, fresh, rtol=RTOL, atol=ATOL)


def test_negative_control_stale_hessian_is_caught(template_path):
    """A Hessian from another point, forced past the validity checks (forged
    tag, the correct value and gradient), is caught by the comparison."""
    f, entry = main_fit(template_path)
    tag, val, grad, _ = entry
    x_star = f.x.numpy()
    f.x.assign(x_star * 1.05 + 0.01)
    _, _, stale = f.loss_val_grad_hess()
    f.x.assign(x_star)
    fs, _ = saturated_fitter(f)
    assert fs.seed_fit_hess_from(f, (f._hess_cache_tag(True), val, grad, stale))
    got, fresh = take_seeded(fs)
    assert not np.allclose(got, fresh, rtol=RTOL, atol=ATOL)


def _refused(fs, f, entry):
    ok = fs.seed_fit_hess_from(f, entry)
    return not ok and fs.__dict__.get("_cached_fit_hess") is None


def test_not_seeded_when_the_source_moved(template_path):
    f, entry = main_fit(template_path)
    fs, _ = saturated_fitter(f)
    x = f.x.numpy()
    f.x.assign(np.nextafter(x, np.inf))
    assert _refused(fs, f, entry)


def test_not_seeded_off_the_bin_scale_identity(template_path):
    f, entry = main_fit(template_path)
    fs, sat_idx = saturated_fitter(f)
    fs.x[int(sat_idx[0])].assign(1.01)
    assert _refused(fs, f, entry)


def test_not_seeded_at_another_shared_point(template_path):
    f, entry = main_fit(template_path)
    fs, _ = saturated_fitter(f)
    fs.x[0].assign(fs.x[0] * (1 + 1e-15) + 1e-15)
    assert _refused(fs, f, entry)


def test_not_seeded_with_other_data_or_tau(template_path):
    f, entry = main_fit(template_path)
    fs, _ = saturated_fitter(f)
    fs.set_nobs(fs.nobs * 1.001)
    assert _refused(fs, f, entry)
    fs, _ = saturated_fitter(f)
    fs.tau.assign(fs.tau + 1.0)
    assert _refused(fs, f, entry)


def test_not_seeded_with_another_frozen_set(template_path):
    f, entry = main_fit(template_path)
    fs, _ = saturated_fitter(f, freeze=("bkgNorm",))
    assert _refused(fs, f, entry)


def test_not_seeded_with_mcstat_debiasing(template_path):
    f, entry = main_fit(template_path)
    fs, _ = saturated_fitter(f)
    fs.mcstat_debias_active = True
    assert _refused(fs, f, entry)


def test_not_seeded_with_another_blinding(template_path):
    f, entry = main_fit(template_path, blind=True)
    fs, _ = saturated_fitter(f)
    fs.blinding.offsets_poi_add.assign(fs.blinding.offsets_poi_add + 0.1)
    assert _refused(fs, f, entry)


def test_seeded_entry_not_taken_at_another_state(template_path):
    """Seeded, then the state moves by one ulp: the next Hessian is fresh."""
    f, entry = main_fit(template_path)
    fs, _ = saturated_fitter(f)
    assert fs.seed_fit_hess_from(f, entry)
    seeded = fs._cached_fit_hess[3]
    fs.x.assign(np.nextafter(fs.x.numpy(), np.inf))
    _, _, got = fs.loss_val_grad_hess()
    assert got is not seeded
    assert fs.__dict__.get("_cached_fit_hess") is None


# ------------------------------------------------------------- end to end


def _rabbit_fit(path, out, *extra):
    script = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "bin",
        "rabbit_fit.py",
    )
    log = subprocess.run(
        [
            sys.executable,
            script,
            path,
            "-o",
            str(out),
            "-t",
            "0",
            "--saveHists",
            "--computeSaturatedProjectionTests",
            "-m",
            "Project",
            "ch0",
            "x",
            "--precondition",
            "--earlyStopping",
            "-1",
            *extra,
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    from rabbit import io_tools

    res = io_tools.get_fitresult(str(out / "fitresults.hdf5"))
    (sat,) = res["mappings"].values()
    return res, sat, log.stdout + log.stderr


# two rabbit_fit runs each: the default trust-krylov path is covered by the
# in-process tests above, here with the post-fit Hessian from batched HVPs
E2E = {
    "trust_constr": [
        "--minimizerMethod",
        "trust-constr",
        "--constraints",
        "Bounds",
        "bkgNorm<=0.5",
    ],
    "trust_krylov_hvp_batch": ["--hvpBatch", "4"],
}


@pytest.mark.parametrize("case", list(E2E))
def test_saturated_test_unchanged_by_the_reuse(case, template_path, tmp_path):
    extra = E2E[case]
    _, sat_r, log_r = _rabbit_fit(template_path, tmp_path / "reuse", *extra)
    _, sat_n, log_n = _rabbit_fit(
        template_path, tmp_path / "noreuse", *extra, "--noSaturatedHessianReuse"
    )
    assert "Reusing the post-fit Hessian" in log_r
    assert "Reusing the post-fit Hessian" not in log_n
    for key in ("chi2_saturated", "ndf_saturated"):
        a, b = float(sat_r[key]), float(sat_n[key])
        # the preconditioner is built from the same matrix to round-off, so
        # the sub-fit can differ at the minimiser's own resolution only
        assert abs(a - b) <= 1e-6 * max(1.0, abs(b)), (key, a, b)
    pr = sat_r["saturated_fit"]["parms"].get().values()
    pn = sat_n["saturated_fit"]["parms"].get().values()
    np.testing.assert_allclose(pr, pn, rtol=1e-5, atol=1e-6)

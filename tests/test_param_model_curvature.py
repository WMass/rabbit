"""--minimizerParamModelCurvature: an approximation of a param model's own
curvature, used while the minimiser iterates and nowhere else.

A param model may offer ``approximate_curvature()``, a context manager inside
which its value and first derivative are unchanged and its second derivative
may be approximated. The Fitter enters it around every minimisation (each fit
leg with its preconditioner builds and restarts, the warm-start release step,
the --forceLinear step, the contour scans) under ``approximate``, and nowhere
else. The tests check

* the interface: the default is a no-op; CompositeParamModel forwards to the
  submodels that offer one and keeps the exact curvature of the others
  (SaturatedProjectModel's square); scopes restore on exit;
* the contract on the toy model (tests/curvature_toy_model.py): inside the
  scope the loss value and gradient are bitwise unchanged and the Hessian
  loses exactly sum_k dL/dy_k d2y_k/dp2;
* the set-up error when no model offers an approximation;
* where the scope is: every Hessian / HVP evaluation made by a minimisation
  sees the approximation, every one made outside does not (probed on the
  model's state at each call);
* exactness of the results: an approximate fit reaches the exact fit's
  minimum and its post-fit Hessian, covariance, EDM and impacts equal those of
  an exact Fitter at the same point; end to end through rabbit_fit.py, every
  stored array (parameters, covariance, impacts, histogram errors, the
  saturated test) agrees with the exact run.
"""

import os
import subprocess
import sys

import hist
import numpy as np
import pytest
import tensorflow as tf

from rabbit import fitter, inputdata, tensorwriter
from rabbit.param_models.param_model import (
    CompositeParamModel,
    Mu,
    ParamModel,
    SaturatedProjectModel,
)
from rabbit.tfhelpers import edmval_cov

from .curvature_toy_model import CurvatureToyModel

NBINS = 20
NGROUP = 4
GROUPS = np.repeat(np.arange(NGROUP), NBINS // NGROUP)
TOY = "tests.curvature_toy_model.CurvatureToyModel"


def make_tensor(outdir):
    """Signal + background + a norm and a shape systematic. The data are NOT
    the model's shape (wider signal), so the residuals at the minimum, and
    with them the dropped curvature term, are large."""
    rng = np.random.default_rng(1234)
    ax = hist.axis.Regular(NBINS, -5, 5, name="x")
    h_data = hist.Hist(ax, storage=hist.storage.Double())
    h_sig = hist.Hist(ax, storage=hist.storage.Weight())
    h_bkg = hist.Hist(ax, storage=hist.storage.Weight())
    h_up = hist.Hist(ax, storage=hist.storage.Weight())
    h_data.fill(np.concatenate([rng.normal(0.3, 1.4, 9000), rng.uniform(-5, 5, 4000)]))
    h_sig.fill(rng.normal(0, 1, 100000), weight=0.08)
    h_bkg.fill(rng.uniform(-5, 5, 100000), weight=0.04)
    h_up.fill(rng.uniform(-5, 5, 100000) * 0.9, weight=0.04)
    w = tensorwriter.TensorWriter()
    w.add_channel(h_data.axes, "ch0")
    w.add_data(h_data, "ch0")
    w.add_process(h_sig, "sig", "ch0", signal=True)
    w.add_process(h_bkg, "bkg", "ch0", signal=False)
    w.add_norm_systematic("bkgNorm", ["bkg"], "ch0", 1.05)
    w.add_systematic(h_up, "bkgShape", "bkg", "ch0", symmetrize="average")
    w.write(outfolder=outdir, outfilename="curvature_tensor.hdf5")
    return os.path.join(outdir, "curvature_tensor.hdf5")


def make_options(**kwargs):
    defaults = dict(
        earlyStopping=-1,
        noBinByBinStat=True,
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
        minimizerParamModelCurvature="exact",
    )
    defaults.update(kwargs)
    from types import SimpleNamespace

    return SimpleNamespace(**defaults)


@pytest.fixture(scope="module")
def tensor_path(tmp_path_factory):
    return make_tensor(str(tmp_path_factory.mktemp("curvature")))


@pytest.fixture(scope="module")
def indata(tensor_path):
    return inputdata.FitInputData(tensor_path)


def make_fitter(indata, model=None, **opts):
    model = CurvatureToyModel(indata) if model is None else model
    f = fitter.Fitter(indata, model, make_options(**opts))
    f.set_nobs(indata.data_obs)
    return f


def make_saturated(indata):
    channel_info = {"ch0": {"axes": [hist.axis.Regular(NGROUP, 0, NGROUP, name="g")]}}
    return SaturatedProjectModel(indata, channel_info, {"ch0": GROUPS})


class Probe:
    """Records, per call of a Fitter method, whether the toy model was
    approximating at the time."""

    def __init__(self, monkeypatch, f, model, names):
        self.calls = {n: [] for n in names}
        for n in names:
            orig = getattr(f, n)

            def wrapped(*a, _orig=orig, _n=n, **k):
                if tf.executing_eagerly():
                    self.calls[_n].append(model.approximating)
                else:
                    # inside a traced native minimiser loop: record the gate
                    # at run time
                    tf.py_function(
                        lambda g, _n=_n: self.calls[_n].append(float(g) == 0.0) or 0.0,
                        [model.second_order],
                        Tout=tf.float64,
                    )
                return _orig(*a, **k)

            monkeypatch.setattr(f, n, wrapped)


# ------------------------------------------------------------------ interface


def test_default_is_a_no_op(indata):
    for m in (Mu(indata), make_saturated(indata)):
        assert m.has_curvature_approximation is False
        with m.approximate_curvature():
            pass
    assert ParamModel.has_curvature_approximation is False


def test_composite_forwards_to_the_models_that_offer_one(indata):
    toy = CurvatureToyModel(indata)
    comp = CompositeParamModel([toy, make_saturated(indata)])
    assert comp.has_curvature_approximation
    assert not CompositeParamModel(
        [Mu(indata), make_saturated(indata)]
    ).has_curvature_approximation
    with comp.approximate_curvature():
        assert toy.approximating
        with comp.approximate_curvature():
            assert toy.approximating
        assert toy.approximating
    assert not toy.approximating
    with pytest.raises(RuntimeError):
        with comp.approximate_curvature():
            raise RuntimeError("boom")
    assert not toy.approximating
    # a composite of composites
    outer = CompositeParamModel([comp])
    assert outer.has_curvature_approximation
    with outer.approximate_curvature():
        assert toy.approximating
    assert not toy.approximating


def test_duck_typed_submodel_without_the_interface(indata):
    """Param models need not subclass ParamModel."""

    class Bare:
        def __init__(self, m):
            self.__dict__.update(
                {k: getattr(m, k) for k in ("npoi", "npou", "params", "is_linear")}
            )
            self.xparamdefault = m.xparamdefault
            self.allowNegativeParam = m.allowNegativeParam
            self.compute = m.compute

        @property
        def nparams(self):
            return self.npoi + self.npou

    toy = CurvatureToyModel(indata)
    comp = CompositeParamModel([Bare(Mu(indata, allowNegativeParam=True)), toy])
    assert comp.has_curvature_approximation
    with comp.approximate_curvature():
        assert toy.approximating


# ------------------------------------------------- contract on the toy model


def _loss_pieces(f):
    val, grad, hess = f.loss_val_grad_hess()
    return val.numpy(), grad.numpy(), hess.numpy()


def test_inside_the_scope_only_the_model_second_derivative_changes(indata):
    """Value and gradient bitwise unchanged; the Hessian loses exactly
    sum_b dL/dy_b d2y_b/dp2 in the model's own block, which is checked
    against the analytic term."""
    toy = CurvatureToyModel(indata)
    f = make_fitter(indata, toy)
    f.minimize()
    v0, g0, h0 = _loss_pieces(f)
    with toy.approximate_curvature():
        v1, g1, h1 = _loss_pieces(f)
        _, _, hp = f.loss_val_grad_hessp(tf.constant(np.ones_like(g0)))
    v2, g2, h2 = _loss_pieces(f)
    assert v0 == v1 and np.array_equal(g0, g1)
    assert np.array_equal(h0, h2)
    np.testing.assert_allclose(hp.numpy(), h1 @ np.ones_like(g0), rtol=1e-10)

    # the dropped term, analytically: sum_b u_b y_b A_b A_b^T, u = dL/dy
    p = f.x.numpy()[:2]
    y = toy._y(tf.constant(p)).numpy()
    with tf.GradientTape() as t:
        yv = tf.Variable(y)
        t.watch(yv)
        # the loss as a function of y at fixed theta, via a model whose
        # compute returns the watched y
        toy_y = toy.y
        toy.y = lambda _p: yv
        try:
            loss = f._compute_loss()
        finally:
            toy.y = toy_y
    u = t.gradient(loss, yv).numpy()
    A = toy._A.numpy()
    dropped = np.einsum("b,b,bi,bj->ij", u, y, A, A)
    diff = h0 - h1
    np.testing.assert_allclose(diff[:2, :2], dropped, rtol=1e-8, atol=1e-10)
    assert np.abs(diff[2:, :]).max() == 0.0 and np.abs(diff[:, 2:]).max() == 0.0
    # and it is not small: a leak of the approximate Hessian would show
    assert np.abs(dropped).max() / np.abs(h0[:2, :2]).max() > 1e-2


def test_composite_keeps_the_saturated_curvature(indata):
    toy = CurvatureToyModel(indata)
    sat = make_saturated(indata)
    comp = CompositeParamModel([toy, sat])
    f = make_fitter(indata, comp)
    # off the identity, where the saturated square has curvature
    x = f.x.numpy().copy()
    x[2 : 2 + NGROUP] = [1.1, 0.9, 1.05, 0.95]
    f.x.assign(x)
    v0, g0, h0 = _loss_pieces(f)
    with comp.approximate_curvature():
        v1, g1, h1 = _loss_pieces(f)
    assert v0 == v1 and np.array_equal(g0, g1)
    sat_idx = np.arange(2, 2 + NGROUP)  # composite layout [poi | pou_toy | pou_sat]
    np.testing.assert_array_equal(
        h0[np.ix_(sat_idx, sat_idx)], h1[np.ix_(sat_idx, sat_idx)]
    )
    assert np.abs(h0[:2, :2] - h1[:2, :2]).max() > 0


# ------------------------------------------------------------------- set-up


def test_error_at_setup_when_no_model_offers_it(indata):
    with pytest.raises(ValueError, match="no param model in Mu offers"):
        make_fitter(indata, Mu(indata), minimizerParamModelCurvature="approximate")
    comp = CompositeParamModel([Mu(indata), make_saturated(indata)])
    with pytest.raises(
        ValueError, match=r"CompositeParamModel\[Mu, SaturatedProjectModel\]"
    ):
        make_fitter(indata, comp, minimizerParamModelCurvature="approximate")
    with pytest.raises(ValueError, match="must be one of"):
        make_fitter(indata, Mu(indata), minimizerParamModelCurvature="gauss")
    # exact: any model
    make_fitter(indata, Mu(indata), minimizerParamModelCurvature="exact")
    # the saturated re-init of an approximate fitter with a model that has it
    f = make_fitter(indata, minimizerParamModelCurvature="approximate")
    f.init_fit_parms(CompositeParamModel([f.param_model, make_saturated(indata)]))
    with pytest.raises(ValueError, match="no param model"):
        f.init_fit_parms(CompositeParamModel([Mu(indata), make_saturated(indata)]))


def test_the_minimisation_methods_carry_the_scope():
    """A rebase that rewrites one of these must keep the decorator."""
    for name in (
        "_fit_leg",
        "_release_step",
        "_minimize",
        "contour_scan",
        "contour_scan2D",
    ):
        assert hasattr(getattr(fitter.Fitter, name), "__wrapped__"), name
    for name in ("fit", "minimize", "loss_val_grad_hess", "nll_scan", "significance"):
        assert not hasattr(getattr(fitter.Fitter, name), "__wrapped__"), name


# -------------------------------------------------------------- scope probes


@pytest.mark.parametrize(
    "method,extra",
    [
        ("trust-krylov", {}),
        ("trust-exact", {"diagnostics": True}),
        ("trust-krylov", {"precondition": True}),
        ("tf-trust-ncg", {}),
    ],
)
def test_inside_minimisation_approximate_outside_exact(
    monkeypatch, indata, method, extra
):
    toy = CurvatureToyModel(indata)
    f = make_fitter(
        indata,
        toy,
        minimizerMethod=method,
        minimizerParamModelCurvature="approximate",
        **extra,
    )
    names = ["loss_val_grad_hess", "loss_val_grad_hessp", "_reference_matrix"]
    probe = Probe(monkeypatch, f, toy, names)
    f.minimize()
    during = {n: list(v) for n, v in probe.calls.items()}
    assert toy.n_scopes >= 1 and not toy.approximating
    assert sum(len(v) for v in during.values()) > 0
    assert all(all(v) for v in during.values()), during
    if extra.get("precondition"):
        assert during["_reference_matrix"] == [True]
    # the post-fit evaluations are exact
    for v in probe.calls.values():
        v.clear()
    _, grad, hess = f.loss_val_grad_hess()
    edmval_cov(grad, hess)
    f.loss_val_grad_hessp(tf.constant(np.ones(len(f.parms))))
    assert probe.calls["loss_val_grad_hess"] == [False]
    assert probe.calls["loss_val_grad_hessp"] == [False]
    st = f.minimizer_status()
    assert st["param_model_curvature"] == "approximate"


def test_exact_mode_never_enters_the_scope(indata):
    toy = CurvatureToyModel(indata)
    f = make_fitter(indata, toy)
    f.minimize()
    assert toy.n_scopes == 0
    assert f.minimizer_status()["param_model_curvature"] == "exact"


def test_restart_rebuilds_in_scope(monkeypatch, indata):
    """A stall restart rebuilds the preconditioner inside the scope."""
    toy = CurvatureToyModel(indata)
    f = make_fitter(
        indata,
        toy,
        minimizerParamModelCurvature="approximate",
        precondition=True,
        earlyStopping=1,
        maxRestarts=2,
    )
    probe = Probe(monkeypatch, f, toy, ["_build_preconditioner"])
    f.minimize()
    calls = probe.calls["_build_preconditioner"]
    assert len(calls) >= 1 and all(calls), calls


def test_force_linear_step_in_scope(monkeypatch, indata):
    toy = CurvatureToyModel(indata)
    f = make_fitter(
        indata, toy, minimizerParamModelCurvature="approximate", forceLinear=True
    )
    assert f.is_linear
    probe = Probe(monkeypatch, f, toy, ["loss_val_grad_hess"])
    f.minimize()
    assert probe.calls["loss_val_grad_hess"] == [True]
    assert not toy.approximating


def test_contour_scan_in_scope(monkeypatch, indata):
    toy = CurvatureToyModel(indata)
    f = make_fitter(indata, toy, minimizerParamModelCurvature="approximate")
    f.minimize()
    nll = float(f.reduced_nll().numpy())
    _, grad, hess = f.loss_val_grad_hess()
    f.cov.assign(edmval_cov(grad, hess)[1])
    probe = Probe(monkeypatch, f, toy, ["loss_val_grad_hessp"])
    f.contour_scan("a", nll, hess_mode="hvp", signs=[1], maxiter=50)
    calls = probe.calls["loss_val_grad_hessp"]
    assert len(calls) > 0 and all(calls)
    assert not toy.approximating


def test_nll_scan_points_in_scope_record_exact(monkeypatch, indata):
    toy = CurvatureToyModel(indata)
    f = make_fitter(indata, toy, minimizerParamModelCurvature="approximate")
    f.minimize()
    _, grad, hess = f.loss_val_grad_hess()
    f.cov.assign(edmval_cov(grad, hess)[1])
    probe = Probe(monkeypatch, f, toy, ["loss_val_grad_hessp"])
    n0 = toy.n_scopes
    f.nll_scan("a", 1.0, 3)
    assert toy.n_scopes > n0 and not toy.approximating
    assert all(probe.calls["loss_val_grad_hessp"])


# --------------------------------------------------------- exact results


def test_results_are_exact(indata):
    """Same minimum as the exact fit; at the approximate fit's end point the
    post-fit Hessian, covariance, EDM and impacts equal those of an exact
    Fitter there, bitwise (same graph, same point)."""
    fa = make_fitter(indata, minimizerParamModelCurvature="approximate")
    fe = make_fitter(indata)
    fa.minimize()
    fe.minimize()
    # Same minimum: the two minimisers take different paths and each stops
    # within its own tolerance, so compare in units of the parameter
    # uncertainty (from the exact Hessian at the exact minimum) and by the
    # loss, not raw parameters to an absolute 1e-7 (environment dependent).
    ve, _, he = fe.loss_val_grad_hess()
    sigma = np.sqrt(np.diag(np.linalg.inv(he.numpy())))
    pulls = (fa.x.numpy() - fe.x.numpy()) / sigma
    assert np.max(np.abs(pulls)) < 1e-4, pulls
    assert abs(float(fa.loss_val_grad_hess()[0].numpy()) - float(ve.numpy())) < 1e-9

    ref = make_fitter(indata)
    ref.x.assign(fa.x)
    va, ga, ha = fa.loss_val_grad_hess()
    vr, gr, hr = ref.loss_val_grad_hess()
    assert va.numpy() == vr.numpy()
    np.testing.assert_array_equal(ga.numpy(), gr.numpy())
    np.testing.assert_array_equal(ha.numpy(), hr.numpy())
    ea, ca = edmval_cov(ga, ha)
    er, cr = edmval_cov(gr, hr)
    np.testing.assert_array_equal(np.asarray(ca), np.asarray(cr))
    assert float(ea) == float(er)
    fa.cov.assign(ca)
    ref.cov.assign(cr)
    ia = fa.impacts_parms(ha)
    ir = ref.impacts_parms(hr)
    for a, r in zip(ia, ir):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(r))


def _square_arrays(f):
    """The fitter's attributes holding an (npar, npar) array (a Hessian-sized
    matrix), by name, as numpy."""
    n = len(f.parms)
    out = {}
    for k, v in vars(f).items():
        if isinstance(v, (tf.Tensor, tf.Variable)):
            v = v.numpy()
        if isinstance(v, np.ndarray) and v.shape == (n, n):
            out[k] = np.array(v)
    return out


# Attributes a minimiser could leave behind for a post-fit to reuse. None
# exists on rabbit main today; a pending change caches the final dense
# minimiser Hessian for the post-fit covariance (_cached_fit_hess), and
# another drops its stage-1 Hessian (_final_hess_state) for this reason. A
# minimisation under approximate curvature must never populate such a cache:
# the post-fit would silently read an approximate Hessian. Add new names here.
MINIMISER_HESSIAN_CACHES = ("_cached_fit_hess", "_final_hess_state")


@pytest.mark.parametrize("method", ["trust-exact", "tf-trust-exact"])
def test_no_minimiser_hessian_survives_the_minimisation(indata, method):
    """No Hessian computed inside the scope is kept on the Fitter: no known
    cache is set, and no Hessian-sized matrix attribute is created or changed
    by an approximate minimisation (dense-Hessian minimiser, preconditioner,
    --diagnostics: every place a dense approximate Hessian is built)."""
    f = make_fitter(
        indata,
        minimizerMethod=method,
        minimizerParamModelCurvature="approximate",
        precondition=True,
        diagnostics=True,
    )
    before = _square_arrays(f)
    f.minimize()
    for name in MINIMISER_HESSIAN_CACHES:
        assert getattr(f, name, None) is None, name
    after = _square_arrays(f)
    touched = [
        k for k in after if k not in before or not np.array_equal(after[k], before[k])
    ]
    assert not touched, touched


# ------------------------------------------------------- end to end, rabbit_fit


def _rabbit_fit(fn, out, *extra):
    driver = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "bin",
        "rabbit_fit.py",
    )
    env = dict(os.environ)
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env["PYTHONPATH"] = root + os.pathsep + env.get("PYTHONPATH", "")
    subprocess.run(
        [
            sys.executable,
            driver,
            fn,
            "-o",
            str(out),
            "-t",
            "0",
            "--paramModel",
            TOY,
            "--noBinByBinStat",
            "--doImpacts",
            "--globalImpacts",
            "--saveHists",
            "--computeHistErrors",
            "--computeSaturatedProjectionTests",
            "-m",
            "Project",
            "ch0",
            *extra,
        ],
        check=True,
        env=env,
    )
    return os.path.join(str(out), "fitresults.hdf5")


def _arrays(path):
    """Every number of a fit result, by key path: histogram values and
    variances, arrays and scalars; the minimizer's own status excluded (it
    and its loss/time history differ by construction)."""
    import hist as _hist

    from rabbit import io_tools

    out = {}

    def walk(obj, key):
        if hasattr(obj, "get") and type(obj).__name__.startswith("H5"):
            obj = obj.get()
        # the minimizer's own record differs by construction (its path)
        if any(t in key for t in ("minimizer_status", "epoch_loss", "epoch_time")):
            return
        if isinstance(obj, dict) or hasattr(obj, "items"):
            for k, v in obj.items():
                walk(v, f"{key}/{k}")
        elif isinstance(obj, _hist.Hist):
            out[key + ":values"] = np.asarray(obj.values(flow=True), dtype=float)
            var = obj.variances(flow=True)
            if var is not None:
                out[key + ":variances"] = np.asarray(var, dtype=float)
        elif isinstance(obj, (np.ndarray, float, int, np.floating, np.integer)):
            a = np.asarray(obj)
            if a.dtype.kind in "fiu":
                out[key] = a.astype(float)

    walk(io_tools.get_fitresult(path), "")
    return out


def test_rabbit_fit_end_to_end(tmp_path, tensor_path):
    """The whole post-fit of an approximate run equals the exact run's:
    parameters, covariance, impacts, histogram values and errors, the
    saturated test (q, its sub-fit's parameters, edmval and covariance).
    Both minimisations converge to the same minimum, so the tolerance is the
    minimiser's, far below what a leaked approximate Hessian would change
    (the dropped term is percent-level here, see the contract test)."""
    pe = _rabbit_fit(tensor_path, tmp_path / "exact")
    pa = _rabbit_fit(
        tensor_path,
        tmp_path / "approx",
        "--minimizerParamModelCurvature",
        "approximate",
    )
    ae, aa = _arrays(pe), _arrays(pa)
    assert set(ae) == set(aa) and len(ae) > 10
    bad = []
    for k in ae:
        if ae[k].shape != aa[k].shape or not np.allclose(
            aa[k], ae[k], rtol=1e-6, atol=1e-9, equal_nan=True
        ):
            bad.append(k)
    assert not bad, [
        (
            (k, float(np.nanmax(np.abs(aa[k] - ae[k]))))
            if aa[k].shape == ae[k].shape
            else k
        )
        for k in bad
    ]
    assert any("saturated" in k for k in ae), sorted(ae)
    assert any("cov" in k for k in ae) and any("impacts" in k for k in ae), sorted(ae)

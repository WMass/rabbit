"""Tests for Gauss-Newton Hessian mode and optional two-stage --gnWarmStart."""

import tempfile

import numpy as np
import pytest
import tensorflow as tf

from rabbit import fitter, inputdata, parsing
from rabbit.param_models.helpers import load_model
from tests.test_sharded_direct_hessian import (
    _make_multichannel_abcd_tensor,
    _QuadraticParamRegularizer,
)
from tests.test_sparse_fit import make_options, make_test_tensor


def _build_abcd_fitter(tmpdir, symmetric=True, ndevices=1, **opt_kw):
    fname = _make_multichannel_abcd_tensor(tmpdir, symmetric=symmetric)
    indata = inputdata.FitInputData(fname, host_memory=ndevices > 1)
    pm = load_model("SmoothExtendedABCDIsoMT", indata, "order:1", "Fake", "ch_w")
    opts = make_options(nDevices=ndevices, **opt_kw)
    f = fitter.make_fitter(indata, pm, opts, do_blinding=False)
    f.set_nobs(indata.data_obs)
    nmodel = pm.nparams
    reg = _QuadraticParamRegularizer(
        indata.dtype,
        indices=[nmodel, nmodel + 2, nmodel + 5],
        weights=[2.5, 4.0, 1.5],
    )
    f.regularizers = [reg]
    f.arm_regularizers()
    return f


@pytest.mark.parametrize("symmetric", [True, False])
@pytest.mark.parametrize("ndevices", [1, 2])
def test_gauss_newton_matches_exact_at_zero_residual_and_is_psd_far_away(
    symmetric, ndevices
):
    """At zero residual (Asimov at current point) H_GN == H_exact; far from the
    minimum H_GN remains symmetric positive semidefinite even when H_exact is
    indefinite."""
    with tempfile.TemporaryDirectory() as tmpdir:
        f = _build_abcd_fitter(tmpdir, symmetric=symmetric, ndevices=ndevices)
        dh = f._get_direct_hessian()
        assert dh is not None

        # Set data equal to predicted expectation at current x so all residuals g_p == 0
        if ndevices == 1:
            nexp_asimov = f.expected_yield(full=False)
        else:
            with tf.device("/CPU:0"):
                nexp_asimov = f.expected_yield(full=False)
        f.set_nobs(nexp_asimov)
        if f.bbstat.enabled:
            f.bbstat.beta0_default_assign()
            f.bbstat.beta_default_assign()

        H_exact = dh.hessian(profile=True, gauss_newton=False).numpy()
        H_gn = dh.hessian(profile=True, gauss_newton=True).numpy()
        np.testing.assert_allclose(H_gn, H_exact, rtol=1e-10, atol=1e-10)

        # Far-off perturbation: H_GN must remain symmetric PSD
        rng = np.random.default_rng(42)
        f.set_nobs(f.indata.data_obs)
        f.x.assign(f.x.numpy() + 1.5 * rng.standard_normal(f.x.shape[0]))
        H_gn_far = dh.hessian(profile=True, gauss_newton=True).numpy()
        np.testing.assert_allclose(H_gn_far, H_gn_far.T, rtol=1e-12, atol=1e-12)
        min_eig = float(np.linalg.eigvalsh(H_gn_far).min())
        assert min_eig >= -1e-10, f"H_GN is not PSD: min eig = {min_eig}"


@pytest.mark.parametrize(
    "method,ndevices",
    [
        ("tf-trust-exact", 1),
        ("tf-trust-exact", 2),
        ("trust-exact", 1),
        ("trust-exact", 2),
        ("dogleg", 1),
    ],
)
def test_gn_warm_start_converges_to_exact_minimum_and_caches_exact_hessian(
    method, ndevices
):
    """Two-stage --gnWarmStart executes both GN and exact stages, converges to
    the same minimum as pure exact Newton, and caches only the Stage 2 exact
    Hessian for postfit reuse."""
    with tempfile.TemporaryDirectory() as tmpdir:
        # dogleg requires a positive-definite Hessian and can fail at indefinite
        # starts without --gnWarmStart; compare its GN-warm-started solution
        # against exact trust-exact reference.
        ref_method = "trust-exact" if method == "dogleg" else method
        f_ref = _build_abcd_fitter(
            tmpdir, symmetric=True, ndevices=ndevices, minimizerMethod=ref_method
        )
        f_gn = _build_abcd_fitter(
            tmpdir,
            symmetric=True,
            ndevices=ndevices,
            minimizerMethod=method,
            gnWarmStart=True,
            gnWarmStartGtol=1.0,
            gnWarmStartMaxiter=30,
        )

        # Start noticeably away from the minimum so Stage 1 does real work
        rng = np.random.default_rng(9)
        x0 = f_ref.x.numpy() + 0.4 * rng.standard_normal(f_ref.x.shape[0])
        f_ref.x.assign(x0)
        f_gn.x.assign(x0)

        # Track GN vs exact calls on f_gn
        dh = f_gn._get_direct_hessian()
        orig_hess = dh.hessian
        calls = {"gn": 0, "exact": 0}

        def _counting_hess(profile=True, gauss_newton=False):
            calls["gn" if gauss_newton else "exact"] += 1
            return orig_hess(profile=profile, gauss_newton=gauss_newton)

        dh.hessian = _counting_hess
        try:
            f_ref.minimize()
            f_gn.minimize()
        finally:
            dh.hessian = orig_hess

        assert calls["gn"] >= 1, "Stage 1 Gauss-Newton did not run"
        assert calls["exact"] >= 1, "Stage 2 exact Newton did not run"

        np.testing.assert_allclose(
            float(f_gn.loss_val()), float(f_ref.loss_val()), rtol=1e-9, atol=1e-9
        )
        np.testing.assert_allclose(
            f_gn.x.numpy(), f_ref.x.numpy(), rtol=1e-5, atol=1e-5
        )

        # Postfit Hessian (reused from Stage 2 cache for tf-trust-exact) must match exact
        _, g_post, H_post = f_gn.loss_val_grad_hess(profile=True)
        H_exact_fresh = dh.hessian(profile=True, gauss_newton=False)
        np.testing.assert_allclose(
            H_post.numpy(), H_exact_fresh.numpy(), rtol=1e-11, atol=1e-11
        )
        assert float(np.linalg.norm(g_post.numpy())) < 1e-6


def test_gn_warm_start_with_frozen_params_and_preconditioning():
    """--gnWarmStart works cleanly with --freezeParameters and --precondition."""
    with tempfile.TemporaryDirectory() as tmpdir:
        f_ref = _build_abcd_fitter(
            tmpdir,
            symmetric=True,
            ndevices=1,
            minimizerMethod="tf-trust-exact",
            precondition=True,
        )
        f_gn = _build_abcd_fitter(
            tmpdir,
            symmetric=True,
            ndevices=1,
            minimizerMethod="tf-trust-exact",
            precondition=True,
            gnWarmStart=True,
            gnWarmStartGtol=1.0,
            gnWarmStartMaxiter=30,
        )
        raw_last = f_ref.parms[-1]
        freeze_name = (
            raw_last.decode() if isinstance(raw_last, bytes) else str(raw_last)
        )
        f_ref.freeze_params([freeze_name])
        f_gn.freeze_params([freeze_name])
        assert len(f_ref.frozen_params) == 1
        assert len(f_gn.frozen_params) == 1

        rng = np.random.default_rng(13)
        x0 = f_ref.x.numpy() + 0.3 * rng.standard_normal(f_ref.x.shape[0])
        f_ref.x.assign(x0)
        f_gn.x.assign(x0)

        f_ref.minimize()
        f_gn.minimize()

        # Frozen coordinate stayed fixed and floating minimum matches
        assert np.isclose(f_gn.x.numpy()[-1], x0[-1], rtol=0.0, atol=1e-14)
        np.testing.assert_allclose(
            float(f_gn.loss_val()), float(f_ref.loss_val()), rtol=1e-9, atol=1e-9
        )
        np.testing.assert_allclose(
            f_gn.x.numpy(), f_ref.x.numpy(), rtol=1e-5, atol=1e-5
        )


def test_gn_warm_start_degrades_gracefully_when_unsupported(caplog):
    """Unsupported methods (e.g. trust-krylov) or models without direct Hessian
    warn once per fitter instance, skip Stage 1, and converge cleanly."""
    import logging

    with tempfile.TemporaryDirectory() as tmpdir:
        fname = make_test_tensor(tmpdir)
        indata = inputdata.FitInputData(fname)
        pm = load_model("Mu", indata)  # non-ABCD -> no direct Hessian

        for method, expected_substr in (
            ("trust-krylov", "dense-Hessian methods"),
            ("tf-trust-exact", "unavailable for this model"),
        ):
            opts = make_options(minimizerMethod=method, gnWarmStart=True)
            f = fitter.make_fitter(indata, pm, opts, do_blinding=False)
            f.set_nobs(indata.data_obs)
            caplog.clear()
            with caplog.at_level(logging.INFO):
                f.minimize()
                x1 = f.x.numpy().copy()
                # Second minimize() must not repeat the unsupported warning
                f.x.assign(x1 + 0.05)
                f.minimize()
                x2 = f.x.numpy().copy()
            warnings = [
                r.getMessage()
                for r in caplog.records
                if r.levelno == logging.WARNING and expected_substr in r.getMessage()
            ]
            assert len(warnings) == 1, warnings
            assert not any(
                "starting Gauss-Newton warm start" in r.getMessage()
                for r in caplog.records
            )
            assert float(np.linalg.norm(x2 - x1)) < 1e-4
            _, g = f.loss_val_grad()
            assert float(np.linalg.norm(g.numpy())) < 1e-3


def test_gn_warm_start_cli_parsing_and_validation():
    """CLI parser exposes --gnWarmStart options and Fitter validates ranges."""
    parser = parsing.common_parser()
    args = parser.parse_args(
        [
            "dummy.hdf5",
            "--gnWarmStart",
            "--gnWarmStartGtol",
            "0.25",
            "--gnWarmStartMaxiter",
            "80",
        ]
    )
    assert args.gnWarmStart is True
    assert args.gnWarmStartGtol == pytest.approx(0.25)
    assert args.gnWarmStartMaxiter == 80

    with tempfile.TemporaryDirectory() as tmpdir:
        fname = make_test_tensor(tmpdir)
        indata = inputdata.FitInputData(fname)
        pm = load_model("Mu", indata)
        for bad_gtol in (-1.0, float("nan"), float("inf")):
            with pytest.raises(ValueError, match="gnWarmStartGtol"):
                fitter.make_fitter(
                    indata,
                    pm,
                    make_options(gnWarmStartGtol=bad_gtol),
                    do_blinding=False,
                )
        with pytest.raises(ValueError, match="gnWarmStartMaxiter"):
            fitter.make_fitter(
                indata, pm, make_options(gnWarmStartMaxiter=0), do_blinding=False
            )


def test_gn_warm_start_unevaluable_start_raises_no_accepted_step_error():
    """An exception during Stage-1 start evaluation must fall through to Stage 2
    so minimize() raises NoAcceptedStepError (for scans / significance) rather
    than leaking a raw TF error."""
    from rabbit.callbacks import NoAcceptedStepError
    from rabbit.regularization.regularizer import Regularizer

    class _UpperBoundAssertReg(Regularizer):
        needs_observables = False

        def compute_nll_penalty(self, params, observables):
            with tf.control_dependencies(
                [tf.debugging.assert_less_equal(params[0], tf.cast(0.5, params.dtype))]
            ):
                return tf.cast(0.0, params.dtype)

        def compute_nll_penalty_hessian(self, params, n_out=None):
            n = int(params.shape[0]) if n_out is None else int(n_out)
            return tf.zeros((n, n), dtype=params.dtype)

    with tempfile.TemporaryDirectory() as tmpdir:
        fname = make_test_tensor(tmpdir)
        indata = inputdata.FitInputData(fname)
        pm = load_model("Ones", indata)

        for gn in (False, True):
            opts = make_options(
                minimizerMethod="trust-exact",
                jitCompile="off",
                gnWarmStart=gn,
                gnWarmStartGtol=0.1,
            )
            f = fitter.make_fitter(indata, pm, opts, do_blinding=False)
            f.regularizers = [_UpperBoundAssertReg(None, indata.dtype)]
            f.set_nobs(indata.data_obs)
            f.defaultassign()
            x_bad = f.x.numpy()
            x_bad[0] = 1.0
            f.x.assign(x_bad)
            with pytest.raises(NoAcceptedStepError):
                f.minimize()


def test_tau_change_invalidates_cached_fit_hess_and_sharded_noprofile_matches():
    """Changing tau must invalidate _cached_fit_hess, and sharded
    loss_val_grad_hess(profile=False) must return beta-fixed (val, grad, hess)
    matching single-device."""
    with tempfile.TemporaryDirectory() as tmpdir:
        f1 = _build_abcd_fitter(
            tmpdir, symmetric=True, ndevices=1, minimizerMethod="tf-trust-exact"
        )
        f2 = _build_abcd_fitter(
            tmpdir, symmetric=True, ndevices=2, minimizerMethod="tf-trust-exact"
        )
        f1.minimize()
        assert f1.__dict__.get("_cached_fit_hess") is not None

        # Change tau before postfit loss_val_grad_hess: cache must invalidate
        f1.tau.assign(f1.tau.numpy() + 0.5)
        v_after, g_after, H_after = f1.loss_val_grad_hess(profile=True)
        v_ref, g_ref, H_ref = f1._loss_val_grad_hess_jacobian(profile=True)
        np.testing.assert_allclose(float(v_after), float(v_ref), rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(
            g_after.numpy(), g_ref.numpy(), rtol=1e-11, atol=1e-11
        )
        np.testing.assert_allclose(
            H_after.numpy(), H_ref.numpy(), rtol=1e-10, atol=1e-10
        )

        # Sharded profile=False must return beta-fixed value, gradient, and Hessian
        x_pt = f1.x.numpy() + 0.2
        f1.x.assign(x_pt)
        f2.x.assign(x_pt)
        f2.tau.assign(f1.tau.numpy())
        v1_np, g1_np, H1_np = f1._loss_val_grad_hess_jacobian(profile=False)
        v2_np, g2_np, H2_np = f2.loss_val_grad_hess(profile=False)
        np.testing.assert_allclose(float(v2_np), float(v1_np), rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(g2_np.numpy(), g1_np.numpy(), rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(H2_np.numpy(), H1_np.numpy(), rtol=1e-10, atol=1e-10)


def test_gn_warm_start_with_kfold_debias(tmp_path):
    """Under k-fold de-biasing, gauss_newton=True returns a PSD full-sample GN
    matrix while Stage 1 descends the exact jackknife objective and Stage 2
    polishes to the same minimum as pure exact Newton."""
    import hist

    from rabbit import tensorwriter

    ax = hist.axis.Regular(6, 0.0, 6.0, name="x")
    ax_f = hist.axis.Integer(0, 2, name="mcfold", flow=False)
    rng = np.random.default_rng(31)
    sig_f = rng.uniform(50.0, 100.0, size=(6, 2))
    bkg_f = rng.uniform(20.0, 40.0, size=(6, 2))

    def _fh(arr):
        h = hist.Hist(ax, ax_f, storage=hist.storage.Weight())
        h.values()[...] = arr
        h.variances()[...] = arr * 0.25
        return h

    tw = tensorwriter.TensorWriter(sparse=False, systematic_type="log_normal")
    tw.add_channel([ax], "ch0")
    h_data = hist.Hist(ax, storage=hist.storage.Weight())
    h_data.values()[...] = (sig_f.sum(1) + bkg_f.sum(1)) * rng.uniform(
        0.92, 1.08, size=6
    )
    h_data.variances()[...] = h_data.values()
    tw.add_data(h_data, "ch0")
    tw.add_process(_fh(sig_f), "Sig", "ch0", signal=True, fold_axis="mcfold")
    tw.add_process(_fh(bkg_f), "Bkg", "ch0", fold_axis="mcfold")
    for k in range(2):
        s_up = sig_f * (1.12 if k == 0 else 1.06)
        s_dn = sig_f * (0.90 if k == 0 else 0.94)
        tw.add_systematic(
            [_fh(s_up), _fh(s_dn)],
            f"s{k}",
            "Sig" if k == 0 else "Bkg",
            "ch0",
            symmetrize=None,
            fold_axis="mcfold",
        )
    path = tmp_path / "kfold_gn.hdf5"
    tw.write(outfolder=str(path.parent), outfilename=path.name)

    def _mk(gn):
        indata = inputdata.FitInputData(str(path))
        pm = load_model("Ones", indata)
        opts = make_options(
            minimizerMethod="tf-trust-exact",
            mcStatDebias="kfold",
            gnWarmStart=gn,
            gnWarmStartGtol=0.5,
            gnWarmStartMaxiter=30,
        )
        f = fitter.make_fitter(indata, pm, opts, do_blinding=False)
        f.set_nobs(indata.data_obs)
        return f

    f_ref = _mk(False)
    f_gn = _mk(True)
    assert f_gn._fold_debias_active()

    x0 = f_ref.x.numpy() + np.array([0.8, -0.7])
    f_ref.x.assign(x0)
    f_gn.x.assign(x0)

    H_gn_kf = (
        f_gn._get_direct_hessian().hessian(profile=True, gauss_newton=True).numpy()
    )
    assert float(np.linalg.eigvalsh(H_gn_kf).min()) >= -1e-10

    f_ref.minimize()
    f_gn.minimize()
    np.testing.assert_allclose(
        float(f_gn.loss_val()), float(f_ref.loss_val()), rtol=1e-9, atol=1e-9
    )
    np.testing.assert_allclose(f_gn.x.numpy(), f_ref.x.numpy(), rtol=1e-5, atol=1e-5)

"""Tests for ShardedDirectHessianBuilder, shard-aware ABCD ParamModel,
on-device Preconditioner Hessian transforms, and blinded sharded startup.
"""

import os
import tempfile

import hist
import numpy as np
import pytest
import tensorflow as tf

from rabbit import fitter, inputdata
from rabbit import preconditioner as precond
from rabbit import tensorwriter
from rabbit.direct_hessian import ShardedDirectHessianBuilder, can_use_direct_hessian
from rabbit.param_models.helpers import load_model
from rabbit.regularization.regularizer import Regularizer
from tests.test_sparse_fit import make_options


class _QuadraticParamRegularizer(Regularizer):
    """Parameter-only regularizer implementing ``compute_nll_penalty_hessian``."""

    needs_observables = False

    def __init__(self, dtype, indices, weights):
        self.mapping = None
        self.dtype = dtype
        self._indices = np.asarray(indices, dtype=np.int32)
        self._weights = np.asarray(weights, dtype=np.float64)
        self._w_full_tf = None

    def set_expectations(self, initial_params, initial_observables, parms=None):
        n = len(parms) if parms is not None else int(initial_params.shape[0])
        w_full = np.zeros(n, dtype=np.float64)
        for idx, w in zip(self._indices, self._weights):
            w_full[idx] += w
        self._w_full_tf = tf.constant(w_full, dtype=self.dtype)

    def compute_nll_penalty(self, params, observables=None):
        return 0.5 * tf.reduce_sum(self._w_full_tf * tf.square(params))

    def compute_nll_penalty_hessian(self, params, n_out=None):
        n = int(params.shape[0]) if n_out is None else int(n_out)
        diag = np.zeros(n, dtype=np.float64)
        for idx, w in zip(self._indices, self._weights):
            if idx < n:
                diag[idx] += w
        return tf.linalg.diag(tf.constant(diag, dtype=self.dtype))


def _make_multichannel_abcd_tensor(tmpdir, symmetric=True):
    """Two-channel tensor (20-bin ch_z + 48-bin ch_w) so sharding exercises both
    non-overlapping shards (ch_z only) and shards splitting ch_w."""
    rng = np.random.default_rng(123)
    ax_z = hist.axis.Regular(
        20, 0.0, 20.0, name="zbin", underflow=False, overflow=False
    )
    ax_eta = hist.axis.Regular(
        2, -1.0, 1.0, name="eta", underflow=False, overflow=False
    )
    ax_pt = hist.axis.Regular(4, 26.0, 50.0, name="pt", underflow=False, overflow=False)
    ax_iso = hist.axis.Regular(
        2, 0.0, 2.0, name="relIso", underflow=False, overflow=False
    )
    ax_mt = hist.axis.Regular(3, 0.0, 60.0, name="mt", underflow=False, overflow=False)

    writer = tensorwriter.TensorWriter(
        sparse=False,
        systematic_type="log_normal",
    )

    def _mk_z(vals):
        h = hist.Hist(ax_z, storage=hist.storage.Weight())
        h.values()[...] = vals
        h.variances()[...] = vals
        return h

    def _mk_w(vals):
        h = hist.Hist(ax_eta, ax_pt, ax_iso, ax_mt, storage=hist.storage.Weight())
        h.values()[...] = vals
        h.variances()[...] = vals
        return h

    z_sig = rng.uniform(50.0, 120.0, size=(20,))
    z_bkg = rng.uniform(5.0, 15.0, size=(20,))
    w_sig = rng.uniform(40.0, 90.0, size=(2, 4, 2, 3))
    w_fake = rng.uniform(10.0, 30.0, size=(2, 4, 2, 3))
    w_bkg = rng.uniform(5.0, 12.0, size=(2, 4, 2, 3))

    writer.add_channel([ax_z], "ch_z")
    writer.add_channel([ax_eta, ax_pt, ax_iso, ax_mt], "ch_w")
    writer.add_data(_mk_z(z_sig + z_bkg + rng.normal(0.0, 2.0, size=(20,))), "ch_z")
    writer.add_data(
        _mk_w(w_sig + w_fake + w_bkg + rng.normal(0.0, 1.5, size=(2, 4, 2, 3))),
        "ch_w",
    )

    writer.add_process(_mk_z(z_sig), "Zmumu", "ch_z", signal=False)
    writer.add_process(_mk_z(z_bkg), "Top", "ch_z", signal=False)
    writer.add_process(_mk_z(np.zeros_like(z_sig)), "Fake", "ch_z", signal=False)

    writer.add_process(_mk_w(w_sig), "Zmumu", "ch_w", signal=False)
    writer.add_process(_mk_w(w_bkg), "Top", "ch_w", signal=False)
    writer.add_process(_mk_w(w_fake), "Fake", "ch_w", signal=False)

    for i in range(6):
        sname = f"eff_c{i}"
        sz_up = _mk_z(z_sig * (1.0 + 0.02 * rng.standard_normal(20)))
        sw_up = _mk_w(w_sig * (1.0 + 0.02 * rng.standard_normal((2, 4, 2, 3))))
        if symmetric:
            writer.add_systematic(
                sz_up,
                sname,
                "Zmumu",
                "ch_z",
                mirror=True,
                symmetrize="average",
                constrained=False,
            )
            writer.add_systematic(
                sw_up,
                sname,
                "Zmumu",
                "ch_w",
                mirror=True,
                symmetrize="average",
                constrained=False,
            )
        else:
            sz_dn = _mk_z(z_sig * (1.0 - 0.018 * rng.standard_normal(20)))
            sw_dn = _mk_w(w_sig * (1.0 - 0.018 * rng.standard_normal((2, 4, 2, 3))))
            writer.add_systematic(
                [sz_up, sz_dn],
                sname,
                "Zmumu",
                "ch_z",
                mirror=False,
                symmetrize=None,
                constrained=False,
            )
            writer.add_systematic(
                [sw_up, sw_dn],
                sname,
                "Zmumu",
                "ch_w",
                mirror=False,
                symmetrize=None,
                constrained=False,
            )

    for i in range(4):
        sname = f"syst_{i}"
        sz_up = _mk_z(z_bkg * (1.0 + 0.03 * rng.standard_normal(20)))
        sw_up = _mk_w(w_bkg * (1.0 + 0.03 * rng.standard_normal((2, 4, 2, 3))))
        if symmetric:
            writer.add_systematic(
                sz_up,
                sname,
                "Top",
                "ch_z",
                mirror=True,
                symmetrize="average",
                constrained=True,
            )
            writer.add_systematic(
                sw_up,
                sname,
                "Top",
                "ch_w",
                mirror=True,
                symmetrize="average",
                constrained=True,
            )
        else:
            sz_dn = _mk_z(z_bkg * (1.0 - 0.025 * rng.standard_normal(20)))
            sw_dn = _mk_w(w_bkg * (1.0 - 0.025 * rng.standard_normal((2, 4, 2, 3))))
            writer.add_systematic(
                [sz_up, sz_dn],
                sname,
                "Top",
                "ch_z",
                mirror=False,
                symmetrize=None,
                constrained=True,
            )
            writer.add_systematic(
                [sw_up, sw_dn],
                sname,
                "Top",
                "ch_w",
                mirror=False,
                symmetrize=None,
                constrained=True,
            )

    writer.write(outfolder=tmpdir, outfilename="multich_abcd")
    return f"{tmpdir}/multich_abcd.hdf5"


@pytest.mark.parametrize("ndevices", [2, 3, 4])
@pytest.mark.parametrize("symmetric", [True, False])
def test_sharded_direct_hessian_with_abcd_and_regularizer(ndevices, symmetric):
    """ShardedDirectHessianBuilder matches single-device autodiff Hessian across
    non-overlapping shards, split ABCD channels, and parameter-only regularizers."""
    with tempfile.TemporaryDirectory() as tmpdir:
        fname = _make_multichannel_abcd_tensor(tmpdir, symmetric=symmetric)

        def _build(nd):
            indata = inputdata.FitInputData(fname, host_memory=nd > 1)
            pm = load_model(
                "SmoothExtendedABCDIsoMT", indata, "order:1", "Fake", "ch_w"
            )
            opts = make_options(nDevices=nd)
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

        f1 = _build(1)
        fn = _build(ndevices)
        assert can_use_direct_hessian(fn)
        assert isinstance(fn._get_direct_hessian(), ShardedDirectHessianBuilder)
        if ndevices >= 4:
            assert any(s.param_model._is_identity_nonfull for s in fn.shards)

        rng = np.random.default_rng(7)
        xval = f1.x.numpy() + 0.25 * rng.standard_normal(f1.x.shape[0])
        f1.x.assign(xval)
        fn.x.assign(xval)

        _, g1_ref, H1_ref = f1._loss_val_grad_hess_jacobian(profile=True)
        _, g1_dir, H1_dir = f1.loss_val_grad_hess(profile=True)
        _, gn_dir, Hn_dir = fn.loss_val_grad_hess(profile=True)

        np.testing.assert_allclose(
            g1_dir.numpy(), g1_ref.numpy(), rtol=1e-11, atol=1e-11
        )
        np.testing.assert_allclose(
            gn_dir.numpy(), g1_ref.numpy(), rtol=1e-11, atol=1e-11
        )
        np.testing.assert_allclose(
            H1_dir.numpy(), H1_ref.numpy(), rtol=1e-10, atol=1e-10
        )
        np.testing.assert_allclose(
            Hn_dir.numpy(), H1_ref.numpy(), rtol=1e-10, atol=1e-10
        )

        v1_nobbb, g1_nobbb, H1_nobbb = f1._loss_val_grad_hess_jacobian(profile=False)
        vn_nobbb, gn_nobbb, Hn_nobbb = fn.loss_val_grad_hess(profile=False)
        np.testing.assert_allclose(
            float(vn_nobbb), float(v1_nobbb), rtol=1e-11, atol=1e-11
        )
        np.testing.assert_allclose(
            gn_nobbb.numpy(), g1_nobbb.numpy(), rtol=1e-11, atol=1e-11
        )
        np.testing.assert_allclose(
            Hn_nobbb.numpy(), H1_nobbb.numpy(), rtol=1e-10, atol=1e-10
        )

        nstat = fn.param_model.nparams + fn.indata.nsystnoconstraint
        H_stat = fn._get_direct_hessian().hessian_stat_block(nstat, profile=False)
        np.testing.assert_allclose(
            H_stat.numpy(), H1_nobbb.numpy()[:nstat, :nstat], rtol=1e-10, atol=1e-10
        )

        if ndevices == 2:
            # Verify single-device direct Fisher also includes parameter-only regularizers
            F_dir = f1.fisher_curvature(H1_dir).numpy()
            shift = f1._scalar_hessian("gn_shift_reg", lambda: f1._gn_shift(True))
            F_ref = (H1_ref + tf.cast(shift, H1_ref.dtype)).numpy()
            np.testing.assert_allclose(F_dir, F_ref, rtol=1e-10, atol=1e-10)

            # Verify sharded impacts_parms with BBB enabled matches single-device
            imp1 = f1.impacts_parms(H1_ref)
            impn = fn.impacts_parms(Hn_dir)
            for a1, an in zip(imp1, impn):
                if a1 is not None:
                    np.testing.assert_allclose(
                        np.asarray(an), np.asarray(a1), rtol=1e-9, atol=1e-9
                    )


def test_sharded_blinded_start_uses_sharded_loss_val():
    """Blinding arming check routes through loss_val() instead of unsharded _compute_loss()."""
    with tempfile.TemporaryDirectory() as tmpdir:
        fname = _make_multichannel_abcd_tensor(tmpdir, symmetric=True)
        indata = inputdata.FitInputData(fname, host_memory=True)
        pm = load_model("SmoothExtendedABCDIsoMT", indata, "order:1", "Fake", "ch_w")
        fn = fitter.make_fitter(indata, pm, make_options(nDevices=2), do_blinding=True)
        fn.set_nobs(indata.data_obs)

        def _forbid_unsharded(*args, **kwargs):
            raise AssertionError("unsharded _compute_loss must not be called")

        fn._compute_loss = _forbid_unsharded
        fn.set_blinding_offsets(True)


def test_preconditioner_tf_hess_transforms_match_numpy():
    """On-device tf_hess_transforms matches numpy grad_to_internal / hess_to_internal."""
    rng = np.random.default_rng(5)
    n = 30
    A = rng.standard_normal((n, n))
    H0 = A.T @ A + np.eye(n)
    H0[5, 5] = -3.0
    theta_ref = rng.standard_normal(n)
    blocks = [
        ("diag0", np.array([0])),
        ("blk1", np.array([2, 3, 5, 8, 9])),
        ("blk2", np.array([12, 13, 14])),
        ("diag1", np.array([20])),
    ]
    for transform in ("ridge", "spectral"):
        pc = precond.Preconditioner.from_hessian(
            H0, theta_ref, blocks, transform=transform
        )
        tf_gh = pc.tf_hess_transforms()
        assert tf_gh is not None

        g = rng.standard_normal(n)
        B = rng.standard_normal((n, n))
        H = 0.5 * (B + B.T)

        g_ref = pc.grad_to_internal(g)
        H_ref = pc.hess_to_internal(H)
        g_tf, H_tf = tf_gh(tf.constant(g), tf.constant(H))
        np.testing.assert_allclose(g_tf.numpy(), g_ref, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(H_tf.numpy(), H_ref, rtol=1e-12, atol=1e-12)


def test_sharded_tf_trust_exact_reuses_cached_fit_hess():
    """Postfit loss_val_grad_hess consumes and clears _cached_fit_hess after tf-trust-exact."""
    with tempfile.TemporaryDirectory() as tmpdir:
        fname = _make_multichannel_abcd_tensor(tmpdir, symmetric=True)
        indata = inputdata.FitInputData(fname, host_memory=True)
        pm = load_model("SmoothExtendedABCDIsoMT", indata, "order:1", "Fake", "ch_w")
        opts = make_options(nDevices=2, minimizerMethod="tf-trust-exact")
        fn = fitter.make_fitter(indata, pm, opts, do_blinding=False)
        fn.set_nobs(indata.data_obs)
        fn.minimize()

        assert fn.__dict__.get("_cached_fit_hess") is not None
        dh = fn._get_direct_hessian()
        orig_hess = dh.hessian

        def _forbid_recompute(*args, **kwargs):
            raise AssertionError("cached final Hessian should be reused")

        dh.hessian = _forbid_recompute
        try:
            v_c, g_c, H_c = fn.loss_val_grad_hess(profile=True)
        finally:
            dh.hessian = orig_hess

        assert fn.__dict__.get("_cached_fit_hess") is None
        v_r, g_r, H_r = fn.loss_val_grad_hess(profile=True)
        np.testing.assert_allclose(float(v_c), float(v_r), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(g_c.numpy(), g_r.numpy(), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(H_c.numpy(), H_r.numpy(), rtol=1e-12, atol=1e-12)


def test_regularizer_direct_hessian_signature_gate():
    """Regularizer Hessian admission requires an n_out parameter (or **kwargs)."""
    from rabbit.direct_hessian import _regularizer_supports_direct_hessian

    class _NoNOutReg(Regularizer):
        needs_observables = False

        def compute_nll_penalty_hessian(self, params):
            return tf.zeros((int(params.shape[0]), int(params.shape[0])))

    class _KwargsReg(Regularizer):
        needs_observables = False

        def compute_nll_penalty_hessian(self, params, **kwargs):
            return tf.zeros((int(params.shape[0]), int(params.shape[0])))

    class _PositionalOnlyNOutReg(Regularizer):
        needs_observables = False

        def compute_nll_penalty_hessian(self, params, n_out=None, /):
            return tf.zeros((int(params.shape[0]), int(params.shape[0])))

    assert not _regularizer_supports_direct_hessian(_NoNOutReg(None, tf.float64))
    assert not _regularizer_supports_direct_hessian(
        _PositionalOnlyNOutReg(None, tf.float64)
    )
    assert _regularizer_supports_direct_hessian(_KwargsReg(None, tf.float64))
    assert _regularizer_supports_direct_hessian(
        _QuadraticParamRegularizer(tf.float64, [0], [1.0])
    )


def test_column_span_preserves_fold_only_cancellation_curvature():
    """A systematic whose fold variations cancel in the full template must not
    be dropped by proc_col_span during k-fold Hessian contractions."""
    with tempfile.TemporaryDirectory() as tmpdir:
        ax = hist.axis.Integer(0, 2, name="bin")
        ax_f = hist.axis.Integer(0, 2, name="mcfold", flow=False)
        tw = tensorwriter.TensorWriter(sparse=False, systematic_type="log_normal")
        tw.add_channel([ax], "ch0")

        def _fh(arr):
            h = hist.Hist(ax, ax_f, storage=hist.storage.Weight())
            h.values()[...] = arr
            h.variances()[...] = arr * 0.1
            return h

        base = np.array([[50.0, 50.0], [50.0, 50.0]])
        tw.add_data(np.array([190.0, 180.0]), "ch0")
        tw.add_process(_fh(base), "ProcA", "ch0", fold_axis="mcfold")
        tw.add_process(_fh(base), "ProcB", "ch0", fold_axis="mcfold")

        # 65 ordinary systematics on ProcA + 34 on ProcB so ProcA takes the
        # proc_col_span path (65 > max(64, 100 // 4) and span <= 0.85 * 100), plus 1
        # fold-only cancelling systematic z at the very end of the syst axis.
        for i in range(65):
            tw.add_norm_systematic(f"a_s{i}", "ProcA", "ch0", 1.01)
        for i in range(34):
            tw.add_norm_systematic(f"b_s{i}", "ProcB", "ch0", 1.01)

        # z moves fold yields 50/50 -> 60/40 (sum stays 100/100 in full template)
        h_up = _fh(np.array([[60.0, 40.0], [60.0, 40.0]]))
        h_dn = _fh(np.array([[40.0, 60.0], [40.0, 60.0]]))
        tw.add_systematic(
            [h_up, h_dn], "z", "ProcA", "ch0", symmetrize="average", fold_axis="mcfold"
        )
        fname = os.path.join(tmpdir, "fold_cancel.hdf5")
        tw.write(outfolder=tmpdir, outfilename="fold_cancel.hdf5")

        indata = inputdata.FitInputData(fname)
        pm = load_model("Ones", indata)
        opts = make_options(
            mcStatDebias="kfold",
            noBinByBinStat=True,
            hvpBatch=64,
        )
        f = fitter.Fitter(indata, pm, opts, do_blinding=False)
        f.set_nobs(indata.data_obs)
        f.defaultassign()

        dh = f._get_direct_hessian()
        assert dh is not None
        assert dh.proc_col_span[0] is not None
        assert dh.proc_has_fold_diff[0]
        H_dir = dh.hessian(profile=True).numpy()
        H_ref = f.hessian_from_hvps(batch=64, profile=True)
        np.testing.assert_allclose(H_dir, H_ref, rtol=1e-11, atol=1e-11)


def test_sharded_defaultassign_resets_shard_beta_for_profile_false():
    """defaultassign() must sync fitter-level bbstat beta/beta0 to shards so
    sharded loss_val_grad_hess(profile=False) matches single-device after reset."""
    with tempfile.TemporaryDirectory() as tmpdir:
        fname = _make_multichannel_abcd_tensor(tmpdir, symmetric=True)
        indata1 = inputdata.FitInputData(fname, host_memory=False)
        indata2 = inputdata.FitInputData(fname, host_memory=True)
        pm1 = load_model("SmoothExtendedABCDIsoMT", indata1, "order:1", "Fake", "ch_w")
        pm2 = load_model("SmoothExtendedABCDIsoMT", indata2, "order:1", "Fake", "ch_w")

        f1 = fitter.make_fitter(
            indata1,
            pm1,
            make_options(nDevices=1, binByBinStatType="gamma"),
            do_blinding=False,
        )
        f2 = fitter.make_fitter(
            indata2,
            pm2,
            make_options(nDevices=2, binByBinStatType="gamma"),
            do_blinding=False,
        )
        f1.set_nobs(indata1.data_obs)
        f2.set_nobs(indata2.data_obs)

        # Move x away from nominal and profile beta on both fitters
        rng = np.random.default_rng(13)
        x_pert = f1.x.numpy() + rng.normal(0.0, 0.15, size=f1.x.shape)
        f1.x.assign(x_pert)
        f2.x.assign(x_pert)
        f1._profile_beta()
        f2._profile_beta()

        # Reset both via defaultassign(); shard beta must also be reset
        f1.defaultassign()
        f2.defaultassign()
        v1, g1, H1 = f1.loss_val_grad_hess(profile=False)
        v2, g2, H2 = f2.loss_val_grad_hess(profile=False)
        np.testing.assert_allclose(float(v2), float(v1), rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(g2.numpy(), g1.numpy(), rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(H2.numpy(), H1.numpy(), rtol=1e-11, atol=1e-11)


def test_sharded_empty_shard_and_refused_meat_fisher():
    """--nDevices > nbins (empty shard) computes exact Hessians, and sharded
    hess_meat()/fisher_curvature_full() raise NotImplementedError rather than AttributeError.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        ax = hist.axis.Integer(0, 2, name="bin")
        tw = tensorwriter.TensorWriter(sparse=False)
        tw.add_channel([ax], "ch0")
        tw.add_data(np.array([50.0, 60.0]), "ch0")
        tw.add_process(np.array([45.0, 55.0]), "Sig", "ch0")
        tw.add_norm_systematic("sig_norm", "Sig", "ch0", 1.05)
        fname = os.path.join(tmpdir, "twobin.hdf5")
        tw.write(outfolder=tmpdir, outfilename="twobin.hdf5")

        indata1 = inputdata.FitInputData(fname, host_memory=False)
        indata3 = inputdata.FitInputData(fname, host_memory=True)
        f1 = fitter.make_fitter(
            indata1,
            load_model("Ones", indata1),
            make_options(nDevices=1),
            do_blinding=False,
        )
        f3 = fitter.make_fitter(
            indata3,
            load_model("Ones", indata3),
            make_options(nDevices=3),
            do_blinding=False,
        )
        f1.set_nobs(indata1.data_obs)
        f3.set_nobs(indata3.data_obs)
        assert any(s.indata.nbins == 0 for s in f3.shards)

        v1, g1, H1 = f1.loss_val_grad_hess(profile=True)
        v3, g3, H3 = f3.loss_val_grad_hess(profile=True)
        np.testing.assert_allclose(float(v3), float(v1), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(g3.numpy(), g1.numpy(), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(H3.numpy(), H1.numpy(), rtol=1e-12, atol=1e-12)

        with pytest.raises(NotImplementedError):
            f3.hess_meat()
        with pytest.raises(NotImplementedError):
            f3.fisher_curvature_full(H3)


def test_tf_hess_transforms_handles_overlapping_expression_blocks():
    """Duplicate --preconditionParams entries under --preconditionBlocks expressions
    produce overlapping blocks; tf_hess_transforms must match numpy sequentially."""
    rng = np.random.default_rng(77)
    n = 6
    A = rng.standard_normal((n, n))
    H0 = A.T @ A + np.eye(n)
    theta_ref = rng.standard_normal(n)
    blocks = [
        ("sig_norm_0", np.array([0])),
        ("sig_norm_1", np.array([0])),
        ("blk_overlap", np.array([0, 2, 3])),
    ]
    pc = precond.Preconditioner.from_hessian(H0, theta_ref, blocks, transform="ridge")
    tf_gh = pc.tf_hess_transforms()
    assert tf_gh is not None
    g = rng.standard_normal(n)
    B = rng.standard_normal((n, n))
    H = 0.5 * (B + B.T)
    g_tf, H_tf = tf_gh(tf.constant(g), tf.constant(H))
    assert g_tf.shape == (n,)
    assert H_tf.shape == (n, n)
    np.testing.assert_allclose(
        g_tf.numpy(), pc.grad_to_internal(g), rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        H_tf.numpy(), pc.hess_to_internal(H), rtol=1e-12, atol=1e-12
    )

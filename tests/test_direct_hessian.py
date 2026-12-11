"""Unit tests for rabbit.direct_hessian (analytical Hessian, Fisher, meat,
k=2 split_meat) and tf-trust-exact final Hessian caching."""

import hist
import numpy as np
import pytest

from rabbit import fitter as rfitter
from rabbit import inputdata, tensorwriter
from rabbit.param_models import helpers as pmh


def _rel_fro(A, B):
    A = np.asarray(A, dtype=np.float64)
    B = np.asarray(B, dtype=np.float64)
    return float(np.linalg.norm(A - B) / max(1e-30, np.linalg.norm(B)))


def _make_abcd_tensor(tmp_path, extended=False, kfold=False, normal_syst=False):
    ax_pt = hist.axis.Regular(4, 26, 46, name="pt")
    ax_iso = hist.axis.Variable([0, 0.15, np.inf], name="relIso")
    ax_mt = hist.axis.Variable(
        [0, 20, 40, np.inf] if extended else [0, 40, np.inf], name="mt"
    )
    rng = np.random.default_rng(321)
    shape = (4, 2, 3 if extended else 2)

    tw = tensorwriter.TensorWriter(
        sparse=False, systematic_type="normal" if normal_syst else "log_normal"
    )
    tw.add_channel([ax_pt, ax_iso, ax_mt], "ch0")

    if kfold:
        ax_f = hist.axis.Integer(0, 2, name="mcfold", flow=False)
        sig_f = rng.uniform(40.0, 120.0, size=(2,) + shape)
        bkg_f = rng.uniform(10.0, 30.0, size=(2,) + shape)
        fake_v = rng.uniform(15.0, 45.0, size=shape)

        def _fh(arr, var_scale=0.15):
            # TensorWriter expects channel axes first and fold_axis last.
            arr_t = np.moveaxis(arr, 0, -1)
            h = hist.Hist(ax_pt, ax_iso, ax_mt, ax_f, storage=hist.storage.Weight())
            h.values()[...] = arr_t
            h.variances()[...] = arr_t * var_scale
            return h

        h_sig = _fh(sig_f, 0.25)
        h_bkg = _fh(bkg_f, 0.20)
        h_fake = hist.Hist(ax_pt, ax_iso, ax_mt, storage=hist.storage.Weight())
        h_fake.values()[...] = fake_v
        h_fake.variances()[...] = 0.0  # triggers proc_zero_var_mask

        h_data = hist.Hist(ax_pt, ax_iso, ax_mt, storage=hist.storage.Weight())
        h_data.values()[...] = sig_f.sum(0) + bkg_f.sum(0) + fake_v
        h_data.variances()[...] = h_data.values()
        tw.add_data(h_data, "ch0")
        tw.add_process(h_sig, "Sig", "ch0", signal=True, fold_axis="mcfold")
        tw.add_process(h_bkg, "Bkg", "ch0", fold_axis="mcfold")
        tw.add_process(h_fake, "Fake", "ch0")
        tw.add_norm_systematic("sig_norm", "Sig", "ch0", 1.05)

        # Split-logk systematic (fold-dependent variation)
        h_up = _fh(sig_f * rng.uniform(1.02, 1.08, size=(2,) + shape), 0.25)
        h_dn = _fh(sig_f * rng.uniform(0.93, 0.98, size=(2,) + shape), 0.25)
        tw.add_systematic(
            [h_up, h_dn], "sig_shape", "Sig", "ch0", symmetrize=None, fold_axis="mcfold"
        )
        # Shared systematic on Bkg
        hb_up = _fh(bkg_f * 1.06, 0.20)
        hb_dn = _fh(bkg_f * 0.95, 0.20)
        tw.add_systematic(
            [hb_up, hb_dn], "bkg_shape", "Bkg", "ch0", symmetrize="average"
        )
    else:

        def _h3(scale, var_scale=0.2):
            h = hist.Hist(ax_pt, ax_iso, ax_mt, storage=hist.storage.Weight())
            v = rng.uniform(0.5, 2.0, size=shape) * scale
            h.values()[...] = v
            h.variances()[...] = v * var_scale
            return h

        h_sig = _h3(100.0, 0.2)
        h_fake = _h3(40.0, 0.0)
        h_data = hist.Hist(ax_pt, ax_iso, ax_mt, storage=hist.storage.Weight())
        h_data.values()[...] = h_sig.values() + h_fake.values()
        h_data.variances()[...] = h_data.values()
        tw.add_data(h_data, "ch0")
        tw.add_process(h_sig, "Sig", "ch0", signal=True)
        tw.add_process(h_fake, "Fake", "ch0")
        tw.add_norm_systematic("sig_norm", "Sig", "ch0", 1.05)
        h_up = h_sig.copy()
        h_up.values()[...] *= 1.04
        h_dn = h_sig.copy()
        h_dn.values()[...] *= 0.97
        tw.add_systematic([h_up, h_dn], "sig_asym", "Sig", "ch0", symmetrize=None)

    path = tmp_path / f"dh_{int(extended)}_{int(kfold)}_{int(normal_syst)}.hdf5"
    tw.write(outfolder=str(path.parent), outfilename=path.name)
    return path


@pytest.mark.parametrize(
    "extended,model_spec",
    [
        (False, ["ABCDIsoMT", "yieldCorrection:0", "Fake", "ch0"]),
        (False, ["SmoothABCDIsoMT", "order:2", "yieldCorrection:1", "Fake", "ch0"]),
        (True, ["ExtendedABCDIsoMT", "yieldCorrection:0", "Fake", "ch0"]),
        (
            True,
            ["SmoothExtendedABCDIsoMT", "order:2", "yieldCorrection:1", "Fake", "ch0"],
        ),
    ],
)
@pytest.mark.parametrize("normal_syst", [False, True])
def test_direct_hessian_matches_autodiff_abcd_models(
    tmp_path, extended, model_spec, normal_syst
):
    from tests.test_sparse_fit import make_options

    path = _make_abcd_tensor(tmp_path, extended=extended, normal_syst=normal_syst)
    indata = inputdata.FitInputData(str(path), None)
    pm = pmh.load_models([model_spec], indata)
    opts = make_options(binByBinStatType="gamma", hvpBatch=64)
    f = rfitter.Fitter(indata, pm, opts, do_blinding=False)
    f.set_nobs(indata.data_obs, variances=indata.data_var)
    f.defaultassign()

    rng = np.random.default_rng(7)
    f.x.assign(f.x.numpy() + rng.normal(0.0, 0.06, size=f.x.shape))
    f._profile_beta()

    dh = f._get_direct_hessian()
    assert dh is not None

    H_dir = dh.hessian(profile=True)
    H_ref = f.hessian_from_hvps(batch=64, profile=True)
    assert _rel_fro(H_dir, H_ref) < 1e-11

    nstat = pm.nparams + indata.nsystnoconstraint
    Hs_dir = dh.hessian_stat_block(nstat, profile=False)
    Hs_ref = f.hessian_from_hvps(block=np.arange(nstat), batch=64, profile=False)[
        :nstat, :nstat
    ]
    assert _rel_fro(Hs_dir, Hs_ref) < 1e-11

    F_dir = dh.fisher(debiased=True)
    F_ref = np.asarray(H_ref) + np.asarray(
        f._scalar_hessian("gn_ref", lambda: f._gn_shift(True))
    )
    assert _rel_fro(F_dir, F_ref) < 1e-11


@pytest.mark.parametrize(
    "bound_form,chisq,freeze_one",
    [
        ("taper", False, False),
        ("tanh", False, True),
        ("taper", True, False),
        ("tanh", True, True),
    ],
)
def test_direct_hessian_kfold_all_matrices_match_autodiff(
    tmp_path, bound_form, chisq, freeze_one
):
    from tests.test_sparse_fit import make_options

    path = _make_abcd_tensor(tmp_path, extended=True, kfold=True)
    indata = inputdata.FitInputData(str(path), None)
    pm = pmh.load_models(
        [["SmoothExtendedABCDIsoMT", "order:1", "Fake", "ch0"]], indata
    )
    opts = make_options(
        binByBinStatType="gamma",
        binByBinStatMode="lite",
        mcStatDebias="kfold",
        mcStatFoldBound=0.5,
        mcStatFoldBoundForm=bound_form,
        chisqFit=chisq,
        hvpBatch=64,
        freezeParameters=["sig_norm"] if freeze_one else [],
    )
    f = rfitter.Fitter(indata, pm, opts, do_blinding=False)
    f.set_nobs(indata.data_obs, variances=indata.data_var)
    f.defaultassign()

    rng = np.random.default_rng(11)
    x_pert = f.x.numpy() + rng.normal(0.0, 0.05, size=f.x.shape)
    if freeze_one:
        x_pert[f.frozen_params_mask.numpy()] = f.x.numpy()[f.frozen_params_mask.numpy()]
    f.x.assign(x_pert)
    f._profile_beta()

    dh = f._get_direct_hessian()
    assert dh is not None
    assert dh.can_handle_split_meat()

    H_dir = dh.hessian(profile=True)
    H_ref = f.hessian_from_hvps(batch=64, profile=True)
    assert _rel_fro(H_dir, H_ref) < 1e-11

    nstat = pm.nparams + indata.nsystnoconstraint
    Hs_dir = dh.hessian_stat_block(nstat, profile=False)
    Hs_ref = f.hessian_from_hvps(block=np.arange(nstat), batch=64, profile=False)[
        :nstat, :nstat
    ]
    assert _rel_fro(Hs_dir, Hs_ref) < 1e-11

    Hm_dir = dh.hessian_meat()
    Hm_ref = f._scalar_hessian("meat_ref", f._compute_nll_meat)
    assert _rel_fro(Hm_dir, Hm_ref) < 1e-11

    Ft_dir = dh.fisher(debiased=True)
    Ft_ref = np.asarray(H_ref) + np.asarray(
        f._scalar_hessian("gn_t_ref", lambda: f._gn_shift(True))
    )
    assert _rel_fro(Ft_dir, Ft_ref) < 1e-11

    Ff_dir = dh.fisher(debiased=False)
    Ff_ref = np.asarray(Hm_ref) + np.asarray(
        f._scalar_hessian("gn_f_ref", lambda: f._gn_shift(False))
    )
    assert _rel_fro(Ff_dir, Ff_ref) < 1e-11

    Bs_dir = dh.split_meat()
    fn = f._mcstat_split_meat_fn()
    Bs_ref = f._hessian_from_hvp_batches(fn, np.arange(int(f.x.shape[0])), 64)
    Bs_ref = 0.5 * (Bs_ref + Bs_ref.T)
    assert _rel_fro(Bs_dir, Bs_ref) < 1e-10


def test_tf_trust_exact_caches_and_invalidates_final_hessian(tmp_path):
    from tests.test_sparse_fit import make_options

    path = _make_abcd_tensor(tmp_path, extended=False, kfold=False)
    indata = inputdata.FitInputData(str(path), None)
    pm = pmh.load_models([["Ones"]], indata)
    opts = make_options(
        binByBinStatType="gamma",
        minimizerMethod="tf-trust-exact",
        earlyStopping=20,
    )
    f = rfitter.Fitter(indata, pm, opts, do_blinding=False)
    f.set_nobs(indata.data_obs, variances=indata.data_var)
    f.defaultassign()
    f.minimize()

    assert f.__dict__.get("_cached_fit_hess") is not None
    assert "_final_hess_state" not in f.minimizer_result

    # Consuming the cache must match a fresh evaluation
    val_c, grad_c, hess_c = f.loss_val_grad_hess(profile=True)
    assert f.__dict__.get("_cached_fit_hess") is None
    val_f, grad_f, hess_f = f.loss_val_grad_hess(profile=True)
    np.testing.assert_allclose(float(val_c), float(val_f), rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(np.asarray(grad_c), np.asarray(grad_f), atol=1e-13)
    assert _rel_fro(hess_c, hess_f) < 1e-13

    # Moving x must invalidate a cached entry
    f.minimize()
    assert f.__dict__.get("_cached_fit_hess") is not None
    x_new = f.x.numpy() + 0.1
    f.x.assign(x_new)
    _, _, hess_moved = f.loss_val_grad_hess(profile=True)
    assert f.__dict__.get("_cached_fit_hess") is None
    dh = f._get_direct_hessian()
    assert _rel_fro(hess_moved, dh.hessian(profile=True)) < 1e-14

    # Changing regularization strength tau or re-arming regularizers invalidates cache
    f.minimize()
    tag_before = f._hess_cache_tag(profile=True)
    f.tau.assign(f.tau.numpy() + 0.5)
    assert f._hess_cache_tag(profile=True) != tag_before
    f.arm_regularizers()
    assert f.__dict__.get("_cached_fit_hess") is None

    # Blinding toggle must invalidate _cached_fit_hess and change _hess_cache_tag
    f_bl = rfitter.Fitter(indata, pm, opts, do_blinding=True)
    f_bl.set_nobs(indata.data_obs, variances=indata.data_var)
    f_bl.defaultassign()
    f_bl.blinding.values_theta = np.full_like(f_bl.blinding.values_theta, 0.25)
    f_bl.set_blinding_offsets(True)
    f_bl.minimize()
    assert f_bl.__dict__.get("_cached_fit_hess") is not None
    tag_bl = f_bl._hess_cache_tag(profile=True)
    f_bl.set_blinding_offsets(False)
    assert f_bl.__dict__.get("_cached_fit_hess") is None
    assert f_bl._hess_cache_tag(profile=True) != tag_bl

    # Changing varnobs on a chisq fit must invalidate a cached entry
    opts_chi2 = make_options(
        chisqFit=True,
        binByBinStatType="gamma",
        minimizerMethod="tf-trust-exact",
        earlyStopping=20,
    )
    f_chi2 = rfitter.Fitter(indata, pm, opts_chi2, do_blinding=False)
    f_chi2.set_nobs(indata.data_obs, variances=indata.data_var)
    f_chi2.defaultassign()
    f_chi2.minimize()
    assert f_chi2.__dict__.get("_cached_fit_hess") is not None
    f_chi2.set_nobs(indata.data_obs, variances=f_chi2.varnobs.numpy() * 2.0)
    _, _, hess_v2 = f_chi2.loss_val_grad_hess(profile=True)
    assert f_chi2.__dict__.get("_cached_fit_hess") is None
    assert _rel_fro(hess_v2, f_chi2._get_direct_hessian().hessian(profile=True)) < 1e-14

    # Frozen parameter must not leave _final_hess_state on minimizer_result
    opts_frz = make_options(
        binByBinStatType="gamma",
        minimizerMethod="tf-trust-exact",
        freezeParameters=["sig_norm"],
        earlyStopping=20,
    )
    f_frz = rfitter.Fitter(indata, pm, opts_frz, do_blinding=False)
    f_frz.set_nobs(indata.data_obs, variances=indata.data_var)
    f_frz.defaultassign()
    f_frz.minimize()
    assert "_final_hess_state" not in f_frz.minimizer_result


def test_direct_fisher_kfold_shared_normal_systematics(tmp_path):
    """Non-split k-fold Poisson Fisher with additive (normal) systematics must
    scale shared fold shifts by 1/k in _yields_bp as well as _jacobians."""
    from tests.test_sparse_fit import make_options

    ax = hist.axis.Regular(4, 0.0, 4.0, name="x")
    ax_f = hist.axis.Integer(0, 2, name="mcfold", flow=False)
    rng = np.random.default_rng(77)
    sig_f = rng.uniform(40.0, 80.0, size=(4, 2))
    bkg_f = rng.uniform(15.0, 30.0, size=(4, 2))

    def _fh(arr):
        h = hist.Hist(ax, ax_f, storage=hist.storage.Weight())
        h.values()[...] = arr
        h.variances()[...] = arr * 0.2
        return h

    tw = tensorwriter.TensorWriter(sparse=False, systematic_type="normal")
    tw.add_channel([ax], "ch0")
    h_data = hist.Hist(ax, storage=hist.storage.Weight())
    h_data.values()[...] = sig_f.sum(1) + bkg_f.sum(1)
    h_data.variances()[...] = h_data.values()
    tw.add_data(h_data, "ch0")
    tw.add_process(_fh(sig_f), "Sig", "ch0", signal=True, fold_axis="mcfold")
    tw.add_process(_fh(bkg_f), "Bkg", "ch0", fold_axis="mcfold")
    # Shared (non-split) additive systematic -> logk_folds is None, add_s = 1/k
    h_sig_full = hist.Hist(ax, storage=hist.storage.Weight())
    h_sig_full.values()[...] = sig_f.sum(1)
    h_sig_full.variances()[...] = sig_f.sum(1) * 0.2
    h_up = h_sig_full.copy()
    h_up.values()[...] *= 1.2
    h_dn = h_sig_full.copy()
    h_dn.values()[...] *= 0.85
    tw.add_systematic([h_up, h_dn], "sig_add", "Sig", "ch0", symmetrize=None)
    path = tmp_path / "kfold_shared_normal.hdf5"
    tw.write(outfolder=str(path.parent), outfilename=path.name)

    indata = inputdata.FitInputData(str(path), None)
    pm = pmh.load_models([["Ones"]], indata)
    opts = make_options(
        mcStatDebias="kfold",
        binByBinStatType="gamma",
        hvpBatch=64,
    )
    f = rfitter.Fitter(indata, pm, opts, do_blinding=False)
    f.set_nobs(indata.data_obs, variances=indata.data_var)
    f.defaultassign()
    # Non-zero theta so the additive shift materially changes n_sum and D
    f.x.assign(f.x.numpy() + 0.4)
    f._profile_beta()

    dh = f._get_direct_hessian()
    assert dh is not None
    assert f.logk_folds is None

    H_ref = f.hessian_from_hvps(batch=64, profile=True)
    Ft_dir = dh.fisher(debiased=True)
    Ft_ref = np.asarray(H_ref) + np.asarray(
        f._scalar_hessian("gn_t_ref", lambda: f._gn_shift(True))
    )
    assert _rel_fro(Ft_dir, Ft_ref) < 1e-12

    Hm_ref = f._scalar_hessian("meat_ref", f._compute_nll_meat)
    Ff_dir = dh.fisher(debiased=False)
    Ff_ref = np.asarray(Hm_ref) + np.asarray(
        f._scalar_hessian("gn_f_ref", lambda: f._gn_shift(False))
    )
    assert _rel_fro(Ff_dir, Ff_ref) < 1e-12


def test_direct_hessian_invalidation_on_init_fit_parms_and_opt_out(tmp_path):
    """Swapping ParamModel via init_fit_parms clears cached direct Hessian state,
    and --noDirectHessian disables the analytical path cleanly."""
    from tests.test_sparse_fit import make_options

    path = _make_abcd_tensor(tmp_path, extended=True, kfold=False)
    indata = inputdata.FitInputData(str(path), None)
    pm_ones = pmh.load_models([["Ones"]], indata)
    pm_abcd = pmh.load_models(
        [["SmoothExtendedABCDIsoMT", "order:2", "yieldCorrection:1", "Fake", "ch0"]],
        indata,
    )

    opts = make_options(
        binByBinStatType="gamma",
        minimizerMethod="tf-trust-exact",
        earlyStopping=20,
    )
    f = rfitter.Fitter(indata, pm_ones, opts, do_blinding=False)
    f.set_nobs(indata.data_obs, variances=indata.data_var)
    f.defaultassign()
    f.minimize()
    assert f.__dict__.get("_direct_hessian") is not None
    assert f.__dict__.get("_cached_fit_hess") is not None
    n_ones = int(f.x.shape[0])

    # Swap ParamModel in place via init_fit_parms: both caches must be cleared
    f.init_fit_parms(pm_abcd)
    assert f.__dict__.get("_direct_hessian") is None
    assert f.__dict__.get("_cached_fit_hess") is None
    f.defaultassign()
    n_abcd = int(f.x.shape[0])
    assert n_abcd > n_ones
    _, _, H_dir = f.loss_val_grad_hess(profile=True)
    assert H_dir.shape == (n_abcd, n_abcd)
    H_ref = f.hessian_from_hvps(batch=64, profile=True)
    assert _rel_fro(H_dir, H_ref) < 1e-12

    # Opt-out flag disables the direct builder
    opts_off = make_options(
        binByBinStatType="gamma",
        noDirectHessian=True,
        hvpBatch=64,
    )
    f_off = rfitter.Fitter(indata, pm_abcd, opts_off, do_blinding=False)
    f_off.set_nobs(indata.data_obs, variances=indata.data_var)
    f_off.defaultassign()
    assert f_off._get_direct_hessian() is None
    _, _, H_off = f_off.loss_val_grad_hess(profile=True)
    assert _rel_fro(H_off, H_dir) < 1e-12


def test_mcstat_warm_start_gtol_floor_and_restore(tmp_path, monkeypatch):
    """Stage-1 ordinary-likelihood warm start floors gtol at 1e-3 and restores it."""
    from tests.test_sparse_fit import make_options

    path = _make_abcd_tensor(tmp_path, extended=False, kfold=True)
    indata = inputdata.FitInputData(str(path), None)
    pm = pmh.load_models([["Ones"]], indata)

    for user_gtol, expected_stage1 in [(None, 1e-3), (1e-6, 1e-3), (1e-2, 1e-2)]:
        opts = make_options(
            mcStatDebias="kfold",
            binByBinStatType="gamma",
            minimizerMethod="tf-trust-exact",
            minimizerGtol=user_gtol,
        )
        f = rfitter.Fitter(indata, pm, opts, do_blinding=False)
        f.set_nobs(indata.data_obs, variances=indata.data_var)
        f.defaultassign()

        seen = []

        def fake_minimize(warm_start=False):
            seen.append((f._mcstat_debias_suspended, f.minimizer_gtol))
            return None

        monkeypatch.setattr(f, "_minimize", fake_minimize)
        f.minimize(mcstat_warm_start=True)
        assert seen == [(True, expected_stage1), (False, user_gtol)]
        assert f.minimizer_gtol == user_gtol

    # Verify restoration even if Stage 1 raises
    opts_err = make_options(
        mcStatDebias="kfold",
        binByBinStatType="gamma",
        minimizerMethod="tf-trust-exact",
        minimizerGtol=1e-6,
    )
    f_err = rfitter.Fitter(indata, pm, opts_err, do_blinding=False)
    f_err.set_nobs(indata.data_obs, variances=indata.data_var)
    f_err.defaultassign()

    def boom(warm_start=False):
        raise RuntimeError("stage1 failure")

    monkeypatch.setattr(f_err, "_minimize", boom)
    with pytest.raises(RuntimeError, match="stage1 failure"):
        f_err.minimize(mcstat_warm_start=True)
    assert f_err.minimizer_gtol == 1e-6
    assert not f_err._mcstat_debias_suspended

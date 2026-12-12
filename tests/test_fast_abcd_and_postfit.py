"""Unit tests for scatter-free ABCD ParamModels, scatter-free preconditioner
TF transforms, stat-block impacts_parms, and fast global_impacts_parms."""

import hist
import numpy as np
import pytest
import tensorflow as tf

from rabbit import fitter as rfitter
from rabbit import inputdata, preconditioner, tensorwriter
from rabbit.param_models import helpers as pmh


def _make_abcd_tensor(tmp_path, extended=False, add_masked=False):
    ax_pt = hist.axis.Regular(4, 26, 46, name="pt")
    ax_iso = hist.axis.Variable([0, 0.15, np.inf], name="relIso")
    ax_mt = hist.axis.Variable(
        [0, 20, 40, np.inf] if extended else [0, 40, np.inf], name="mt"
    )
    rng = np.random.default_rng(123)

    def _h3(scale):
        h = hist.Hist(ax_pt, ax_iso, ax_mt, storage=hist.storage.Weight())
        v = rng.uniform(0.5, 2.0, size=(4, 2, 3 if extended else 2)) * scale
        h.values()[...] = v
        h.variances()[...] = v * 0.2
        return h

    tw = tensorwriter.TensorWriter(sparse=False)
    tw.add_channel([ax_pt, ax_iso, ax_mt], "ch0")
    h_sig = _h3(100.0)
    h_fake = _h3(40.0)
    h_data = hist.Hist(ax_pt, ax_iso, ax_mt, storage=hist.storage.Weight())
    h_data.values()[...] = h_sig.values() + h_fake.values()
    h_data.variances()[...] = h_data.values()
    tw.add_data(h_data, "ch0")
    tw.add_process(h_sig, "Sig", "ch0", signal=True)
    tw.add_process(h_fake, "Fake", "ch0")
    tw.add_norm_systematic("sig_norm", "Sig", "ch0", 1.05, groups=["grpA"])
    tw.add_norm_systematic("fake_norm", "Fake", "ch0", 1.03, groups=["grpB"])
    h_up = h_sig.copy()
    h_up.values()[...] *= 1.04
    h_dn = h_sig.copy()
    h_dn.values()[...] *= 0.97
    tw.add_systematic(
        [h_up, h_dn], "sig_asym", "Sig", "ch0", symmetrize=None, groups=["grpA"]
    )
    if add_masked:
        ax_m = hist.axis.Regular(3, 0, 3, name="mbin")
        tw.add_channel([ax_m], "ch_masked", masked=True)
        hm = hist.Hist(ax_m, storage=hist.storage.Weight())
        hm.values()[...] = [10.0, 20.0, 30.0]
        hm.variances()[...] = [1.0, 2.0, 3.0]
        tw.add_process(hm, "Sig", "ch_masked", signal=True)
        tw.add_process(hm, "Fake", "ch_masked")

    path = tmp_path / f"abcd_{int(extended)}_{int(add_masked)}.hdf5"
    tw.write(outfolder=str(path.parent), outfilename=path.name)
    return path


def _reference_scatter_rnorm(pm, region_vals, full):
    """Reference scatter-based assembly of the ABCD process column."""
    nbins = pm.indata.nbinsfull if full else pm.indata.nbins
    nproc = pm.indata.nproc
    dtype = pm.indata.dtype
    col = np.ones(nbins, dtype=dtype.as_numpy_dtype)
    for reg, vals in region_vals.items():
        if not full and not pm._active_nonfull[reg]:
            continue
        arr = np.asarray(vals)
        for (b, _), v in zip(pm._idx[reg], arr):
            if b < nbins:
                col[b] = v
    mat = np.ones((nbins, nproc), dtype=dtype.as_numpy_dtype)
    mat[:, pm._proc_idx] = col
    return mat


@pytest.mark.parametrize(
    "extended,model_spec",
    [
        (False, ["ABCDIsoMT", "yieldCorrection:0", "Fake", "ch0"]),
        (False, ["ABCDIsoMT", "yieldCorrection:1", "Fake", "ch0"]),
        (False, ["SmoothABCDIsoMT", "order:2", "yieldCorrection:0", "Fake", "ch0"]),
        (False, ["SmoothABCDIsoMT", "order:2", "yieldCorrection:1", "Fake", "ch0"]),
        (True, ["ExtendedABCDIsoMT", "yieldCorrection:0", "Fake", "ch0"]),
        (True, ["ExtendedABCDIsoMT", "yieldCorrection:1", "Fake", "ch0"]),
        (
            True,
            ["SmoothExtendedABCDIsoMT", "order:2", "yieldCorrection:0", "Fake", "ch0"],
        ),
        (
            True,
            ["SmoothExtendedABCDIsoMT", "order:2", "yieldCorrection:1", "Fake", "ch0"],
        ),
    ],
)
@pytest.mark.parametrize("add_masked", [False, True])
def test_abcd_scatter_free_compute_and_graph(
    tmp_path, extended, model_spec, add_masked
):
    path = _make_abcd_tensor(tmp_path, extended=extended, add_masked=add_masked)
    indata = inputdata.FitInputData(str(path), None)
    pm = pmh.load_models([model_spec], indata)

    rng = np.random.default_rng(17)
    params_np = np.asarray(pm.xparamdefault, dtype=np.float64) + rng.normal(
        0.0, 0.05, size=pm.nparams
    )
    params = tf.constant(params_np, dtype=indata.dtype)

    for full in (False, True):
        fn = tf.function(lambda p: pm.compute(p, full=full))
        cf = fn.get_concrete_function(params)
        op_types = {op.type for op in cf.graph.get_operations()}
        assert "TensorScatterUpdate" not in op_types
        assert "ScatterNd" not in op_types

        got = np.asarray(fn(params))
        # Cross-check against region values assembled by explicit index scatter
        is_smooth = hasattr(pm, "basis")
        if extended:
            n_free = 5
            reg_names = ["A", "B", "C", "Ax", "Bx"]
        else:
            n_free = 3
            reg_names = ["A", "B", "C"]
        if is_smooth:
            nc = pm.order + 1
            pr = params_np.reshape(n_free, pm.n_outer, nc)
            basis = np.asarray(pm.basis)
            vals_list = [np.exp(pr[i] @ basis).reshape(-1) for i in range(n_free)]
        else:
            vals_list = [
                np.square(params_np.reshape(n_free, pm.n_bins)[i])
                for i in range(n_free)
            ]
        reg_vals = dict(zip(reg_names, vals_list))
        if extended:
            d = (
                reg_vals["C"]
                * reg_vals["Ax"]
                * reg_vals["B"] ** 2
                / (reg_vals["Bx"] * reg_vals["A"] ** 2)
            )
        else:
            d = reg_vals["A"] * reg_vals["C"] / reg_vals["B"]
        if pm.yield_correction:
            d = d * np.asarray(pm.mc_factor_D)
        reg_vals["D"] = d
        ref = _reference_scatter_rnorm(pm, reg_vals, full=full)
        np.testing.assert_allclose(got, ref, rtol=1e-13, atol=1e-13)


def test_preconditioner_tf_transforms_scatter_free_matches_numpy():
    rng = np.random.default_rng(99)
    n = 15
    theta_ref = rng.normal(size=n)

    # Build a block-diagonal SPD reference matrix covering 1x1 blocks,
    # multi-element blocks, and untouched indices.
    H = np.eye(n)
    b1 = np.array([1, 4, 7])
    M1 = rng.normal(size=(3, 3))
    H[np.ix_(b1, b1)] = M1.T @ M1 + 2.0 * np.eye(3)
    b2 = np.array([2, 10])
    M2 = rng.normal(size=(2, 2))
    H[np.ix_(b2, b2)] = M2.T @ M2 + 3.0 * np.eye(2)
    # 1x1 blocks at indices 0, 5, 14; untouched indices 3, 6, 8, 9, 11, 12, 13
    H[0, 0] = 9.0
    H[5, 5] = 4.0
    H[14, 14] = 16.0

    blocks = [np.array([0]), b1, np.array([5]), b2, np.array([14])]
    pc = preconditioner.Preconditioner.from_hessian(H, theta_ref, blocks)
    apply_T, apply_TT = pc.tf_transforms()

    fn_T = tf.function(apply_T)
    fn_TT = tf.function(apply_TT)
    v_np = rng.normal(size=n)
    v_tf = tf.constant(v_np, dtype=tf.float64)

    for fn in (fn_T, fn_TT):
        op_types = {
            op.type for op in fn.get_concrete_function(v_tf).graph.get_operations()
        }
        assert "TensorScatterUpdate" not in op_types

    np.testing.assert_allclose(
        np.asarray(fn_T(v_tf)), pc._apply_T(v_np), rtol=1e-14, atol=1e-14
    )
    np.testing.assert_allclose(
        np.asarray(fn_TT(v_tf)), pc._apply_TT(v_np), rtol=1e-14, atol=1e-14
    )


def test_preconditioner_tf_transforms_overlapping_blocks_matches_numpy():
    rng = np.random.default_rng(123)
    n = 12
    theta_ref = rng.normal(size=n)

    M = rng.normal(size=(n, n))
    H = M.T @ M + 2.0 * np.eye(n)
    # Overlapping blocks as produced by --preconditionBlocks expressions when
    # two --preconditionParams entries match shared parameters.
    blocks = [
        ("expr1", np.array([1, 3, 5])),
        ("expr2", np.array([3, 5, 8])),
        ("expr3", np.array([1])),
    ]
    pc = preconditioner.Preconditioner.from_hessian(H, theta_ref, blocks)
    assert len(pc.blocks) == 3

    v_np = rng.normal(size=n)
    v_tf = tf.constant(v_np, dtype=tf.float64)

    # Check both cached-L^-1 and triangular-solve (linv=None) paths.
    for clear_linv in (False, True):
        if clear_linv:
            pc_case = preconditioner.Preconditioner(
                theta_ref=pc.theta_ref,
                blocks=[
                    preconditioner.Block(
                        b.idx, b.chol, b.cond_before, b.cond_after, b.label
                    )
                    for b in pc.blocks
                ],
            )
            for b in pc_case.blocks:
                b.linv = None
        else:
            pc_case = pc

        apply_T, apply_TT = pc_case.tf_transforms()
        fn_T = tf.function(apply_T)
        fn_TT = tf.function(apply_TT)

        got_T = np.asarray(fn_T(v_tf))
        got_TT = np.asarray(fn_TT(v_tf))
        assert got_T.shape == (n,)
        assert got_TT.shape == (n,)
        np.testing.assert_allclose(
            got_T, pc_case._apply_T(v_np), rtol=1e-14, atol=1e-14
        )
        np.testing.assert_allclose(
            got_TT, pc_case._apply_TT(v_np), rtol=1e-14, atol=1e-14
        )


def test_stat_block_impacts_and_fast_global_impacts_match_reference(tmp_path):
    from tests.test_sparse_fit import make_options

    path = _make_abcd_tensor(tmp_path, extended=False, add_masked=False)
    indata = inputdata.FitInputData(str(path), None)
    pm = pmh.load_models([["ABCDIsoMT", "Fake", "ch0"]], indata)

    opts_hvp = make_options(hvpBatch=8, binByBinStatType="gamma")
    opts_jac = make_options(hvpBatch=-1, binByBinStatType="gamma")
    f_hvp = rfitter.Fitter(
        indata, pm, opts_hvp, globalImpactsFromJVP=True, do_blinding=False
    )
    f_jac = rfitter.Fitter(
        indata, pm, opts_jac, globalImpactsFromJVP=False, do_blinding=False
    )

    rng = np.random.default_rng(23)
    x0 = f_hvp.x.numpy() + rng.normal(0.0, 0.03, size=f_hvp.x.shape)
    for f in (f_hvp, f_jac):
        f.set_nobs(indata.data_obs, variances=indata.data_var)
        f.defaultassign()
        f.x.assign(x0)
        f._profile_beta()

    _, grad, hess = f_jac.loss_val_grad_hess()
    _, cov = f_jac.edmval_cov(grad, hess)
    f_hvp.cov.assign(cov)
    f_jac.cov.assign(cov)

    imp_hvp, imp_grp_hvp = f_hvp.impacts_parms(hess, cov=cov)
    imp_jac, imp_grp_jac = f_jac.impacts_parms(hess, cov=cov)
    np.testing.assert_allclose(
        np.asarray(imp_hvp), np.asarray(imp_jac), rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        np.asarray(imp_grp_hvp), np.asarray(imp_grp_jac), rtol=1e-12, atol=1e-12
    )

    gimp_hvp, gimp_grp_hvp = f_hvp.global_impacts_parms(cov=cov)
    gimp_jac, gimp_grp_jac = f_jac.global_impacts_parms(cov=cov)
    np.testing.assert_allclose(
        np.asarray(gimp_hvp), np.asarray(gimp_jac), rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        np.asarray(gimp_grp_hvp), np.asarray(gimp_grp_jac), rtol=1e-12, atol=1e-12
    )

    # Pin vectorized _grouped_columns directly against explicit numpy sqrt(sum)
    from rabbit.impacts import global_impacts

    rng_g = np.random.default_rng(7)
    raw_sq = rng_g.uniform(0.1, 2.0, size=(4, 6))
    groups = [[0, 2, 5], [1, 3], [0, 4]]
    got_g = np.asarray(global_impacts._grouped_columns(tf.constant(raw_sq), groups))
    ref_g = np.stack([np.sqrt(raw_sq[:, g].sum(axis=1)) for g in groups], axis=1)
    np.testing.assert_allclose(got_g, ref_g, rtol=1e-14, atol=1e-14)


def test_cov_twohalf_sandwich_frozen_params_does_not_reuse_stale_cov(tmp_path):
    from tests.test_sparse_fit import make_options

    ax = hist.axis.Regular(4, 0.0, 4.0, name="x")
    ax_f = hist.axis.Integer(0, 2, name="mcfold", flow=False)
    rng = np.random.default_rng(55)
    sig_f = rng.uniform(40.0, 80.0, size=(4, 2))
    bkg_f = rng.uniform(10.0, 20.0, size=(4, 2))

    def _fh(arr):
        h = hist.Hist(ax, ax_f, storage=hist.storage.Weight())
        h.values()[...] = arr
        h.variances()[...] = arr * 0.2
        return h

    tw = tensorwriter.TensorWriter(sparse=False)
    tw.add_channel([ax], "ch0")
    h_data = hist.Hist(ax, storage=hist.storage.Weight())
    h_data.values()[...] = sig_f.sum(1) + bkg_f.sum(1)
    h_data.variances()[...] = h_data.values()
    tw.add_data(h_data, "ch0")
    tw.add_process(_fh(sig_f), "Sig", "ch0", signal=True, fold_axis="mcfold")
    tw.add_process(_fh(bkg_f), "Bkg", "ch0", fold_axis="mcfold")
    tw.add_norm_systematic("sig_norm", "Sig", "ch0", 1.05)
    tw.add_norm_systematic("bkg_norm", "Bkg", "ch0", 1.08)
    path = tmp_path / "frozen_sandwich.hdf5"
    tw.write(outfolder=str(path.parent), outfilename=path.name)

    indata = inputdata.FitInputData(str(path), None)
    pm = pmh.load_models([["Mu"]], indata)
    opts = make_options(
        mcStatDebias="kfold",
        binByBinStatType="gamma",
        freezeParameters=["bkg_norm"],
    )
    f = rfitter.Fitter(indata, pm, opts, do_blinding=False)
    f.set_nobs(indata.data_obs, variances=indata.data_var)
    f.defaultassign()

    # Poison f.cov with non-zero off-diagonal entries to mimic a previously
    # assigned full covariance before calling edmval_cov with a frozen param.
    npar = int(f.x.shape[0])
    f.cov.assign(tf.constant(np.full((npar, npar), 7.0), dtype=indata.dtype))
    _, grad, bread = f.loss_val_grad_hess()
    _, cov_curv = f.edmval_cov(grad, bread)
    # Give the frozen diagonal a non-zero curvature so inv(bread_reg) exists
    # while cov_curv still differs from inv(bread_reg) via stale frozen entries.
    bread_np = np.asarray(bread).copy()
    for idx in np.where(f.frozen_params_mask.numpy())[0]:
        bread_np[idx, idx] = 1.0
    bread_reg = tf.constant(bread_np, dtype=indata.dtype)

    # With a frozen parameter, mcstat_reported_cov must NOT pass stale cov_curv
    # as Ainv; it must match cov_twohalf_sandwich(bread_reg, Ainv=None).
    rep = np.asarray(f.mcstat_reported_cov(bread_reg, cov_curv, covMode="observed"))
    ref = np.asarray(f.cov_twohalf_sandwich(bread_reg, covMode="observed", Ainv=None))
    np.testing.assert_allclose(rep, ref, rtol=1e-13, atol=1e-13)


def test_global_impacts_eager_guard_and_toggle(tmp_path):
    from tests.test_sparse_fit import make_options, make_test_tensor

    dense_dir = tmp_path / "dense"
    sparse_dir = tmp_path / "sparse"
    dense_dir.mkdir()
    sparse_dir.mkdir()
    dense_path = make_test_tensor(dense_dir, sparse=False)
    sparse_path = make_test_tensor(sparse_dir, sparse=True)

    ind_dense = inputdata.FitInputData(str(dense_path), None)
    ind_sparse = inputdata.FitInputData(str(sparse_path), None)
    pm_dense = pmh.load_models([["Mu"]], ind_dense)
    pm_sparse = pmh.load_models([["Mu"]], ind_sparse)

    # Dense single-target JVP -> auto selects eager
    f_auto = rfitter.Fitter(
        ind_dense,
        pm_dense,
        make_options(binByBinStatType="gamma", globalImpactsEager="auto"),
        globalImpactsFromJVP=True,
    )
    assert f_auto._use_eager_global_impacts() is True
    assert f_auto._use_eager_global_impacts(eager=False) is False
    assert f_auto._use_eager_global_impacts(eager=True) is True

    # Dense JVP=False -> auto selects graph (avoid Python bin loop in jacobian)
    f_nojvp = rfitter.Fitter(
        ind_dense,
        pm_dense,
        make_options(binByBinStatType="gamma", globalImpactsEager="auto"),
        globalImpactsFromJVP=False,
    )
    assert f_nojvp._use_eager_global_impacts() is False

    # Dense multi-target (npoi + nnoi > 1) with bbstat -> auto selects graph
    ind_multi = inputdata.FitInputData(str(dense_path), None)
    ind_multi.noiidxs = np.array([0], dtype=np.int32)
    f_multi = rfitter.Fitter(
        ind_multi,
        pmh.load_models([["Mu"]], ind_multi),
        make_options(binByBinStatType="gamma", globalImpactsEager="auto"),
        globalImpactsFromJVP=True,
    )
    assert f_multi._use_eager_global_impacts() is False

    # Dense without bin-by-bin stat -> auto selects eager even for multi-target
    f_nobb = rfitter.Fitter(
        ind_multi,
        pmh.load_models([["Mu"]], ind_multi),
        make_options(noBinByBinStat=True, globalImpactsEager="auto"),
        globalImpactsFromJVP=False,
    )
    assert f_nobb._use_eager_global_impacts() is True

    # Explicit "on" / "off" options override auto on dense models
    f_off = rfitter.Fitter(
        ind_dense,
        pm_dense,
        make_options(binByBinStatType="gamma", globalImpactsEager="off"),
        globalImpactsFromJVP=True,
    )
    assert f_off._use_eager_global_impacts() is False
    f_on = rfitter.Fitter(
        ind_dense,
        pm_dense,
        make_options(binByBinStatType="gamma", globalImpactsEager="on"),
        globalImpactsFromJVP=False,
    )
    assert f_on._use_eager_global_impacts() is True

    # Sparse always stays in graph mode even when eager is requested
    f_sparse = rfitter.Fitter(
        ind_sparse,
        pm_sparse,
        make_options(binByBinStatType="gamma", globalImpactsEager="on"),
        globalImpactsFromJVP=True,
    )
    assert f_sparse._use_eager_global_impacts() is False
    assert f_sparse._use_eager_global_impacts(eager=True) is False

    # Invalid option raises ValueError
    with pytest.raises(ValueError, match="globalImpactsEager"):
        rfitter.Fitter(
            ind_dense,
            pm_dense,
            make_options(globalImpactsEager="invalid"),
        )

    # Eager and graph outputs match to machine precision
    f_auto.set_nobs(ind_dense.data_obs, variances=ind_dense.data_var)
    f_auto.defaultassign()
    f_auto._profile_beta()
    _, _, hess = f_auto.loss_val_grad_hess()
    cov = tf.linalg.inv(hess)
    imp_e, grp_e = f_auto.global_impacts_parms(cov=cov, eager=True)
    imp_g, grp_g = f_auto.global_impacts_parms(cov=cov, eager=False)
    np.testing.assert_allclose(
        np.asarray(imp_e), np.asarray(imp_g), rtol=1e-13, atol=1e-13
    )
    np.testing.assert_allclose(
        np.asarray(grp_e), np.asarray(grp_g), rtol=1e-13, atol=1e-13
    )

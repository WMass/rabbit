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


def test_stat_block_impacts_and_fast_global_impacts_match_reference(tmp_path):
    from tests.test_sparse_fit import make_options

    path = _make_abcd_tensor(tmp_path, extended=False, add_masked=False)
    indata = inputdata.FitInputData(str(path), None)
    pm = pmh.load_models([["ABCDIsoMT", "Fake", "ch0"]], indata)

    opts_hvp = make_options(
        hvpBatch=8, binByBinStatType="gamma", globalImpactsFromJVP=True
    )
    opts_jac = make_options(
        hvpBatch=-1, binByBinStatType="gamma", globalImpactsFromJVP=False
    )
    f_hvp = rfitter.Fitter(indata, pm, opts_hvp, do_blinding=False)
    f_jac = rfitter.Fitter(indata, pm, opts_jac, do_blinding=False)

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

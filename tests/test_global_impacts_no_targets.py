"""Global impacts of a fit with no POIs and no NOIs.

A fit with only an ABCD-family background model (--paramModel ABCD ...) has
neither a POI nor an NOI, so the global impacts have no rows. The default (JVP)
beta0 impacts ran tf.vectorized_map over an empty batch of tangents, and pfor
failed on it, so rabbit_fit --globalImpacts crashed after the fit. ABCD failed
with "Tried to stack elements of an empty list with non-fully-defined
element_shape" while its tensor_scatter_nd_update fell back to a while_loop;
SmoothABCD still fails once that scatter is gone, with an AddN shape mismatch.
"""

import os
import tempfile

import hist
import numpy as np
import pytest

from rabbit import fitter, inputdata, tensorwriter
from rabbit.param_models.helpers import load_models
from tests.test_sparse_fit import make_options

REGIONS = ["nonprompt", "ch_A", "ch_B", "ch_C", "ch_D"]
MODELS = {
    "abcd": ["ABCD", *REGIONS],
    "smooth_abcd": ["SmoothABCD", "pt", *REGIONS],
}

BBB = {
    "gamma_lite": dict(binByBinStatType="gamma"),
    "normal_additive": dict(binByBinStatType="normal-additive"),
    "gamma_full": dict(binByBinStatType="gamma", binByBinStatMode="full"),
}


def _make_abcd_tensor(outdir):
    """Four ABCD regions in pt, as in tests/make_abcd_tensor.py, smaller."""
    rng = np.random.default_rng(42)
    ax_pt = hist.axis.Regular(4, 0, 40, name="pt")

    def template(n, w):
        h = hist.Hist(ax_pt, storage=hist.storage.Weight())
        h.fill(pt=rng.uniform(0, 40, n), weight=rng.normal(w, 0.1 * w, n))
        return h

    def data(*templates):
        h = hist.Hist(ax_pt, storage=hist.storage.Double())
        h.view()[:] = rng.poisson(sum(t.values() for t in templates))
        return h

    nonprompt = {
        "ch_A": template(4000, 2.0),
        "ch_B": template(4000, 4.0),
        "ch_C": template(3000, 1.5),
        "ch_D": template(1500, 0.75),
    }
    signal = {ch: template(2500, 1.0) for ch in ("ch_C", "ch_D")}

    writer = tensorwriter.TensorWriter(sparse=False)
    for ch, h_np in nonprompt.items():
        writer.add_channel(h_np.axes, ch)
        writer.add_data(data(h_np, *([signal[ch]] if ch in signal else [])), ch)
        writer.add_process(h_np, "nonprompt", ch, signal=False)
        if ch in signal:
            writer.add_process(signal[ch], "signal", ch, signal=True)
    outname = os.path.join(outdir, "abcd")
    writer.write(outname)
    return os.path.join(outname, "rabbit_input.hdf5")


def _global_impacts(fname, models, bbb, jvp):
    indata = inputdata.FitInputData(fname)
    param_model = load_models(models, indata)
    options = make_options(**BBB[bbb])
    f = fitter.make_fitter(indata, param_model, options, globalImpactsFromJVP=jvp)
    f.set_nobs(indata.data_obs)
    f.minimize()
    _, _, hess = f.loss_val_grad_hess()
    f.cov.assign(np.linalg.inv(hess.numpy()))
    ntargets = param_model.npoi + len(indata.noiidxs)
    return ntargets, [np.asarray(r) for r in f.global_impacts_parms()]


@pytest.fixture(scope="module")
def abcd_tensor():
    with tempfile.TemporaryDirectory() as tmpdir:
        yield _make_abcd_tensor(tmpdir)


@pytest.mark.parametrize("bbb", list(BBB))
@pytest.mark.parametrize("jvp", [True, False])
@pytest.mark.parametrize("model", list(MODELS))
def test_no_targets_gives_empty_impacts(abcd_tensor, model, bbb, jvp):
    ntargets, impacts = _global_impacts(abcd_tensor, [MODELS[model]], bbb, jvp)
    assert ntargets == 0
    for r in impacts:
        assert r.shape[0] == 0
        assert np.all(np.isfinite(r))


@pytest.mark.parametrize("bbb", list(BBB))
@pytest.mark.parametrize("model", list(MODELS))
def test_one_target_jvp_matches_backward_mode(abcd_tensor, model, bbb):
    """With the signal strength as a POI the JVP and backward-mode results
    agree."""
    models = [["Mu"], MODELS[model]]
    _, ref = _global_impacts(abcd_tensor, models, bbb, jvp=False)
    ntargets, jvp = _global_impacts(abcd_tensor, models, bbb, jvp=True)
    assert ntargets == 1
    # the tensor has no constrained nuisances, so the per-parameter impacts are
    # zero; the grouped ones hold the data stat and the bin-by-bin stat (beta0)
    _, grouped = ref
    assert grouped.shape[0] == 1
    assert np.count_nonzero(grouped) >= 2
    for r, j in zip(ref, jvp):
        assert r.shape[0] == 1
        np.testing.assert_allclose(j, r, rtol=1e-9, atol=1e-14)

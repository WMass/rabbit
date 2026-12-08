"""MC-stat correlations from an unmasked channel to a masked one (beta variations).

Toy unfolding: the events of a signal MC sample fall into (gen bin g, reco bin i)
response cells, plus gen-level events that are not reconstructed. The reco channel
has the signal and a background, the masked gen channel the gen-level signal yield
N_g, made of the same events. With beta variations a_gi = n_gi * sigma_i / n_i (the
regression of N_g on reco bin i) and subtract_variance=True, the prefit MC-stat
covariance reproduces the true variance of N_g and its true covariance with the
reco bins.
"""

import os

import hist
import numpy as np
import pytest
import tensorflow as tf

from rabbit import fitter, inputdata, tensorwriter
from rabbit.param_models.helpers import load_model

from .test_sparse_fit import make_options

# expected signal events per (gen, reco) cell, ~60% purity, and not reconstructed
CELLS = np.array([[600.0, 200.0, 0.0], [200.0, 600.0, 200.0], [0.0, 200.0, 600.0]])
MISS = np.array([300.0, 300.0, 300.0])
BKG = np.array([100.0, 150.0, 120.0])
WEIGHT = 0.7


def _hist(ax, values, variances):
    h = hist.Hist(ax, storage=hist.storage.Weight())
    h.values()[...] = values
    h.variances()[...] = variances
    return h


def _response_hist(n_gi):
    axg = hist.axis.Regular(3, 0, 3, name="gen")
    axr = hist.axis.Regular(3, 0, 3, name="reco")
    h = hist.Hist(axg, axr, storage=hist.storage.Weight())
    h.values()[...] = n_gi
    # reco overflow, to be dropped (the reco channel has no flow bins)
    h.values(flow=True)[1:-1, -1] = 1e6
    return h


def _write(outdir, subtract_variance=True, n_gi=None, betavar=None):
    n_gi = WEIGHT * CELLS if n_gi is None else n_gi
    n_sig = n_gi.sum(axis=0)  # reco yields, unit-weight-like events of weight WEIGHT
    var_sig = WEIGHT * n_sig  # sum of w^2
    n_gen = n_gi.sum(axis=1) + WEIGHT * MISS
    var_gen = WEIGHT * n_gen

    axr = hist.axis.Regular(3, 0, 3, name="reco")
    axg = hist.axis.Regular(3, 0, 3, name="gen")

    writer = tensorwriter.TensorWriter()
    writer.add_channel([axr], "reco")
    writer.add_channel([axg], "gen", masked=True)
    writer.add_data(_hist(axr, n_sig + BKG, n_sig + BKG), "reco")
    writer.add_process(_hist(axr, n_sig, var_sig), "sig", "reco", signal=True)
    writer.add_process(_hist(axr, BKG, BKG), "bkg", "reco")
    writer.add_process(_hist(axg, n_gen, var_gen), "sig", "gen", signal=True)

    if betavar is None:
        betavar = n_gi * (np.sqrt(var_sig) / n_sig)[None, :]
    writer.add_beta_variations(
        _response_hist(betavar),
        "sig",
        source_channel="reco",
        dest_channel="gen",
        subtract_variance=subtract_variance,
    )
    writer.write(outfolder=outdir, outfilename="betavar")
    return os.path.join(outdir, "betavar.hdf5"), n_gi, var_gen


def _prefit_mcstat_cov(filename, **options):
    indata = inputdata.FitInputData(filename)
    model = load_model("Mu", indata)
    f = fitter.Fitter(
        indata,
        model,
        make_options(binByBinStatMode="full", **options),
    )
    f.set_nobs(indata.data_obs)
    # keep only the MC-stat part of the prefit uncertainty
    f.cov.assign(tf.zeros_like(f.cov))
    exp, _, cov, *_ = f.expected_with_variance(
        lambda params, observables: observables, profile=False, compute_cov=True
    )
    return exp.numpy(), cov.numpy()


@pytest.mark.parametrize("stat_type", ["gamma", "normal-multiplicative"])
def test_prefit_covariance_matches_the_toy(tmp_path, stat_type):
    filename, n_gi, var_gen = _write(str(tmp_path))
    exp, cov = _prefit_mcstat_cov(filename, binByBinStatType=stat_type)

    # bins: reco 0-2, then the masked gen bins 3-5
    np.testing.assert_allclose(exp[3:], n_gi.sum(axis=1) + WEIGHT * MISS)
    # the total variance of the gen-level yields is preserved
    np.testing.assert_allclose(np.diag(cov)[3:], var_gen, rtol=1e-10)
    # Cov(N_g, n_i) = sum of w^2 of the cell (g, i)
    np.testing.assert_allclose(cov[3:, :3], WEIGHT * n_gi, rtol=1e-10, atol=1e-9)
    # reco bins: signal and background MC stat, uncorrelated
    np.testing.assert_allclose(
        np.diag(cov)[:3], WEIGHT * n_gi.sum(axis=0) + BKG, rtol=1e-10
    )


def test_without_subtraction_the_variance_is_double_counted(tmp_path):
    filename, n_gi, var_gen = _write(str(tmp_path), subtract_variance=False)
    _, cov = _prefit_mcstat_cov(filename, binByBinStatType="gamma")
    betavar = n_gi * np.sqrt(WEIGHT / n_gi.sum(axis=0))[None, :]
    np.testing.assert_allclose(
        np.diag(cov)[3:], var_gen + np.sum(betavar**2, axis=1), rtol=1e-10
    )


def test_variance_is_clipped_at_zero(tmp_path):
    # variations larger than the gen-level variance (e.g. inconsistent weights)
    n_gi = WEIGHT * CELLS
    betavar = 3.0 * n_gi * np.sqrt(WEIGHT / n_gi.sum(axis=0))[None, :]
    filename, _, _ = _write(str(tmp_path), betavar=betavar)
    indata = inputdata.FitInputData(filename)
    np.testing.assert_array_equal(indata.sumw2.numpy()[3:, 0], 0.0)


@pytest.mark.parametrize(
    "mode,stat_type",
    [("lite", "gamma"), ("full", "normal-additive")],
)
def test_unsupported_modes_raise(tmp_path, mode, stat_type):
    filename, _, _ = _write(str(tmp_path))
    indata = inputdata.FitInputData(filename)
    model = load_model("Mu", indata)
    with pytest.raises(ValueError, match="beta variations"):
        fitter.Fitter(
            indata,
            model,
            make_options(binByBinStatMode=mode, binByBinStatType=stat_type),
        )


def test_non_finite_variations_raise(tmp_path):
    n_gi = WEIGHT * CELLS
    betavar = n_gi.copy()
    betavar[0, 0] = np.nan
    with pytest.raises(RuntimeError, match="NaN or Inf"):
        _write(str(tmp_path), betavar=betavar)


def test_adding_twice_raises(tmp_path):
    axr = hist.axis.Regular(3, 0, 3, name="reco")
    axg = hist.axis.Regular(3, 0, 3, name="gen")
    writer = tensorwriter.TensorWriter()
    writer.add_channel([axr], "reco")
    writer.add_channel([axg], "gen", masked=True)
    writer.add_process(_hist(axr, BKG, BKG), "sig", "reco", signal=True)
    writer.add_process(_hist(axg, BKG, BKG), "sig", "gen", signal=True)
    h = _response_hist(np.ones((3, 3)))
    writer.add_beta_variations(h, "sig", source_channel="reco", dest_channel="gen")
    with pytest.raises(RuntimeError, match="already added"):
        writer.add_beta_variations(h, "sig", source_channel="reco", dest_channel="gen")


def test_coinciding_bins_leave_no_variance_without_a_warning(tmp_path, monkeypatch):
    """Gen and reco bins coincide (diagonal response, h = sqrt(sumw2)): the beta
    variations carry the full variance, and round-off neither leaves a remaining
    variance nor triggers the warning."""
    nb = 40
    rng = np.random.default_rng(3)
    sumw2 = rng.uniform(1.0, 1e4, nb) * np.pi
    axr = hist.axis.Regular(nb, 0, nb, name="reco")
    axg = hist.axis.Regular(nb, 0, nb, name="gen")
    writer = tensorwriter.TensorWriter()
    writer.add_channel([axr], "reco")
    writer.add_channel([axg], "gen", masked=True)
    writer.add_process(_hist(axr, sumw2, sumw2), "sig", "reco", signal=True)
    writer.add_process(_hist(axg, sumw2, sumw2), "sig", "gen", signal=True)
    h = hist.Hist(axg, axr)
    h.values()[...] = np.diag(np.sqrt(sumw2))

    def fail(msg, *args, **kwargs):
        raise AssertionError(msg)

    monkeypatch.setattr(tensorwriter.logger, "warning", fail)
    writer.add_beta_variations(
        h, "sig", source_channel="reco", dest_channel="gen", subtract_variance=True
    )
    np.testing.assert_array_equal(writer.dict_sumw2["gen"]["sig"], 0.0)


def test_destination_flow_bins_are_kept(tmp_path):
    """A destination channel with flow keeps the rows of its underflow and
    overflow bins, the source flow bins are dropped, and the variance is
    subtracted in the flow bins too."""
    axr = hist.axis.Regular(3, 0, 3, name="reco")
    axg = hist.axis.Regular(3, 0, 3, name="gen")
    writer = tensorwriter.TensorWriter()
    writer.add_channel([axr], "reco")
    writer.add_channel([axg], "gen", masked=True, flow=True)
    writer.add_process(_hist(axr, BKG, BKG), "sig", "reco", signal=True)
    hg = hist.Hist(axg, storage=hist.storage.Weight())
    hg.values(flow=True)[...] = 100.0
    hg.variances(flow=True)[...] = 100.0
    writer.add_process(hg, "sig", "gen", signal=True)
    h = hist.Hist(axg, axr)
    rows = 0.5 * np.arange(1.0, 6.0)[:, None] * np.array([1.0, 2.0, 3.0])[None, :]
    h.values(flow=True)[:, 1:-1] = rows
    h.values(flow=True)[:, -1] = 1e6  # reco overflow, dropped
    h.values(flow=True)[:, 0] = 1e6  # reco underflow, dropped
    writer.add_beta_variations(
        h, "sig", source_channel="reco", dest_channel="gen", subtract_variance=True
    )
    np.testing.assert_array_equal(
        writer.dict_beta_variations["gen"]["reco"]["sig"], rows
    )
    np.testing.assert_allclose(
        writer.dict_sumw2["gen"]["sig"], 100.0 - np.sum(rows**2, axis=1)
    )


def _two_channel_writer(source_masked=False):
    axr = hist.axis.Regular(3, 0, 3, name="reco")
    axg = hist.axis.Regular(3, 0, 3, name="gen")
    writer = tensorwriter.TensorWriter()
    writer.add_channel([axr], "reco", masked=source_masked)
    writer.add_channel([axg], "gen", masked=True)
    writer.add_process(_hist(axr, BKG, BKG), "sig", "reco", signal=True)
    writer.add_process(_hist(axg, BKG, BKG), "sig", "gen", signal=True)
    return writer


def test_masked_source_raises():
    writer = _two_channel_writer(source_masked=True)
    with pytest.raises(RuntimeError, match="unmasked source channel"):
        writer.add_beta_variations(
            _response_hist(np.ones((3, 3))),
            "sig",
            source_channel="reco",
            dest_channel="gen",
        )


def test_source_bin_count_mismatch_raises():
    writer = _two_channel_writer()
    h = hist.Hist(
        hist.axis.Regular(3, 0, 3, name="gen"), hist.axis.Regular(4, 0, 4, name="reco")
    )
    h.values()[...] = 1.0
    with pytest.raises(RuntimeError, match="source bins"):
        writer.add_beta_variations(h, "sig", source_channel="reco", dest_channel="gen")

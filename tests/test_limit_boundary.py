"""An observed signal-sensitive bin can be empty even in a nonempty dataset."""

import subprocess
import sys
from pathlib import Path

import hist
import numpy as np
import pytest
from scipy.stats import norm

from rabbit import io_tools, tensorwriter


def _limits(
    tmp_path,
    observed,
    background,
    signals,
    *,
    targets=("sig",),
    bbstat=False,
    dataset=0,
    sparse=False,
    bkg_norm=False,
    extra_args=(),
):
    writer = tensorwriter.TensorWriter(sparse=sparse)
    writer.add_channel([hist.axis.Integer(0, len(observed), name="bin")], "ch0")
    writer.add_data(np.array(observed), "ch0")
    writer.add_process(np.array(background), "bkg", "ch0")
    for name, values in signals.items():
        writer.add_process(np.array(values), name, "ch0", signal=True)
    if bkg_norm:
        # All dependence is in the asymmetric half of the systematic tensor.
        writer.add_norm_systematic(
            "bkg_norm", "bkg", "ch0", [1.1, 1.1], symmetrize=None
        )
    writer.write(outfolder=str(tmp_path), outfilename="counts")

    cmd = [
        sys.executable,
        str(Path(__file__).resolve().parents[1] / "bin" / "rabbit_limit.py"),
        str(tmp_path / "counts.hdf5"),
        "-o",
        str(tmp_path),
        "--asymptoticLimits",
        *targets,
        "-t",
        str(dataset),
    ]
    if dataset == 0:
        cmd.append("--unblind")
    if not bbstat:
        cmd.append("--noBinByBinStat")
    subprocess.run([*cmd, *extra_args], check=True, stderr=subprocess.PIPE, text=True)
    return io_tools.get_fitresult(str(tmp_path / "limits.hdf5"))


@pytest.mark.parametrize("bbstat", [False, True], ids=["poisson", "gamma-lite"])
def test_empty_signal_bin_observed_limit(tmp_path, bbstat):
    # Second bin is populated and exactly independent of mu.
    result = _limits(
        tmp_path, [0.0, 10.0], [3.0, 10.0], {"sig": [5.0, 0.0]}, bbstat=bbstat
    )
    mu = result["likelihood_asymptoticLimits_observed"].get().values().item()
    gaussian = result["gaussian_asymptoticLimits_observed"].get().values().item()
    b, s = 3.0, 5.0
    lam = b + s * mu
    if bbstat:
        # BB-lite with one gamma nuisance, k effective MC events, and
        # auxiliary centre beta0. At fixed mu its optimum beta is
        # (n + k*beta0)/(lam + k). Insert this into the two NLLs.
        k = 8.0
        beta0_a = k / (k + b)
        n_a = b * beta0_a
        dlog = np.log((k + lam) / (k + b))
        q = 2 * k * dlog
        qa = 2 * ((n_a + k * beta0_a) * dlog - n_a * np.log(lam / b))
        score = s * k / (k + b)
        sigma = np.sqrt(b * (k + b) / (beta0_a * k)) / s
    else:
        q = 2 * s * mu
        qa = 2 * (s * mu - b * np.log(lam / b))
        score = s
        sigma = np.sqrt(b) / s
    assert q > qa > 0
    z = (q + qa) / (2 * np.sqrt(qa))
    assert norm.sf(z) / norm.cdf(np.sqrt(qa) - z) == pytest.approx(0.05, rel=1e-5)
    pull = -score * sigma
    assert gaussian == pytest.approx(
        sigma * (pull - norm.ppf(0.05 * norm.cdf(pull))), rel=1e-4
    )


def test_empty_control_bin_keeps_observed_information(tmp_path):
    # All signal information comes from the populated first bin. An unrelated
    # empty control bin must preserve its regular observed-curvature result.
    result = _limits(tmp_path, [16.0, 0.0], [25.0, 3.0], {"sig": [5.0, 0.0]})
    gaussian = result["gaussian_asymptoticLimits_observed"].get().values().item()
    observed = result["likelihood_asymptoticLimits_observed"].get().values().item()
    assert gaussian == pytest.approx(0.8096074, rel=1e-5)
    assert observed == pytest.approx(1.2197669, rel=1e-5)


@pytest.mark.parametrize(
    ("targets", "dataset"),
    [
        (("sig1",), 0),
        (("sig2",), 0),
        (("sig1", "sig2"), 0),
        (("sig2",), -1),
    ],
    ids=["empty", "populated", "joint", "expected-only"],
)
def test_independent_empty_and_populated_signal_bins(tmp_path, targets, dataset):
    # The likelihood factorizes into two Poisson bins. Leaving the other POI
    # free or requesting both limits must give the one-bin result for each.
    backgrounds = {"sig1": 3.0, "sig2": 25.0}
    result = _limits(
        tmp_path,
        [0.0, 30.0],
        list(backgrounds.values()),
        {"sig1": [5.0, 0.0], "sig2": [0.0, 5.0]},
        targets=targets,
        dataset=dataset,
    )
    for mode in ("gaussian", "likelihood"):
        expected = result[f"{mode}_asymptoticLimits_expected"].get()
        assert list(expected.axes["parms"]) == list(targets)
        quantiles = np.asarray(expected.axes["clb"], dtype=float)
        z = norm.ppf(quantiles) - norm.ppf(0.05 * quantiles)
        for i, key in enumerate(targets):
            b = backgrounds[key]
            mu = expected.values()[i, 0]
            if mode == "gaussian":
                np.testing.assert_allclose(mu, z * np.sqrt(b) / 5, rtol=2e-5)
            else:
                qa = 2 * (5 * mu - b * np.log1p(5 * mu / b))
                np.testing.assert_allclose(qa, z**2, rtol=2e-5)

        observed_key = f"{mode}_asymptoticLimits_observed"
        if dataset == -1:
            assert observed_key not in result
        else:
            # Independent one-bin references for n=0 and n=30, respectively.
            observed = result[observed_key].get()
            per_bin = (
                {"sig1": 0.513263, "sig2": 3.116655}
                if mode == "likelihood"
                else {"sig1": 0.392646, "sig2": 2.870304}
            )
            np.testing.assert_allclose(
                observed.values()[:, 0], [per_bin[key] for key in targets], rtol=2e-5
            )


def test_overlapping_signal_templates_identify_the_empty_direction(tmp_path):
    # sig1 changes only the empty bin, where sig2 also contributes. The
    # independent-bin boundary prescription cannot be applied to these POIs.
    with pytest.raises(subprocess.CalledProcessError) as error:
        _limits(
            tmp_path,
            [0.0, 30.0],
            [3.0, 25.0],
            {"sig1": [5.0, 0.0], "sig2": [2.0, 5.0]},
            targets=("sig2",),
        )
    reason = error.value.stderr.strip().splitlines()[-1]
    assert "sig1" in reason and "sig2" in reason, reason
    assert "empty" in reason.lower(), reason


@pytest.mark.parametrize(
    ("sparse", "frozen"),
    [(False, False), (True, False), (True, True)],
    ids=["dense", "sparse", "sparse-frozen"],
)
def test_empty_signal_coupled_by_background_normalization(tmp_path, sparse, frozen):
    # The two signal templates are disjoint, but a common background nuisance
    # changes the yields in both bins. Freezing it restores the one-bin result.
    args = (
        tmp_path,
        [0.0, 30.0],
        [3.0, 25.0],
        {"sig1": [5.0, 0.0], "sig2": [0.0, 5.0]},
    )
    options = dict(targets=("sig2",), sparse=sparse, bkg_norm=True)
    if frozen:
        result = _limits(
            *args, **options, extra_args=("--freezeParameters", "bkg_norm")
        )
        obs = result["likelihood_asymptoticLimits_observed"].get().values().item()
        assert obs == pytest.approx(3.116655, rel=2e-5)
    else:
        with pytest.raises(subprocess.CalledProcessError) as error:
            _limits(*args, **options)
        reason = error.value.stderr.strip().splitlines()[-1]
        assert "sig1" in reason and "bkg_norm" in reason, reason

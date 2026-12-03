"""An observed signal-sensitive bin can be empty even in a nonempty dataset."""

import subprocess
import sys
from pathlib import Path

import hist
import numpy as np
import pytest
from scipy.stats import norm

from rabbit import io_tools, tensorwriter


def _limits(tmp_path, observed, background, signal, bbstat):
    writer = tensorwriter.TensorWriter()
    writer.add_channel([hist.axis.Integer(0, 2, name="bin")], "ch0")
    writer.add_data(np.array(observed), "ch0")
    writer.add_process(np.array(background), "bkg", "ch0")
    writer.add_process(np.array(signal), "sig", "ch0", signal=True)
    writer.write(outfolder=str(tmp_path), outfilename="counts")

    cmd = [
        sys.executable,
        str(Path(__file__).resolve().parents[1] / "bin" / "rabbit_limit.py"),
        str(tmp_path / "counts.hdf5"),
        "-o",
        str(tmp_path),
        "--asymptoticLimits",
        "sig",
        "-t",
        "0",
        "--unblind",
    ]
    if not bbstat:
        cmd.append("--noBinByBinStat")
    subprocess.run(cmd, check=True)
    return io_tools.get_fitresult(str(tmp_path / "limits.hdf5"))


@pytest.mark.parametrize("bbstat", [False, True], ids=["poisson", "gamma-lite"])
def test_empty_signal_bin_observed_limit(tmp_path, bbstat):
    # Second bin is populated and exactly independent of mu.
    result = _limits(tmp_path, [0.0, 10.0], [3.0, 10.0], [5.0, 0.0], bbstat)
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
    result = _limits(tmp_path, [16.0, 0.0], [25.0, 3.0], [5.0, 0.0], False)
    gaussian = result["gaussian_asymptoticLimits_observed"].get().values().item()
    observed = result["likelihood_asymptoticLimits_observed"].get().values().item()
    assert gaussian == pytest.approx(0.8096074, rel=1e-5)
    assert observed == pytest.approx(1.2197669, rel=1e-5)

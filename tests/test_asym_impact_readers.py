"""The readers of asymmetric impacts and constraints, and the plot defaults.

rabbit_fit.py stores every asymmetric result ([global_|nonprofiled_]impacts_asym,
contour_scan) with a downUpVar axis ordered [down, up]: the shift when the
nuisance sits at the lower and at the upper end of its interval. These tests
pin the readers to that layout:

  * rabbit_print_impacts.py --asymImpacts and rabbit_plot_pulls_and_impacts.py
    --asymImpacts read the results of --asymImpacts (they crashed: a second,
    scalar Total was appended to the [down, up] pairs, and the constraints
    were looked up under 'contour_scans', a name nothing writes);
  * the plot labels the shift for the nuisance moved up as the +1 sigma impact,
    and draws constraints as magnitudes;
  * without -m, rabbit_plot_hists.py plots every mapping (it plotted nothing).
"""

import importlib.util
import os
import subprocess
import sys

import hist
import numpy as np
import pytest

from rabbit import io_tools, tensorwriter

POI = "sig"


def _make_tensor(path):
    rng = np.random.default_rng(11)
    ax = hist.axis.Regular(12, 0.0, 1.0, name="x")
    x = ax.centers

    def h(values):
        out = hist.Hist(ax, storage=hist.storage.Weight())
        out.values()[...] = values
        out.variances()[...] = values / 10.0
        return out

    sig = 40.0 * np.exp(-0.5 * ((x - 0.5) / 0.15) ** 2)
    bkg = 100.0 * (1.3 - x)
    data = hist.Hist(ax, storage=hist.storage.Double())
    data.values()[...] = rng.poisson(1.1 * sig + bkg * (1 + 0.1 * (x - 0.5)))

    w = tensorwriter.TensorWriter()
    w.add_channel([ax], "ch0")
    w.add_data(data, "ch0")
    w.add_process(h(sig), POI, "ch0", signal=True)
    w.add_process(h(bkg), "bkg", "ch0")
    # an asymmetric shape: its interval and impacts are not +/- symmetric
    w.add_systematic(
        [h(bkg * (1 + 0.2 * (x - 0.5))), h(bkg * (1 - 0.1 * (x - 0.5)))],
        "bkg_tilt",
        "bkg",
        "ch0",
        symmetrize=None,
    )
    w.add_norm_systematic("bkg_norm", "bkg", "ch0", 1.05)
    w.add_norm_systematic("sig_norm", POI, "ch0", 1.08)
    w.write(outfolder=str(path), outfilename="asym_readers.hdf5")
    return path / "asym_readers.hdf5"


def _run(*cmd):
    subprocess.run([sys.executable, *cmd], check=True)


def _bin(script):
    return os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "bin", script
    )


@pytest.fixture(scope="module")
def fitfile(tmp_path_factory):
    path = tmp_path_factory.mktemp("asym_readers")
    tensor = _make_tensor(path)
    _run(
        _bin("rabbit_fit.py"),
        str(tensor),
        "-o",
        str(path),
        "-t",
        "0",
        "--unblind",
        "--doImpacts",
        "--asymImpacts",
        "--globalImpacts",
        "--globalAsymImpacts",
        "--contourScan",
        "--contourLevels",
        "1",
        "--saveHists",
        "--computeHistErrors",
    )
    return str(path / "fitresults.hdf5")


@pytest.fixture(scope="module")
def fitresult(fitfile):
    return io_tools.get_fitresult(fitfile)


def _without(fitresult, *keys):
    return {k: v for k, v in fitresult.items() if k not in keys}


def test_grouped_asym_impacts_have_one_total(fitresult):
    impacts, labels = io_tools.read_impacts_poi(fitresult, POI, grouped=True, asym=True)
    assert impacts.shape == (len(labels), 2)
    assert list(labels).count("Total") == 1
    stored = fitresult["impacts_asym_grouped"].get()[{"parms": POI}]
    np.testing.assert_array_equal(
        impacts[list(labels).index("Total")],
        stored[{"impacts": "Total"}].values(),
    )


def test_ungrouped_asym_impacts_get_a_symmetric_total(fitresult):
    impacts, labels = io_tools.read_impacts_poi(fitresult, POI, asym=True)
    assert impacts.shape == (len(labels), 2)
    sigma = np.sqrt(fitresult["parms"].get()[{"parms": POI}].variance)
    np.testing.assert_allclose(impacts[-1], [-sigma, sigma])
    assert labels[-1] == "Total"


def test_asym_impacts_are_down_then_up(fitresult):
    # the shift of the nuisance itself: negative at the lower end
    h = fitresult["impacts_asym"].get()
    for name in h.axes["impacts"]:
        down, up = h[{"impacts": name, "parms": name}].values()
        assert down < 0 < up, name
    # the asymmetric shape is really asymmetric here
    down, up = h[{"impacts": "bkg_tilt", "parms": POI}].values()
    assert abs(abs(down) - abs(up)) > 1e-3 * max(abs(down), abs(up))


def test_asym_constraints_from_impacts_asym_match_the_contour_scan(fitresult):
    labels, _, c_contour = io_tools.get_pulls_and_constraints(fitresult, asym=True)
    _, _, c_impacts = io_tools.get_pulls_and_constraints(
        _without(fitresult, io_tools.CONTOUR_SCAN), asym=True
    )
    assert c_contour.shape == c_impacts.shape == (len(labels), 2)
    nuisances = list(fitresult["impacts_asym"].get().axes["impacts"])
    for i, name in enumerate(labels):
        if name in nuisances:
            # the same Delta(2NLL) = 1 interval, found by two scans
            np.testing.assert_allclose(c_impacts[i], c_contour[i], rtol=1e-3)
    # the POI is not scanned by --asymImpacts: +/- its Hessian uncertainty
    i = list(labels).index(POI)
    sigma = np.sqrt(fitresult["parms"].get()[{"parms": POI}].variance)
    np.testing.assert_allclose(c_impacts[i], [-sigma, sigma])
    assert c_contour[i][0] < 0 < c_contour[i][1]


def test_prefit_asym_constraints_are_symmetric(fitresult):
    labels, _, c = io_tools.get_pulls_and_constraints(fitresult, asym=True, prefit=True)
    sigma = np.sqrt(fitresult["parms_prefit"].get().variances())
    np.testing.assert_allclose(c, np.stack([-sigma, sigma], axis=-1))


def test_asym_without_a_scan_says_what_is_missing(fitresult):
    bare = _without(fitresult, io_tools.CONTOUR_SCAN, "impacts_asym")
    with pytest.raises(ValueError, match="--asymImpacts or --contourScan"):
        io_tools.get_pulls_and_constraints(bare, asym=True)
    with pytest.raises(ValueError, match="--asymImpacts or --contourScan"):
        io_tools.read_impacts_poi(bare, POI, asym=True)


class _Stored:
    def __init__(self, h):
        self._h = h

    def get(self):
        return self._h


def _with_contour_level(fitresult, level):
    """The fit's 1 sigma contour scan, labelled as another --contourLevels."""
    h = fitresult[io_tools.CONTOUR_SCAN].get()
    axes = [
        (
            hist.axis.StrCategory([level], name=ax.name)
            if ax.name == "confidence_level"
            else ax
        )
        for ax in h.axes
    ]
    out = hist.Hist(*axes, storage=h.storage_type())
    out.view()[...] = h.view()
    return {**fitresult, io_tools.CONTOUR_SCAN: _Stored(out)}


def test_a_contour_scan_without_1_sigma_is_not_read_as_one(fitresult):
    # --contourLevels 2: the 1 sigma constraints come from --asymImpacts
    two = _with_contour_level(fitresult, "2.0")
    _, _, c = io_tools.get_pulls_and_constraints(two, asym=True)
    _, _, c_impacts = io_tools.get_pulls_and_constraints(
        _without(fitresult, io_tools.CONTOUR_SCAN), asym=True
    )
    np.testing.assert_array_equal(c, c_impacts)
    # without --asymImpacts it says what is missing
    bare = _without(two, "impacts_asym")
    with pytest.raises(ValueError, match="1 in its --contourLevels"):
        io_tools.get_pulls_and_constraints(bare, asym=True)
    with pytest.raises(ValueError, match="1 in its --contourLevels"):
        io_tools.read_impacts_poi(bare, POI, asym=True)


def test_contour_levels_are_compared_as_numbers(fitresult):
    # workspace.add_contour_scan_hist labels an integer level "1", not "1.0"
    one = _without(_with_contour_level(fitresult, "1"), "impacts_asym")
    ref = _without(fitresult, "impacts_asym")
    np.testing.assert_array_equal(
        io_tools.read_impacts_poi(one, POI, asym=True)[0],
        io_tools.read_impacts_poi(ref, POI, asym=True)[0],
    )
    np.testing.assert_array_equal(
        io_tools.get_pulls_and_constraints(one, asym=True)[2],
        io_tools.get_pulls_and_constraints(ref, asym=True)[2],
    )


@pytest.mark.parametrize("ungroup", [False, True], ids=["grouped", "ungrouped"])
def test_print_impacts_asym(fitfile, ungroup):
    cmd = [_bin("rabbit_print_impacts.py"), fitfile, "--asymImpacts"]
    out = subprocess.run(
        [sys.executable, *cmd, *(["-u"] if ungroup else [])],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    assert out.count("Total:") == 1


def test_plot_asym_impacts_up_is_up(fitresult, fitfile, tmp_path):
    pytest.importorskip("pandas")
    pytest.importorskip("plotly")
    # by path: another installed package may own the top-level name 'bin'
    spec = importlib.util.spec_from_file_location(
        "rabbit_plot_pulls_and_impacts", _bin("rabbit_plot_pulls_and_impacts.py")
    )
    plot = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(plot)

    df = plot.readFitInfoFromFile(fitresult, POI, asym=True, impact_type="traditional")
    h = fitresult["impacts_asym"].get()[{"parms": POI}]
    _, _, c = io_tools.get_pulls_and_constraints(fitresult, asym=True)
    labels = list(fitresult["parms"].get().axes["parms"])
    for _, row in df.iterrows():
        down, up = h[{"impacts": row["label"]}].values()
        assert row["impact_down"] == pytest.approx(down)
        assert row["impact_up"] == pytest.approx(up)
        # error bars take magnitudes
        c_down, c_up = c[labels.index(row["label"])]
        assert row["constraint_down"] == pytest.approx(-c_down) and c_down < 0
        assert row["constraint_up"] == pytest.approx(c_up) and c_up > 0

    for extra in (
        ["--asymImpacts"],
        ["--asymImpacts", "--mode", "group"],
        ["--asymImpacts", "--impactType", "global"],
    ):
        _run(
            _bin("rabbit_plot_pulls_and_impacts.py"),
            fitfile,
            "-o",
            str(tmp_path),
            "--poi",
            POI,
            *extra,
        )
    assert any(f.endswith(".html") for f in os.listdir(tmp_path))


def test_plot_hists_without_mapping_plots_every_mapping(fitfile, tmp_path):
    pytest.importorskip("matplotlib")
    pytest.importorskip("mplhep")
    _run(_bin("rabbit_plot_hists.py"), fitfile, "-o", str(tmp_path))
    written = os.listdir(tmp_path)
    assert any(f.startswith("postfit") and "BaseMapping" in f for f in written)

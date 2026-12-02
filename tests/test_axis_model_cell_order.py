"""The Axis* param models label each parameter with the cell it acts on.

A model names its parameters by enumerating the cell axes and reshapes the same
parameter slice onto the channel's axes. Cell axes listed on the command line
in an order other than the channel's used to give a parameter the name of a
different cell: with channel axes (mass, eta, pt) and cell axes "pt,eta",
lnAmpl_bkg_pt0_eta1 scaled (eta0, pt1).
"""

import os
import tempfile

import hist
import numpy as np
import pytest
import tensorflow as tf

from rabbit import inputdata, tensorwriter
from rabbit.param_models.helpers import load_model

NMASS, NETA, NPT = 6, 2, 3


@pytest.fixture(scope="module")
def indata():
    axes = [
        hist.axis.Regular(NMASS, 5.05, 5.45, name="mass"),
        hist.axis.Regular(NETA, -1.0, 1.0, name="eta"),
        hist.axis.Regular(NPT, 0.0, 3.0, name="pt"),
    ]
    h = hist.Hist(*axes, storage=hist.storage.Weight())
    h.values()[...] = 1000.0
    h.variances()[...] = 1000.0
    with tempfile.TemporaryDirectory() as outdir:
        writer = tensorwriter.TensorWriter()
        writer.add_channel(h.axes, "ch0")
        writer.add_data(h, "ch0")
        writer.add_process(h, "bkg", "ch0", signal=False)
        writer.write(outfolder=outdir, outfilename="cell_order")
        yield inputdata.FitInputData(os.path.join(outdir, "cell_order.hdf5"))


MODELS = {
    "AxisNormModel": ("ch0", "bkg", "{cells}"),
    "AxisExpModel": ("ch0", "bkg", "mass", "{cells}"),
    "AxisExpPolyModel": ("ch0", "bkg", "mass", "{cells}", "2"),
    "AxisBernsteinModel": ("ch0", "bkg", "mass", "{cells}"),
}


def _model(indata, name, cells):
    args = [a.format(cells=cells) for a in MODELS[name]]
    return load_model(name, indata, *args)


def _param_named(model, prefix, ieta, ipt):
    """The parameter labelled with cell (ieta, ipt), whatever the label order."""
    want = {f"eta{ieta}", f"pt{ipt}"}
    found = [
        n.decode()
        for n in model.params
        if n.decode().startswith(prefix)
        and set(n.decode()[len(prefix) :].split("_")) == want
    ]
    assert len(found) == 1, (prefix, want, found)
    return found[0]


def _cells_moved_by(model, param_name):
    """The (eta, pt) cells whose rate changes when only `param_name` moves."""
    names = [n.decode() for n in model.params]
    x0 = np.asarray(model.xparamdefault.numpy(), dtype=np.float64)
    x1 = x0.copy()
    x1[names.index(param_name)] += 0.5
    r0, r1 = (
        model.compute(tf.constant(x, dtype=model.indata.dtype)).numpy()[:, 0]
        for x in (x0, x1)
    )
    moved = np.abs(r1 - r0).reshape(NMASS, NETA, NPT).max(axis=0) > 0
    return {tuple(int(i) for i in c) for c in np.argwhere(moved)}


@pytest.mark.parametrize("name", list(MODELS))
@pytest.mark.parametrize("cells", ["eta,pt", "pt,eta"])
def test_parameter_names_follow_the_cell_they_scale(indata, name, cells):
    model = _model(indata, name, cells)
    first = model.params[0].decode()
    prefix = first[: first.index("_bkg_") + len("_bkg_")]
    for ieta in range(NETA):
        for ipt in range(NPT):
            param = _param_named(model, prefix, ieta, ipt)
            assert _cells_moved_by(model, param) == {(ieta, ipt)}, param


@pytest.mark.parametrize("name", list(MODELS))
def test_cell_axis_order_on_the_command_line_does_not_matter(indata, name):
    a = _model(indata, name, "eta,pt")
    b = _model(indata, name, "pt,eta")
    np.testing.assert_array_equal(a.params, b.params)


def test_grouped_orders_follow_the_cell_they_scale(indata):
    # amplitude per (eta, pt) cell, both shape orders grouped over (pt, eta)
    # listed in reverse
    model = load_model(
        "AxisExpPolyModel", indata, "ch0", "bkg", "mass", "pt,eta", "2", "pt,eta"
    )
    for k in (1, 2):
        param = _param_named(model, f"poly{k}_bkg_", 1, 0)
        assert _cells_moved_by(model, param) == {(1, 0)}, param

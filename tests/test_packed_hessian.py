"""Full-sample compact products with signed weights and noncontiguous support."""

import numpy as np
import pytest
import tensorflow as tf

from rabbit import packed_hessian as ph


@pytest.mark.parametrize("zero_variance", [False, True])
def test_channel_products(zero_variance):
    rng = np.random.default_rng(132)
    n, p, s = 10001, 3, 22
    edges = [0, 4111, n]
    slopes = rng.normal(size=(n, p, s))
    slopes[:4111, :, ::2] = 0
    slopes[4111:, :, 1::2] = 0
    slopes[:, 1, :4] = 0
    slopes[:, 2] = 0
    norm = rng.normal(size=(n, p))
    norm[::4, 0] = 0
    norm[:4111, 1] = 0
    weights = norm * rng.normal(size=(n, p))
    x = tf.constant(slopes)
    plans, jac = ph.make_plans(
        x, tf.constant(norm), edges, [None] * p, [None] * p, [None] * p
    )
    assert len(plans[0]) == len(jac) == 2
    assert len(plans[1]) == 1 and plans[2] == []
    total = tf.eye(s, dtype=x.dtype)
    expected = np.eye(s)
    for j in range(p):
        total = ph.add_residual(total, plans[j], x, tf.constant(weights), j)
        design = slopes[:, j]
        expected += design.T @ (design * weights[:, j, None])
    np.testing.assert_allclose(total, expected, atol=1e-11, rtol=1e-12)

    v = np.einsum("bp,bps->bs", norm, slopes)
    vv, vc, cc = rng.normal(size=(3, n))
    expected += v.T @ (v * vv[:, None])
    c = None
    if zero_variance:
        c = np.einsum("bp,bps->bs", weights, slopes)
        expected += v.T @ (c * vc[:, None])
        expected += c.T @ (v * vc[:, None] + c * cc[:, None])
        c = tf.constant(c)
    total = ph.add_jacobian(
        total, jac, tf.constant(v), c, tf.constant(vv), tf.constant(vc), tf.constant(cc)
    )
    np.testing.assert_allclose(total, expected, atol=1e-10, rtol=1e-12)


def test_planner_keeps_dense_and_joins_similar_channels():
    edges = [0, 5000, 10000]
    active = np.ones(10000, bool)
    support = np.ones((2, 20), bool)
    work = len(active) * 20**2
    assert ph._plan(edges, support, active, work) is None
    support[:, ::2] = False
    plan = ph._plan(edges, support, active, work)
    assert len(plan) == 1 and plan[0].rows is None


@pytest.mark.parametrize("devices", [1, 2])
def test_full_fit_builder_routing(tmp_path, monkeypatch, devices):
    from rabbit import parsing
    from tests.test_gn_warm_start import _build_abcd_fitter

    parser = parsing.common_parser()
    assert parser.parse_args(["dummy.hdf5"]).hessianPacking == "off"
    args = parser.parse_args(["dummy.hdf5", "--hessianPacking", "channel"])

    # Force the small fixture through a channel plan for both Hessian modes.
    monkeypatch.setattr(ph, "large_enough", lambda n, s: True)
    original = ph.make_plans

    def force(logk, norm, edges, *args):
        n, p, s = logk.shape
        assert edges[0] == 0 and edges[-1] == n
        cols = tf.range(s)
        blocks = [ph.Block(i, j, None, cols, cols) for i, j in zip(edges, edges[1:])]
        return dict.fromkeys(range(p), blocks), blocks

    monkeypatch.setattr(ph, "make_plans", force)
    f = _build_abcd_fitter(
        str(tmp_path), ndevices=devices, hessianPacking=args.hessianPacking
    )
    f.x.assign_add(tf.ones_like(f.x) * 0.01)
    builder = f._get_direct_hessian()
    children = getattr(builder, "shard_builders", [builder])
    assert all(b.packed_jacobian for b in children)
    packed = [builder.hessian(gauss_newton=gn).numpy() for gn in (False, True)]

    monkeypatch.setattr(ph, "make_plans", original)
    f.hessian_packing = "off"
    plain = type(builder)(f)
    for gn, value in zip((False, True), packed):
        np.testing.assert_allclose(
            value, plain.hessian(gauss_newton=gn), rtol=1e-11, atol=1e-10
        )

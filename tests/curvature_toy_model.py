"""A param model that offers a curvature approximation, for the tests of
--minimizerParamModelCurvature (tests/test_param_model_curvature.py).

The signal yield in bin b is scaled by y_b(p) = exp(A_b . p) with p = (a, b),
one POI and one POU. Its first derivative is always exact; inside
approximate_curvature() its second derivative is dropped, i.e. d2y/dp2 = 0, the
way a model with expensive second derivatives would skip them. The switch is a
tf.Variable read inside the custom gradient, so already-traced functions
follow it without a retrace (the ParamModel contract).

Importable by module path, so rabbit_fit.py can load it:
    --paramModel tests.curvature_toy_model.CurvatureToyModel
"""

import contextlib

import numpy as np
import tensorflow as tf

from rabbit.param_models.param_model import ParamModel


class CurvatureToyModel(ParamModel):
    has_curvature_approximation = True

    def __init__(self, indata, **kwargs):
        self.indata = indata
        self.npoi = 1
        self.npou = 1
        self.params = np.array([b"a", b"b"])
        self.allowNegativeParam = True
        self.is_linear = False
        self.xparamdefault = tf.constant([0.1, -0.2], dtype=indata.dtype)
        t = np.linspace(-1.0, 1.0, int(indata.nbins))
        self._A = tf.constant(
            np.stack([0.8 * t + 0.3, 1.5 * t**2 - 0.5], axis=1), dtype=indata.dtype
        )
        self._sig = tf.constant(
            np.asarray([s in indata.signals for s in indata.procs], dtype=float),
            dtype=indata.dtype,
        )
        # 1: exact second derivative; 0: dropped. Run-time state.
        self.second_order = tf.Variable(1.0, dtype=indata.dtype, trainable=False)
        # how often the scope was entered (for the tests)
        self.n_scopes = 0

    @contextlib.contextmanager
    def approximate_curvature(self):
        prev = float(self.second_order.numpy())
        self.second_order.assign(0.0)
        self.n_scopes += 1
        try:
            yield
        finally:
            self.second_order.assign(prev)

    @property
    def approximating(self):
        return float(self.second_order.numpy()) == 0.0

    def _y(self, p):
        return tf.exp(tf.linalg.matvec(self._A, p))

    def y(self, p):
        """y_b(p) [nbins]: value and gradient exact, the second derivative
        scaled by self.second_order."""
        gate = self.second_order

        @tf.custom_gradient
        def f(p_):
            def grad(u):
                ps = tf.stop_gradient(p_)
                j_exact = self._A * self._y(p_)[:, None]
                j_frozen = self._A * self._y(ps)[:, None]
                # value j_exact either way; derivative gate * d2y/dp2
                jac = j_frozen + gate * (j_exact - j_frozen)
                return tf.linalg.matvec(jac, u, transpose_a=True)

            return self._y(p_), grad

        return f(p)

    def compute(self, param, full=False):
        y = self.y(param)[:, None]
        rnorm = 1.0 + (y - 1.0) * self._sig[None, :]
        n_masked = int(getattr(self.indata, "nbinsmasked", 0) or 0)
        if full and n_masked:
            rnorm = tf.concat(
                [rnorm, tf.ones([n_masked, self.indata.nproc], dtype=rnorm.dtype)],
                axis=0,
            )
        return rnorm

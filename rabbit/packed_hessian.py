"""Static support plans for full-sample symmetric log-normal Hessians."""

from typing import NamedTuple, Optional

import numpy as np
import tensorflow as tf


def large_enough(nbins, nsyst):
    return nbins >= 4096 and nsyst >= 1024


class Block(NamedTuple):
    start: int
    stop: int
    rows: Optional[tf.Tensor]
    cols: tf.Tensor
    inverse: tf.Tensor

    def select(self, matrix):
        if self.rows is not None:
            matrix = tf.gather(matrix, self.rows)
        return tf.gather(matrix, self.cols, axis=1)

    def expand(self, part):
        # Absent columns point to a single extra zero row and column.
        padded = tf.pad(part, [[0, 1], [0, 1]])
        return tf.gather(tf.gather(padded, self.inverse), self.inverse, axis=1)


def _plan(edges, support, active, baseline):
    """Compare one compact product with separate channel products.

    Charge each expansion the equivalent of 1024 dense rows to discourage
    small products. Only pack when the predicted savings exceed 15%.
    """
    width = support.shape[1]
    best = None
    cost = 0.85 * baseline
    for bounds, masks in (
        ([edges[0], edges[-1]], [support.any(axis=0)]),
        (edges, support),
    ):
        blocks = []
        work = 0
        for lo, hi, mask in zip(bounds, bounds[1:], masks):
            cols = np.flatnonzero(mask)
            rows = np.flatnonzero(active[lo:hi])
            if not len(cols) or not len(rows):
                continue
            work += len(rows) * len(cols) ** 2 + 1024 * width**2
            blocks.append((lo, hi, rows, cols))
        if work < cost:
            best, cost = blocks, work
    if best is None:
        return None
    result = []
    for lo, hi, rows, cols in best:
        inverse = np.full(width, len(cols), np.int32)
        inverse[cols] = np.arange(len(cols))
        result.append(
            Block(
                lo,
                hi,
                None if len(rows) == hi - lo else tf.constant(rows, tf.int32),
                tf.constant(cols, tf.int32),
                tf.constant(inverse),
            )
        )
    return result


def make_plans(logk, norm, edges, active_cols, spans, active_rows):
    """Use process support for residuals and its union for the Jacobian."""
    n, p, s = logk.shape
    union = np.zeros((len(edges) - 1, s), bool)
    processes = {}
    for j in range(p):
        support = np.stack(
            [
                tf.reduce_any(logk[lo:hi, j, :] != 0, axis=0).numpy()
                for lo, hi in zip(edges, edges[1:])
            ]
        )
        union |= support
        if active_cols[j] is not None:
            continue  # already uses a small indexed contraction
        span = spans[j]
        width = span[1] - span[0] if span else s
        rows = len(active_rows[j]) if active_rows[j] is not None else n
        plan = _plan(edges, support, norm[:, j].numpy() != 0, rows * width**2)
        if plan is not None:
            processes[j] = plan
    return processes, _plan(edges, union, np.ones(n, bool), n * s**2)


def add_residual(total, blocks, slopes, weights, proc):
    for block in blocks:
        sl = slice(block.start, block.stop)
        design = block.select(slopes[sl, proc, :])
        w = weights[sl, proc : proc + 1]
        if block.rows is not None:
            w = tf.gather(w, block.rows)
        part = tf.matmul(design, design * w, transpose_a=True)
        total = total + block.expand(part)
    return total


def add_jacobian(total, blocks, jv, jc, wvv, wvc, wcc):
    for block in blocks:
        sl = slice(block.start, block.stop)
        v = block.select(jv[sl])
        if jc is not None:
            c = block.select(jc[sl])
            part = tf.matmul(c, v * wvc[sl, None] + c * wcc[sl, None], transpose_a=True)
            part = part + tf.matmul(
                v, v * wvv[sl, None] + c * wvc[sl, None], transpose_a=True
            )
            del c
        else:
            part = tf.matmul(v, v * wvv[sl, None], transpose_a=True)
        del v
        total = total + block.expand(part)
    return total

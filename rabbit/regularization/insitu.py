import numpy as np
import tensorflow as tf
from wums import logging

from rabbit.regularization.regularizer import Regularizer

logger = logging.child_logger(__name__)

AUX_NAME = "insitu_efficiency_bound"


class InSituEfficiencyBound(Regularizer):
    """Keep the in-situ efficiency scale factors inside the physical region.

    The in-situ method parameterises the data/MC efficiency ratio of each step
    as ``SF = 1 + P(theta)`` with ``P`` a Chebyshev polynomial in (pt, ut) whose
    coefficients are *unconstrained* nuisances. A failing leg then contributes

        f_fail = (1 - eMC * SF) / (1 - eMC),

    so the implied data efficiency ``u = eMC * SF`` must stay below 1: at ``u >=
    1`` the fail probability is negative and the model is undefined, not merely
    disfavoured. Nothing in the likelihood enforces that, and in the corners of
    the pt/ut window -- where little data constrains the polynomial -- the fit
    does walk outside it.

    The penalty is written on the fail factor itself, one-sided:

        P = sum_cells  relu((f_min - f_fail) / w)^2

    rather than on ``u`` against a fixed threshold. Those are not equivalent,
    and the difference matters. A fixed ``u0`` penalises a cell whose *MC*
    efficiency alone already exceeds it: at eMC = 0.9975 and u0 = 0.995 the cell
    pays a penalty before the scale factor has done anything, which is a
    systematic pull on the highest-efficiency regions for no physical reason. On
    a real combined fit 670 of the 754 cells above such a threshold were of
    exactly that kind, with |SF - 1| < 0.005.

    A floor on f_fail is equivalent to the per-cell bound

        u <= 1 - f_min * (1 - eMC),

    which scales with each cell's own headroom: the same f_min leaves a cell at
    eMC = 0.9975 alone until u = 0.99988, while acting on one at eMC = 0.83 from
    u = 0.9915. It also says something interpretable -- the scale factors may not
    suppress a fail category below ``f_min`` of its MC prediction -- which is the
    quantity that actually decides whether the fail regions keep enough events to
    constrain anything. Capping ``u`` at a fixed value left fail factors of 7e-4,
    emptying bins that held thousands of data events.

    A second, looser floor bounds the other side: f_pass = SF >= p_min. Together
    they confine the implied data efficiency to a band strictly inside (0, 1),

        p_min * eMC  <=  u  <=  1 - f_min * (1 - eMC),

    with both margins scaling per cell -- the upper one with the headroom to 1,
    the lower one with eMC itself.

    For the sharp (``smooth == 0``) and rational (``smoothKind="rational"``)
    hinges, the penalty is exactly zero at SF = 1 for any f_min < 1 and
    p_min < 1 (in particular at theta = 0 when the re-linearisation ``offset``
    is zero), since f_fail = f_pass = 1 there, so it never pulls a scale factor
    away from 1. The alternative ``smoothKind="softplus"`` has a nonzero tail
    ``(smooth * ln 2)^2`` at the kink that leaks slightly inside the bound and
    gives a small nonzero gradient at SF = 1. When a nonzero ``offset`` is
    loaded on later iterations, the bound acts on the total scale factor
    ``SF = 1 + offset + coeff_scale * P(theta)``.

    A squared hinge rather than a log barrier, deliberately. A barrier's
    curvature diverges at the boundary, which would wreck the conditioning that
    the trust-region solver depends on; the sharp and rational hinges are
    exactly zero inside the bound (no bias at all where the data constrain the
    SFs) and have bounded curvature outside it. It discourages rather than
    forbids leaving the region -- the histmaker caps the linearisation point as
    a backstop. Like all regularizers, the penalty is multiplied by
    ``exp(2 * tau)`` from ``--regularizationStrength`` (so combining it with
    SVD at nonzero ``tau`` or ``--lCurveScan`` rescales this bound too).

    Each cell's ``u`` depends only on the coefficients of its own
    (step, eta, charge) block, so the penalty's Hessian contribution is block
    diagonal in exactly the blocks the preconditioner discovers on its own.

    The efficiency grid and the polynomial basis evaluated on it are read from
    the ``insitu_efficiency_bound`` auxiliary bundle written alongside the
    datacard, so they cannot drift out of step with the coefficient definitions.
    """

    # u = eMC * (1 + delta * P(theta)) is built from the fitted coefficients
    # and the MC efficiency grid carried in the aux bundle; the predicted
    # yields never enter. Declaring that makes the penalty available to
    # bins-sharded multi-device fits, where no device holds the full yields.
    needs_observables = False

    def __init__(
        self,
        mapping,
        dtype,
        indata=None,
        failFloor=0.05,
        failWidth=0.02,
        passFloor=0.5,
        passWidth=0.1,
        smooth=0.0,
        smoothKind="rational",
    ):
        if indata is None:
            raise ValueError(
                "InSituEfficiencyBound needs the input data to read the "
                f"'{AUX_NAME}' auxiliary bundle"
            )
        aux = getattr(indata, "auxiliary", None) or {}
        if AUX_NAME not in aux:
            raise ValueError(
                f"input file has no '{AUX_NAME}' auxiliary bundle; write it "
                "from setupRabbit with --muonInsituEfficiency"
            )
        bundle = aux[AUX_NAME]

        self.mapping = mapping
        self.dtype = dtype
        self.fail_floor = float(failFloor)
        self.fail_width = float(failWidth)
        self.pass_floor = float(passFloor)
        self.pass_width = float(passWidth)
        self.smooth = float(smooth)
        self.smooth_kind = str(smoothKind)
        if (
            not np.isfinite(self.fail_floor)
            or self.fail_floor < 0.0
            or self.fail_floor >= 1.0
        ):
            raise ValueError(
                f"{AUX_NAME}: failFloor must lie in [0, 1), got {failFloor}"
            )
        if (
            not np.isfinite(self.pass_floor)
            or self.pass_floor < 0.0
            or self.pass_floor >= 1.0
        ):
            raise ValueError(
                f"{AUX_NAME}: passFloor must lie in [0, 1), got {passFloor}"
            )
        if not np.isfinite(self.fail_width) or self.fail_width <= 0.0:
            raise ValueError(f"{AUX_NAME}: failWidth must be positive, got {failWidth}")
        if not np.isfinite(self.pass_width) or self.pass_width <= 0.0:
            raise ValueError(f"{AUX_NAME}: passWidth must be positive, got {passWidth}")
        if not np.isfinite(self.smooth) or self.smooth < 0.0:
            raise ValueError(f"{AUX_NAME}: smooth must be >= 0, got {smooth}")
        if self.smooth_kind not in ("rational", "softplus"):
            raise ValueError(
                f"{AUX_NAME}: unknown smoothKind {smoothKind!r}; "
                "expected 'rational' or 'softplus'"
            )

        required = ("effmc", "basis", "coeff_index", "labels")
        missing_keys = [k for k in required if k not in bundle]
        if missing_keys:
            raise ValueError(
                f"{AUX_NAME}: auxiliary bundle is missing required key(s) {missing_keys}"
            )

        # (n_cells,) MC efficiency, (n_cells, k) basis values and the labels of
        # the coefficients they multiply. k is the widest block (idip uses only
        # the pt coefficients and is zero padded).
        effmc = np.asarray(bundle["effmc"], dtype=np.float64)
        if effmc.ndim != 1:
            raise ValueError(
                f"{AUX_NAME}: effmc must be 1-dimensional, got shape {effmc.shape}"
            )
        if not np.all(np.isfinite(effmc)) or np.any((effmc < 0.0) | (effmc >= 1.0)):
            raise ValueError(
                f"{AUX_NAME}: effmc entries must be finite and satisfy 0 <= effmc < 1"
            )
        n_cells = effmc.shape[0]
        self.effmc = tf.constant(effmc, dtype=dtype)
        # 1 - eMC, the denominator of the fail factor. The bundle clamps eMC to
        # effMC_max < 1, so this is bounded away from zero.
        self.headroom = tf.constant(1.0 - effmc, dtype=dtype)
        self.basis = np.asarray(bundle["basis"], dtype=np.float64)
        raw_coeff_index = np.asarray(bundle["coeff_index"])
        if not np.issubdtype(raw_coeff_index.dtype, np.integer):
            raise ValueError(
                f"{AUX_NAME}: coeff_index must have an integer dtype, "
                f"got {raw_coeff_index.dtype}"
            )
        self.coeff_index = raw_coeff_index.astype(np.int64)
        if self.basis.ndim != 2 or self.coeff_index.ndim != 2:
            raise ValueError(
                f"{AUX_NAME}: basis and coeff_index must be 2-dimensional, "
                f"got {self.basis.shape} and {self.coeff_index.shape}"
            )
        if self.basis.shape != self.coeff_index.shape:
            raise ValueError(
                f"{AUX_NAME}: basis shape {self.basis.shape} does not match "
                f"coeff_index shape {self.coeff_index.shape}"
            )
        if self.basis.shape[0] != n_cells:
            raise ValueError(
                f"{AUX_NAME}: effmc length {n_cells} does not match "
                f"basis cell count {self.basis.shape[0]}"
            )
        if not np.all(np.isfinite(self.basis)):
            raise ValueError(f"{AUX_NAME}: basis contains non-finite values")
        # fit nuisance -> polynomial coefficient. The histmaker folds the
        # variation step into the stored response, so the two differ by it;
        # taking the nuisance for the coefficient evaluates the polynomial
        # orders of magnitude too large and the penalty swamps the likelihood.
        if "coeff_scale" not in bundle:
            logger.warning(
                f"{AUX_NAME}: bundle has no 'coeff_scale'; defaulting to 1.0 "
                "(check that the scale factor nuisance step matches)"
            )
            self.coeff_scale = 1.0
        else:
            cs = np.asarray(bundle["coeff_scale"], dtype=np.float64).ravel()
            if cs.size != 1 or not np.isfinite(cs[0]):
                raise ValueError(
                    f"{AUX_NAME}: coeff_scale must be a finite scalar, got {bundle['coeff_scale']!r}"
                )
            self.coeff_scale = float(cs[0])
        # P(theta_central) per cell: the scale factor the histmaker already
        # applied when it re-linearised. Zero on iteration 0, and absent from
        # bundles written before it existed, so default to zero. Without it the
        # bound is imposed on 1 + delta*P(n) rather than on the total scale
        # factor, i.e. at the wrong point on every iteration after the first.
        offset = bundle.get("offset")
        if offset is not None:
            offset_arr = np.asarray(offset, dtype=np.float64)
            if not np.all(np.isfinite(offset_arr)):
                raise ValueError(f"{AUX_NAME}: offset contains non-finite values")
            if offset_arr.ndim == 0:
                pass
            elif offset_arr.shape == (1,):
                offset_arr = offset_arr.reshape(())
            elif offset_arr.shape != (n_cells,):
                raise ValueError(
                    f"{AUX_NAME}: offset must be a scalar or shape ({n_cells},), "
                    f"got {offset_arr.shape}"
                )
            self.offset = tf.constant(offset_arr, dtype=dtype)
        else:
            self.offset = tf.constant(0.0, dtype=dtype)
        self.labels = [
            x.decode() if isinstance(x, bytes) else str(x) for x in bundle["labels"]
        ]
        if len(self.labels) == 0:
            raise ValueError(f"{AUX_NAME}: labels must be non-empty")
        if self.coeff_index.size > 0 and (
            int(self.coeff_index.min()) < 0
            or int(self.coeff_index.max()) >= len(self.labels)
        ):
            raise ValueError(
                f"{AUX_NAME}: coeff_index entries must lie in [0, {len(self.labels)}), "
                f"got range [{int(self.coeff_index.min())}, {int(self.coeff_index.max())}]"
            )
        self.param_index = None
        self.basis_tf = None
        self.design = None
        self._slice_start = None
        self._slice_stop = None
        self._sorted_pos_np = None
        self._grouped = None

    def set_expectations(self, initial_params, initial_observables, parms=None):
        """Resolve the coefficient names against the current parameter layout.

        Positions are re-resolved here rather than cached from construction:
        the fitter can swap in a different ParamModel mid-session, which
        reorders the parameter vector.
        """
        found = self.resolve_indices(parms, self.labels, who=type(self).__name__)
        positions = np.array([found[name] for name in self.labels], dtype=np.int64)
        n_coeff = len(self.labels)

        # Sort parameters by their position in the full parameter vector so
        # contiguous parameter blocks can be extracted with a plain slice
        # instead of an index gather / segment-sum adjoint.
        order = np.argsort(positions)
        sorted_pos = positions[order]
        inv_order = np.empty_like(order)
        inv_order[order] = np.arange(n_coeff, dtype=np.int64)

        is_contig = (n_coeff > 0) and bool(np.all(np.diff(sorted_pos) == 1))
        if is_contig:
            self._slice_start = int(sorted_pos[0])
            self._slice_stop = int(sorted_pos[-1]) + 1
            self.param_index = None
        else:
            self._slice_start = None
            self._slice_stop = None
            self.param_index = tf.constant(sorted_pos, dtype=tf.int32)
        self._sorted_pos_np = sorted_pos

        # Remap coeff_index into sorted-coefficient coordinates [0, n_coeff).
        ci_remapped = inv_order[self.coeff_index]
        n_cells, k = ci_remapped.shape

        # Group cells sharing the same active coefficient set into a compact
        # [G, max_c, max_k] tensor with a gather-only two-way adjoint (avoiding
        # both float64 atomic scatters and a large dense [n_cells, n_coeff]
        # matrix). Fall back to a dense design matrix for small or highly
        # overlapping layouts.
        groups = {}
        for c_idx in range(n_cells):
            # Sum duplicate coefficient indices within the row and skip exact-zero
            # basis entries (e.g. idip padding) so zero-weighted padding indices
            # cannot create spurious cross-block coupling or force dense fallback.
            acc = {}
            for col, val in zip(ci_remapped[c_idx], self.basis[c_idx]):
                v = float(val)
                if v == 0.0:
                    continue
                col_i = int(col)
                acc[col_i] = acc.get(col_i, 0.0) + v
            key = tuple(sorted(j for j, v in acc.items() if v != 0.0))
            groups.setdefault(key, []).append((c_idx, [acc[j] for j in key]))

        G = len(groups)
        max_c = max((len(v) for v in groups.values()), default=0)
        max_k = max((len(k_t) for k_t in groups.keys()), default=0)

        # Inverse mapping: for each coefficient j, list of flat (g*max_k + l) slots
        coeff_slots = [[] for _ in range(n_coeff)]
        for g_idx, key in enumerate(groups.keys()):
            for l_idx, j in enumerate(key):
                coeff_slots[j].append(g_idx * max_k + l_idx)
        max_deg = max((len(s) for s in coeff_slots), default=0)

        use_grouped = (
            G > 0
            and max_c > 0
            and max_k > 0
            and max_deg <= 64
            and (G * max_c * max_k) < (n_cells * n_coeff * 0.5)
        )

        if use_grouped:
            B_grp = np.zeros((G, max_c, max_k), dtype=np.float64)
            grp_coeff_idx = np.zeros((G, max_k), dtype=np.int32)
            mask_grp = np.zeros((G, max_c), dtype=bool)
            effmc_np = self.effmc.numpy()
            headroom_np = self.headroom.numpy()
            offset_np = (
                self.offset.numpy()
                if self.offset.shape.rank > 0
                else np.full(n_cells, float(self.offset.numpy()), dtype=np.float64)
            )
            effmc_grp = np.zeros((G, max_c), dtype=np.float64)
            headroom_grp = np.ones((G, max_c), dtype=np.float64)
            offset_grp = np.zeros((G, max_c), dtype=np.float64)

            for g_idx, (key, entries) in enumerate(groups.items()):
                grp_coeff_idx[g_idx, : len(key)] = key
                for local_c, (c_idx, bvals) in enumerate(entries):
                    B_grp[g_idx, local_c, : len(key)] = bvals
                    mask_grp[g_idx, local_c] = True
                    effmc_grp[g_idx, local_c] = effmc_np[c_idx]
                    headroom_grp[g_idx, local_c] = headroom_np[c_idx]
                    offset_grp[g_idx, local_c] = offset_np[c_idx]

            inv_slots = np.zeros((n_coeff, max_deg), dtype=np.int32)
            inv_mask = np.zeros((n_coeff, max_deg), dtype=np.float64)
            for j, slots in enumerate(coeff_slots):
                if slots:
                    inv_slots[j, : len(slots)] = slots
                    inv_mask[j, : len(slots)] = 1.0

            self._grouped = {
                "B": tf.constant(B_grp, dtype=self.dtype),
                "grp_coeff_idx": tf.constant(grp_coeff_idx, dtype=tf.int32),
                "grp_coeff_idx_np": grp_coeff_idx,
                "grp_k_lens": np.array(
                    [len(key) for key in groups.keys()], dtype=np.int32
                ),
                "inv_slots": tf.constant(inv_slots, dtype=tf.int32),
                "inv_mask": tf.constant(inv_mask, dtype=self.dtype),
                "mask": tf.constant(mask_grp, dtype=tf.bool),
                "effmc": tf.constant(effmc_grp, dtype=self.dtype),
                "headroom": tf.constant(headroom_grp, dtype=self.dtype),
                "offset": tf.constant(offset_grp, dtype=self.dtype),
                "G": G,
                "max_k": max_k,
                "n_coeff": n_coeff,
            }
            self.design = None
            logger.debug(
                f"in-situ bound: compact grouped basis {(G, max_c, max_k)} "
                f"({B_grp.nbytes / 1024**2:.1f} MiB, max_deg={max_deg}, "
                f"contiguous={is_contig}), replacing dense {(n_cells, n_coeff)} "
                f"({n_cells * n_coeff * 8 / 1024**3:.2f} GiB)"
            )
        else:
            design = np.zeros((n_cells, n_coeff), dtype=np.float64)
            rows = np.repeat(np.arange(n_cells), k)
            np.add.at(design, (rows, ci_remapped.ravel()), self.basis.ravel())
            self.design = tf.constant(design, dtype=self.dtype)
            self._grouped = None
            msg = (
                f"in-situ bound: dense design {design.shape} "
                f"({design.nbytes / 1024**3:.2f} GiB, contiguous={is_contig})"
            )
            if design.nbytes > 100 * 1024**2:
                logger.warning(msg)
            else:
                logger.debug(msg)
        self.basis_tf = None

    def _hinge(self, x):
        """Squared hinge on ``x``, optionally smoothed through the kink.

        relu(x)^2 has a *discontinuous* second derivative: curvature 2 above the
        kink and exactly 0 below it. The preconditioner whitens the Hessian for
        one set of violating cells, and every cell that crosses the kink as the
        fit descends changes that Hessian abruptly -- so the transform stops
        matching the problem, which is an active-set problem being handed to a
        smooth trust-region solver.

        ``smooth`` replaces it with x^3/(x + smooth), which is still exactly zero
        for x <= 0 (no bias where the bound is satisfied), agrees with x^2 once
        x >> smooth, and has continuous value, gradient and curvature at the
        kink -- all three vanish as x -> 0+. Curvature stays bounded, unlike a
        log barrier.
        """
        if self.smooth <= 0.0:
            return tf.square(tf.nn.relu(x))
        if self.smooth_kind == "softplus":
            # the textbook smoothing, but softplus(0) = ln2, so it leaks a
            # penalty of (smooth*ln2)^2 where the bound is satisfied and decays
            # only exponentially below the kink -- the bias the hinge was chosen
            # to avoid, reintroduced at a smaller scale
            return tf.square(self.smooth * tf.math.softplus(x / self.smooth))
        r = tf.nn.relu(x)
        return r * r * r / (r + self.smooth)

    def _hinge_d2(self, x):
        """Exact second derivative d^2/dx^2 of ``_hinge(x)``."""
        if self.smooth <= 0.0:
            return tf.where(x > 0.0, tf.constant(2.0, dtype=x.dtype), tf.zeros_like(x))
        if self.smooth_kind == "softplus":
            s = tf.constant(self.smooth, dtype=x.dtype)
            u = x / s
            sig = tf.math.sigmoid(u)
            sp = tf.math.softplus(u)
            # d/dx [ (s * sp)^2 ] = 2 s * sp * sig
            # d^2/dx^2 = 2 * (sig^2 + sp * sig * (1 - sig))
            return 2.0 * (sig * sig + sp * sig * (1.0 - sig))
        s = tf.constant(self.smooth, dtype=x.dtype)
        r = tf.nn.relu(x)
        denom = r + s
        d2 = 2.0 * r * (r * r + 3.0 * r * s + 3.0 * s * s) / (denom * denom * denom)
        return tf.where(x > 0.0, d2, tf.zeros_like(x))

    def _extract_theta(self, params):
        """Extract the sorted efficiency coefficients from the full parameter vector."""
        if self._slice_start is not None:
            return params[self._slice_start : self._slice_stop]
        return self._gather_dense_grad(params)

    def _gather_dense_grad(self, params):
        """Gather the per-cell coefficients with a *dense* gradient.

        tf.gather's gradient is an IndexedSlices, and the fitter's parameter
        vector is a concat of the POI, model-nuisance and theta blocks.
        Scattering an IndexedSlices back into a block that happens to be empty
        aborts the XLA compilation of the loss with "Scatter dimension 0 is of
        size zero", so the minimizer dies on its first call. Summing densely up
        front avoids the scatter entirely and touches exactly the same entries.
        """
        index = self.param_index

        @tf.custom_gradient
        def op(p):
            def grad(dy):
                return tf.math.unsorted_segment_sum(
                    tf.reshape(dy, [-1]), tf.reshape(index, [-1]), tf.size(p)
                )

            return tf.gather(p, index), grad

        return op(params)

    def _gather_group_theta(self, theta):
        """Gather theta -> [G, max_k] with a scatter-free gather-reduce adjoint
        (recursive custom gradient keeps second-order HVPs gather-only)."""
        grp = self._grouped
        fwd_idx = grp["grp_coeff_idx"]
        inv_slots = grp["inv_slots"]
        inv_mask = grp["inv_mask"]

        @tf.custom_gradient
        def fwd_op(th):
            def bwd(dy):
                return bwd_op(dy)

            return tf.gather(th, fwd_idx), bwd

        @tf.custom_gradient
        def bwd_op(dy):
            flat = tf.reshape(dy, [-1])
            out = tf.reduce_sum(tf.gather(flat, inv_slots) * inv_mask, axis=1)

            def bwd2(dth):
                return fwd_op(dth)

            return out, bwd2

        return fwd_op(theta)

    def compute_nll_penalty(self, params, observables=None):
        if self._grouped is None and self.design is None:
            raise RuntimeError(
                "InSituEfficiencyBound.set_expectations() must run before the "
                "penalty is evaluated"
            )
        theta = self._extract_theta(params)  # (n_coeff,)
        if self._grouped is not None:
            grp = self._grouped
            theta_g = self._gather_group_theta(theta)  # (G, max_k)
            pol = tf.einsum("gck,gk->gc", grp["B"], theta_g)  # (G, max_c)
            sf = 1.0 + grp["offset"] + self.coeff_scale * pol
            u = grp["effmc"] * sf
            f_fail = (1.0 - u) / grp["headroom"]
            mask = grp["mask"]
            h_fail = self._hinge((self.fail_floor - f_fail) / self.fail_width)
            penalty = tf.reduce_sum(tf.where(mask, h_fail, tf.zeros_like(h_fail)))
            if self.pass_floor > 0.0:
                h_pass = self._hinge((self.pass_floor - sf) / self.pass_width)
                penalty = penalty + tf.reduce_sum(
                    tf.where(mask, h_pass, tf.zeros_like(h_pass))
                )
            return penalty

        pol = tf.linalg.matvec(self.design, theta)  # (n_cells,)
        sf = 1.0 + self.offset + self.coeff_scale * pol
        u = self.effmc * sf
        # f_fail goes negative once u passes 1, so the same expression covers
        # both "too small a fail probability" and "no fail probability at all"
        f_fail = (1.0 - u) / self.headroom
        penalty = tf.reduce_sum(
            self._hinge((self.fail_floor - f_fail) / self.fail_width)
        )

        if self.pass_floor > 0.0:
            # The other side of the physical region. Only f_fail was bounded, so
            # nothing stopped the scale factor collapsing towards zero
            # efficiency except the helper's hard throw at 1 + P <= 0 -- a cliff
            # rather than a bound, which is why the curves drop sharply in
            # places. f_pass = SF is the pass-side counterpart of f_fail.
            #
            # Unlike the fail floor this is a smoothness guard, not a
            # requirement: the pass category is where the statistics are, so
            # nothing is being emptied. Keep it loose enough to catch only
            # pathology.
            f_pass = sf
            penalty += tf.reduce_sum(
                self._hinge((self.pass_floor - f_pass) / self.pass_width)
            )
        return penalty

    def compute_nll_penalty_hessian(self, params, n_out=None):
        """Exact analytical Hessian of ``compute_nll_penalty(params)`` w.r.t. ``params[:n_out]``.

        Expects the physical parameter vector (``fitter.get_x()``). Does not
        include the outer ``exp(2 * tau)`` scale factor and does not mask frozen
        parameter rows or columns; callers must apply both.
        """
        if self._grouped is None and self.design is None:
            raise RuntimeError(
                "InSituEfficiencyBound.set_expectations() must run before the "
                "penalty Hessian is evaluated"
            )
        npar = int(params.shape[0]) if n_out is None else int(n_out)
        dtype = self.dtype
        theta = self._extract_theta(params)

        if self._grouped is not None:
            grp = self._grouped
            theta_g = self._gather_group_theta(theta)  # (G, max_k)
            pol = tf.einsum("gck,gk->gc", grp["B"], theta_g)  # (G, max_c)
            sf = 1.0 + grp["offset"] + self.coeff_scale * pol
            u = grp["effmc"] * sf
            f_fail = (1.0 - u) / grp["headroom"]
            z_fail = (self.fail_floor - f_fail) / self.fail_width
            a_fail = (grp["effmc"] * self.coeff_scale) / (
                grp["headroom"] * self.fail_width
            )
            w_cell = (a_fail * a_fail) * self._hinge_d2(z_fail)
            if self.pass_floor > 0.0:
                z_pass = (self.pass_floor - sf) / self.pass_width
                a_pass = self.coeff_scale / self.pass_width
                w_cell = w_cell + (a_pass * a_pass) * self._hinge_d2(z_pass)
            w_cell = tf.where(grp["mask"], w_cell, tf.zeros_like(w_cell))

            # Per-group [G, max_k, max_k] Hessian blocks
            B = grp["B"]
            H_g = tf.matmul(B, B * w_cell[:, :, None], transpose_a=True)
            H_g_np = H_g.numpy()

            # Assemble compact blocks on CPU to avoid GPU float64 atomic scatter
            pos_np = self._sorted_pos_np
            g_idx_np = grp["grp_coeff_idx_np"]
            g_klens = grp["grp_k_lens"]
            if self._slice_start is not None and self._slice_stop <= npar:
                n_c = grp["n_coeff"]
                H_sub = np.zeros((n_c, n_c), dtype=np.float64)
                for g in range(grp["G"]):
                    kg = int(g_klens[g])
                    ids = g_idx_np[g, :kg]
                    H_sub[np.ix_(ids, ids)] += H_g_np[g, :kg, :kg]
                pad_lo = self._slice_start
                pad_hi = npar - self._slice_stop
                H_sub_tf = tf.constant(H_sub, dtype=dtype)
                if pad_lo == 0 and pad_hi == 0:
                    return H_sub_tf
                return tf.pad(H_sub_tf, [[pad_lo, pad_hi], [pad_lo, pad_hi]])
            H_full = np.zeros((npar, npar), dtype=np.float64)
            for g in range(grp["G"]):
                kg = int(g_klens[g])
                p_ids = pos_np[g_idx_np[g, :kg]]
                keep = p_ids < npar
                if np.any(keep):
                    kept = p_ids[keep]
                    blk = H_g_np[g, :kg, :kg][np.ix_(keep, keep)]
                    H_full[np.ix_(kept, kept)] += blk
            return tf.constant(H_full, dtype=dtype)

        # Dense fallback
        pol = tf.linalg.matvec(self.design, theta)
        sf = 1.0 + self.offset + self.coeff_scale * pol
        u = self.effmc * sf
        f_fail = (1.0 - u) / self.headroom
        z_fail = (self.fail_floor - f_fail) / self.fail_width
        a_fail = (self.effmc * self.coeff_scale) / (self.headroom * self.fail_width)
        w_cell = (a_fail * a_fail) * self._hinge_d2(z_fail)
        if self.pass_floor > 0.0:
            z_pass = (self.pass_floor - sf) / self.pass_width
            a_pass = self.coeff_scale / self.pass_width
            w_cell = w_cell + (a_pass * a_pass) * self._hinge_d2(z_pass)

        active = w_cell > 0.0
        D_act = tf.boolean_mask(self.design, active)
        w_act = tf.boolean_mask(w_cell, active)
        H_sub_tf = tf.matmul(D_act, D_act * w_act[:, None], transpose_a=True)
        if self._slice_start is not None and self._slice_stop <= npar:
            pad_lo = self._slice_start
            pad_hi = npar - self._slice_stop
            if pad_lo == 0 and pad_hi == 0:
                return H_sub_tf
            return tf.pad(H_sub_tf, [[pad_lo, pad_hi], [pad_lo, pad_hi]])
        H_full = np.zeros((npar, npar), dtype=np.float64)
        pos_np = self._sorted_pos_np
        keep = pos_np < npar
        if np.any(keep):
            kept = pos_np[keep]
            H_sub_np = H_sub_tf.numpy()[np.ix_(keep, keep)]
            H_full[np.ix_(kept, kept)] = H_sub_np
        return tf.constant(H_full, dtype=dtype)

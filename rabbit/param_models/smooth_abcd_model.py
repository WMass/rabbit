"""
SmoothABCD background estimation param model.

Like ABCD, but the per-bin free parameters along one nominated smoothing axis
are replaced by an exponential Chebyshev polynomial:

    val_X(x) = exp(p_0·T_0(x̃) + p_1·T_1(x̃) + p_2·T_2(x̃) + ...)

where T_k is the Chebyshev polynomial of the first kind and x̃ is the bin
centre linearly rescaled so the smoothing axis edges [x_min, x_max] map to
[-1, +1].  This matches the basis used by the WRemnants spectrum regressor,
so pre-computed coefficients can be loaded directly as initial values.

This reduces parameters from 3·n_bins to 3·n_outer·(order+1), where
n_outer is the number of bins along the remaining (non-smooth) axes.
"""

import itertools

import numpy as np
import tensorflow as tf

from rabbit.param_models.abcd_model import (
    _assemble_abcd_rnorm,
    _build_abcd_column_plan,
    _get_global_indices,
)
from rabbit.param_models.param_model import ParamModel


class SmoothABCD(ParamModel):
    """
    Smooth ABCD background estimation model.

    Regions A, B, C have free parameters that follow an exponential polynomial
    along the smoothing axis; region D is derived as ``d = a·c/b`` (default,
    ``yield_correction=False``) or ``d = a·c/b · mc_factor_D`` with
    ``mc_factor_D = norm_A · norm_C / (norm_B · norm_D)`` when
    ``yield_correction=True``. See ABCD docstring for the rnorm-vs-yield
    discussion.

    Parameters are pure model nuisances (npoi=0, npou=3·n_outer·(order+1)).

    CLI syntax:
        --paramModel SmoothABCD <axis> [order:N | params:<src>] [yieldCorrection:0|1] <process> \\
                     <ch_A> [ax:val ...] <ch_B> [ax:val ...] \\
                     <ch_C> [ax:val ...] <ch_D> [ax:val ...]
    where ``yieldCorrection:0`` is the default; pass ``yieldCorrection:1`` to
    enable the yield-level form.

    To load starting coefficients and their stored polynomial order, use
    ``params:<path>`` instead of ``order:N``. For example, with a background
    process named ``Fake`` and four channels named ``A`` through ``D``::

        --paramModel SmoothABCD pt params:params.hdf5 Fake A B C D

    Use ``params:aux:<name>`` to read a bundle from the fit input instead.

    Python constructor:
        SmoothABCD(indata, "pt", "nonprompt",
                   channel_A={"ch_fakes": {"iso": 0}},
                   channel_B={"ch_fakes": {"iso": 1}},
                   channel_C={"ch_C": {}},
                   channel_D={"ch_D": {}},
                   order=1)
    """

    def __init__(
        self,
        indata,
        smoothing_axis,
        abcd_process,
        channel_A,
        channel_B,
        channel_C,
        channel_D,
        order=1,
        yield_correction=False,
        initial_params=None,
        **kwargs,
    ):
        """
        Args:
            indata: FitInputData instance.
            smoothing_axis: name of the axis to parameterise smoothly.
            abcd_process: name of the background process (str).
            channel_A/B/C/D: dicts {ch_name: {axis_name: bin_idx, ...}}.
            order: polynomial degree in the exponent (default 1 = log-linear).
            yield_correction: if True, multiply ``rnorm_D`` by ``mc_factor_D``
                to enforce the ABCD relation on yields for arbitrary MC
                templates. Default False.
        """
        if order < 0:
            raise ValueError(
                f"SmoothABCD polynomial order must be nonnegative, got {order}"
            )

        self.indata = indata
        self.order = order
        self.yield_correction = yield_correction

        # Validate process
        proc_name = (
            abcd_process.encode() if isinstance(abcd_process, str) else abcd_process
        )
        if proc_name not in indata.procs:
            raise ValueError(
                f"Process '{abcd_process}' not found. Available: {list(indata.procs)}"
            )
        proc_idx = int(np.where(np.array(indata.procs) == proc_name)[0][0])

        # Build outer × smooth index structure for each region
        # outer_global_indices[region] = list of length n_outer,
        #   each entry is an array of n_smooth global flat indices
        outer_global_indices = {}
        outer_axes_by_region = {}
        smooth_ax_A = None
        outer_axes_A = None

        for region, ch_dict in zip(
            "ABCD", [channel_A, channel_B, channel_C, channel_D]
        ):
            ch_name, axis_sel = next(iter(ch_dict.items()))
            axes = indata.channel_info[ch_name]["axes"]

            # Free axes after the fixed axis selections
            remaining = [a for a in axes if a.name not in axis_sel]

            smooth_ax = next((a for a in remaining if a.name == smoothing_axis), None)
            if smooth_ax is None:
                raise ValueError(
                    f"Smoothing axis '{smoothing_axis}' not found among free axes "
                    f"of channel '{ch_name}' for region {region}. "
                    f"Free axes: {[a.name for a in remaining]}"
                )

            outer_axes = [a for a in remaining if a.name != smoothing_axis]
            outer_by_name = {a.name: a for a in outer_axes}
            if len(outer_by_name) != len(outer_axes):
                raise ValueError(f"Region {region} has duplicate outer axis names")

            if region == "A":
                smooth_ax_A = smooth_ax
                outer_axes_A = outer_axes
            else:
                if not (
                    np.array_equal(smooth_ax.edges, smooth_ax_A.edges)
                    and np.array_equal(smooth_ax.centers, smooth_ax_A.centers)
                ):
                    raise ValueError(
                        f"Smoothing axis {smoothing_axis!r} in region {region} "
                        "has different bin edges or centers from region A"
                    )

                expected_names = [a.name for a in outer_axes_A]
                if set(outer_by_name) != set(expected_names):
                    raise ValueError(
                        f"Region {region} has outer axes {list(outer_by_name)}; "
                        f"region A has {expected_names}"
                    )
                outer_axes = [outer_by_name[name] for name in expected_names]
                for reference, axis in zip(outer_axes_A, outer_axes):
                    if axis.size != reference.size or any(
                        axis.bin(i) != reference.bin(i) for i in range(reference.size)
                    ):
                        raise ValueError(
                            f"Outer axis {axis.name!r} in region {region} "
                            "has different binning from region A"
                        )
            outer_axes_by_region[region] = outer_axes

            # For each outer-bin combination, gather the n_smooth global indices
            # (smooth axis is left free → _get_global_indices returns n_smooth values)
            region_outer_indices = []
            for outer_combo in itertools.product(*[range(a.size) for a in outer_axes]):
                extended_sel = dict(axis_sel)
                for ax, idx in zip(outer_axes, outer_combo):
                    extended_sel[ax.name] = idx
                region_outer_indices.append(
                    _get_global_indices(indata, {ch_name: extended_sel})
                )

            outer_global_indices[region] = region_outer_indices

        n_smooth = smooth_ax_A.size
        n_outer = len(outer_global_indices["A"])
        self.n_outer = n_outer
        self.n_smooth = n_smooth

        for region in "BCD":
            if len(outer_global_indices[region]) != n_outer:
                raise ValueError(
                    f"Region {region} has {len(outer_global_indices[region])} outer bins, "
                    f"expected {n_outer}"
                )

        # Chebyshev basis matrix from bin centres of the smooth axis.
        # x̃ ∈ [-1, 1] with the axis edges mapped to the interval endpoints,
        # matching the WRemnants spectrum regressor's transform_chebyshev.
        x_centers = np.array(smooth_ax_A.centers)
        edges = np.array(smooth_ax_A.edges)
        x_min, x_max = float(edges[0]), float(edges[-1])
        x_cheby = (
            2.0 * (x_centers - x_min) / (x_max - x_min) - 1.0
            if x_max > x_min
            else np.zeros_like(x_centers)
        )
        # basis[k, s] = T_k(x_cheby[s]),  shape [order+1, n_smooth]
        basis = np.zeros((order + 1, n_smooth))
        basis[0, :] = 1.0
        if order >= 1:
            basis[1, :] = x_cheby
        for k in range(2, order + 1):
            basis[k, :] = 2.0 * x_cheby * basis[k - 1, :] - basis[k - 2, :]
        self.basis = tf.constant(basis, dtype=indata.dtype)

        # MC correction factor for region D, shape [n_outer * n_smooth]
        norm_dense = tf.sparse.to_dense(indata.norm) if indata.sparse else indata.norm
        norm_proc = tf.cast(norm_dense[:, proc_idx], dtype=indata.dtype)

        def _gather_flat(region_outer_idx):
            return tf.gather(norm_proc, np.concatenate(region_outer_idx))

        mc_A = _gather_flat(outer_global_indices["A"])
        mc_B = _gather_flat(outer_global_indices["B"])
        mc_C = _gather_flat(outer_global_indices["C"])
        mc_D = _gather_flat(outer_global_indices["D"])

        mc_B_safe = tf.where(mc_B == 0.0, tf.ones_like(mc_B), mc_B)
        mc_D_safe = tf.where(mc_D == 0.0, tf.ones_like(mc_D), mc_D)
        self.mc_factor_D = mc_A * mc_C / (mc_B_safe * mc_D_safe)

        # Scatter indices in [bin, proc] format, ordered outer × smooth
        def _build_scatter_idx(region_outer_idx):
            return [
                [int(region_outer_idx[m][s]), proc_idx]
                for m in range(n_outer)
                for s in range(n_smooth)
            ]

        self._idx = {r: _build_scatter_idx(outer_global_indices[r]) for r in "ABCD"}

        # Per-region activity flags for non-full mode
        self._active_nonfull = {
            r: bool(
                all(
                    int(outer_global_indices[r][m][s]) < indata.nbins
                    for m in range(n_outer)
                    for s in range(n_smooth)
                )
            )
            for r in "ABCD"
        }

        self._proc_idx = proc_idx
        self._column_plan = _build_abcd_column_plan(
            indata,
            proc_idx,
            {"A": channel_A, "B": channel_B, "C": channel_C, "D": channel_D},
            self._active_nonfull,
            self._idx,
            smoothing_axis=smoothing_axis,
        )

        # Parameter names: region × outer_bin × poly_coeff
        names = []
        for region, ch_dict in zip("ABC", [channel_A, channel_B, channel_C]):
            ch_name, _ = next(iter(ch_dict.items()))
            outer_axes = outer_axes_by_region[region]
            combos = list(itertools.product(*[range(a.size) for a in outer_axes])) or [
                ()
            ]
            for outer_combo in combos:
                if outer_axes:
                    outer_label = "_".join(
                        f"{a.name}{i}" for a, i in zip(outer_axes, outer_combo)
                    )
                else:
                    outer_label = "outer0"
                for k in range(order + 1):
                    names.append(
                        f"{abcd_process}_{ch_name}_{region}_{outer_label}_poly{k}".encode()
                    )

        # Model attributes
        self.npoi = 0
        self.npou = 3 * n_outer * (order + 1)
        self.params = np.array(names)
        self.is_linear = False
        self.allowNegativeParam = False
        # Default: all coefficients 0 → exp(0) = 1 (MC template as starting point)
        if initial_params is None:
            self.xparamdefault = tf.zeros([self.nparams], dtype=indata.dtype)
        else:
            initial_params = np.asarray(initial_params)
            expected_shape = (self.nparams,)
            if initial_params.shape != expected_shape:
                raise ValueError(
                    f"Initial SmoothABCD params have shape {initial_params.shape}; "
                    f"expected {expected_shape}."
                )
            self.xparamdefault = tf.constant(initial_params, dtype=indata.dtype)

    @classmethod
    def parse_args(cls, indata, *args, **kwargs):
        """Parse CLI arguments for SmoothABCD.

        Syntax:
            --paramModel SmoothABCD <axis> [order:N | params:<src>] [yieldCorrection:0|1] <process> \\
                         <ch_A> [ax:val ...] <ch_B> [ax:val ...] \\
                         <ch_C> [ax:val ...] <ch_D> [ax:val ...]
        ``yieldCorrection`` defaults to 0 (no MC factor); pass
        ``yieldCorrection:1`` to enable the yield-level form.
        """
        if len(args) < 6:
            raise ValueError(
                "SmoothABCD expects: axis [order:N | params:<src>] [yieldCorrection:0|1] process "
                "ch_A [ax:val ...] ch_B [ax:val ...] ch_C [ax:val ...] ch_D [ax:val ...]"
            )
        tokens = list(args)
        smoothing_axis = tokens.pop(0)

        order = 1
        initial_params = None
        if tokens and tokens[0].startswith("params:"):
            from .smooth_extended_abcd_model import resolve_params_token

            initial_params, params_order = resolve_params_token(tokens.pop(0), indata)
            if params_order is not None:
                order = params_order
        elif tokens and tokens[0].startswith("order:"):
            order = int(tokens.pop(0).split(":", 1)[1])
        if tokens and tokens[0].startswith(("order:", "params:")):
            raise ValueError(
                "SmoothABCD: specify either order:N or params:<src>, not both"
            )

        yield_correction = False
        if tokens and tokens[0].startswith("yieldCorrection:"):
            yield_correction = bool(int(tokens.pop(0).split(":", 1)[1]))

        if not tokens:
            raise ValueError("SmoothABCD: expected process name after axis/order")
        process = tokens.pop(0)

        def _parse_one_region(tokens, region_name):
            if not tokens or ":" in tokens[0]:
                raise ValueError(
                    f"Expected channel name for region {region_name}, "
                    f"got '{tokens[0] if tokens else '<end>'}'"
                )
            ch_name = tokens.pop(0)
            axis_sel = {}
            while tokens and ":" in tokens[0]:
                ax, val = tokens.pop(0).split(":", 1)
                axis_sel[ax] = int(val)
            return {ch_name: axis_sel}

        channel_A = _parse_one_region(tokens, "A")
        channel_B = _parse_one_region(tokens, "B")
        channel_C = _parse_one_region(tokens, "C")
        channel_D = _parse_one_region(tokens, "D")

        if tokens:
            raise ValueError(f"Unexpected extra arguments after channel_D: {tokens}")

        return cls(
            indata,
            smoothing_axis,
            process,
            channel_A,
            channel_B,
            channel_C,
            channel_D,
            order=order,
            yield_correction=yield_correction,
            initial_params=initial_params,
            **kwargs,
        )

    def compute(self, param, full=False):
        """Compute per-bin, per-process yield scale factors.

        Args:
            param: 1D tensor of length 3 * n_outer * (order+1).
            full: if True return [nbinsfull, nproc]; else [nbins, nproc].
        """
        # Batched Chebyshev evaluation for regions A, B, C: [3, n_outer, n_smooth]
        params_all = tf.reshape(param, [3 * self.n_outer, self.order + 1])
        vals_all = tf.reshape(
            tf.exp(tf.matmul(params_all, self.basis)), [3, self.n_outer * self.n_smooth]
        )
        a_flat, b_flat, c_flat = vals_all[0], vals_all[1], vals_all[2]

        b_safe = tf.where(b_flat == 0.0, tf.ones_like(b_flat) * 1e-10, b_flat)
        d_flat = a_flat * c_flat / b_safe
        if self.yield_correction:
            d_flat = d_flat * self.mc_factor_D

        nbins = self.indata.nbinsfull if full else self.indata.nbins
        plan = self._column_plan[bool(full)]
        if plan is not None:
            return _assemble_abcd_rnorm(
                plan,
                {"A": a_flat, "B": b_flat, "C": c_flat, "D": d_flat},
                nbins,
                self.indata.nproc,
                self._proc_idx,
                self.indata.dtype,
            )

        rnorm = tf.ones([nbins, self.indata.nproc], dtype=self.indata.dtype)

        # Python-level control flow resolved at @tf.function trace time
        indices = []
        updates = []
        for region, vals in [
            ("A", a_flat),
            ("B", b_flat),
            ("C", c_flat),
            ("D", d_flat),
        ]:
            active = True if full else self._active_nonfull[region]
            if active:
                indices.extend(self._idx[region])
                updates.append(vals)

        if indices:
            rnorm = tf.tensor_scatter_nd_update(
                rnorm,
                tf.constant(indices, dtype=tf.int64),
                tf.concat(updates, axis=0),
            )
        return rnorm

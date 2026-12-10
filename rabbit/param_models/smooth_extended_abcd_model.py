"""
SmoothExtendedABCD background estimation param model.

Like ExtendedABCD, but the per-bin free parameters along one nominated smoothing
axis are replaced by an exponential Chebyshev polynomial:

    val_X(x) = exp(p_0·T_0(x̃) + p_1·T_1(x̃) + p_2·T_2(x̃) + ...)

where T_k is the Chebyshev polynomial of the first kind and x̃ is the bin
centre linearly rescaled so the smoothing axis edges [x_min, x_max] map to
[-1, +1].  This matches the basis used by the WRemnants spectrum regressor,
so pre-computed coefficients can be loaded directly as initial values.

This applies to all five free-parameter regions (A, B, C, Ax, Bx), reducing
parameters from 5·n_bins to 5·n_outer·(order+1).

             y=signal    y=sideband
x=extra-sideband:  Ax        Bx
x=sideband:         A         B
x=signal:           C         D  ← predicted

D = C * Ax * B² / (Bx * A²)
"""

import itertools

import numpy as np
import tensorflow as tf

from rabbit.auxiliary import read_initial_params
from rabbit.param_models.abcd_model import (
    _assemble_abcd_rnorm,
    _build_abcd_column_plan,
    _get_global_indices,
)
from rabbit.param_models.param_model import ParamModel


def resolve_params_token(token, indata):
    """Resolve a ``params:<spec>`` CLI token into ``(initial_params, order)``.

    Supported specs:

    * ``aux:<name>`` — an auxiliary bundle carried in the fit input file itself
      (see :mod:`rabbit.auxiliary`), i.e. values shipped by whatever wrote the
      datacard, guaranteed to match its binning;
    * anything else — a path to a standalone ``.hdf5``/``.h5`` file (datasets
      ``params`` and ``order``) or to a ``.npz``-style file readable by
      ``np.load``.
    """
    spec = token.split(":", 1)[1]

    if spec.startswith("aux:"):
        name = spec.split(":", 1)[1]
        initial_params, order = read_initial_params(indata, name)
        if initial_params is None:
            available = sorted(getattr(indata, "auxiliary", {}))
            raise ValueError(
                f"No auxiliary bundle '{name}' in the input file. Available: {available}"
            )
        return initial_params, order

    if spec.endswith(".hdf5") or spec.endswith(".h5"):
        import h5py

        with h5py.File(spec, mode="r") as f:
            return f["params"][...], int(f["order"][()])

    d = np.load(spec)
    return d["params"], int(d["order"])


class SmoothExtendedABCD(ParamModel):
    """
    Smooth ExtendedABCD background estimation model with 6 regions.

    Regions A, B, C, Ax, Bx have free parameters that follow an exponential
    polynomial along the smoothing axis; region D is derived as
    ``rnorm_D = c · ax · b² / (bx · a²)`` (default,
    ``yield_correction=False``) or with ``mc_factor_D = norm_C · norm_Ax ·
    norm_B² / (norm_Bx · norm_A² · norm_D)`` multiplied in when
    ``yield_correction=True``. See ABCD docstring for the rnorm-vs-yield
    discussion.

    Parameters are pure model nuisances (npoi=0, npou=5·n_outer·(order+1)).

    CLI syntax:
        --paramModel SmoothExtendedABCD <axis> [order:N] [yieldCorrection:0|1] <process> \\
                     <ch_Ax> [ax:val ...] <ch_Bx> [ax:val ...] \\
                     <ch_A>  [ax:val ...] <ch_B>  [ax:val ...] \\
                     <ch_C>  [ax:val ...] <ch_D>  [ax:val ...]
    where ``yieldCorrection:0`` is the default; pass ``yieldCorrection:1``
    to enable the yield-level form.

    Python constructor:
        SmoothExtendedABCD(indata, "pt", "nonprompt",
                           channel_A={"ch_fakes": {"iso": 1}},
                           channel_B={"ch_fakes": {"iso": 2}},
                           channel_C={"ch_C": {}},
                           channel_D={"ch_D": {}},
                           channel_Ax={"ch_fakes": {"iso": 0}},
                           channel_Bx={"ch_fakes": {"iso": 3}},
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
        channel_Ax,
        channel_Bx,
        order=1,
        initial_params=None,
        yield_correction=False,
        **kwargs,
    ):
        """
        Args:
            indata: FitInputData instance.
            smoothing_axis: name of the axis to parameterise smoothly.
            abcd_process: name of the background process (str).
            channel_A/B/C/D: dicts {ch_name: {axis_name: bin_idx, ...}}.
            channel_Ax/Bx: extra sideband regions (further from signal than A/B).
            order: polynomial degree in the exponent (default 1 = log-linear).
            yield_correction: if True, multiply ``rnorm_D`` by ``mc_factor_D``
                to enforce the extended-ABCD relation on yields for
                arbitrary MC templates. Default False.
        """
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

        # Build outer × smooth index structure for all six regions
        all_regions = ["A", "B", "C", "D", "Ax", "Bx"]
        all_channels = [
            channel_A,
            channel_B,
            channel_C,
            channel_D,
            channel_Ax,
            channel_Bx,
        ]

        outer_global_indices = {}
        outer_axes_by_region = {}
        smooth_size = None

        for region, ch_dict in zip(all_regions, all_channels):
            ch_name, axis_sel = next(iter(ch_dict.items()))
            axes = indata.channel_info[ch_name]["axes"]

            remaining = [a for a in axes if a.name not in axis_sel]

            smooth_ax = next((a for a in remaining if a.name == smoothing_axis), None)
            if smooth_ax is None:
                raise ValueError(
                    f"Smoothing axis '{smoothing_axis}' not found among free axes "
                    f"of channel '{ch_name}' for region {region}. "
                    f"Free axes: {[a.name for a in remaining]}"
                )

            n_smooth = smooth_ax.size
            if smooth_size is None:
                smooth_size = n_smooth
            elif smooth_size != n_smooth:
                raise ValueError(
                    f"Smoothing axis '{smoothing_axis}' has inconsistent size: "
                    f"expected {smooth_size}, got {n_smooth} in region {region}"
                )

            outer_axes = [a for a in remaining if a.name != smoothing_axis]
            outer_axes_by_region[region] = outer_axes

            region_outer_indices = []
            for outer_combo in itertools.product(*[range(a.size) for a in outer_axes]):
                extended_sel = dict(axis_sel)
                for ax, idx in zip(outer_axes, outer_combo):
                    extended_sel[ax.name] = idx
                region_outer_indices.append(
                    _get_global_indices(indata, {ch_name: extended_sel})
                )

            outer_global_indices[region] = region_outer_indices

        n_smooth = smooth_size
        n_outer = len(outer_global_indices["A"])
        self.n_outer = n_outer
        self.n_smooth = n_smooth

        for region in ["B", "C", "D", "Ax", "Bx"]:
            if len(outer_global_indices[region]) != n_outer:
                raise ValueError(
                    f"Region {region} has {len(outer_global_indices[region])} outer bins, "
                    f"expected {n_outer}"
                )

        # Chebyshev basis matrix from bin centres of the smooth axis.
        # x̃ ∈ [-1, 1] with the axis edges mapped to the interval endpoints,
        # matching the WRemnants spectrum regressor's transform_chebyshev.
        ch_name_A, axis_sel_A = next(iter(channel_A.items()))
        axes_A = indata.channel_info[ch_name_A]["axes"]
        smooth_ax_A = next(a for a in axes_A if a.name == smoothing_axis)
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
        mc_Ax = _gather_flat(outer_global_indices["Ax"])
        mc_Bx = _gather_flat(outer_global_indices["Bx"])

        mc_A_safe = tf.where(mc_A == 0.0, tf.ones_like(mc_A), mc_A)
        mc_Bx_safe = tf.where(mc_Bx == 0.0, tf.ones_like(mc_Bx), mc_Bx)
        mc_D_safe = tf.where(mc_D == 0.0, tf.ones_like(mc_D), mc_D)
        self.mc_factor_D = (
            mc_C * mc_Ax * mc_B**2 / (mc_Bx_safe * mc_A_safe**2 * mc_D_safe)
        )

        # Scatter indices in [bin, proc] format, ordered outer × smooth
        def _build_scatter_idx(region_outer_idx):
            return [
                [int(region_outer_idx[m][s]), proc_idx]
                for m in range(n_outer)
                for s in range(n_smooth)
            ]

        self._idx = {
            r: _build_scatter_idx(outer_global_indices[r]) for r in all_regions
        }

        # Per-region activity flags for non-full mode
        self._active_nonfull = {
            r: bool(
                all(
                    int(outer_global_indices[r][m][s]) < indata.nbins
                    for m in range(n_outer)
                    for s in range(n_smooth)
                )
            )
            for r in all_regions
        }

        self._proc_idx = proc_idx
        self._column_plan = _build_abcd_column_plan(
            indata,
            proc_idx,
            {
                "A": channel_A,
                "B": channel_B,
                "C": channel_C,
                "D": channel_D,
                "Ax": channel_Ax,
                "Bx": channel_Bx,
            },
            self._active_nonfull,
            self._idx,
            smoothing_axis=smoothing_axis,
        )

        # Parameter names: region × outer_bin × poly_coeff (for the 5 free regions)
        free_regions = ["A", "B", "C", "Ax", "Bx"]
        free_channels = [channel_A, channel_B, channel_C, channel_Ax, channel_Bx]
        names = []
        for region, ch_dict in zip(free_regions, free_channels):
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
        self.npou = 5 * n_outer * (order + 1)
        self.params = np.array(names)
        self.is_linear = False
        self.allowNegativeParam = False
        # Default: all coefficients 0 → exp(0) = 1 (MC template as starting point)
        if initial_params is not None:
            init = np.asarray(initial_params, dtype=np.float32)
            if init.shape != (self.nparams,):
                raise ValueError(
                    f"initial_params shape {init.shape} != expected ({self.nparams},) "
                    f"= 5 * n_outer({n_outer}) * (order+1)({order+1})"
                )
            self.xparamdefault = tf.constant(init, dtype=indata.dtype)
        else:
            self.xparamdefault = tf.zeros([self.nparams], dtype=indata.dtype)

    @classmethod
    def parse_args(cls, indata, *args, **kwargs):
        """Parse CLI arguments for SmoothExtendedABCD.

        Syntax:
            --paramModel SmoothExtendedABCD <axis> [params:<src> | order:N] \\
                         [yieldCorrection:0|1] <process> \\
                         <ch_Ax> [ax:val ...] <ch_Bx> [ax:val ...] \\
                         <ch_A>  [ax:val ...] <ch_B>  [ax:val ...] \\
                         <ch_C>  [ax:val ...] <ch_D>  [ax:val ...]

        The optional ``params:<src>`` token loads initial parameter values and
        the polynomial order, either from ``params:aux:<name>`` (an auxiliary
        bundle stored in the input file itself) or from ``params:<file.hdf5>``
        (a standalone file, e.g. from WRemnants' regen_smoothing_params.py).
        It is mutually exclusive with ``order:N``.
        ``yieldCorrection`` defaults to 0 (no MC factor); pass
        ``yieldCorrection:1`` to enable the yield-level form.
        """
        if len(args) < 8:
            raise ValueError(
                "SmoothExtendedABCD expects: axis [params:file.hdf5] [order:N] "
                "[yieldCorrection:0|1] process "
                "ch_Ax [ax:val ...] ch_Bx [ax:val ...] "
                "ch_A [ax:val ...] ch_B [ax:val ...] "
                "ch_C [ax:val ...] ch_D [ax:val ...]"
            )
        tokens = list(args)
        smoothing_axis = tokens.pop(0)

        # Optional params source (mutually exclusive with order:N)
        initial_params = None
        order = 1
        if tokens and tokens[0].startswith("params:"):
            initial_params, params_order = resolve_params_token(tokens.pop(0), indata)
            if params_order is not None:
                order = params_order
        elif tokens and tokens[0].startswith("order:"):
            order = int(tokens.pop(0).split(":", 1)[1])

        yield_correction = False
        if tokens and tokens[0].startswith("yieldCorrection:"):
            yield_correction = bool(int(tokens.pop(0).split(":", 1)[1]))

        if not tokens:
            raise ValueError(
                "SmoothExtendedABCD: expected process name after axis/params/order"
            )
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

        channel_Ax = _parse_one_region(tokens, "Ax")
        channel_Bx = _parse_one_region(tokens, "Bx")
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
            channel_Ax,
            channel_Bx,
            order=order,
            initial_params=initial_params,
            yield_correction=yield_correction,
            **kwargs,
        )

    def compute(self, param, full=False):
        """Compute per-bin, per-process yield scale factors.

        Args:
            param: 1D tensor of length 5 * n_outer * (order+1).
            full: if True return [nbinsfull, nproc]; else [nbins, nproc].
        """
        # Batched Chebyshev evaluation for regions A, B, C, Ax, Bx:
        # [5, n_outer * n_smooth]
        params_all = tf.reshape(param, [5 * self.n_outer, self.order + 1])
        vals_all = tf.reshape(
            tf.exp(tf.matmul(params_all, self.basis)), [5, self.n_outer * self.n_smooth]
        )
        a_flat, b_flat, c_flat, ax_flat, bx_flat = (
            vals_all[0],
            vals_all[1],
            vals_all[2],
            vals_all[3],
            vals_all[4],
        )

        a_safe = tf.where(a_flat == 0.0, tf.ones_like(a_flat) * 1e-10, a_flat)
        bx_safe = tf.where(bx_flat == 0.0, tf.ones_like(bx_flat) * 1e-10, bx_flat)
        d_flat = c_flat * ax_flat * b_flat**2 / (bx_safe * a_safe**2)
        if self.yield_correction:
            d_flat = d_flat * self.mc_factor_D

        nbins = self.indata.nbinsfull if full else self.indata.nbins
        plan = self._column_plan[bool(full)]
        if plan is not None:
            return _assemble_abcd_rnorm(
                plan,
                {
                    "A": a_flat,
                    "B": b_flat,
                    "C": c_flat,
                    "D": d_flat,
                    "Ax": ax_flat,
                    "Bx": bx_flat,
                },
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
            ("Ax", ax_flat),
            ("Bx", bx_flat),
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

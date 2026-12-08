"""Bin-by-bin (BBB) statistical treatment for the rabbit fitter.

Owns all β-related state (TF Variables and precomputed tensors) and
exposes a small API used by :class:`rabbit.fitter.Fitter`. See the
package docstring in :mod:`rabbit.bbstat` for the high-level layout.
"""

import tensorflow as tf
from wums import logging

from rabbit.bbstat.formulas import (
    gamma_full_beta,
    gamma_full_threshold_profile,
    solve_quad_eq,
)

logger = logging.child_logger(__name__)


VALID_BIN_BY_BIN_STAT_TYPES = ["gamma", "normal-additive", "normal-multiplicative"]


class BinByBinStat:
    """Encapsulates bin-by-bin statistical treatment.

    Constructed once by :class:`rabbit.fitter.Fitter`. Owns β/β0/log β0/uβ
    TF Variables, the per-bin (or per-(bin, proc)) ``kstat`` / ``betamask``
    / ``proc_zero_var_mask`` tensors, and any precomputed LU
    decompositions used by the covarianceFit profile.

    The flag :attr:`enabled` mirrors ``not options.noBinByBinStat``;
    callers should branch on it. ``proc_zero_var_mask`` flags
    ``(bin, process)`` entries with ``sumw2 == 0`` — those have no
    bin-by-bin statistical uncertainty, so β passes through them
    unchanged in lite mode rather than scaling them along with the
    finite-variance contributions.
    """

    valid_types = VALID_BIN_BY_BIN_STAT_TYPES

    def __init__(
        self,
        indata,
        options,
        *,
        chisqFit,
        covarianceFit,
        data_cov_inv,
    ):
        """
        Parameters
        ----------
        indata : FitInputData
            Loaded input tensor; only ``sumw``, ``sumw2``, ``nbins`` and
            ``dtype`` are read.
        options : argparse.Namespace
            CLI/options namespace with ``noBinByBinStat``, ``binByBinStatMode``,
            ``binByBinStatType``, and (optional) ``minBBKstat``.
        chisqFit, covarianceFit : bool
            Likelihood form selected on the Fitter.
        data_cov_inv : tf.Tensor or None
            Inverse data covariance matrix (only used by covarianceFit +
            normal-additive to precompute the auxiliary LU decomposition).
        """
        self.indata = indata
        self.dtype = indata.dtype
        self.chisqFit = chisqFit
        self.covarianceFit = covarianceFit
        self.data_cov_inv = data_cov_inv

        self.enabled = not options.noBinByBinStat
        self.binByBinStatMode = options.binByBinStatMode
        self.minBBKstat = getattr(options, "minBBKstat", 0.0)
        self.dynamic = self.enabled and getattr(options, "binByBinStatDynamic", False)

        if self.dynamic:
            if self.binByBinStatMode != "lite":
                raise ValueError(
                    "--binByBinStatDynamic only applies to --binByBinStatMode "
                    "lite; full mode already scales each process's variance "
                    "with its yield"
                )
            if indata.sumw2.ndim < 2:
                raise ValueError(
                    "--binByBinStatDynamic needs per-process sumw2 in the input"
                )

        if options.binByBinStatType == "automatic":
            if covarianceFit:
                self.binByBinStatType = "normal-additive"
            elif options.binByBinStatMode == "full":
                self.binByBinStatType = "normal-multiplicative"
            else:
                self.binByBinStatType = "gamma"
        else:
            self.binByBinStatType = options.binByBinStatType

        if (
            covarianceFit
            and self.enabled
            and not self.binByBinStatType.startswith("normal")
        ):
            raise Exception(
                'bin-by-bin stat only for option "--covarianceFit" with '
                '"--binByBinStatType normal"'
            )

        if self.binByBinStatType not in VALID_BIN_BY_BIN_STAT_TYPES:
            raise RuntimeError(
                f"Invalid binByBinStatType {self.binByBinStatType}, valid "
                f"choices are {VALID_BIN_BY_BIN_STAT_TYPES}"
            )

        # The beta variations (MC-stat correlations from the bins of an unmasked
        # channel to a masked one, hbetavariations) need a beta per process, and
        # are applied for the multiplicative types only
        if getattr(indata, "betavar", None) is not None and self.enabled:
            if self.binByBinStatMode != "full" or self.binByBinStatType not in [
                "gamma",
                "normal-multiplicative",
            ]:
                raise ValueError(
                    "The input has beta variations (MC-stat correlations to masked "
                    "channels), these are only implemented for --binByBinStatMode full "
                    "with --binByBinStatType gamma or normal-multiplicative, got "
                    f"{self.binByBinStatMode} with {self.binByBinStatType}"
                )

        # FIXME for now this is needed even if binByBinStat is off because
        # of how it is used in the global impacts and uncertainty band
        # computations (gradient is allowed to be zero or None and then
        # propagated or skipped only later).

        # Shape of the β tensor: per-bin in lite mode, per-(bin, proc) in full.
        if self.binByBinStatMode == "full":
            self.beta_shape = self.indata.sumw.shape
        elif self.binByBinStatMode == "lite":
            self.beta_shape = (self.indata.sumw.shape[0],)

        self.beta0 = tf.Variable(
            tf.zeros(self.beta_shape, dtype=self.dtype),
            trainable=False,
            name="beta0",
        )
        self.logbeta0 = tf.Variable(
            tf.zeros(self.beta_shape, dtype=self.dtype),
            trainable=False,
            name="logbeta0",
        )
        self.beta0_default_assign()

        # nuisance parameters for mc stat uncertainty
        self.beta = tf.Variable(self.beta0, trainable=False, name="beta")

        # dummy tensor to allow differentiation by β even when profiling
        self.ubeta = tf.zeros_like(self.beta)

        # Per-(bin, process) mask of zero-variance entries (sumw2 == 0).
        # Used in lite mode to exclude these from the merged sumw reduction
        # and from the β scaling. Defaults to None (no per-process axis).
        self.proc_zero_var_mask = None

        # Optional: covarianceFit + normal-additive precomputes an LU.
        self.betaauxlu = None

        if self.enabled:
            if self.binByBinStatMode == "full":
                self.varbeta = self.indata.sumw2
                self.sumw = self.indata.sumw
            else:
                if self.indata.sumw2.ndim > 1:
                    # Identify zero-variance entries per bin (sumw2 == 0,
                    # no bin-by-bin stat uncertainty to track). They are
                    # excluded from the merged sumw so the lite-mode
                    # kstat is computed from finite-variance contributions
                    # only.
                    self.proc_zero_var_mask = self.indata.sumw2 == 0.0
                    sumw_active = tf.where(
                        self.proc_zero_var_mask,
                        tf.zeros_like(self.indata.sumw),
                        self.indata.sumw,
                    )
                    self.varbeta = tf.reduce_sum(self.indata.sumw2, axis=-1)
                    self.sumw = tf.reduce_sum(sumw_active, axis=-1)
                else:
                    self.varbeta = self.indata.sumw2
                    self.sumw = self.indata.sumw

            # sqrt(varbeta), computed once, outside the likelihood. This only
            # matters under XLA: with jit_compile=True, tf.vectorized_map
            # wraps its loop in a nested tf.function whose gradient is built
            # for all of its inputs, captured constants included, so a sqrt
            # of varbeta in the likelihood is differentiated. Its derivative
            # is infinite where varbeta == 0 (a process without MC-stat
            # uncertainty in a bin), and the Hessians come out NaN. The
            # batched functions are not XLA-compiled; #216 describes native
            # batching, which would let them be.
            self.sbeta = tf.math.sqrt(self.varbeta)
            self.betamask = (self.varbeta == 0.0) | (self.sumw == 0.0)
            if self.minBBKstat > 0.0:
                # Mask (bin, process) entries with effective MC stats below
                # threshold to avoid ill-conditioned profiles (e.g. from
                # mixed-sign-weight cancellations).
                varbeta_safe = tf.where(
                    self.betamask,
                    tf.ones_like(self.varbeta),
                    self.varbeta,
                )
                kstat_eff = self.sumw**2 / varbeta_safe
                low_stat = kstat_eff < tf.constant(
                    self.minBBKstat, dtype=self.varbeta.dtype
                )
                n_extra = int(
                    tf.reduce_sum(tf.cast(low_stat & ~self.betamask, tf.int32)).numpy()
                )
                if n_extra > 0:
                    logger.info(
                        f"--minBBKstat {self.minBBKstat}: masking {n_extra} "
                        "additional low-stat (bin, process) entries"
                    )
                self.betamask = self.betamask | low_stat
            self.kstat = tf.where(self.betamask, 1.0, self.sumw**2 / self.varbeta)

            if self.binByBinStatType in ["gamma", "normal-multiplicative"]:
                if self.binByBinStatType == "gamma" and self.binByBinStatMode == "full":
                    logger.warning(
                        "Running with '--binByBinStatType gamma "
                        "--binByBinStatMode full' is experimental and "
                        "results should be taken with care"
                    )

            elif self.binByBinStatType == "normal-additive":
                # precompute decomposition of composite matrix to speed up
                # calculation of profiled beta values
                if covarianceFit:
                    sbeta = self.sbeta[: self.indata.nbins]

                    # with --binByBinStatDynamic sbeta changes with the
                    # yields, so the composite matrix is solved per evaluation
                    if self.binByBinStatMode == "lite" and not self.dynamic:
                        sbeta = tf.linalg.LinearOperatorDiag(sbeta)
                        self.betaauxlu = tf.linalg.lu(
                            sbeta @ data_cov_inv @ sbeta
                            + tf.eye(
                                data_cov_inv.shape[0],
                                dtype=data_cov_inv.dtype,
                            )
                        )
                    elif self.binByBinStatMode == "full":
                        varbetasum = tf.reduce_sum(
                            self.varbeta[: self.indata.nbins], axis=1
                        )
                        varbetasum = tf.linalg.LinearOperatorDiag(varbetasum)
                        self.betaauxlu = tf.linalg.lu(
                            varbetasum @ data_cov_inv
                            + tf.eye(
                                data_cov_inv.shape[0],
                                dtype=data_cov_inv.dtype,
                            )
                        )

    # --- helpers -----------------------------------------------------------

    def default_beta0(self):
        """Default β0 tensor: 1 for multiplicative constraints, 0 for additive."""
        if self.binByBinStatType in ["gamma", "normal-multiplicative"]:
            return tf.ones(self.beta_shape, dtype=self.dtype)
        elif self.binByBinStatType == "normal-additive":
            return tf.zeros(self.beta_shape, dtype=self.dtype)

    @staticmethod
    def log_beta0(values):
        """log β0 as the gamma constraint uses it, with log 1 = 0 where β0 = 0.

        It is the offset that gives the saturated likelihood, for numerical
        precision in the minimizer; β0 = 0 entries carry no constraint.
        """
        values = tf.convert_to_tensor(values)
        return tf.math.log(
            tf.where(values == 0.0, tf.constant(1.0, dtype=values.dtype), values)
        )

    def _constraint_centres(self, beta0=None, logbeta0=None):
        """(β0, log β0): the stored ones, or a given β0 with its log β0
        (log_beta0(β0) unless given too)."""
        if beta0 is None:
            if logbeta0 is not None:
                raise ValueError("logbeta0 given without beta0")
            return tf.convert_to_tensor(self.beta0), tf.convert_to_tensor(self.logbeta0)
        beta0 = tf.convert_to_tensor(beta0)
        if logbeta0 is None:
            return beta0, self.log_beta0(beta0)
        return beta0, tf.convert_to_tensor(logbeta0)

    def set_beta0(self, values):
        """Assign β0 and update the cached log β0 used in the gamma constraint."""
        self.beta0.assign(values)
        self.logbeta0.assign(self.log_beta0(values))

    def beta0_default_assign(self):
        self.set_beta0(self.default_beta0())

    def beta_default_assign(self):
        self.beta.assign(self.beta0)

    def _constraint_width(self):
        """Standard deviation of β under its constraint, at its minimum β = β0.

        From :meth:`lbeta`: 1/sqrt(kstat) for normal-multiplicative
        (0.5·kstat·(β - β0)²), 1 for normal-additive (0.5·(β - β0)², β in
        units of sqrt(varbeta)), and sqrt(β0/kstat) for gamma (the inverse
        square root of the curvature kstat·β0/β² of kstat·(β - β0·log β) at
        β = β0). Masked entries of the multiplicative types have no
        constraint (and a placeholder kstat): 0.
        """
        if self.binByBinStatType == "normal-additive":
            return tf.ones_like(self.beta0)
        if self.binByBinStatType == "normal-multiplicative":
            width = tf.math.rsqrt(self.kstat)
        else:
            width = tf.sqrt(self.beta0 / self.kstat)
        return tf.where(self.betamask, tf.zeros_like(width), width)

    @property
    def is_linear(self):
        """Whether the BBB contribution to the loss is purely quadratic.

        True when BBB is disabled (no contribution) or the constraint is
        ``normal-additive`` (``0.5 (β-β0)²``). False for ``gamma`` and
        ``normal-multiplicative`` whose constraints involve ``log β`` or
        ``β·kstat``-like terms. Used by :attr:`Fitter.is_linear`.
        """
        return (not self.enabled) or self.binByBinStatType == "normal-additive"

    # --- toy randomization -------------------------------------------------

    def _keep_masked(self, values, kept):
        """``values`` with the masked entries set to ``kept``, for the toys.

        In the multiplicative types a masked entry (betamask: sumw2 == 0 or
        sumw == 0, or below --minBBKstat) has no constraint and its β scales
        nothing; its kstat is a placeholder 1. normal-additive does not use
        betamask: there an entry with sumw == 0 but sumw2 > 0 shifts its bin,
        and one with sumw2 == 0 shifts nothing whatever its β.
        """
        if self.binByBinStatType == "normal-additive":
            return values
        return tf.where(self.betamask, kept, values)

    def randomize_bayes(self):
        """Bayesian toy: randomize the *value* of β around β0.

        Masked entries keep β = β0 (see :meth:`_keep_masked`).

        FIXME: only valid for β0 = β = 1 in the gamma case (which should
        always hold when throwing toys).
        """
        if not self.enabled:
            return

        if self.binByBinStatType == "gamma":
            betagen = (
                tf.random.gamma(
                    shape=[],
                    alpha=self.kstat * self.beta0 + 1.0,
                    beta=tf.ones_like(self.kstat),
                    dtype=self.beta.dtype,
                )
                / self.kstat
            )
            betagen = tf.where(self.kstat == 0.0, 0.0, betagen)
        else:
            betagen = tf.random.normal(
                shape=tf.shape(self.beta0),
                mean=self.beta0,
                stddev=self._constraint_width(),
                dtype=self.beta.dtype,
            )
        self.beta.assign(self._keep_masked(betagen, self.beta0))

    def randomize_postfit(self):
        """Starting-point toy: randomize β around β0 with a normal of the
        width of its constraint (:meth:`_constraint_width`), independently
        per entry.

        Used by :meth:`Fitter.toyassign` when ``randomize_parameters=True``
        (--toysRandomizeParameters), which randomizes the starting values of
        the fit parameters ``x`` alike. A profiled fit does not read the
        starting β; the predictions without profiling (e.g. the prefit
        histograms of the toy) do. For gamma the normal can draw β < 0 where
        kstat·β0 is small (probability Φ(-sqrt(kstat·β0))). No-op when BBB
        is disabled.
        """
        if not self.enabled:
            return
        self.beta.assign(
            tf.random.normal(
                shape=tf.shape(self.beta0),
                mean=self.beta0,
                stddev=self._constraint_width(),
                dtype=self.beta.dtype,
            )
        )

    def randomize_frequentist(self):
        """Frequentist toy: randomize the *constraint minimum* β0 around β.

        Masked entries keep the default β0 (see :meth:`_keep_masked`): their
        kstat is a placeholder, and full mode's profile counts a masked
        process's yield as β0 · norm while the prediction keeps norm.

        FIXME: only valid for β0 = β = 1 in the gamma case.
        """
        if not self.enabled:
            return

        if self.binByBinStatType == "gamma":
            beta0gen = (
                tf.random.poisson(
                    shape=[],
                    lam=self.kstat * self.beta,
                    dtype=self.beta.dtype,
                )
                / self.kstat
            )
            beta0gen = tf.where(
                self.kstat == 0.0,
                tf.constant(0.0, dtype=self.kstat.dtype),
                beta0gen,
            )
        else:
            beta0gen = tf.random.normal(
                shape=tf.shape(self.beta),
                mean=self.beta,
                stddev=self._constraint_width(),
                dtype=self.beta.dtype,
            )
        self.set_beta0(self._keep_masked(beta0gen, self.default_beta0()))

    # --- constraint NLL term -----------------------------------------------

    def lbeta(self, beta, full_nll=False, beta0=None, logbeta0=None):
        """Constraint-NLL contribution from the β nuisance.

        Returns ``None`` when BBB is disabled. Otherwise returns the scalar
        ``Σ`` of per-(bin[, proc]) terms suitable for adding to the model
        NLL (when ``full_nll=False``, the constant terms that don't depend
        on β/β0 are dropped — this is the variant used inside the
        minimizer; ``full_nll=True`` adds them back, e.g. for absolute
        likelihood reporting).

        ``beta0`` / ``logbeta0``: the constraint centres (default the stored
        ``self.beta0`` / ``self.logbeta0``), e.g. one toy's randomized β0;
        ``logbeta0`` defaults to ``log_beta0(beta0)`` for a given ``beta0``.
        """
        if not self.enabled:
            return None

        beta0, logbeta0 = self._constraint_centres(beta0, logbeta0)
        if self.binByBinStatType == "gamma":
            kstat = self.kstat
            betasafe = tf.where(beta0 == 0.0, tf.constant(1.0, dtype=beta.dtype), beta)
            logbeta = tf.math.log(betasafe)

            if full_nll:
                # constant terms
                lgammaalpha = tf.math.lgamma(kstat * beta0)
                alphalntheta = -kstat * beta0 * tf.math.log(kstat)
                lbeta = (
                    -kstat * beta0 * logbeta + kstat * beta + lgammaalpha + alphalntheta
                )
            else:
                lbeta = -kstat * beta0 * (logbeta - logbeta0) + kstat * (beta - beta0)

        elif self.binByBinStatType == "normal-multiplicative":
            kstat = self.kstat
            betamask = self.betamask
            lbeta = tf.where(
                betamask,
                tf.constant(0.0, dtype=beta.dtype),
                0.5 * tf.square(beta - beta0) * kstat,
            )
            if full_nll:
                raise NotImplementedError()

        elif self.binByBinStatType == "normal-additive":
            lbeta = 0.5 * tf.square(beta - beta0)
            if full_nll:
                # TODO: verify
                sigma2 = 1.0 / self.kstat
                # log(1/sqrt(2π)) = -0.9189385332046727
                lbeta = (
                    lbeta
                    + tf.cast(tf.shape(sigma2), tf.float64) * 0.9189385332046727
                    + 0.5 * tf.math.log(sigma2)
                )

        return tf.reduce_sum(lbeta)

    # --- profile + application ---------------------------------------------

    def needs_per_proc_norm(self):
        """Whether the host should materialize per-process norms.

        ``full`` mode always needs them (its profile uses per-(bin, proc)
        β); ``lite`` mode only needs them when at least one process has
        zero variance so that β is applied selectively to the
        finite-variance contributions.
        """
        if not self.enabled:
            return False
        if self.binByBinStatMode == "full" or self.dynamic:
            return True
        return self.proc_zero_var_mask is not None

    def _dynamic_variance(self, norm):
        """Per-bin MC-stat variance at the current per-process yields.

        Each process keeps its nominal relative variance
        ``sumw2 / sumw²``, so ``V = Σ_p sumw2_p · (n_p / sumw_p)²``. An
        entry with ``sumw == 0`` but ``sumw2 > 0`` keeps its nominal
        absolute variance. Zero-variance processes contribute nothing.
        """
        nrows = norm.shape[0]
        sumw = self.indata.sumw[:nrows]
        sumw2 = self.indata.sumw2[:nrows]
        nonzero = sumw != 0.0
        ratio = tf.where(
            nonzero, norm / tf.where(nonzero, sumw, tf.ones_like(sumw)), 1.0
        )
        return tf.reduce_sum(sumw2 * tf.square(ratio), axis=-1)

    def _dynamic_scales(self, norm):
        """θ-dependent factors that rescale the effect of β on the yields.

        The constraint on β stays the nominal one; the dependence on the
        current yields enters only through how β moves them, as in
        Combine's CMSHistErrorPropagator. Returns ``(sbeta, s)`` per row of
        ``norm``:

        - ``sbeta = sqrt(V)`` is the absolute uncertainty used by the
          normal-additive type in place of ``sqrt(varbeta)``.
        - ``s`` is used by the multiplicative types: the finite-variance
          yield becomes ``n_active · (1 + s·(β - 1))``, so that with the
          nominal constraint width ``1/sqrt(kstat)`` its variance is ``V``.
          ``s == 1`` at the nominal yields.

        Where ``V`` or ``n_active`` is not positive, or the bin is masked,
        the factors fall back to the static ones (``s = 1``,
        ``sbeta = sqrt(varbeta)``).
        """
        nrows = norm.shape[0]
        var = self._dynamic_variance(norm)
        kstat = self.kstat[:nrows]
        betamask = self.betamask[:nrows]

        var_ok = var > 0.0
        var_safe = tf.where(var_ok, var, tf.ones_like(var))
        sbeta = tf.where(var_ok, tf.sqrt(var_safe), self.sbeta[:nrows])

        if self.proc_zero_var_mask is not None:
            zv_mask = self.proc_zero_var_mask[:nrows]
            n_active = tf.reduce_sum(
                tf.where(zv_mask, tf.zeros_like(norm), norm), axis=-1
            )
        else:
            n_active = tf.reduce_sum(norm, axis=-1)
        s_ok = var_ok & (n_active > 0.0) & ~betamask
        n_active_safe = tf.where(s_ok, n_active, tf.ones_like(n_active))
        s = tf.where(
            s_ok,
            tf.sqrt(kstat * tf.where(s_ok, var_safe, tf.ones_like(var)))
            / n_active_safe,
            tf.ones_like(n_active),
        )
        return sbeta, s

    def profile_and_apply(
        self,
        nexp,
        norm,
        nobs,
        varnobs,
        lognobs,
        *,
        profile=True,
        compute_norm=False,
        full=True,
        fixed_beta=None,
        add_ubeta=True,
        beta0=None,
        logbeta0=None,
    ):
        """Profile β (when ``profile=True``) and apply it to ``nexp`` / ``norm``.

        Returns ``(nexp, norm, beta)`` where ``beta`` is the (possibly
        profiled) β tensor. When BBB is disabled, returns the inputs
        untouched and ``beta=None``.

        ``fixed_beta``: the β applied when not profiling (default the stored
        ``self.beta``). ``add_ubeta``: add the dummy ``ubeta`` through which
        callers differentiate by β; off for predictions whose β is not the
        fit's (the MC-stat de-biasing's half terms). ``beta0`` / ``logbeta0``:
        the constraint centres the profiled β is solved for (default the
        stored ``self.beta0`` / ``self.logbeta0``), e.g. one toy's randomized β0;
        ``logbeta0`` defaults to ``log_beta0(beta0)`` for a given ``beta0``.
        """
        if not self.enabled:
            return nexp, norm, None

        if self.dynamic:
            sbeta_dyn, s_dyn = self._dynamic_scales(norm)

        if profile:
            # analytic solution for profiled barlow-beeston lite parameters for each combination
            # of likelihood and uncertainty form

            # Read the observation Variables once: the gamma + full Newton
            # loop must not capture resource handles, which
            # tf.vectorized_map cannot vectorise under a ForwardAccumulator.
            nobs = tf.convert_to_tensor(nobs)
            lognobs = tf.convert_to_tensor(lognobs)
            if varnobs is not None:
                varnobs = tf.convert_to_tensor(varnobs)
            beta0_all, logbeta0_all = self._constraint_centres(beta0, logbeta0)

            nexp_profile = nexp[: self.indata.nbins]
            beta0 = beta0_all[: self.indata.nbins]

            # In lite mode, split nexp_profile into per-bin sums over
            # processes with finite variance (sumw2 > 0) and zero variance
            # (sumw2 == 0) so that β only scales the finite-variance part.
            # When all processes have finite variances, n_active == nexp_profile
            # and n_zero_var == 0, so the lite formulas reduce to their original
            # form.
            if self.binByBinStatMode == "lite" and self.proc_zero_var_mask is not None:
                zv_mask = self.proc_zero_var_mask[: self.indata.nbins]
                norm_real = norm[: self.indata.nbins]
                n_active = tf.reduce_sum(
                    tf.where(zv_mask, tf.zeros_like(norm_real), norm_real), axis=-1
                )
                n_zero_var = tf.reduce_sum(
                    tf.where(zv_mask, norm_real, tf.zeros_like(norm_real)), axis=-1
                )
            else:
                n_active = nexp_profile
                n_zero_var = tf.zeros_like(nexp_profile)

            if self.dynamic and self.binByBinStatType != "normal-additive":
                # The finite-variance yield n_active·(1 + s·(β - 1)) is
                # affine in β, so it is written in the same form as above:
                # a β-independent part plus a part scaled by β. The lite
                # formulas below then apply unchanged.
                s = s_dyn[: self.indata.nbins]
                n_zero_var = n_zero_var + n_active * (1.0 - s)
                n_active = n_active * s

            # Safe denominator for formulas that divide by n_active; bins with
            # n_active == 0 will be overridden by betamask afterwards.
            n_active_safe = tf.where(n_active > 0, n_active, tf.ones_like(n_active))

            # Real-bins slices used by every type×mode branch below.
            kstat = self.kstat[: self.indata.nbins]
            betamask = self.betamask[: self.indata.nbins]
            varbeta = self.varbeta[: self.indata.nbins]
            if self.dynamic:
                sbeta_profile = sbeta_dyn[: self.indata.nbins]
                varbeta = tf.square(sbeta_profile)
            else:
                sbeta_profile = self.sbeta[: self.indata.nbins]

            if self.chisqFit:
                if self.binByBinStatType == "gamma":

                    if self.binByBinStatMode == "lite":
                        abeta = n_active_safe**2
                        bbeta = kstat * varnobs + (n_zero_var - nobs) * n_active_safe
                        cbeta = -kstat * varnobs * beta0
                        beta = solve_quad_eq(abeta, bbeta, cbeta)
                    elif self.binByBinStatMode == "full":
                        norm_profile = norm[: self.indata.nbins]
                        logbeta0 = logbeta0_all[: self.indata.nbins]

                        # Minimum total expected yield for which all betas are
                        # positive. Optimise in log-space u = log(x - threshold)
                        # so that x = threshold + exp(u) > threshold for any
                        # real u, guaranteeing den > 0 and beta > 0 without any
                        # clipping. Protect against zero norm_profile for
                        # masked processes: kstat/0 = inf for the argmin
                        # gradient gives 0*(-inf) = NaN. Use a dummy norm=1
                        # for betamask bins so the division is finite, then
                        # set those entries to +inf to exclude them from the
                        # min. The same for an entry whose template is zero
                        # although it is not masked: an MC-stat fold half with
                        # no events of the process (its beta is beta0 anyway).
                        zero_norm = betamask | (norm_profile == 0.0)
                        norm_thresh = tf.where(
                            zero_norm, tf.ones_like(norm_profile), norm_profile
                        )
                        f_thresh = tf.where(
                            zero_norm,
                            tf.fill(
                                tf.shape(kstat),
                                tf.cast(float("inf"), kstat.dtype),
                            ),
                            kstat / norm_thresh,
                        )
                        # a bin with no unmasked non-zero template (e.g. an
                        # MC-stat half empty for every process) has no
                        # constraint: every beta is beta0, any finite threshold
                        min_f = tf.reduce_min(f_thresh, axis=1)
                        min_f = tf.where(
                            tf.math.is_inf(min_f), tf.zeros_like(min_f), min_f
                        )
                        threshold = nobs - varnobs * min_f

                        # zero centres can put the minimum on the threshold,
                        # which the Newton solve does not reach
                        on_threshold, beta_threshold, newton_beta0 = (
                            gamma_full_threshold_profile(
                                kstat,
                                beta0,
                                norm_profile,
                                betamask,
                                zero_norm,
                                f_thresh,
                                threshold,
                            )
                        )

                        # solving nbeta numerically using newtons method
                        def fnll_nbeta(u, t):
                            x = t["threshold"] + tf.exp(u)
                            den = (
                                t["kstat"]
                                + ((x - t["nobs"]) / t["varnobs"])[..., None]
                                * t["norm_profile"]
                            )
                            beta = gamma_full_beta(t["kstat"], t["beta0"], den)
                            beta = tf.where(betamask, t["beta0"], beta)
                            betasafe = tf.where(
                                t["beta0"] == 0.0,
                                tf.constant(1.0, dtype=beta.dtype),
                                beta,
                            )
                            logbeta = tf.math.log(betasafe)
                            new_nexp = tf.reduce_sum(beta * t["norm_profile"], axis=-1)
                            # tf.square, not **2: the Hessian differentiates
                            # this three times (through the implicit Newton
                            # step), and the third derivative of r**2 is NaN
                            # at r == 0, i.e. a bin the profile fits exactly.
                            ln = 0.5 * tf.square(new_nexp - t["nobs"]) / t["varnobs"]
                            lbeta = tf.reduce_sum(
                                t["kstat"] * (beta - t["beta0"])
                                - t["kstat"] * t["beta0"] * (logbeta - t["logbeta0"]),
                                axis=-1,
                            )
                            return ln + lbeta

                        beta = self._newton_solve_nbeta(
                            fnll_nbeta=fnll_nbeta,
                            inputs=dict(
                                threshold=threshold,
                                kstat=kstat,
                                beta0=newton_beta0,
                                logbeta0=logbeta0,
                                norm_profile=norm_profile,
                                nobs=nobs,
                                varnobs=varnobs,
                            ),
                            chisq_fit=True,
                        )
                        beta = tf.where(on_threshold[:, None], beta_threshold, beta)

                    beta = tf.where(betamask, beta0, beta)
                elif self.binByBinStatType == "normal-multiplicative":
                    if self.binByBinStatMode == "lite":
                        beta = (
                            (nobs - n_zero_var) * n_active_safe / varnobs
                            + kstat * beta0
                        ) / (kstat + n_active_safe * n_active_safe / varnobs)
                        beta = tf.where(betamask, beta0, beta)

                    elif self.binByBinStatMode == "full":
                        norm_profile = norm[: self.indata.nbins]
                        n2kstat = tf.square(norm_profile) / kstat
                        n2kstat = tf.where(
                            betamask,
                            tf.constant(0.0, dtype=self.indata.dtype),
                            n2kstat,
                        )
                        n2kstatsum = tf.reduce_sum(n2kstat, axis=-1)
                        nbeta = (
                            nobs / varnobs * n2kstatsum
                            + tf.reduce_sum(norm_profile * beta0, axis=-1)
                        ) / (1 + 1 / varnobs * n2kstatsum)
                        beta = (
                            beta0
                            + (1 / varnobs * (nobs - nbeta))[..., None]
                            * norm_profile
                            / kstat
                        )
                        beta = tf.where(betamask, beta0, beta)
                elif self.binByBinStatType == "normal-additive":
                    sbeta = sbeta_profile
                    if self.binByBinStatMode == "lite":
                        beta = (sbeta * (nobs - nexp_profile) + varnobs * beta0) / (
                            varnobs + varbeta
                        )
                    elif self.binByBinStatMode == "full":
                        varbetasum = tf.reduce_sum(varbeta, axis=-1)
                        nbeta = (
                            tf.reduce_sum(sbeta * beta0, axis=-1)
                            + varbetasum / varnobs * (nobs - nexp_profile)
                        ) / (1 + varbetasum / varnobs)
                        beta = (
                            beta0
                            - sbeta * ((nexp_profile + nbeta - nobs) / varnobs)[:, None]
                        )
            elif self.covarianceFit:
                if self.binByBinStatType == "normal-multiplicative":
                    if self.binByBinStatMode == "lite":
                        n_active_m = tf.linalg.LinearOperatorDiag(n_active_safe)
                        A = (
                            n_active_m @ self.data_cov_inv @ n_active_m
                            + tf.linalg.diag(kstat)
                        )
                        b = (
                            n_active_m
                            @ (self.data_cov_inv @ (nobs - n_zero_var)[:, None])
                            + (kstat * beta0)[:, None]
                        )

                        # Cholesky solve sometimes does not give corret result
                        # chol = tf.linalg.cholesky(A)
                        # beta = tf.linalg.cholesky_solve(chol, b)
                        beta = tf.linalg.solve(A, b)
                        beta = tf.squeeze(beta, axis=-1)
                        beta = tf.where(betamask, beta0, beta)
                    elif self.binByBinStatMode == "full":
                        norm_profile = norm[: self.indata.nbins]

                        # first solve sum of processes
                        nbeta0 = tf.reduce_sum(norm_profile * beta0, axis=1)
                        n2kstat = tf.square(norm_profile) / kstat
                        n2kstat = tf.where(
                            betamask,
                            tf.constant(0.0, dtype=self.indata.dtype),
                            n2kstat,
                        )
                        n2kstatsum = tf.reduce_sum(n2kstat, axis=1)
                        n2kstatsum_m = tf.linalg.LinearOperatorDiag(n2kstatsum)

                        A = n2kstatsum_m @ self.data_cov_inv + tf.eye(
                            self.data_cov_inv.shape[0],
                            dtype=self.data_cov_inv.dtype,
                        )
                        b = (
                            n2kstatsum_m @ self.data_cov_inv @ (nobs[:, None])
                            + nbeta0[:, None]
                        )

                        # Cholesky solve sometimes does not give corret result
                        # chol = tf.linalg.cholesky(A)
                        # nbeta = tf.linalg.cholesky_solve(chol, b)
                        nbeta = tf.linalg.solve(A, b)

                        # now solve for beta [nprocesses x nbins]
                        beta = beta0 - norm_profile / kstat * (
                            self.data_cov_inv @ (nbeta - nobs[:, None])
                        )
                        beta = tf.where(betamask, beta0, beta)
                elif self.binByBinStatType == "normal-additive":
                    sbeta = sbeta_profile
                    if self.binByBinStatMode == "lite":
                        sbeta_m = tf.linalg.LinearOperatorDiag(sbeta)
                        rhs = (
                            sbeta_m
                            @ self.data_cov_inv
                            @ ((nobs - nexp_profile)[:, None])
                            + beta0[:, None]
                        )
                        if self.dynamic:
                            A = sbeta_m @ self.data_cov_inv @ sbeta_m + tf.eye(
                                self.data_cov_inv.shape[0],
                                dtype=self.data_cov_inv.dtype,
                            )
                            beta = tf.linalg.solve(A, rhs)
                        else:
                            beta = tf.linalg.lu_solve(*self.betaauxlu, rhs)
                        beta = tf.squeeze(beta, axis=-1)
                    elif self.binByBinStatMode == "full":
                        # first solve for sum of processes
                        sbetabeta0sum = tf.reduce_sum(sbeta * beta0, axis=1)
                        varbetasum = tf.reduce_sum(varbeta, axis=1)
                        varbetasum = tf.linalg.LinearOperatorDiag(varbetasum)

                        nbeta = tf.linalg.lu_solve(
                            *self.betaauxlu,
                            varbetasum
                            @ self.data_cov_inv
                            @ ((nobs - nexp_profile)[:, None])
                            + sbetabeta0sum[:, None],
                        )
                        # second solve for beta
                        beta = beta0 - sbeta * (
                            self.data_cov_inv
                            @ (nbeta + nexp_profile[:, None] - nobs[:, None])
                        )
            else:
                if self.binByBinStatType == "gamma":

                    if self.binByBinStatMode == "lite":
                        # Quadratic profile when zero-variance processes
                        # contribute (β scales only the finite-variance
                        # part, leaving n_zero_var unchanged). Reduces to
                        # the original closed form
                        # (nobs + k·β0) / (n_active + k) when
                        # n_zero_var == 0.
                        abeta = n_active_safe * (n_active_safe + kstat)
                        bbeta = (
                            n_active_safe * (n_zero_var - nobs - beta0 * kstat)
                            + kstat * n_zero_var
                        )
                        cbeta = -beta0 * kstat * n_zero_var
                        beta = solve_quad_eq(abeta, bbeta, cbeta)
                    elif self.binByBinStatMode == "full":
                        norm_profile = norm[: self.indata.nbins]
                        logbeta0 = logbeta0_all[: self.indata.nbins]

                        # Minimum total expected yield for which all betas are
                        # positive. Optimise in log-space u = log(x - threshold)
                        # so that x = threshold + exp(u) > threshold for any
                        # real u, guaranteeing den > 0 and beta > 0 without any
                        # clipping. Protect against zero norm_profile for
                        # masked processes (see chisqFit branch above), and
                        # for an unmasked entry with a zero template (an MC-stat
                        # fold half with no events of the process).
                        zero_norm = betamask | (norm_profile == 0.0)
                        norm_thresh = tf.where(
                            zero_norm, tf.ones_like(norm_profile), norm_profile
                        )
                        ratio = tf.where(
                            zero_norm,
                            tf.fill(
                                tf.shape(kstat),
                                tf.cast(float("inf"), kstat.dtype),
                            ),
                            kstat / norm_thresh,
                        )
                        threshold = nobs / tf.reduce_min(1.0 + ratio, axis=1)

                        # zero centres can put the minimum on the threshold,
                        # which the Newton solve does not reach
                        on_threshold, beta_threshold, newton_beta0 = (
                            gamma_full_threshold_profile(
                                kstat,
                                beta0,
                                norm_profile,
                                betamask,
                                zero_norm,
                                ratio,
                                threshold,
                            )
                        )

                        def fnll_nbeta(u, t):
                            x = t["threshold"] + tf.exp(u)
                            den = (1 - t["nobs"] / x)[..., None] * t[
                                "norm_profile"
                            ] + t["kstat"]
                            beta = gamma_full_beta(t["kstat"], t["beta0"], den)
                            beta = tf.where(betamask, t["beta0"], beta)
                            betasafe = tf.where(
                                t["beta0"] == 0.0,
                                tf.constant(1.0, dtype=beta.dtype),
                                beta,
                            )
                            logbeta = tf.math.log(betasafe)
                            new_nexp = tf.reduce_sum(beta * t["norm_profile"], axis=-1)
                            nexpsafe = tf.where(
                                t["nobs"] == 0.0,
                                tf.constant(1.0, dtype=new_nexp.dtype),
                                new_nexp,
                            )
                            lognexp = tf.math.log(nexpsafe)
                            ln = (
                                new_nexp
                                - t["nobs"]
                                - t["nobs"] * (lognexp - t["lognobs"])
                            )
                            lbeta = tf.reduce_sum(
                                t["kstat"] * (beta - t["beta0"])
                                - t["kstat"] * t["beta0"] * (logbeta - t["logbeta0"]),
                                axis=-1,
                            )
                            return ln + lbeta

                        beta = self._newton_solve_nbeta(
                            fnll_nbeta=fnll_nbeta,
                            inputs=dict(
                                threshold=threshold,
                                kstat=kstat,
                                beta0=newton_beta0,
                                logbeta0=logbeta0,
                                norm_profile=norm_profile,
                                nobs=nobs,
                                lognobs=lognobs,
                            ),
                            chisq_fit=False,
                        )
                        beta = tf.where(on_threshold[:, None], beta_threshold, beta)

                    beta = tf.where(betamask, beta0, beta)
                elif self.binByBinStatType == "normal-multiplicative":
                    if self.binByBinStatMode == "lite":
                        # Quadratic in β when zero-variance processes
                        # contribute. Reduces to a·β² + b·β + c = 0 with
                        # a = k, b = n_active - β0·k, c = -nobs when
                        # n_zero_var == 0.
                        abeta = kstat * n_active_safe
                        bbeta = (
                            n_active_safe**2
                            - kstat * beta0 * n_active_safe
                            + kstat * n_zero_var
                        )
                        cbeta = (
                            n_active_safe * (n_zero_var - nobs)
                            - kstat * beta0 * n_zero_var
                        )
                        beta = solve_quad_eq(abeta, bbeta, cbeta)
                        beta = tf.where(betamask, beta0, beta)
                    elif self.binByBinStatMode == "full":
                        norm_profile = norm[: self.indata.nbins]
                        n2kstat = tf.square(norm_profile) / kstat
                        n2kstat = tf.where(
                            betamask,
                            tf.constant(0.0, dtype=self.indata.dtype),
                            n2kstat,
                        )
                        pbeta = tf.reduce_sum(n2kstat - beta0 * norm_profile, axis=-1)
                        qbeta = -nobs * tf.reduce_sum(n2kstat, axis=-1)
                        nbeta = solve_quad_eq(1, pbeta, qbeta)
                        beta = (
                            beta0 + (nobs / nbeta - 1)[..., None] * norm_profile / kstat
                        )
                        beta = tf.where(betamask, beta0, beta)
                elif self.binByBinStatType == "normal-additive":
                    sbeta = sbeta_profile
                    if self.binByBinStatMode == "lite":
                        abeta = sbeta
                        abeta = tf.where(
                            varbeta == 0.0,
                            tf.constant(1.0, dtype=varbeta.dtype),
                            abeta,
                        )
                        bbeta = varbeta + nexp_profile - sbeta * beta0
                        cbeta = sbeta * (nexp_profile - nobs) - nexp_profile * beta0
                        beta = solve_quad_eq(abeta, bbeta, cbeta)
                        beta = tf.where(varbeta == 0.0, beta0, beta)
                    elif self.binByBinStatMode == "full":
                        norm_profile = norm[: self.indata.nbins]
                        qbeta = -nobs * tf.reduce_sum(varbeta, axis=-1)
                        pbeta = tf.reduce_sum(
                            varbeta - sbeta * beta0 - norm_profile, axis=-1
                        )
                        nbeta = solve_quad_eq(1, pbeta, qbeta)
                        beta = beta0 + (nobs / nbeta - 1)[..., None] * sbeta

            if self.indata.nbinsmasked:
                beta = tf.concat([beta, beta0_all[self.indata.nbins :]], axis=0)
        else:
            beta = self.beta if fixed_beta is None else fixed_beta

        # Add dummy tensor to allow convenient differentiation by beta even
        # when profiling
        if add_ubeta:
            beta = beta + self.ubeta

        betasel = beta[: nexp.shape[0]]
        if self.dynamic and self.binByBinStatType != "normal-additive":
            # the constraint acts on β; the yields see 1 + s·(β - 1)
            betasel = 1.0 + s_dyn * (betasel - 1.0)

        if self.binByBinStatType in ["gamma", "normal-multiplicative"]:
            betamask = self.betamask[: nexp.shape[0]]
            if self.binByBinStatMode == "full":
                if self.indata.betavar is not None and full:
                    # apply beta variations as normal scaling
                    n0 = self.indata.norm
                    sbeta = tf.math.sqrt(self.kstat[: self.indata.nbins])
                    dbeta = sbeta * (betasel[: self.indata.nbins] - 1)
                    dbeta = tf.where(
                        betamask[: self.indata.nbins], tf.zeros_like(dbeta), dbeta
                    )
                    var = tf.einsum("ijk,jk->ik", self.indata.betavar, dbeta)
                    safe_n0 = tf.where(n0 > 0, n0, 1.0)
                    ratio = var / safe_n0
                    norm = tf.where(n0 > 0, norm * (1 + ratio), norm)

                norm = tf.where(betamask, norm, betasel * norm)
                nexp = tf.reduce_sum(norm, -1)
            elif self.proc_zero_var_mask is not None:
                # β scales only finite-variance entries; zero-variance
                # entries (sumw2==0) pass through unchanged.
                zv_mask = self.proc_zero_var_mask[: nexp.shape[0]]
                scale = tf.where(
                    zv_mask | betamask[..., None],
                    tf.ones_like(norm),
                    betasel[..., None],
                )
                norm = norm * scale
                nexp = tf.reduce_sum(norm, -1)
            else:
                nexp = tf.where(betamask, nexp, nexp * betasel)
                if compute_norm:
                    norm = tf.where(
                        betamask[..., None], norm, betasel[..., None] * norm
                    )
        elif self.binByBinStatType == "normal-additive":
            if self.dynamic:
                sbeta = sbeta_dyn
            else:
                sbeta = self.sbeta[: nexp.shape[0]]
            if self.binByBinStatMode == "full":
                norm = norm + sbeta * betasel
                nexp = tf.reduce_sum(norm, -1)
            elif self.proc_zero_var_mask is not None:
                # Additive correction sbeta·β is distributed only over
                # finite-variance entries, weighted by their share of
                # n_active per bin.
                zv_mask = self.proc_zero_var_mask[: nexp.shape[0]]
                active_norm = tf.where(zv_mask, tf.zeros_like(norm), norm)
                n_active_bin = tf.reduce_sum(active_norm, axis=-1)
                n_active_bin_safe = tf.where(
                    n_active_bin > 0, n_active_bin, tf.ones_like(n_active_bin)
                )
                addition = (
                    sbeta[..., None]
                    * betasel[..., None]
                    * active_norm
                    / n_active_bin_safe[..., None]
                )
                norm = norm + addition
                nexp = tf.reduce_sum(norm, -1)
            else:
                nexpnorm = nexp[..., None]
                nexp = nexp + sbeta * betasel
                if compute_norm:
                    # distribute the change in yields proportionally across processes
                    norm = (
                        norm + sbeta[..., None] * betasel[..., None] * norm / nexpnorm
                    )

        return nexp, norm, beta

    # --- gamma + full Newton helper ---------------------------------------

    def _newton_solve_nbeta(self, *, fnll_nbeta, inputs, chisq_fit):
        """Numerical profile of β for the gamma + full mode.

        Uses Newton iteration on the per-bin scalar ``nbeta`` (in
        log-space ``u = log(x - threshold)``) to find the joint
        minimum of the data NLL + γ-constraint, then performs one
        differentiable Newton step at the converged value to restore
        the ``du*/dz`` gradients.

        ``fnll_nbeta(u, inputs)`` must take every tensor it depends on
        through the ``inputs`` dict. The loop runs on stop-gradient copies,
        so that no enclosing GradientTape or ForwardAccumulator records it:
        a recorded loop would keep the intermediates of every iteration
        for the backward pass (and across the vectorised directions of the
        Hessian), and a captured tf.Variable cannot be vectorised by
        tf.vectorized_map under a ForwardAccumulator (JVP global impacts).
        """
        inputs_stop = tf.nest.map_structure(tf.stop_gradient, inputs)

        def val_grad_hess_nbeta(u):
            with tf.GradientTape() as t2:
                t2.watch(u)
                with tf.GradientTape() as t1:
                    t1.watch(u)
                    val = fnll_nbeta(u, inputs_stop)
                grad = t1.gradient(val, u)
            hess = t2.gradient(grad, u)
            return val, grad, hess

        def body(i, u, edm):
            val, grad, hess = val_grad_hess_nbeta(u)
            safe_hess = tf.maximum(hess, 1e-8)
            step = tf.clip_by_value(grad / safe_hess, -1.0, 1.0)
            return i + 1, u - step, tf.reduce_max(0.5 * grad**2 / safe_hess)

        def cond(i, u, edm):
            return tf.logical_and(i < 50, edm > 1e-10)

        nobs = inputs["nobs"]
        i0 = tf.constant(0)
        u0 = tf.zeros_like(nobs)
        edm0 = tf.constant(tf.float64.max, dtype=nobs.dtype)
        # XLA needs a static upper bound on loop iterations to allocate
        # fixed-size tensor lists when the HVP is jit_compile=True.
        _, u, _ = tf.while_loop(
            cond, body, loop_vars=(i0, u0, edm0), maximum_iterations=50
        )

        # Implicit-function-theorem trick: one differentiable Newton step
        # at the converged value restores the du*/dz gradients, which do
        # not propagate through the loop.
        u_stop = tf.stop_gradient(u)
        with tf.GradientTape() as t2_imp:
            t2_imp.watch(u_stop)
            with tf.GradientTape() as t1_imp:
                t1_imp.watch(u_stop)
                val_imp = fnll_nbeta(u_stop, inputs)
            grad_imp = t1_imp.gradient(val_imp, u_stop)
        hess_imp = t2_imp.gradient(grad_imp, u_stop)
        safe_hess_imp = tf.maximum(hess_imp, 1e-8)
        u_diff = u_stop - grad_imp / safe_hess_imp

        kstat = inputs["kstat"]
        beta0 = inputs["beta0"]
        norm_profile = inputs["norm_profile"]
        x = inputs["threshold"] + tf.exp(u_diff)
        if chisq_fit:
            varnobs = inputs["varnobs"]
            den = kstat + ((x - nobs) / varnobs)[..., None] * norm_profile
        else:
            den = (1 - nobs / x)[..., None] * norm_profile + kstat
        return gamma_full_beta(kstat, beta0, den)

#!/usr/bin/env python3

import copy
from contextlib import contextmanager

import tensorflow as tf

tf.config.experimental.enable_op_determinism()

import time

import numpy as np
from scipy.stats import norm

from rabbit import asymptotic_limits, fitter, inputdata, parsing, workspace
from rabbit.mappings import helpers as mh
from rabbit.param_models import helpers as ph
from rabbit.param_models.param_model import Mu
from rabbit.snapshot import sibling_snapshot_path

from wums import output_tools, logging  # isort: skip

logger = None


def make_parser():
    parser = parsing.common_parser()
    # The background hypothesis is a regular point in the linear POI coordinate.
    parser.set_defaults(allowNegativeParam=True)
    parser.add_argument("--outname", default="limits.hdf5", help="output file name")
    parser.add_argument(
        "--modes",
        nargs="+",
        default=["gaussian", "likelihood"],
        type=str,
        choices=["gaussian", "likelihood"],
        help="Use quadratic profiles (gaussian), numerical profiles (likelihood), or both",
    )
    parser.add_argument(
        "--asymptoticLimits",
        nargs="+",
        default=[],
        type=str,
        help="Parameters defining the zero-signal hypothesis. With --mapping, report a limit on its scalar output.",
    )
    parser.add_argument(
        "--levels",
        nargs="+",
        default=[0.05],
        type=float,
        help="CLs thresholds (0.05 gives a 95%% upper limit)",
    )

    return parser


def _postfit_cov(fitter):
    """Postfit covariance at the current point, as rabbit_fit.py reports it: for
    an MC-stat de-biased fit the sandwich, with the curvature covariance kept
    for the adjusted likelihood contours (Fitter.mcstat_scan_adjustment)."""
    val, grad, hess = fitter.loss_val_grad_hess()
    edmval, bread, cov_curv, cov = fitter.mcstat_postfit_covariances(grad, hess)
    fitter.check_limit_covariance(bread, cov_curv)
    if not 0 <= float(edmval) <= 1e-4:
        raise RuntimeError(f"Limit reference fit is not stationary (EDM {edmval})")
    fitter.cov.assign(cov)
    if fitter.mcstat_debias_active:
        fitter.mcstat_cov_curv.assign(cov_curv)
        fitter.set_mcstat_scan_covariances(
            np.arange(int(fitter.x.shape[0])), cov_curv, cov
        )
    return edmval


def _mcstat_contour_factor(fitter, idx=None, mapping=None):
    """Adjustment of the likelihood-contour level for an MC-stat de-biased fit:
    the profile of the de-biased objective reaches q at q / factor, factor =
    curvature / reported variance of the parameter (idx) or of the scalar
    mapping output. 1 for an ordinary fit."""
    if not fitter.mcstat_scan_needs_adjustment():
        return 1.0
    if mapping is None:
        return float(fitter.mcstat_scan_adjustment([idx], [[1.0]])[0])

    def variance():
        _, aux = fitter.expected_events(mapping)
        return aux[0].numpy().item()

    var_reported = variance()
    cov = fitter.cov.numpy()
    fitter.cov.assign(fitter.mcstat_cov_curv)
    try:
        var_curv = variance()
    finally:
        fitter.cov.assign(cov)
    return float(var_curv / var_reported)


def _estimate(fit, idx, mapping):
    """Best fit and standard error in the units of the reported limit."""
    if mapping is None:
        return float(fit.get_x()[idx]), np.sqrt(float(fit.cov[idx, idx]))
    value, aux = fit.expected_events(mapping)
    if value.numpy().size != 1:
        raise ValueError(
            "An upper limit requires a mapping with exactly one output bin"
        )
    return value.numpy().item(), np.sqrt(aux[0].numpy().item())


@contextmanager
def _fixed(fit, indices):
    """Temporarily fix exact parameter names, preserving the caller's mask."""
    if not len(indices):
        yield
        return
    saved = fit.frozen_params
    try:
        fit.frozen_params = [*saved, *fit.parms[list(indices)]]
        fit.update_frozen_params()
        yield
    finally:
        fit.frozen_params = saved
        fit.update_frozen_params()


def _bin_nuisances(fit, bins, candidates=None):
    """Floating systematic indices touching these bins, in bounded chunks."""
    data = fit.indata
    shift = fit.param_model.nparams
    if candidates is None:
        candidates = {i for i in fit.floating_indices if i >= shift}
    if not candidates or not np.any(bins):
        return set()
    found = set()
    if data.sparse:
        selected_bins = tf.constant(np.pad(bins, (0, data.nbinsmasked)))
        entries = data.logk.indices
        for start in range(0, entries.shape[0], 65536):
            rows, columns = tf.unstack(entries[start : start + 65536], axis=1)
            bin_ids = tf.gather(data.norm.indices, rows)[:, 0]
            selected = tf.gather(selected_bins, bin_ids)
            systs = tf.unique(tf.boolean_mask(columns, selected) % data.nsyst).y
            found.update((systs.numpy() + shift).tolist())
            if candidates <= found:
                break
    else:
        # Bound the gather even when the selected bins span most of a large
        # card. Reduce the logk coefficients on device before transferring.
        rows = np.flatnonzero(bins)
        chunk = max(1, 2**20 // int(np.prod(data.logk.shape[1:])))
        for start in range(0, len(rows), chunk):
            entries = tf.gather(data.logk, rows[start : start + chunk])
            active = tf.reduce_any(tf.reshape(entries, [-1, data.nsyst]) != 0, axis=0)
            found.update((np.flatnonzero(active.numpy()) + shift).tolist())
            if candidates <= found:
                break
    return candidates & found


def _mu_template_support(fit, candidates):
    """Occupied unmasked bin indices and signs for independent Mu templates."""
    data = fit.indata
    support = {}
    nonnegative = set()
    if data.sparse:
        # Group the nonzero signal entries once. Preserve their COO bin order
        # within each process and avoid a dense bins-by-signals array.
        rows, procs = tf.unstack(data.norm.indices, axis=1)
        selected = (rows < data.nbins) & (procs < fit.param_model.npoi)
        selected = selected & (data.norm.values != 0)
        rows, procs = tf.boolean_mask(data.norm.indices, selected).numpy().T
        values = tf.boolean_mask(data.norm.values, selected).numpy()
        order = np.argsort(procs, kind="stable")
        procs, rows, values = procs[order], rows[order], values[order]
        for idx in candidates:
            lo, hi = np.searchsorted(procs, [idx, idx + 1])
            support[idx] = rows[lo:hi]
            if np.all(values[lo:hi] >= 0):
                nonnegative.add(idx)
    else:
        for idx in candidates:
            values = data.norm[: data.nbins, idx].numpy()
            support[idx] = np.flatnonzero(values)
            if np.all(values >= 0):
                nonnegative.add(idx)
    return support, nonnegative


def _empty_signal_boundaries(fit, tested, mapping):
    """Classify zero-curvature signal directions separately at the data null."""
    empty = fit.nobs.numpy() == 0
    if fit.chisqFit or fit.covarianceFit or not np.any(empty):
        return []
    original = fit.x.numpy()
    candidates = sorted(
        set(fit.floating_indices).intersection(
            set(range(fit.param_model.npoi)) | set(tested)
        )
    )
    support, nonnegative = {}, set()
    try:
        if type(fit.param_model) is Mu:
            support, nonnegative = _mu_template_support(
                fit, [idx for idx in candidates if idx < fit.param_model.npoi]
            )
        if len(support) != len(candidates):
            nominal = fit._expected_yield_noBBB().numpy()
            for idx in candidates:
                if idx in support:
                    continue
                shifted = original.copy()
                shifted[idx] += 1.0
                fit.x.assign(shifted)
                support[idx] = np.flatnonzero(
                    fit._expected_yield_noBBB().numpy() != nominal
                )
        only_empty = [
            i for i in candidates if support[i].size and np.all(empty[support[i]])
        ]
        if not only_empty:
            return []
        blinded = fit.blinding.blinded_parameter_mask()
        point = original.copy()
        # The data fit may have other, blinded POIs. Never translate their
        # physical null into the reported fit coordinates.
        for idx in only_empty:
            if not blinded[idx]:
                point[idx] = 0
        fit.x.assign(point)
        _, grad, hess = fit.loss_val_grad_hess()
        diag = tf.linalg.diag_part(hess).numpy()
        mean = fit._expected_yield_noBBB().numpy()
        gamma_lite = (
            type(fit.param_model) is Mu
            and fit.param_model.allowNegativeParam
            and fit.bbstat.enabled
            and fit.bbstat.binByBinStatMode == "lite"
            and fit.bbstat.binByBinStatType == "gamma"
            and not fit.bbstat.dynamic
            and not fit.mcstat_debias_active
        )
        pinned = []
        for idx in only_empty:
            shifted = point.copy()
            shifted[idx] += 1.0
            fit.x.assign(shifted)
            signal = fit._expected_yield_noBBB().numpy() - mean
            active = support[idx][mean[support[idx]] > 0]
            information = np.sum(signal[active] ** 2 / mean[active])
            flat = diag[idx] == 0 or (
                np.isfinite(information)
                and abs(diag[idx]) <= 100 * np.finfo(diag.dtype).eps * information
            )
            # Gamma-lite in an empty bin profiles to k*beta0*log(k+b+s*mu).
            # Its strictly positive slope, despite its negative curvature,
            # also gives a minimum at zero for a nonnegative signal template.
            monotone_gamma = (
                gamma_lite
                and idx in nonnegative
                and fit.cw[idx] == 0
                and np.all(signal[support[idx]] >= 0)
                and not any(
                    idx in t["indices"].numpy()
                    for t in fit.external_terms + fit.mcstat_terms
                )
            )
            if (
                np.isfinite(diag[idx])
                and np.isfinite(grad[idx])
                and grad[idx] >= 0
                and (flat or (diag[idx] < 0 and monotone_gamma))
            ):
                pinned.append(idx)
    finally:
        fit.x.assign(original)

    _check_empty_bin_independence(fit, pinned, support, nonnegative, tested, mapping)
    return pinned


def _has_monotone_empty_boundary(fit, idx, nonnegative):
    """Whether mu_idx = 0 minimizes the empty-bin NLL over mu_idx >= 0 for any
    values of the other parameters whose bin means stay nonnegative.

    In empty bins (n_b = 0) with multiplicative (log_normal) systematics and a
    nonnegative template, each touched bin contributes lambda_b (or
    k*beta0*log(1 + lambda_b/k) for static gamma-lite bbstat) to the NLL, so
    dNLL/dmu_idx = sum_b s_{ib}(theta) * w_b >= 0 regardless of shared POIs or
    nuisances, provided no prior, external term, regularizer, or debiasing term
    acts on mu_idx and bin means stay nonnegative (checked at the best fit and
    at every scan point by valid_limit_means()).
    """
    if (
        type(fit.param_model) is not Mu
        or not fit.param_model.allowNegativeParam
        or idx >= fit.param_model.npoi
    ):
        return False
    if idx not in nonnegative:
        return False
    if fit.indata.systematic_type != "log_normal":
        return False
    if float(fit.cw[idx]) != 0.0:
        return False
    if len(fit.regularizers) > 0 or fit.mcstat_debias_active:
        return False
    if any(idx in t["indices"].numpy() for t in fit.external_terms + fit.mcstat_terms):
        return False
    if fit.bbstat.enabled and not (
        fit.bbstat.binByBinStatMode == "lite"
        and fit.bbstat.binByBinStatType == "gamma"
        and not fit.bbstat.dynamic
    ):
        return False
    return True


def _check_empty_bin_independence(fit, pinned, support, nonnegative, tested, mapping):
    """Verify each empty-bin boundary held fixed stays at zero across profiles."""
    names = fit.parms.astype(str)
    blinded = fit.blinding.blinded_parameter_mask()
    for idx in pinned:
        if blinded[idx]:
            raise ValueError(f"Empty-bin boundary for {names[idx]} requires unblinding")
        if _has_monotone_empty_boundary(fit, idx, nonnegative) and (
            all(i == idx for i in tested) or mapping is None
        ):
            continue
        overlap = [
            j
            for j in support
            if j != idx
            and np.intersect1d(support[idx], support[j], assume_unique=True).size
        ]
        if overlap:
            others = ", ".join(names[overlap])
            raise ValueError(
                f"Shared empty-bin support for {names[idx]} and {others}; their individual boundaries are ambiguous"
            )
        if all(i == idx for i in tested):
            continue
        # A profile of another parameter may use this convention only for
        # independent signal strengths. Check template and auxiliary coupling.
        if type(fit.param_model) is not Mu or mapping is not None:
            raise ValueError(
                f"Cannot separate the empty-bin boundary for {names[idx]} from the requested model or mapping"
            )
        if fit._fold_debias_active() and (
            fit.indata.logk_folds is not None or fit.indata.logk_folds_delta is not None
        ):
            raise ValueError(
                f"Cannot certify empty-bin independence for {names[idx]} with fold-specific systematics"
            )
        local_bins = np.zeros(fit.indata.nbins, dtype=bool)
        local_bins[support[idx]] = True
        local = _bin_nuisances(fit, local_bins)
        shared = _bin_nuisances(fit, ~local_bins, candidates=local)
        if shared:
            raise ValueError(
                f"Empty-bin signal {names[idx]} shares nuisance parameters with other bins: {', '.join(names[sorted(shared)])}"
            )
        block = local | {idx}
        for term in fit.external_terms + fit.mcstat_terms:
            linked = set(term["indices"].numpy()).intersection(fit.floating_indices)
            if block & linked and linked - block:
                raise ValueError(
                    f"Empty-bin signal {names[idx]} is coupled to other parameters by {term['name']}"
                )


def _boundary_reference(fit, key, mu0, sigma, mapping):
    """Conditional NLL and its right-hand derivative at the physical null."""

    def profile(mu):
        return fit.profiled_nll_at_poi(key, mu, mapping=mapping)

    # Estimate the profile score after profiling every nuisance. Right-hand
    # differences keep all three points inside the tested domain.
    h = 0.01 * sigma
    ref = profile(mu0)
    d1 = profile(mu0 + h) - ref
    d2 = profile(mu0 + 2 * h) - ref
    score = (4 * d1 - d2) / (2 * h)
    if not np.isfinite(score) or score < 0 or min(d1, d2) < 0:
        return None
    return ref, score


def do_asymptotic_limits(
    args, fitter, ws, mapping=None, fit_data=False, data_variances=None
):
    names = list(fitter.parms.astype(str))
    indices = [names.index(key) for key in args.asymptoticLimits]
    if any(idx in fitter.frozen_indices for idx in indices):
        raise ValueError("A parameter requested for a limit is frozen")
    # A custom parameter model can choose squared storage independently of
    # the CLI flag. Its Jacobian d(mu)/d(sqrt(mu)) vanishes at the null.
    if not fitter.param_model.allowNegativeParam and any(
        idx < fitter.param_model.npoi for idx in indices
    ):
        raise ValueError("Limits at zero require a linearly stored signal strength")

    # Generate the null dataset at zero signal, irrespective of the starting
    # value specified by the model. Condition nuisances and their auxiliary
    # observations on the background-only fit when a dataset is available.
    fitter_asimov = copy.deepcopy(fitter)
    fitter_asimov.snapshot_file = sibling_snapshot_path(fitter.snapshot_file, "asimov")
    x = fitter_asimov.x.numpy()
    x[indices] = 0
    fitter_asimov.x.assign(x)
    pinned = []
    if fit_data:
        pinned = _empty_signal_boundaries(fitter_asimov, indices, mapping)
        fixed = sorted(set(indices) | set(pinned))
        x[fixed] = 0
        fitter_asimov.x.assign(x)
        with _fixed(fitter_asimov, fixed):
            if len(fitter_asimov.floating_indices):
                fitter_asimov.minimize()
            if not np.allclose(fitter_asimov.x.numpy()[fixed], 0, atol=1e-10):
                raise RuntimeError(
                    "The conditional fit moved a background-only parameter"
                )
        if fitter_asimov.bbstat.enabled:
            fitter_asimov._profile_beta()
            fitter_asimov.bbstat.set_beta0(fitter_asimov.bbstat.beta)

    fitter_asimov.x0.assign(
        tf.where(fitter_asimov.cw > 0, fitter_asimov.get_x(), fitter_asimov.x0)
    )
    null_yields = fitter_asimov.expected_yield()
    if not fitter_asimov.valid_limit_means(null_yields):
        raise ValueError(
            "Invalid Poisson expectation in the background-only Asimov model"
        )
    fitter_asimov.set_nobs(null_yields, data_variances)
    fitter_asimov.center_asimov_external_terms()
    fitter_asimov.set_mcstat_asimov(True)
    _postfit_cov(fitter_asimov)
    if fit_data:
        if pinned:
            fitter.x.assign(fitter_asimov.x)
        with _fixed(fitter, pinned):
            if len(fitter.floating_indices):
                fitter.minimize()
            valid_observed = fitter.valid_limit_means()
            if valid_observed and len(fitter.floating_indices):
                _postfit_cov(fitter)
        if not valid_observed:
            # A single fitted signal can also run outside the Poisson domain
            # when the empty bins are only part of its support. Verify the
            # one-sided minimum before taking that signal's bounded profile.
            if (
                pinned
                or len(indices) != 1
                or any(
                    j != indices[0] and j < fitter.param_model.npoi
                    for j in fitter.floating_indices
                )
                or not np.any(fitter.nobs.numpy() == 0)
            ):
                raise ValueError(
                    "Invalid Poisson expectation in the observed limit fit"
                )
            fitter.x.assign(fitter_asimov.x)
            pinned = indices

    clb_list = np.array([0.025, 0.16, 0.5, 0.84, 0.975])
    shape = (len(indices), len(args.levels))
    limits = np.full((*shape, len(clb_list)), np.nan)
    limits_obs = np.full(shape, np.nan)
    limits_nll = np.full_like(limits, np.nan)
    limits_nll_obs = np.full_like(limits_obs, np.nan)
    for i, (key, idx) in enumerate(zip(args.asymptoticLimits, indices)):
        # The remaining independent empty-bin directions stay on their
        # physical boundaries throughout this observed parameter's scan.
        with _fixed(fitter, [j for j in pinned if j != idx]):
            xbest, xerr = _estimate(fitter_asimov, idx, mapping)
            if not np.isfinite(xerr) or xerr <= 0:
                raise ValueError(f"No finite positive Asimov uncertainty for {key}")
            if fit_data and idx not in pinned:
                xobs, xobs_err = _estimate(fitter, idx, mapping)
                muhat = xobs
                nll_obs = float(fitter.reduced_nll())
            elif fit_data:
                ref = _boundary_reference(fitter, key, xbest, xerr, mapping)
                if ref is None:
                    raise ValueError(
                        f"The observed profile for {key} has no minimum at its empty-bin boundary"
                    )
                nll_obs, score = ref
                muhat = xbest
                # The observed Hessian cannot supply a Gaussian uncertainty here.
                # Use the local score and background expected information instead.
                xobs_err = xerr
                factor = _mcstat_contour_factor(fitter_asimov, idx, mapping)
                xobs = xbest - score * factor * xerr**2
                logger.warning(
                    f"Using the physical boundary for the observed {key} profile "
                    "and the background expected information for its Gaussian limit"
                )
            if "likelihood" in args.modes:
                nll_asimov = float(fitter_asimov.reduced_nll())
                factor_asimov = _mcstat_contour_factor(fitter_asimov, idx, mapping)
                if fit_data:
                    factor_obs = (
                        _mcstat_contour_factor(fitter, idx, mapping)
                        if idx not in pinned
                        else factor_asimov
                    )

            for j, cl_s in enumerate(args.levels):
                for k, cl_b in enumerate(clb_list):
                    if "gaussian" in args.modes:
                        limits[i, j, k] = xbest + xerr * (
                            norm.ppf(cl_b) - norm.ppf(cl_b * cl_s)
                        )
                    if "likelihood" in args.modes:
                        limits_nll[i, j, k] = (
                            asymptotic_limits.compute_expected_likelihood_limit(
                                fitter_asimov,
                                nll_asimov,
                                key,
                                cl_s,
                                cl_b,
                                mu0=xbest,
                                sigma=xerr,
                                mapping=mapping,
                                contour_factor=factor_asimov,
                            )
                        )

                if "gaussian" in args.modes and fit_data:
                    limits_obs[i, j] = asymptotic_limits.compute_gaussian_limit(
                        key, xobs, xobs_err, xerr, cl_s, mu0=xbest
                    )
                if "likelihood" in args.modes and fit_data:
                    limits_nll_obs[i, j] = asymptotic_limits.compute_likelihood_limit(
                        fitter,
                        fitter_asimov,
                        nll_obs,
                        nll_asimov,
                        key,
                        cl_s,
                        muhat=muhat,
                        mu0=xbest,
                        sigma=xerr,
                        mapping=mapping,
                        contour_factor=factor_obs,
                        contour_factor_asimov=factor_asimov,
                    )

    if "gaussian" in args.modes:
        ws.add_limits_hist(
            limits,
            args.asymptoticLimits,
            args.levels,
            clb_list,
            base_name="gaussian_asymptoticLimits_expected",
        )

        if fit_data:
            ws.add_limits_hist(
                limits_obs,
                args.asymptoticLimits,
                args.levels,
                base_name="gaussian_asymptoticLimits_observed",
            )

    if "likelihood" in args.modes:
        ws.add_limits_hist(
            limits_nll,
            args.asymptoticLimits,
            args.levels,
            clb_list,
            base_name="likelihood_asymptoticLimits_expected",
        )

        if fit_data:
            ws.add_limits_hist(
                limits_nll_obs,
                args.asymptoticLimits,
                args.levels,
                base_name="likelihood_asymptoticLimits_observed",
            )


def main():
    start_time = time.time()
    args = make_parser().parse_args()

    # --nDevices/--devices come from the shared common_parser, but this script
    # builds a plain Fitter and never calls make_fitter or pick_physical_gpus,
    # so they would parse and then do nothing. Refuse rather than run a
    # single-device fit for someone who asked for sharding precisely because a
    # single device was not enough. Sharding is not simply unwired here: limits
    # generate toys, and toyassign is one of the paths multi-device refuses
    # (it runs over all bins on one device).
    if getattr(args, "nDevices", 1) > 1:
        raise Exception(
            "--nDevices > 1 is not supported by rabbit_limit.py: limit scans "
            "generate toys, and toy generation is not available in "
            "multi-device mode. Run the limit single-device."
        )
    if getattr(args, "devices", None):
        raise Exception(
            "--devices is not supported by rabbit_limit.py: the selection is "
            "applied by pick_physical_gpus, which this script never calls, so "
            "the run would land on the default GPU instead of the one asked "
            "for. Use CUDA_VISIBLE_DEVICES to pin the limit scan."
        )

    if not args.asymptoticLimits:
        raise ValueError("Specify the parameter(s) to test with --asymptoticLimits")
    if args.noHessian:
        raise ValueError("Asymptotic limits require the postfit covariance")
    if any(not 0 < level < 1 for level in args.levels):
        raise ValueError("--levels must lie strictly between 0 and 1")
    if args.constraints or args.regularization:
        raise ValueError(
            "Limit scans do not implement --constraints or --regularization"
        )
    if args.mapping and len(args.asymptoticLimits) != 1:
        raise ValueError("Specify one generating parameter for a mapped upper limit")
    if len(args.mapping) > 1:
        raise ValueError("Specify one scalar mapping per limit run")

    if args.eager:
        tf.config.run_functions_eagerly(True)

    global logger
    logger = logging.setup_logger(__file__, args.verbose, args.noColorLogger)

    # make list of fits with -1: asimov; 0: fit to data; >=1: toy
    fits = np.concatenate(
        [np.array([x]) if x <= 0 else 1 + np.arange(x, dtype=int) for x in args.toys]
    )
    blinded_fits = [f == 0 or (f > 0 and args.toysDataMode == "observed") for f in fits]

    indata = inputdata.FitInputData(args.filename, args.pseudoData)

    model_specs = args.paramModel or [["Mu"]]
    param_model = ph.load_models(model_specs, indata, **vars(args))

    ifitter = fitter.Fitter(indata, param_model, args, do_blinding=any(blinded_fits))

    if any(blinded_fits):
        # An observed limit in physical units would reveal a blinded result.
        # A general mapping may depend on any of the blinded coordinates.
        blinded = ifitter.blinding.blinded_parameter_mask(armed=False)
        tested = np.isin(ifitter.parms.astype(str), args.asymptoticLimits)
        if np.any(blinded if args.mapping else blinded[tested]):
            raise ValueError(
                "Observed-data limits require unblinding the tested parameters "
                "(all parameters for a mapping). Use --unblind or request "
                "expected limits with -t -1."
            )

    # mapping for observables and parameters
    if len(args.mapping) > 0:
        margs = args.mapping[0]
        mapping = mh.load_mapping(margs[0], indata, *margs[1:])
    else:
        mapping = None

    np.random.seed(args.seed)
    tf.random.set_seed(args.seed)

    # pass meta data into output file
    meta = {
        "meta_info": output_tools.make_meta_info_dict(args=args),
        "meta_info_input": ifitter.indata.metadata,
        "procs": ifitter.indata.procs,
        "pois": ifitter.param_model.params[: ifitter.param_model.npoi],
        "nois": ifitter.parms[ifitter.param_model.nparams :][indata.noiidxs],
    }

    with workspace.Workspace(
        args.outpath,
        args.outname,
        postfix=args.postfix,
        fitter=ifitter,
    ) as ws:

        ws.write_meta(meta=meta)

        init_time = time.time()
        prefit_time = []
        postfit_time = []
        fit_time = []

        for i, ifit in enumerate(fits):

            if args.pseudoData is None:
                datasets = zip([ifitter.indata.data_obs], [ifitter.indata.data_var])
            else:
                # shape nobs x npseudodata
                datasets = zip(
                    tf.transpose(indata.pseudodata_obs),
                    (
                        tf.transpose(indata.pseudodata_var)
                        if indata.pseudodata_var is not None
                        else [None] * indata.pseudodata_obs.shape[-1]
                    ),
                )

            # loop over (pseudo)data sets
            for j, (data_values, data_variances) in enumerate(datasets):
                group = ["results"]

                ifitter.defaultassign()
                limit_variances = data_variances
                if ifit == -1:
                    group.append("asimov")
                    # The background-only dataset is generated in do_asymptotic_limits.
                else:
                    if ifit == 0:
                        # with its data variances, as the toys: the chi2
                        # variances of --chisqVariance data (None: Poisson)
                        ifitter.set_nobs(data_values, data_variances)
                    elif ifit >= 1:
                        group.append(f"toy{ifit}")
                        ifitter.toyassign(
                            data_values,
                            data_variances,
                            syst_randomize=args.toysSystRandomize,
                            data_randomize=args.toysDataRandomize,
                            data_mode=args.toysDataMode,
                            randomize_parameters=args.toysRandomizeParameters,
                        )
                        if args.toysDataRandomize == "poisson":
                            limit_variances = None
                        elif args.toysDataRandomize == "normal" and ifitter.chisqFit:
                            limit_variances = tf.identity(ifitter.varnobs)

                if args.pseudoData is not None:
                    # label each pseudodata set
                    group.append(indata.pseudodatanames[j])

                ws.add_parms_hist(
                    values=ifitter.x,
                    variances=ifitter.var_prefit,
                    hist_name="parms_prefit",
                )

                prefit_time.append(time.time())

                ifitter.set_blinding_offsets(blind=blinded_fits[i])
                ifitter.set_mcstat_asimov(False)
                do_asymptotic_limits(
                    args,
                    ifitter,
                    ws,
                    mapping=mapping,
                    fit_data=ifit >= 0,
                    data_variances=limit_variances,
                )
                fit_time.append(time.time())

                ws.dump_and_flush("_".join(group))
                postfit_time.append(time.time())

    end_time = time.time()
    logger.info(f"{end_time - start_time:.2f} seconds total time")
    logger.debug(f"{init_time - start_time:.2f} seconds initialization time")
    for i, ifit in enumerate(fits):
        logger.debug(f"For fit {ifit}:")
        dt = init_time if i == 0 else fit_time[i - 1]
        t0 = prefit_time[i] - dt
        t1 = fit_time[i] - prefit_time[i]
        t2 = postfit_time[i] - fit_time[i]
        logger.debug(f"{t0:.2f} seconds for prefit")
        logger.debug(f"{t1:.2f} seconds for fit")
        logger.debug(f"{t2:.2f} seconds for postfit")


if __name__ == "__main__":
    main()

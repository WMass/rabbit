#!/usr/bin/env python3

import copy

import tensorflow as tf

tf.config.experimental.enable_op_determinism()

import time

import numpy as np
from scipy.stats import norm

from rabbit import asymptotic_limits, fitter, inputdata, parsing, workspace
from rabbit.mappings import helpers as mh
from rabbit.param_models import helpers as ph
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
        help="CLs thresholds (0.05 gives a 95% upper limit)",
    )

    return parser


def _postfit_cov(fitter):
    """Postfit covariance at the current point, as rabbit_fit.py reports it: for
    an MC-stat de-biased fit the sandwich, with the curvature covariance kept
    for the adjusted likelihood contours (Fitter.mcstat_scan_adjustment)."""
    val, grad, hess = fitter.loss_val_grad_hess()
    edmval, _, cov_curv, cov = fitter.mcstat_postfit_covariances(grad, hess)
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


def _empty_signal_bins(fit, null_point, indices, scales):
    """Does each target change only empty bins and lack observed curvature?"""
    original = fit.x.numpy()
    fit.x.assign(null_point)
    try:
        populated = fit.nobs.numpy() > 0
        nominal = fit._expected_yield_noBBB().numpy()
        for idx, scale in zip(indices, scales):
            shifted = null_point.copy()
            shifted[idx] += scale
            fit.x.assign(shifted)
            delta = fit._expected_yield_noBBB().numpy() - nominal
            if not np.any(delta[~populated]) or np.any(delta[populated]):
                return False
        fit.x.assign(null_point)
        _, grad, hess = fit.loss_val_grad_hess()
        # Test the directions actually requested. An indefinite nuisance
        # block at the null says nothing about the signal reference.
        curvature = tf.gather(tf.linalg.diag_part(hess), indices).numpy()
        return np.all(grad.numpy()[indices] >= 0) and np.all(
            curvature * scales**2 <= 1e-10
        )
    finally:
        fit.x.assign(original)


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


def _fit_observed(fit, asimov, keys, indices, mapping):
    """Return conditional references when an unrestricted Poisson fit is invalid."""
    null_point = asimov.x.numpy()

    def boundary_references():
        original = fit.x.numpy()
        fit.x.assign(null_point)
        try:
            refs = {}
            for key, idx in zip(keys, indices):
                mu0, sigma = _estimate(asimov, idx, mapping)
                ref = _boundary_reference(fit, key, mu0, sigma, mapping)
                if ref is None:
                    return None
                refs[key] = ref
            return refs
        finally:
            fit.x.assign(original)

    empty_poisson = (
        not fit.chisqFit and not fit.covarianceFit and np.any(fit.nobs.numpy() == 0)
    )
    if empty_poisson:
        scales = np.sqrt([float(asimov.cov[idx, idx]) for idx in indices])
        if _empty_signal_bins(fit, null_point, indices, scales):
            refs = boundary_references()
            if refs is not None:
                fit.x.assign(null_point)
                return refs

    fit.minimize()
    if not fit.valid_limit_means():
        if empty_poisson:
            refs = boundary_references()
            if refs is not None:
                fit.x.assign(null_point)
                return refs
        raise ValueError("Invalid Poisson expectation in the observed limit fit")
    _postfit_cov(fit)
    return {}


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
    if fit_data:
        frozen = list(fitter_asimov.frozen_params)
        fitter_asimov.frozen_params.extend(fitter_asimov.parms[indices])
        fitter_asimov.update_frozen_params()
        if len(fitter_asimov.floating_indices):
            fitter_asimov.minimize()
        if not np.allclose(fitter_asimov.x.numpy()[indices], 0, atol=1e-10):
            raise RuntimeError("The conditional fit moved a background-only parameter")
        fitter_asimov.frozen_params = frozen
        fitter_asimov.update_frozen_params()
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
    boundary = (
        _fit_observed(fitter, fitter_asimov, args.asymptoticLimits, indices, mapping)
        if fit_data
        else {}
    )

    clb_list = np.array([0.025, 0.16, 0.5, 0.84, 0.975])
    shape = (len(indices), len(args.levels))
    limits = np.full((*shape, len(clb_list)), np.nan)
    limits_obs = np.full(shape, np.nan)
    limits_nll = np.full_like(limits, np.nan)
    limits_nll_obs = np.full_like(limits_obs, np.nan)
    for i, (key, idx) in enumerate(zip(args.asymptoticLimits, indices)):
        xbest, xerr = _estimate(fitter_asimov, idx, mapping)
        if not np.isfinite(xerr) or xerr <= 0:
            raise ValueError(f"No finite positive Asimov uncertainty for {key}")
        if fit_data and key not in boundary:
            xobs, xobs_err = _estimate(fitter, idx, mapping)
            muhat = xobs
            nll_obs = float(fitter.reduced_nll())
        elif fit_data:
            nll_obs, score = boundary[key]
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
                    if key not in boundary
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

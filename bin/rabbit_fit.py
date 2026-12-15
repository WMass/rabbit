#!/usr/bin/env python3

# Enable XLA's multi-threaded Eigen path on CPU before importing tensorflow.
# This must be set before any TF import (including transitive) because XLA
# parses XLA_FLAGS once during runtime initialization. Measured ~1.3x speedup
# on dense large-model HVP/loss+grad on a many-core system, no downside.
# Users who set their own XLA_FLAGS keep theirs and we append.
import os as _os

_xla_default = "--xla_cpu_multi_thread_eigen=true"
_existing = _os.environ.get("XLA_FLAGS", "")
if "xla_cpu_multi_thread_eigen" not in _existing:
    _os.environ["XLA_FLAGS"] = (
        f"{_existing} {_xla_default}".strip() if _existing else _xla_default
    )

import copy

import tensorflow as tf

tf.config.experimental.enable_op_determinism()

import time

import numpy as np
from scipy.stats import chi2

from rabbit import fitter, inputdata, parsing, snapshot, workspace
from rabbit.callbacks import NoAcceptedStepError
from rabbit.constraints import helpers as ch
from rabbit.constraints import postfit as cpostfit
from rabbit.mappings import helpers as mh
from rabbit.mappings import mapping as mp
from rabbit.param_models import helpers as ph
from rabbit.param_models import param_model
from rabbit.regularization import helpers as rh
from rabbit.regularization.lcurve import l_curve_optimize_tau, l_curve_scan_tau
from rabbit.tfhelpers import edmval_cov

from wums import output_tools, logging  # isort: skip

logger = None


def make_parser():
    parser = parsing.common_parser()
    parser.add_argument("--outname", default="fitresults.hdf5", help="output file name")
    parser.add_argument(
        "--fullNll",
        action="store_true",
        help="Calculate and store full value of -log(L)",
    )
    parser.add_argument(
        "--contourScan",
        default=None,
        type=str,
        nargs="*",
        help="run likelihood contour scan on the specified variables, specify w/o argument for all parameters",
    )
    parser.add_argument(
        "--contourLevels",
        default=[1.0, 2.0],
        type=float,
        nargs="+",
        help="Confidence level in standard deviations for contour scans (1 = 1 sigma = 68%%)",
    )
    parser.add_argument(
        "--contourScan2D",
        default=None,
        type=str,
        nargs="+",
        action="append",
        help="run likelihood contour scan on the specified variable pairs",
    )
    parser.add_argument(
        "--significance",
        default=None,
        type=str,
        nargs="*",
        help="Discovery significance of the given POIs, of all POIs without an "
        "argument: q0 = 2*(NLL(POI = 0) - NLL_min) with every other parameter "
        "profiled (the other POIs too), one-sided (0 for a best fit at or "
        "below 0), Z = sqrt(q0), "
        "p0 = Phi(-Z). With -t -1 it is the expected significance at "
        "--expectSignal. A fit to data needs the POI unblinded (--unblind). "
        "Stored as results['significance'][POI] = {q0, Z, p0, poi_hat}.",
    )
    parser.add_argument(
        "--scan",
        default=None,
        type=str,
        nargs="*",
        help="run likelihood scan on the specified variables, specify w/o argument for all parameters",
    )
    parser.add_argument(
        "--scan2D",
        default=None,
        type=str,
        nargs="+",
        action="append",
        help="run 2D likelihood scan on the specified variable pairs",
    )
    parser.add_argument(
        "--scanPoints",
        default=15,
        type=int,
        help="default number of points for likelihood scan",
    )
    parser.add_argument(
        "--scanRange",
        default=3.0,
        type=float,
        help="default scan range in terms of hessian uncertainty",
    )
    parser.add_argument(
        "--scanRangeUsePrefit",
        default=False,
        action="store_true",
        help="use prefit uncertainty to define scan range",
    )
    parser.add_argument(
        "--scanSaveDetail",
        default=False,
        action="store_true",
        help="store the full parameter vector and per-point convergence "
        "diagnostics (edmval, gradient sup-norm, minimiser status, iterations, "
        "wall time) at every likelihood scan point. Costs one gradient "
        "evaluation and one CG solve per point, and ~8 bytes x nparams x "
        "nscanpoints of output; without it a scan records only its dnll curve, "
        "and neither the points it visited nor whether they converged can be "
        "recovered afterwards.",
    )
    parser.add_argument(
        "--prefitOnly",
        default=False,
        action="store_true",
        help="Only compute prefit outputs",
    )
    parser.add_argument(
        "--saveHists",
        default=False,
        action="store_true",
        help="save prefit and postfit histograms",
    )
    parser.add_argument(
        "--saveHistsPerProcess",
        default=False,
        action="store_true",
        help="save prefit and postfit histograms for each process",
    )
    parser.add_argument(
        "--computeHistErrors",
        default=False,
        action="store_true",
        help="propagate uncertainties to inclusive prefit and postfit histograms",
    )
    parser.add_argument(
        "--computeHistErrorsPerProcess",
        default=False,
        action="store_true",
        help="propagate uncertainties to prefit and postfit histograms for each process",
    )
    parser.add_argument(
        "--computeHistCov",
        default=False,
        action="store_true",
        help="propagate covariance of histogram bins (inclusive in processes)",
    )
    parser.add_argument(
        "--computeHistImpacts",
        default=False,
        action="store_true",
        help="propagate global impacts on histogram bins (inclusive in processes)",
    )
    parser.add_argument(
        "--computeHistGaussianImpacts",
        default=False,
        action="store_true",
        help="propagate gaussian global impacts on histogram bins (inclusive in processes)",
    )
    parser.add_argument(
        "--computeVariations",
        default=False,
        action="store_true",
        help="save postfit histograms with each noi varied up to down",
    )
    parser.add_argument(
        "--computeSaturatedProjectionTests",
        default=False,
        action="store_true",
        help="Compute the saturated likelihood test for mappings that are a selection "
        "and a summation of input bins, e.g. 'Select' and 'Project' mappings",
    )
    parser.add_argument(
        "--noSaturatedHessianReuse",
        default=False,
        action="store_true",
        help="With --computeSaturatedProjectionTests and --precondition: do not "
        "reuse the post-fit Hessian for the saturated fit's first preconditioner, "
        "but compute that Hessian again (the same matrix, to round-off). By default "
        "it is reused when it is exactly the same matrix (see "
        "Fitter.seed_fit_hess_from), which saves one full dense Hessian per "
        "projection.",
    )
    parser.add_argument(
        "--noChi2",
        default=False,
        action="store_true",
        help="Do not compute chi2 on prefit/postfit histograms",
    )
    parser.add_argument(
        "--externalPostfit",
        default=None,
        type=str,
        help="load posfit nuisance parameters and covariance from result of an external fit.",
    )
    parser.add_argument(
        "--externalPostfitResult",
        default=None,
        type=str,
        help="Specify result from external postfit file",
    )
    parser.add_argument(
        "--noFit",
        default=False,
        action="store_true",
        help="Do not not perform the minimization.",
    )
    parser.add_argument(
        "--noPostfitProfileBB",
        default=False,
        action="store_true",
        help="Do not profile the bin-by-bin parameters in the postfit (e.g. if parameters are loaded from another fit using --externalPostfit and/or no data is available to be profiled).",
    )
    parser.add_argument(
        "--doImpacts",
        default=False,
        action="store_true",
        help="Compute impacts on POIs per nuisance parameter and per-nuisance parameter group",
    )
    parser.add_argument(
        "--globalImpacts",
        default=False,
        action="store_true",
        help="compute impacts in terms of variations from the likelihood of global observables (as opposed to nuisance parameters directly)",
    )
    parser.add_argument(
        "--gaussianGlobalImpacts",
        default=False,
        action="store_true",
        help="compute impacts in terms of variations of global observables in the fully gaussian approximation (as opposed to nuisance parameters directly)",
    )
    parser.add_argument(
        "--globalImpactsDisableJVP",
        default=False,
        action="store_true",
        help="""
        Compute global impacts on parameters and observables in the traditional 'backward mode'
        instead of the 'forward mode' implementation using jacobian vector products (JVP).
        Forward mode is much faster and leaner with --binByBinStatMode full and for impacts on parameters;
        backward mode can use less memory for impacts on many observable bins with --binByBinStatMode lite.
        """,
    )
    parser.add_argument(
        "--globalImpactsEager",
        choices=["auto", "on", "off"],
        default="auto",
        help=(
            "Execution mode for global_impacts_parms: "
            "'auto' (default) runs eagerly for dense models when no inner pfor/Jacobian "
            "loop is needed (--noBinByBinStat, or JVP mode with at most one POI/NOI target) "
            "and uses @tf.function graph mode otherwise (sparse models, "
            "--globalImpactsDisableJVP, or multi-target fits); "
            "'on' forces eager mode (falling back to graph mode for sparse models); "
            "'off' forces @tf.function graph mode (useful across many toys/pseudodata sets)."
        ),
    )
    parser.add_argument(
        "--nonProfiledImpacts",
        default=False,
        action="store_true",
        help="compute impacts of frozen (non-profiled) systematics",
    )
    parser.add_argument(
        "--asymImpacts",
        default=False,
        action="store_true",
        help="Compute traditional asymmetric impacts on POIs by running a "
        "Delta(2NLL)=1 contour scan per nuisance. All nuisances are scanned "
        "by default; restrict with --asymImpactsInclude/--asymImpactsExclude.",
    )
    parser.add_argument(
        "--asymImpactsInclude",
        default=None,
        nargs="+",
        help="Regex(es) restricting which nuisances are scanned for --asymImpacts.",
    )
    parser.add_argument(
        "--asymImpactsExclude",
        default=None,
        nargs="+",
        help="Regex(es) excluding nuisances from --asymImpacts.",
    )
    parser.add_argument(
        "--asymImpactsHess",
        default="exact",
        choices=fitter.CONTOUR_HESS_MODES,
        help="Constraint-Hessian mode for the contour-scan in --asymImpacts. "
        "'exact' rebuilds the full N x N NLL Hessian each iteration (slow, "
        "reference). 'hvp' uses Hessian-vector products via a LinearOperator "
        "(exact, typically fastest for large N). 'frozen' uses cov^-1 from "
        "the postfit as a constant Hessian (cheapest but produces silent "
        "failures on non-Gaussian profiles -- speed reference only). "
        "'bfgs'/'sr1' use a quasi-Newton estimate built up from the gradient "
        "sequence (no extra TF calls per iteration; may need more iterations).",
    )
    parser.add_argument(
        "--asymImpactsTol",
        default=1e-6,
        type=float,
        help="trust-constr xtol/gtol for the --asymImpacts contour-scan. "
        "Looser values (e.g. 1e-3) terminate before the iterate is on the "
        "Delta(2NLL)=q contour, producing silent constraint violations. "
        "Tighter values (1e-5, 1e-6) are slower with no benefit unless your "
        "fit has nuisances whose profile is far from quadratic.",
    )
    parser.add_argument(
        "--globalAsymImpacts",
        default=False,
        action="store_true",
        help="Compute fully likelihood-based asymmetric global impacts on POIs "
        "by shifting each constrained nuisance's theta0 by +/- 1 prefit sigma "
        "and re-running the fit. In the Gaussian limit this reproduces "
        "--gaussianGlobalImpacts; deviations measure non-Gaussianity of the "
        "joint profile. Cost is N_selected x 2 full minimizations -- gate with "
        "--globalAsymImpactsInclude in practice.",
    )
    parser.add_argument(
        "--globalAsymImpactsInclude",
        default=None,
        nargs="+",
        help="Regex(es) restricting which nuisances are scanned for "
        "--globalAsymImpacts.",
    )
    parser.add_argument(
        "--globalAsymImpactsExclude",
        default=None,
        nargs="+",
        help="Regex(es) excluding nuisances from --globalAsymImpacts.",
    )
    parser.add_argument(
        "--globalAsymImpactsSigma",
        default=1.0,
        type=float,
        help="theta0 shift magnitude for --globalAsymImpacts, in units of the "
        "prefit constraint width (1.0 = 1 prefit sigma).",
    )
    parser.add_argument(
        "--globalAsymImpactsLinearWarmstart",
        default=False,
        action="store_true",
        help="EXPERIMENTAL: warm-start each --globalAsymImpacts refit at the "
        "Gaussian-approximation new minimum x_nom + dxdx0[:, source] * shift "
        "(same Jacobian as --gaussianGlobalImpacts). On near-Gaussian "
        "sources this should reduce per-source refit cost by 10-50x. "
        "Adds one --gaussianGlobalImpacts-equivalent precompute up front. "
        "Off by default until validated on real tensors.",
    )
    parser.add_argument(
        "--lCurveScan",
        default=False,
        action="store_true",
        help="For use with regularization, scan the L curve versus values for tau",
    )
    parser.add_argument(
        "--lCurveOptimize",
        default=False,
        action="store_true",
        help="For use with regularization, find the value of tau that maximizes the curvature",
    )
    parser.add_argument(
        "--regularizationStrength",
        default=0.0,
        type=float,
        help="For use with regularization, set the regularization strength (tau)",
    )

    return parser


def save_observed_hists(args, mappings, fitter, ws):
    for mapping in mappings:
        if not mapping.has_data:
            continue

        print(f"Save data histogram for {mapping.key}")
        ws.add_observed_hists(
            mapping,
            fitter.indata.data_obs,
            fitter.nobs.value(),
            fitter.indata.data_var,
            fitter.varnobs.value() if fitter.varnobs is not None else None,
            fitter.indata.data_cov_inv,
            fitter.data_cov_inv.numpy() if fitter.data_cov_inv is not None else None,
        )


def save_hists(
    args,
    mappings,
    fitter,
    ws,
    prefit=True,
    profile=False,
    blind=False,
    postfit_hess=None,
):

    for mapping in mappings:
        logger.info(f"Save inclusive histogram for {mapping.key}")

        if prefit and mapping.skip_prefit:
            continue

        if not mapping.skip_incusive:
            exp, aux = fitter.expected_events(
                mapping,
                inclusive=True,
                compute_variance=args.computeHistErrors,
                compute_cov=args.computeHistCov,
                compute_chi2=not args.noChi2 and mapping.has_data,
                compute_global_impacts=args.computeHistImpacts,
                compute_gaussian_global_impacts=args.computeHistGaussianImpacts,
                profile=profile,
            )

            ws.add_expected_hists(
                mapping,
                exp,
                var=aux[0],
                cov=aux[1],
                impacts=aux[2],
                impacts_grouped=aux[3],
                gaussian_impacts=aux[4],
                gaussian_impacts_grouped=aux[5],
                prefit=prefit,
            )

            if aux[-2] is not None:
                chi2val = float(aux[-2])
                ndf = int(aux[-1])
                p_val = chi2.sf(chi2val, ndf)

                logger.info("Linear chi2:")
                logger.info(f"    ndof: {ndf}")
                logger.info(f"    chi2/ndf = {chi2val:.2f}/{ndf}")
                logger.info(rf"    p-value: {round(p_val * 100, 2)}%")

                ws.add_chi2(chi2val, ndf, prefit, mapping)

            # the saturated model is only defined for mappings that are a selection and a
            #   summation of input bins, and needs data to compare the prediction against
            saturated_indices = (
                mapping.output_indices()
                if args.computeSaturatedProjectionTests
                and not prefit
                and mapping.has_data
                else None
            )

            if saturated_indices is not None:
                # saturated likelihood test

                # The bin scales are POUs of the composite, appended after the
                # analysis model's own POUs:
                #   main      [poi_o | pou_o | theta]
                #   composite [poi_o | pou_o | pou_sat | theta]
                # so the analysis model's block stays contiguous at
                # [0 : orig.nparams]. Being POUs they are neither blinded nor
                # squared by the Fitter (SaturatedProjectModel squares them
                # itself), so they compose with any analysis model.
                saturated_model = param_model.SaturatedProjectModel(
                    fitter.indata,
                    mapping.channel_info,
                    saturated_indices,
                )
                composite_model = param_model.CompositeParamModel(
                    [fitter.param_model, saturated_model]
                )

                fitter_saturated = copy.deepcopy(fitter)

                # GIVE IT ITS OWN SNAPSHOT PATH. The deepcopy inherits
                # --snapshotFile, so without this the saturated fit's periodic
                # snapshots land on the main fit's file and OVERWRITE its
                # `converged` snapshot -- the one artefact that lets a fit whose
                # postfit died be recovered. Worse, what replaces it is a
                # composite-layout vector (the analysis parameters plus one bin
                # scale per projection bin), which cannot be loaded back into
                # the main fit at all, while the snapshotter's own log line
                # invites precisely that: "resume with --externalPostfit <path>".
                # Per mapping, because each projection runs its own saturated fit.
                fitter_saturated.snapshot_file = snapshot.sibling_snapshot_path(
                    fitter.snapshot_file, f"saturated_{mapping.key}"
                )

                # preserve the (possibly toy-randomized) constraint centers
                # across the re-init: the theta block and the original model's
                # block [0 : orig.nparams] map 1:1; the saturated model's own
                # params keep the freshly initialized centers
                orig_model = fitter_saturated.param_model
                toy_x0 = tf.identity(fitter_saturated.x0.value())
                saved_regularizers = fitter_saturated.regularizers
                saved_tau = float(fitter_saturated.tau.numpy())
                fitter_saturated.init_fit_parms(
                    composite_model,
                    args.setConstraintMinimum,
                    unblind=args.unblind,
                    blinding_group=args.blindingGroup,
                    freeze_parameters=args.freezeParameters,
                )
                fitter_saturated.x0[composite_model.nparams :].assign(
                    toy_x0[orig_model.nparams :]
                )
                fitter_saturated.x0[: orig_model.nparams].assign(
                    toy_x0[: orig_model.nparams]
                )
                fitter_saturated.regularizers = saved_regularizers
                fitter_saturated.tau.assign(saved_tau)

                fitter_saturated.xdefaultassign()

                # ARM THE REGULARIZERS HERE TOO. They are armed again at the
                # warm-started point just before minimize(), which is where the
                # expectations they record should come from -- but the blinding
                # re-arm below cannot wait for that: set_blinding_offsets(True)
                # ends in _check_blinded_start_is_evaluable(), which COMPUTES THE
                # LOSS, and _compute_nll_components() refuses to evaluate a loss
                # whose regularizers are not armed against the current parameter
                # layout (init_fit_parms() above cleared the flag when it swapped
                # in the composite model's parms).
                #
                # Without this, blinding + a regularizer + this test is a hard
                # crash, surfaced as the misleading "blinded starting point is
                # outside the range this model can be evaluated at" -- the outer
                # half of a chained exception, in which neither the blinding nor
                # the start point is at fault. It takes all three to fire:
                # unblinded runs return from set_blinding_offsets() before the
                # check, and unregularized runs have nothing to arm.
                #
                # Arming is idempotent, so the call before minimize() still wins
                # and the recorded expectations are unchanged.
                fitter_saturated.arm_regularizers()

                # RE-ARM BLINDING. init_fit_parms() above re-created the offset
                # Variables at the composite size, which creates them at zero,
                # and nothing armed them again. So the saturated fit would run
                # in an UNBLINDED frame and write an unblinded POI into
                # results[...]["saturated_fit"]["parms"], silently unblinding
                # any analysis that asked for this test.
                #
                # The bin scales are unaffected either way: they are POUs, which
                # are never offset, so they open at the 1.0 the warm start below
                # requires. Pinned by tests/test_saturated_blinding.py.
                if fitter_saturated.do_blinding:
                    fitter_saturated.set_blinding_offsets(blind=blind)

                # WARM START from the main fit's converged point, with every bin
                # scale left at its default of 1.
                #
                # xdefaultassign() puts the composite at x0default, i.e. a COLD
                # start from the model's anchor, which re-solves the whole fit
                # from scratch. That is wasteful, and for a multimodal
                # likelihood it is also WRONG: if the cold saturated fit stops
                # above the main fit's own NLL, the statistic
                # q = 2*(NLL_main - NLL_sat) comes out NEGATIVE, which is not a
                # deviance. Starting where the main fit converged, with the bin
                # scales at 1, makes the composite loss EQUAL the main loss by
                # construction, so q >= 0 is guaranteed and the statistic reads
                # as "what do these free bin scales buy from HERE".
                #
                # The layout is the one used for x0 just above. x is the
                # internal (blinded) coordinate on both sides, so the
                # entries copy verbatim without a frame conversion. That rests
                # on the two fitters offsetting each shared parameter name
                # IDENTICALLY: the draw is seeded by name, and
                # CompositeParamModel propagates the per-POI blinding scale, so the composite reproduces the analysis
                # model's offsets on the analysis model's slice. If a submodel
                # declaration were ever dropped in that propagation the copied
                # x would land at a different PHYSICAL point and the loss
                # equality below would quietly stop holding.
                x_main = fitter.x.numpy()
                fitter_saturated.x[: orig_model.nparams].assign(
                    x_main[: orig_model.nparams]
                )
                fitter_saturated.x[composite_model.nparams :].assign(
                    x_main[orig_model.nparams :]
                )

                # The composite re-init resized the parameter vector (one POU
                # per projected bin, inserted before the thetas -- see the
                # layout diagram above), so regularizers must be re-armed or
                # they read the wrong entries. xdefaultassign() above is deliberate but does not
                # arm them.
                fitter_saturated.arm_regularizers()
                if fitter.mcstat_asimov:
                    # the main objective is recentred at the Asimov generating
                    # point (Fitter.set_mcstat_asimov); the composite's re-init
                    # dropped that, so recentre it at its own null point, the
                    # point just assigned
                    fitter_saturated.set_mcstat_asimov(True)
                saturated_ok = True
                if fitter_saturated.mcstat_debias_active:
                    # bread and meat of the composite at the null point (the
                    # main fit's minimum, bin scales at 1), for the reference
                    # of the de-biased test (Fitter.mcstat_projection_test)
                    if args.noHessian:
                        raise RuntimeError(
                            "--computeSaturatedProjectionTests of an MC-stat "
                            "de-biased fit needs the dense curvature of the "
                            "saturated model; drop --noHessian."
                        )
                    null_bread, null_meat = fitter_saturated.mcstat_curvature_and_meat()
                    ok, worst = fitter_saturated.mcstat_projection_check(
                        np.arange(orig_model.nparams, composite_model.nparams)
                    )
                    if not ok:
                        logger.warning(
                            f"Skipping the saturated projection test of "
                            f"'{mapping.key}': the bin scales have directions the "
                            "data cannot constrain but the de-biased objective "
                            f"is not flat along (relative curvature {worst:.2g}), "
                            "so a saturated de-biased fit would follow template "
                            "noise. This happens when the projection integrates "
                            "out what separates the processes the analysis "
                            "parameters normalize."
                        )
                        ws.add_value(
                            float("nan"), "mcstat_pvalue_saturated", mapping.key
                        )
                        saturated_ok = False
                if saturated_ok and postfit_hess is not None:
                    # the first preconditioner's reference matrix is the
                    # composite Hessian at this start, which is the post-fit
                    # one on the analysis parameters plus the bin-scale rows:
                    # take it from there if it is exactly the same matrix
                    fitter_saturated.seed_fit_hess_from(fitter, postfit_hess)
                if saturated_ok:
                    # the start above is already the main (de-biased) fit's
                    # minimum, which q >= 0 relies on: warm (trust-constr only),
                    # no MC-stat ordinary-likelihood leg
                    try:
                        cb = fitter_saturated.minimize(
                            warm_start=True, mcstat_warm_start=False
                        )
                    except NoAcceptedStepError as e:
                        # the main fit's results stand without this test: NaN
                        # for its statistic, and its status says why
                        logger.warning(
                            f"Skipping the saturated test of '{mapping.key}': {e}"
                        )
                        ws.add_chi2(
                            float("nan"),
                            saturated_model.npou,
                            prefit,
                            mapping,
                            saturated=True,
                        )
                        if fitter_saturated.mcstat_debias_active:
                            ws.add_value(
                                float("nan"), "mcstat_pvalue_saturated", mapping.key
                            )
                        ws.add_minimizer_status(
                            fitter_saturated.minimizer_status(),
                            mapping_key=mapping.key,
                            group="saturated_fit",
                        )
                        saturated_ok = False
                if saturated_ok:
                    cov_saturated = None
                    edmval = None
                    if not args.noHessian:
                        _, grad, hess = fitter_saturated.loss_val_grad_hess()
                        try:
                            edmval, _, _, cov_saturated = (
                                fitter_saturated.mcstat_postfit_covariances(grad, hess)
                            )
                            logger.info(f"edmval: {edmval}")
                        except (ValueError, np.linalg.LinAlgError) as e:
                            # the saturated parameters can be degenerate with parameters of the
                            #   original model, e.g. if a parameter only affects bins that are
                            #   made free by the saturated model. The test statistic itself does
                            #   not need the hessian and stays valid.
                            logger.warning(
                                f"Could not compute the covariance of the saturated fit for '{mapping.key}': {e}"
                            )

                    nllvalreduced = fitter_saturated.reduced_nll().numpy()

                    ndf = saturated_model.npou
                    chi2val = 2.0 * (ws.results["nllvalreduced"] - nllvalreduced)
                    p_val = chi2.sf(chi2val, ndf)
                    mcstat_p_val = None
                    if fitter_saturated.mcstat_debias_active:
                        # composite-likelihood ratio of two nested de-biased fits:
                        # sum_j mu_j chi2_1 (Fitter.mcstat_projection_test)
                        psi = np.arange(orig_model.nparams, composite_model.nparams)
                        mcstat_p_val, mu = fitter_saturated.mcstat_projection_test(
                            chi2val, psi, null_bread, null_meat
                        )
                        p_val = mcstat_p_val

                    logger.info("Saturated chi2:")
                    logger.info(f"    ndof: {ndf}")
                    logger.info(f"    2*deltaNLL: {round(chi2val, 2)}")
                    if mcstat_p_val is not None:
                        logger.info(
                            "    MC-stat de-biased fit: reference sum_j mu_j chi2_1, "
                            f"sum mu = {np.sum(mu):.2f} (expected 2*deltaNLL), "
                            f"mu in [{mu.min():.3f}, {mu.max():.3f}]"
                        )
                    logger.info(rf"    p-value: {round(p_val * 100, 2)}%")

                    ws.add_chi2(
                        chi2val, ndf, prefit, mapping, saturated=True, edmval=edmval
                    )
                    if mcstat_p_val is not None:
                        # 2*deltaNLL is not chi2(ndf) here: consumers must take the
                        # p-value from this
                        ws.add_value(
                            float(mcstat_p_val), "mcstat_pvalue_saturated", mapping.key
                        )

                    # Persist the saturated fit itself, not just its chi2, under
                    # results["mappings"][<mapping>]["saturated_fit"], using the same
                    # key names the primary fit uses at top level.
                    SAT = dict(mapping_key=mapping.key, group="saturated_fit")
                    ws.add_value(float(nllvalreduced), "nllvalreduced", **SAT)
                    ws.add_named_parms_hist(
                        fitter_saturated.x.numpy(),
                        fitter_saturated.parms,
                        variances=(
                            np.diag(cov_saturated)
                            if cov_saturated is not None
                            else None
                        ),
                        **SAT,
                    )
                    ws.add_minimizer_status(fitter_saturated.minimizer_status(), **SAT)
                    if edmval is not None:
                        ws.add_value(float(edmval), "edmval", **SAT)
                    if cov_saturated is not None:
                        ws.add_named_cov_hist(
                            cov_saturated, fitter_saturated.parms, **SAT
                        )
                    if cb is not None and getattr(cb, "loss_history", None) is not None:
                        ws.add_1D_integer_hist(cb.loss_history, "epoch", "loss", **SAT)
                        ws.add_1D_integer_hist(cb.time_history, "epoch", "time", **SAT)

        if args.saveHistsPerProcess and not mapping.skip_per_process:
            logger.info(f"Save processes histogram for {mapping.key}")

            exp, aux = fitter.expected_events(
                mapping,
                inclusive=False,
                compute_variance=args.computeHistErrorsPerProcess,
                profile=profile,
            )

            ws.add_expected_hists(
                mapping,
                exp,
                var=aux[0],
                process_axis=True,
                prefit=prefit,
            )

        if args.computeVariations:
            if fitter.cov is None:
                raise RuntimeError(
                    "--computeVariations requires the parameter covariance "
                    "matrix and so is incompatible with --noHessian."
                )
            if prefit:
                cov_prefit = fitter.cov.numpy()
                fitter.cov.assign(
                    fitter.prefit_covariance(unconstrained_err=1.0).to_dense()
                )

            exp, aux = fitter.expected_events(
                mapping,
                inclusive=True,
                compute_variance=False,
                compute_variations=True,
                profile=profile,
            )

            ws.add_expected_hists(
                mapping,
                exp,
                var=aux[0],
                variations=True,
                prefit=prefit,
            )

            if prefit:
                fitter.cov.assign(tf.constant(cov_prefit))


def significance_pois(args, fitter):
    """The POIs --significance tests: the ones it names, or all of them."""
    pois = [str(p) for p in fitter.parms[: fitter.param_model.npoi].astype(str)]
    if not args.significance:
        return pois
    unknown = [p for p in args.significance if p not in pois]
    if unknown:
        raise ValueError(f"--significance: {unknown} are not POIs; the POIs are {pois}")
    return list(args.significance)


def global_impacts_covariance_refusal(args, fits):
    """Why the global impacts cannot run with these flags, or None if they can.

    They need the parameter covariance and never the Hessian itself, so the
    covariance either gets computed in fit() or read from an --externalPostfit
    result -- and which of the two is decidable from the flags alone. That is
    the point of this function: the equivalent check inside fit() cannot be
    reached until after minimize(), so raising there throws away a completed
    fit instead of a second of argument parsing.

    --noHessian allocates no covariance at all (Fitter.__init__ leaves
    self.cov None to avoid the O(npar^2) allocation), so there is nothing for
    an external one to be loaded into either -- load_fitresult refuses. Global
    impacts are impossible in such a job, whatever else is passed.

    --noEDM skips the covariance computation for every fit that runs here (the
    full-Hessian branch in fit() is gated on `not args.noEDM`), so only a job
    that runs no fit at all can still take one from --externalPostfit.
    """
    asked = [
        flag
        for flag, on in (
            ("--globalImpacts", args.globalImpacts),
            ("--gaussianGlobalImpacts", args.gaussianGlobalImpacts),
        )
        if on
    ]
    if not asked:
        return None
    asked = " and ".join(asked)

    if args.noHessian:
        return (
            f"{asked} cannot run: the global impacts need the parameter "
            "covariance, which --noHessian does not "
            "compute -- and it allocates none for an external one to be loaded "
            "into, so --externalPostfit cannot supply it either. Run this pass "
            "without --noHessian, or use the two-pass recipe: fit once with "
            "--noHessian, then rerun without it as --externalPostfit <that "
            "result> --noFit."
        )

    runs_a_fit = any(ifit >= 0 and not args.noFit for ifit in fits)
    if args.noEDM and (args.externalPostfit is None or runs_a_fit):
        return (
            f"{asked} cannot run: the global impacts need the parameter "
            "covariance, which --noEDM skips computing. Drop --noEDM, or take "
            "the covariance from a previous fit with --externalPostfit "
            "<result containing one> --noFit."
        )
    return None


def external_postfit_variances(args, fitter):
    """Postfit variances read off an --externalPostfit covariance.

    Entries the external result did not cover come back NaN: load_fitresult
    fills only the intersection of the two parameter sets and leaves the rest
    of fitter.cov on the prefit diagonal it was initialized with, so reporting
    them would hand back a prefit width as a postfit uncertainty.

    Partial coverage is refused outright when global impacts were asked for,
    because it does not only degrade the uncovered rows -- see below.
    """
    ext_var = tf.linalg.diag_part(fitter.cov).numpy()
    ext_mask = getattr(fitter, "external_cov_mask", None)
    if ext_mask is None or ext_mask.all():
        return ext_var

    n_covered = int(ext_mask.sum())
    n_missing = int((~ext_mask).sum())
    if args.globalImpacts or args.gaussianGlobalImpacts:
        # load_fitresult fills the intersection BLOCK, so every
        # covered-to-uncovered covariance entry stays exactly zero. Global
        # impacts read one column of cov per parameter, so an uncovered
        # nuisance contributes exactly zero impact to a COVERED POI, and the
        # variance it should have carried stays in
        # var_nobs = var_total - var_x0, i.e. is reported as
        # data-statistical. The total uncertainty is still right and every
        # component of the decomposition is wrong, which nothing in the
        # output looks like -- hence a refusal rather than a warning.
        raise Exception(
            f"--externalPostfit covers {n_covered} of {ext_mask.size} parameters, "
            "so the global impacts would be wrong for EVERY parameter, not only "
            "the uncovered ones: the covariance entries between covered and "
            f"uncovered parameters are zero, so those {n_missing} contribute "
            "exactly zero impact and their share of the uncertainty is reported "
            "as data-statistical instead. Supply an --externalPostfit result "
            "covering the full parameter set, or drop --globalImpacts / "
            "--gaussianGlobalImpacts."
        )

    logger.warning(
        f"--externalPostfit covered {n_covered} of {ext_mask.size} parameters; "
        f"the remaining {n_missing} have no postfit uncertainty and are written "
        "as NaN."
    )
    ext_var[~ext_mask] = np.nan
    return ext_var


def saturated_hessian_reuse(args, fitter):
    """Whether the post-fit Hessian is kept for the saturated fits' first
    preconditioner (see save_hists): only if one will be built from the exact
    Hessian at their start."""
    return (
        args.saveHists
        and args.computeSaturatedProjectionTests
        and not args.noSaturatedHessianReuse
        and fitter.precondition
        and fitter.precondition_from == "hessian"
    )


def fit(args, fitter, ws, dofit=True):
    """Returns the post-fit Hessian entry for save_hists' saturated tests
    (Fitter.fit_hess_entry), or None."""

    edmval = None
    postfit_hess = None
    # the faces held by the impacts: set below by the constrained post-fit,
    # never carried over from a previous fit (toys)
    fitter.postfit_faces = None

    if args.externalPostfit is not None:
        fitter.load_fitresult(
            args.externalPostfit,
            args.externalPostfitResult,
            profile=not args.noPostfitProfileBB,
        )

    if args.lCurveScan:
        tau_values, l_curve_values = l_curve_scan_tau(fitter)
        ws.add_1D_integer_hist(tau_values, "step", "tau")
        ws.add_1D_integer_hist(l_curve_values, "step", "lcurve")

    if args.lCurveOptimize:
        best_tau, max_curvature = l_curve_optimize_tau(fitter)
        ws.add_1D_integer_hist([best_tau], "best", "tau")
        ws.add_1D_integer_hist([max_curvature], "best", "lcurve")

    if dofit:
        _t_min = time.perf_counter()
        # an --externalPostfit start is a previous fit's minimum: warm
        # (trust-constr with --constraints only, see --minimizerWarmStart)
        cb = fitter.minimize(warm_start=args.externalPostfit is not None)
        logger.debug(
            f"[timing] fitter.minimize(): {time.perf_counter() - _t_min:.1f} s"
        )

        # force profiling of beta with final parameter values
        # TODO avoid the extra calculation and jitting if possible since the relevant calculation
        # usually would have been done during the minimization
        if fitter.bbstat.enabled and not args.noPostfitProfileBB:
            _t_bb = time.perf_counter()
            logger.info(f"profile beta")
            fitter._profile_beta()
            logger.debug(
                f"[timing] _profile_beta(): {time.perf_counter() - _t_bb:.1f} s"
            )

        if cb is not None:
            ws.add_1D_integer_hist(cb.loss_history, "epoch", "loss")
            ws.add_1D_integer_hist(cb.time_history, "epoch", "time")
            logger.debug(
                f"[timing] minimizer: {len(cb.loss_history)} iterations recorded"
            )

        # The minimizer's own outcome, kept for diagnostics: it is not the
        # fit's convergence verdict, which is the EDM. The default tolerances
        # run the minimizer until it cannot improve, so at a converged point it
        # usually reports a failure (e.g. trust-krylov status 2). For
        # trust-constr it carries the KKT optimality, constraint violation,
        # multipliers and constraint values, the meaningful measures at an
        # active constraint.
        status = fitter.minimizer_status()
        if status is not None:
            logger.debug(
                f"minimizer status: {status} (diagnostic only: with the default "
                "tolerances the minimizer runs until it cannot improve, so a "
                "failure status is expected; convergence is judged by the EDM)"
            )
            ws.add_minimizer_status(status)

    # default for add_parms_hist below: NaN variances so the parms hist is
    # always written with Weight storage, and entries whose uncertainty was
    # not computed (e.g. --noHessian with --noEDM) read NaN downstream
    # instead of a silently absent or plausible-looking value.
    parms_variances = np.full(len(fitter.parms), np.nan)

    # take covariance from externalPostfit in case the fit was skipped.
    # If the external fitresult does not contain a covariance (e.g. it was
    # produced with --noHessian), recompute the Hessian at the loaded postfit
    # point instead — the two-pass recipe: fit once with --noHessian, then
    # rerun with --externalPostfit ... --noFit (without --noHessian) to get
    # the covariance.
    recompute_cov = (
        dofit
        or args.externalPostfit is None
        or not getattr(fitter, "external_cov_loaded", False)
    )
    # Whether fitter.cov holds a usable covariance by the end of this block.
    # Global impacts need only that and the parameter values -- never the
    # Hessian (see Fitter.global_impacts_parms and
    # gaussian_global_impacts_parms) -- so they must not be gated on the
    # covariance having been *recomputed* here. They used to be, which meant
    # "--externalPostfit <result with a covariance> --globalImpacts" skipped
    # the whole block and wrote no impacts at all, while still exiting 0.
    cov_available = False
    # covariance for the global impacts to decompose (None = fitter.cov); a
    # de-biased fit sets it to the de-biased curvature covariance below.
    global_impacts_cov = None
    # for a de-biased fit, the variance the reported covariance adds to the
    # curvature one, for the mcStatDebias / mcStat impact groups
    mcstat_extra_var = None
    # tr(A^-1 H) of a de-biased fit, for the goodness-of-fit reference below
    mcstat_gof_trace = None
    _covmode = getattr(fitter, "covMode", "observed")

    if recompute_cov:
        if args.noEDM and fitter.do_blinding:
            logger.info(
                "Not checking whether the blinding is wide enough to hide the "
                "POIs: that needs the parameter uncertainties, and --noEDM "
                "computes neither the covariance nor its POI rows."
            )
        if not args.noEDM and not args.noHessian:
            # compute the covariance matrix and estimated distance to minimum.
            # These two calls are the whole postfit "silence": one full Hessian
            # plus its inversion, with no output until `edmval` below. Timed
            # separately so a slow postfit can be attributed without bisecting
            # flags across 30-minute runs.
            _t_hess = time.perf_counter()
            val, grad, hess = fitter.loss_val_grad_hess()
            logger.debug(
                f"[timing] loss_val_grad_hess() (postfit cov): "
                f"{time.perf_counter() - _t_hess:.1f} s"
            )
            if saturated_hessian_reuse(args, fitter):
                # the raw profiled Hessian (not the --covMode fisher bread),
                # tagged with the state it belongs to
                postfit_hess = fitter.fit_hess_entry(val, grad, hess)

            # --covMode fisher: replace the observed-Hessian curvature with the
            # Gauss-Newton expected information (J^T D J + nondata), used as the
            # bread for the (de-biased) covariance everywhere. Applies to the
            # standard cov and the sandwich bread consistently.
            bread = fitter.fisher_curvature(hess) if _covmode == "fisher" else hess

            _t_edm = time.perf_counter()
            if len(fitter.constraints):
                # Hard constraints: at an active face the plain EDM and H^-1
                # are the UNCONSTRAINED ones. Store the face-held covariance as
                # "cov" (it is what the parameter uncertainties, the global
                # impacts and the histogram errors then use) and the released
                # one alongside; see rabbit.constraints.postfit.
                cpf = fitter.constrained_postfit(
                    grad, bread, active_tol=args.constraintActiveTol
                )
                # also records the active faces on the fitter, so the
                # impacts below are taken with them held
                cpostfit.report_constrained_postfit(cpf, ws, args.constraintActiveTol)
                edmval = cpf["edm_tangent"]
                cov = tf.constant(cpf["cov_held"], dtype=fitter.indata.dtype)
                del cpf
            else:
                edmval, cov = fitter.edmval_cov(grad, bread)
                logger.info(f"edmval: {edmval}")
            logger.debug(f"[timing] edmval_cov(): {time.perf_counter() - _t_edm:.1f} s")
            # the de-biased CURVATURE covariance, kept for the impacts below
            cov_curv = cov

            # Robust (sandwich) covariance for the de-biased fit. Bread = the
            # (fisher- or observed-) curvature `bread`; continuous-M uses the
            # analytic meat H = A + M (Sigma = A^-1 + A^-1 M A^-1), two-half uses
            # the full-sample meat (both in --covMode). cov_curv is kept so the
            # impacts can decompose the de-biased CURVATURE consistently and the
            # sandwich's extra term is reported as the `mcStatDebias` group.
            _debias = getattr(fitter, "mcStatDebias", "none")
            _debiascov = getattr(fitter, "mcStatDebiasCov", "sandwich")
            _is_debiased = getattr(fitter, "mcstat_debias_active", False)
            if _is_debiased:
                cov = fitter.mcstat_reported_cov(bread, cov_curv, covMode=_covmode)
                logger.info(
                    {
                        "dataPropagated": "Reporting data-propagated Var(score) "
                        "sandwich (Huber-White, conservative/over-covers; "
                        "docs/mcstat/RESULTS.md §7d)",
                        "sandwich": f"Reporting {_debias} sandwich covariance "
                        f"(covMode={_covmode})",
                        "curvature": "Reporting the de-biased curvature covariance",
                    }[_debiascov]
                )

            if _is_debiased:
                mcstat_extra_var = tf.linalg.diag_part(cov) - tf.linalg.diag_part(
                    cov_curv
                )
                # adjusted likelihood scans need both the curvature and the
                # reported covariance (Fitter.mcstat_scan_adjustment)
                fitter.set_mcstat_scan_covariances(
                    np.arange(int(fitter.x.shape[0])), cov_curv, cov
                )
                if fitter.mcStatDebias != "continuousM":
                    # effective number of fitted parameters tr(A^-1 H) over the
                    # floating parameters, for the goodness of fit (mcstat_gof).
                    # tr((M1 @ M2)[fl, fl]) = sum_{i in fl, k} M1[i, k] * M2[k, i]
                    # computed in O(n^2) on device rather than O(n^3) matmul on CPU.
                    fl = fitter.floating_indices
                    if _debiascov == "sandwich":
                        m1, m2 = cov, tf.cast(bread, cov.dtype)
                    else:
                        m1 = cov_curv
                        m2 = tf.cast(fitter.mcstat_meat(_covmode), cov_curv.dtype)
                    if len(fl) == int(m1.shape[0]):
                        mcstat_gof_trace = float(tf.reduce_sum(m1 * tf.transpose(m2)))
                    else:
                        fl_tf = tf.constant(fl, dtype=tf.int32)
                        mcstat_gof_trace = float(
                            tf.reduce_sum(
                                tf.gather(m1, fl_tf, axis=0)
                                * tf.transpose(tf.gather(m2, fl_tf, axis=1))
                            )
                        )

            ws.add_cov_hist(cov)

            fitter.cov.assign(cov)
            if _is_debiased:
                fitter.mcstat_cov_curv.assign(cov_curv)
            del cov

            if fitter.bbstat.enabled and fitter.diagnostics:
                # This is the estimated distance to minimum with respect to variations of
                # the implicit binByBinStat nuisances beta at fixed parameter values.
                # It should be near-zero by construction as long as the analytic profiling is
                # correct
                _, gradbeta, hessbeta = fitter.loss_val_grad_hess_beta()
                edmvalbeta = edmval_cov(gradbeta, hessbeta)
                logger.info(f"edmvalbeta: {edmvalbeta}")

            if args.doImpacts:
                _t_imp = time.perf_counter()
                # Decompose the de-biased CURVATURE (cov_curv) with the matching
                # curvature `bread`, so total/syst/stat are consistent, and append
                # diag(reported - curvature) as the `mcStatDebias` group and the
                # combined `mcStat` group (bin-by-bin stat and de-biasing).
                ws.add_impacts_hists(
                    *fitter.impacts_parms(
                        bread, cov=cov_curv, mcstat_extra_var=mcstat_extra_var
                    )
                )
                logger.debug(
                    f"[timing] impacts_parms(): {time.perf_counter() - _t_imp:.1f} s"
                )

            del hess

            if _is_debiased:
                # de-biased fit: global impacts decompose the de-biased curvature
                global_impacts_cov = cov_curv

            parms_variances = tf.linalg.diag_part(fitter.cov)
            cov_available = True
        elif not args.noEDM:
            if len(fitter.constraints):
                logger.warning(
                    "--noHessian with --constraints: the Hessian-free EDM and "
                    "variances below ignore any active constraint face (they "
                    "are the released ones). Drop --noHessian to get the "
                    "face-held covariance and the EDM on the faces."
                )
            # --noHessian: avoid the full dense Hessian. Still compute edmval
            # and the POI+NOI uncertainties via a Hessian-free conjugate
            # gradient solve of H @ v = grad and H @ c_i = e_i, using only
            # Hessian-vector products. The CG solves touch O(npar) memory
            # per call instead of O(npar^2), so this works on problems
            # where the full covariance would be infeasible.
            _t_lg = time.perf_counter()
            _, grad = fitter.loss_val_grad()
            logger.debug(
                f"[timing] loss_val_grad() (postfit): {time.perf_counter() - _t_lg:.1f} s"
            )

            npoi = int(fitter.param_model.npoi)
            noi_idx_in_x = np.asarray(fitter.indata.noiidxs, dtype=np.int64) + npoi
            poi_noi_idx = np.concatenate(
                [np.arange(npoi, dtype=np.int64), noi_idx_in_x]
            )
            logger.debug(
                f"[timing] EDM CG: solving for {len(poi_noi_idx)} POI+NOI rows"
            )

            _t_edm = time.perf_counter()
            if fitter.mcstat_debias_active or _covmode == "fisher":
                # same curvature as the dense path (de-biased; Gauss-Newton
                # under --covMode fisher) and, for a de-biased fit, the
                # sandwich c_i^T H c_j with c_i = A^-1 e_i -- all from
                # Hessian-vector products
                edmval, curv_block, cov_block = fitter.cov_block_hessfree(
                    grad, poi_noi_idx, covMode=_covmode
                )
                if fitter.mcstat_debias_active:
                    fitter.set_mcstat_scan_covariances(
                        poi_noi_idx, curv_block, cov_block
                    )
                    if fitter.mcStatDebiasCov == "sandwich":
                        logger.info(
                            "Reporting the Hessian-free sandwich variances of the "
                            "POIs and NOIs"
                        )
            else:
                edmval, cov_rows = fitter.edmval_cov_rows_hessfree(grad, poi_noi_idx)
                cov_block = cov_rows[:, poi_noi_idx]
            logger.debug(
                f"[timing] Hessian-free covariance: {time.perf_counter() - _t_edm:.1f} s"
            )
            logger.info(f"edmval: {edmval}")

            # Build a full-length variance vector with the POI+NOI entries
            # populated from the diagonal of the CG-solved rows and the rest
            # left as NaN (we did not compute those). add_parms_hist stores
            # the vector verbatim into the workspace.
            n = int(fitter.x.shape[0])
            parms_variances_np = np.full(n, np.nan, dtype=np.float64)
            for k, i in enumerate(poi_noi_idx):
                parms_variances_np[int(i)] = cov_block[k, k]
            parms_variances = tf.constant(parms_variances_np, dtype=fitter.indata.dtype)
    else:
        # The covariance came from --externalPostfit, so no Hessian was
        # computed here. fitter.cov is populated, so the parameter
        # uncertainties and the global impacts are available; only the
        # traditional impacts are not, because impacts_parms() needs the
        # Hessian itself (and a second, unprofiled one) rather than its
        # inverse.
        if args.doImpacts:
            raise Exception(
                "--doImpacts needs the Hessian, which is only computed when the "
                "covariance is not read from --externalPostfit. Point "
                "--externalPostfit at the fit result from before the Hessian "
                "pass (the one without a covariance) so it is recomputed here, "
                "or use --globalImpacts, which needs only the covariance."
            )
        if fitter.mcstat_debias_active and (
            args.globalImpacts or args.computeHistImpacts
        ):
            # their mcStatDebias / mcStat groups decompose the curvature
            # covariance, which an external result does not carry
            raise Exception(
                "--globalImpacts / --computeHistImpacts of an MC-stat de-biased fit "
                "need its curvature covariance, which is not read from "
                "--externalPostfit. Point --externalPostfit at a result without a "
                "covariance (e.g. from --noHessian) so it is recomputed here."
            )
        # Only the parameters the external result actually covered have a
        # postfit variance here; the rest come back NaN, and partial coverage
        # is refused outright when global impacts were asked for.
        parms_variances = tf.constant(
            external_postfit_variances(args, fitter), dtype=fitter.indata.dtype
        )
        cov_available = True

    # Global impacts need the covariance and the parameter values, not the
    # Hessian, so they run whether it was recomputed above or loaded from
    # --externalPostfit.
    if args.globalImpacts or args.gaussianGlobalImpacts:
        if not cov_available:
            # main() refuses the flag combinations that cannot produce a
            # covariance before any work is done, so reaching here means the
            # --externalPostfit result turned out not to carry one and it had
            # to be recomputed, which the flags below skipped.
            skipped = [
                flag
                for flag, on in (
                    ("--noHessian", args.noHessian),
                    ("--noEDM", args.noEDM),
                )
                if on
            ]
            raise Exception(
                "--globalImpacts/--gaussianGlobalImpacts need the parameter "
                "covariance, and none is available: the --externalPostfit "
                "result does not contain one, so it had to be recomputed here, "
                f"and {' and '.join(skipped) if skipped else 'nothing computed it'}"
                f"{' skipped that' if skipped else ''}. Point --externalPostfit "
                "at a result that carries a covariance, or recompute it here "
                f"without {' / '.join(skipped) if skipped else '--noHessian / --noEDM'}."
            )
        if args.globalImpacts:
            _t_gimp = time.perf_counter()
            ws.add_impacts_hists(
                *fitter.global_impacts_parms(
                    cov=global_impacts_cov, mcstat_extra_var=mcstat_extra_var
                ),
                base_name="global_impacts",
                global_impacts=True,
            )
            logger.debug(
                f"[timing] global_impacts_parms(): "
                f"{time.perf_counter() - _t_gimp:.1f} s"
            )
        if args.gaussianGlobalImpacts:
            ws.add_impacts_hists(
                *fitter.gaussian_global_impacts_parms(),
                base_name="gaussian_global_impacts",
                global_impacts=True,
                gaussian=True,
            )

    # Whether the blinding actually hid anything can only be judged against the
    # measured uncertainty. Both branches above leave it in parms_variances --
    # the full diagonal with a Hessian, the POI and NOI entries alone under
    # --noHessian, which is all this needs -- so the check costs nothing and
    # works in either. Entries left NaN are skipped.
    if fitter.do_blinding:
        fitter.blinding.warn_if_weak(parms_variances)

    nllvalreduced = fitter.reduced_nll().numpy()

    # Charge a degree of freedom for FREE parameters only, wherever they are
    # declared. A Gaussian-constrained parameter adds one parameter and one
    # pseudo-measurement, so it costs net zero -- which is already why rabbit
    # charges constrained card nuisances nothing. Constrained ParamModel
    # parameters are the same statistical object and are now charged the same
    # way; see Fitter.nfreeparms.
    #
    # No-op for any analysis whose model declares no priors: all of its
    # ParamModel entries then have cw = 0, so nfreeparms is exactly
    # param_model.nparams + indata.nsystnoconstraint, the previous expression.
    ndfsat = int(tf.size(fitter.nobs).numpy()) - fitter.nfreeparms
    nfree_params, nfree_systs = fitter.nfreeparms_breakdown

    chi2_val = 2.0 * nllvalreduced
    p_val = chi2.sf(chi2_val, ndfsat)
    mcstat_gof = None
    if fitter.mcstat_debias_active and fitter.mcStatDebias != "continuousM":
        # Same statistic as for an ordinary fit (the de-biased objective, with
        # bin-by-bin stat, at its minimum), but its reference distribution is not
        # chi2(ndfsat): see Fitter.mcstat_gof. The bin-by-bin stat compensator,
        # an offset of order sum_b rho_b, is not part of the statistic.
        chi2_val = 2.0 * (nllvalreduced - fitter.mcstat_bb_compensator_value())
        if mcstat_gof_trace is None:
            logger.warning(
                "No Hessian: the goodness-of-fit reference uses the ordinary "
                "parameter count for the effective number of fitted parameters "
                "tr(A^-1 H)."
            )
        mcstat_gof = fitter.mcstat_gof(chi2_val, mcstat_gof_trace)
        p_val = mcstat_gof["pvalue"]

    logger.info("Saturated chi2:")
    logger.info(f"    ndof: {ndfsat}")
    logger.info(
        f"      = {int(tf.size(fitter.nobs).numpy())} bins"
        f" - {nfree_params} free of {fitter.param_model.nparams} ParamModel params"
        f" - {nfree_systs} free of {fitter.indata.nsyst} systematics"
    )
    logger.info(f"    2*deltaNLL: {round(chi2_val, 2)}")
    if mcstat_gof is not None:
        logger.info(
            "    MC-stat de-biased fit: expected 2*deltaNLL "
            f"{mcstat_gof['mean']:.2f} +- {np.sqrt(mcstat_gof['var']):.2f}; "
            f"reference {mcstat_gof['c']:.3f} * chi2({mcstat_gof['nu']:.2f}) + "
            f"N({mcstat_gof['g_mean']:.2f}, {mcstat_gof['g_sigma']:.2f}) "
            "(large-count approximation)"
        )
    if fitter.mcstat_debias_active and fitter.mcStatDebias == "continuousM":
        p_val = float("nan")
        # persisted, so consumers do not fall back to chi2(ndfsat)
        ws.results["mcstat_gof_pvalue"] = p_val
        logger.warning(
            "    p-value: not available for --mcStatDebias continuousM (the "
            "objective contains -1/2 theta^T M theta, which is not a "
            "goodness-of-fit measure)"
        )
    else:
        logger.info(rf"    p-value: {round(p_val * 100, 2)}%")

    ws.results.update(
        {
            "nllvalreduced": nllvalreduced,
            "ndfsat": ndfsat,
            "edmval": edmval,
            "postfit_profile": not args.noPostfitProfileBB,
        }
    )
    if mcstat_gof is not None:
        # 2*nllvalreduced is not chi2(ndfsat)-distributed for a de-biased fit;
        # consumers must take the p-value and expectation from here
        ws.results.update(
            {
                "mcstat_gof_pvalue": mcstat_gof["pvalue"],
                # the statistic the p-value refers to (2*nllvalreduced less the
                # bin-by-bin stat compensator)
                "mcstat_gof_q": mcstat_gof["q"],
                "mcstat_gof_mean": mcstat_gof["mean"],
                "mcstat_gof_var": mcstat_gof["var"],
            }
        )

    if args.fullNll:
        nllvalfull = fitter.full_nll().numpy()
        logger.info(f"2*deltaNLL(full): {nllvalfull}")
        ws.results["nllvalfull"] = nllvalfull

    ws.add_parms_hist(
        values=fitter.x,
        variances=parms_variances,
        hist_name="parms",
    )

    if args.nonProfiledImpacts:
        # TODO: based on covariance
        ws.add_impacts_asym_hist(
            *fitter.nonprofiled_impacts_parms(), base_name="nonprofiled_impacts_asym"
        )

    if args.asymImpacts:
        ws.add_impacts_asym_hist(
            *fitter.asym_impacts_parms(
                nll_min=fitter.reduced_nll().numpy(),
                include=args.asymImpactsInclude,
                exclude=args.asymImpactsExclude,
                hess_mode=args.asymImpactsHess,
                contour_xtol=args.asymImpactsTol,
                contour_gtol=args.asymImpactsTol,
            ),
            base_name="impacts_asym",
        )

    if args.globalAsymImpacts:
        ws.add_impacts_asym_hist(
            *fitter.global_asym_impacts_parms(
                include=args.globalAsymImpactsInclude,
                exclude=args.globalAsymImpactsExclude,
                sigma=args.globalAsymImpactsSigma,
                linear_warmstart=args.globalAsymImpactsLinearWarmstart,
            ),
            base_name="global_impacts_asym",
        )

    if args.significance is not None:
        significance = {}
        for param in significance_pois(args, fitter):
            res = fitter.significance(param)
            logger.info(
                f"Significance of {param} (best fit {res['poi_hat']:.4g}): "
                f"q0 = {res['q0']:.4g}, Z = {res['Z']:.3f}, p0 = {res['p0']:.3g}"
            )
            significance[param] = res
        ws.add_value(significance, "significance")

    # Likelihood scans
    if args.scan is not None:
        parms = np.array(fitter.parms).astype(str) if len(args.scan) == 0 else args.scan

        for param in parms:
            logger.info(f"-delta log(L) scan for {param}")
            x_scan, dnll_values, scan_detail = fitter.nll_scan(
                param,
                args.scanRange,
                args.scanPoints,
                args.scanRangeUsePrefit,
                save_detail=args.scanSaveDetail,
            )
            if fitter.mcstat_scan_needs_adjustment():
                # adjusted profile statistic of the de-biased objective; the raw
                # profile is kept as nll_scan_unadjusted_<param>
                idx = int(np.where(fitter.parms.astype(str) == param)[0][0])
                ws.add_nll_scan_hist(
                    param, x_scan, dnll_values, base_name="nll_scan_unadjusted"
                )
                dnll_values = dnll_values * fitter.mcstat_scan_adjustment(
                    [idx], (x_scan - fitter.x.numpy()[idx])[:, None]
                )
            ws.add_nll_scan_hist(
                param,
                x_scan,
                dnll_values,
            )
            if scan_detail is not None:
                ws.add_nll_scan_detail_hists(
                    param,
                    x_scan,
                    scan_detail,
                    fitter.SCAN_DETAIL_FIELDS,
                )

    if args.scan2D is not None:
        for param_tuple in args.scan2D:
            x_scan, yscan, dnll_values = fitter.nll_scan2D(
                param_tuple, args.scanRange, args.scanPoints, args.scanRangeUsePrefit
            )
            if fitter.mcstat_scan_needs_adjustment():
                # direction-dependent adjustment, see mcstat_scan_adjustment
                parms_str = fitter.parms.astype(str)
                i0 = int(np.where(parms_str == param_tuple[0])[0][0])
                i1 = int(np.where(parms_str == param_tuple[1])[0][0])
                ws.add_nll_scan2D_hist(
                    param_tuple,
                    x_scan,
                    yscan,
                    dnll_values,
                    base_name="nll_scan2D_unadjusted",
                )
                xv = fitter.x.numpy()
                gx, gy = np.meshgrid(
                    np.asarray(x_scan) - xv[i0],
                    np.asarray(yscan) - xv[i1],
                    indexing="ij",
                )
                factors = fitter.mcstat_scan_adjustment(
                    [i0, i1], np.stack([gx.ravel(), gy.ravel()], axis=-1)
                )
                dnll_values = dnll_values * factors.reshape(gx.shape)
            ws.add_nll_scan2D_hist(param_tuple, x_scan, yscan, dnll_values)

    # Likelihood contour scans
    if args.contourScan is not None:
        nllvalreduced = fitter.reduced_nll().numpy()

        parms = (
            np.array(fitter.parms).astype(str)
            if len(args.contourScan) == 0
            else args.contourScan
        )

        contours = np.zeros((len(parms), len(args.contourLevels), 2, len(fitter.parms)))
        for i, param in enumerate(parms):
            logger.info(f"Contour scan for {param}")
            for j, cl in enumerate(args.contourLevels):
                logger.info(f"    Now at CL {cl}")

                # find confidence interval; for a de-biased fit the adjusted
                # statistic W * factor reaches cl^2 where W = cl^2 / factor
                q = cl**2
                if fitter.mcstat_scan_needs_adjustment():
                    idx = int(np.where(fitter.parms.astype(str) == param)[0][0])
                    q = q / float(fitter.mcstat_scan_adjustment([idx], [[1.0]])[0])
                _, params = fitter.contour_scan(param, nllvalreduced, q)
                contours[i, j, ...] = params

        ws.add_contour_scan_hist(parms, contours, args.contourLevels)

    if args.contourScan2D is not None:
        raise NotImplementedError(
            "Likelihood contour scans in 2D are not yet implemented"
        )

        # do likelihood contour scans in 2D
        nllvalreduced = fitter.reduced_nll().numpy()

        contours = np.zeros(
            (len(args.contourScan2D), len(args.contourLevels), 2, args.scanPoints)
        )
        for i, param_tuple in enumerate(args.contourScan2D):
            for j, cl in enumerate(args.contourLevels):

                # find confidence interval
                contour = fitter.contour_scan2D(
                    param_tuple, nllvalreduced, cl, n_points=args.scanPoints
                )
                contours[i, j, ...] = contour

        ws.contour_scan2D_hist(args.contourScan2D, contours, args.contourLevels)

    return postfit_hess


def main():
    start_time = time.time()
    args = make_parser().parse_args()

    if args.eager:
        tf.config.run_functions_eagerly(True)

    # Restrict TF to the requested GPUs *before* the runtime context
    # initializes: by default TF creates a CUDA context on -- and reserves
    # the memory of -- every visible GPU, so a single-device fit on a
    # 4-GPU machine would block all four while using one. On shared
    # interactive nodes the selection also avoids GPUs another process is
    # occupying (least-memory-used first); --devices picks explicitly.
    # Under slurm with --gres this is all moot (CUDA_VISIBLE_DEVICES
    # already hides other jobs' GPUs). Must run before any op touches the
    # GPUs; list_physical_devices itself is safe.
    from rabbit.sharding import pick_physical_gpus

    chosen = pick_physical_gpus(args.nDevices, explicit=args.devices)
    if chosen is not None:
        tf.config.set_visible_devices(chosen, "GPU")

    # Multi-device incompatibilities that the sharded Fitter would otherwise
    # only discover at the point of use -- i.e. after the minimiser and the
    # postfit Hessian have already run, taking the completed fit down with
    # them. Checked here so the run ends in seconds with the flags named.
    if args.nDevices > 1:
        _md = []
        if args.doImpacts and not args.noBinByBinStat:
            # impacts_parms needs a second Hessian at profile=False to split
            # out the stat-only covariance; the sharded loss supports
            # profile=True only. Without bin-by-bin stat that branch is
            # skipped, so --noBinByBinStat is a working combination.
            _md.append("--doImpacts (unless --noBinByBinStat)")
        if args.globalImpacts:
            _md.append("--globalImpacts")
        if args.gaussianGlobalImpacts:
            _md.append("--gaussianGlobalImpacts")
        if args.globalAsymImpacts and args.globalAsymImpactsLinearWarmstart:
            # The warm start needs dx/dx0, the same all-bins jacobian as
            # --gaussianGlobalImpacts. --globalAsymImpacts on its own is
            # repeated minimize() calls and works sharded.
            _md.append("--globalAsymImpacts with --globalAsymImpactsLinearWarmstart")
        if any(t > 0 for t in args.toys):
            _md.append("-t > 0 (toy generation)")
        if args.fullNll:
            _md.append("--fullNll")
        if args.lCurveScan or args.lCurveOptimize:
            # compute_curvature calls fitter._compute_nll and
            # _compute_yields_with_beta directly and takes a dense full-bins
            # jacobian; MultiDeviceFitter overrides none of those, so the
            # curvature would run unsharded -- and for --lCurveScan it runs
            # after each per-tau minimize, discarding finished fits mid-scan.
            _md.append("--lCurveScan / --lCurveOptimize")
        if args.covarianceFit:
            # The dense data covariance couples all bins, so the shards cannot
            # split the data term (MultiDeviceFitter refuses it as well); checked
            # here so the run ends before the input is loaded.
            _md.append("--covarianceFit")
        if args.diagnostics and not args.noBinByBinStat:
            # loss_val_grad_hess_beta takes a jacobian over the full-length
            # ubeta on one device; see MultiDeviceFitter.
            _md.append("--diagnostics (unless --noBinByBinStat)")
        if _md:
            raise Exception(
                "--nDevices > 1 is incompatible with: "
                + ", ".join(_md)
                + ". These run over all bins on one device, which is what "
                "sharding exists to avoid. Drop --nDevices, or rerun the step "
                "single-device from the fit output."
            )

    if args.mcStatDebias == "continuousM" and args.computeSaturatedProjectionTests:
        # the free bin scales open directions without data curvature, along
        # which -1/2 theta^T M theta makes the objective unbounded below
        raise Exception(
            "--computeSaturatedProjectionTests is not supported with "
            "--mcStatDebias continuousM."
        )

    if args.mcStatDebias != "none" and args.asymImpacts:
        # The contour-based asymmetric impacts trace the profile of the
        # objective at 2 Delta L = 1, which for a de-biased fit is the
        # curvature-calibrated (under-covering) level; unlike the scans they are
        # not adjusted (Fitter.mcstat_scan_adjustment).
        raise Exception(
            "--asymImpacts is not supported with --mcStatDebias: the contour "
            "level would not account for the de-biasing (use the impacts from "
            "the covariance, or --globalAsymImpacts)."
        )

    # --noHessian skips computing the postfit Hessian, so the dense
    # parameter covariance matrix is never available. Any feature that
    # needs the covariance is incompatible.
    if args.noHessian:
        _incompat = []
        if args.doImpacts:
            _incompat.append("--doImpacts")
        if args.mcStatDebias != "none" and args.mcStatDebiasCov == "dataPropagated":
            _incompat.append("--mcStatDebiasCov dataPropagated")
        if args.computeVariations:
            _incompat.append("--computeVariations")
        if args.saveHists and not args.noChi2:
            _incompat.append("--saveHists (without --noChi2)")
        if args.computeHistErrors:
            _incompat.append("--computeHistErrors")
        if args.computeHistErrorsPerProcess:
            _incompat.append("--computeHistErrorsPerProcess")
        if args.computeHistCov:
            _incompat.append("--computeHistCov")
        if args.computeHistImpacts:
            _incompat.append("--computeHistImpacts")
        if args.computeHistGaussianImpacts:
            _incompat.append("--computeHistGaussianImpacts")
        if _incompat:
            raise Exception("--noHessian is incompatible with: " + ", ".join(_incompat))

    # --globalImpacts is the other covariance consumer, but whether it can run
    # depends on --externalPostfit and --noFit as well as on these flags, which
    # this flat list cannot express: see global_impacts_covariance_refusal,
    # raised below once the list of fits is known.

    global logger
    logger = logging.setup_logger(__file__, args.verbose, args.noColorLogger)

    # The GPU selection above has to run before TF may touch a GPU, i.e. before
    # the logger exists, so it buffers its messages rather than dropping them.
    from rabbit.sharding import drain_selection_log

    drain_selection_log()

    # make list of fits with -1: asimov; 0: fit to data; >=1: toy
    fits = np.concatenate(
        [np.array([x]) if x <= 0 else 1 + np.arange(x, dtype=int) for x in args.toys]
    )
    blinded_fits = [f == 0 or (f > 0 and args.toysDataMode == "observed") for f in fits]

    # Before anything expensive: the covariance the global impacts need has to
    # be able to exist, or the fit runs to completion and is then thrown away
    # by the check in fit(), which cannot fire until after minimize().
    _refusal = global_impacts_covariance_refusal(args, fits)
    if _refusal is not None:
        raise Exception(_refusal)

    # Default snapshot destination, next to the fit output it belongs to. Only
    # when periodic snapshots were asked for: the interrupt/failure/convergence
    # ones are cheap but still a file appearing where the user did not ask for
    # one, so those follow --snapshotFile only.
    if args.snapshotFile is None and args.snapshotInterval > 0:
        stem = _os.path.splitext(args.outname)[0]
        if args.postfix:
            stem = f"{stem}_{args.postfix}"
        args.snapshotFile = _os.path.join(args.outpath, f"{stem}_snapshot.hdf5")
        _os.makedirs(args.outpath, exist_ok=True)

    indata = inputdata.FitInputData(
        args.filename, args.pseudoData, host_memory=args.nDevices > 1
    )

    # Sparseness is a property of the file, so this cannot join the flag checks
    # above -- but it still beats _build_shards, which does not raise until
    # init_fit_parms, inside the Fitter constructor. Refusing here costs the
    # load and nothing else.
    if args.nDevices > 1 and indata.sparse:
        raise Exception(
            "--nDevices > 1 is incompatible with a sparse input tensor: the "
            "shards slice dense bin-major tensors, which the CSR layout does "
            "not provide. Drop --nDevices, or write the tensor dense."
        )

    model_specs = args.paramModel or [["Mu"]]
    param_model = ph.load_models(model_specs, indata, **vars(args))

    ifitter = fitter.make_fitter(
        indata,
        param_model,
        args,
        do_blinding=any(blinded_fits),
        globalImpactsFromJVP=not args.globalImpactsDisableJVP,
    )

    # Before the fit, rather than after it has run: a frozen POI has no
    # significance to test, and a blinded POI's cannot be computed, and would
    # unblind it if it could
    if args.significance is not None:
        pois = significance_pois(args, ifitter)
        names = list(ifitter.parms.astype(str))
        is_frozen = ifitter.frozen_params_mask.numpy()
        frozen = [p for p in pois if is_frozen[names.index(p)]]
        if frozen:
            raise Exception(
                f"--significance needs the POI free, but {' '.join(frozen)} "
                "is frozen in this fit (--freezeParameters)"
            )
        blinded = [p for p in pois if ifitter.poi_is_blinded(p)]
        if blinded:
            raise Exception(
                f"--significance needs the POI unblinded in a fit to data: add "
                f"--unblind {' '.join(blinded)}, or compute the expected "
                "significance alone with -t -1"
            )

    # Not an incompatibility -- these converge to the same answer -- so it is a
    # warning rather than an entry in the refusal list above, whose value is
    # that everything in it is a hard no. But the cost is invisible from the
    # flags and only shows up as a fit that will not finish, so it is said out
    # loud, with the numbers, before the minimiser starts.
    if args.nDevices > 1:
        _hess_per_iter = []
        if args.minimizerMethod in fitter.DENSE_HESSIAN_METHODS:
            _hess_per_iter.append(f"--minimizerMethod {args.minimizerMethod}")
        if args.asymImpacts and args.asymImpactsHess == "exact":
            _hess_per_iter.append("--asymImpacts with --asymImpactsHess exact")
        if _hess_per_iter:
            _npar = int(ifitter.x.shape[0])
            _nbatch = -(-_npar // max(1, ifitter.hvp_batch))
            logger.warning(
                f"{' and '.join(_hess_per_iter)} needs a dense Hessian on every "
                f"iteration. Sharded that is assembled from {_npar} "
                f"Hessian-vector products, {_nbatch} batched graph calls at "
                f"--hvpBatch {ifitter.hvp_batch}, per iteration -- where "
                "--minimizerMethod trust-krylov (the default) pays one HVP per "
                "CG step. The answer is the same; the fit may look like it has "
                "hung. Consider trust-krylov, a larger --hvpBatch, or "
                "--asymImpactsHess hvp."
            )

    # mappings for observables and parameters
    if len(args.mapping) == 0 and args.saveHists:
        # if no mapping is explicitly added and --saveHists is specified, fall back to BaseMapping
        args.mapping = [["BaseMapping"]]
    mappings = []
    for margs in args.mapping:
        mapping = mh.load_mapping(margs[0], indata, *margs[1:])
        mappings.append(mapping)

    if args.compositeMapping:
        mappings = [
            mp.CompositeMapping(mappings),
        ]

    ifitter.tau.assign(args.regularizationStrength)
    regularizers = []
    for margs in args.regularization:
        mapping = mh.load_mapping(margs[1], indata, *margs[2:])
        regularizer = rh.load_regularizer(margs[0], mapping, dtype=indata.dtype)
        regularizers.append(regularizer)
    ifitter.regularizers = regularizers
    ifitter.constraints = [
        ch.load_constraints(cargs[0], indata, *cargs[1:]) for cargs in args.constraints
    ]
    if ifitter.constraints and getattr(args, "nDevices", 1) not in (None, 1):
        raise ValueError(
            "--constraints is not supported (not tested) with --nDevices > 1; "
            "run the constrained fit single-device."
        )
    if ifitter.constraints and args.mcStatDebias != "none":
        # the de-biased (sandwich) covariance would replace the face-held
        # covariance of the constrained postfit
        raise ValueError(
            "--constraints is not supported with --mcStatDebias: the de-biased "
            "covariance does not account for active constraint faces."
        )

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

    # ParamModel Gaussian priors (if the model declared sigmas). Read straight
    # from the model (the single source of truth) so downstream tooling can see
    # what was applied without parsing the rabbit log.
    if getattr(ifitter, "param_prior_active", False):
        pm = ifitter.param_model
        np_dtype = ifitter.indata.dtype.as_numpy_dtype
        sigmas = np.asarray(pm.prior_sigmas, dtype=np_dtype)
        mask = np.isfinite(sigmas) & (sigmas > 0)
        means = getattr(pm, "prior_means", None)
        means = (
            np.asarray(pm.xparamdefault).astype(np_dtype)
            if means is None
            else np.asarray(means, dtype=np_dtype)
        )
        meta["param_priors"] = {
            "params": pm.params,  # all nparams names
            "mask": mask,  # bool array
            "sigmas": np.where(mask, sigmas, np.nan),  # NaN where no prior
            "means": np.where(mask, means, np.nan),  # NaN where no prior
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
            group = ["results"]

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

                ifitter.defaultassign()
                if ifit == -1:
                    group.append("asimov")
                    ifitter.set_nobs(ifitter.expected_yield())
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

                if args.pseudoData is not None:
                    # label each pseudodata set
                    if j == 0:
                        group.append(indata.pseudodatanames[j])
                    else:
                        group[-1] = indata.pseudodatanames[j]

                ws.add_parms_hist(
                    values=ifitter.x,
                    variances=ifitter.var_prefit,
                    hist_name="parms_prefit",
                )

                if args.saveHists:
                    save_observed_hists(args, mappings, ifitter, ws)
                    save_hists(args, mappings, ifitter, ws, prefit=True)
                prefit_time.append(time.time())

                if not args.prefitOnly:
                    ifitter.set_blinding_offsets(blind=blinded_fits[i])
                    # a de-biased objective on Asimov data is recentred at the
                    # generating point, and its covariance is the expected one
                    ifitter.set_mcstat_asimov(ifit == -1)
                    postfit_hess = fit(
                        args, ifitter, ws, dofit=ifit >= 0 and not args.noFit
                    )
                    fit_time.append(time.time())

                    if args.saveHists:
                        # Timed because this is where --computeSaturatedProjectionTests
                        # runs its OWN nested fit per projection mapping, which can
                        # dominate the postfit and is otherwise invisible.
                        _t_sh = time.perf_counter()
                        save_hists(
                            args,
                            mappings,
                            ifitter,
                            ws,
                            prefit=False,
                            profile=not args.noPostfitProfileBB,
                            blind=blinded_fits[i],
                            postfit_hess=postfit_hess,
                        )
                        logger.debug(
                            f"[timing] save_hists() (postfit, incl. saturated "
                            f"tests): {time.perf_counter() - _t_sh:.1f} s"
                        )
                    # npar^2 doubles: not kept past the saturated tests
                    postfit_hess = None
                else:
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

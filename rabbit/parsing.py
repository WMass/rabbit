import argparse

from rabbit.bbstat.bbstat import VALID_BIN_BY_BIN_STAT_TYPES


class OptionalListAction(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        if len(values) == 0:
            setattr(namespace, self.dest, [".*"])
        else:
            setattr(namespace, self.dest, values)


def _add_base_args(parser):
    """Add verbosity and logging arguments shared by all rabbit scripts."""
    parser.add_argument(
        "-v",
        "--verbose",
        type=int,
        default=3,
        choices=[0, 1, 2, 3, 4],
        help="Set verbosity level with logging, the larger the more verbose",
    )
    parser.add_argument(
        "--noColorLogger", action="store_true", help="Do not use logging with colors"
    )


def _add_output_args(parser):
    """Add output path and postfix arguments shared by fitting and plotting scripts."""
    parser.add_argument(
        "-o",
        "--outpath",
        type=str,
        default="./",
        help="Base path for output",
    )
    parser.add_argument(
        "-p",
        "--postfix",
        default=None,
        type=str,
        help="Postfix to append on output file name",
    )


def add_impact_args(parser):
    """Add common impact arguments shared by impact print and plot scripts."""
    parser.add_argument(
        "--impactType",
        type=str,
        default="traditional",
        choices=[
            None,
            "none",
            "traditional",
            "global",
            "gaussian_global",
            "nonprofiled",
        ],
        help="Impact definition",
    )
    parser.add_argument(
        "--asymImpacts",
        action="store_true",
        help="Use asymmetric impacts from likelihood, otherwise symmetric from hessian",
    )
    parser.add_argument(
        "-m",
        "--mapping",
        default=None,
        type=str,
        nargs="+",
        help="Impacts on observables, use '-m <mapping> channel axes' for mapping results.",
    )
    parser.add_argument(
        "--relative",
        action="store_true",
        help="Use relative uncertainties",
    )


def add_style_args(parser):
    """Add common style arguments for histogram plot scripts."""
    choices_padding = ["auto", "lower left", "lower right", "upper left", "upper right"]
    parser.add_argument(
        "--noEnergy",
        action="store_true",
        help="Don't include the energy in the upper right corner of the plot",
    )
    parser.add_argument(
        "--legPos", type=str, default="upper right", help="Set legend position"
    )
    parser.add_argument(
        "--legSize",
        type=str,
        default="small",
        help="Legend text size (small: axis ticks size, large: axis label size, number)",
    )
    parser.add_argument(
        "--legCols", type=int, default=2, help="Number of columns in legend"
    )
    parser.add_argument(
        "--legPadding",
        type=str,
        default="auto",
        choices=choices_padding,
        help="Where to put empty entries in legend",
    )
    parser.add_argument(
        "--lowerLegPos",
        type=str,
        default="upper left",
        help="Set lower legend position",
    )
    parser.add_argument(
        "--lowerLegCols", type=int, default=2, help="Number of columns in lower legend"
    )
    parser.add_argument(
        "--lowerLegPadding",
        type=str,
        default="auto",
        choices=choices_padding,
        help="Where to put empty entries in lower legend",
    )
    parser.add_argument(
        "--noSciy",
        action="store_true",
        help="Don't allow scientific notation for y axis",
    )
    parser.add_argument(
        "--yscale",
        type=float,
        help="Scale the upper y axis by this factor (useful when auto scaling cuts off legend)",
    )
    parser.add_argument(
        "--ylim",
        type=float,
        nargs=2,
        help="Min and max values for y axis (if not specified, range set automatically)",
    )
    parser.add_argument("--xlim", type=float, nargs=2, help="min and max for x axis")
    parser.add_argument(
        "--rrange",
        type=float,
        nargs=2,
        default=[0.9, 1.1],
        help="y range for ratio plot",
    )
    parser.add_argument(
        "--logy", action="store_true", help="Make the yscale logarithmic"
    )
    parser.add_argument(
        "--customFigureWidth",
        type=float,
        default=None,
        help="Use a custom figure width, otherwise chosen automatic",
    )
    parser.add_argument(
        "--xlabel", type=str, default=None, help="x-axis label for plot labeling"
    )
    parser.add_argument(
        "--ylabel", type=str, default=None, help="y-axis label for plot labeling"
    )


def _stall_rel_tol(value):
    """--stallRelTol: a relative improvement, so negative is meaningless.

    A negative threshold would require the loss to WORSEN before the fit counts
    as stalled, i.e. it weakens the test rather than tightening it, which is
    the opposite of what anyone reaching for the option wants.
    """
    x = float(value)
    if x < 0.0:
        raise argparse.ArgumentTypeError(
            f"must be >= 0, got {x}: a negative threshold would require the "
            "loss to worsen before the fit counts as stalled"
        )
    return x


def common_parser():
    """Return a parser with common arguments for fitting scripts (rabbit_fit, rabbit_limit)."""
    parser = argparse.ArgumentParser()
    _add_base_args(parser)
    _add_output_args(parser)
    parser.add_argument("filename", help="filename of the main hdf5 input")
    parser.add_argument(
        "--eager",
        action="store_true",
        default=False,
        help="Run tensorflow in eager mode (for debugging)",
    )
    parser.add_argument(
        "--diagnostics",
        action="store_true",
        help="Calculate and print additional info for diagnostics (condition number, edm value)",
    )
    parser.add_argument(
        "--earlyStopping",
        default=20,
        type=int,
        help="Number of iterations with no improvement after which the minimizer is "
        "considered stalled. Paired with --maxRestarts this means 'restart here', not "
        "'give up here'. On by default because scipy will not stop on its own: its "
        "trust-region loop has no termination test for a collapsed trust radius, and "
        "its maxiter defaults to 200*nparams, so a stalled fit spins for hours making "
        "no progress rather than exiting. Specify -1 to disable.",
    )
    parser.add_argument(
        "--stallRelTol",
        default=0.0,
        type=_stall_rel_tol,
        help="Relative loss improvement over the --earlyStopping window below "
        "which the fit counts as stalled. The default 0.0 is exactly the "
        "original test, which fires only on literally NO improvement -- so a "
        "fit that crawls is never detected and, with --maxRestarts, never gets "
        "its preconditioner rebuilt at the point it has actually reached. "
        "Something like 1e-4 treats 'improving by a hundredth of a percent per "
        "hundred iterations' as the stall it is. WARNING: the test cannot tell a "
        "crawl from convergence -- flat over the window is also what approaching "
        "a minimum looks like -- so a non-zero value will also fire near a good "
        "minimum, at one reference-Hessian evaluation per restart. Leave it at 0 "
        "unless a fit is demonstrably crawling. For the upper bound: a descent "
        "at factor f per iteration is declared stalled exactly when "
        "tol >= 1 - f^N for a window of N = --earlyStopping, so a healthy fit "
        "converging at 0.1%% per iteration over a window of 20 is flagged by "
        "anything above 0.0198. Pick the value from your own f and N rather "
        "than in the abstract.",
    )
    parser.add_argument(
        "--maxRestarts",
        default=-1,
        type=int,
        help="When --earlyStopping triggers, restart the minimizer from the stalled "
        "point instead of giving up. scipy's trust-region methods shrink the trust "
        "radius 4x per rejected step with no lower bound, and the radius is reset by a "
        "fresh minimize() call -- so a stall is often just a collapsed step size, and "
        "restarting resumes the descent (the same effect as chaining --externalPostfit "
        "by hand). -1 (default) restarts as often as the loss keeps improving and stops "
        "only once a restart no longer reduces it; 0 disables restarting; N > 0 caps "
        "the number of restarts.",
    )
    parser.add_argument(
        "--minimizerMethod",
        default="trust-krylov",
        type=str,
        choices=[
            "trust-krylov",
            "trust-exact",
            "trust-constr",
            "tf-trust-exact",
            "tf-trust-ncg",
            "tf-trust-krylov",
            "BFGS",
            "L-BFGS-B",
            "CG",
            "trust-ncg",
            "dogleg",
        ],
        help="Minimizer method used for the nominal fit minimization. The "
        "'tf-' prefixed methods are native TensorFlow implementations, the rest "
        "are dispatched to scipy.optimize.minimize. 'tf-trust-exact' ports "
        "trust-exact keeping the Hessian and the subproblem's Cholesky "
        "factorizations on the TensorFlow device instead of round-tripping "
        "through LAPACK; 'tf-trust-ncg' is the matrix-free Steihaug-CG "
        "counterpart (the same subproblem as scipy's trust-ncg, and the "
        "practical stand-in for trust-krylov) with the whole CG inner loop "
        "compiled as one TF graph call, i.e. no python round trip per "
        "Hessian-vector product; 'tf-trust-krylov' is a native GLTR (the "
        "trust-krylov algorithm): Lanczos on device with the subproblem "
        "solved to optimality within the Krylov subspace via host-side "
        "tridiagonal solves, reusing the radius-independent Krylov data "
        "across re-solves after rejected steps. 'trust-constr' additionally "
        "honours the --constraints as HARD constraints (every -r term stays "
        "in the loss); pass --minimizerGtol (its only reachable convergence "
        "test) and --earlyStopping >= 20 or a --minimizerMaxiter cap",
    )
    parser.add_argument(
        "--nDevices",
        default=1,
        type=int,
        help="Shard the likelihood over this many devices (bins-sharded "
        "data parallelism, GPUs preferred). The main motivation is memory: "
        "every large tensor in the fit is bins-proportional and gets split "
        "across the devices, so models that exceed a single GPU's memory "
        "become fittable; compute also scales when each shard is large "
        "enough to saturate its device. Only the dense-tensor Poisson/chi2 "
        "likelihoods are supported (no sparse mode, no --covarianceFit).",
    )
    parser.add_argument(
        "--devices",
        default=None,
        type=int,
        nargs="+",
        help="Explicit physical GPU indices to use (overrides the automatic "
        "least-occupied selection). The number given should match --nDevices.",
    )
    parser.add_argument(
        "--precondition",
        action="store_true",
        help="Reparameterise a block of parameters so the reference Hessian is the "
        "identity there (theta = theta_ref + L^-T y). This is preconditioning of the "
        "trust-region subproblem obtained as a change of variables, so the minimizer "
        "itself is untouched. Helps where many unconstrained, strongly correlated "
        "parameters make the Krylov inner solve struggle and outer steps get rejected. "
        "Off by default; a pure reparameterisation, so results are unchanged. "
        "Also works with --minimizerMethod trust-constr and --constraints (the "
        "constraint Jacobian and Hessian are mapped by the chain rule); scipy's "
        "gtol, xtol and trust radius are then measured in the preconditioned "
        "coordinates (minimizer_status reports optimality_frame, and "
        "optimality_physical in the fitter's own units). The transform is built "
        "from the Hessian at the starting point, so precondition WARM fits (e.g. "
        "the saturated sub-fit, which starts at the nominal minimum), not cold "
        "ones: far from the minimum the whitened trust region allows steps the "
        "local quadratic model does not support, and a cold fit gets slower.",
    )
    parser.add_argument(
        "--preconditionParams",
        default=None,
        type=str,
        nargs="+",
        help="Parameters to precondition: exact names, regexes matched against the full "
        "parameter name, or systematic group names. Default (flag given without this "
        "option) is every unconstrained parameter, which is where it pays off; "
        "constrained nuisances are already normalised by their prior. Frozen "
        "parameters are always excluded.",
    )
    parser.add_argument(
        "--preconditionBlocks",
        nargs="?",
        const="auto",
        default="auto",
        type=str,
        choices=["auto", "expressions", "none"],
        help="How to group the selected parameters into blocks; the transform is "
        "block diagonal, one Cholesky per block. 'auto' (the default, and what a "
        "bare --preconditionBlocks selects) reads the clusters off the reference "
        "matrix by thresholding its correlations and taking connected components: "
        "no parameter naming needed, much cheaper since Cholesky is O(m^3), and a "
        "singular cluster only costs its own block rather than all of them. "
        "'expressions' makes one block per --preconditionParams entry. 'none' does "
        "no grouping at all and factorises the whole selected scope as a single "
        "block, which keeps every cross-correlation but is the most expensive and "
        "fails entirely if any part of the scope is singular. What blocking is "
        "FOR depends on --preconditionTransform (under 'ridge' it is a "
        "correctness tool, under 'spectral' only a cost limit): see CHOOSING "
        "THE OPTIONS in rabbit/preconditioner.py.",
    )
    parser.add_argument(
        "--preconditionBlockThreshold",
        default=0.1,
        type=float,
        help="Correlation threshold for --preconditionBlocks auto. Correlations "
        "below it are left unpreconditioned. Too low and every parameter "
        "percolates into a single block; too high and genuinely coupled "
        "parameters are split apart. Only used by --preconditionBlocks auto, "
        "and under --preconditionTransform spectral it works against you: see "
        "CHOOSING THE OPTIONS in rabbit/preconditioner.py.",
    )
    parser.add_argument(
        "--preconditionFrom",
        default="hessian",
        type=str,
        choices=["hessian", "gaussnewton"],
        help="Source of the reference matrix. 'hessian' (default) takes the exact "
        "Hessian at the starting point, one extra Hessian evaluation, roughly one "
        "trust-exact iteration. 'gaussnewton' takes the Fisher information instead: "
        "positive semi-definite by construction, so it factorises at the default ridge, "
        "but for that same reason it cannot represent negative curvature. Where the "
        "exact Hessian is indefinite at the starting point, whitening with it leaves "
        "those directions negative and the fit stalls, so 'hessian' is usually the "
        "better choice; prefer 'gaussnewton' only where the Hessian is positive "
        "definite anyway, e.g. near a minimum. Under --preconditionTransform "
        "spectral there is no reason to choose 'gaussnewton' at all: see "
        "CHOOSING THE OPTIONS in rabbit/preconditioner.py.",
    )
    parser.add_argument(
        "--preconditionRidge",
        default=1e-8,
        type=float,
        help="Ridge added to the preconditioning block diagonal, relative to its largest "
        "diagonal entry, to keep near-degenerate blocks factorisable. Escalated "
        "automatically if the Cholesky still fails; a block that cannot be factorised "
        "falls back to no preconditioning. Applies to "
        "--preconditionTransform ridge only; spectral derives its floor from "
        "the numerical rank of the block instead.",
    )
    parser.add_argument(
        "--preconditionTransform",
        default="ridge",
        type=str,
        choices=["ridge", "spectral"],
        help="How to whiten each block. 'ridge' (the default) factorises "
        "H + eps*I, raising eps until the Cholesky succeeds. 'spectral' "
        "factorises |H| = Q |Lambda| Q^T instead, giving every eigendirection "
        "its own scale. They agree exactly on a positive definite block -- both "
        "return the identity -- and differ where H is indefinite, which away "
        "from the minimum it generally is: one scalar ridge swamps every "
        "direction softer than |lam_min| and leaves them near-null, where "
        "spectral does not. Costs an eigendecomposition rather than a Cholesky, "
        "~1.7 s once per build at m=2112. For the measurements, and for how "
        "this interacts with the other --precondition* options, see WHITENING "
        "EACH BLOCK in rabbit/preconditioner.py.",
    )
    parser.add_argument(
        "--snapshotFile",
        default=None,
        type=str,
        help="Write parameter snapshots to this file. A snapshot holds the "
        "parameter values and names -- enough to resume with --externalPostfit "
        "<file>, either to carry on minimizing or, with --noFit, to run only "
        "the postfit step at that point. One is written when the minimizer is "
        "interrupted (SIGINT/SIGTERM), when it fails, and when it converges, "
        "so a long fit killed at any stage still leaves its parameters behind. "
        "Snapshots are written atomically, so an interrupted write cannot "
        "destroy the previous one. Default: <outdir>/<outname stem>_snapshot.hdf5 "
        "when --snapshotInterval is set, otherwise off.",
    )
    parser.add_argument(
        "--snapshotInterval",
        default=0.0,
        type=float,
        help="Also snapshot every this many hours of fitting (0 disables the "
        "periodic ones; the interrupt, failure and convergence snapshots do not "
        "depend on it). Costs one small file write per interval. Worth setting "
        "on any fit long enough that losing it would hurt.",
    )
    parser.add_argument(
        "--hvpBatch",
        default=None,
        type=int,
        help="Number of Hessian-vector products evaluated together when the "
        "dense Hessian is assembled from HVPs, for the preconditioner "
        "reference matrix, the postfit Hessian, and the other dense Hessians "
        "of an MC-stat de-biased fit (sandwich meat, Gauss-Newton forms). The "
        "multi-device path "
        "(--nDevices > 1) always assembles it this way, with 256 by default. "
        "The single-device path uses tape.jacobian unless this is given; "
        "tape.jacobian vectorises over all parameters at once, so its memory "
        "scales with the parameter count, while here it scales with this "
        "batch (a batch at least the parameter count behaves like the "
        "jacobian). NB the "
        "assembly is O(nparams) graph evaluations where the jacobian is a "
        "single pass, so the postfit covariance scales linearly in parameter "
        "count there. Memory scales with this and "
        "the number of graph calls scales inversely: on a 4-way shard of a "
        "92144-bin model 256 costs a few GB and turns 6538 sequential HVPs into "
        "26 batched ones. The batch is halved automatically if a GPU cannot "
        "hold it, so there this is an upper bound rather than a value that "
        "has to be right; on CPU an out-of-memory kill cannot be caught, so "
        "it has to fit. Set 1 for the sequential loop.",
    )
    parser.add_argument(
        "--hessianPacking",
        choices=["off", "compact", "channel"],
        default="off",
        help="Pack structurally nonzero rows and columns for large symmetric "
        "log-normal direct Hessians. compact keeps a single product per process. "
        "channel also considers separate products by channel. Both modes can "
        "change summation order and the minimum reached in nonconvex fits.",
    )
    parser.add_argument(
        "--noDirectHessian",
        action="store_true",
        default=False,
        help="Disable the direct analytical Hessian / Fisher / meat path and "
        "always assemble dense Hessians via autodiff (tape.jacobian or "
        "--hvpBatch).",
    )
    parser.add_argument(
        "--hvpMethod",
        default="revrev",
        type=str,
        choices=["fwdrev", "revrev"],
        help="Autodiff mode for the Hessian-vector product. 'revrev' (reverse-over-reverse) "
        "is the default and works well in combination with --jitCompile. 'fwdrev' "
        "(forward-over-reverse, via tf.autodiff.ForwardAccumulator) is an alternative.",
    )
    parser.add_argument(
        "--jitCompile",
        default="auto",
        type=str,
        choices=["auto", "on", "off"],
        help="Control XLA jit_compile=True on the loss/gradient/HVP tf.functions. "
        "'auto' (default) enables jit_compile in dense mode and disables it where "
        "the likelihood uses the CSR matmul, which has no XLA implementation: in "
        "sparse mode, and with an external likelihood term whose Hessian is "
        "stored sparse (also with a dense tensor). 'on' forces jit_compile on "
        "(falling back to off with a warning in those cases). 'off' disables "
        "jit_compile unconditionally.",
    )
    parser.add_argument(
        "--chisqFit",
        default=False,
        action="store_true",
        help="Perform diagonal chi-square fit instead of poisson likelihood fit; "
        "the per-bin variances are chosen with --chisqVariance",
    )
    parser.add_argument(
        "--chisqVariance",
        default=None,
        type=str,
        choices=["data", "mc"],
        help="Per-bin variance of the --chisqFit chi2 (only with --chisqFit). "
        "'data' (default): the data variances of the dataset fitted (stored with "
        "the data or a pseudodata set, or those of a toy), otherwise the data "
        "themselves (Poisson), i.e. the expected yields for the Asimov dataset. "
        "'mc': the MC statistical variance of the nominal templates, the sum over "
        "the processes of their sumw2 in each bin, for every dataset (data, "
        "Asimov, toys, pseudodata); like a data variance it is a constant, the "
        "nominal one rather than the one at the fit point. It counts the MC "
        "statistics the bin-by-bin statistical uncertainties profile, so it "
        "requires --noBinByBinStat (and no --mcStatDebias).",
    )
    parser.add_argument(
        "--covarianceFit",
        default=False,
        action="store_true",
        help="Perform chi-square fit using covariance matrix for the observations",
    )
    parser.add_argument(
        "--noHessian",
        default=False,
        action="store_true",
        help="Don't compute the hessian of parameters",
    )
    parser.add_argument(
        "--noEDM",
        default=False,
        action="store_true",
        help="Skip the Hessian-free EDM/CG postfit step (only meaningful with "
        "--noHessian). Skips both the edmval estimate and the POI+NOI "
        "uncertainty rows; their entries in the output are NaN.",
    )
    parser.add_argument(
        "--minimizerMaxiter",
        type=int,
        default=None,
        help="Cap the number of scipy.optimize.minimize iterations. "
        "Passed as options={'maxiter': N} to the minimizer. None (default) "
        "uses scipy's method-specific default (typically 1000+).",
    )
    parser.add_argument(
        "--minimizerGtol",
        type=float,
        default=None,
        help="Gradient-norm tolerance for the minimizer. Passed as "
        "options={'gtol': X} (recognized by trust-krylov, L-BFGS-B, BFGS, CG). "
        "None (default) uses scipy's per-method default.",
    )
    parser.add_argument(
        "--minimizerFtol",
        type=float,
        default=None,
        help="Function-value tolerance for the minimizer (L-BFGS-B only). "
        "Passed as options={'ftol': X}. None (default) uses scipy's default "
        "(2.22e-9 for L-BFGS-B). Ignored by methods that don't honor 'ftol'.",
    )
    parser.add_argument(
        "--minimizerXtol",
        type=float,
        default=None,
        help="trust-constr only: trust-radius tolerance, options={'xtol': X}. "
        "Unset it inherits rabbit's tol=0.0, and then a collapsed trust radius "
        "can never end a barrier subproblem, so the barrier parameter stops "
        "decreasing and the fit stalls ~barrier_parameter above the constrained "
        "minimum, a distance ~barrier/multiplier inside an active face. "
        "1e-10 is a reasonable value.",
    )
    parser.add_argument(
        "--minimizerBarrierTol",
        type=float,
        default=None,
        help="trust-constr only: options={'barrier_tol': X}. The fit then also "
        "stops (status 2) once the trust radius is below --minimizerXtol AND the "
        "barrier parameter (~ the NLL gap to the constrained minimum per active "
        "constraint) is below X. Unset (tol=0.0) that exit can never fire.",
    )
    parser.add_argument(
        "--minimizerInitialBarrier",
        type=float,
        default=None,
        help="trust-constr only: options={'initial_barrier_parameter': X}, the "
        "interior-point barrier parameter mu of the first barrier subproblem. "
        "Unset uses scipy's default, 0.1. On an active face the barrier optimum "
        "sits ~mu/|multiplier| inside it, and mu is only reduced (x0.2) once a "
        "subproblem converges, so a large mu0 can hold a long fit at mu0. "
        "1e-3 is a reasonable value for a start near the constrained minimum.",
    )
    parser.add_argument(
        "--minimizerInitialBarrierTol",
        type=float,
        default=None,
        help="trust-constr only: options={'initial_barrier_tolerance': X}, the "
        "optimality tolerance of the first barrier subproblem. Unset uses "
        "scipy's default, 0.1.",
    )
    parser.add_argument(
        "--minimizerInitialTrRadius",
        type=float,
        default=None,
        help="trust-constr only: options={'initial_tr_radius': X}, the initial "
        "trust radius (in rabbit's internal coordinates). Unset uses scipy's "
        "default, 1.0.",
    )
    parser.add_argument(
        "--minimizerWarmStart",
        choices=["auto", "on", "off"],
        default="auto",
        help="trust-constr with --constraints only: how to start a fit from a "
        "previous minimum. scipy's interior-point start re-initialises the slacks "
        "(a row on its face starts with slack 1, which walks x into the interior), "
        "restarts the barrier at 0.1, and rabbit's keep_feasible rule pins every "
        "slack of a strictly feasible start at its constraint value, which can "
        "freeze a fit whose minimum moved. The warm start holds no row feasible, "
        "starts the slacks at the constraint values and the barrier (and its "
        "first tolerance) on the start's central path (max multiplier*slack over "
        "the rows near a bound; --minimizerInitialBarrier/"
        "--minimizerInitialBarrierTol override it), then checks the multipliers' "
        "signs. If a face should have been left, it takes a release step (a Newton "
        "step off the releasing face(s), holding the binding ones) and starts a "
        "new centred warm leg from there, up to 3 rounds; scipy's own "
        "interior-point start is only the last resort. "
        "'auto' (default): warm for the starts rabbit knows are minima "
        "(the saturated sub-fit, a fit after --externalPostfit, likelihood-scan "
        "points, global asymmetric impact refits), cold otherwise; 'on': every "
        "fit; 'off': never (the behaviour before this option).",
    )
    parser.add_argument(
        "--gnWarmStart",
        default=False,
        action="store_true",
        help="Run a Gauss-Newton trust-region warm-start stage before exact-Hessian "
        "minimization. Applies to dense-Hessian --minimizerMethod values "
        "(tf-trust-exact, trust-exact, dogleg) when the direct analytical Hessian "
        "builder is available (e.g. Ones, ABCDIsoMT, ExtendedABCDIsoMT, "
        "SmoothABCDIsoMT, SmoothExtendedABCDIsoMT on dense tensors). Uses the exact "
        "NLL value and gradient with a positive-semidefinite Gauss-Newton likelihood "
        "curvature (plus exact parameter-only regularizer Hessians, which remain "
        "PSD for convex regularizers) to descend rapidly from far away, then "
        "polishes to convergence with the exact Hessian.",
    )
    parser.add_argument(
        "--gnWarmStartGtol",
        type=float,
        default=1e-1,
        help="Gradient 2-norm stopping threshold for the --gnWarmStart stage before "
        "switching to exact-Hessian minimization (default: 0.1).",
    )
    parser.add_argument(
        "--gnWarmStartMaxiter",
        type=int,
        default=150,
        help="Maximum outer iterations for the --gnWarmStart stage (default: 150). "
        "Capped at --minimizerMaxiter when set; Stage 2 then receives the full "
        "--minimizerMaxiter budget.",
    )
    parser.add_argument(
        "--forceLinear",
        default=False,
        action="store_true",
        help="Force the fitter to treat the likelihood as purely quadratic and "
        "solve via a single Gaussian (Cholesky) step, even when the param "
        "model, asymmetry, or systematic type would otherwise mark it as "
        "nonlinear. Useful for iterative linearized unfolding where the outer "
        "loop re-anchors the linearization point.",
    )
    parser.add_argument(
        "--prefitUnconstrainedNuisanceUncertainty",
        default=0.0,
        type=float,
        help="Assumed prefit uncertainty for unconstrained nuisances",
    )
    parser.add_argument(
        "--unblind",
        type=str,
        default=[],
        nargs="*",
        action=OptionalListAction,
        help="""
        Specify list of expressions to unblind matching parameters of interest.
        Each entry is an exact parameter name or a regex matched against the full parameter
        name (use e.g. 'alphaS.*' to match a family of parameters).
        E.g. use '--unblind signal' to unblind a parameter named signal or '--unblind' to unblind all.
        """,
    )
    parser.add_argument(
        "--blindingGroup",
        type=str,
        default=[],
        nargs="*",
        help="""
        Specify list of regex (matched against the full parameter name) defining groups of
        parameters that share a single deterministic
        blinding offset (seeded from the regex string itself). Useful to keep relative pulls /
        differences between matched parameters meaningful while still blinding their absolute
        values. E.g. '--blindingGroup ^alphaS_y\\d+$' applies the same offset to all alphaS
        rapidity-bin parameters. Parameters not matching any group keep per-name blinding.
        Overlap with --unblind is treated as a configuration error and aborts the fit.
        """,
    )
    parser.add_argument(
        "--blindingFrame",
        type=str,
        default="auto",
        choices=["auto", "data", "mc"],
        help="""
        Which frame the blinding offsets are drawn in. 'auto' (default): the
        real-data frame if every data_obs bin of the card is integral, else the
        MC/Asimov frame. 'data' / 'mc' force it: '--blindingFrame data' for a
        fit to real data that is not integral (an unfolded cross section), so it
        shares the reco data fit's offsets and blinded values can be subtracted;
        '--blindingFrame mc' for pseudo-data stored with integer counts (e.g.
        Poisson toys written as data_obs). Never force 'data' on a card whose
        truth is known, nor 'mc' on real data: either unblinds the data fit.
        A forced frame that differs from the card's verdict logs a WARNING.
        """,
    )
    parser.add_argument(
        "--setConstraintMinimum",
        default=[],
        nargs=2,
        action="append",
        help="Set the constraint minima of specified parameter to specified value",
    )
    parser.add_argument(
        "--freezeParameters",
        type=str,
        default=[],
        nargs="+",
        help="""
        Specify list of expressions to freeze matching parameters of interest
        (exact names or regex matched against the full parameter name).
        """,
    )
    parser.add_argument(
        "--pseudoData",
        default=None,
        type=str,
        nargs="*",
        help="run fit on pseudo data with the given name",
    )
    parser.add_argument(
        "-t",
        "--toys",
        default=[-1],
        type=int,
        nargs="+",
        help="run a given number of toys, 0 fits the data, and -1 fits the asimov toy (the default)",
    )
    parser.add_argument(
        "--toysSystRandomize",
        default="frequentist",
        choices=["frequentist", "bayesian", "none"],
        help="""
        Type of randomization for systematic uncertainties (including binByBinStat if present).
        Options are 'frequentist' which randomizes the contraint minima a.k.a global observables
        and 'bayesian' which randomizes the actual nuisance parameters used in the pseudodata generation
        """,
    )
    parser.add_argument(
        "--toysDataRandomize",
        default="poisson",
        choices=["poisson", "normal", "none"],
        help="Type of randomization for pseudodata.  Options are 'poisson',  'normal', and 'none'",
    )
    parser.add_argument(
        "--toysDataMode",
        default="expected",
        choices=["expected", "observed"],
        help="central value for pseudodata used in the toys",
    )
    parser.add_argument(
        "--toysRandomizeParameters",
        default=False,
        action="store_true",
        help="randomize the parameter starting values for toys",
    )
    parser.add_argument(
        "--seed", default=123456789, type=int, help="random seed for toys"
    )
    parser.add_argument(
        "--expectSignal",
        default=None,
        nargs=2,
        action="append",
        help="Specify tuple with signal name and rate multiplier for signal expectation (used for fit starting values and for toys). E.g. '--expectSignal BSM 0.0 --expectSignal SM 1.0'",
    )
    parser.add_argument(
        "--allowNegativeParam",
        default=False,
        action="store_true",
        help="Allow signal strengths to be negative. rabbit_fit.py defaults to "
        "non-negative strengths. rabbit_limit.py always enables this option.",
    )

    parser.add_argument(
        "--noBinByBinStat",
        default=False,
        action="store_true",
        help="Don't add bin-by-bin statistical uncertainties on templates (by default adding sumW2 on variance)",
    )
    parser.add_argument(
        "--binByBinStatType",
        default="automatic",
        choices=["automatic", *VALID_BIN_BY_BIN_STAT_TYPES],
        help="probability density for bin-by-bin statistical uncertainties, ('automatic' is 'gamma' except for data covariance where it is 'normal')",
    )
    parser.add_argument(
        "--binByBinStatMode",
        default="lite",
        choices=["lite", "full"],
        help="Barlow-Beeston mode bin-by-bin statistical uncertainties",
    )
    parser.add_argument(
        "--binByBinStatDynamic",
        default=False,
        action="store_true",
        help="In lite mode, recompute the per-bin MC-stat variance from the current "
        "per-process yields, sum_p sumw2_p * (n_p / sumw_p)**2, at every evaluation, "
        "instead of fixing it at the nominal process composition (as done in Combine). "
        "The constraint on beta keeps its nominal width; the variance enters through "
        "how beta scales the yields. Requires per-process sumw2 in the input.",
    )
    parser.add_argument(
        "--minBBKstat",
        default=0.0,
        type=float,
        help="Mask (bin, process) entries with effective MC stats kstat = sumw**2/sumw2 "
        "below this threshold so their bin-by-bin nuisances are fixed at beta0. "
        "Default 0 keeps the original behaviour. Useful for full-mode BBB to avoid "
        "ill-conditioned profiles for processes with very low effective stats per bin "
        "(e.g. mixed-sign-weight cancellations).",
    )
    parser.add_argument(
        "--mcStatDebias",
        default="none",
        choices=["none", "continuousM", "kfold"],
        help="Limited-MC-statistics de-biasing of the POI point/curvature "
        "(docs/mcstat/RABBIT_MCSTAT_DESIGN.md). 'continuousM' subtracts the frozen "
        "noise-floor matrix M (supplied via TensorWriter.add_mc_stat_moment, whose "
        "denominator convention must match --binByBinStat) from the curvature: "
        "-1/2 theta^T M theta in the objective; M is ignored for any other choice. "
        "NOTE: only de-biases parameters that enter the prediction LINEARLY (use "
        "--allowNegativeParam for POIs; rabbit's default x^2 transform cancels the "
        "correction). 'kfold' is the cross-fit (jackknife) method "
        "(general / nonlinear-safe) on MC-stat fold templates, written with "
        "TensorWriter.add_process(..., fold_axis=...): the number of folds k (any "
        "k >= 2; k = 2 is the two-half jackknife) is inferred from the size of "
        "that axis, so there is nothing to choose here; the k-fold averaging over all fold pairs is realized in "
        "--covMode fisher. The fold axis must assign each GENERATED event (with all "
        "of its oversampled copies) to one fold, independently of the fitted "
        "observables; the writer cannot check this. Fold templates cost k times "
        "the nominal templates in the input (dense [k, nbins, nproc], or k times "
        "the non-zero entries in sparse mode). A de-biased fit first minimizes "
        "the ordinary likelihood and starts from its minimum (the de-biased "
        "objectives are only locally convex). With bin-by-bin stat each jackknife "
        "term is profiled separately, and where the bin-by-bin stat variance moves "
        "with the parameters (full mode, --binByBinStatDynamic) a compensator "
        "keeps the profile's own de-attenuation from being applied twice (both "
        "methods). Default 'none'.",
    )
    parser.add_argument(
        "--mcStatDebiasCov",
        default="sandwich",
        choices=["curvature", "sandwich", "dataPropagated"],
        help="Covariance reported when --mcStatDebias != none. 'curvature' = inverse "
        "de-biased Hessian A^-1 (undercovers). 'sandwich' = A^-1 H A^-1 = "
        "A^-1 + A^-1 M A^-1 (analytic meat; calibration-free ~0.68 with BB-lite, "
        "undercovers without). 'dataPropagated' = Huber-White delta-method sandwich "
        "propagating the data AND template (sumw2) variances through theta_hat "
        "(continuous-M only, dense): conservative, over-covers (~0.81; "
        "docs/mcstat/RESULTS.md §7d, §9p). Default 'sandwich'.",
    )
    parser.add_argument(
        "--mcStatFoldBound",
        default=0.0,
        type=float,
        help="--mcStatDebias kfold with per-fold systematic variations (split logk, "
        "log_normal systematics): scale kappa of the bound on the deviation x of "
        "each fold's exponent from the full-sample one, per (fold, bin, process). "
        "The jackknife objective, a bias correction valid for small x, is "
        "otherwise unbounded below where a fold template outgrows the full one (a "
        "few MC events with large weights in one fold); the bound keeps its "
        "expectation term bounded below (its log terms still diverge where a "
        "half's prediction vanishes, as for the nominal folds alone). Value, "
        "gradient and curvature at the nominal point are unchanged, and at "
        "x << kappa the change is of order x^3 / kappa^2 "
        "(docs/mcstat/RABBIT_MCSTAT_DESIGN.md §2a). 0, the default, disables it; "
        "0.5 bounds the W-mass fits.",
    )
    parser.add_argument(
        "--mcStatFoldMaxDeviation",
        default=0.0,
        type=float,
        help="--mcStatDebias kfold with per-fold systematic variations (split logk): "
        "the (bin, process) templates whose fold deviation norm, the largest over "
        "the folds of |logk_fold - logk|_2 over all systematics (an asymmetric "
        "systematic contributing |delta logkavg| + |delta logkhalfdiff|), exceeds "
        "this take the shared logk (the full-sample variation in every fold). "
        "Along any combination of nuisances a fold's exponent deviates by at most "
        "that norm times |theta|; above it the jackknife's noise-floor estimate is "
        "not reliable (templates of a few MC events with large weights), and the "
        "fit can drift along such directions. For normal systematics the deviation "
        "of a fold's additive variation is taken relative to the fold-scale "
        "nominal, (k logk_fold - logk) / |nominal|; for log_normal an empty fold "
        "does not count. The decision depends on the "
        "templates only; the number of templates concerned is logged. 0, the "
        "default, disables it; 0.1 is used for the W-mass fits.",
    )
    parser.add_argument(
        "--mcStatFoldMinKstat",
        default=0.0,
        type=float,
        help="--mcStatDebias kfold: the (bin, process) templates with fewer "
        "effective MC events in the full sample, kstat = (sum w)^2 / sum w^2, than "
        "this are taken out of the fold structure: every fold gets 1/k of the "
        "full-sample nominal and the shared logk, with no split variance, so they "
        "enter as templates of a process without folds (MC-stat-exempt), without "
        "bias correction. With a few events a fold estimate is noise (with "
        "negative weights a fold can cancel to zero while its variations do not), "
        "which the jackknife cannot correct and which makes the objective "
        "unbounded below. Not to be confused with the TensorWriter's "
        "mcstat_fold_min_kstat (default 3), which gives a folded systematic the "
        "full variation in the single folds with too few events and leaves the "
        "nominal folds alone. 0 disables it. Default 0.",
    )
    parser.add_argument(
        "--mcStatFoldBoundForm",
        default="taper",
        choices=["taper", "tanh"],
        help="Form of the --mcStatFoldBound bound: 'taper' x / (1 + x^2 / kappa^2), "
        "which hands a fold back to the full-sample variation (the shared logk) "
        "for |x| >> kappa, so that far out the template enters as with a shared "
        "systematic; "
        "'tanh' kappa tanh(x / kappa), which keeps the deviation at kappa and makes "
        "the fit favour templates held there (kept for comparison). Default "
        "'taper'.",
    )
    parser.add_argument(
        "--covMode",
        default="observed",
        choices=["observed", "fisher"],
        help="Curvature primitive used for ALL covariances (the standard inverse-Hessian "
        "cov AND the de-biased sandwich bread+meat, consistently). 'observed' = the "
        "autograd Hessian grad^2 L (Efron-Hinkley, data-conditional). 'fisher' = the "
        "Gauss-Newton expected information J^T D J (lower-variance, finite-MC-cleaner, "
        "drops the residual.d2mu term). Default 'observed' (current rabbit behaviour).",
    )
    parser.add_argument(
        "--paramModel",
        default=None,
        nargs="+",
        action="append",
        help="Specify param model to be used to introduce non standard parameterization. "
        "Can be specified multiple times to combine models via CompositeParamModel, "
        "e.g. '--paramModel Mu --paramModel ABCD nonprompt ch_A ch_B ch_C ch_D'.",
    )

    parser.add_argument(
        "-m",
        "--mapping",
        nargs="+",
        action="append",
        default=[],
        help="""
        perform mappings on observables or parameters for the prefit and postfit histograms,
        specifying the mapping defined in rabbit/mappings/ followed by arguments passed in the mapping __init__,
        e.g. '-m Project ch0 eta pt' to get a 2D projection to eta-pt or '-m Project ch0' to get the total yield.
        This argument can be called multiple times.
        Custom mappings can be specified with the full path to the custom mapping e.g. '-m custom_mappings.MyCustomMapping'.
        """,
    )
    parser.add_argument(
        "--compositeMapping",
        action="store_true",
        help="Make a composite mapping and compute the covariance matrix across all mappings.",
    )
    parser.add_argument(
        "-r",
        "--regularization",
        nargs="+",
        action="append",
        default=[],
        help="""
        apply regularization on the output "nout" of a mapping by including a penalty term P(nout) in the -log(L) of the minimization.
        As argument, specify the regulaization defined in rabbit/regularization/, followed by a mapping using the same syntax as discussed above. 
        e.g. '-r SVD Select ch0_masked' to apply SVD regularization on the channel 'ch0_masked' or '-r SVD Project ch0 pt' for the 1D projection to pt.
        Custom regularization can be specified with the full path e.g. '-r custom_regularization.MyCustomRegularization Project ch0 pt'.
        """,
    )
    parser.add_argument(
        "--constraintActiveTol",
        type=float,
        default=1e-5,
        help="With --constraints: a row within this distance of a bound (in the row's own units) at the post-fit point, "
        "with a multiplier of the binding sign, counts as an active face. Active faces are held in the post-fit "
        "covariance ('cov'; 'cov_released' holds them free) and in the EDM.",
    )
    parser.add_argument(
        "--constraints",
        nargs="+",
        action="append",
        default=[],
        help="""
        Hard constraints lower <= c(x) <= upper on any fit parameters (POIs, model parameters, nuisances), honoured
        exactly by --minimizerMethod trust-constr (an error with any other minimizer). Specify a class from
        rabbit/constraints/ followed by its arguments, e.g. "--constraints Bounds 'lambda2_nu>=0' '-1<=bkg_norm<=1'"
        (quote the tokens), or a custom subclass of rabbit.constraints.constraints.Constraints by its full path, e.g.
        '--constraints my_module.MyConstraints key=value'. Can be given multiple times.
        """,
    )

    return parser


def plot_parser():
    """Return a parser with common arguments for plotting scripts.

    Scripts extend this parser by calling plot_parser() and adding their
    own arguments, mirroring how fitting scripts use common_parser().
    """
    parser = argparse.ArgumentParser()
    _add_base_args(parser)
    _add_output_args(parser)
    parser.add_argument(
        "infile",
        type=str,
        help="hdf5 file from rabbit",
    )
    parser.add_argument(
        "--eoscp",
        action="store_true",
        help="Override use of xrdcp and use the mount instead",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to config file for style formatting",
    )
    parser.add_argument(
        "--result",
        default=None,
        type=str,
        help="fitresults key in file (e.g. 'asimov'). Leave empty for data fit result.",
    )
    parser.add_argument(
        "--title",
        default="Rabbit",
        type=str,
        help="Title to be printed in upper left",
    )
    parser.add_argument(
        "--subtitle",
        default="",
        type=str,
        help="Subtitle to be printed after title",
    )
    parser.add_argument("--titlePos", type=int, default=2, help="title position")
    parser.add_argument(
        "--scaleTextSize",
        type=float,
        default=1.0,
        help="Scale all text sizes by this number",
    )
    parser.add_argument(
        "--lumi",
        type=float,
        default=None,
        help="Luminosity for plot labeling (in fb-1)",
    )
    return parser


def print_parser():
    """Return a parser with common arguments for print scripts.

    Scripts extend this parser by calling print_parser() and adding their
    own arguments.
    """
    parser = argparse.ArgumentParser()
    _add_base_args(parser)
    parser.add_argument(
        "infile",
        type=str,
        help="fitresults output",
    )
    parser.add_argument(
        "--result",
        default=None,
        type=str,
        help="fitresults key in file (e.g. 'asimov'). Leave empty for data fit result.",
    )
    return parser

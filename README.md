<p align="center">
  <img src="data/logo/logo.png" alt="Framework logo" width="180"/>
</p>

rabbit is a Python package for binned profile likelihood fits in high-energy physics, exploiting state-of-the-art differential programming.
Computations are based on the TensorFlow 2 library for the multithreading support on CPU and GPU, interfaced to SciPy minimizers.
Implemented approximations in the limit of large sample size simplify intensive computations.

## Tutorials and talks

Jupyter notebook tutorials are available in [notebooks/](notebooks/):
- [Tutorial 1: Getting started](notebooks/tutorial_1_getting_started.ipynb)
- [Tutorial 2: Advanced topics (mappings, masked channels, Param models)](notebooks/tutorial_2_advanced.ipynb)
- [Tutorial 3: Fitting the Top Quark Mass](notebooks/tutorial_3_top_mass.ipynb)

Talks given about rabbit:
- [ACAT 2025](https://indico.cern.ch/event/1488410/contributions/6561542/)
- [PyHEP 2025](https://indico.cern.ch/event/1566263/timetable/#1-efficient-binned-profile-lik)

## Install

You can install rabbit via pip. It can be installed with the core functionality:
```bash
pip install rabbit-fit
```
Or with optional dependencies to use the plotting scripts
```bash
pip install rabbit-fit[plotting]
```

### Get the code

If you want to have more control or want to develop rabbit you can check it out as a (sub) module.

```bash
MY_GIT_USER=$(git config user.github)
git clone git@github.com:$MY_GIT_USER/rabbit.git
cd rabbit/
git remote add upstream git@github.com:WMass/rabbit.git
```

Get updates from the central repository (and main branch)
```bash
git pull upstream main
git push origin main
```

It can be run within a comprehensive singularity (recommended) or in an environment set up by yourself. 
It makes use of the [wums](https://pypi.org/project/wums) package for storing hdf5 files in compressed format.

### In a python virtual environment
The simplest is to make a python virtual environment. It depends on the python version you are working with (tested with 3.9.18).
First, make a python virtual environment, e.g. in the rabbit base directory (On some machines you have to use `python3`):
```bash
python -m venv env
```
Then activate it and install the necessary packages
```bash
source env/bin/activate
pip install wums[pickling,plotting] tensorflow tensorflow-probability tf_keras numpy h5py hist scipy matplotlib mplhep seaborn pandas plotly kaleido
```
The packages `matplotlib`, `mplhep`, `seaborn`, `pandas`, `plotly`, and `kaleido` are only needed for the plotting scripts. 
For the `rabbit_text2hdf5.py` conversion also the `uproot` package is needed.
In case you want to contribute to the development, please also install the linters `isort`, `flake8`, `autoflake`, `black`, and `pylint` used in the pre-commit hooks and the github CI
Deactivate the environment with `deactivate`.

### In singularity
The singularity includes a comprehensive set of packages. 
But the singularity is missing the `wums` package, you have to check it out as a submodule.
It also comes with custom optimized builds that for example enable numpy and scipy to be run with more than 64 threads (the limit in the standard build).
Activate the singularity image (to be done every time before running code). 
```bash
singularity run /cvmfs/unpacked.cern.ch/gitlab-registry.cern.ch/bendavid/cmswmassdocker/wmassdevrolling\:latest
```

### Run the code
Setting up environment variables and python path (to be done every time before running code).
```bash
source setup.sh
```

## Making the input tensor
An example can be found in `tests/make_tensor.py`. Run it with:
```bash
python tests/make_tensor.py -o test_tensor.hdf5
```

### Systematic uncertainties
Systematic uncertainties are implemented by default using a log-normal probability density (with a multiplicative effect on the event yield).  Gaussian uncertainties with an additive effect on the event yield can also be used.  This is configured through the `systematic_type` parameter of the `TensorWriter`.

### Sparse tensor
By setting `sparse=True` in the `TensorWriter` constructor the tensor is stored in the sparse representation. 
This is useful when working with a sparse tensor, e.g. having many bins/processes/systematics where each bin/process/systematic only contributes to a small number of bins/processes/systematics. 
This is often the case in the standard profile likelihood unfolding. 

### Symmetrization
By default, systematic variations are asymmetric. 
However, defining only symmetric variations can be beneficial as a fully symmetric tensor has reduced memory consumption, simplifications in the likelihood function in the fit, and is usually numerically more stable. 
Different symmetrization options are supported:
 * `"average"` (default): Symmetrize by taking the average of the up and down variations. This is the recommended option for vairations that are expected to be symmetric.
 * `"conservative"`: Symmetrize by taking the larger of the two variations by magnitude. This option is less recommended but can be used as cross check against "average".
 * `"linear"`: Split the asymmetric variation into two symmetric ones (average and half-difference), where the difference term models a piecewise linear dependence on the nuisance parameter. Produces two systematics: `<name>SymAvg` and `<name>SymDiff`. This option is recommended for variations that are expected to be asymmetric.
 * `"quadratic"`: Like `"linear"` but the difference term is scaled by `sqrt(3)`, modeling a quadratic dependence on the nuisance parameter, and being more conservative than `"linear"`.
If a systematic variation is added by providing a single histogram, the variation is mirrored.

### Masked channels
Masked channels can be added that don't contribute to the likelihood but are evaluated as any other channel. 
This is done by defining `masked=True` in the `tensorwriter` `add_channel` function. 
(Pseudo) Data histograms for masked channels are not supported.
This is useful for example to compute unfolded (differential) cross sections and their uncertainties, including global impacts, taking into account all nuisance parameters that affect these channels.

### text2hdf5
The input tensor can also be generated from the input used for the [Combine tool](https://link.springer.com/article/10.1007/s41781-024-00121-4)  using the `rabbit_text2hdf5.py` command.
This script is mainly intended for users that have these inputs already and want to perform some cross checks.
Only basic functionality is supported and for complex models the conversion can take long, it is thus recommended to directly produce the input tensor using the provided interface as explained above. 

### Diagnostics
Scripts for diagnosing the input tensor are available:
Running some checks for empty bins etc.
```bash
rabbit_debug_inputdata.py test_tensor.hdf5
```
Plotting the histograms that are actually used in the fit, supporting adding of systematic variations in the plot:
```bash
rabbit_plot_inputdata.py test_tensor.hdf5 -o results/
```


## Run the fit
For example:
```bash
rabbit_fit.py test_tensor.hdf5 -o results/fitresult.hdf5 -t 0 --doImpacts --globalImpacts --saveHists --computeHistErrors
```

### Packing the direct Hessian

For large binned fits using `--minimizerMethod tf-trust-exact`, try
`--hessianPacking compact` to omit structurally zero rows and columns
in the systematic Hessian products. Use `--hessianPacking channel` to
also consider separate products for channels with different systematic
support. This can help simultaneous fits where some processes or nuisance
parameters only affect a subset of the channels.

Packing applies to full-sample direct Hessians with symmetric log-normal
systematics, including the Gauss-Newton warm start. Each shard needs at
least 4096 bins and 1024 systematics. The planner retains dense products
when packing would save little work. Fold-specific terms keep their
existing implementation.

The likelihood and gradient are unchanged. Floating-point summation order
can change the trust-region steps or even the minimum reached in a
nonconvex fit. Compare the final NLL, EDM, parameters and uncertainties
against the default `--hessianPacking off` on representative inputs.

### Significance
`--significance` tests each POI against 0, the background-only hypothesis for a POI that scales a signal: it refits with the POI fixed at 0 and every other parameter profiled, the other POIs included (combine fixes them unless `--floatOtherPOIs 1`), and computes $q_0 = 2(\mathrm{NLL}(0) - \mathrm{NLL}_\mathrm{min})$, one-sided ($q_0 = 0$ for a best fit at or below 0), $Z = \sqrt{q_0}$ and $p_0 = \Phi(-Z)$. Give POI names to test only those. With `-t -1` it is the expected significance for the signal set by `--expectSignal`; with toys, each toy gets its own. A fit to data needs the POI unblinded with `--unblind`; the expected significance alone (`-t -1`) does not. The results are stored as `results["significance"][<POI>]`, a dict with `q0`, `Z`, `p0` and `poi_hat`:
```bash
rabbit_fit.py test_tensor.hdf5 -o results/ -t -1 0 --unblind --significance
```

### Bin-by-bin statistical uncertainties
Bin-by-bin statistical uncertainties on the templates are added by default and can be disabled at runtime using the `--noBinByBinStat` option. 
The Barlow-Beeston method is used to add implicit nuisance parameters for each template bin.
By default, the lite variant is used where one parameter is introduced per template bin, for the sum of all processes. 
Its variance is fixed at the nominal process composition. With `--binByBinStatDynamic` it is instead recomputed from the current per-process yields, $V = \sum_p \sigma_p^2 (n_p/w_p)^2$, so that a process scaled by a POI or a systematic carries its own MC statistical uncertainty along with it (as in Combine). The constraint keeps its nominal width and the variance enters through how the parameter scales the yields; for `normal-multiplicative` this gives exactly the same profiled likelihood as `--binByBinStatMode full`. It requires per-process `sumw2` in the input and costs one `[nbins, nproc]` reduction per evaluation.
The Barlow-Beeston-full method can be used by specifying `--binByBinStatMode full` which introduces implicit nuisance parameters for each process and each template bin.
By default these nuisance parameters are multiplied to the expected events and follow a gamma distribution for the probability density.
Gaussian uncertainties can also be used with `--binByBinStatType normal-additive` for an additive scaling or `--binByBinStatType normal-multiplicative` for a multiplicative scaling.
Inputs with beta variations (`TensorWriter.add_beta_variations`, MC-stat correlations from the bins of an unmasked channel to a masked one, e.g. the gen-level yields of an unfolding) need `--binByBinStatMode full` with `--binByBinStatType gamma` or `normal-multiplicative`; the fit stops with an error otherwise (these correlations used to be dropped silently, e.g. in the default lite mode).
In the case of `--binByBinStatMode full` and `--binByBinStatType gamma` no analytic solution is available and in each bin a 1D minimization is performed using Newton's method which can significantly increase the time required in the fit. 

### Chi-square fits
`--chisqFit` replaces the Poisson likelihood by a diagonal chi-square, $\sum_b (n_b - \nu_b)^2 / V_b$, and `--chisqVariance` chooses the variances $V_b$:
- `data` (default): the data variances of the dataset fitted, i.e. those stored with the data (`TensorWriter.add_data` keeps the variances of a weighted histogram) or with a pseudodata set, or those of a toy; otherwise the data themselves (Poisson), and so the expected yields for the Asimov dataset.
- `mc`: the MC statistical variance of the nominal templates, $\sum_p \mathrm{sumw2}_{b,p}$, for every dataset (data, Asimov, toys, pseudodata). It is a constant, like a data variance, not the variance of the templates at the fit point. As the bin-by-bin statistical uncertainties profile the same MC statistics, it requires `--noBinByBinStat` (and no `--mcStatDebias`).

For normal toys, the fit uses the same per-bin variance as the draw. With `--chisqVariance data` and no stored data variances, this is the toy's mean before randomization (observed or expected, according to `--toysDataMode`). For Poisson toys, the default fit variance is the fluctuated count.

`--covarianceFit` instead uses the full data covariance of the input.

### Mappings
Perform mappings on the parameters and observables (the histogram bins in the (masked) channels). 
Baseline mappings are defined in `rabbit/mappings/` and can be called in `rabbit_fit` with the `--mapping` or `-m` option e.g. `-m Select ch0 -m Project ch1 b`. 
The first argument is the mapping name followed by arguments passed into the mapping.
Available mappings are:
 * `BaseMapping`: Compute histograms in all bins and all channels.
 * `Select`: To select histograms of a channel, and perform a selection of processes and bins, supporting rebinning.
 * `Project`: To project histograms to lower dimensions, respecting the covariance matrix across bins. It is a `Select` where all axes of the channel that are not listed are summed, but the resulting axes follow the order in which they are requested.
 * `Normalize`: Same as `Project` but the result is normalized to its integral e.g. to compute normalized differential cross sections.
 * `Ratio`: To compute the ratio between channels, processes, or histogram bins.
 * `Normratio`: To compute the ratio of normalized histograms.

Mappings can be specified on the command line and can feature different parsing syntax.
A convention is set up for parsing process and axes selections (e.g. in the `Select` and `Ratio` mappings). For selecting processes a comma separated list, e.g. <process_0>,<process_1>...
and for axes selections <axis_name_0>:<selection_0>,<axis_name_1>:<selection_1>,... i.e. a comma separated list of axis names and selections separated by ":".
Selections can be
- integers for bin indices,
- `slice()` objects e.g. `slice(0j,2,2)` where `j` can be used to index by axis value,
- `sum` to sum all bins of an axis,
- `rebin()` to rebin an axis with new edges,
- `None:None` for which `None` is returned, indicating no selection
Multiple selection per axis can be specified, e.g. `x:slice(2,8),x:sum`.

The mapping χ² counts the rank of the residual covariance as its number of
degrees of freedom. For custom mappings, `ndf_reduction` now serves as a
diagnostic cross-check. An exact identity reduces the rank automatically,
so the declaration no longer subtracts degrees of freedom.

The postfit projection assumes the parameters minimize the likelihood for the
current data. This matters when using `--noFit` or `--externalPostfit`. If the
likelihood gradient exceeds 0.01 standard deviations in the Fisher metric,
rabbit asks you to refit or use `--noChi2` to skip the mapping χ².

Custom mappings can be defined.
They can be specified with the full path to the custom mapping e.g. `-m custom_mapping.MyCustomMapping`. 
The path must be accessible from your `$PYTHONPATH` variable and an `__init__.py` file must be in the directory.

### Param models
Param models can be used to introduce free parameters to modify the number of predicted events in the fit.
Baseline models are defined in `rabbit/param_models/` and can be called in `rabbit_fit` with the `--paramModel` option, e.g. `--paramModel Mu`.
Multiple `--paramModel` arguments can be combined via a `CompositeParamModel`.
Available Param models are:
* `Mu`: Scale the number of events for each signal process with an unconstrained parameter, and background processes with 1. This is the default model.
* `Ones`: Return ones, i.e. leave the number of predicted events the same.
* `Mixture`: Scale the `primary` processes by `x` and the `complementary` processes by `1-x`.
* `ABCD`: Data-driven background estimation with four regions; D is predicted as `C·A/B` times an MC correction factor (`npoi=0`, `npou=3·n_bins`). CLI: `--paramModel ABCD <process> <ch_A> [ax:val ...] <ch_B> [ax:val ...] <ch_C> [ax:val ...] <ch_D> [ax:val ...]`.
* `SmoothABCD`: Like `ABCD` but one axis is parameterised with an exponential Chebyshev polynomial of configurable order (default `order=1`), reducing parameters from `3·n_bins` to `3·n_outer·(order+1)`. CLI: `--paramModel SmoothABCD <axis> [order:N] <process> <ch_A> ... <ch_D>`.
* `ExtendedABCD`: 6-region ABCD with log-linear fake-rate extrapolation: `D = C·Ax·B² / (Bx·A²)` (`npoi=0`, `npou=5·n_bins`). CLI: `--paramModel ExtendedABCD <process> <ch_Ax> [ax:val ...] <ch_Bx> [ax:val ...] <ch_A> [ax:val ...] <ch_B> [ax:val ...] <ch_C> [ax:val ...] <ch_D> [ax:val ...]`.
* `SmoothExtendedABCD`: Like `ExtendedABCD` but all five free-parameter regions are parameterised with an exponential Chebyshev polynomial along one smoothing axis (`npoi=0`, `npou=5·n_outer·(order+1)`). CLI: `--paramModel SmoothExtendedABCD <axis> [params:<src> | order:N] <process> <ch_Ax> [ax:val ...] <ch_Bx> [ax:val ...] <ch_A> [ax:val ...] <ch_B> [ax:val ...] <ch_C> [ax:val ...] <ch_D> [ax:val ...]`.
* `ABCDIsoMT`, `ExtendedABCDIsoMT`, `SmoothABCDIsoMT`, `SmoothExtendedABCDIsoMT`: Convenience wrappers for the above models in the (mt × relIso) plane, smoothed along `pt`, that derive all region dicts from a single channel name. CLI: `--paramModel SmoothExtendedABCDIsoMT [params:<src> | order:N] <process> <channel>`.

The smooth (extended) ABCD models can start the fit from pre-computed polynomial
coefficients instead of from zero. `params:<src>` takes them either from an
[auxiliary bundle](#auxiliary-data) of the input file (`params:aux:<name>`) or from a
standalone file (`params:<file.hdf5>`, datasets `params` and `order`); it is mutually
exclusive with `order:N`. With neither token, `SmoothExtendedABCDIsoMT` looks for the
auxiliary bundle `initial_params_SmoothExtendedABCDIsoMT_<process>_<channel>` and uses
it if the datacard carries one, so the tool that writes the datacard can ship starting
values that are guaranteed to match its binning.

### Auxiliary data

`TensorWriter.add_auxiliary(name, {key: array | list[str]})` stores a named bundle of
arbitrary arrays under a top-level `auxiliary` group. It is not used by the fit itself;
it is a side channel for param models to carry pre-computed inputs that must stay
consistent with the datacard. On the read side the bundles are available as
`FitInputData.auxiliary[name]`.

Custom Param models can be defined.
They can be specified with the full path to the custom mapping e.g. `--paramModel custom_model.MyCustomModel`. 
The path must be accessible from your `$PYTHONPATH` variable and an `__init__.py` file must be in the directory.

## Asymptotic upper limits

For a signal-strength parameter named `sig`, the following commands produce
the five expected background-only quantiles, then the observed limit and its
data-conditioned expected bands. A CLs threshold of 0.05 gives a 95% upper limit.

```bash
rabbit_limit.py input.hdf5 --asymptoticLimits sig -t -1 -o expected/
rabbit_limit.py input.hdf5 --asymptoticLimits sig -t 0 --unblind sig -o observed/
```

The likelihood mode follows the bounded, one-sided asymptotic CLs construction
used by [CMS Combine](https://cms-analysis.github.io/HiggsAnalysis-CombinedLimit/latest/part3/commonstatsmethods/#asymptotic-frequentist-limits).
At each trial signal strength rabbit profiles the observed and background-only
Asimov likelihoods. A downward fluctuation uses the likelihood at zero signal
as its reference and the corresponding bounded-statistic tails.
The limit CLI always enables `--allowNegativeParam` and uses linear
signal-strength coordinates because the derivative of the squared
parametrization vanishes at zero. This permits negative unconditional estimates
while retaining the background hypothesis as the lower bound on the upper limit.
This setting applies to every signal strength in the model. Untested floating
strengths can consequently go negative while profiling and can absorb a
contribution from the tested signal in a shared bin. To hold an untested
signal at a specified strength, use `--expectSignal other 1 --freezeParameters other`.
Custom parameter models must honor the linear-storage choice for a tested POI.
Python callers of `Fitter.profiled_nll_at_poi` can also profile a
square-root-stored POI by supplying the physical signal strength. Direct
physical profiles require the tested parameter to be unblinded.
With multiple tested parameters, the common Asimov dataset sets all of them
to zero, and each limit profiles the other floating parameters.

For observed limits, the background-only fit determines the nuisance values
used to generate Asimov counts and auxiliary measurements. Gaussian,
bin-by-bin, and external quadratic constraints are centered on this point.
Each external quadratic retains its input Hessian, including correlations.
For expected-only runs, these come from the model defaults. A supplied
chi-square data variance is retained for the Asimov measurement.
`--modes gaussian` uses quadratic profiles with the observed and Asimov
postfit standard errors. When the signal-sensitive bins are empty and the
data cannot determine an unrestricted Gaussian error, rabbit checks that the
observed profile rises from the physical boundary. The likelihood limit then
uses the conditional NLL at the boundary. The Gaussian approximation uses
the observed profile slope there and the background Asimov variance.
For a model with several signal strengths, rabbit checks each floating strength
separately. A strength that affects only independent empty bins and has zero
observed curvature is held at zero while fitting the other strengths to data.
Its own limit uses the boundary profile. The background Asimov scans still
profile the other floating strengths, and strengths identified by the data
can take negative values in the observed fit. If the empty bins are shared
between signals, or a combination of strengths has singular curvature, rabbit
reports the affected parameters.
`--modes likelihood` uses numerical profiles.
Both modes use asymptotic tail probabilities. MC-stat de-biased fits apply
rabbit's curvature-to-sandwich variance correction separately for each dataset.

To limit a scalar mapped yield, add e.g. `-m Project signal_masked` and name
the parameter that defines the background hypothesis with `--asymptoticLimits`.
The fit constrains the mapped yield directly, with bin-by-bin parameters
evaluated at their analytically profiled values. The reported limit is in yield
units and uses the background prediction of that mapping as its lower boundary.
A process selection such as `-m Select ch0 sig` limits the signal yield in
a one-bin channel, while `-m Select ch0` limits its total yield.
Observed mapped limits require unblinding all blinded parameters.

The output file `limits.hdf5` contains `{mode}_asymptoticLimits_expected`
with parameter, CLs threshold and background quantile axes (2.5%, 16%, 50%,
84%, 97.5%). Runs on observed data or generated toys also write
`{mode}_asymptoticLimits_observed` with the first two axes.

## Fit diagnostics

Parameter values and their uncertainties:
```bash
rabbit_print_pulls_and_constraints.py results/fitresult.hdf5
```

Uncertainty breakdown for parameter of interest, sometimes referred to nuisance parameter impacts:
```bash
rabbit_print_impacts results/fitresult.hdf5
```


## Contributing to the code

We use pre-commit hooks and linters in the CI. Activate git pre-commit hooks (only need to do this once when checking out)
```
git config --local include.path ../.gitconfig 
```
In case rabbit is included as a submodule, use instead:
```
git config --local include.path "$(git rev-parse --show-superproject-working-tree)/.gitconfig"
```

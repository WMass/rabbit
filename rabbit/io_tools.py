import re

import h5py
import numpy as np

from wums import ioutils  # isort: skip

# name under which rabbit_fit.py --contourScan stores the intervals
CONTOUR_SCAN = "contour_scan"


def _one_sigma(h_contour):
    """The 1 sigma intervals of a --contourScan result, or None when the fit did
    not scan that level (e.g. --contourLevels 2)."""
    for level in h_contour.axes["confidence_level"]:
        if float(level) == 1.0:
            return h_contour[{"confidence_level": level}]
    return None


def get_fitresult(fitresult_filename, result=None, meta=False):
    if isinstance(fitresult_filename, str):
        h5file = h5py.File(fitresult_filename, mode="r")
    else:
        h5file = fitresult_filename
    key = "results"
    if result is not None:
        key = f"{key}_{result}"
    elif key not in h5file.keys():  # fallback in case only asimov was fit
        key = f"{key}_asimov"
    if key not in h5file.keys():
        raise ValueError(f"'{key}' not in h5file, available keys are {h5file.keys()}")
    h5results = ioutils.pickle_load_h5py(h5file[key])
    if meta:
        meta = ioutils.pickle_load_h5py(h5file["meta"])
        return h5results, meta
    return h5results


def get_poi_names(meta):
    return np.concatenate((meta.get("pois", meta.get("signals")), meta["nois"])).astype(
        str
    )


def get_syst_labels(fitresult):
    h = fitresult["parms"].get()
    return np.array(h.axes["parms"])


def read_impacts_poi(
    fitresult,
    poi,
    grouped=False,
    impact_type="traditional",
    pulls=False,
    add_total=True,
    asym=False,
):
    # read impacts of a single POI
    # Asymmetric impacts are [down, up] along the last axis: the shift of the POI
    # when the nuisance moves to the lower and to the upper end of its interval.

    if asym and impact_type == "traditional" and "impacts_asym" not in fitresult.keys():
        # Fallback: read asymmetric traditional impacts from a generic
        # contour scan output if --asymImpacts wasn't run.
        if CONTOUR_SCAN not in fitresult.keys():
            raise ValueError(
                "Asymmetric impacts need a fit run with --asymImpacts or --contourScan"
            )
        h_impacts = _one_sigma(fitresult[CONTOUR_SCAN].get())
        if h_impacts is None:
            raise ValueError(
                "Asymmetric impacts need a fit run with --asymImpacts or "
                "--contourScan, the latter with 1 in its --contourLevels"
            )
    else:
        impact_name = "impacts"
        if impact_type != "traditional":
            impact_name = f"{impact_type}_{impact_name}"
        if asym:
            impact_name += "_asym"
        if grouped:
            impact_name += "_grouped"

        h_impacts = fitresult[impact_name].get()

    h_impacts = h_impacts[{"parms": poi}]

    impacts = h_impacts.values()
    labels = np.array(h_impacts.axes["impacts"])

    # the grouped asymmetric impacts already carry their own (asymmetric) Total
    if add_total and "Total" not in labels:
        h_parms = fitresult["parms"].get()
        total = np.sqrt(h_parms[{"parms": poi}].variance)
        if impacts.ndim == 2:
            impacts = np.append(impacts, [[-total, total]], axis=0)
        else:
            impacts = np.append(impacts, total)
        labels = np.append(labels, "Total")

    if pulls:
        pulls_labels, pulls, constraints = get_pulls_and_constraints(
            fitresult, asym=asym and impact_type == "traditional"
        )
        pulls_labels, pulls_prefit, constraints_prefit = get_pulls_and_constraints(
            fitresult, asym=asym and impact_type == "traditional", prefit=True
        )

        if len(pulls_labels) != len(labels):
            mask = [l in labels for l in pulls_labels]
            pulls = pulls[mask]
            pulls_prefit = pulls_prefit[mask]
            constraints = constraints[mask]
            constraints_prefit = constraints_prefit[mask]
        return pulls, pulls_prefit, constraints, constraints_prefit, impacts, labels

    return impacts, labels


def _filter_nuisance_data(
    labels,
    pulls,
    constraints,
    keep_patterns=None,
    exclude_patterns=None,
):
    if keep_patterns is None and exclude_patterns is None:
        return labels, pulls, constraints

    if isinstance(keep_patterns, str):
        keep_patterns = [keep_patterns]
    if isinstance(exclude_patterns, str):
        exclude_patterns = [exclude_patterns]

    keep_patterns = keep_patterns or []
    exclude_patterns = exclude_patterns or []

    def matches_any(patterns, label):
        return any(re.search(pattern, label) for pattern in patterns)

    mask = np.ones(len(labels), dtype=bool)
    if keep_patterns:
        mask &= np.array([matches_any(keep_patterns, label) for label in labels])
    if exclude_patterns:
        mask &= ~np.array([matches_any(exclude_patterns, label) for label in labels])

    filtered_labels = labels[mask]
    filtered_pulls = pulls[mask]

    if np.ndim(constraints) == 0:
        filtered_constraints = constraints
    else:
        indices = np.nonzero(mask)[0]
        filtered_constraints = np.take(constraints, indices, axis=0)

    return filtered_labels, filtered_pulls, filtered_constraints


def asym_constraints(fitresult, labels, sigmas, prefit=False):
    """Asymmetric constraints [down, up] of the parameters `labels`, as shifts
    from their best fit (down < 0 < up).

    They are the Delta(2NLL) = 1 intervals: from --contourScan for the scanned
    parameters, otherwise from --asymImpacts, where each scanned nuisance's
    shift of itself is its interval. Parameters that neither scanned (e.g. the
    POIs under --asymImpacts) and all prefit constraints keep the symmetric
    +/- sigma.
    """
    constraints = np.stack([-sigmas, sigmas], axis=-1)
    if prefit:
        return constraints

    sources = []
    if "impacts_asym" in fitresult.keys():
        sources.append(fitresult["impacts_asym"].get())
    if CONTOUR_SCAN in fitresult.keys():
        h = _one_sigma(fitresult[CONTOUR_SCAN].get())
        if h is not None:
            sources.append(h)
    if not sources:
        raise ValueError(
            "Asymmetric constraints need a fit run with --asymImpacts or "
            "--contourScan, the latter with 1 in its --contourLevels"
        )

    index = {str(label): i for i, label in enumerate(labels)}
    for h in sources:
        parms = [str(p) for p in h.axes["parms"]]
        values = h.values()
        for i, name in enumerate(h.axes["impacts"]):
            if name in index and name in parms:
                constraints[index[name]] = values[i, :, parms.index(name)]
    return constraints


def get_pulls_and_constraints(
    fitresult,
    prefit=False,
    asym=False,
    keep_nuisances=None,
    exclude_nuisances=None,
):
    hist_name = "parms_prefit" if prefit else "parms"
    h_parms = fitresult[hist_name].get()
    labels = np.array(h_parms.axes["parms"])
    pulls = h_parms.values()

    constraints = np.sqrt(h_parms.variances())
    if asym:
        constraints = asym_constraints(fitresult, labels, constraints, prefit=prefit)

    labels, pulls, constraints = _filter_nuisance_data(
        labels,
        pulls,
        constraints,
        keep_patterns=keep_nuisances,
        exclude_patterns=exclude_nuisances,
    )

    return labels, pulls, constraints


def get_postfit_hist_cov(fitresult, mapping="BaseMapping", channels=None):
    """
    Return postfit histogram and covariance matrix from selected channels (all if channel is None)
    """
    print(f"Load postfit histogram and covariance matrix")

    result = fitresult.get("mappings", fitresult.get("physics_models"))
    if mapping not in result.keys():
        raise IOError(
            f"{mapping} not found in fitresults, available mappings are {result.keys()}"
        )
    result = result[mapping]

    cov = result["hist_postfit_inclusive_cov"].get().values()
    if channels is not None:
        found_channels = [c for c in result["channels"].keys() if c in channels]
        if list(channels) != list(found_channels):
            raise RuntimeError(
                f"Not all channels found in fitresult or the order is wrong, requested: {channels} and found {found_channels}. Available: {result['channels'].keys()}."
            )
        h_data = [
            result["channels"][c]["hist_postfit_inclusive"].get() for c in channels
        ]

        # select submatric that corresponds to selected channels
        channel_idxs = [
            i for i, c in enumerate(result["channels"].keys()) if c in channels
        ]

        stops = np.cumsum(
            [
                len(c["hist_postfit_inclusive"].get().values().flatten())
                for c in result["channels"].values()
            ]
        )
        starts = np.array([0, *stops[:-1]])
        starts = starts[channel_idxs]
        stops = stops[channel_idxs]

        idxs = np.concat([np.arange(s, e) for s, e in zip(starts, stops)])

        cov = cov[np.ix_(idxs, idxs)]
    else:
        found_channels = [c for c in result["channels"].keys()]
        h_data = [
            c["hist_postfit_inclusive"].get() for k, c in result["channels"].items()
        ]

    return h_data, cov, found_channels

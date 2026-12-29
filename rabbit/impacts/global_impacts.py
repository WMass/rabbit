"""
Global impacts from shifting of auxiliary (global) observables
  i.e. shifting the nuisance parameter by its pre-fit uncertainty, the number of observed events in data by its uncertainty, etc.
This is the "shifted global observable" method.
Grouped impacts are obtained from adding the impacts of individual sources in quadrature.

There are three different definitions
a) the fully gaussian global impacts, which are extracted from a gaussian approximation of the likelihood and the global observables.
b) the likelihood based global impacts in the gaussian approximation, which are extracted from the likelihood terms of the global observables.
In this definition the individual impacts add up in quadrature to the total.
c) (TODO to be implemented) the fully likelihood based impacts, which are extracted by shifting the global observables and repeating the fit.

Ref. https://arxiv.org/abs/2307.04007
"""

import tensorflow as tf


def _gather_poi_noi_vector(v, noiidxs, nsignal_params=0, nmodel_params=None):
    if nmodel_params is None:
        nmodel_params = nsignal_params
    v_poi = v[:nsignal_params]
    v_noi = tf.gather(v[nmodel_params:], noiidxs)
    return tf.concat([v_poi, v_noi], axis=0)


def _compute_global_impact_group(d_squared, idxs):
    gathered = tf.gather(d_squared, idxs, axis=-1)
    d_squared_summed = tf.reduce_sum(gathered, axis=-1)
    return tf.sqrt(d_squared_summed)


def _compute_global_impacts_beta0_jvp(
    x,
    ubeta,
    beta_shape,
    compute_yields_with_beta_fn,
    compute_lbeta_fn,
    cov_dexpdx,
    profile=True,
):
    """
    Computes global impacts from beta parameters via Jacobian-vector products (JVPs).
    Computes one product dbeta/dx @ v per column v of 'cov_dexpdx', all at once in
    tf.vectorized_map, and never forms dbeta/dx. This wins when 'cov_dexpdx' has few
    columns (impacts on parameters) or there are many more beta parameters than explicit
    parameters (x), e.g. --binByBinStatMode full. With many columns and few beta
    parameters (impacts on many observable bins in lite mode) the backward mode can use
    less memory.

    The JVP is the gradient of a vector-Jacobian product: g(u) = u @ dbeta/dx is linear
    in u, so the gradient of g(u) @ v with respect to u is dbeta/dx @ v for any u.
    tf.autodiff.ForwardAccumulator is not used because it gives every input without a
    tangent an explicit tensor of zeros. For the systematic variations (logk), the largest
    tensor of the fit, that is a full second copy in dense mode, and in sparse mode the
    CSR matmul cannot be differentiated that way at all.
    """
    with tf.GradientTape() as t2:
        t2.watch(ubeta)
        with tf.GradientTape() as t1:
            t1.watch(ubeta)
            *_, beta = compute_yields_with_beta_fn(
                profile=profile, compute_norm=False, full=False
            )
            lbeta = compute_lbeta_fn(beta)
        pdlbetadbeta = t1.gradient(lbeta, ubeta)

    # pd2lbetadbeta2 is diagonal so we can use gradient instead of jacobian
    pd2lbetadbeta2_diag = t2.gradient(pdlbetadbeta, ubeta)

    # this is the cholesky decomposition of pd2lbetadbeta2
    sbeta = tf.linalg.LinearOperatorDiag(
        tf.sqrt(tf.reshape(pd2lbetadbeta2_diag, [-1])), is_self_adjoint=True
    )

    impacts_beta_shape = (*beta_shape, cov_dexpdx.shape[-1])
    impacts_beta0 = tf.zeros(shape=impacts_beta_shape, dtype=cov_dexpdx.dtype)

    # With no columns (no POIs and no NOIs) there is nothing to propagate and the
    # zeros above are the answer. tf.vectorized_map over an empty batch is not
    # safe: pfor's fallbacks fail on it for the ABCD-family models, stacking the
    # empty outputs of a while_loop or adding operands whose shapes disagree.
    if profile and cov_dexpdx.shape[-1] != 0:
        # dbeta/dx is None if not profiled (no relation)
        with tf.GradientTape(persistent=True, watch_accessed_variables=False) as t_u:
            with tf.GradientTape(watch_accessed_variables=False) as t_x:
                t_x.watch(x)
                *_, beta = compute_yields_with_beta_fn(
                    profile=True, compute_norm=False, full=False
                )
            # the value of u is irrelevant, only its shape matters
            u = tf.zeros_like(beta)
            t_u.watch(u)
            vjp = t_x.gradient(beta, x, output_gradients=u)

        def _tangents(tangent_vector):
            return t_u.gradient(vjp, u, output_gradients=tangent_vector)

        tangents = tf.transpose(cov_dexpdx)
        if tangents.shape[0] == 1:
            # Common case (single POI/NOI): avoid pfor/vectorized_map tracing
            # overhead for a length-1 batch.
            dbetadx_cov_dexpdx = tf.expand_dims(_tangents(tangents[0]), axis=0)
        else:
            dbetadx_cov_dexpdx = tf.vectorized_map(_tangents, tangents)

        # flatten all but first axes
        dbetadx_cov_dexpdx = tf.reshape(
            dbetadx_cov_dexpdx, [tf.shape(dbetadx_cov_dexpdx)[0], -1]
        )
        dbetadx_cov_dexpdx = tf.transpose(dbetadx_cov_dexpdx)

        impacts_beta0 += tf.reshape(sbeta @ dbetadx_cov_dexpdx, impacts_beta_shape)

    return impacts_beta0, sbeta


def _compute_global_impacts_beta0(
    x,
    ubeta,
    beta_shape,
    compute_yields_with_beta_fn,
    compute_lbeta_fn,
    cov_dexpdx,
    profile=True,
):
    """
    Computes global impacts from beta parameters in the traditional mode.
    Forms the full jacobian dbeta/dx, so its cost scales with the number of beta
    parameters rather than with the columns of 'cov_dexpdx'. This wins when there are
    few beta parameters and 'cov_dexpdx' has many columns (impacts on many observable
    bins in lite mode), and is much slower and more memory hungry in full mode.
    """
    with tf.GradientTape(persistent=True) as t2:
        t2.watch([x, ubeta])
        with tf.GradientTape(persistent=True) as t1:
            t1.watch([x, ubeta])
            *_, beta = compute_yields_with_beta_fn(
                profile=profile, compute_norm=False, full=False
            )
            lbeta = compute_lbeta_fn(beta)
        pdlbetadbeta = t1.gradient(lbeta, ubeta)
        dbetadx = t1.jacobian(beta, x)
    # pd2lbetadbeta2 is diagonal so we can use gradient instead of jacobian
    pd2lbetadbeta2_diag = t2.gradient(pdlbetadbeta, ubeta)

    # this is the cholesky decomposition of pd2lbetadbeta2
    sbeta = tf.linalg.LinearOperatorDiag(
        tf.sqrt(tf.reshape(pd2lbetadbeta2_diag, [-1])), is_self_adjoint=True
    )

    impacts_beta_shape = (*beta_shape, cov_dexpdx.shape[-1])
    impacts_beta0 = tf.zeros(shape=impacts_beta_shape, dtype=cov_dexpdx.dtype)

    if profile:
        dbetadx_cov_dexpdx = dbetadx @ cov_dexpdx
        dbetadx_cov_dexpdx = tf.reshape(
            dbetadx_cov_dexpdx, [-1, tf.shape(dbetadx_cov_dexpdx)[-1]]
        )

        impacts_beta0 += tf.reshape(sbeta @ dbetadx_cov_dexpdx, impacts_beta_shape)

    return impacts_beta0, sbeta


def _compute_beta0_impacts(
    x,
    ubeta,
    beta_shape,
    compute_yields_with_beta_fn,
    compute_lbeta_fn,
    global_impacts_from_jvp,
    bin_by_bin_stat_mode,
    cov_dexpdx,
    profile,
    pdexpdbeta,
    pd2ldbeta2_pdexpdbeta,
):
    """Compute beta0 impacts and variance, shared between parms and obs variants."""
    if global_impacts_from_jvp:
        impacts_beta0, sbeta = _compute_global_impacts_beta0_jvp(
            x,
            ubeta,
            beta_shape,
            compute_yields_with_beta_fn,
            compute_lbeta_fn,
            cov_dexpdx,
            profile,
        )
    else:
        impacts_beta0, sbeta = _compute_global_impacts_beta0(
            x,
            ubeta,
            beta_shape,
            compute_yields_with_beta_fn,
            compute_lbeta_fn,
            cov_dexpdx,
            profile,
        )

    if pdexpdbeta is not None:
        impacts_beta0 += tf.reshape(sbeta @ pd2ldbeta2_pdexpdbeta, impacts_beta0.shape)

    var_beta0 = tf.reduce_sum(tf.square(impacts_beta0), axis=0)
    impacts_beta0_process = None
    if bin_by_bin_stat_mode == "full":
        impacts_beta0_process = tf.sqrt(var_beta0)
        var_beta0 = tf.reduce_sum(var_beta0, axis=0)

    return tf.sqrt(var_beta0), impacts_beta0_process, var_beta0


def _compute_global_impacts_x0(x, compute_lc_fn, cov_dexpdx):
    with tf.GradientTape() as t2:
        with tf.GradientTape() as t1:
            lc = compute_lc_fn()
        dlcdx = t1.gradient(lc, x)
    # d2lcdx2 is diagonal so we can use gradient instead of jacobian
    d2lcdx2_diag = t2.gradient(dlcdx, x)

    # sc is the cholesky decomposition of d2lcdx2
    sc = tf.linalg.LinearOperatorDiag(tf.sqrt(d2lcdx2_diag), is_self_adjoint=True)
    return sc @ cov_dexpdx


def _data_stat_impacts(var_nobs):
    """Data stat impacts from the remainder var_total - var_x0 - var_beta0.

    The remainder is the data term's share of the curvature, which is not
    positive semi-definite in general: where the postfit residuals are large
    and the prediction is not linear in the parameters, the residual-weighted
    curvature of the prediction can make it negative. Bin-by-bin stat
    constraint centres beta0 far below 1 (which frequentist toys draw at low
    kstat, down to 0) pull the fit enough for it in lite mode. The square root
    of a negative remainder is reported as 0 rather than NaN; the groups then
    add up to more than the total.
    """
    return tf.sqrt(tf.nn.relu(var_nobs))


def _grouped_columns(impacts_x0_sq, group_idxs):
    """Quadrature-sum impacts_x0_sq over each group's columns -> [n_rows,
    n_groups]. group_idxs is a (ragged) list of full-x column-index lists, so
    syst and ParamModel sources are handled identically and a group may mix
    both."""
    n_groups = len(group_idxs)
    if n_groups == 0:
        return tf.zeros([tf.shape(impacts_x0_sq)[0], 0], dtype=impacts_x0_sq.dtype)
    flat_cols = []
    group_ids = []
    for gi, idxs in enumerate(group_idxs):
        for c in idxs:
            flat_cols.append(int(c))
            group_ids.append(gi)
    if not flat_cols:
        return tf.zeros(
            [tf.shape(impacts_x0_sq)[0], n_groups], dtype=impacts_x0_sq.dtype
        )
    gathered = tf.gather(impacts_x0_sq, tf.constant(flat_cols, dtype=tf.int64), axis=-1)
    summed = tf.transpose(
        tf.math.unsorted_segment_sum(
            tf.transpose(gathered),
            tf.constant(group_ids, dtype=tf.int32),
            num_segments=n_groups,
        )
    )
    return tf.sqrt(summed)


def _prepend_append_groups(
    impacts_grouped, impacts_x0_sq, systgroupidxs, nmodel_params, param_groupidxs
):
    """Prepend the syst groups and append the ParamModel impact groups to the
    stat/bbb block, in the getGroupedImpactsAxes order
    [syst groups | stat | bbb | param groups]. Groups are full-x column-index
    lists into impacts_x0_sq -- syst groups shifted into the nuisance block by
    nmodel_params, param groups indexing the leading param block -- so both are
    combined the same way and a group could mix the two."""
    if len(systgroupidxs):
        syst_cols = [[nmodel_params + int(i) for i in g] for g in systgroupidxs]
        impacts_grouped = tf.concat(
            [_grouped_columns(impacts_x0_sq, syst_cols), impacts_grouped], axis=-1
        )
    if param_groupidxs is not None and len(param_groupidxs):
        param_cols = [[int(i) for i in g] for g in param_groupidxs]
        impacts_grouped = tf.concat(
            [impacts_grouped, _grouped_columns(impacts_x0_sq, param_cols)], axis=-1
        )
    return impacts_grouped


def _compute_grouped_impacts(
    bin_by_bin_stat,
    bin_by_bin_stat_mode,
    systgroupidxs,
    nmodel_params,
    param_groupidxs,
    impacts_x0_sq,
    impacts_nobs,
    impacts_beta0_total,
    impacts_beta0_process,
):
    """Assemble the grouped impacts from the full per-source squared impacts
    (likelihood path). impacts_x0_sq is [n_rows, npar] over the whole
    parameter vector."""
    if bin_by_bin_stat:
        impacts_grouped = tf.stack([impacts_nobs, impacts_beta0_total], axis=-1)
        if bin_by_bin_stat_mode == "full":
            impacts_grouped = tf.concat(
                [impacts_grouped, tf.transpose(impacts_beta0_process)], axis=-1
            )
    else:
        impacts_grouped = impacts_nobs[..., None]

    return _prepend_append_groups(
        impacts_grouped, impacts_x0_sq, systgroupidxs, nmodel_params, param_groupidxs
    )


def global_impacts_parms(
    x,
    ubeta,
    beta_shape,
    compute_yields_with_beta_fn,
    compute_lbeta_fn,
    compute_lc_fn,
    nsignal_params,
    nmodel_params,
    noiidxs,
    systgroupidxs,
    bin_by_bin_stat,
    bin_by_bin_stat_mode,
    global_impacts_from_jvp,
    cov,
    param_groupidxs=None,
    mcstat_extra_var=None,
):
    """Global impacts on the POIs and NOIs, decomposing `cov`.

    mcstat_extra_var: see traditional_impacts.impacts_parms. For an MC-stat
    de-biased fit `cov` is the curvature covariance and this is the variance the
    reported covariance adds to it; appended as "mcStatDebias" and "mcStat"
    (bin-by-bin stat and de-biasing terms in quadrature), so that the groups
    add up to the reported uncertainty.
    """
    idxs_poi = tf.range(nsignal_params, dtype=tf.int64)
    idxs_noi = tf.constant(nmodel_params + noiidxs, dtype=tf.int64)
    idxsout = tf.concat([idxs_poi, idxs_noi], axis=0)

    dexpdx = tf.one_hot(idxsout, depth=cov.shape[0], dtype=cov.dtype)
    cov_dexpdx = tf.matmul(cov, dexpdx, transpose_b=True)

    var_total = tf.gather(tf.linalg.diag_part(cov), idxsout)

    impacts_beta0_total, impacts_beta0_process, var_beta0 = None, None, None
    if bin_by_bin_stat:
        impacts_beta0_total, impacts_beta0_process, var_beta0 = _compute_beta0_impacts(
            x,
            ubeta,
            beta_shape,
            compute_yields_with_beta_fn,
            compute_lbeta_fn,
            global_impacts_from_jvp,
            bin_by_bin_stat_mode,
            cov_dexpdx,
            profile=True,
            pdexpdbeta=None,
            pd2ldbeta2_pdexpdbeta=None,
        )

    # impacts_x0 is the per-source impact over the WHOLE parameter vector
    # (one column per parameter); unconstrained entries (cw = 0) are exactly
    # zero. Per-1-sigma units come out automatically since
    # sc = sqrt(d2lc/dx2) = sqrt(cw) = 1/sigma. Params and systs are treated
    # identically -- no source subset is carried.
    impacts_x0 = tf.transpose(_compute_global_impacts_x0(x, compute_lc_fn, cov_dexpdx))

    impacts_x0_sq = tf.square(impacts_x0)
    var_x0 = tf.reduce_sum(impacts_x0_sq, axis=-1)

    var_nobs = var_total - var_x0
    if bin_by_bin_stat:
        var_nobs -= var_beta0

    impacts_grouped = _compute_grouped_impacts(
        bin_by_bin_stat,
        bin_by_bin_stat_mode,
        systgroupidxs,
        nmodel_params,
        param_groupidxs,
        impacts_x0_sq,
        _data_stat_impacts(var_nobs),
        impacts_beta0_total,
        impacts_beta0_process,
    )

    if mcstat_extra_var is not None:
        var_debias = tf.nn.relu(tf.gather(mcstat_extra_var, idxsout))
        var_mcstat = var_debias
        if bin_by_bin_stat:
            var_mcstat = var_mcstat + var_beta0
        impacts_grouped = tf.concat(
            [
                impacts_grouped,
                tf.sqrt(var_debias)[:, None],
                tf.sqrt(var_mcstat)[:, None],
            ],
            axis=-1,
        )

    return impacts_x0, impacts_grouped


def global_impacts_obs(
    x,
    ubeta,
    beta_shape,
    compute_yields_with_beta_fn,
    compute_lbeta_fn,
    compute_lc_fn,
    nsignal_params,
    nmodel_params,
    systgroupidxs,
    bin_by_bin_stat,
    bin_by_bin_stat_mode,
    global_impacts_from_jvp,
    cov_dexpdx,
    expvar_flat,
    expvar_shape,
    profile,
    param_groupidxs=None,
    pdexpdbeta=None,
    pd2ldbeta2_pdexpdbeta=None,
    prefit_unconstrained_nuisance_uncertainty=0.0,
    mcstat_extra_var=None,
):
    """
    Global impacts on observable bins, used inside _expected_with_variance.

    mcstat_extra_var: for an MC-stat de-biased fit, where cov_dexpdx and
    expvar_flat are built from the curvature covariance, the variance the
    reported covariance adds per observable bin; appended as "mcStatDebias" and
    "mcStat" (bin-by-bin stat and de-biasing in quadrature).

    Unlike global_impacts_parms, this variant uses the already-computed cov_dexpdx
    and expvar_flat from the observable Jacobian, and includes the mapping contribution
    via pdexpdbeta / pd2ldbeta2_pdexpdbeta.

    The fully general contribution to the covariance matrix for a factorized likelihood
    L = sum_i L_i can be written as:
        cov_i = dexpdx @ cov_x @ d2L_i/dx2 @ cov_x @ dexpdx.T
    This is totally general and always adds up to the total covariance matrix.

    This can be factorized into impacts only if the individual contributions are rank 1.
    This is not the case in general for the data stat uncertainties, in particular where
    postfit nexpected != nobserved and nexpected is not a linear function of the poi's and
    nuisance parameters x.

    For the systematic and MC stat uncertainties this is equivalent to the more conventional
    global impact calculation (and without needing to insert the uncertainty on the global
    observables "by hand", which can be non-trivial beyond the Gaussian case).
    """
    # protect against inconsistency
    # FIXME this should be handled more generally e.g. through modification of
    # the constraintweights for prefit vs postfit, though special handling of the zero
    # uncertainty case would still be needed
    if (not profile) and prefit_unconstrained_nuisance_uncertainty != 0.0:
        raise NotImplementedError(
            "Global impacts calculation not implemented for prefit case where prefitUnconstrainedNuisanceUncertainty != 0."
        )

    impacts_beta0_total, impacts_beta0_process, var_beta0 = None, None, None
    if bin_by_bin_stat:
        impacts_beta0_total, impacts_beta0_process, var_beta0 = _compute_beta0_impacts(
            x,
            ubeta,
            beta_shape,
            compute_yields_with_beta_fn,
            compute_lbeta_fn,
            global_impacts_from_jvp,
            bin_by_bin_stat_mode,
            cov_dexpdx,
            profile,
            pdexpdbeta,
            pd2ldbeta2_pdexpdbeta,
        )

    # per-source impacts over the whole parameter vector (zero where cw = 0)
    impacts_x0 = tf.transpose(_compute_global_impacts_x0(x, compute_lc_fn, cov_dexpdx))

    impacts_x0_sq = tf.square(impacts_x0)
    var_x0 = tf.reduce_sum(impacts_x0_sq, axis=-1)

    var_nobs = expvar_flat - var_x0
    if bin_by_bin_stat:
        var_nobs -= var_beta0

    impacts_grouped = _compute_grouped_impacts(
        bin_by_bin_stat,
        bin_by_bin_stat_mode,
        systgroupidxs,
        nmodel_params,
        param_groupidxs,
        impacts_x0_sq,
        _data_stat_impacts(var_nobs),
        impacts_beta0_total,
        impacts_beta0_process,
    )

    if mcstat_extra_var is not None:
        var_debias = tf.nn.relu(mcstat_extra_var)
        var_mcstat = var_debias + (var_beta0 if bin_by_bin_stat else 0.0)
        impacts_grouped = tf.concat(
            [
                impacts_grouped,
                tf.sqrt(var_debias)[:, None],
                tf.sqrt(var_mcstat)[:, None],
            ],
            axis=-1,
        )

    impacts = tf.reshape(impacts_x0, [*expvar_shape, impacts_x0.shape[-1]])
    impacts_grouped = tf.reshape(
        impacts_grouped, [*expvar_shape, impacts_grouped.shape[-1]]
    )

    return impacts, impacts_grouped


def _gaussian_global_impacts(
    dxdx0,
    dxdnobs,
    dxdbeta0,
    varx0,
    varnobs,
    varbeta0,
    bin_by_bin_stat,
    bin_by_bin_stat_mode,
    beta_shape,
    systgroupidxs,
    nmodel_params,
    param_groupidxs=None,
    data_cov_inv=None,
):
    # Per-source impact over the whole parameter vector: a unit-sigma shift of
    # source j moves the poi/noi by dxdx0[:, j] * sqrt(var_x0[j]). Unit-
    # constrained nuisances have var = 1, priored params their prior sigma,
    # unconstrained entries var = 0 (zero column). No param/syst split.
    impacts = dxdx0 * tf.sqrt(varx0)
    impacts_x0_sq = tf.square(impacts)

    if data_cov_inv is not None:
        data_cov = tf.linalg.inv(data_cov_inv)
        # equivalent to tf.linalg.diag_part(dxdnobs @ data_cov @ tf.transpose(dxdnobs)) but avoiding computing full matrix
        data_stat = tf.einsum("ij,jk,ik->i", dxdnobs, data_cov, dxdnobs)
    else:
        data_stat = tf.reduce_sum(tf.square(dxdnobs) * varnobs, axis=-1)

    impacts_data_stat = tf.sqrt(data_stat)

    if bin_by_bin_stat:
        var_beta0 = tf.reduce_sum(
            tf.reshape(tf.square(dxdbeta0), (-1, *beta_shape)) * varbeta0, axis=1
        )

        impacts_beta0_process = None
        if bin_by_bin_stat_mode == "full":
            impacts_beta0_process = tf.sqrt(var_beta0)
            var_beta0 = tf.reduce_sum(var_beta0, axis=-1)

        impacts_beta0_total = tf.sqrt(var_beta0)

        impacts_grouped = tf.stack([impacts_data_stat, impacts_beta0_total], axis=-1)
        if bin_by_bin_stat_mode == "full":
            impacts_grouped = tf.concat(
                [impacts_grouped, impacts_beta0_process], axis=-1
            )
    else:
        impacts_grouped = impacts_data_stat[..., None]

    impacts_grouped = _prepend_append_groups(
        impacts_grouped, impacts_x0_sq, systgroupidxs, nmodel_params, param_groupidxs
    )

    return impacts, impacts_grouped


def gaussian_global_impacts_parms(
    dxdx0,
    dxdnobs,
    dxdbeta0,
    varx0,
    varnobs,
    varbeta0,
    nsignal_params,
    nmodel_params,
    noiidxs,
    bin_by_bin_stat,
    bin_by_bin_stat_mode,
    beta_shape,
    systgroupidxs,
    param_groupidxs=None,
    data_cov_inv=None,
):
    # dxdx0 is the full per-source derivative collection; gather the poi/noi
    # rows whose impacts are reported (columns / sources are untouched).
    dxdx0 = _gather_poi_noi_vector(dxdx0, noiidxs, nsignal_params, nmodel_params)
    dxdnobs = _gather_poi_noi_vector(dxdnobs, noiidxs, nsignal_params, nmodel_params)
    dxdbeta0 = _gather_poi_noi_vector(dxdbeta0, noiidxs, nsignal_params, nmodel_params)

    return _gaussian_global_impacts(
        dxdx0,
        dxdnobs,
        dxdbeta0,
        varx0,
        varnobs,
        varbeta0,
        bin_by_bin_stat,
        bin_by_bin_stat_mode,
        beta_shape,
        systgroupidxs,
        nmodel_params,
        param_groupidxs,
        data_cov_inv,
    )


def gaussian_global_impacts_obs(
    dndx0,
    dndnobs,
    dndbeta0,
    varx0,
    varnobs,
    varbeta0,
    bin_by_bin_stat,
    bin_by_bin_stat_mode,
    beta_shape,
    systgroupidxs,
    nmodel_params,
    param_groupidxs=None,
    data_cov_inv=None,
):
    return _gaussian_global_impacts(
        dndx0,
        dndnobs,
        dndbeta0,
        varx0,
        varnobs,
        varbeta0,
        bin_by_bin_stat,
        bin_by_bin_stat_mode,
        beta_shape,
        systgroupidxs,
        nmodel_params,
        param_groupidxs,
        data_cov_inv,
    )

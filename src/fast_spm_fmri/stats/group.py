"""Pure-NumPy second-level group statistics (GLM, t-tests, FDR/FWE, sign-flip permutation)."""

import math

import numpy as np


def _betacf_vec(a, b, x, *, max_iter=200, eps=3e-14):
    """Vectorized Lentz continued fraction for regularized incomplete beta I_x(a, b)."""
    fpmin = 1e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = np.ones_like(x, dtype=np.float64)
    d = 1.0 - qab * x / qap
    d = np.where(np.abs(d) < fpmin, fpmin, d)
    d = 1.0 / d
    h = d.copy()

    for m in range(1, max_iter + 1):
        m2 = 2.0 * m
        # Even step
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = np.where(np.abs(d) < fpmin, fpmin, d)
        c = 1.0 + aa / c
        c = np.where(np.abs(c) < fpmin, fpmin, c)
        d = 1.0 / d
        h *= d * c
        # Odd step
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = np.where(np.abs(d) < fpmin, fpmin, d)
        c = 1.0 + aa / c
        c = np.where(np.abs(c) < fpmin, fpmin, c)
        d = 1.0 / d
        delta = d * c
        h *= delta
        if np.max(np.abs(delta - 1.0)) < eps:
            break
    return h


def regularized_incomplete_beta(a, b, x):
    """Compute regularized incomplete beta function I_x(a, b) without SciPy."""
    x_arr = np.asarray(x, dtype=np.float64)
    out = np.empty_like(x_arr, dtype=np.float64)
    zero = x_arr <= 0.0
    one = x_arr >= 1.0
    mid = (~zero) & (~one)
    out[zero] = 0.0
    out[one] = 1.0

    if np.any(mid):
        xm = x_arr[mid]
        log_beta = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
        bt = np.exp(a * np.log(xm) + b * np.log1p(-xm) - log_beta)
        sym = xm < (a + 1.0) / (a + b + 2.0)
        res = np.empty_like(xm)
        if np.any(sym):
            res[sym] = bt[sym] * _betacf_vec(a, b, xm[sym]) / a
        if np.any(~sym):
            res[~sym] = 1.0 - bt[~sym] * _betacf_vec(b, a, 1.0 - xm[~sym]) / b
        out[mid] = np.clip(res, 0.0, 1.0)
    return out


def student_t_sf(t_vals, df):
    """Upper-tail survival function P(T > t) for Student's t distribution with df > 0."""
    t_arr = np.asarray(t_vals, dtype=np.float64)
    nu = float(df)
    if nu <= 0.0:
        raise ValueError("Degrees of freedom must be positive.")
    x = nu / (nu + t_arr * t_arr)
    half_two_tail = 0.5 * regularized_incomplete_beta(0.5 * nu, 0.5, x)
    return np.where(t_arr >= 0.0, half_two_tail, 1.0 - half_two_tail)


def student_t_two_sided_p(t_vals, df):
    """Two-sided p-value P(|T| >= |t|) for Student's t distribution."""
    t_arr = np.asarray(t_vals, dtype=np.float64)
    nu = float(df)
    x = nu / (nu + t_arr * t_arr)
    return np.clip(regularized_incomplete_beta(0.5 * nu, 0.5, x), 0.0, 1.0)


def norm_isf(p_vals):
    """Inverse survival function of the standard normal distribution (Acklam rational approximation)."""
    p = np.clip(np.asarray(p_vals, dtype=np.float64), 1e-300, 1.0 - 1e-16)
    # Convert upper-tail p to lower-tail q = 1 - p, or compute -Phi^-1(p) directly.
    a = (-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00)
    b = (-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01)
    c = (-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
         -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00)
    d = (7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
         3.754408661907416e+00)

    plow = 0.02425
    phigh = 1.0 - plow
    z = np.empty_like(p)

    low = p < plow
    high = p > phigh
    mid = (~low) & (~high)

    if np.any(low):
        q = np.sqrt(-2.0 * np.log(p[low]))
        num = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5])
        den = ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
        z[low] = -num / den  # Note: -Phi^-1(p) = +upper z
    if np.any(mid):
        q = p[mid] - 0.5
        r = q * q
        num = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q
        den = (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
        z[mid] = -(num / den)
    if np.any(high):
        q = np.sqrt(-2.0 * np.log1p(-p[high]))
        num = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5])
        den = ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
        z[high] = num / den
    return z


def group_glm(maps, design_matrix, contrast, *, mask=None):
    """Fit a voxelwise second-level OLS GLM across N subject 3D maps."""
    data = np.asarray(maps, dtype=np.float64)
    if data.ndim != 4:
        raise ValueError(f"Expected 4D array of shape (N, X, Y, Z), got {data.shape}")
    n_sub = data.shape[0]
    shape3 = data.shape[1:]

    x = np.asarray(design_matrix, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    if x.shape[0] != n_sub:
        raise ValueError(f"Design matrix rows ({x.shape[0]}) != number of maps ({n_sub}).")
    c = np.asarray(contrast, dtype=np.float64).reshape(-1)
    if c.size != x.shape[1]:
        raise ValueError(f"Contrast length ({c.size}) != design columns ({x.shape[1]}).")

    rank = int(np.linalg.matrix_rank(x))
    df = n_sub - rank
    if df <= 0:
        raise ValueError(f"Insufficient degrees of freedom: N={n_sub}, rank={rank}.")

    if mask is not None:
        brain_mask = np.asarray(mask, dtype=bool)
        if brain_mask.shape != shape3:
            raise ValueError(f"Mask shape {brain_mask.shape} != map shape {shape3}")
    else:
        brain_mask = np.all(np.isfinite(data), axis=0) & np.any(data != 0.0, axis=0)

    y = data[:, brain_mask]  # (N, V)
    pinv_x = np.linalg.pinv(x)  # (P, N)
    beta = pinv_x @ y  # (P, V)
    resid = y - x @ beta
    resms = np.sum(resid * resid, axis=0) / float(df)

    con_vals = c @ beta
    c_var_factor = float(c @ (pinv_x @ pinv_x.T) @ c)
    se = np.sqrt(np.maximum(resms * c_var_factor, 0.0))
    valid = se > 1e-12

    t_1d = np.zeros(y.shape[1], dtype=np.float64)
    t_1d[valid] = con_vals[valid] / se[valid]
    p_one = np.ones(y.shape[1], dtype=np.float64)
    p_two = np.ones(y.shape[1], dtype=np.float64)
    z_1d = np.zeros(y.shape[1], dtype=np.float64)

    if np.any(valid):
        p_one[valid] = student_t_sf(t_1d[valid], df)
        p_two[valid] = student_t_two_sided_p(t_1d[valid], df)
        z_1d[valid] = norm_isf(p_one[valid])

    def scatter(arr, fill=0.0):
        out = np.full(shape3, fill, dtype=np.float32)
        out[brain_mask] = arr.astype(np.float32)
        return out

    return {
        "con": scatter(con_vals, 0.0),
        "resms": scatter(resms, 0.0),
        "t": scatter(t_1d, 0.0),
        "z": scatter(z_1d, 0.0),
        "p_one_sided": scatter(p_one, 1.0),
        "p_two_sided": scatter(p_two, 1.0),
        "df": int(df),
        "mask": brain_mask,
        "n_voxels": int(np.count_nonzero(brain_mask)),
    }


def _append_centered_covariates(base_x, covariates):
    if covariates is None:
        return base_x
    cov = np.asarray(covariates, dtype=np.float64)
    if cov.ndim == 1:
        cov = cov[:, None]
    if cov.shape[0] != base_x.shape[0]:
        raise ValueError(f"Covariate rows ({cov.shape[0]}) != subjects ({base_x.shape[0]}).")
    cov_centered = cov - np.mean(cov, axis=0, keepdims=True)
    return np.hstack([base_x, cov_centered])


def one_sample_ttest(maps, *, covariates=None, mask=None):
    """Second-level one-sample t-test (with optional centered covariates)."""
    data = np.asarray(maps, dtype=np.float64)
    x = _append_centered_covariates(np.ones((data.shape[0], 1), dtype=np.float64), covariates)
    c = np.zeros(x.shape[1], dtype=np.float64)
    c[0] = 1.0
    return group_glm(data, x, c, mask=mask)


def two_sample_ttest(group_a, group_b, *, covariates=None, mask=None):
    """Second-level two-sample t-test (Group A > Group B, with optional centered covariates)."""
    a = np.asarray(group_a, dtype=np.float64)
    b = np.asarray(group_b, dtype=np.float64)
    na, nb = a.shape[0], b.shape[0]
    data = np.concatenate([a, b], axis=0)
    base_x = np.zeros((na + nb, 2), dtype=np.float64)
    base_x[:na, 0] = 1.0
    base_x[na:, 1] = 1.0
    x = _append_centered_covariates(base_x, covariates)
    c = np.zeros(x.shape[1], dtype=np.float64)
    c[0] = 1.0
    c[1] = -1.0
    return group_glm(data, x, c, mask=mask)


def paired_ttest(cond_a, cond_b, *, mask=None):
    """Second-level paired t-test (Condition A > Condition B)."""
    diff = np.asarray(cond_a, dtype=np.float64) - np.asarray(cond_b, dtype=np.float64)
    return one_sample_ttest(diff, mask=mask)


def fdr_bh(p_map, *, mask=None, alpha=0.05):
    """Benjamini-Hochberg FDR correction returning (q_map, reject_mask)."""
    p = np.asarray(p_map, dtype=np.float64)
    valid = np.isfinite(p) if mask is None else (np.asarray(mask, dtype=bool) & np.isfinite(p))
    m = int(np.count_nonzero(valid))
    q_map = np.ones(p.shape, dtype=np.float32)
    reject = np.zeros(p.shape, dtype=bool)
    if m == 0:
        return q_map, reject

    pv = np.clip(p[valid], 0.0, 1.0)
    order = np.argsort(pv)
    ranked_p = pv[order]
    ranks = np.arange(1, m + 1, dtype=np.float64)
    q_sorted = ranked_p * (m / ranks)
    # Enforce monotonicity from largest to smallest p-value
    q_sorted = np.minimum.accumulate(q_sorted[::-1])[::-1]
    q_sorted = np.clip(q_sorted, 0.0, 1.0)

    qv = np.empty(m, dtype=np.float64)
    qv[order] = q_sorted
    q_map[valid] = qv.astype(np.float32)
    reject[valid] = qv <= float(alpha)
    return q_map, reject


def bonferroni_fwe(p_map, *, mask=None, alpha=0.05):
    """Voxelwise Bonferroni FWE correction returning (p_fwe_map, reject_mask)."""
    p = np.asarray(p_map, dtype=np.float64)
    valid = np.isfinite(p) if mask is None else (np.asarray(mask, dtype=bool) & np.isfinite(p))
    m = int(np.count_nonzero(valid))
    p_fwe = np.ones(p.shape, dtype=np.float32)
    reject = np.zeros(p.shape, dtype=bool)
    if m == 0:
        return p_fwe, reject
    adj = np.clip(p[valid] * m, 0.0, 1.0)
    p_fwe[valid] = adj.astype(np.float32)
    reject[valid] = adj <= float(alpha)
    return p_fwe, reject


def sign_flip_permutation_fwe(maps, *, n_permutations=500, mask=None, two_sided=False, seed=42):
    """Vectorized one-sample sign-flipping max-T permutation FWE correction."""
    data = np.asarray(maps, dtype=np.float64)
    n_sub = data.shape[0]
    shape3 = data.shape[1:]
    if n_sub < 2:
        raise ValueError("Permutation test requires at least 2 subjects.")

    if mask is not None:
        brain_mask = np.asarray(mask, dtype=bool)
    else:
        brain_mask = np.all(np.isfinite(data), axis=0) & np.any(data != 0.0, axis=0)

    y = data[:, brain_mask]  # (N, V)
    sum_sq = np.sum(y * y, axis=0)  # invariant under sign flips!
    obs_mean = np.mean(y, axis=0)
    obs_ss = np.maximum(sum_sq - n_sub * obs_mean * obs_mean, 0.0)
    obs_se = np.sqrt(obs_ss / (n_sub * (n_sub - 1.0)))
    valid = obs_se > 1e-12
    obs_t = np.zeros(y.shape[1], dtype=np.float64)
    obs_t[valid] = obs_mean[valid] / obs_se[valid]

    rng = np.random.default_rng(seed)
    n_perm = int(n_permutations)
    max_null = np.empty(n_perm, dtype=np.float64)
    # Process permutations in small batches via BLAS
    batch = min(64, n_perm)
    done = 0
    while done < n_perm:
        cur = min(batch, n_perm - done)
        signs = rng.choice((-1.0, 1.0), size=(cur, n_sub))
        if done == 0:
            signs[0, :] = 1.0  # Include observed identity permutation
        perm_mean = (signs @ y) / float(n_sub)  # (cur, V)
        perm_ss = np.maximum(sum_sq[None, :] - n_sub * perm_mean * perm_mean, 0.0)
        perm_se = np.sqrt(perm_ss / (n_sub * (n_sub - 1.0)))
        perm_t = np.zeros_like(perm_mean)
        nz = perm_se > 1e-12
        perm_t[nz] = perm_mean[nz] / perm_se[nz]
        if two_sided:
            max_null[done:done + cur] = np.max(np.abs(perm_t), axis=1)
        else:
            max_null[done:done + cur] = np.max(perm_t, axis=1)
        done += cur

    sorted_null = np.sort(max_null)
    stat_cmp = np.abs(obs_t) if two_sided else obs_t
    # Fraction of permutations with max_T >= observed T
    idx = np.searchsorted(sorted_null, stat_cmp, side="left")
    p_fwe_1d = (n_perm - idx + 1.0) / (n_perm + 1.0)
    p_fwe_1d = np.clip(p_fwe_1d, 0.0, 1.0)

    p_fwe_map = np.ones(shape3, dtype=np.float32)
    p_fwe_map[brain_mask] = p_fwe_1d.astype(np.float32)
    return {
        "p_fwe": p_fwe_map,
        "max_t_null": max_null,
        "t_fwe_05": float(np.percentile(max_null, 95.0)),
    }

"""Deterministic statistical primitives for paired interpretability experiments.

Provides Benjamini-Hochberg FDR adjustment, exact/Monte Carlo paired sign-flip
permutation tests, standardized paired effect sizes (Cohen's d_z), and
cluster-aware percentile bootstrap intervals using NumPy only.
"""

import numpy as np


def benjamini_hochberg(p_values):
    """Return Benjamini-Hochberg FDR-adjusted q-values in [0, 1].

    None and NaN entries are preserved as NaN in the output array. Finite
    p-values must lie in [0, 1]. Output q-values are monotonic in p-value order.
    """
    raw = [np.nan if v is None else float(v) for v in p_values]
    arr = np.asarray(raw, dtype=float)
    if arr.size == 0:
        return np.array([], dtype=float)
    valid_mask = np.isfinite(arr)
    valid_p = arr[valid_mask]
    if valid_p.size == 0:
        return np.full(arr.shape, np.nan, dtype=float)
    if np.any(valid_p < 0.0) or np.any(valid_p > 1.0):
        raise ValueError("p-values must lie in [0, 1]")
    m = valid_p.size
    order = np.argsort(valid_p, kind="mergesort")
    ranked = valid_p[order]
    ranks = np.arange(1, m + 1, dtype=float)
    adjusted = ranked * (m / ranks)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    adjusted = np.clip(adjusted, 0.0, 1.0)
    out_valid = np.empty(m, dtype=float)
    out_valid[order] = adjusted
    result = np.full(arr.shape, np.nan, dtype=float)
    result[valid_mask] = out_valid
    return result


def paired_sign_flip_pvalue(diffs, n_permutations=10_000, seed=42, zero_tol=1e-5):
    """Two-sided paired sign-flip permutation p-value for mean(diffs) != 0.

    Uses exact enumeration of all 2^n sign flips when n <= 12, and a
    deterministic Monte Carlo sign-flip test when n > 12 (with +1/+1
    Phipson-Smyth smoothing so p-values remain strictly positive).
    Returns 1.0 when all observations lie within ``zero_tol`` of zero to guard
    against spurious p-values from float32 rounding residuals.
    """
    values = np.asarray(diffs, dtype=float)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("diffs must be a 1D array of finite numbers")
    n = values.size
    if n == 0:
        return None
    observed = abs(float(values.mean()))
    if observed == 0.0 or float(np.max(np.abs(values))) <= float(zero_tol) or observed <= float(zero_tol):
        return 1.0
    tol = 1e-12
    if n <= 12:
        total = 1 << n
        bits = (np.arange(total, dtype=np.int64)[:, None] >> np.arange(n, dtype=np.int64)) & 1
        signs = bits.astype(float) * 2.0 - 1.0
        perm_stats = np.abs((signs @ values) / n)
        return float(np.mean(perm_stats >= observed - tol))
    if n_permutations < 100:
        raise ValueError("n_permutations must be at least 100")
    rng = np.random.default_rng(seed)
    signs = rng.choice((-1.0, 1.0), size=(int(n_permutations), n))
    perm_stats = np.abs((signs @ values) / n)
    exceed = int(np.sum(perm_stats >= observed - tol))
    return float((exceed + 1) / (int(n_permutations) + 1))


def paired_cohens_dz(diffs, *, zero_tol=1e-5):
    """Standardized paired effect size d_z = mean(diffs) / sd(diffs, ddof=1).

    Returns None when n < 2, all differences lie within ``zero_tol`` of zero,
    or the sample standard deviation is within ``zero_tol`` of zero.
    """
    values = np.asarray(diffs, dtype=float)
    if values.ndim != 1 or values.size < 2 or not np.isfinite(values).all():
        return None
    if float(np.max(np.abs(values))) <= float(zero_tol):
        return None
    sd = float(values.std(ddof=1))
    if sd <= float(zero_tol) or not np.isfinite(sd):
        return None
    return float(values.mean() / sd)


def cluster_bootstrap_ci(values, cluster_ids=None, seed=42, draws=500, confidence=0.95):
    """Deterministic percentile bootstrap CI for the mean across clusters/units.

    When `cluster_ids` is supplied, observations are first averaged within each
    distinct cluster (sorted deterministically) and clusters are resampled with
    replacement so repeated observations within a patient/group do not inflate n.
    """
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1 or not np.isfinite(arr).all():
        raise ValueError("Bootstrap needs 1D finite numeric values")
    if draws < 100 or not 0 < confidence < 1:
        raise ValueError("Use at least 100 draws and a confidence in (0,1)")
    if cluster_ids is not None:
        clusters = np.asarray(cluster_ids)
        if clusters.shape != arr.shape:
            raise ValueError("cluster_ids must have the same length as values")
        unique_clusters = sorted(set(clusters.tolist()), key=str)
        unit_values = np.asarray(
            [float(arr[clusters == cid].mean()) for cid in unique_clusters],
            dtype=float,
        )
    else:
        unit_values = arr
    if len(unit_values) < 2 or not np.isfinite(unit_values).all():
        raise ValueError("Bootstrap needs at least two finite units")
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(unit_values), size=(int(draws), len(unit_values)))
    means = unit_values[indices].mean(axis=1)
    tail = (1.0 - confidence) / 2.0
    return float(np.quantile(means, tail)), float(np.quantile(means, 1.0 - tail))


def adjust_experiment_pvalues(summaries, p_key="paired_control_p_value",
                              q_key="fdr_q_value"):
    """Attach Benjamini-Hochberg FDR q-values across multiple experiment summaries.

    Returns a new list of summary dicts without mutating the input list or dicts.
    """
    items = list(summaries)
    q_values = benjamini_hochberg([entry.get(p_key) for entry in items])
    adjusted = []
    for entry, q in zip(items, q_values):
        copy = dict(entry)
        copy[q_key] = None if np.isnan(q) else float(q)
        adjusted.append(copy)
    return adjusted

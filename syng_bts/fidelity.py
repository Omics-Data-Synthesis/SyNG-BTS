"""Numerical fidelity metrics for empirical and generated expression profiles."""

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist
from sklearn.metrics import adjusted_rand_score

from .data_utils import _METADATA_COLUMNS


def _validate_frame(frame: pd.DataFrame, name: str) -> None:
    if not isinstance(frame, pd.DataFrame):
        raise TypeError(f"{name} must be a pandas DataFrame.")
    if len(frame) < 2 or frame.shape[1] == 0:
        raise ValueError(f"{name} must have at least two rows and one marker.")
    if any(not isinstance(col, str) or not col.strip() for col in frame.columns):
        raise ValueError(f"{name} marker names must be nonempty strings.")
    if not frame.columns.is_unique:
        raise ValueError(f"{name} marker names must be unique.")
    metadata = [col for col in frame if col.lower() in _METADATA_COLUMNS]
    if metadata:
        raise ValueError(f"{name} contains reserved metadata columns: {metadata!r}.")
    invalid = [col for col, dtype in frame.dtypes.items() if dtype.kind not in "iuf"]
    if invalid:
        raise ValueError(f"{name} requires real numeric expression in {invalid!r}.")


def _evaluation_values(frame: pd.DataFrame, name: str, apply_log: bool) -> np.ndarray:
    values = frame.to_numpy(dtype=np.float64, na_value=np.nan)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError(f"{name} expression values must be finite and nonnegative.")
    if apply_log:
        return np.log1p(values) / np.log(2.0)
    return values


def _aligned_values(
    real_data: pd.DataFrame, generated_data: pd.DataFrame, apply_log: bool
) -> tuple[np.ndarray, np.ndarray]:
    if not isinstance(apply_log, (bool, np.bool_)):
        raise TypeError("apply_log must be a boolean.")
    _validate_frame(real_data, "real_data")
    _validate_frame(generated_data, "generated_data")
    real_cols, gen_cols = real_data.columns, generated_data.columns
    if not real_cols.equals(gen_cols):
        missing_gen = real_cols.difference(gen_cols, sort=False).tolist()
        missing_real = gen_cols.difference(real_cols, sort=False).tolist()
        if missing_gen or missing_real:
            raise ValueError(
                f"Marker mismatch: missing from generated_data: {missing_gen!r}, "
                f"missing from real_data: {missing_real!r}."
            )
        generated_data = generated_data.loc[:, real_cols]
    return (
        _evaluation_values(real_data, "real_data", apply_log),
        _evaluation_values(generated_data, "generated_data", apply_log),
    )


def _marker_moments(values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # Center before taking moments so small deviations from a large baseline
    # survive mean rounding. Binary scaling keeps sums and squares in range.
    baseline = values.min(axis=0)
    deviations = values - baseline
    exponents = np.frexp(deviations.max(axis=0))[1]
    np.ldexp(deviations, -exponents, out=deviations)
    mean = baseline + np.ldexp(deviations.mean(axis=0), exponents)
    sd = np.ldexp(deviations.std(axis=0, ddof=1), exponents)
    return mean, sd, sd / (mean + 1e-9)


def _mean_ccc(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2:
        return float("nan")
    # Covariance is translation invariant. Keep the difference between the
    # two origins for the mean-gap term, then scale all terms in one unit.
    x_min, y_min = x.min(), y.min()
    gap = x_min - y_min
    x, y = x - x_min, y - y_min
    span = max(x.max(), y.max(), abs(gap))
    if span == 0:
        return float("nan")
    exponent = np.frexp(span)[1]
    x, y = np.ldexp(x, -exponent), np.ldexp(y, -exponent)
    gap = np.ldexp(gap, -exponent) + (x.mean() - y.mean())
    covariance = np.cov(x, y, ddof=1)
    return float(2 * covariance[0, 1] / (covariance.trace() + gap**2))


def marker_marginal_summaries(
    real_data: pd.DataFrame, generated_data: pd.DataFrame, *, apply_log: bool
) -> dict[str, pd.DataFrame | dict[str, float | int]]:
    """Compare the mean, sample SD and coefficient of variation of each marker.

    Parameters
    ----------
    real_data, generated_data : pandas.DataFrame
        Feature-only expression matrices with samples in rows, at least two
        rows each, and the same unique, nonempty string marker names. Values
        must be finite, real, numeric and nonnegative. Row indices are ignored.
    apply_log : bool
        Apply log2(1 + x) to both matrices if True. False uses the supplied scale.

    Returns
    -------
    dict
        ``per_marker`` is indexed by marker in empirical order. For each of
        ``mean``, ``sd`` and ``cv``, it gives the empirical value (``real_``),
        generated value (``generated_``) and generated minus empirical difference
        (``delta_``). CV divides sample SD by the marker mean plus 1e-9.
        ``summary`` contains the median absolute difference across markers for
        each statistic (``medae_mean``, ``medae_sd``, ``medae_cv``), Lin's
        concordance of the marker means (``ccc_mean``), and ``n_real``,
        ``n_generated``, ``n_markers``. Concordance uses sample covariance and
        variances and is NaN for a single marker or a zero denominator.
    """
    real, generated = _aligned_values(real_data, generated_data, apply_log)
    real_stats = _marker_moments(real)
    gen_stats = _marker_moments(generated)
    columns = {}
    summary: dict[str, float | int] = {}
    for stat, x, y in zip(("mean", "sd", "cv"), real_stats, gen_stats, strict=True):
        delta = y - x
        columns[f"real_{stat}"] = x
        columns[f"generated_{stat}"] = y
        columns[f"delta_{stat}"] = delta
        # Linear interpolation at 0.5 also avoids summing two large errors.
        summary[f"medae_{stat}"] = float(np.quantile(np.abs(delta), 0.5))
    summary.update(
        ccc_mean=_mean_ccc(real_stats[0], gen_stats[0]),
        n_real=len(real),
        n_generated=len(generated),
        n_markers=real.shape[1],
    )
    return {
        "per_marker": pd.DataFrame(columns, index=real_data.columns.rename("marker")),
        "summary": summary,
    }


def source_ari(
    real_data: pd.DataFrame, generated_data: pd.DataFrame, *, apply_log: bool
) -> dict[str, float | int]:
    """Compare Ward clusters of pooled profiles with empirical/generated membership.

    Parameters
    ----------
    real_data, generated_data : pandas.DataFrame
        Feature-only expression matrices with the same marker and value
        requirements as :func:`marker_marginal_summaries`. Every supplied row
        contributes, including repeats. Constant markers retain their values.
    apply_log : bool
        Apply log2(1 + x) to both matrices if True. False uses the supplied scale.

    Returns
    -------
    dict
        ``source_ari`` is the signed adjusted Rand index after Euclidean Ward
        linkage and a two-cluster ``maxclust`` cut. Tied merge heights can
        yield a single cluster, in which case the score is NaN. The counts
        are ``n_real``, ``n_generated``, ``n_markers``, ``n_clusters``, and
        ``n_constant_generated`` (markers constant on the evaluation scale).
    """
    real, generated = _aligned_values(real_data, generated_data, apply_log)
    pooled = np.vstack((real, generated))
    low = pooled.min(axis=0)
    spans = pooled.max(axis=0) - low
    # Translate only where subtraction is exact (values in [low, 2*low]).
    # This removes large shared baselines. One binary scale for all markers
    # keeps Euclidean squares in range and preserves their relative weights.
    pooled -= np.where(low >= spans, low, 0.0)
    np.ldexp(pooled, -np.frexp(spans.max())[1], out=pooled)
    distances = pdist(pooled, metric="euclidean")
    clusters = fcluster(linkage(distances, method="ward"), t=2, criterion="maxclust")
    n_clusters = len(np.unique(clusters))
    sources = np.arange(len(clusters)) >= len(real)
    return {
        "source_ari": (
            float(adjusted_rand_score(sources, clusters))
            if n_clusters == 2
            else float("nan")
        ),
        "n_real": len(real),
        "n_generated": len(generated),
        "n_markers": real.shape[1],
        "n_clusters": n_clusters,
        "n_constant_generated": int((generated == generated[0]).all(axis=0).sum()),
    }

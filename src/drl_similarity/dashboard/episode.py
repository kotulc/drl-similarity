"""Episode-wide comparisons in a checkpoint's pooled activation space."""

from __future__ import annotations

import numpy as np
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

from drl_similarity.dashboard.charts import DISTANCE_METRICS
from drl_similarity.dashboard.comparison import feature_ranks
from drl_similarity.metrics import vector


def similarities(
    steps: np.ndarray,
    picks: np.ndarray,
    metric: str = "cosine",
    scale: vector.Standardizer | None = None,
) -> np.ndarray:
    """Score steps against fixed picks without building a step-by-step matrix."""
    if metric == "cosine":
        return vector.cosine_similarity_matrix(steps, picks)
    if metric == "dot_product":
        return steps.astype(float) @ picks.astype(float).T
    if metric == "mean_absolute_difference":
        steps = steps.astype(float)
        return np.column_stack([np.abs(steps - p).mean(axis=1) for p in picks])
    if metric == "spearman":
        return vector.correlation_similarity_matrix(feature_ranks(steps), feature_ranks(picks))
    if metric == "correlation":
        return vector.correlation_similarity_matrix(steps, picks)
    if metric == "normalized_euclidean" and scale is not None:
        return vector.normalized_euclidean_matrix(scale.transform(steps), scale.transform(picks))
    raise ValueError(f"Unsupported metric or missing standardizer: {metric}")


def advantage(focus: np.ndarray, others: np.ndarray, metric: str) -> np.ndarray:
    """Positive when the focus beats the best alternative, including for distances."""
    if metric in DISTANCE_METRICS:
        return np.min(others, axis=1) - focus
    return focus - np.max(others, axis=1)


@st.cache_data(max_entries=12, show_spinner=False)
def cluster_episode(steps: np.ndarray, picks: np.ndarray, count: int):
    """Fit on pooled episode activations, preserving their magnitudes. Number clusters by first appearance."""
    count = min(count, len(np.unique(steps, axis=0)))
    with threadpool_limits(limits=1):
        model = KMeans(n_clusters=count, random_state=0, n_init=5).fit(steps)
        assigned = model.predict(picks)
    order = np.unique(model.labels_, return_index=True)[1].argsort().argsort() + 1
    return order[model.labels_], order[assigned]


@st.cache_data(max_entries=8, show_spinner=False)
def episode_pca(steps: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Learn one coordinate system from the unscaled full episode, independent of the picks."""
    x = np.asarray(steps, dtype=float)
    mean = x.mean(axis=0)
    basis = np.zeros((2, x.shape[1]))
    shares = np.zeros(2)
    if len(x) > 1 and np.any(x != x[0]):
        with threadpool_limits(limits=1):
            model = PCA(n_components=min(2, x.shape[1]), random_state=0).fit(x)
        basis[: model.n_components_] = model.components_
        shares[: model.n_components_] = model.explained_variance_ratio_
    return (x - mean) @ basis.T, mean, basis, shares

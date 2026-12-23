"""Score saved episode observations in a single checkpoint's latent space."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
import streamlit as st
from scipy.stats import rankdata

from drl_similarity.activations.pooling import apply_pooling
from drl_similarity.activations.store import load_activation_bundle
from drl_similarity.agents.registry import get_algorithm_adapter
from drl_similarity.artifacts.manifest import sha256_file
from drl_similarity.config import AlgorithmConfig
from drl_similarity.dashboard.data import DashboardData, select_rows
from drl_similarity.errors import ExtractionError
from drl_similarity.metrics import vector


@dataclass(frozen=True)
class Window:
    first_offset: int
    activations: np.ndarray


@st.cache_data(max_entries=16, show_spinner=False)
def recorded_windows(
    checkpoint: Path,
    checkpoint_version: tuple[int, int],
    checkpoint_sha256: str,
    algorithm: AlgorithmConfig,
    source_layer: str,
    pooling: str,
    recordings: tuple[tuple[Path, int, tuple[int, ...]], ...],
    radius: int,
) -> dict[tuple[str, int], Window]:
    """Extract only the observation windows needed by the plots, deduplicating steps."""
    if sha256_file(checkpoint) != checkpoint_sha256:
        raise ExtractionError(
            "The checkpoint differs from the one used to extract the study activations."
        )
    agent = get_algorithm_adapter(algorithm.adapter).load(checkpoint, algorithm, None, device="cpu")
    if agent.recurrent:
        raise ExtractionError("Comparison windows currently require a feed-forward checkpoint.")

    windows = {}
    for path, _, centers in recordings:
        try:
            with np.load(path, allow_pickle=False) as archive:
                if "obs" not in archive.files:
                    continue
                observations = archive["obs"]
        except (OSError, ValueError, BadZipFile) as exc:
            raise ExtractionError(f"Could not read observations from {path.name}.") from exc

        spans = {
            center: range(max(0, center - radius), min(len(observations), center + radius + 1))
            for center in centers
            if center < len(observations)
        }
        steps = sorted({step for span in spans.values() for step in span})
        if not steps:
            continue
        batches = []
        for start in range(0, len(steps), 32):
            batch = observations[steps[start : start + 32]]
            try:
                raw = agent.extract(batch, layers=(source_layer,))[source_layer]
            except (ValueError, RuntimeError) as exc:
                raise ExtractionError(
                    f"{path.name} is incompatible with the selected checkpoint."
                ) from exc
            batches.append(apply_pooling(raw, pooling, context=source_layer))
        activations = np.concatenate(batches, axis=0)
        index_by_step = {step: index for index, step in enumerate(steps)}
        for center, span in spans.items():
            first = index_by_step[span.start]
            windows[path.stem, center] = Window(
                span.start - center, activations[first : first + len(span)]
            )
    return windows


@st.cache_data(max_entries=16, show_spinner=False)
def distance_standardizer(
    directory: str, version: str, run_id: str, capability: str, layer: str, *, train_only: bool
) -> vector.Standardizer:
    """Fit on the same curated activation samples used by the published distance metric."""
    bundle = load_activation_bundle(Path(directory), verify=False)
    entry = bundle.find(run_id, capability, layer)
    if entry is None:
        raise ExtractionError("The curated activations for this layer are unavailable.")
    activations = bundle.load(entry)
    train = bundle.clips["split"].eq("train").to_numpy()
    fitted_on = "all_clips"
    if train_only and train.any():
        activations = activations[train]
        fitted_on = "train_clips"
    return vector.fit_standardizer(activations.reshape(-1, entry.feature_dim), fitted_on=fitted_on)


def feature_ranks(values: np.ndarray) -> np.ndarray:
    """Rank features independently within each observation, averaging ties."""
    return rankdata(values, axis=1, method="average")


def aligned_scores(
    reference: Window,
    target: Window,
    metric: str,
    standardizer: vector.Standardizer | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compare observations at the same offset from each saved step."""
    lo = max(reference.first_offset, target.first_offset)
    hi = min(
        reference.first_offset + len(reference.activations),
        target.first_offset + len(target.activations),
    )
    a = reference.activations[lo - reference.first_offset : hi - reference.first_offset]
    b = target.activations[lo - target.first_offset : hi - target.first_offset]
    if metric == "dot_product":
        return np.arange(lo, hi), np.einsum("ij,ij->i", a, b, dtype=float)
    if metric == "mean_absolute_difference":
        return np.arange(lo, hi), np.abs(a.astype(float) - b).mean(axis=1)
    if metric == "normalized_euclidean":
        if standardizer is None:
            raise ExtractionError(
                "Normalized Euclidean requires curated activations for standardization."
            )
        a, b = standardizer.transform(a), standardizer.transform(b)
        score = vector.normalized_euclidean_matrix
    elif metric in {"correlation", "spearman"}:
        if metric == "spearman":
            a, b = feature_ranks(a), feature_ranks(b)
        score = vector.correlation_similarity_matrix
    elif metric == "cosine":
        score = vector.cosine_similarity_matrix
    else:
        raise ValueError(f"Unsupported comparison metric: {metric}")
    # Keep the intermediate pairwise matrix small even for wide requested windows.
    values = [
        np.diag(score(a[start : start + 32], b[start : start + 32]))
        for start in range(0, len(a), 32)
    ]
    return np.arange(lo, hi), np.concatenate(values) if values else np.empty(0)


def comparison_metrics(data: DashboardData) -> list[str]:
    metrics = ["cosine", "dot_product", "correlation", "spearman", "mean_absolute_difference"]
    if data.study.activations_dir and "normalized_euclidean" in data.study.metrics:
        metrics.append("normalized_euclidean")
    return metrics


def comparison_scale(
    data: DashboardData, run_id: str, checkpoint: str, layer: str, metric: str
) -> vector.Standardizer | None:
    if metric != "normalized_euclidean" or not data.study.activations_dir:
        return None
    published = select_rows(
        data.summaries, run_id=run_id, checkpoint=checkpoint, layer=layer, metric=metric
    )
    all_clips = published["preprocessing"].str.contains("fit_on_all_clips", na=False).any()
    return distance_standardizer(
        data.study.activations_dir,
        data.study.metrics_manifest_sha256,
        run_id,
        checkpoint,
        layer,
        train_only=not all_clips,
    )


def set_mean(scores: np.ndarray) -> np.ndarray:
    """Mean across picks per step, keeping gaps where no score is available."""
    valid = np.isfinite(scores)
    counts = valid.sum(axis=1)
    totals = np.sum(scores, where=valid, axis=1, dtype=float)
    return np.divide(totals, counts, out=np.full(len(scores), np.nan), where=counts > 0)

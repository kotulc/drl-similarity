"""Compare latents around saved picks using aligned agent-step offsets."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from html import escape
from itertools import combinations
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from drl_similarity.dashboard import charts
from drl_similarity.dashboard import components as ui
from drl_similarity.dashboard.comparison import (
    Window,
    aligned_scores,
    distance_standardizer,
    feature_ranks,
    recorded_windows,
)
from drl_similarity.dashboard.data import DashboardData, select_rows
from drl_similarity.metrics.vector import Standardizer
from drl_similarity.scenarios.selection import FramePick, read_selection
from drl_similarity.study_io import RunInfo


STYLE = Path(__file__).with_name("frame_selection.css")
GROUP_COLORS = ("#1976d2", "#c65c19")


@dataclass(frozen=True)
class GroupScores:
    name: str
    offsets: np.ndarray
    means: np.ndarray
    details: list[str]
    counts: list[int]


def _recordings(
    directory: Path, picks: list[FramePick]
) -> tuple[tuple[Path, int, tuple[int, ...]], ...]:
    steps: dict[str, set[int]] = defaultdict(set)
    for pick in picks:
        steps[pick.episode].add(pick.step)
    return tuple(
        (path, path.stat().st_mtime_ns, tuple(sorted(steps[path.stem])))
        for path in sorted((directory / "recordings").glob("*.npz"))
        if path.stem in steps
    )


def _eligible_runs(data: DashboardData) -> dict[str, RunInfo]:
    count = len(data.run_infos)
    if not -count <= data.recording_run_index < count:
        return {}
    origin = data.run_infos[data.recording_run_index]
    return {
        run.run_id: run
        for run in data.run_infos
        if run.environment == origin.environment
        and (
            not (run.observation_fingerprint and origin.observation_fingerprint)
            or run.observation_fingerprint == origin.observation_fingerprint
        )
    }


def _group_scores(
    name: str,
    pairs: list[tuple[FramePick, FramePick]],
    windows: dict[tuple[str, int], Window],
    metric: str,
    scale: Standardizer | None,
) -> GroupScores:
    """Average only finite comparisons available at each real episode offset."""
    samples: dict[int, list[tuple[str, float]]] = defaultdict(list)
    for target, reference in pairs:
        if target.location == reference.location:
            continue
        if target.location not in windows or reference.location not in windows:
            continue
        offsets, values = aligned_scores(
            windows[target.location], windows[reference.location], metric, scale
        )
        for offset, value in zip(offsets, values, strict=True):
            if np.isfinite(value):
                samples[int(offset)].append((reference.title, float(value)))
    if not samples:
        return GroupScores(name, np.array([]), np.array([]), [], [])
    offsets = np.arange(min(samples), max(samples) + 1)
    means = []
    details = []
    counts = []
    for offset in offsets:
        entries = samples[offset]
        counts.append(len(entries))
        means.append(np.mean([value for _, value in entries]) if entries else np.nan)
        details.append("<br>".join(f"{escape(title)} · {value:.4f}" for title, value in entries))
    return GroupScores(name, offsets, np.asarray(means), details, counts)


def _chart(lines: list[GroupScores], metric: str, limits: list[float]) -> go.Figure:
    figure = go.Figure()
    for i, line in enumerate(lines):
        if not line.offsets.size:
            continue
        figure.add_scatter(
            name=escape(line.name),
            x=line.offsets,
            y=line.means,
            mode="lines+markers",
            line=dict(color=GROUP_COLORS[i], width=2, dash="dash" if i else "solid"),
            marker=dict(
                symbol="diamond" if i else "circle", size=np.where(line.offsets == 0, 9, 5)
            ),
            text=line.details,
            customdata=line.counts,
            hovertemplate="<b>%{fullData.name}</b> · mean %{y:.4f}<br>%{customdata} picks<br>%{text}<extra></extra>",
        )
    lo = min(int(line.offsets[0]) for line in lines if line.offsets.size)
    hi = max(int(line.offsets[-1]) for line in lines if line.offsets.size)
    figure.update_layout(
        height=226,
        margin=dict(l=64, r=14, t=10, b=48),
        showlegend=False,
        hovermode="closest",
        dragmode=False,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    figure.update_xaxes(
        title=dict(text="Steps from saved picks", font=dict(size=12), standoff=10),
        range=[lo - 0.2, hi + 0.2],
        fixedrange=True,
        showgrid=False,
        automargin=True,
        zeroline=True,
        zerolinecolor="rgba(127,127,127,.55)",
    )
    if hi - lo <= 10:
        ticks = list(range(lo, hi + 1))
        figure.update_xaxes(tickvals=ticks, ticktext=[f"{t:+}" if t else "0" for t in ticks])
    figure.update_yaxes(
        title=dict(text=charts.metric_label(metric), font=dict(size=12), standoff=10),
        range=limits,
        fixedrange=True,
        tickformat=".3~f",
        nticks=4,
        gridcolor="rgba(127,127,127,.18)",
        zeroline=False,
        automargin=True,
    )
    return figure


@dataclass(frozen=True)
class ModelScores:
    windows: dict[tuple[str, int], Window]
    scale: Standardizer | None


def _project(vectors, metric, scale):
    """Match the metric's preprocessing before projecting onto two principal axes."""
    x = np.array(vectors, dtype=float)
    if metric == "normalized_euclidean":
        x = scale.transform(x)
    elif metric in {"cosine", "correlation", "spearman"}:
        if metric == "spearman":
            x = feature_ranks(x)
        if metric in {"correlation", "spearman"}:
            x -= x.mean(axis=1, keepdims=True)
        norms = np.linalg.norm(x, axis=1, keepdims=True)
        x /= np.where(norms > 0, norms, 1)
    x -= x.mean(axis=0)
    u, s, _ = np.linalg.svd(x, full_matrices=False)
    variance = s**2
    shares = variance / variance.sum() if variance.sum() else variance
    return (u * s)[:, :2], shares[:2]


def _embedding_map(items, selected, model, metric, name):
    anchor = items[selected][1]
    reference = model.windows.get(anchor.location)
    if reference is None:
        st.caption("This recording is unavailable.")
        return
    matches = []
    for group, pick in items:
        other = model.windows.get(pick.location)
        if other is None or pick.location == anchor.location:
            continue
        offsets, scores = aligned_scores(reference, other, metric, model.scale)
        score = scores[offsets == 0].item()
        if np.isfinite(score):
            matches.append((score, group, pick, other))
    if not matches:
        st.caption("No other saved stack has a valid score.")
        return
    matches.sort(key=lambda row: row[0], reverse=metric not in charts.DISTANCE_METRICS)
    rows = [(None, items[selected][0], anchor, reference), *matches]
    # Keep PCA orientation stable as the user changes the reference and rank order.
    order = sorted(range(len(rows)), key=lambda i: rows[i][2].location)
    xy, shares = _project(
        [w.activations[-w.first_offset] for w in (rows[i][3] for i in order)], metric, model.scale
    )
    xy = xy[np.argsort(order)]
    fig = go.Figure()
    for i in reversed(range(len(rows))):
        score, group, pick, _ = rows[i]
        detail = "Selected" if not i else f"{charts.metric_label(metric)} {score:.4f}"
        fig.add_scatter(
            x=[xy[i, 0]],
            y=[xy[i, 1]],
            mode="markers+text",
            marker=dict(
                size=28 if not i else 23,
                color="#172d43" if not i else GROUP_COLORS[0],
                line=dict(color="white", width=1.5),
            ),
            text=["●" if not i else str(i)],
            textfont=dict(color="white"),
            hovertext=[f"{escape(pick.title)} · {escape(group)}<br>Step {pick.step} · {detail}"],
            hovertemplate="%{hovertext}<extra></extra>",
        )
    fig.update_layout(
        height=280,
        margin=dict(t=14, b=42, l=55, r=20),
        showlegend=False,
        plot_bgcolor="#f7f9fc",
        dragmode=False,
        xaxis=dict(title=f"PC 1 · {shares[0]:.0%}", showticklabels=False),
        yaxis=dict(title=f"PC 2 · {shares[1]:.0%}", showticklabels=False, scaleanchor="x"),
    )
    st.plotly_chart(fig, config={"displayModeBar": False}, theme=None, key=f"map_{name}")
    lines = "".join(
        f'<div style="display:flex;gap:12px;padding:5px 0;border-bottom:1px solid #e6edf3">'
        f"<b>{i}</b><span>{escape(pick.title)} · {escape(group)}</span>"
        f'<strong style="margin-left:auto;font-variant-numeric:tabular-nums">{score:.4f}</strong></div>'
        for i, (score, group, pick, _) in enumerate(matches, 1)
    )
    st.html(lines)
    if len(rows) < len(items):
        st.caption("Duplicate stacks, missing recordings and undefined scores are omitted.")


def _element_differences(cases, anchor, model):
    """Signed differences at the saved step, averaging distinct stacks within each case."""
    reference = model.windows.get(anchor.location)
    if reference is None:
        return {}
    center = reference.activations[-reference.first_offset]
    result = {}
    for group, picks in cases.items():
        vectors = {}
        for pick in picks:
            window = model.windows.get(pick.location)
            if window is not None and pick.location != anchor.location:
                vector = window.activations[-window.first_offset]
                if np.isfinite(vector).all():
                    vectors[pick.location] = vector
        if vectors and np.isfinite(center).all():
            mean = np.mean(list(vectors.values()), axis=0, dtype=float)
            result[group] = (len(vectors), center, mean, mean - center)
    return result


def _embedding_heatmaps(cases, models, anchor):
    maps = {name: _element_differences(cases, anchor, model) for name, model in models.items()}
    limits = {
        name: max((np.abs(row[3]).max() for row in groups.values()), default=0)
        for name, groups in maps.items()
    }
    st.caption(
        "Each cell shows the group mean minus the reference at one vector element. "
        "Blue means lower, orange higher, and white equal. "
        "Only saved steps count, excluding the reference. Values use raw layer activations, independent of the metric."
    )
    shared = len(models) > 1 and st.checkbox(
        "Share color scale across models",
        value=True,
        help="Turn off to reveal smaller differences within each model. Compare magnitudes using the color bars.",
    )
    for col, (name, groups) in zip(st.columns(len(models)), maps.items(), strict=True):
        limit = max(limits.values()) if shared else limits[name]
        with col:
            st.markdown(f"**{name.capitalize()}**")
            for group in cases:
                if not cases[group]:
                    continue
                if group not in groups:
                    st.caption(f"{group.capitalize()} · No valid comparison stacks")
                    continue
                count, center, mean, delta = groups[group]
                width = min(len(delta), int(2 ** np.ceil(np.log2(np.sqrt(len(delta) * 2)))))
                height = (len(delta) + width - 1) // width

                def grid(values, width=width, height=height):
                    return np.pad(
                        np.asarray(values, dtype=float),
                        (0, width * height - len(values)),
                        constant_values=np.nan,
                    ).reshape(height, width)

                st.markdown(
                    f"**{group.capitalize()}** · {count} {'pick' if count == 1 else 'picks'} · {len(delta)} elements"
                )
                fig = go.Figure(
                    go.Heatmap(
                        z=grid(delta),
                        customdata=np.stack(
                            [grid(np.arange(len(delta))), grid(center), grid(mean)], axis=-1
                        ),
                        colorscale=[[0, "#096ac6"], [0.5, "#f8fafc"], [1, "#c65c19"]],
                        zmin=-limit if limit else -1,
                        zmax=limit or 1,
                        showscale=bool(limit),
                        colorbar=dict(
                            title="Mean − reference",
                            orientation="h",
                            thickness=9,
                            y=-0.3,
                            yanchor="top",
                        ),
                        hoverongaps=False,
                        xgap=1,
                        ygap=1,
                        hovertemplate="Element %{customdata[0]:.0f}<br>Reference %{customdata[1]:.5g}<br>Group mean %{customdata[2]:.5g}<br>Difference %{z:+.5g}<extra></extra>",
                    )
                )
                fig.update_layout(
                    height=130 + max(75, min(360, height * 17)),
                    margin=dict(t=4, b=80, l=54, r=12),
                    xaxis=dict(title="Element offset", dtick=max(1, width // 8)),
                    yaxis=dict(
                        title="Row start",
                        autorange="reversed",
                        tickmode="array",
                        tickvals=list(range(0, height, max(1, height // 6))),
                        ticktext=[str(i * width) for i in range(0, height, max(1, height // 6))],
                    ),
                )
                st.plotly_chart(
                    fig,
                    theme=None,
                    key=f"elements_{name}_{group}",
                    config={"displayModeBar": False},
                )


def _embedding_explorer(cases, models, metric):
    items = [(group, pick) for group, picks in cases.items() for pick in picks]
    if len(items) < 2 or not any(model.windows for model in models.values()):
        return
    with st.expander("Pick embeddings", expanded=True):
        labels = [f"{pick.title} · {group} · {pick.episode} / {pick.step}" for group, pick in items]
        picker, toggle = st.columns([3, 1])
        selected = picker.selectbox(
            "Reference pick",
            range(len(items)),
            format_func=labels.__getitem__,
            key="embedding_pick",
        )
        view = toggle.segmented_control(
            "Plot", ["PCs", "Heatmaps"], default="PCs", key="embedding_view"
        )
        if view == "Heatmaps":
            _embedding_heatmaps(cases, models, items[selected][1])
            return
        st.caption(
            "The dark dot is your pick. Numbers rank saved stacks by their full-vector score at offset 0, "
            + ("highest dot product first. " if metric == "dot_product" else "closest first. ")
            + "Each map uses its own two principal components (PCs). Percentages show the variation each axis captures. Nearby dots can overlap or appear closer than their scores suggest."
        )
        for col, (name, model) in zip(st.columns(len(models)), models.items(), strict=True):
            with col:
                st.markdown(f"**{name.capitalize()}** · {charts.metric_label(metric)}")
                _embedding_map(items, selected, model, metric, name)


def _means_table(groups, models: dict[str, ModelScores], metric: str) -> None:
    scores = [
        _group_scores(name, comparisons, model.windows, metric, model.scale)
        for name, comparisons in groups
        for model in models.values()
    ]
    offsets = sorted({0, *(int(t) for line in scores for t in line.offsets)})
    headers = "".join(f'<th colspan="{len(models)}">{escape(name)}</th>' for name, _ in groups)
    labels = "".join(f"<th>{escape(model.capitalize())}</th>" for _ in groups for model in models)
    rows = []
    for offset in offsets:
        cells = []
        for line in scores:
            pos = int(offset - line.offsets[0]) if line.offsets.size else -1
            if 0 <= pos < len(line.counts) and line.counts[pos]:
                count = line.counts[pos]
                cells.append(
                    f'<td>{line.means[pos]:.4f} <small>{count} {"pair" if count == 1 else "pairs"}</small></td>'
                )
            else:
                cells.append("<td>&mdash;</td>")
        label = f"{offset:+d}" if offset else "0 (saved)"
        rows.append(
            f'<tr class="{"saved" if offset == 0 else ""}"><th>{label}</th>{"".join(cells)}</tr>'
        )
    st.html(
        f'<div class="group-scores"><table><thead><tr><th rowspan="2">Offset</th>{headers}</tr>'
        f'<tr>{labels}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'
    )


def _comparison_group(
    pair: tuple[str, str],
    cases: dict[str, list[FramePick]],
    models: dict[str, ModelScores],
    metric: str,
    index: int,
) -> None:
    left, right = pair
    with st.container(key=f"comparison_group_{index}"):
        st.html(
            f'<h2 class="comparison-title">{escape(left.capitalize())} vs. {escape(right.capitalize())}</h2>'
        )
        missing = [label for label in pair if not cases[label]]
        if missing:
            st.caption(f"Save picks for {', '.join(missing)} to see this comparison.")
            return
        groups = [
            (f"Within {left}", list(combinations(cases[left], 2))),
            ("Between groups", [(a, b) for a in cases[left] for b in cases[right]]),
            (f"Within {right}", list(combinations(cases[right], 2))),
        ]
        st.caption(
            "Each cell averages the available pairs at one offset. Within a group, each distinct pair counts once. Between groups, each pick is paired with every pick in the other group."
        )
        _means_table(groups, models, metric)
        rows = {
            label: [
                {
                    name: [
                        _group_scores(
                            group.capitalize(),
                            [(pick, other) for other in cases[group]],
                            model.windows,
                            metric,
                            model.scale,
                        )
                        for group in pair
                    ]
                    for name, model in models.items()
                }
                for pick in cases[label]
            ]
            for label in pair
        }
        finite = [
            line.means[np.isfinite(line.means)]
            for row in rows.values()
            for panel in row
            for lines in panel.values()
            for line in lines
            if line.offsets.size
        ]
        if not finite:
            st.info("No comparable model stacks are available for these picks.")
            return
        lo = min(float(v.min()) for v in finite)
        hi = max(float(v.max()) for v in finite)
        pad = max(0.015, (hi - lo) * 0.12)
        limits = [lo - pad, hi + pad]
        if metric in charts.DISTANCE_METRICS:
            limits[0] = max(0, limits[0])
        elif metric != "dot_product":
            limits = [max(-1, limits[0]), min(1, limits[1])]
        legend = "".join(
            f'<span><i style="--trace:{GROUP_COLORS[i]}"></i>{escape(label.capitalize())} mean</span>'
            for i, label in enumerate(pair)
        )
        st.caption(
            "Each chart follows one pick. Lines average its scores against the indicated group, excluding itself. Hover for individual scores."
        )
        for side, label in enumerate(pair):
            with st.container(key=f"comparison_row_{index}_{side}"):
                st.html(
                    f'<h3 class="comparison-case">{escape(label.capitalize())} picks</h3><div class="comparison-legend">{legend}</div>'
                )
                width = min(3, max(len(cases[group]) for group in pair))
                for start in range(0, len(cases[label]), width):
                    columns = st.columns(width, gap="small")
                    for i, pick in enumerate(cases[label][start : start + width], start):
                        with (
                            columns[i - start],
                            st.container(key=f"comparison_panel_{index}_{side}_{i}"),
                        ):
                            st.html(
                                f"<h4>{escape(pick.title)}</h4><p>Recorded in {escape(pick.episode)} at step {pick.step}</p>"
                            )
                            for name, lines in rows[label][i].items():
                                st.html(f"<strong>{escape(name.capitalize())}</strong>")
                                if any(line.offsets.size for line in lines):
                                    st.plotly_chart(
                                        _chart(lines, metric, limits),
                                        width="stretch",
                                        config={"displayModeBar": False},
                                        key=f"comparison_chart_{index}_{side}_{i}_{name}",
                                    )
                                else:
                                    st.caption("No comparable model stacks at this step.")


def render(data: DashboardData) -> None:
    directory = Path(data.study.observations_file).parent
    settings = data.dashboard.selection
    dataset = str(data.manifests.get("scenarios", {}).get("dataset_id", ""))
    selection = read_selection(
        directory / "selection.yaml", dataset_id=dataset, frames_per_case=settings.frames_per_case
    )
    pairs = ui.comparison_pairs(data) or tuple(combinations(data.study.labels, 2))
    cases = {label: selection.picks(label) for pair in pairs for label in pair}
    st.html(STYLE)
    with st.container(key="frame_workspace"):
        ui.workspace_heading(
            data,
            "Similarity comparison",
            "See how similarly the selected model layer represents your saved picks.",
        )
        if dataset and selection.dataset_id and dataset != selection.dataset_id:
            st.warning("The saved picks belong to a different scenario dataset.")
            return
        if not any(cases.values()):
            st.info("Save picks in Frame selection to compare their model representations.")
            ui.page_link("scenario_explorer", "Open frame selection")
            return
        runs = _eligible_runs(data)
        if not runs or data.layers.empty:
            st.info("Checkpoint and layer metadata are required to score saved picks.")
            return
        run_id = next(iter(runs))
        if len(runs) > 1:
            run_id = st.selectbox("Run", list(runs), key="comparison_run")
        run = runs[run_id]
        run_layers = select_rows(data.layers, run_id=run_id)
        capabilities = [
            name
            for name in data.study.capabilities
            if name in run.selected and name in set(run_layers["capability"])
        ]
        if not capabilities:
            st.info("No recorded layers are available for this run.")
            return

        defaults = data.dashboard.default_filters
        with st.container(key="comparison_controls"):
            checkpoint_col, layer_col, metric_col, radius_col = st.columns(
                [1.3, 1.4, 1.6, 0.8], gap="small"
            )
            options = {name.capitalize(): (name,) for name in capabilities}
            if {"weak", "strong"}.issubset(capabilities):
                options = {"Strong + Weak": ("strong", "weak"), **options}
            choice = checkpoint_col.selectbox("Checkpoints", list(options), key="comparison_models")
            checkpoints = options[choice]
            entries = {(row["capability"], row["layer"]): row for _, row in run_layers.iterrows()}
            layers = [
                layer
                for layer in data.study.layers
                if all((name, layer) in entries for name in checkpoints)
            ]
            if not layers:
                st.info("These checkpoints have no layers in common.")
                return

            def layer_label(layer: str) -> str:
                sizes = {
                    name: f"{int(entries[name, layer]['feature_dim']):,}D" for name in checkpoints
                }
                if len(set(sizes.values())) == 1:
                    return f"{layer} · {next(iter(sizes.values()))}"
                return f"{layer} · " + " / ".join(
                    f"{name.capitalize()} {size}" for name, size in sizes.items()
                )

            layer = layer_col.selectbox(
                "Latent layer",
                layers,
                format_func=layer_label,
                help="D counts vector elements after pooling. Each checkpoint independently "
                "processes the same saved observation stacks. The dashboard caches these "
                "vectors and compares picks within each checkpoint.",
                index=layers.index(defaults.layer) if defaults.layer in layers else 0,
                key="comparison_layer",
            )
            metrics = [
                "cosine",
                "dot_product",
                "correlation",
                "spearman",
                "mean_absolute_difference",
            ]
            if data.study.activations_dir and "normalized_euclidean" in data.study.metrics:
                metrics.append("normalized_euclidean")
            metric = metric_col.selectbox(
                "Metric",
                metrics,
                index=metrics.index(defaults.primary_metric)
                if defaults.primary_metric in metrics
                else 0,
                format_func=charts.metric_label,
                key="comparison_metric",
            )
            radius = int(
                radius_col.number_input(
                    "± steps",
                    min_value=0,
                    value=settings.neighbor_steps,
                    step=1,
                    help="Number of agent steps on either side of each saved pick.",
                    key="comparison_radius",
                )
            )

        picks = [pick for group in cases.values() for pick in group]
        recordings = _recordings(directory, picks)
        models = {}
        for checkpoint in checkpoints:
            if not recordings:
                models[checkpoint] = ModelScores({}, None)
                continue
            scale = None
            entry = entries[checkpoint, layer]
            selected = run.selected[checkpoint]
            try:
                stat = selected.path.stat()
            except OSError:
                st.error(f"Checkpoint {selected.checkpoint_id} is unavailable.")
                return
            with st.spinner("Scoring recorded observations…"):
                windows = recorded_windows(
                    selected.path,
                    (stat.st_mtime_ns, stat.st_size),
                    str(entry["checkpoint_sha256"]),
                    run.algorithm,
                    str(entry["source_layer"]),
                    str(entry["pooling"]),
                    recordings,
                    radius,
                )
                if metric == "normalized_euclidean" and windows and data.study.activations_dir:
                    published = select_rows(
                        data.summaries,
                        run_id=run_id,
                        checkpoint=checkpoint,
                        layer=layer,
                        metric=metric,
                    )
                    all_clips = (
                        published["preprocessing"].str.contains("fit_on_all_clips", na=False).any()
                    )
                    scale = distance_standardizer(
                        data.study.activations_dir,
                        data.study.metrics_manifest_sha256,
                        run_id,
                        checkpoint,
                        layer,
                        train_only=not all_clips,
                    )
            models[checkpoint] = ModelScores(windows, scale)
        most_similar = 0 if metric in charts.DISTANCE_METRICS else 1
        guidance = (
            "Dot product has no fixed maximum. Larger vectors can score higher even with weaker alignment."
            if metric == "dot_product"
            else f"Closer to {most_similar} means more similar."
        )
        st.caption(
            f"**{guidance}** Offset 0 uses the saved stacks. "
            "At +1 both recordings advance one step. Each checkpoint scores the same inputs independently."
        )
        _embedding_explorer(cases, models, metric)
        if any(
            window.first_offset > -radius or window.first_offset + len(window.activations) <= radius
            for model in models.values()
            for window in model.windows.values()
        ):
            st.caption(
                "Pair counts change at episode boundaries. A pick at step 0 contributes only at offsets 0 and later."
            )
        for i, pair in enumerate(pairs):
            _comparison_group(pair, cases, models, metric, i)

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
    comparison_metrics,
    comparison_scale,
    feature_ranks,
    recorded_windows,
    set_mean,
)
from drl_similarity.dashboard.data import DashboardData, select_rows
from drl_similarity.metrics.vector import Standardizer
from drl_similarity.scenarios.selection import FramePick, read_selection
from drl_similarity.study_io import RunInfo


STYLE = Path(__file__).with_name("frame_selection.css")


@dataclass(frozen=True)
class PickScores:
    name: str
    offsets: np.ndarray
    scores: np.ndarray
    color: str
    is_mean: bool = False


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


def _pick_scores(pick, pair, cases, model, metric) -> list[PickScores]:
    target = model.windows.get(pick.location)
    if target is None:
        return []
    lines = []
    for group in pair:
        for index, other in enumerate(cases[group]):
            reference = model.windows.get(other.location)
            if reference is None or other.location == pick.location:
                continue
            offsets, scores = aligned_scores(target, reference, metric, model.scale)
            if np.isfinite(scores).any():
                lines.append(
                    PickScores(
                        f"{group.capitalize()} {index+1} / {other.title}",
                        offsets,
                        scores,
                        charts.pick_color(group, index),
                    )
                )
    return lines


def _set_scores(anchor, cases, model, metric):
    """Average the selected reference's valid scores per set at each offset."""
    lines = []
    for group in cases:
        members = _pick_scores(anchor, (group,), cases, model, metric)
        if not members:
            continue
        offsets = np.unique(np.concatenate([line.offsets for line in members]))
        scores = np.full((len(offsets), len(members)), np.nan)
        for col, line in enumerate(members):
            scores[np.searchsorted(offsets, line.offsets), col] = line.scores
        lines.append(
            PickScores(
                f"{group.capitalize()} mean",
                offsets,
                set_mean(scores),
                charts.pick_color(group, 0),
                is_mean=True,
            )
        )
    return lines


def _chart(lines: list[PickScores], metric: str, limits: list[float] | None) -> go.Figure:
    figure = go.Figure()
    for line in lines:
        figure.add_scatter(
            name=escape(line.name),
            x=line.offsets,
            y=line.scores,
            mode="lines+markers",
            line=dict(
                color=line.color,
                width=3 if line.is_mean else 2,
                dash="dash" if line.is_mean else "solid",
            ),
            marker=dict(
                color=line.color,
                symbol="diamond" if line.is_mean else "circle",
                size=np.where(line.offsets == 0, 9, 5),
            ),
            hovertemplate=escape(line.name.split(" / ", 1)[0]) + " · %{y:.4f}<extra></extra>",
        )
    lo = min(int(line.offsets[0]) for line in lines if line.offsets.size)
    hi = max(int(line.offsets[-1]) for line in lines if line.offsets.size)
    figure.update_layout(
        height=226,
        margin=dict(l=64, r=14, t=10, b=48),
        showlegend=lines[0].is_mean,
        legend=dict(orientation="h", y=1.05, yanchor="bottom"),
        hovermode="x unified",
        dragmode=False,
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
    colors = {}
    counts = defaultdict(int)
    for label, item in items:
        colors[label, item.location] = charts.pick_color(label, counts[label])
        counts[label] += 1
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
    dark = st.context.theme.type == "dark"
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
                color=colors[group, pick.location],
                line=dict(
                    color=("#fafafa" if dark else "#172d43")
                    if not i
                    else ("#0e1117" if dark else "#ffffff"),
                    width=3 if not i else 1.5,
                ),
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
        dragmode=False,
        xaxis=dict(title=f"PC 1 · {shares[0]:.0%}", showticklabels=False),
        yaxis=dict(title=f"PC 2 · {shares[1]:.0%}", showticklabels=False, scaleanchor="x"),
    )
    st.plotly_chart(
        ui.themed_plot(fig), config={"displayModeBar": False}, theme=None, key=f"map_{name}"
    )
    lines = "".join(
        f'<div style="display:flex;gap:12px;padding:5px 0;border-bottom:1px solid var(--rule)">'
        f"<b>{i}</b><span>{escape(pick.title)} · {escape(group)}</span>"
        f'<strong style="margin-left:auto;font-variant-numeric:tabular-nums">{score:.4f}</strong></div>'
        for i, (score, group, pick, _) in enumerate(matches, 1)
    )
    st.html(lines)
    if len(rows) < len(items):
        st.caption("Duplicate stacks, missing recordings and undefined scores are omitted.")


def _element_differences(cases, anchor, model):
    """Signed differences for each pick at the saved step."""
    reference = model.windows.get(anchor.location)
    if reference is None:
        return {}
    center = reference.activations[-reference.first_offset]
    result = {}
    for group, picks in cases.items():
        for index, pick in enumerate(picks):
            window = model.windows.get(pick.location)
            if window is not None and pick.location != anchor.location:
                vector = window.activations[-window.first_offset]
                if np.isfinite(vector).all() and np.isfinite(center).all():
                    result[group, index] = (center, vector, vector.astype(float) - center)
    return result


def _magnitudes(cases, models, anchor, means):
    with st.expander("Embedding magnitude", expanded=True):
        st.caption(
            "L2 length at offset 0. The reference is separate. "
            "Set means average the lengths of the remaining picks."
        )
        rows = {}
        for name, model in models.items():
            lengths = defaultdict(list)
            for group, picks in cases.items():
                for i, pick in enumerate(picks):
                    window = model.windows.get(pick.location)
                    if window is None:
                        continue
                    label = f"{group.capitalize()} {i + 1} / {pick.title}"
                    if pick.location == anchor.location:
                        label = f"Reference / {label}"
                    elif means:
                        label = f"{group.capitalize()} mean"
                    vector = window.activations[-window.first_offset]
                    lengths[label].append(np.linalg.norm(vector.astype(float)))
            for label, values in lengths.items():
                rows.setdefault(label, {"Pick": label})[name.capitalize()] = float(np.mean(values))
        st.dataframe(list(rows.values()), hide_index=True, width="stretch")


def _embedding_heatmaps(cases, models, anchor):
    maps = {name: _element_differences(cases, anchor, model) for name, model in models.items()}
    limits = {
        name: max((np.abs(row[2]).max() for row in groups.values()), default=0)
        for name, groups in maps.items()
    }
    st.caption(
        "Each cell shows one pick minus the reference at one vector element. "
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
            if not groups:
                st.caption("No valid comparison stacks.")
            for (group, index), (center, vector, delta) in groups.items():
                pick = cases[group][index]
                width = min(len(delta), int(2 ** np.ceil(np.log2(np.sqrt(len(delta) * 2)))))
                height = (len(delta) + width - 1) // width

                def grid(values, width=width, height=height):
                    return np.pad(
                        np.asarray(values, dtype=float),
                        (0, width * height - len(values)),
                        constant_values=np.nan,
                    ).reshape(height, width)

                st.html(
                    f'<strong style="color:{charts.pick_color(group,index)}">{escape(group.capitalize())} {index+1} / {escape(pick.title)}</strong> ({len(delta)} elements)'
                )
                fig = go.Figure(
                    go.Heatmap(
                        z=grid(delta),
                        customdata=np.stack(
                            [grid(np.arange(len(delta))), grid(center), grid(vector)], axis=-1
                        ),
                        colorscale=[[0, "#096ac6"], [0.5, "#f8fafc"], [1, "#c65c19"]],
                        zmin=-limit if limit else -1,
                        zmax=limit or 1,
                        showscale=bool(limit),
                        colorbar=dict(
                            title="Pick − reference",
                            orientation="h",
                            thickness=9,
                            y=-0.3,
                            yanchor="top",
                        ),
                        hoverongaps=False,
                        xgap=1,
                        ygap=1,
                        hovertemplate="Element %{customdata[0]:.0f}<br>Reference %{customdata[1]:.5g}<br>Pick %{customdata[2]:.5g}<br>Difference %{z:+.5g}<extra></extra>",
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
                    ui.themed_plot(fig),
                    theme=None,
                    key=f"elements_{name}_{group}_{index}",
                    config={"displayModeBar": False},
                )


def _embedding_explorer(cases, models, metric, items, selected):
    if len(items) < 2 or not any(model.windows for model in models.values()):
        return
    with st.expander("Pick embeddings", expanded=True):
        view = st.segmented_control(
            "Plot", ["PCs", "Heatmaps"], default="PCs", key="embedding_view"
        )
        if view == "Heatmaps":
            _embedding_heatmaps(cases, models, items[selected][1])
            return
        st.caption(
            "The outlined dot is your pick. Numbers rank saved stacks by their full-vector score at offset 0, "
            + ("highest dot product first. " if metric == "dot_product" else "closest first. ")
            + "Each map uses its own two principal components (PCs). Percentages show the variation each axis captures. Nearby dots can overlap or appear closer than their scores suggest."
        )
        for col, (name, model) in zip(st.columns(len(models)), models.items(), strict=True):
            with col:
                st.markdown(f"**{name.capitalize()}** · {charts.metric_label(metric)}")
                _embedding_map(items, selected, model, metric, name)


def _reference_charts(anchor, cases, models, metric, show_means):
    rows = {
        name: _set_scores(anchor, cases, model, metric)
        if show_means
        else _pick_scores(anchor, tuple(cases), cases, model, metric)
        for name, model in models.items()
    }
    finite = [line.scores[np.isfinite(line.scores)] for lines in rows.values() for line in lines]
    if not finite:
        st.info("No comparable stacks for this reference. Choose another pick or save more picks.")
        return
    lo = min(float(v.min()) for v in finite)
    hi = max(float(v.max()) for v in finite)
    pad = max(0.015, (hi - lo) * 0.12)
    limits = [lo - pad, hi + pad]
    if metric in charts.DISTANCE_METRICS:
        limits[0] = max(0, limits[0])
    elif metric != "dot_product":
        limits = [max(-1, limits[0]), min(1, limits[1])]
    st.subheader(f"Scores against {anchor.title}")
    st.caption(
        "Each line averages the reference's scores against the other available picks in one set."
        if show_means
        else "Each line compares the reference with one other pick. Larger points mark the saved steps."
    )
    names = list(dict.fromkeys(line.name for lines in rows.values() for line in lines))
    focus, isolate = ui.line_focus(names, f"reference_{anchor.episode}_{anchor.step}_{show_means}")
    for col, (name, lines) in zip(st.columns(len(rows)), rows.items(), strict=True):
        with col:
            st.markdown(f"**{name.capitalize()}**")
            if not lines or (focus and isolate and not any(line.name == focus for line in lines)):
                st.caption("No comparable scores for this selection.")
                continue
            fig = _chart(lines, metric, limits)
            fig.update_layout(height=400, showlegend=True)
            ui.emphasize_line(fig, escape(focus) if focus else None, isolate)
            st.plotly_chart(
                ui.themed_plot(fig), theme=None, width="stretch", key=f"reference_chart_{name}"
            )
    with st.expander("Scores by offset"):
        offsets = sorted(
            {int(t) for lines in rows.values() for line in lines for t in line.offsets}
        )
        records = [
            {
                "Reference": anchor.title,
                "Comparison": line.name,
                "Model": name.capitalize(),
                **{str(t): float(v) for t, v in zip(line.offsets, line.scores, strict=True)},
            }
            for name, lines in rows.items()
            for line in lines
        ]
        st.dataframe(
            records,
            column_order=["Reference", "Comparison", "Model", *map(str, offsets)],
            hide_index=True,
            width="stretch",
        )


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
            metrics = comparison_metrics(data)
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

        items = [(group, pick) for group, picks in cases.items() for pick in picks]
        reference_index = ui.reference_picker(items, dataset, "embedding_pick")
        anchor = items[reference_index][1]
        show_means = ui.set_means_control()
        picks = [pick for _, pick in items]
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
                if windows:
                    scale = comparison_scale(data, run_id, checkpoint, layer, metric)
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
        if any(
            window.first_offset > -radius or window.first_offset + len(window.activations) <= radius
            for model in models.values()
            for window in model.windows.values()
        ):
            st.caption(
                "Pair counts change at episode boundaries. A pick at step 0 contributes only at offsets 0 and later."
            )
        _reference_charts(anchor, cases, models, metric, show_means)
        _magnitudes(cases, models, anchor, show_means)
        _embedding_explorer(cases, models, metric, items, reference_index)

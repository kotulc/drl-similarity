"""Common controls, recording extraction and event tracks for episode pages."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from drl_similarity.dashboard import charts
from drl_similarity.dashboard import components as ui
from drl_similarity.dashboard.comparison import (
    Window,
    comparison_metrics,
    comparison_scale,
    recorded_windows,
    set_mean,
)
from drl_similarity.dashboard.data import DashboardData, select_rows
from drl_similarity.dashboard.episode import similarities
from drl_similarity.dashboard.pages.scenario_explorer import (
    _episode_label,
    _events,
    _metadata,
    _track,
)
from drl_similarity.dashboard.pages.similarity_comparison import STYLE, _eligible_runs, _recordings
from drl_similarity.scenarios.selection import FramePick, read_selection


COLORS = {"baseline": "#1976d2", "danger": "#d4541b", "goal": "#008672"}


@dataclass
class Episode:
    name: str
    info: dict
    steps: np.ndarray
    picks: list[FramePick]
    labels: list[str]
    vectors: np.ndarray
    references: np.ndarray
    scores: np.ndarray
    file: tuple[Path, int]

    metric: str
    colors: list[str]
    paths: list[Window]

    @property
    def metric_label(self) -> str:
        return charts.metric_label(self.metric)

    def title(self, i: int) -> str:
        pick = self.picks[i]
        return f"{self.labels[i].capitalize()} {self.labels[:i+1].count(self.labels[i])} · {pick.title} ({pick.step})"

    def color(self, i: int) -> str:
        return self.colors[i]


def load_episode(
    data: DashboardData,
    title: str,
    description: str,
    *,
    path_radius: int = 0,
    full_episode: bool = False,
) -> Episode | None:
    st.html(STYLE)
    ui.workspace_heading(data, title, description)
    directory = Path(data.study.observations_file).parent
    dataset = str(data.manifests.get("scenarios", {}).get("dataset_id", ""))
    selection = read_selection(
        directory / "selection.yaml",
        dataset_id=dataset,
        frames_per_case=data.dashboard.selection.frames_per_case,
    )
    if dataset and selection.dataset_id and selection.dataset_id != dataset:
        st.warning("The saved picks belong to a different scenario dataset.")
        return None
    files = {
        p.stem: (p, p.stat().st_mtime_ns) for p in sorted((directory / "recordings").glob("*.npz"))
    }
    episodes = {name: _metadata(*file) for name, file in files.items()}
    episodes = {n: e for n, e in episodes.items() if e["has_stack"] and len(e["rewards"]) > 1}
    items = [(case, p) for case in data.study.labels for p in selection.picks(case)]
    valid = [
        (case, p)
        for case, p in items
        if p.episode in episodes and p.step < len(episodes[p.episode]["rewards"])
    ]
    if len(valid) < len(items):
        st.warning("Some saved steps are unavailable and have been omitted.")
    if not valid:
        st.info("Save picks from recorded episodes in Frame selection to start exploring.")
        ui.page_link("scenario_explorer", "Open frame selection")
        return None
    labels, picks = map(list, zip(*valid, strict=False))
    runs = _eligible_runs(data)
    if not runs or data.layers.empty:
        st.info("A compatible checkpoint and layer metadata are required.")
        return None
    run = runs[st.selectbox("Run", list(runs))] if len(runs) > 1 else next(iter(runs.values()))
    rows = select_rows(data.layers, run_id=run.run_id)
    entries = {(r["capability"], r["layer"]): r for _, r in rows.iterrows()}
    models = [c for c in run.selected if any(k[0] == c for k in entries)]
    if not models:
        st.info("No checkpoint has recorded layers for this run.")
        return None
    a, b, c, metric_col = st.columns([2, 1, 1.3, 1.6])
    names = list(episodes)
    name = a.selectbox(
        "Recorded episode",
        names,
        index=names.index(picks[0].episode),
        key=f"recorded_episode_{dataset}",
        format_func=lambda n: _episode_label(n, episodes[n]),
    )
    defaults = data.dashboard.default_filters
    model = b.selectbox(
        "Checkpoint",
        models,
        index=models.index(defaults.checkpoint) if defaults.checkpoint in models else 0,
    )
    layers = [layer for cap, layer in entries if cap == model]
    layer = c.selectbox(
        "Latent layer",
        layers,
        index=layers.index(defaults.layer) if defaults.layer in layers else 0,
    )
    metrics = comparison_metrics(data)
    metric = metric_col.selectbox(
        "Metric",
        metrics,
        format_func=charts.metric_label,
        index=metrics.index(defaults.primary_metric) if defaults.primary_metric in metrics else 0,
    )
    st.caption(f"{charts.metric_label(metric)} | {charts.metric_direction(metric)}")
    info = episodes[name]
    last = len(info["rewards"]) - 1
    lo, hi = 0, last
    if not full_episode:
        lo, hi = st.slider(
            "Episode steps (inclusive)", 0, last, (0, last), key=f"episode_span_{name}"
        )
    steps = np.arange(lo, hi + 1)
    entry = entries[model, layer]
    path = run.selected[model].path
    if not path.is_file():
        st.error("The selected checkpoint is unavailable.")
        return None
    stat = path.stat()
    params = (
        path,
        (stat.st_mtime_ns, stat.st_size),
        str(entry["checkpoint_sha256"]),
        run.algorithm,
        str(entry["source_layer"]),
        str(entry["pooling"]),
    )
    with st.spinner("Extracting episode and pick representations…"):
        mid = last // 2
        windows = recorded_windows(*params, ((*files[name], (mid,)),), last - mid)
        vectors = windows[name, mid].activations
        other = _recordings(directory, [p for p in picks if p.episode != name])
        refs = recorded_windows(*params, other, path_radius) if other else {}
        paths = []
        for pick in picks:
            if pick.episode == name:
                start = max(0, pick.step - path_radius)
                paths.append(
                    Window(start - pick.step, vectors[start : pick.step + path_radius + 1])
                )
            else:
                paths.append(refs[pick.location])
        references = np.stack([w.activations[-w.first_offset] for w in paths])
    scale = comparison_scale(data, run.run_id, model, layer, metric)
    scores = similarities(vectors[steps], references, metric, scale)
    if np.isnan(scores).any():
        st.caption("Gaps indicate undefined scores for zero or constant vectors.")
    return Episode(
        name,
        info,
        steps,
        picks,
        labels,
        vectors,
        references,
        scores,
        files[name],
        metric,
        [charts.pick_color(label, selection.picks(label).index(pick)) for label, pick in valid],
        paths,
    )


def timeline(ep: Episode, heights: list[float]) -> go.Figure:
    fig = make_subplots(
        rows=len(heights), cols=1, shared_xaxes=True, row_heights=heights, vertical_spacing=0.045
    )
    events = _events(ep.info)
    for label, color, symbol in [
        ("Reward", "#008672", "triangle-up"),
        ("Life lost", "#bd3457", "x"),
    ]:
        x = [i for i, e in events.items() if label in e and ep.steps[0] <= i <= ep.steps[-1]]
        fig.add_trace(
            go.Scatter(
                x=x,
                y=[label] * len(x),
                name=label,
                mode="markers",
                marker=dict(color=color, size=10, symbol=symbol),
                showlegend=False,
                hovertemplate="%{y} · step %{x}<extra></extra>",
            ),
            row=1,
            col=1,
        )
    fig.update_yaxes(
        type="category",
        categoryorder="array",
        categoryarray=["Life lost", "Reward"],
        range=[-0.5, 1.5],
        row=1,
        col=1,
    )
    fig.update_xaxes(
        range=[ep.steps[0] - 0.5, ep.steps[-1] + 0.5],
        showspikes=True,
        spikemode="across",
        spikesnap="cursor",
    )
    fig.update_xaxes(title="Agent step", row=len(heights), col=1)
    fig.update_layout(
        height=570,
        hovermode="x unified",
        legend=dict(orientation="h", y=1.04, yanchor="bottom"),
        margin=dict(t=20, b=20, l=10, r=10),
    )
    return fig


def group_scores(ep: Episode, indices: list[int]) -> dict[str, np.ndarray]:
    return {
        label: set_mean(ep.scores[:, [i for i in indices if ep.labels[i] == label]])
        for label in dict.fromkeys(ep.labels[i] for i in indices)
    }


def step_control(ep: Episode) -> int:
    key = f"inspect_{ep.name}"
    if key in st.session_state and not ep.steps[0] <= st.session_state[key] <= ep.steps[-1]:
        st.session_state[key] = int(ep.steps[0])
    step = (
        st.slider("Inspect step", int(ep.steps[0]), int(ep.steps[-1]), key=key)
        if len(ep.steps) > 1
        else int(ep.steps[0])
    )
    return step


def inspect_step(
    ep: Episode,
    indices: list[int],
    fig: go.Figure,
    means: dict[str, np.ndarray] | None = None,
    *,
    step: int | None = None,
) -> int:
    chart = st.empty()
    if step is None:
        step = step_control(ep)
    fig.add_vline(x=step, line_width=1, line_dash="dash", line_color="#8394a6")
    chart.plotly_chart(ui.themed_plot(fig), width="stretch", theme=None)
    image, table = st.columns([1, 3])
    image.image(_track(*ep.file, "rgb")[step], width=150)
    table.write(
        f"Step {step} · Reward {ep.info['rewards'][step]:g} · Lives {ep.info['lives'][step]}"
    )
    if means:
        table.dataframe(
            [
                {"Set": label.capitalize(), ep.metric_label: float(values[step - ep.steps[0]])}
                for label, values in means.items()
            ],
            hide_index=True,
            width="stretch",
        )
        return step
    table.dataframe(
        [
            {
                "Pick": ep.title(i),
                "Recording": ep.picks[i].episode,
                "Reference step": ep.picks[i].step,
                ep.metric_label: float(ep.scores[step - ep.steps[0], i]),
            }
            for i in indices
        ],
        hide_index=True,
        width="stretch",
    )
    return step

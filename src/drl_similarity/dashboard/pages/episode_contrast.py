"""Compare an episode against baseline and danger reference frames."""

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from drl_similarity.dashboard import components as ui
from drl_similarity.dashboard.charts import DISTANCE_METRICS
from drl_similarity.dashboard.data import DashboardData
from drl_similarity.dashboard.episode_view import (
    COLORS,
    group_scores,
    inspect_step,
    load_episode,
    timeline,
)


def render(data: DashboardData) -> None:
    with st.container(key="frame_workspace"):
        ep = load_episode(
            data,
            "Episode similarity",
            "Each checked pick stays fixed. Its line compares that embedding with every step of the selected recording.",
        )
        if ep is None:
            return
        fig = timeline(ep, [0.14, 0.43, 0.43])
        values = {}
        selected = []
        labels = list(dict.fromkeys(ep.labels))
        references = st.container()
        with st.container(border=True):
            st.markdown("**Display options**")
            highlight, toggle, only = st.columns([3, 2, 2], vertical_alignment="center")
            with toggle:
                show_means = ui.set_means_control()
        for col, label in zip(references.columns(len(labels)), labels, strict=True):
            indices = [i for i, case in enumerate(ep.labels) if case == label]
            panel = col.container(border=True, key=f"contrast_{label}_list")
            panel.markdown(f"**{label.capitalize()} references**")
            group = []
            for i in indices:
                pick = ep.picks[i]
                if panel.checkbox(
                    pick.title,
                    value=True,
                    key=f"contrast_{label}_pick_{pick.episode}_{pick.step}",
                    help=f"{pick.episode} · Step {pick.step}",
                ):
                    group.append(i)
            if not group:
                continue
            selected.extend(group)
            if show_means:
                values.update(group_scores(ep, group))
                continue
            best = np.fmin if ep.metric in DISTANCE_METRICS else np.fmax
            values[label] = best.reduce(ep.scores[:, group], axis=1)
            for i in group:
                fig.add_trace(
                    go.Scatter(
                        x=ep.steps,
                        y=ep.scores[:, i],
                        name=ep.title(i),
                        mode="lines+markers",
                        line=dict(color=ep.color(i), width=0.8),
                        marker=dict(color=ep.color(i), size=1.5, line=dict(width=0)),
                    ),
                    row=2,
                    col=1,
                )
        if not selected:
            st.info("Check at least one reference pick to see its similarity across the episode.")
            return
        if show_means:
            for label, scores in values.items():
                fig.add_trace(
                    go.Scatter(
                        x=ep.steps,
                        y=scores,
                        name=f"{label.capitalize()} mean",
                        mode="lines+markers",
                        line=dict(color=COLORS.get(label, "#7851a9"), width=0.8),
                        marker=dict(size=1.5, line=dict(width=0)),
                    ),
                    row=2,
                    col=1,
                )
        focus = highlight.selectbox(
            "Highlighted set" if show_means else "Highlighted pick",
            [t.name for t in fig.data if t.mode == "lines+markers"],
            index=None, placeholder="All lines",
        )
        isolate = only.checkbox("Only show highlighted line", disabled=focus is None)
        ui.emphasize_line(fig, focus, isolate, timeline=True)
        fig.update_yaxes(title=ep.metric_label, row=2, col=1)
        with st.expander("Episode timeline", expanded=True):
            if not {"baseline", "danger"}.issubset(values):
                st.caption("The difference requires a comparison pick in both baseline and danger.")
                fig.update_yaxes(visible=False, row=3, col=1)
                fig.update_yaxes(domain=[0.08, 0.8], row=2, col=1)
            else:
                gap = values["danger"] - values["baseline"]
                if ep.metric in DISTANCE_METRICS:
                    gap = -gap
                for label, clip in [("danger", np.maximum), ("baseline", np.minimum)]:
                    fig.add_trace(
                        go.Scatter(
                            x=ep.steps,
                            y=clip(gap, 0),
                            mode="lines",
                            fill="tozeroy",
                            line=dict(color=COLORS[label], width=0),
                            showlegend=False,
                            hoverinfo="skip",
                        ),
                        row=3,
                        col=1,
                    )
                fig.add_trace(
                    go.Scatter(
                        x=ep.steps,
                        y=gap,
                        name="Danger advantage",
                        mode="lines" if len(gap) > 1 else "markers",
                        line=dict(color="#717982", width=1),
                    ),
                    row=3,
                    col=1,
                )
                fig.update_yaxes(title="Difference", zeroline=True, zerolinewidth=2, row=3, col=1)
                st.caption(
                    "Above zero favors danger (orange). Below zero favors baseline (blue). "
                    + (
                        "The difference compares set means."
                        if show_means
                        else "The difference compares the best available score in each set."
                    )
                )
            step = inspect_step(ep, selected, fig, values if show_means else None)
        with st.expander("Embedding magnitude", expanded=True):
            st.caption("Episode L2 length at each step. Dashed lines show fixed reference lengths.")
            lengths = np.linalg.norm(ep.vectors[ep.steps].astype(float), axis=1)
            refs = np.linalg.norm(ep.references.astype(float), axis=1)
            chart = go.Figure(go.Scatter(x=ep.steps, y=lengths, name="Episode", mode="lines"))
            for i in selected:
                label = ep.labels[i]
                ids = [j for j in selected if ep.labels[j] == label] if show_means else [i]
                if i != ids[0]:
                    continue
                value = float(refs[ids].mean())
                chart.add_scatter(
                    x=ep.steps,
                    y=np.full(len(ep.steps), value),
                    name=f"{label.capitalize()} mean" if show_means else ep.title(i),
                    mode="lines",
                    line=dict(color=ep.color(i), dash="dash", width=1),
                )
            chart.add_vline(x=step, line_width=1, line_color="#8394a6")
            chart.update_layout(
                xaxis_title="Episode step", yaxis_title="L2 length", legend_orientation="h",
                hovermode="x unified", height=340,
            )
            st.plotly_chart(ui.themed_plot(chart), width="stretch", theme=None)

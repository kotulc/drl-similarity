"""Explore cluster membership and individual pick trajectories."""

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from drl_similarity.dashboard import components as ui
from drl_similarity.dashboard.data import DashboardData
from drl_similarity.dashboard.episode import advantage, cluster_episode, episode_pca
from drl_similarity.dashboard.episode_view import (
    COLORS,
    Episode,
    group_scores,
    inspect_step,
    load_episode,
    timeline,
)


PATH_RADIUS = 50


def _trajectory(ep: Episode, labels, focus, names, colors, means, step: int) -> None:
    st.subheader("Latent trajectories")
    mode = st.segmented_control(
        "Path",
        ["Pick paths", "Episode path"],
        default="Pick paths",
        selection_mode="single",
        required=True,
    )
    plot_area = st.container()
    if mode == "Pick paths":
        radius_col, offset_col, history_col = st.columns([2, 2, 1.4])
        radius = radius_col.slider("Steps either side of each pick", 1, PATH_RADIUS, 10)
        offset = offset_col.slider("Inspect offset", -radius, radius, 0)
    else:
        radius = offset = 0
        history_col = st
    history = history_col.number_input(
        "Trajectory history",
        min_value=0,
        max_value=len(ep.steps) - 1,
        value=min(10, len(ep.steps) - 1),
        step=1,
        help="Number of preceding steps to highlight. Set to zero to hide the trail.",
    )
    xy, center, basis, shares = episode_pca(ep.vectors)
    if not shares.any():
        plot_area.info("This layer has no variation across the recorded episode.")
        return
    fig = go.Figure()
    n_clusters = int(labels.max())
    plot_area.markdown(
        "**Highlighted trajectory**" if mode == "Pick paths" else "**Highlighted reference**"
    )
    plot_area.text(names[focus])
    plot_area.caption(
        f"Episode step {step} / Cluster C{labels[step]} / PC1 {xy[step,0]:.3f} / PC2 {xy[step,1]:.3f}"
    )
    fig.add_scatter(
        x=xy[:, 0],
        y=xy[:, 1],
        mode="markers",
        name="Full episode",
        showlegend=False,
        marker=dict(
            size=5,
            opacity=0.16,
            color=labels,
            colorscale="Viridis",
            cmin=1,
            cmax=max(2, n_clusters),
            showscale=True,
            colorbar=dict(
                title="Cluster",
                tickvals=list(range(1, n_clusters + 1)),
                ticktext=[f"C{i}" for i in range(1, n_clusters + 1)],
                thickness=12,
                len=0.65,
            ),
        ),
        customdata=np.column_stack([np.arange(len(labels)), labels]),
        hovertemplate="Step %{customdata[0]} / Cluster %{customdata[1]}<extra></extra>",
    )
    projected = [(w.activations - center) @ basis.T for w in ep.paths]
    groups = (
        [[i for i, case in enumerate(ep.labels) if case == label] for label in means]
        if means
        else [[i] for i in range(len(ep.picks))]
    )
    paths = []
    for group in groups:
        offsets = np.arange(-PATH_RADIUS, PATH_RADIUS + 1)
        points = np.full((len(group), len(offsets), 2), np.nan)
        for row, i in enumerate(group):
            start = PATH_RADIUS + ep.paths[i].first_offset
            points[row, start : start + len(projected[i])] = projected[i]
        valid = np.isfinite(points[:, :, 0]).any(axis=0)
        paths.append((offsets[valid], np.nanmean(points[:, valid], axis=0)))
    if mode == "Pick paths":
        plot_area.caption(
            "The diamond marks the highlighted pick. Dots mark other picks. Move Inspect offset away from zero to show matching steps as rings."
        )
    else:
        plot_area.caption(
            "The magenta circle follows the episode. The labeled diamond and colored dots stay fixed."
        )
    outline = "#fafafa" if st.context.theme.type == "dark" else "#172d43"
    for i in [j for j in range(len(paths)) if j != focus] + [focus]:
        offsets, points = paths[i]
        mask = np.abs(offsets) <= radius
        t = offsets[mask]
        coords = points[mask]
        selected = i == focus
        title = names[i]
        hover = "Offset %{customdata[0]:+d}"
        if not means:
            hover += " / Step %{customdata[1]}"
        fig.add_scatter(
            x=coords[:, 0],
            y=coords[:, 1],
            name=title,
            legendrank=1 if selected else 1000,
            legendgroup=str(i),
            mode="lines+markers",
            opacity=1 if selected else 0.45,
            line=dict(color=colors[i], width=4 if selected else 1.5),
            marker=dict(
                color=colors[i],
                size=np.where(t == 0, 0 if selected else 9, 0),
                line=dict(width=0),
            ),
            customdata=np.column_stack([t, t + (0 if means else ep.picks[i].step)]),
            hovertemplate=hover + "<br>PC1 %{x:.3f} / PC2 %{y:.3f}<extra>%{fullData.name}</extra>",
        )
        if mode == "Pick paths" and offset != 0 and offset in t:
            point = coords[t == offset][0]
            fig.add_scatter(
                x=[point[0]],
                y=[point[1]],
                mode="markers",
                showlegend=False,
                legendgroup=str(i),
                hoverinfo="skip",
                marker=dict(
                    symbol="circle-open",
                    size=13 if selected else 9,
                    color=colors[i],
                    line=dict(width=3 if selected else 2),
                ),
            )
    if mode == "Episode path":
        visible = xy[ep.steps]
        fig.add_scatter(
            x=visible[:, 0],
            y=visible[:, 1],
            mode="lines",
            name="Episode path",
            line=dict(color=outline, width=1.5),
            opacity=0.32,
            customdata=np.column_stack([ep.steps, labels[ep.steps]]),
            hovertemplate="Step %{customdata[0]} / Cluster %{customdata[1]}<extra></extra>",
        )
    if history and step:
        trail = np.arange(max(int(ep.steps[0]), step - history), step + 1)
        fig.add_scatter(
            x=xy[trail, 0],
            y=xy[trail, 1],
            mode="lines",
            name="Recent steps",
            line=dict(color=outline, width=2.5),
            marker=dict(color=outline, size=4),
            customdata=np.column_stack([trail, labels[trail]]),
            hovertemplate="Step %{customdata[0]} / C%{customdata[1]}<extra></extra>",
        )
    # Draw the reference above the trail and keep its label tied to its legend entry.
    offsets, points = paths[focus]
    x, y = points[np.searchsorted(offsets, 0)]
    short_name = names[focus] if means else ep.title(focus).split(" · ", 1)[0]
    fig.add_scatter(
        x=[x],
        y=[y],
        mode="markers+text",
        marker=dict(
            symbol="diamond", size=16, color=colors[focus], line=dict(color=outline, width=2)
        ),
        text=[f"<b>{short_name}</b>"],
        textposition="bottom center" if y > 0 else "top center",
        textfont=dict(size=14, color=outline),
        legendgroup=str(focus),
        showlegend=False,
        hoverinfo="skip",
    )
    fig.add_scatter(
        x=[xy[step, 0]],
        y=[xy[step, 1]],
        mode="markers",
        name="Episode cursor",
        marker=dict(
            symbol="circle",
            size=18,
            color="#ff1493",
            line=dict(color=outline, width=3),
        ),
        hovertemplate=f"Episode step {step} / C{labels[step]}<extra></extra>",
    )
    bounds = np.vstack([xy, *projected])
    pad = max(np.ptp(bounds, axis=0)) * 0.08
    for axis, k in [(fig.update_xaxes, 0), (fig.update_yaxes, 1)]:
        axis(
            title=f"PC{k+1} ({shares[k]:.1%} variance)",
            range=[bounds[:, k].min() - pad, bounds[:, k].max() + pad],
            constrain="domain",
        )
    fig.update_yaxes(scaleanchor="x", scaleratio=1)
    fig.update_layout(
        height=550,
        margin=dict(l=10, r=10, t=10, b=10),
        legend=dict(orientation="h", y=-0.16),
        hovermode="closest",
    )
    plot_area.plotly_chart(ui.themed_plot(fig), theme=None, width="stretch", key="latent_paths")
    st.caption(
        "Faint dots show all episode steps, colored by cluster. PCA uses the full episode's layer activations. Distances in two dimensions are approximate. Click a legend entry to hide a path or double-click to isolate it."
    )
    if means:
        st.caption(
            "Set paths show the average position of available picks at each offset. The timeline above averages metric scores."
        )


def render(data: DashboardData) -> None:
    with st.container(key="frame_workspace"):
        ep = load_episode(
            data,
            "Episode clusters",
            "Follow a reference through PC1 and PC2 alongside the other saved picks.",
            path_radius=PATH_RADIUS,
        )
        if ep is None:
            return
        indices = list(range(len(ep.picks)))
        if len(indices) < 2:
            st.info("Save at least two picks in Frame selection to compare them.")
            return
        with st.container(border=True):
            st.markdown("**Display options**")
            a, toggle, only, b = st.columns([3, 2, 2, 1], vertical_alignment="center")
            with toggle:
                means = group_scores(ep, indices) if ui.set_means_control() else {}
            isolate = only.checkbox("Only show highlighted line", help="The lead still compares all selected scores.")
        if means:
            names = [f"{label.capitalize()} mean" for label in means]
            colors = [COLORS.get(label, "#7851a9") for label in means]
            scores = np.column_stack(list(means.values()))
            indices = list(range(len(names)))
            focus = a.selectbox("Highlighted set", indices, format_func=names.__getitem__)
        else:
            colors = [ep.color(i) for i in indices]
            scores = ep.scores
            focus = a.selectbox("Highlighted pick", indices, format_func=ep.title)
        count = b.selectbox(
            "Clusters",
            list(range(2, min(10, len(ep.vectors)) + 1)),
            index=min(2, len(ep.vectors) - 2),
        )
        st.caption(
            "Your selection controls the solid line in the timeline, the bold path in Pick paths "
            "and the labeled diamond in Episode path. The magenta circle tracks Episode step."
        )
        labels, assigned = cluster_episode(ep.vectors, ep.references, count)
        if not means:
            names = [f"{ep.title(i)} / C{assigned[i]}" for i in indices]
        timeline_area = st.expander("Episode timeline", expanded=True)
        step = st.slider(
            "Episode step",
            0,
            len(ep.steps) - 1,
            key=f"trajectory_step_{ep.name}",
            help="Moves the magenta circle, game frame and timeline cursor together.",
        )
        _trajectory(ep, labels, focus, names, colors, means, step)
        with timeline_area:
            active = labels[ep.steps]
            fig = timeline(ep, [0.14, 0.14, 0.46, 0.26])
            fig.add_trace(
                go.Heatmap(
                    x=ep.steps,
                    y=["Cluster"],
                    z=[active],
                    colorscale="Viridis",
                    showscale=False,
                    zmin=1,
                    zmax=max(2, int(labels.max())),
                    hovertemplate="Cluster %{z}<extra></extra>",
                ),
                row=2,
                col=1,
            )
            others = [i for i in indices if i != focus]
            for i in [*others, focus]:
                fig.add_trace(
                    go.Scatter(
                        x=ep.steps,
                        y=scores[:, i],
                        name=names[i],
                        mode="lines+markers",
                        marker=dict(
                            color=colors[i], size=2 if i == focus else 1.5, line=dict(width=0)
                        ),
                        opacity=1 if i == focus else 0.65,
                        line=dict(
                            color=colors[i],
                            width=1.1 if i == focus else 0.8,
                            dash="solid" if i == focus else "dot",
                        ),
                    ),
                    row=3,
                    col=1,
                )
            if others:
                if isolate:
                    fig.update_traces(
                        visible=False,
                        selector=lambda trace: trace.name != names[focus],
                        row=3,
                        col=1,
                    )
            if not others:
                st.caption("A second set is needed to calculate a lead.")
                inspect_step(ep, indices, fig, means, step=step)
                return
            gap = advantage(scores[:, focus], scores[:, others], ep.metric)
            fig.add_trace(
                go.Scatter(
                    x=ep.steps,
                    y=gap,
                    name="Lead over closest other set" if means else "Lead over closest other pick",
                    fill="tozeroy",
                    mode="lines" if len(gap) > 1 else "markers",
                    line=dict(color=colors[focus], width=1.5),
                ),
                row=4,
                col=1,
            )
            fig.update_yaxes(title=ep.metric_label, row=3, col=1)
            fig.update_yaxes(title="Lead", row=4, col=1)
            st.caption(
                f"K-means found {labels.max()} clusters across the full episode using the selected layer’s activations with their original magnitudes. Changing the metric only changes the scores and lead."
                + (
                    ""
                    if means
                    else f" C numbers mark each pick’s nearest center. The highlighted pick shares a cluster with {np.mean(active==assigned[focus]):.0%} of visible steps."
                )
            )
            st.caption(
                "Line color identifies the set. A positive lead means the highlighted line beats all other scores, including hidden lines."
            )
            inspect_step(ep, [focus, *others], fig, means, step=step)

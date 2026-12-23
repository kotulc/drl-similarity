"""Choose recorded observations for study comparisons, grouped by scenario case."""

from __future__ import annotations

import base64
from html import escape
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import streamlit as st
from PIL import Image

from drl_similarity.dashboard import charts
from drl_similarity.dashboard import components as ui
from drl_similarity.dashboard.data import DashboardData, stack_strip
from drl_similarity.scenarios.selection import (
    FramePick,
    FrameSelection,
    read_selection,
    write_selection,
)


CASE = "explorer_case"
EPISODE = "explorer_episode"
STEP = "explorer_step"
SAVED = "explorer_saved"
DRAFT = "explorer_selection"
VIEW = "explorer_view"
COMPARISON = "explorer_comparison"
STYLE = Path(__file__).with_name("frame_selection.css")


@st.cache_resource(max_entries=8, show_spinner=False)
def _track(path: Path, stamp: int, field: str) -> np.ndarray:
    """Share immutable tracks across reruns and invalidate regenerated recordings."""
    with np.load(path, allow_pickle=False) as archive:
        track = archive[field]
    track.flags.writeable = False
    return track


@st.cache_data(show_spinner=False)
def _metadata(path: Path, stamp: int) -> dict:
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files if key not in {"rgb", "obs"}} | {
            "has_stack": "obs" in archive.files
        }


def _image(array: np.ndarray, alt: str) -> str:
    buffer = BytesIO()
    Image.fromarray(array).save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f'<img src="data:image/png;base64,{encoded}" alt="{escape(alt, quote=True)}">'


def _init(path: Path, dataset: str, limit: int) -> None:
    source = (str(path.resolve()), dataset, limit)
    if st.session_state.get("explorer_source") != source:
        saved = read_selection(path, dataset_id=dataset, frames_per_case=limit)
        st.session_state[SAVED] = saved.model_copy(update={"frames_per_case": limit})
        st.session_state[DRAFT] = st.session_state[SAVED]
        st.session_state["explorer_source"] = source
        for key in (CASE, EPISODE, STEP, VIEW, COMPARISON, "explorer_save_error"):
            st.session_state.pop(key, None)


def _toggle(case: str, pick: FramePick) -> None:
    selection = st.session_state[DRAFT]
    st.session_state[DRAFT] = selection.toggle(case, pick)


def _rename(case: str, pick: FramePick, key: str) -> None:
    selection: FrameSelection = st.session_state[DRAFT]
    st.session_state[DRAFT] = selection.rename(case, pick, st.session_state[key])


def _save(path: Path, labels: tuple[str, ...]) -> None:
    draft: FrameSelection = st.session_state[DRAFT]
    saved: FrameSelection = st.session_state[SAVED]
    changes = {
        label: draft.picks(label) for label in labels if draft.picks(label) != saved.picks(label)
    }
    try:
        current = read_selection(
            path, dataset_id=draft.dataset_id, frames_per_case=draft.frames_per_case
        )
        updated = write_selection(path, draft.model_copy(update={"cases": current.cases | changes}))
    except OSError as exc:
        st.session_state["explorer_save_error"] = str(exc)
    else:
        pending = {
            label: picks
            for label, picks in draft.cases.items()
            if label not in changes and picks != saved.picks(label)
        }
        st.session_state[SAVED] = updated
        st.session_state[DRAFT] = updated.model_copy(update={"cases": updated.cases | pending})
        st.session_state.pop("explorer_save_error", None)


def _go(episode: str, step: int) -> None:
    st.session_state.update({EPISODE: episode, STEP: step})


def _jump_event(key: str) -> None:
    step = st.session_state[key]
    if step is not None:
        st.session_state[STEP] = step
    st.session_state[key] = None


def _episode_label(name: str, info: dict) -> str:
    if "checkpoint" in info:
        return f"{info['checkpoint']} · ε {float(info['epsilon']):g} · seed {int(info['seed'])}"
    return name


def _events(info: dict) -> dict[int, str]:
    rewards = info["rewards"]
    lost = np.diff(info["lives"], prepend=info["lives"][0]) < 0
    return {
        int(i): " + ".join(
            label for label, hit in (("Reward", rewards[i] > 0), ("Life lost", lost[i])) if hit
        )
        for i in np.flatnonzero((rewards > 0) | lost)
    }


def _marker(key: str) -> None:
    points = st.session_state[key].selection.points
    if points:
        st.session_state[STEP] = int(points[0]["x"])


def _available(pick: FramePick, episodes: dict) -> bool:
    return pick.episode in episodes and pick.step < len(episodes[pick.episode]["rewards"])


def _inspector(
    data: DashboardData,
    files: dict[str, tuple[Path, int]],
    episodes: dict[str, dict[str, Any]],
    case: str,
    selection: FrameSelection,
    labels: tuple[str, ...],
) -> None:
    source, view = st.columns([3, 2], vertical_alignment="bottom")
    with source:
        name = st.selectbox(
            "Recording",
            list(episodes),
            key=EPISODE,
            format_func=lambda n: _episode_label(n, episodes[n]),
            on_change=st.session_state.update,
            args=({STEP: 0},),
        )
    info = episodes[name]
    modes = ["Game frame", "Model stack"] if info["has_stack"] else ["Game frame"]
    with view:
        mode = st.segmented_control(
            "Preview",
            modes,
            default=modes[0],
            required=True,
            key=VIEW,
            help="Game frame shows the color image. Model stack shows the preprocessed frames the agent received at this step. Either view picks the same step.",
        )
    path, stamp = files[name]
    image = _track(path, stamp, "rgb")
    last = len(image) - 1
    step = min(max(st.session_state.get(STEP, 0), 0), last)
    st.session_state[STEP] = step
    events = _events(info)
    stack = mode == "Model stack"
    preview = stack_strip(_track(path, stamp, "obs")[step]) if stack else image[step]
    caption = "Oldest → newest" if stack else f"{preview.shape[1]} × {preview.shape[0]} px"
    event = escape(events.get(step, ""))
    st.html(f"""
        <figure class="viewer {'stack' if stack else ''}">
          <figcaption><span>Step <b>{step:04d}</b> / {last:04d}</span><span>{event}</span></figcaption>
          {_image(preview, f'{mode} at step {step}')}
          <footer><span>{caption}</span><span>Return {info['rewards'].sum():g}</span></footer>
        </figure>""")
    if last:
        st.slider("Episode step", 0, last, key=STEP, label_visibility="collapsed")
    with st.container(horizontal=True, vertical_alignment="center", key="transport"):
        jump = data.dashboard.selection.jump_steps
        for key, delta in (
            ("back_jump", -jump),
            ("back_one", -1),
            ("fwd_one", 1),
            ("fwd_jump", jump),
        ):
            dest = max(0, min(last, step + delta))
            st.button(
                f"{delta:+d}",
                key=key,
                help=f"Move {delta:+} steps",
                disabled=dest == step,
                on_click=_go,
                args=(name, dest),
            )
        event_key = f"event_{name}"
        st.selectbox(
            "Jump to event",
            list(events),
            index=None,
            placeholder="Jump to event",
            key=event_key,
            format_func=lambda i: f"{events[i]} · {i}",
            disabled=not events,
            label_visibility="collapsed",
            on_change=_jump_event,
            args=(event_key,),
            width=170,
        )
    pick = FramePick(episode=name, step=step)
    chosen = any(existing.location == pick.location for existing in selection.picks(case))
    reason = None
    if not chosen:
        if len(selection.picks(case)) >= selection.frames_per_case:
            reason = f"{case.capitalize()} is full. Remove a pick to make room."
        else:
            digest = ui.frame_digest(image[step])
            for label in labels:
                if any(
                    _available(p, episodes)
                    and ui.frame_digest(_track(*files[p.episode], "rgb")[p.step]) == digest
                    for p in selection.picks(label)
                ):
                    reason = f"An identical game frame is already in {label}."
                    break
    st.button(
        f"{'Remove from' if chosen else 'Add to'} {case}",
        key="explorer_add",
        icon=":material/remove:" if chosen else ":material/add:",
        type="secondary" if chosen else "primary",
        disabled=bool(reason),
        width="stretch",
        on_click=_toggle,
        args=(case, pick),
    )
    if reason:
        st.caption(reason)
    with st.expander("Episode timeline", on_change="rerun") as timeline:
        if timeline.open:
            picks = {
                label: [p.step for p in selection.picks(label) if p.episode == name]
                for label in labels
            }
            chart = charts.episode_events(
                info["rewards"],
                info["lives"],
                picks,
                step,
                ui.chart_options(data),
                pick_colors={
                    label: [
                        charts.pick_color(label, i)
                        for i, p in enumerate(selection.picks(label))
                        if p.episode == name
                    ]
                    for label in labels
                },
            )
            key = f"timeline_{name}"
            st.plotly_chart(
                chart,
                key=key,
                on_select=lambda: _marker(key),
                selection_mode="points",
                config={"displayModeBar": False},
                width="stretch",
            )


def _collection(
    labels: tuple[str, ...],
    case: str,
    selection: FrameSelection,
    episodes: dict[str, dict[str, Any]],
    files: dict[str, tuple[Path, int]],
    path: Path,
    comparison_picker: st.delta_generator.DeltaGenerator,
) -> None:
    limit = selection.frames_per_case
    total = sum(len(selection.picks(label)) for label in labels)
    comparison_picker.html(
        f'<div class="section-title"><h2>Comparison set</h2><span>{total} / {len(labels) * limit} picks</span></div>'
    )
    for index, label in enumerate(labels):
        count = len(selection.picks(label))
        selected = label == case
        with st.container(
            horizontal=True,
            vertical_alignment="center",
            key=f"case_row_{'active' if selected else 'idle'}_{index}",
        ):
            st.button(
                f"{label} · {count}/{limit}",
                width="stretch",
                key=f"activate_{label}",
                icon=":material/check_circle:" if count >= limit else ":material/layers:",
                help=f"Select {label}",
                on_click=st.session_state.update,
                args=({CASE: label},),
            )
            # A contact strip keeps the other cases visible while editing the active one.
            cells = []
            for pick in selection.picks(label):
                thumb = ""
                if _available(pick, episodes):
                    thumb = _image(
                        _track(*files[pick.episode], "rgb")[pick.step], f"Step {pick.step}"
                    )
                cells.append(f"<i>{thumb}</i>")
            cells.extend("<i></i>" for _ in range(max(0, limit - count)))
            st.html(f'<div class="case-strip">{"".join(cells)}</div>', width="content")
    picks = selection.picks(case)
    st.html(f'<div class="pick-heading"><h3>{escape(case)} picks</h3></div>')
    if not picks:
        st.html(
            '<div class="empty-picks"><strong>No picks yet</strong><span>Find a step in the recording and add it to this case.</span></div>'
        )
    for i, pick in enumerate(picks):
        available = _available(pick, episodes)
        with st.container(horizontal=True, vertical_alignment="center", key=f"picked_{i}"):
            if available:
                st.html(
                    f'<div class="thumb">{_image(_track(*files[pick.episode], "rgb")[pick.step], "")}</div>',
                    width=42,
                )
            with st.container(width="stretch"):
                key = f"pick_label_{case}_{pick.episode}_{pick.step}"
                st.text_input(
                    f"Name for step {pick.step} in {pick.episode}",
                    value=pick.label,
                    placeholder=f"Step {pick.step:04d}",
                    max_chars=80,
                    label_visibility="collapsed",
                    key=key,
                    on_change=_rename,
                    args=(case, pick, key),
                )
                detail = (
                    _episode_label(pick.episode, episodes[pick.episode])
                    if available
                    else f"Unavailable · {pick.episode}"
                )
                st.caption(f"{detail} · step {pick.step}" if pick.label else detail)
            st.button(
                " ",
                icon=":material/my_location:",
                key=f"review_{i}",
                type="tertiary",
                help=f"Jump to step {pick.step}",
                disabled=not available,
                on_click=_go,
                args=(pick.episode, pick.step),
            )
            st.button(
                " ",
                icon=":material/close:",
                key=f"remove_{i}",
                type="tertiary",
                help=f"Remove step {pick.step} from {case}",
                on_click=_toggle,
                args=(case, pick),
            )
    saved = st.session_state[SAVED]
    dirty = any(selection.picks(label) != saved.picks(label) for label in labels)
    with st.container(
        key="save_row",
        horizontal=True,
        vertical_alignment="center",
        horizontal_alignment="distribute",
    ):
        st.caption(
            "Unsaved changes" if dirty else "Saved" if saved.updated_at or total else "No changes"
        )
        st.button(
            "Save set",
            icon=":material/save:",
            key="explorer_save",
            disabled=not dirty,
            on_click=_save,
            args=(path, labels),
        )
    if error := st.session_state.get("explorer_save_error"):
        st.error(f"Could not save the set. {error}")


def render(data: DashboardData) -> None:
    directory = Path(data.study.observations_file).parent
    path = directory / "selection.yaml"
    limit = data.dashboard.selection.frames_per_case
    _init(path, str(data.manifests.get("scenarios", {}).get("dataset_id", "")), limit)
    files = {
        p.stem: (p, p.stat().st_mtime_ns) for p in sorted((directory / "recordings").glob("*.npz"))
    }
    episodes = {name: _metadata(*file) for name, file in files.items()}
    episodes = dict(
        sorted(
            ((n, e) for n, e in episodes.items() if len(e["rewards"])),
            key=lambda item: item[1]["rewards"].sum(),
        )
    )
    st.html(STYLE)
    with st.container(key="frame_workspace"):
        ui.workspace_heading(
            data, "Frame selection", "Choose representative steps for each comparison case."
        )
        if not episodes:
            st.info("Record episodes to start selecting frames.")
            st.code(
                f'drl-sim record-episodes --config "{data.study.config_path}"', language="shell"
            )
            return
        player, collection = st.columns([1.7, 1], gap="large")
        labels = data.study.labels
        pairs = ui.comparison_pairs(data)
        with collection, st.container(key="collection"):
            heading = st.empty()
            if len(pairs) > 1:
                labels = st.selectbox(
                    "Comparison",
                    pairs,
                    key=COMPARISON,
                    format_func=lambda pair: " vs. ".join(label.capitalize() for label in pair),
                )
            elif pairs:
                labels = pairs[0]
            if st.session_state.get(CASE) not in labels:
                st.session_state[CASE] = labels[0]
            case = st.session_state[CASE]
            selection: FrameSelection = st.session_state[DRAFT]
            _collection(labels, case, selection, episodes, files, path, heading)
        with player, st.container(key="inspector"):
            _inspector(data, files, episodes, case, selection, labels)

"""Freeze the demo's saved picks and computed comparisons for MndSite."""

import json
from contextlib import contextmanager, nullcontext
from html import escape
from itertools import combinations
from pathlib import Path
from unittest.mock import patch

import numpy as np
from markdown_it import MarkdownIt
from PIL import Image

from drl_similarity.config import load_config
from drl_similarity.dashboard import charts, episode
from drl_similarity.dashboard.comparison import comparison_scale
from drl_similarity.dashboard.data import load_dashboard_data, select_rows, stack_strip
from drl_similarity.dashboard.pages import appendix, introduction
from drl_similarity.dashboard.pages import similarity_comparison as comparison
from drl_similarity.scenarios.selection import read_selection


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "publication/assets/results"
METRICS = ["cosine", "dot_product", "correlation", "spearman", "mean_absolute_difference"]


class StaticGuide:
    """Render the same trusted Appendix text without Streamlit's UI wrappers."""

    def __init__(self):
        self.parts = []
        self.md = MarkdownIt("commonmark", {"html": False}).enable("table")

    def html(self, _):
        pass

    def container(self, **kwargs):
        return nullcontext()

    def markdown(self, text):
        # The static reader has no math renderer.
        if "$$" in text:
            before, _, after = text.split("$$")
            text = (
                before
                + "\n`cosine(x, y) = dot(x, y) / (length(x) * length(y))`\n"
                + after.replace("$i$", "`i`")
            )
        self.parts.append(self.md.render(text))

    def caption(self, text):
        self.parts.append(f"<small>{escape(text)}</small>")

    @contextmanager
    def expander(self, title):
        self.parts.append(f"<details><summary>{escape(title)}</summary>")
        yield
        self.parts.append("</details>")

    def table(self, rows):
        self.parts.append(
            "<table><thead><tr>"
            + "".join(f"<th>{escape(k)}</th>" for k in rows[0])
            + "</tr></thead><tbody>"
        )
        for row in rows:
            self.parts.append(
                "<tr>" + "".join(f"<td>{escape(v)}</td>" for v in row.values()) + "</tr>"
            )
        self.parts.append("</tbody></table>")


def write(name, obj):
    (OUT / name).write_text(
        json.dumps(obj, separators=(",", ":"), allow_nan=False), encoding="utf8"
    )


def export_previews(key, frames):
    """Pack step previews into 10 by 10 sheets for the episode inspector."""
    width, height = 128, 168
    for start in range(0, len(frames), 100):
        sheet = Image.new("RGB", (10 * width, 10 * height))
        for i, frame in enumerate(frames[start : start + 100]):
            preview = Image.fromarray(frame).resize((width, height), Image.Resampling.NEAREST)
            sheet.paste(preview, (i % 10 * width, i // 10 * height))
        sheet.save(OUT / f"frames-{key}-{start // 100}.webp", lossless=True)


def episode_metadata(directory):
    episodes = {}
    for path in sorted((directory / "recordings").glob("*.npz")):
        with np.load(path, allow_pickle=False) as source:
            export_previews(path.stem, source["rgb"])
            episodes[path.stem] = dict(
                rewards=source["rewards"].tolist(), lives=source["lives"].tolist()
            )
    return episodes


def export_episodes(directory, manifest, data, run_id, inputs, name, layer, picks):
    episodes = manifest["episodes"]
    files = []
    for key in episodes:
        path = directory / "recordings" / f"{key}.npz"
        files.append((path, path.stat().st_mtime_ns, (0,)))
    windows = comparison.recorded_windows(
        *inputs[:-1], tuple(files), max(len(e["rewards"]) for e in episodes.values())
    )
    vectors = {key: windows[key, 0].activations for key in episodes}
    refs = np.stack([vectors[p.episode][p.step] for p in picks])
    scales = {m: comparison_scale(data, run_id, name, layer, m) for m in manifest["metrics"]}
    for key, x in vectors.items():
        scores = {}
        for metric, scale in scales.items():
            values = episode.similarities(x, refs, metric, scale).T
            scores[metric] = [
                [round(float(v), 7) if np.isfinite(v) else None for v in row] for row in values
            ]
        xy, center, basis, shares = episode.episode_pca(x)
        paths = []
        for pick in picks:
            start = max(0, pick.step - 50)
            coords = (vectors[pick.episode][start : pick.step + 51] - center) @ basis.T
            paths.append([start - pick.step, coords.round(7).tolist()])
        clusters = {}
        for count in range(2, 11):
            labels, assigned = episode.cluster_episode(x, refs, count)
            clusters[count] = [labels.tolist(), assigned.tolist()]
        write(
            f"episode-{key}-{name}-{layer}.json",
            dict(
                magnitudes=np.linalg.norm(x.astype(float), axis=1).round(7).tolist(),
                referenceLengths=np.linalg.norm(refs.astype(float), axis=1).round(7).tolist(),
                scores=scores,
                xy=xy.round(7).tolist(),
                variance=shares.tolist(),
                paths=paths,
                clusters=clusters,
            ),
        )


def export():
    data = load_dashboard_data(
        load_config(ROOT / "configs/studies/frogger-demo.yaml", expected_kind="study")
    )
    directory = Path(data.study.observations_file).parent
    selection = read_selection(
        directory / "selection.yaml",
        dataset_id="frogger-demo",
        frames_per_case=data.dashboard.selection.frames_per_case,
    )
    groups = ("baseline", "danger")
    for group in groups:
        if len(selection.picks(group)) != 3:
            raise ValueError(f"Save exactly three {group} picks before exporting the study.")
    items = [(group, pick) for group in groups for pick in selection.picks(group)]
    picks = [pick for _, pick in items]
    OUT.mkdir(parents=True, exist_ok=True)
    guide = StaticGuide()
    with patch.object(appendix, "st", guide), patch.object(appendix.ui, "workspace_heading"):
        appendix.render(data)
    (OUT / "guide.html").write_text("".join(guide.parts), encoding="utf8")
    metrics = METRICS.copy()
    if data.study.activations_dir and "normalized_euclidean" in data.study.metrics:
        metrics.append("normalized_euclidean")
    run_id, run = next(iter(comparison._eligible_runs(data).items()))
    models = [
        name
        for name in ("strong", "weak", "medium")
        if name in data.study.capabilities and name in run.selected
    ]
    manifest = dict(
        picks=[],
        episodes=episode_metadata(directory),
        layers={},
        models=models,
        metrics={m: charts.metric_label(m) for m in metrics},
        defaultLayer=data.dashboard.default_filters.layer,
        radius=data.dashboard.selection.neighbor_steps,
        maxRadius=0,
    )
    radius = 0
    for i, (group, pick) in enumerate(items):
        with np.load(
            directory / "recordings" / f"{pick.episode}.npz", allow_pickle=False
        ) as source:
            Image.fromarray(source["rgb"][pick.step]).save(OUT / f"{i}.png")
            Image.fromarray(stack_strip(source["obs"][pick.step])).save(OUT / f"{i}-stack.png")
            radius = max(radius, len(source["rewards"]))
        manifest["picks"].append(
            dict(group=group, title=pick.title, episode=pick.episode, step=pick.step)
        )
    recordings = comparison._recordings(directory, picks)
    for layer in data.study.layers:
        for name in models:
            entry = select_rows(data.layers, run_id=run_id, capability=name, layer=layer).iloc[0]
            path = run.selected[name].path
            inputs = (
                path,
                (path.stat().st_mtime_ns, path.stat().st_size),
                entry.checkpoint_sha256,
                run.algorithm,
                entry.source_layer,
                entry.pooling,
                recordings,
            )
            # CPU kernels may round differently with larger batches. Preserve the
            # dashboard's original batch shape for the default view and its PCA.
            default = comparison.recorded_windows(*inputs, manifest["radius"])
            windows = comparison.recorded_windows(*inputs, radius)
            ordered = [windows[p.location] for p in picks]
            centers = [default[p.location] for p in picks]
            vectors = np.stack([w.activations[-w.first_offset] for w in centers])
            manifest["layers"][layer] = vectors.shape[1]
            result = dict(checkpoint=entry.checkpoint_sha256, vectors=vectors.tolist(), scores={})
            for metric in metrics:
                scale = comparison_scale(data, run_id, name, layer, metric)
                pairs = []
                for a, b in combinations(range(len(picks)), 2):
                    offsets, scores = comparison.aligned_scores(
                        ordered[a], ordered[b], metric, scale
                    )
                    near, exact = comparison.aligned_scores(centers[a], centers[b], metric, scale)
                    scores[near - offsets[0]] = exact
                    pairs.append(
                        [
                            a,
                            b,
                            int(offsets[0]),
                            [float(x) if np.isfinite(x) else None for x in scores],
                        ]
                    )
                manifest["maxRadius"] = max(
                    manifest["maxRadius"],
                    max(max(-start, start + len(values) - 1) for _, _, start, values in pairs),
                )
                order = sorted(range(len(picks)), key=lambda i: picks[i].location)
                xy, variance = comparison._project(vectors[order], metric, scale)
                xy = xy[np.argsort(order)]
                result["scores"][metric] = dict(
                    pairs=pairs, xy=xy.tolist(), variance=variance.tolist()
                )
            write(f"{name}-{layer}.json", result)
            export_episodes(directory, manifest, data, run_id, inputs, name, layer, picks)
            print(name, layer, flush=True)
    write("study.json", manifest)
    premise, tour = introduction.INTRO.split("## Explore the study")
    (OUT / "introduction.html").write_text(
        guide.md.render(premise) + introduction.example(OUT) + guide.md.render("## Explore the study" + tour),
        encoding="utf8",
    )


if __name__ == "__main__":
    export()

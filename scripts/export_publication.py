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
from drl_similarity.dashboard import charts
from drl_similarity.dashboard.data import load_dashboard_data, select_rows, stack_strip
from drl_similarity.dashboard.pages import appendix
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
    items = [(group, pick) for group in ("baseline", "danger") for pick in selection.picks(group)]
    picks = [pick for _, pick in items]
    if [p.location for p in picks] != [
        ("weak-eps0.00-seed4002", 0),
        ("weak-eps0.00-seed4002", 328),
        ("strong-eps0.10-seed4001", 263),
        ("strong-eps0.10-seed4001", 229),
        ("strong-eps0.10-seed4001", 305),
        ("weak-eps0.10-seed4010", 198),
    ]:
        raise ValueError("Review the public snapshot before exporting a different set of picks")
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
                scale = None
                if metric == "normalized_euclidean":
                    rows = select_rows(
                        data.summaries, run_id=run_id, checkpoint=name, layer=layer, metric=metric
                    )
                    scale = comparison.distance_standardizer(
                        data.study.activations_dir,
                        data.study.metrics_manifest_sha256,
                        run_id,
                        name,
                        layer,
                        train_only=not rows.preprocessing.str.contains(
                            "fit_on_all_clips", na=False
                        ).any(),
                    )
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
            print(name, layer, flush=True)
    write("study.json", manifest)


if __name__ == "__main__":
    export()

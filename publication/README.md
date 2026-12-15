# Frogger study publication

The public dashboard is an interactive, read-only MndSite snapshot. Only the six
saved game frames, their stack strips, labels, center vectors, projections, pair
scores and Appendix are exported. The step control uses derived scores at aligned
offsets. Full episodes and model weights stay on the research machine.

## Refresh the snapshot

From the repository root, use the research environment with the demo recordings,
selected checkpoints and curated study artifacts available. The exporter uses
Markdown-it-py for the Appendix and Plotly.js matches the Python Plotly bundle.

```sh
python scripts/export_publication.py
git status --short publication/assets/results
```

The exporter checks the six published locations. Review the labels, selected
locations, Appendix analysis and all exported files before publishing a new set.
Never put recordings or checkpoints in the assets folder. The public copy does
not sync changes made in the local Streamlit dashboard.

## Build and publish

Run `npm ci` in this repository. With a sibling MndSite checkout at the revision
in `.github/workflows/pages.yml` and its dependencies installed, run
`node ../mndsite/scripts/cli.js build --config publication/mndsite.yaml`.
Serve `publication/dist` over HTTP, for example with
`python -m http.server 8620 --bind 127.0.0.1 --directory publication/dist`.

The reusable MndSite workflow sets the GitHub Pages base path automatically.
It runs on pushes to main that change the publication, npm files or workflow,
and can also be started manually. It needs only the frozen files and no Python
runtime. The published URL is https://kotulc.github.io/drl-similarity/.

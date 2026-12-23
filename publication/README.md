# Select picks locally and publish the Frogger study

Use the **local Streamlit dashboard** to edit picks. The [public MndSite
dashboard](https://kotulc.github.io/drl-similarity/) displays a read-only
snapshot. **Save set** changes your local selection. Exporting updates local
files. Pushing those files to `main` updates the public site.

The Introduction is the site landing page. Each tab has a corresponding MDX
file in `publication/pages` so Browse pages and direct links open the same view.
The exporter renders the introduction and appendix and calculates L2 lengths
for each episode step and saved reference.

Run the PowerShell commands below from the repository root.

## 1. Launch the editable dashboard

```powershell
Set-Location "$HOME\Development\drl-similarity"
.\.venv\Scripts\drl-sim.exe dashboard --config configs/studies/frogger-demo.yaml
```

Open the URL printed by Streamlit, usually [http://localhost:8501](http://localhost:8501).
Leave that terminal running. Use another terminal for the export or press Ctrl+C
after saving. With the environment already activated, you can use `drl-sim`
instead of the full executable path.

This assumes the existing research checkout with its Python environment,
demo checkpoints, study artifacts and recordings. A fresh clone only contains
the public snapshot. See the [setup and study walkthrough](../docs/user-guide.md)
for environment setup. If you need the original study, restore its local
`runs/`, `artifacts/` and `data/scenarios/frogger-demo/` directories from backup.
Running `record-episodes` replaces the recording files. You do not need to
record episodes or retrain to change picks.

## 2. Select and check the six public picks

1. In **Frame selection**, choose **Baseline vs. Danger**. Select **Baseline**
   or **Danger** in the comparison set. If the group is full, remove one pick
   with the × button to make room.
2. Choose a **Recording** and move to the desired step. **Game frame** and
   **Model stack** show different views of the same step. Click **Add to**
   for the active group. Edit the inline step label to name the pick.
3. Keep three picks in each group. Click **Save set** and check for **Saved**.
   The dashboard writes `data/scenarios/frogger-demo/selection.yaml`.
   This file is local and ignored by Git.
4. In **Similarity comparison**, check the reference pick, Strong and Weak
   rankings, and the offset 0 means. The current publication includes baseline
   and danger only. Changing the displayed metric or layer does not restrict
   the export.

## 3. Refresh the analysis and export

The Appendix's short and full analyses are written by hand. Review the names,
rankings, numbers and interpretation in
[`_demo_results()`](../src/drl_similarity/dashboard/pages/appendix.py)
against your new picks. Update that text before exporting if it describes
the new set, or label the original analysis clearly as historical.

```powershell
.\.venv\Scripts\python.exe scripts/export_publication.py
if ($LASTEXITCODE -ne 0) { throw "Export failed. Fix the error and rerun before publishing." }
git status --short publication/assets/results
Get-Content publication/assets/results/study.json -Raw | ConvertFrom-Json |
    Select-Object -ExpandProperty picks | Format-Table
```

The [exporter](../scripts/export_publication.py) reads the saved selection
and calculates all supported layers and metrics for the demo checkpoints.
It overwrites the snapshot in `publication/assets/results/`. If it fails,
rerun it successfully before staging anything to avoid mixing snapshots.

**Public files** include the six selected frames and their stack strips,
pick labels, episode IDs, step numbers, center vectors, projections, pair
scores at aligned offsets, and the Appendix. Episode similarity includes
each saved pick compared with every step and optional set means. Episode
clusters includes PCA paths and K-means assignments from layer activations.
The snapshot also includes rewards, lives and a frame preview for every step.
Each WebP sheet holds up to 100 previews in row order. Check the labels and images
before publishing. Keep full recordings, model weights and local selection
files out of the publication folder.

## 4. Preview the static site locally (optional)

GitHub builds the site for you. To check the public layout beforehand, use
Node.js 22 and a MndSite checkout at the revision in the
[Pages workflow](../.github/workflows/pages.yml). These commands create a
separate checkout in the temporary folder and leave your working MndSite
repository alone.

```powershell
$revision = (Select-String -Path .github/workflows/pages.yml -Pattern 'pages.yml@([0-9a-f]{40})').Matches[0].Groups[1].Value
$builder = Join-Path $env:TEMP "mndsite-$revision"
if (!(Test-Path $builder)) {
    git clone https://github.com/kotulc/mndsite.git $builder
    git -C $builder checkout --detach $revision
}
npm.cmd ci --omit=dev --prefix $builder
npm.cmd ci
Remove-Item Env:BASE_PATH -ErrorAction SilentlyContinue
node "$builder/scripts/cli.js" build --config publication/mndsite.yaml
if ($LASTEXITCODE -ne 0) { throw "MndSite build failed" }
.\.venv\Scripts\python.exe -m http.server 8622 --bind 127.0.0.1 --directory publication/dist
```

Open [http://127.0.0.1:8622/](http://127.0.0.1:8622/). Check the six picks,
switch between PCs and heatmaps, and compare a score with Streamlit.
Press Ctrl+C to stop the preview. After further pick changes, repeat the
export and build. The generated `dist/` folder stays out of Git.

## 5. Publish and verify

Review the staged files carefully. The repository and the website are public.

```powershell
git status -sb
git add -- publication/assets/results
# If you edited the Appendix source, include that change too.
# git add -- src/drl_similarity/dashboard/pages/appendix.py
git diff --cached --name-only
git diff --cached -- publication/assets/results/study.json
```

If the staged changes match the intended publication and you are on `main`,
run the following commands. On a feature branch, merge the commit into
`main` through a pull request instead.

```powershell
git commit -m "Refresh Frogger picks and comparison results"
git push origin main
```

1. Open [Publish Frogger study in GitHub Actions](https://github.com/kotulc/drl-similarity/actions/workflows/pages.yml).
   Check that both build and deploy succeed for your commit.
2. Open the [public study](https://kotulc.github.io/drl-similarity/), refresh
   the page and check a changed label, its image, one score and the Appendix.
3. If a deployment fails, inspect the failed step. **Run workflow** on
   `main` redeploys the committed snapshot. It cannot see your local picks
   or run the Python exporter.

GitHub Pages is already configured to use GitHub Actions. The workflow runs
on pushes to `main` that change `publication/`, the Pages workflow or root
npm manifests. Changes to Python or the ignored selection alone do not
trigger a refresh.

"""Reading guide for the frame selection and similarity workspaces."""

from pathlib import Path

import streamlit as st

from drl_similarity.dashboard import components as ui
from drl_similarity.dashboard.data import DashboardData


LAYER_GUIDE = {
    "conv1": "First convolutional layer. Responds to local image patterns.",
    "conv2": "Combines features from the first layer over a wider area.",
    "conv3": "Combines those patterns over a larger part of the scene.",
    "conv_flat": "Places each channel and spatial position in a single ordered vector.",
    "policy_features": "The learned representation passed to the decision head.",
    "q_values": "One estimated discounted future return per action. These are not probabilities.",
}


def _layers(data: DashboardData) -> None:
    st.markdown("""
An **activation** is a number a layer produces for an input. The **embedding** is the
ordered vector of these numbers used for comparison. **512D** means 512 elements per stack.
Global average pooling averages each channel over its spatial positions, leaving one number
per channel. Flattening keeps the individual positions.
""")
    if data.layers.empty:
        return
    rows = []
    for layer in data.study.layers:
        entries = data.layers[data.layers["layer"] == layer]
        if entries.empty:
            continue
        sizes = sorted(set(entries["feature_dim"].dropna()))
        rows.append(
            {
                "Layer": layer,
                "Size": " / ".join(f"{int(n):,}D" for n in sizes),
                "Pooling": ", ".join(sorted(set(entries["pooling"].str.replace("_", " ")))),
                "What it captures": LAYER_GUIDE.get(layer, "Study-specific representation."),
            }
        )
    if rows:
        st.table(rows)
        st.caption(
            "Sizes include all runs and checkpoints in this study. The comparison dropdown shows the sizes for your selection."
        )


def _frogger_analysis() -> None:
    st.markdown("""
### Short analysis

With **Start reward 0** as the reference, Strong ranked **Start Reward 3** first
by cosine similarity. **Start in traffic** moved from last by cosine to first by
dot product. Its vector was 40% longer than Start Reward 3’s, enough to outweigh
its weaker alignment with the reference.
""")
    st.caption(
        "Frogger demo · Saved snapshot · policy_features (512D) · Offset 0 · "
        "These results stay fixed when you edit picks or change controls."
    )
    with st.expander("Full analysis · Why the rankings changed"):
        st.markdown("""
**Strong · checkpoint_70000**

Each row compares one saved stack with the same reference. The rows are ordered
by cosine similarity. Length is the Euclidean norm of the candidate vector.

| Pick | Cosine | Length | Dot product | Dot rank |
| --- | ---: | ---: | ---: | ---: |
| Start Reward 3 | 0.9125 | 8.19 | 36.48 | 3 |
| Early traffic | 0.8941 | 8.19 | 35.73 | 5 |
| Start New Position | 0.8858 | 8.59 | 37.15 | 2 |
| Middle of traffic | 0.8765 | 8.50 | 36.35 | 4 |
| Start in traffic | 0.8630 | 11.47 | 48.29 | 1 |

**Why the order flips** · Dot product multiplies cosine by both vector lengths.
The reference length stays fixed at 4.88. For Start in traffic, 4.88 × 11.47 × 0.863
gives about 48.3. For Start Reward 3, 4.88 × 8.19 × 0.9125 gives about 36.5.
Scaling every vector to unit length would make the dot products equal the cosines.

**Weak · checkpoint_10000**

The same five candidates had cosine scores between 0.9908 and 0.9951.
Start in traffic narrowly led by cosine (0.9951), while Start New Position
ranked last by cosine (0.9908) and first by dot product (8.61). It had the
longest candidate vector in Weak’s representation (3.38).

**What this tells us** · Use cosine to ask which picks share a direction.
Use dot product when activation magnitude should also influence the ranking.
These five comparisons share one reference. They cannot establish that danger
generally produces larger activations or that either checkpoint plays better.

**Snapshot inputs** · Start reward 0 and Start Reward 3 came from
`weak-eps0.00-seed4002` at steps 0 and 328. Start New Position, Middle of traffic
and Start in traffic came from `strong-eps0.10-seed4001` at steps 263, 305 and 229.
Early traffic came from `weak-eps0.10-seed4010` at step 198. Both checkpoints
processed these same six stacks.
""")


def render(data: DashboardData) -> None:
    st.html(Path(__file__).with_name("frame_selection.css"))
    with st.container(key="frame_workspace"):
        ui.workspace_heading(
            data, "Appendix", "How to read the scores, plots and model inputs in this study."
        )
        if data.manifests.get("scenarios", {}).get("dataset_id") == "frogger-demo":
            with st.container(key="study_snapshot"):
                _frogger_analysis()
        with st.container(key="reading_guide"):
            st.markdown("""
### Similarity metrics

Each score compares two stacks at the same layer **within one checkpoint**.
Strong and Weak process the same saved inputs independently.

| Metric | Score guide | What the score measures |
| --- | --- | --- |
| **Cosine similarity** | +1 | Direction of the vectors. Multiplying a vector by a positive number leaves the score unchanged. Zero means perpendicular and −1 means opposite. |
| **Dot product** | Higher ranks first | Multiply corresponding elements and sum the products. This equals cosine similarity times both vector lengths for nonzero vectors. Scores can be negative or exceed 1. Compare within a layer and checkpoint because activation scales vary. |
| **Pearson correlation** | +1 | Whether the same elements rise above or fall below each vector’s own mean. This is cosine similarity after subtracting those means. It ranges from −1 to +1. |
| **Spearman correlation** | +1 | Whether the features keep the same ordering. Rank elements within each vector, give tied values their average rank, then compute Pearson correlation on the ranks. −1 means reversed order. Constant vectors have no defined correlation. |
| **Mean absolute difference** | 0 | Average of the absolute differences between corresponding elements, in raw layer units. Increases and decreases both count. There is no fixed upper limit. Compare magnitudes within the same layer and checkpoint. |
| **Normalized Euclidean distance** | 0 | Typical difference in standardized units. The dashboard standardizes each element using the study’s curated activations, then takes the root mean square of the differences. There is no fixed upper limit. |

**Dot product versus cosine** · A reference [1, 2] scores 5 against itself and 10
against [2, 4]. Both cosine scores are 1. A higher dot product can reflect stronger
activations even when direction stays the same.

**Ordering versus magnitude** · For vectors [1, 2, 3] and [1, 2, 9], Spearman is +1
because the order stays the same. Mean absolute difference is 2 because one of three
elements changed by 6. The heatmap instead shows signed differences from a group mean,
so opposing changes across picks can cancel there.

**Reading a result** · If cosine similarity averages 0.92 within baseline and 0.71
between baseline and danger, baseline picks are more alike by 0.21 on this metric.
Check the within-danger score too. A high score across all three columns can mean
the layer represents both groups similarly.
""")
            with st.expander("Group means, pair counts and step offsets"):
                st.markdown("""
**At offset 0**, the dashboard scores the saved stacks. At +1 it advances both
recordings one agent step. At −1 it moves both back one step. The ± control sets
the plotted range. Each row averages scores at just that offset.

With three baseline picks and three danger picks, a complete row contains these comparisons.

| Column | Pairs | How they are counted |
| --- | ---: | --- |
| Within baseline | 3 | Each distinct baseline pair once |
| Between groups | 9 | Each baseline pick against all three danger picks |
| Within danger | 3 | Each distinct danger pair once |

**Per-pick lines** keep one pick as the reference. Each point averages its scores
against the indicated group, excluding itself. For a baseline reference in this
example, that means two baseline comparisons and three danger comparisons.

**Missing steps** reduce the count. A baseline pick at step 0 has no −1, so only
one within-baseline pair and six between-group pairs remain at −1 if all other
steps exist. Missing stacks and undefined scores also drop out. Cosine is undefined
for a zero vector and correlation for a constant vector. A blank is not a score of zero.
""")
            with st.expander("Pick embeddings, principal components and heatmaps"):
                st.markdown("""
**Reference pick** selects one saved stack at offset 0. Changing ± steps only
affects the time comparisons. The embedding plots always use the saved steps.

**PCs** are the two directions capturing the most variation among the displayed
vectors after metric preprocessing. Principal component analysis (PCA) finds these
directions separately for each model. If PC 1 shows 70% and PC 2 shows 20%, the map
retains 90% of that variation. The dark dot marks your pick. Numbers rank matches
using the full vectors, so trust the ranking when dots overlap or distances look misleading.

**Heatmaps** use raw layer values. For each element, subtract the reference value
from the average of the other picks in that group. If their values are 0.4 and 0.8
and the reference is 0.5, the cell shows +0.1 in orange. Blue means lower and the
midpoint color means equal. Positive and negative differences can cancel.

**Finding an element** · Add row start to column offset. Row 32, column 4 is
element 36, counting from zero. The grid wraps a vector for display. Its positions
do not correspond to game pixels. Hover for the exact values.

**Comparing models** · A shared color scale lets you compare difference magnitudes.
Separate scales reveal subtler changes. The same element number can represent different
features in different checkpoints, and each PCA map has its own axes.
""")
            with st.expander("Latent layers, pooling and vector sizes"):
                _layers(data)
            with st.expander("Recordings, game frames and model stacks"):
                st.markdown("""
**Episode and step** · An episode starts at reset. Step 0 is the first decision.
The game frame shows the color view before the action. The model stack shows the
preprocessed input from oldest to newest, which gives the agent motion context.
Either view selects the same episode and step.

**Recording name** · The checkpoint identifies the agent that played the episode.
The seed initializes the replay. Epsilon is the chance of choosing a random action
at each step. For example, 0.10 means a 10% chance. Reward belongs to the action
taken at that step. Return is the sum of rewards across the recorded episode.

**Picks and groups** · Save a pick to include it in comparisons. Its label helps you
recognize it. Baseline is the reference condition, danger groups risky situations,
and goal groups goal-related situations. These are study labels assigned during selection.

**Inference** · Recordings store observation stacks. The dashboard runs each selected
checkpoint on those stacks and caches the resulting vectors. Even when Weak played
the episode, Strong processes the same recorded inputs. Similarity describes how
each checkpoint represents the picks. It does not measure playing skill or goal success.
""")

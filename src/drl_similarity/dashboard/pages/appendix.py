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


def _summary(frogger_demo: bool) -> None:
    st.markdown("""
### Summary

The study asks how a Frogger agent represents different gameplay situations.
Each score compares two observation stacks using the same checkpoint and layer.
A high similarity score alone cannot tell you whether the frog is safe or the agent plays well.

- **Frame selection** saves examples of baseline, danger and goal situations.
- **Similarity comparison** shows how each other pick compares with your reference
  as both recordings advance by the same number of steps.
- **Episode similarity** shows a similarity timeline alongside rewards and lost lives.
  Each checked pick stays fixed while the selected episode advances.
- **Episode clusters** shows how the layer's representation moves through PC1
  and PC2. Use the timeline to check the full-vector scores behind the map.
""")
    if frogger_demo:
        st.markdown("""
**Frogger demo finding** · With Start reward 0 as the reference, Strong ranked
Start in traffic last by cosine similarity and first by dot product. Its longer
activation vector explains the change. See the saved results below for the numbers.
""")


def render(data: DashboardData) -> None:
    st.html(Path(__file__).with_name("frame_selection.css"))
    with st.container(key="frame_workspace"):
        ui.workspace_heading(
            data, "Appendix", "How to read the scores, plots and model inputs in this study."
        )
        frogger_demo = data.manifests.get("scenarios", {}).get("dataset_id") == "frogger-demo"
        _summary(frogger_demo)
        with st.container(key="reading_guide"):
            st.markdown("### Recordings and model inputs")
            with st.expander("Episodes, frame stacks and saved picks"):
                st.markdown(r"""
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
            with st.expander("Latent layers, pooling and vector sizes"):
                _layers(data)
            st.markdown("### Similarity scores")
            with st.expander("What does each point compare?"):
                st.markdown(r"""
**Similarity comparison moves both inputs together. Episode similarity moves
through the selected recording while each reference pick stays fixed.**

| Page | First input | Second input |
| --- | --- | --- |
| Similarity comparison | The selected **Reference pick**, shifted by the horizontal offset | The pick named on the line, shifted by the **same offset** in its own recording |
| Episode similarity | The selected recording at the step on the horizontal axis | The pick named on the line at its **original saved step**, even if it came from another recording |

The dashboard feeds both observation stacks through the **same checkpoint**,
reads the **same layer** and applies the configured pooling to produce two
vectors. Strong and Weak each score the pair independently. The checkpoint
that originally played a recording can differ from the one scoring it.
""")
            with st.expander("Individual picks, step offsets and missing scores"):
                st.markdown(r"""
**At offset 0**, the dashboard scores the saved stacks. At +1 both recordings
advance one agent step. At -1 both move back one step. Each row in the score
table identifies a reference pick, a comparison pick and a model.

**Per-pick lines** show one comparison each. The larger marker is the saved step.
With three baseline picks and three danger picks, a baseline reference has two
other baseline lines and three danger lines. Each pick keeps its shade across
charts. Baseline uses blue, danger orange and goal green.

**Missing steps** reduce the count. If the reference is at step 0,
no line has a score at offset -1. If another pick is at step 0, only its
comparison is missing at -1 when all the other recordings have that step. Missing stacks and undefined scores also drop out. Cosine is undefined
for a zero vector and correlation for a constant vector. A blank is not a score of zero.
""")
            with st.expander("The six metrics and how to interpret them"):
                st.markdown(r"""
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
elements changed by 6. Each heatmap shows one pick's signed differences from the
reference, so you can see which elements increased or decreased.

For **cosine similarity**, multiply matching vector elements, add the products
and divide by the two vector lengths.

$$
\operatorname{cosine}(x,y)=\frac{\sum_i x_i y_i}{\sqrt{\sum_i x_i^2}\sqrt{\sum_i y_i^2}}
$$

The index $i$ runs over features within one layer. A high cosine means the
activation vectors point in similar directions. A score of 0.86 does **not**
mean an 86% chance of danger. Rewards and lost lives mark events on the
timeline and do not enter the score.
""")
            with st.expander("Embedding magnitude and the heatmap"):
                st.markdown("""
**Magnitude** is the L2 norm of one embedding. Square every raw element, sum
the squares and take the square root. Compare lengths within a layer and checkpoint.
A longer vector can come from a few large activations or many smaller ones.

Similarity comparison shows lengths at offset zero. Episode similarity shows
the changing length of the episode embedding alongside fixed reference lengths.
With Mean similarity enabled, the displayed set length averages the individual
lengths of the contributing picks. The selected comparison reference stays separate.

**Dot product = length of A x length of B x cosine similarity.**
The heatmap instead subtracts each reference element from the corresponding
pick element. Element offset indicates a column in the wrapped vector, not time.
Doubling a nonzero vector doubles its dot product with a fixed reference,
leaves its direction unchanged and changes every nonzero element.
""")
            with st.expander("Mean similarity and danger advantage"):
                st.markdown(r"""
**Mean similarity** averages the available pair scores after computing the
metric. In Similarity comparison, each set line averages the selected reference's
scores against the other available picks in that set. The reference never
compares with itself. A set with no other valid picks has no line. In Episode similarity, each enabled pick contributes one score to its
set at each step. The dashboard averages scores rather than activation vectors.

**Danger advantage** compares the best score in each set, or the two means
when Mean similarity is on. For similarity metrics it subtracts baseline from
danger. For distances it subtracts danger from baseline because smaller is
closer. Positive values always favor danger. Focusing a line changes only
visibility. Use the pick checkboxes to change which scores count.
""")
            st.markdown("### Charts and trajectories")
            with st.expander("Episode timeline, events and the step inspector"):
                st.markdown(r"""
**Episode similarity** uses the recording you select for the horizontal axis,
events and frame inspector. Every checked pick is a fixed reference. If you
select a 450-step recording and check a pick saved at step 305 in another
recording, all 450 comparisons use the same embedding from step 305.
Only the episode range slider narrows the displayed interval. If a pick belongs
to the selected recording, its line includes the comparison with itself.
Use **Focus line** and **Only show focused line** to follow one reference.

At each step, the lower plot compares the best available score from each set
or the two set means when Mean similarity is on.
Positive values favor danger and negative values favor baseline. For distances,
the smallest score wins. The closest pick can change from step to step.

**Inspect step** moves the dashed cursor. The image precedes the action, while
reward and life loss show its outcome. A reward marker can mean a forward hop.
Similarity to a danger pick alone does not establish a risk of dying.
""")
            with st.expander("Pick embeddings, principal components and heatmaps"):
                st.markdown(r"""
**Reference pick** controls the entire Similarity comparison page. Changing ± steps only
affects the time comparisons. The embedding plots always use the saved steps.

**PCs** are the two directions capturing the most variation among the displayed
vectors after metric preprocessing. Principal component analysis (PCA) finds these
directions separately for each model. If PC 1 shows 70% and PC 2 shows 20%, the map
retains 90% of that variation. The outlined dot marks your pick. Numbers rank matches
using the full vectors, so trust the ranking when dots overlap or distances look misleading.

**Heatmaps** use raw layer values. For each element, subtract the reference value
from the comparison pick. If a pick has value 0.8 and the reference is 0.5,
the cell shows +0.3 in orange. Blue means lower and white means equal.

**Finding an element** · Add row start to column offset. Row 32, column 4 is
element 36, counting from zero. The grid wraps a vector for display. Its positions
do not correspond to game pixels. Hover for the exact values.

**Comparing models** · A shared color scale lets you compare difference magnitudes.
Separate scales reveal subtler changes. The same element number can represent different
features in different checkpoints, and each PCA map has its own axes.
""")
            with st.expander("How clusters are formed and what the lead means"):
                st.markdown(r"""
**What the colors mean** · Each faint dot represents one decision in the selected
episode. Its color matches the cluster key beside the plot and the strip above
the timeline. K-means groups the full pooled activation vectors by Euclidean
distance to cluster centers. For a 512-element layer, all 512 values contribute,
including their magnitudes. The algorithm uses no baseline, danger or goal labels.

**How to interpret a cluster** · The blue, orange and green paths identify your
saved sets. The background colors identify patterns the model's activations
share. For example, if several orange markers fall in C2, inspect the other
steps in C2 to see what they have in common. C2 alone does not imply danger.
Nearby colors on the scale do not imply similar clusters.

Moving the episode cursor preserves the assignments. Each pick
is assigned to the nearest center, even if it comes from another recording.
Cluster numbers follow first appearance and are local to this episode and model.
The lead measures how much the highlighted pick beats the best other pick.
Changing metrics preserves the clusters so you can compare scores over the same events.
""")
            with st.expander("How to read the trajectory plot · Pick paths and Episode path"):
                st.markdown(r"""
Each point shows how the selected layer represents one observation stack.
The line connects consecutive decisions. Follow the markers to read time.
Moving right means a higher PC1 coordinate, and moving up means a higher PC2
coordinate. Neither direction by itself means progress toward home or danger.

**Episode step** moves the magenta circle through the full recording, one decision
at a time. The game frame, cluster number and dashed timeline cursor follow
the same step. The background dots and PCA axes stay fixed.

**Trajectory history** controls how many preceding steps the trail highlights.
At step 125 with a history of 10, it connects steps 115 through 125. Set it
to zero to hide the trail. The full episode stays visible.

| View | What moves? | Which control should I use? |
| --- | --- | --- |
| **Pick paths** | Each saved pick follows its own recording around the moment you saved. The bold path is your highlighted reference. | **Inspect offset** moves every ring by the same number of decisions relative to its pick. |
| **Episode path** | One selected recording moves past fixed reference markers. | **Episode step** moves the magenta circle along the full recording. |

**Pick paths** · Use this view to compare what happened before and after different
moments. Set **Steps either side of each pick** to 10 to see up to 10 decisions
before and after each saved pick. For picks saved at steps 229 and 305, offset 0
marks those two steps. At +2, compare the rings at 231 and 307. Paths stop at
recording boundaries, so a pick at step 0 has no ring at offset -1. The rings
use relative offsets in each pick's own recording. The magenta circle always tracks the
selected episode, which may be a different recording.

**Episode path** · Use this view to follow one sequence of decisions. Move
**Episode step** from the beginning of the recording to the end.
If the magenta circle approaches an orange marker before a life loss, check the frame
and the danger pick's score at that step. The timeline uses the full activation
vectors and can confirm whether the apparent match holds for your chosen metric.

**Marker and color key**

- **Labeled diamond** marks the highlighted reference. Colored dots mark the
  other references. The magenta circle tracks the selected episode step.
- **Rings** appear when Inspect offset moves away from zero. They show the
  corresponding earlier or later step on each available pick path.
- **Blue, orange and green** identify baseline, danger and goal picks. Click a
  legend entry to hide a path or double-click to isolate it.
- **Faint dots** show all steps of the selected episode. Their colors identify
  clusters learned from the full layer vectors. Hover over a dot for its step
  and cluster. A cluster can contain picks from several sets.

**Reading the axes** · PCA finds the two directions that capture the most
variation in the selected episode's pooled layer activations. The percentages
on PC1 and PC2 show how much each direction captures. A long segment means a
large change in those two directions over one decision. Crossing paths can
still differ in dimensions the plot leaves out.

**How paths are computed** · At each step the checkpoint processes the recorded
observation stack. The dashboard takes the selected layer's activation vector,
applies the configured pooling, subtracts the full episode's mean vector and
projects onto PC1 and PC2. Connecting those coordinates in time order produces
the path. K-means uses the original pooled vectors before projection, so dots
of different cluster colors can overlap in two dimensions.

Both views share axes fitted to the full episode. Changing the history length
keeps those axes fixed. The Similarity comparison map fits separate axes to
the saved picks after metric preprocessing, so its coordinates can differ.

**Mean similarity** replaces individual paths with the average position of
the available picks in each set at each offset. In Episode path, the markers
become fixed set averages. The timeline averages scores, so the distance to a
mean diamond can tell a different story from the mean score.
""")
        if frogger_demo:
            _demo_results()


def _demo_results() -> None:
    with st.container(key="study_snapshot"):
        st.markdown("### Frogger demo results")
        st.caption(
            "Frogger demo · Saved snapshot · policy_features (512D) · Offset 0 · "
            "These results stay fixed when you edit picks or change controls."
        )
        with st.expander("Worked example from the saved Frogger demo"):
            st.markdown(r"""
Use Strong, `policy_features` (512 elements) and cosine similarity. Pick A is
**Start reward 0** at step 0 of `weak-eps0.00-seed4002`. Pick B is **Start in
traffic** at step 229 of `strong-eps0.10-seed4001`. Follow B's line in A's
comparison chart. In Episode similarity, select A's recording and check B.

| Point | Similarity comparison | Episode similarity |
| --- | --- | --- |
| Starting point | Offset 0 compares A0 with B229 → **0.8630** | Step 0 compares A0 with B229 → **0.8630** |
| Next point | Offset +1 compares A1 with **B230** → **0.8652** | Step 1 compares A1 with **B229** → **0.8626** |

Here A1 means step 1 in A's recording. The first scores match because both
pages use the same two stacks. Only Similarity comparison advances B. These example values refer to the saved snapshot.
""")
        with st.expander("Why Danger 1 scores highly despite large heatmap differences"):
            st.markdown("""
Use **Baseline 2 (Start Reward 3)** as the reference at offset 0 with
**Strong / policy_features**. Its 512-element embedding has length 8.19.

| Pick | Length | Dot product | Cosine | Mean absolute difference |
| --- | ---: | ---: | ---: | ---: |
| Danger 1 (Start in traffic) | 11.47 | 93.06 | 0.9905 | 0.0883 |
| Danger 2 (Middle of traffic) | 8.50 | 69.13 | 0.9929 | 0.0197 |
| Danger 3 (Early traffic) | 8.19 | 66.72 | 0.9945 | 0.0163 |

Danger 1 has the largest dot product even though its average absolute heatmap
difference is 5.4 times that of Danger 3. Its greater length outweighs the
small difference in direction. The danger mean is **76.30**. The baseline mean
is **53.07**, averaging Baseline 1 (36.48) and Baseline 3 (69.66) with the
reference excluded. Baseline 1 has a particularly short vector (4.88).
These two unusual lengths help explain the gap. This snapshot does not establish
that danger generally increases activation strength.
""")
        with st.expander("Strong and Weak checkpoints · Why the rankings changed"):
            st.markdown(r"""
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

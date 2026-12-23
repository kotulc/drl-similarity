"""Study overview for the editable dashboard and static snapshot."""

import streamlit as st

from drl_similarity.dashboard.data import DashboardData

INTRO = """
## What does a Frogger agent learn to see?

Imagine two frames where the frog is in almost the same place. In one, a car
is approaching. In the other, it has just passed. Does the agent represent
those situations differently? Does that distinction change as training progresses?

We replay the same short stacks of recorded frames through different checkpoints
of a deep reinforcement learning agent. Each layer turns a stack into a list
of numbers called an **embedding**. Holding the input fixed lets us compare how
each checkpoint organizes the same situations. The baseline and danger labels
describe examples we picked by hand. They are not predictions made by the agent.

## Explore the study

1. **Frame selection** shows the saved examples. Look at the whole stack for motion clues. The local dashboard also lets you save new picks.
2. **Similarity comparison** compares a reference with the other picks. Try Baseline 2 on the Strong checkpoint, then switch between dot product and cosine. Check the embedding magnitudes and heatmaps to see why the rankings change.
3. **Episode similarity** follows one recording step by step. Compare each step with fixed picks and look for changes near rewards or lost lives.
4. **Episode clusters** groups steps by their layer activations. Follow the cursor on the two-dimensional PCA plot to see how the representation moves between groups.
5. **Appendix** explains the metrics, plots and calculations with worked examples from the saved study.

A high score can reflect shared scenery, motion or activation strength.
These examples alone cannot tell us whether the agent recognizes danger or which action it will take.
"""


def render(data: DashboardData) -> None:
    st.title("Introduction")
    st.markdown(INTRO)

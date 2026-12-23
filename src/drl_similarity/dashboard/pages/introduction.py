"""Study overview for the editable dashboard and static snapshot."""

from base64 import b64encode
from pathlib import Path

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


def example(directory: Path) -> str:
    """Illustrate the same saved demo as the appendix."""
    cards = []
    for i, label, length, score in [
        (1, "Baseline 2", 8.19, "Reference"),
        (3, "Danger 1", 11.47, "Dot product 93.06"),
        (5, "Danger 3", 8.19, "Dot product 66.72"),
    ]:
        path = directory / f"{i}.png"
        if not path.exists():
            return ""
        image = b64encode(path.read_bytes()).decode()
        color = "#4199df" if i == 1 else "#e98038"
        cards.append(f"""
        <div style="flex:1 1 150px;max-width:280px;text-align:center;border:1px solid #8795a655;
                    border-top:4px solid {color};border-radius:12px;padding:14px">
          <strong>{label}</strong>
          <img src="data:image/png;base64,{image}" alt="Saved Frogger frame for {label}"
            width="128" height="168" style="display:block;margin:12px auto;width:128px;max-width:100%"/>
          <div>Length {length:.2f}</div>
          <div style="background:#8795a633;border-radius:5px;margin:6px auto 12px;max-width:150px">
            <div style="height:8px;width:{length / 12 * 100:.2f}%;border-radius:5px;background:{color}"></div>
          </div>
          <strong>{score}</strong>
        </div>""")
    return f"""
    <h3>Why can two traffic scenes score differently?</h3>
    <p>Each picture shows the last frame of a saved stack. The bars show the lengths
    of their 512-element embeddings at the Strong checkpoint.</p>
    <div style="display:flex;flex-wrap:wrap;justify-content:center;gap:16px;margin:20px 0">
{"".join(cards)}
    </div>
    <p>Compare both orange picks with the blue reference. Danger 1 has the larger
    dot product, but Danger 3 points slightly closer to the reference direction
    (cosine 0.9945 versus 0.9905). The longer vector explains why Danger 1 wins
    on dot product. The Appendix shows the calculation.</p>"""


def render(data: DashboardData) -> None:
    st.title("Introduction")
    premise, tour = INTRO.split("## Explore the study")
    st.markdown(premise)
    illustration = example(Path(__file__).resolve().parents[4] / "publication/assets/results")
    if illustration:
        st.html(illustration)
    st.markdown("## Explore the study" + tour)

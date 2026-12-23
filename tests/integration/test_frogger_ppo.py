"""Replay a known crossing against the real Atari scoring logic."""

from __future__ import annotations

import gymnasium as gym
import pytest

from drl_similarity.config import REPO_ROOT, load_config
from drl_similarity.training.evaluate import evaluate_agent


@pytest.mark.atari
def test_frogger_hops_and_home() -> None:
    ale = pytest.importorskip("ale_py")
    gym.register_envs(ale)
    experiment = load_config(REPO_ROOT / "configs/experiments/frogger-ppo.yaml").value
    study = load_config(
        REPO_ROOT / "configs/studies/frogger-ppo.yaml", allow_missing_scenario_manifest=True
    ).value
    window = study.scenarios.collection.candidate_windows["goal"]
    # Fixed start, four emulator frames per decision. Wait for traffic and logs.
    actions = [0] * 110
    for wait in (42, 0, 28, 16, 0, 0, 0, 21, 47, 2, 9, 0):
        actions.extend([0] * wait + [1, 0, 0, 0])

    class Replay:
        def predict(self, observation, *, deterministic):
            return next(sequence)

    def make_env(seed):
        return gym.make("ALE/Frogger-v5", frameskip=4, repeat_action_probability=0.0)

    evaluation = experiment.evaluation
    suite = evaluation.selection.model_copy(update={"seeds": [1], "episodes_per_seed": 1})
    for steps, score, goals in [(319, 11, 0), (323, 48, 1)]:
        sequence = iter(actions)
        config = evaluation.model_copy(update={"max_agent_steps": steps})
        (row,) = evaluate_agent(Replay(), make_env, suite, config)
        assert row["return"] == score
        assert row["goals"] == goals
    assert 1 <= window.min_reward < 5

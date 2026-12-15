"""Record a diverse set of full episodes for frame selection.

Every configured checkpoint plays ``episodes`` seeds at every epsilon (chance of a
random action per step). The ``keep`` episodes that best spread over return and
length are replayed with frames and stored to
``<scenario data dir>/recordings/<checkpoint>-eps<epsilon>-seed<seed>.npz``
(earlier recordings are replaced):

- ``rgb``   ``(T, H, W, 3)`` colour frames, max of the last two emulator frames
            (the same flicker removal the model's preprocessing applies)
- ``obs``   ``(T, *obs_shape)`` model inputs (frame stacks)
- ``rewards``, ``lives``  per-step outcome of the action taken at that step
- ``checkpoint``, ``epsilon``, ``seed``  how the episode was played
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import Any

import numpy as np

from drl_similarity.agents.registry import get_algorithm_adapter
from drl_similarity.config import ResolvedConfig
from drl_similarity.environments.atari import make_environment
from drl_similarity.errors import ScenarioError
from drl_similarity.logging import get_logger
from drl_similarity.study_io import load_run, require_study, resolve_device, scenario_data_dir


def _screen(env: Any, first: bool) -> np.ndarray:
    """Colour frame the agent saw: max of the frame-skip buffer, or the render at reset."""
    layer = env
    while not hasattr(layer, "_obs_buffer") and hasattr(layer, "env"):
        layer = layer.env
    if first or not hasattr(layer, "_obs_buffer"):
        return np.asarray(env.render())
    return layer._obs_buffer.max(axis=0)


def _play(env: Any, agent: Any, seed: int, epsilon: float, max_steps: int, *, record: bool) -> dict[str, Any]:
    """One reproducible episode: ``reset(seed)`` plus a seeded epsilon-random policy."""
    rng = np.random.default_rng(seed)
    observation, info = env.reset(seed=seed)
    rgb, obs, rewards, lives = [], [], [], []
    for step in range(max_steps):
        if record:
            rgb.append(_screen(env, step == 0))
            obs.append(np.asarray(observation))
        action = int(np.asarray(agent.predict(np.asarray(observation), deterministic=True)).reshape(-1)[0])
        if rng.random() < epsilon:
            action = int(rng.integers(env.action_space.n))
        observation, reward, terminated, truncated, info = env.step(action)
        rewards.append(float(reward))
        lives.append(int(info.get("lives", -1)))
        if terminated or truncated:
            break
    return {"rgb": rgb, "obs": obs, "rewards": rewards, "lives": lives}


def _spread(scores: dict[tuple, tuple[float, int]], keep: int) -> list[tuple]:
    """Farthest-point sample over (return, length) scaled to unit range, starting at the lowest."""
    keys = sorted(scores, key=lambda key: scores[key])
    values = np.asarray([scores[key] for key in keys], dtype=float)
    span = np.maximum(values.max(axis=0) - values.min(axis=0), 1e-9)
    points = (values - values.min(axis=0)) / span
    chosen = [0]
    while len(chosen) < min(keep, len(keys)):
        distance = np.min(np.linalg.norm(points[:, None] - points[chosen][None], axis=2), axis=1)
        chosen.append(int(np.argmax(distance)))
    return sorted((keys[index] for index in chosen), key=lambda key: scores[key])


def record_episodes(resolved: ResolvedConfig) -> Path:
    """Score every combination, then record the most diverse episodes. Returns the recordings dir."""
    study = require_study(resolved, stage="record-episodes")
    cfg = study.scenarios.recording
    if cfg is None:
        raise ScenarioError("scenarios.recording is not configured in the study YAML")
    logger = get_logger("scenarios")

    run = load_run(Path(study.experiments[study.scenarios.collection.experiment_index].run_dir))
    seeds = list(range(cfg.seed_start, cfg.seed_start + cfg.episodes))
    overlap = sorted(set(seeds) & run.evaluation_seeds)
    if overlap:
        raise ScenarioError("Recording seeds must be disjoint from evaluation seeds", context={"overlap": overlap})
    adapter = get_algorithm_adapter(run.algorithm.adapter)
    device = resolve_device(study.extraction.device)
    agents = {
        name: adapter.load(run.selected[name].path, run.algorithm, None, device=device) for name in cfg.checkpoints
    }
    env = make_environment(run.environment, seed=seeds[0], render_mode="rgb_array")
    out_dir = scenario_data_dir(Path(study.scenarios.manifest)) / "recordings"
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        # Pass 1: return and length of every combination
        scores = {}
        for name, epsilon, seed in itertools.product(cfg.checkpoints, cfg.epsilon, seeds):
            rewards = _play(env, agents[name], seed, epsilon, cfg.max_agent_steps, record=False)["rewards"]
            scores[(name, epsilon, seed)] = (sum(rewards), len(rewards))
            logger.info("%s eps=%.2f seed %d: return %.0f, %d steps", name, epsilon, seed, *scores[(name, epsilon, seed)])

        # Pass 2: replay the kept episodes with frames
        for stale in out_dir.glob("*.npz"):
            stale.unlink()
        kept = []
        for name, epsilon, seed in _spread(scores, cfg.keep):
            episode = _play(env, agents[name], seed, epsilon, cfg.max_agent_steps, record=True)
            stem = f"{name}-eps{epsilon:.2f}-seed{seed}"
            np.savez_compressed(
                out_dir / f"{stem}.npz",
                rgb=np.stack(episode["rgb"]), obs=np.stack(episode["obs"]),
                rewards=np.asarray(episode["rewards"]), lives=np.asarray(episode["lives"]),
                checkpoint=np.asarray(name), epsilon=np.asarray(epsilon), seed=np.asarray(seed),
            )  # fmt: skip
            kept.append({"episode": stem, "return": sum(episode["rewards"]), "steps": len(episode["rewards"])})
            logger.info("recorded %s: return %.0f, %d steps", stem, kept[-1]["return"], kept[-1]["steps"])
    finally:
        env.close()

    summary = {
        "played": [{"checkpoint": k[0], "epsilon": k[1], "seed": k[2], "return": v[0], "steps": v[1]}
                   for k, v in scores.items()],
        "kept": kept,
    }  # fmt: skip
    (out_dir / "recordings.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return out_dir

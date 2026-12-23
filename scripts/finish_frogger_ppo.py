"""Select and evaluate the finished PPO run, then collect clips for review."""

from __future__ import annotations

import pandas as pd

from drl_similarity.config import REPO_ROOT, load_config
from drl_similarity.scenarios.collect import collect_scenarios
from drl_similarity.study_io import load_run
from drl_similarity.training.evaluate import run_final_evaluation
from drl_similarity.training.selection import select_checkpoints


def summarize(episodes: pd.DataFrame) -> pd.DataFrame:
    """Count crossings and completed five-home boards within each episode."""
    return (
        episodes.assign(
            reached_home=episodes.goals.ge(1),
            cleared_board=episodes.goals.ge(5),
        )
        .groupby(["suite", "training_step"])
        .agg(
            episodes=("goals", "size"),
            mean_return=("return", "mean"),
            mean_homes=("goals", "mean"),
            max_homes=("goals", "max"),
            home_rate=("reached_home", "mean"),
            board_clear_rate=("cleared_board", "mean"),
        )
    )


def main() -> None:
    experiment = load_config(REPO_ROOT / "configs/experiments/frogger-ppo.yaml")
    study = load_config(
        REPO_ROOT / "configs/studies/frogger-ppo.yaml", allow_missing_scenario_manifest=True
    )
    run_dir = study.value.experiments[0].run_dir
    if not (run_dir / "manifest.json").is_file():
        raise RuntimeError("Training has not completed")
    run = load_run(run_dir, require_selected=False)
    if run.experiment.id != experiment.value.id:
        raise ValueError("Study and experiment disagree")
    report = run_dir / "frogger-results.csv"
    summarize(pd.read_parquet(run_dir / "evaluations.parquet")).to_csv(report)
    print(select_checkpoints(experiment))
    results = summarize(pd.read_parquet(run_final_evaluation(experiment)))
    results.to_csv(report)
    print(results.loc["final"].to_string())
    print(collect_scenarios(study))


if __name__ == "__main__":
    main()

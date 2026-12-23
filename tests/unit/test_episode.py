"""Numerical checks for the episode views."""

import numpy as np

from drl_similarity.dashboard.episode import cluster_episode, similarities


def test_step_by_pick_cosines():
    steps = np.array([[1, 0], [0, 2], [0, 0]])
    picks = np.array([[5, 0], [0, -1], [0, 0]])
    scores = similarities(steps, picks)
    np.testing.assert_allclose(scores[:2, :2], [[1, 0], [0, -1]])
    assert np.isnan(scores[2]).all()
    assert np.isnan(scores[:, 2]).all()


def test_episode_clusters_follow_first_appearance_and_ignore_reference_outliers():
    steps = np.array([[0, 2], [0, 2], [1, 0], [0, 2]])
    picks = np.array([[1, 0], [0, 2], [0, 1000]])
    labels, assigned = cluster_episode(steps, picks, 4)
    np.testing.assert_array_equal(labels, [1, 1, 2, 1])
    np.testing.assert_array_equal(assigned, [2, 1, 1])


def test_clusters_preserve_magnitude_even_for_identical_cosines():
    steps = np.array([[1, 0], [10, 0], [2, 0], [11, 0]], dtype=np.float32)
    picks = np.array([[9, 0], [1, 0]], dtype=np.float32)
    np.testing.assert_allclose(similarities(steps, picks), 1)
    labels, assigned = cluster_episode(steps, picks, 2)
    np.testing.assert_array_equal(labels, [1, 2, 1, 2])
    np.testing.assert_array_equal(assigned, [2, 1])


def test_episode_scores_match_comparison_windows():
    from drl_similarity.dashboard.comparison import Window, aligned_scores
    from drl_similarity.metrics.vector import fit_standardizer

    steps = np.array([[1, 2, 1], [3, 0, 2], [2, 1, 1]], dtype=np.float32)
    picks = steps[:2]
    scale = fit_standardizer(steps)
    for metric in (
        "cosine",
        "correlation",
        "spearman",
        "dot_product",
        "mean_absolute_difference",
        "normalized_euclidean",
    ):
        scores = similarities(steps, picks, metric, scale)
        for i, pick in enumerate(picks):
            _, expected = aligned_scores(
                Window(0, steps), Window(0, np.tile(pick, (3, 1))), metric, scale
            )
            np.testing.assert_allclose(scores[:, i], expected, atol=1e-7)


def test_positive_advantage_always_means_closer():
    from drl_similarity.dashboard.episode import advantage

    focus = np.array([3, 1])
    others = np.array([[2, 1], [3, 2]])
    np.testing.assert_array_equal(advantage(focus, others, "dot_product"), [1, -2])
    for metric in ("normalized_euclidean", "mean_absolute_difference"):
        np.testing.assert_array_equal(advantage(focus, others, metric), [-2, 1])


def test_pick_charts_keep_individual_scores_and_shades():
    from drl_similarity.dashboard.charts import pick_color
    from drl_similarity.dashboard.comparison import Window
    from drl_similarity.dashboard.pages.similarity_comparison import (
        ModelScores,
        _chart,
        _element_differences,
        _pick_scores,
    )
    from drl_similarity.scenarios.selection import FramePick

    picks = [FramePick(episode="test", step=i) for i in range(3)]
    cases = {"baseline": picks[:1], "danger": picks[1:]}
    model = ModelScores(
        {
            pick.location: Window(0, np.array([v]))
            for pick, v in zip(picks, [[1, 0], [0, 1], [1, 0]], strict=True)
        },
        None,
    )
    lines = _pick_scores(picks[0], ("baseline", "danger"), cases, model, "cosine")
    traces = _chart(lines, "cosine", [-1, 1]).data
    assert [t.y[0] for t in traces] == [0, 1]
    assert all(t.mode == "lines+markers" for t in traces)
    assert len({t.line.color for t in traces}) == 2
    for i, t in enumerate(traces):
        assert t.line.color == t.marker.color == pick_color("danger", i)
    maps = _element_differences(cases, picks[0], model)
    np.testing.assert_array_equal(maps["danger", 0][-1], [-1, 1])
    np.testing.assert_array_equal(maps["danger", 1][-1], [0, 0])


def test_set_means_skip_missing_scores_and_exclude_self_pairs():
    from drl_similarity.dashboard.comparison import Window, set_mean
    from drl_similarity.dashboard.pages.similarity_comparison import ModelScores, _set_scores
    from drl_similarity.scenarios.selection import FramePick

    np.testing.assert_allclose(
        set_mean(np.array([[1, 3], [np.nan, 1], [np.nan, np.nan]])), [2, 1, np.nan]
    )
    picks = [FramePick(episode="test", step=i) for i in range(3)]
    cases = {"baseline": picks[:2], "danger": picks[2:]}
    model = ModelScores(
        {
            pick.location: Window(0, np.array([v]))
            for pick, v in zip(picks, [[1, 0], [0, 1], [1, 0]], strict=True)
        },
        None,
    )
    lines = _set_scores(picks[0], cases, model, "cosine")
    assert [line.name for line in lines] == ["Baseline mean", "Danger mean"]
    assert [line.scores[0] for line in lines] == [0, 1]
    changed = _set_scores(picks[2], cases, model, "cosine")
    assert [line.name for line in changed] == ["Baseline mean"]
    assert changed[0].scores[0] == 0.5


def test_episode_pca_uses_a_shared_projection_for_recorded_steps_and_picks():
    from drl_similarity.dashboard.episode import episode_pca

    steps = np.array([[1, 3, 1], [4, 0, 1], [0, 3, 1], [3, 1, 1]])
    xy, center, basis, shares = episode_pca(steps)
    np.testing.assert_allclose((steps[[2, 0]] - center) @ basis.T, xy[[2, 0]])
    np.testing.assert_allclose(shares.sum(), 1)
    np.testing.assert_allclose(basis @ basis.T, np.eye(2), atol=1e-10)
    flat, _, _, shares = episode_pca(np.ones((4, 1)))
    assert flat.shape == (4, 2)
    assert not flat.any() and not shares.any()


def test_fixed_pick_embedding_is_used_for_every_episode_step():
    steps = np.array([[1, 0], [0, 1], [1, 1], [2, 3]], dtype=float)
    picks = np.array([[2, 1], [0, 1]], dtype=float)
    scores = similarities(steps, picks, "dot_product")
    np.testing.assert_array_equal(scores[:, 0], [2, 1, 3, 7])
    np.testing.assert_array_equal(scores[:, 1], [0, 1, 1, 3])
    np.testing.assert_array_equal(
        similarities(steps[1:3], picks[:1], "dot_product"), scores[1:3, :1]
    )

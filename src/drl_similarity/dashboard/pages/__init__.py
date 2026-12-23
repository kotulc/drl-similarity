"""Dashboard pages. Each module exposes ``render(data)`` and never reads files directly."""

PAGE_ORDER: tuple[tuple[str, str], ...] = (
    ("introduction", "Introduction"),
    ("scenario_explorer", "Frame selection"),
    ("similarity_comparison", "Similarity comparison"),
    ("episode_contrast", "Episode similarity"),
    ("episode_clusters", "Episode clusters"),
    ("appendix", "Appendix"),
)

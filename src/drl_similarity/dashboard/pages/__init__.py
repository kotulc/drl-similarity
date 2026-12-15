"""Dashboard pages. Each module exposes ``render(data)`` and never reads files directly."""

PAGE_ORDER: tuple[tuple[str, str], ...] = (
    ("scenario_explorer", "Frame selection"),
    ("similarity_comparison", "Similarity comparison"),
    ("appendix", "Appendix"),
)

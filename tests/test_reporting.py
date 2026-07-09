from __future__ import annotations

from endpoint_spaces.config import make_config
from endpoint_spaces.reporting import generate_one_page_blog_markdown, generate_summary_markdown

PROJECTION_ROWS = [
    {
        "test_family": "j",
        "subspace": "j",
        "subspace_family": "j",
        "mean_projection_energy": 0.7,
        "median_projection_energy": 0.7,
        "standard_error": 0.0,
        "n_examples": 1,
        "random_baseline_ratio": 2.0,
    },
    {
        "test_family": "j",
        "subspace": "random",
        "subspace_family": "random",
        "mean_projection_energy": 0.35,
        "median_projection_energy": 0.35,
        "standard_error": 0.0,
        "n_examples": 1,
        "random_baseline_ratio": 1.0,
    },
]

ADVANTAGE_ROWS = [
    {
        "family": "j",
        "self_projection_energy": 0.7,
        "other_non_random_mean": 0.0,
        "self_space_advantage": 0.7,
    }
]


def test_summary_markdown_is_generated() -> None:
    summary = generate_summary_markdown(
        config=make_config(synthetic_smoke=True),
        projection_rows=PROJECTION_ROWS,
        advantage_rows=ADVANTAGE_ROWS,
    )

    assert "# Endpoint Spaces Summary" in summary
    assert "Projection-Energy Matrix" in summary


def test_blog_contains_cautious_interpretation() -> None:
    blog = generate_one_page_blog_markdown(
        config=make_config(synthetic_smoke=True),
        projection_rows=PROJECTION_ROWS,
        advantage_rows=ADVANTAGE_ROWS,
    )

    assert "endpoint-space null model" in blog
    assert "not evidence for or against consciousness" in blog
    assert "proves consciousness" not in blog.lower()

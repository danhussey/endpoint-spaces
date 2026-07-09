from __future__ import annotations

from pathlib import Path
from typing import Any

from endpoint_spaces.config import ExperimentConfig, RunPaths, to_jsonable
from endpoint_spaces.metrics import MetricRow
from endpoint_spaces.utils import ensure_dir


def matrix_markdown(rows: list[MetricRow]) -> str:
    families = sorted({str(row["test_family"]) for row in rows})
    subspaces = sorted({str(row["subspace"]) for row in rows})
    values = {
        (str(row["test_family"]), str(row["subspace"])): float(row["mean_projection_energy"])
        for row in rows
    }
    lines = ["| test family | " + " | ".join(subspaces) + " |"]
    lines.append("|" + "|".join(["---"] * (len(subspaces) + 1)) + "|")
    for family in families:
        cells = [family]
        cells.extend(f"{values.get((family, subspace), 0.0):.3f}" for subspace in subspaces)
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def advantage_markdown(rows: list[MetricRow]) -> str:
    lines = [
        "| family | self energy | other mean | advantage |",
        "|---|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["family"]),
                    f"{float(row['self_projection_energy']):.3f}",
                    f"{float(row['other_non_random_mean']):.3f}",
                    f"{float(row['self_space_advantage']):.3f}",
                ]
            )
            + " |"
        )
    return "\n".join(lines)


def generate_summary_markdown(
    *,
    config: ExperimentConfig,
    projection_rows: list[MetricRow],
    advantage_rows: list[MetricRow],
) -> str:
    mode = "synthetic smoke" if config.synthetic_smoke else "model-backed"
    return "\n".join(
        [
            f"# Endpoint Spaces Summary: {config.run_id}",
            "",
            f"Mode: {mode}",
            f"Model: `{config.model.model_name}`",
            f"Layer: `{config.model.layer}`",
            f"Rank: `{config.subspace.rank}`",
            f"Seed: `{config.seed}`",
            "",
            "## Projection-Energy Matrix",
            "",
            matrix_markdown(projection_rows),
            "",
            "## Diagonal Self-Space Advantage",
            "",
            advantage_markdown(advantage_rows),
            "",
            "## Interpretation",
            "",
            "This result supports or weakens the endpoint-space null model only under this "
            "configuration. A smoke run is a pipeline check, not model evidence. A "
            "model-backed run should still be read as a small linearized residual-stream "
            "endpoint-direction result.",
            "",
        ]
    )


def generate_one_page_blog_markdown(
    *,
    config: ExperimentConfig,
    projection_rows: list[MetricRow],
    advantage_rows: list[MetricRow],
) -> str:
    return "\n".join(
        [
            "# Every Endpoint Has Its Space",
            "",
            "We tested whether J-space is uniquely workspace-like or whether it is one "
            "instance of a broader phenomenon: endpoint-defined residual-stream subspaces.",
            "",
            "## Method",
            "",
            "For each endpoint family, we collected endpoint-gradient directions at a "
            "fixed residual-stream layer, fit a rank-k subspace, and evaluated held-out "
            "gradients from every family against every candidate space.",
            "",
            "## Main Result Matrix",
            "",
            matrix_markdown(projection_rows),
            "",
            "## Interpretation",
            "",
            "- If J-space generalizes broadly, this strengthens the workspace-like interpretation.",
            "- If each space mainly wins on its own endpoint, this supports the "
            "endpoint-space null model.",
            "- If all spaces overlap strongly, the interesting object may be a common "
            "control manifold.",
            "- If J-space mainly wins on verbal/report-like tasks, the modest "
            "interpretation is best: J-space is a verbalization or scratchpad interface.",
            "",
            "This smoke result is not evidence for or against consciousness. It does not "
            "settle any external paper; it is a cautious pipeline result for linearized "
            "residual-stream endpoint directions.",
            "",
            "## Diagonal Advantage",
            "",
            advantage_markdown(advantage_rows),
            "",
            f"Run: `{config.run_id}`",
            "",
        ]
    )


def write_reports(
    *,
    config: ExperimentConfig,
    paths: RunPaths,
    projection_rows: list[MetricRow],
    advantage_rows: list[MetricRow],
    docs_generated_dir: Path | None = None,
) -> dict[str, Path]:
    summary = generate_summary_markdown(
        config=config,
        projection_rows=projection_rows,
        advantage_rows=advantage_rows,
    )
    blog = generate_one_page_blog_markdown(
        config=config,
        projection_rows=projection_rows,
        advantage_rows=advantage_rows,
    )
    ensure_dir(paths.root)
    paths.summary.write_text(summary, encoding="utf-8")
    paths.one_page_blog.write_text(blog, encoding="utf-8")
    written = {"summary": paths.summary, "one_page_blog": paths.one_page_blog}
    if docs_generated_dir is not None:
        ensure_dir(docs_generated_dir)
        latest = docs_generated_dir / "latest-results.md"
        latest.write_text(summary, encoding="utf-8")
        written["latest_results"] = latest
    return written


def config_markdown(config: ExperimentConfig) -> str:
    jsonable: dict[str, Any] = to_jsonable(config)
    lines = ["```json"]
    import json

    lines.append(json.dumps(jsonable, indent=2, sort_keys=True))
    lines.append("```")
    return "\n".join(lines)

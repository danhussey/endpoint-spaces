from __future__ import annotations

import argparse
import csv
import textwrap
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

INK = "#17212B"
MUTED = "#66717D"
BLUE = "#176B9C"
CORAL = "#D1495B"
TEAL = "#25877F"
GOLD = "#D9A521"
PALE_BLUE = "#DDEBF3"
PALE_GOLD = "#F4E8C1"
PALE_GRAY = "#EEF1F3"
WHITE = "#FFFFFF"


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.titlesize": 13,
            "axes.labelsize": 11,
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.edgecolor": MUTED,
            "xtick.color": MUTED,
            "ytick.color": INK,
            "figure.facecolor": WHITE,
            "axes.facecolor": WHITE,
            "savefig.facecolor": WHITE,
        }
    )


def save_figure(figure: plt.Figure, output_dir: Path, name: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_dir / f"{name}.png", dpi=180, bbox_inches="tight", pad_inches=0.15)
    plt.close(figure)


def arrow(
    axis: plt.Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    color: str,
    width: float = 2.4,
    alpha: float = 1.0,
) -> None:
    axis.annotate(
        "",
        xy=end,
        xytext=start,
        arrowprops={
            "arrowstyle": "-|>",
            "color": color,
            "lw": width,
            "alpha": alpha,
            "mutation_scale": 13,
        },
    )


def prepare_cartoon_axis(axis: plt.Axes, title: str) -> None:
    axis.set_xlim(-1.05, 1.05)
    axis.set_ylim(-1.0, 1.0)
    axis.set_aspect("equal")
    axis.set_xticks([])
    axis.set_yticks([])
    for spine in axis.spines.values():
        spine.set_visible(False)
    axis.set_title(title, loc="left", fontweight="normal", pad=14)


def make_endpoint_gradient_figure(output_dir: Path) -> None:
    figure, axes = plt.subplots(1, 3, figsize=(13.8, 4.5))
    figure.suptitle(
        "How answer-score gradients become a fitted direction",
        x=0.03,
        y=1.03,
        ha="left",
        fontsize=17,
        fontweight="normal",
    )

    axis = axes[0]
    prepare_cartoon_axis(axis, "1   One example: a 2D score map")
    x_grid, y_grid = np.meshgrid(np.linspace(-1, 1, 120), np.linspace(-1, 1, 120))
    score = 0.9 * x_grid + 0.55 * y_grid
    score_cmap = LinearSegmentedColormap.from_list(
        "answer_score",
        [WHITE, PALE_BLUE, "#8CC0D6", BLUE],
    )
    axis.contourf(
        x_grid,
        y_grid,
        score,
        levels=8,
        cmap=score_cmap,
        alpha=0.9,
    )
    axis.contour(x_grid, y_grid, score, levels=8, colors=MUTED, alpha=0.2, linewidths=0.7)
    point = (-0.55, -0.38)
    end = (0.42, 0.21)
    axis.scatter(*point, s=46, color=INK, zorder=4)
    arrow(axis, point, end, color=CORAL, width=3.0)
    axis.text(point[0] - 0.04, point[1] - 0.17, "current hidden state", ha="center")
    axis.text(-0.03, 0.01, "fastest increase", color=INK, rotation=30, ha="center")
    axis.text(-0.9, -0.78, "lower answer score", ha="left", color=INK)
    axis.text(0.43, 0.79, "higher answer score", ha="center", color=WHITE)

    axis = axes[1]
    prepare_cartoon_axis(axis, "2   Eight examples used to fit the line")
    axis.axhline(0, color=PALE_GRAY, lw=1)
    axis.axvline(0, color=PALE_GRAY, lw=1)
    angles = np.deg2rad([8, 12, 14, 17, 20, 23, 27])
    lengths = [0.78, 0.91, 0.72, 0.96, 0.82, 0.9, 0.74]
    for angle, length in zip(angles, lengths, strict=True):
        vector = (length * np.cos(angle), length * np.sin(angle))
        arrow(axis, (0, 0), vector, color=BLUE, width=1.6, alpha=0.7)
    fit_angle = np.deg2rad(17)
    fit_x = np.array([-0.94, 0.94])
    fit_y = np.tan(fit_angle) * fit_x
    axis.plot(fit_x, fit_y, color=CORAL, lw=4, solid_capstyle="round")
    axis.scatter(0, 0, s=30, color=INK, zorder=5)
    axis.text(0.54, 0.32, "red line: best shared direction", color=INK, rotation=17, ha="center")
    axis.text(-0.87, 0.72, "blue arrows: one per example", ha="left")

    axis = axes[2]
    prepare_cartoon_axis(axis, "3   One new example tests the fitted line")
    unit = np.array([np.cos(fit_angle), np.sin(fit_angle)])
    held_out = np.array([0.53, 0.84])
    projection = np.dot(held_out, unit) * unit
    line_x = np.array([-0.92, 0.92])
    axis.plot(line_x, np.tan(fit_angle) * line_x, color=PALE_BLUE, lw=7, solid_capstyle="round")
    arrow(axis, (0, 0), tuple(held_out), color=CORAL, width=3.0)
    arrow(axis, (0, 0), tuple(projection), color=TEAL, width=3.0)
    axis.plot(
        [projection[0], held_out[0]],
        [projection[1], held_out[1]],
        color=MUTED,
        lw=1.5,
        ls=(0, (3, 3)),
    )
    axis.scatter(0, 0, s=30, color=INK, zorder=5)
    axis.text(0.02, 0.86, "red: new example's gradient", ha="center")
    axis.text(0.47, 0.02, "green: part captured\nby the fitted line", color=INK, ha="center")
    axis.text(0.72, 0.57, "not\ncaptured", color=MUTED, ha="center")

    figure.text(
        0.03,
        -0.01,
        "Left: a 2D slice through a hidden state with hundreds of dimensions. "
        "The red arrow is perpendicular to the equal-score bands.",
        color=MUTED,
        fontsize=9,
    )
    figure.tight_layout(w_pad=2.2)
    save_figure(figure, output_dir, "endpoint-gradient-explainer")


def make_control_logic_figure(output_dir: Path) -> None:
    rows = [
        (
            "Could any one-dimensional line capture this much by chance?",
            "Verbal-target line vs random line",
            "No: 19.3% vs about 0.1%",
        ),
        (
            "Do meaningful prompts align more than arbitrary word pairs?",
            "Target-vs-alternative scores, same score type",
            "Yes in GPT-2: 7.6% vs 0.5%",
        ),
        (
            "Does scoring one word differ from scoring it against an alternative?",
            "Target score vs target-minus-alternative",
            "Yes in GPT-2: 19.3% vs 7.6%",
        ),
        (
            "Do other kinds of answer scores form their own spaces?",
            "Verbal targets vs 12 other families",
            "Yes: several are stronger at rank 8",
        ),
        (
            "Does the verbal-target space dominate in another model?",
            "GPT-2 small vs Qwen2.5-0.5B",
            "No: translation is stronger in Qwen",
        ),
    ]
    figure, axis = plt.subplots(figsize=(13.2, 6.5))
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    axis.axis("off")
    axis.set_title(
        "What each comparison asks",
        loc="left",
        fontsize=17,
        fontweight="normal",
        pad=18,
    )

    left_x, middle_x, right_x = 0.025, 0.39, 0.75
    widths = (0.31, 0.29, 0.225)
    axis.text(left_x, 0.91, "QUESTION", color=MUTED, fontsize=9)
    axis.text(middle_x, 0.91, "COMPARISON", color=MUTED, fontsize=9)
    axis.text(right_x, 0.91, "RESULT", color=MUTED, fontsize=9)

    for index, (question, comparison, result) in enumerate(rows):
        y = 0.79 - index * 0.16
        fill = PALE_GRAY if index % 2 == 0 else WHITE
        axis.add_patch(
            FancyBboxPatch(
                (0.012, y - 0.055),
                0.975,
                0.115,
                boxstyle="round,pad=0.008,rounding_size=0.012",
                linewidth=0,
                facecolor=fill,
            )
        )
        axis.text(left_x, y, textwrap.fill(question, 38), va="center")
        axis.annotate(
            "",
            xy=(middle_x - 0.018, y),
            xytext=(left_x + widths[0] + 0.012, y),
            arrowprops={"arrowstyle": "->", "color": MUTED, "lw": 1.3},
        )
        axis.text(middle_x, y, textwrap.fill(comparison, 34), va="center")
        axis.annotate(
            "",
            xy=(right_x - 0.018, y),
            xytext=(middle_x + widths[1] + 0.012, y),
            arrowprops={"arrowstyle": "->", "color": MUTED, "lw": 1.3},
        )
        result_color = TEAL if result.startswith("No") else CORAL
        axis.text(
            right_x,
            y,
            textwrap.fill(result, 25),
            va="center",
            color=result_color,
        )

    figure.tight_layout()
    save_figure(figure, output_dir, "control-logic")


def load_rank_sweep(path: Path) -> dict[tuple[str, int], float]:
    values: dict[tuple[str, int], float] = {}
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            values[(row["family"], int(row["rank"]))] = float(row["self_projection_energy"])
    return values


def make_gpt2_compression_figure(values: dict[tuple[str, int], float], output_dir: Path) -> None:
    families = [
        ("Preselected target word", "j"),
        ("Target vs alternative", "j_margin"),
        ("Arbitrary word pair", "random_word"),
        ("Certainty / correctness choice", "uncertainty"),
    ]
    rank_one = np.array([values[(key, 1)] for _, key in families])
    rank_eight = np.array([values[(key, 8)] for _, key in families])
    added = rank_eight - rank_one
    y = np.arange(len(families))

    figure, axis = plt.subplots(figsize=(11.5, 5.7))
    axis.barh(y, rank_one, color=BLUE, height=0.55, label="captured by direction 1")
    axis.barh(
        y,
        added,
        left=rank_one,
        color=PALE_GOLD,
        edgecolor=GOLD,
        linewidth=0.8,
        height=0.55,
        label="additional capture from directions 2-8",
    )
    for index, (one, eight) in enumerate(zip(rank_one, rank_eight, strict=True)):
        if one < 0.04:
            axis.text(one + 0.008, index, f"{one:.1%}", ha="left", va="center", color=INK)
        else:
            axis.text(one / 2, index, f"{one:.1%}", ha="center", va="center", color=WHITE)
        total_y = index + 0.18 if index == 0 else index
        axis.text(eight + 0.012, total_y, f"{eight:.1%} total", ha="left", va="center", color=INK)

    axis.annotate(
        "Direction 1 contains 82% of what\ndirections 1-8 capture together",
        xy=(rank_one[0], -0.1),
        xytext=(0.39, -0.34),
        ha="left",
        va="center",
        arrowprops={"arrowstyle": "->", "color": CORAL, "lw": 1.5},
        color=INK,
    )
    axis.set_yticks(y, [label for label, _ in families])
    axis.invert_yaxis()
    axis.set_xlim(0, 0.68)
    axis.set_xlabel(
        "Average percentage of each new gradient captured by the space fitted for its family"
    )
    axis.xaxis.set_major_formatter(lambda value, _position: f"{value:.0%}")
    axis.grid(axis="x", color=PALE_GRAY, linewidth=1)
    axis.set_axisbelow(True)
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.tick_params(axis="y", length=0)
    axis.set_title(
        "GPT-2: the verbal-target result is concentrated in one direction",
        loc="left",
        fontsize=17,
        fontweight="normal",
        pad=16,
    )
    axis.legend(loc="lower right", frameon=False, ncols=2, bbox_to_anchor=(1, -0.23))
    figure.tight_layout()
    save_figure(figure, output_dir, "gpt2-compression")


def make_cross_model_figure(
    gpt2: dict[tuple[str, int], float],
    qwen: dict[tuple[str, int], float],
    output_dir: Path,
) -> None:
    rows = [
        ("GPT-2  |  preselected target", gpt2[("j", 1)], gpt2[("j", 8)]),
        ("GPT-2  |  arbitrary word pair", gpt2[("random_word", 1)], gpt2[("random_word", 8)]),
        ("Qwen  |  preselected target", qwen[("j", 1)], qwen[("j", 8)]),
        ("Qwen  |  arbitrary word pair", qwen[("random_word", 1)], qwen[("random_word", 8)]),
        ("Qwen  |  translation choice", qwen[("translation", 1)], qwen[("translation", 8)]),
    ]
    y = np.arange(len(rows))

    figure, axis = plt.subplots(figsize=(11.5, 6.1))
    for index, (_label, rank_one, rank_eight) in enumerate(rows):
        axis.plot([rank_one, rank_eight], [index, index], color=MUTED, lw=2, zorder=1)
        axis.scatter(rank_one, index, s=85, color=BLUE, zorder=3)
        axis.scatter(rank_eight, index, s=85, color=CORAL, zorder=3)
        axis.text(rank_one, index - 0.19, f"{rank_one:.1%}", ha="center", va="bottom", fontsize=9)
        rank_eight_y = index - 0.19 if index == len(rows) - 1 else index + 0.19
        rank_eight_va = "bottom" if index == len(rows) - 1 else "top"
        axis.text(
            rank_eight,
            rank_eight_y,
            f"{rank_eight:.1%}",
            ha="center",
            va=rank_eight_va,
            fontsize=9,
        )
        share = rank_one / rank_eight
        axis.text(0.95, index, f"{share:.0%}", ha="center", va="center")

    axis.axvline(0.87, color=PALE_GRAY, linewidth=1)
    axis.text(0.95, -0.72, "SHARE ALREADY IN\nDIRECTION 1", ha="center", color=MUTED, fontsize=9)
    axis.set_yticks(y, [label for label, _one, _eight in rows])
    axis.invert_yaxis()
    axis.set_ylim(len(rows) - 0.5, -0.8)
    axis.set_xlim(0, 1.03)
    axis.set_xticks(np.arange(0, 0.81, 0.1))
    axis.set_xlabel(
        "Average percentage of each new gradient captured by the space fitted for its family"
    )
    axis.xaxis.set_major_formatter(lambda value, _position: f"{value:.0%}")
    axis.grid(axis="x", color=PALE_GRAY, linewidth=1)
    axis.set_axisbelow(True)
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.tick_params(axis="y", length=0)
    axis.set_title(
        "Which endpoint is most concentrated depends on the model",
        loc="left",
        fontsize=17,
        fontweight="normal",
        pad=16,
    )
    axis.scatter([], [], s=75, color=BLUE, label="1 direction")
    axis.scatter([], [], s=75, color=CORAL, label="8 directions")
    axis.legend(loc="lower right", frameon=False, ncols=2, bbox_to_anchor=(1, -0.2))
    figure.tight_layout()
    save_figure(figure, output_dir, "cross-model-compression")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate the accessible J-space explainer figures."
    )
    parser.add_argument(
        "--gpt2-run",
        type=Path,
        default=ROOT / "runs" / "run_20260709T084158Z",
        help="GPT-2 run directory containing metrics/rank_sweep.csv.",
    )
    parser.add_argument(
        "--qwen-run",
        type=Path,
        default=ROOT / "runs" / "run_20260709T084628Z",
        help="Qwen run directory containing metrics/rank_sweep.csv.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "docs" / "assets",
        help="Directory for generated PNG files.",
    )
    args = parser.parse_args()

    configure_style()
    gpt2 = load_rank_sweep(args.gpt2_run / "metrics" / "rank_sweep.csv")
    qwen = load_rank_sweep(args.qwen_run / "metrics" / "rank_sweep.csv")
    make_endpoint_gradient_figure(args.output_dir)
    make_control_logic_figure(args.output_dir)
    make_gpt2_compression_figure(gpt2, args.output_dir)
    make_cross_model_figure(gpt2, qwen, args.output_dir)


if __name__ == "__main__":
    main()

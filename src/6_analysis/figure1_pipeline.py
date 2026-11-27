#!/usr/bin/env python3
"""Draw the paper’s Figure 1 as an Arial vector PDF and a PNG preview."""

from math import hypot
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, PathPatch, Rectangle
from matplotlib.path import Path as DrawPath


WIDTH_MM = 160
HEIGHT_MM = 98
TOP_EDGE_MM = 4
MM_PER_INCH = 25.4
INK = "#172E3A"
MUTED = "#435661"
RULE = "#CCD8DF"
PANEL = "#F3F7F9"
FIT = "#E8F1EE"
WHITE = "#FFFFFF"
UNLABELED = {"facecolor": WHITE, "edgecolor": "#000000"}
PSEUDO = {"facecolor": "#E8F2F8", "edgecolor": "#477B9B", "hatch": "//"}
HUMAN = {"facecolor": "#C88C35", "edgecolor": "#8B571B"}


def label(ax, x, y, value, *, size=9, bold=False, align="center", color=MUTED):
    ax.text(
        x, y, value, fontsize=size, fontweight="bold" if bold else "normal",
        color=color, ha=align, va="center", zorder=6,
    )


def card(ax, x, y, width, height, fill, *, radius=1.1):
    ax.add_patch(FancyBboxPatch(
        (x, y), width, height, boxstyle=f"round,pad=0,rounding_size={radius}",
        facecolor=fill, edgecolor=RULE, linewidth=0.65, zorder=1,
    ))


def model(ax, x, y, value, *, width=16, height=6.7, fill=WHITE):
    card(ax, x - width / 2, y - height / 2, width, height, fill)
    label(ax, x, y, value, size=9.5, bold=True, color=INK)


def fine_tune_box(ax, x, y):
    model(ax, x, y, "Fine-tune\nBERT", width=18, height=10, fill=FIT)


def tile(ax, x, y, style):
    ax.add_patch(Rectangle(
        (x - 2.6, y - 2.6), 5.2, 5.2, linewidth=0.65, zorder=4, **style,
    ))


def junction(ax, x, y, value):
    ax.add_patch(Circle((x, y), 2.85, facecolor=WHITE, edgecolor=RULE, linewidth=0.65, zorder=5))
    if value != "+":
        label(ax, x, y, value)
        return

    arm = 0.95
    plus = DrawPath(
        [(x - arm, y), (x + arm, y), (x, y - arm), (x, y + arm)],
        [DrawPath.MOVETO, DrawPath.LINETO, DrawPath.MOVETO, DrawPath.LINETO],
    )
    ax.add_patch(PathPatch(plus, fill=False, edgecolor=MUTED, linewidth=1.2, capstyle="butt", zorder=6))


def flow(ax, *points, scores=False):
    color = PSEUDO["edgecolor"] if scores else MUTED
    if scores:
        previous, tip = points[-2:]
        dx, dy = tip[0] - previous[0], tip[1] - previous[1]
        segment_length = hypot(dx, dy)
        fraction = min(2.0 / segment_length, 1.0)
        head_start = (tip[0] - fraction * dx, tip[1] - fraction * dy)
        ax.add_patch(PathPatch(
            DrawPath((*points[:-1], head_start)), fill=False, edgecolor=color,
            linewidth=0.8, linestyle=(0, (2.5, 1.7)), joinstyle="round", zorder=3,
        ))
        points = (head_start, tip)

    ax.add_patch(FancyArrowPatch(
        path=DrawPath(points), arrowstyle="-|>", mutation_scale=8.8,
        linewidth=0.8, linestyle="-", color=color, joinstyle="round", zorder=3,
    ))


def person(ax, x, y):
    ax.add_patch(Circle((x, y - 1.45), 1.15, fill=False, edgecolor=INK, linewidth=0.74))
    shoulders = DrawPath(
        [(x - 2.25, y + 2.4), (x - 2.25, y - 0.1), (x + 2.25, y - 0.1), (x + 2.25, y + 2.4)],
        [DrawPath.MOVETO, DrawPath.CURVE4, DrawPath.CURVE4, DrawPath.CURVE4],
    )
    ax.add_patch(PathPatch(shoulders, fill=False, edgecolor=INK, linewidth=0.74))


def draw_figure():
    figure = plt.figure(figsize=(WIDTH_MM / MM_PER_INCH, HEIGHT_MM / MM_PER_INCH), facecolor=WHITE)
    ax = figure.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, WIDTH_MM)
    ax.set_ylim(TOP_EDGE_MM + HEIGHT_MM, TOP_EDGE_MM)
    ax.set_axis_off()

    actor_x = 42.0
    bert_y, llama_y, annotators_y = 15.0, 40.3, 77.5
    pseudo_y = 27.65
    human_y = annotators_y + 0.2
    fork_x = 105.8
    fork_branch_length = 12.25
    gold_x = 133.9
    output_x = 149.5
    pseudo_output_y = pseudo_y - fork_branch_length
    pseudo_turn_y = pseudo_y + fork_branch_length
    human_turn_y = human_y - fork_branch_length
    human_output_y = human_y + fork_branch_length
    hybrid_output_y = 44.25
    hybrid_gold_y = 57.0

    pool_y = TOP_EDGE_MM + HEIGHT_MM / 2
    pool_tiles_x = (4.0, 10.5, 20.8)
    for x in pool_tiles_x:
        tile(ax, x, pool_y, UNLABELED)
    dots_x = (pool_tiles_x[1] + pool_tiles_x[2]) / 2
    for offset in (-1.1, 0, 1.1):
        ax.add_patch(Circle((dots_x + offset, pool_y), 0.24, facecolor=MUTED, edgecolor="none"))
    pool_mid_x = (pool_tiles_x[0] + pool_tiles_x[-1]) / 2
    label(ax, pool_mid_x, pool_y + 9.4, "Unlabeled\ntarget-domain\nexamples", size=8.5)
    pool_fork_x = 25.7
    ax.plot([pool_tiles_x[-1] + 2.6, pool_fork_x], [pool_y, pool_y], color=MUTED, linewidth=0.8)
    ax.plot([pool_fork_x, pool_fork_x], [bert_y, human_y], color=MUTED, linewidth=0.8)
    flow(ax, (pool_fork_x, bert_y), (actor_x - 8, bert_y))
    flow(ax, (pool_fork_x, llama_y), (actor_x - 8, llama_y))
    flow(ax, (pool_fork_x, human_y), (actor_x - 4.5, human_y))

    model(ax, actor_x, bert_y, "BERT")
    model(ax, actor_x, llama_y, "LLaMA")
    label(ax, 63.1, bert_y - 3.15, "Self-training")
    label(ax, 63.1, llama_y + 3.75, "Distillation")
    flow(ax, (actor_x + 8, bert_y), (76.4, bert_y), (82.1, 25.2))
    flow(ax, (actor_x + 8, llama_y), (76.4, llama_y), (82.1, 30.1))
    agreement_end_x, agreement_y = 75.5, 30.05
    flow(ax, (actor_x, llama_y - 3.35), (actor_x, agreement_y),
         (agreement_end_x, agreement_y), (agreement_end_x, bert_y + 0.15), scores=True)
    agreement_mid_x = (actor_x + agreement_end_x) / 2
    label(ax, agreement_mid_x, agreement_y - 2.55, "Select by BERT–LLaMA",
          size=8.5, color=PSEUDO["edgecolor"])
    label(ax, agreement_mid_x, agreement_y + 2.85, "agreement (optional)",
          size=8.5, color=PSEUDO["edgecolor"])
    junction(ax, 83.55, pseudo_y, "or")
    pseudo_tile_x = 94.4
    flow(ax, (86.4, pseudo_y), (pseudo_tile_x - 2.6, pseudo_y))
    tile(ax, pseudo_tile_x, pseudo_y, PSEUDO)
    label(ax, pseudo_tile_x, pseudo_y + 5.7, "Pseudo-labels")

    person(ax, actor_x, annotators_y)
    label(ax, actor_x, annotators_y + 5.9, "Human annotators")
    flow(ax, (actor_x + 5.4, human_y), (fork_x - 2.85, human_y))

    pseudo_fork = (fork_x, pseudo_y)
    human_fork = (fork_x, human_y)
    hybrid_box_x = 109.6
    heading_x = hybrid_box_x + 3.5
    card(ax, hybrid_box_x, 30.8, 49.6, 40.0, PANEL, radius=1.5)
    label(ax, heading_x, 35.25, "Hybrid", size=11.5, bold=True, align="left", color=INK)
    flow(ax, (pseudo_tile_x + 2.6, pseudo_y), pseudo_fork,
         (fork_x, pseudo_turn_y), (125.0, pseudo_turn_y), (131.25, 43.2))
    flow(ax, human_fork, (fork_x, human_turn_y), (gold_x, human_turn_y),
         (gold_x, hybrid_gold_y + 2.6))

    ranking_turn_x = (fork_x + gold_x) / 2
    ranking_y = 52.9
    flow(ax, (actor_x, llama_y + 3.35), (actor_x, ranking_y),
         (ranking_turn_x, ranking_y), (ranking_turn_x, human_turn_y), scores=True)
    ranking_label_x = (actor_x + hybrid_box_x) / 2
    label(ax, ranking_label_x, ranking_y - 2.55, "Rank examples for annotation (optional)",
          size=8.5, color=PSEUDO["edgecolor"])
    label(ax, ranking_label_x, ranking_y + 4.55, "using BERT vs. LLaMA disagreement\nor LLaMA uncertainty",
          size=8.5, color=PSEUDO["edgecolor"])
    tile(ax, gold_x, hybrid_gold_y, HUMAN)
    flow(ax, (gold_x, hybrid_gold_y - 2.6), (gold_x, hybrid_output_y + 2.85))
    junction(ax, gold_x, hybrid_output_y, "+")
    flow(ax, (gold_x + 2.85, hybrid_output_y), (output_x - 9, hybrid_output_y))
    fine_tune_box(ax, output_x, hybrid_output_y)

    flow(ax, pseudo_fork, (fork_x, pseudo_output_y), (output_x - 9, pseudo_output_y))
    label(ax, heading_x, pseudo_output_y - 6.8, "Pseudo-label\nonly",
          size=9.5, bold=True, align="left", color=INK)
    fine_tune_box(ax, output_x, pseudo_output_y)
    flow(ax, human_fork, (fork_x, human_output_y), (gold_x - 2.6, human_output_y))
    tile(ax, gold_x, human_output_y, HUMAN)
    label(ax, gold_x, human_output_y + 7.0, "Human labels")
    label(ax, heading_x, human_output_y - 5.4, "Label only", size=9.5, bold=True, align="left", color=INK)
    flow(ax, (gold_x + 2.6, human_output_y), (output_x - 9, human_output_y))
    fine_tune_box(ax, output_x, human_output_y)
    junction(ax, *pseudo_fork, "or")
    junction(ax, *human_fork, "or")
    return figure


def main():
    for weight in ("normal", "bold"):
        properties = font_manager.FontProperties(family="Arial", weight=weight)
        font_manager.findfont(properties, fallback_to_default=False)
    plt.rcParams.update({"font.family": "Arial", "pdf.fonttype": 42, "hatch.linewidth": 0.55})

    output_dir = Path(__file__).resolve().parents[2] / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    figure = draw_figure()
    figure.savefig(
        output_dir / "fig1_pipeline.pdf", dpi=600,
        metadata={"Title": "Hybrid adaptation and single-source comparisons", "CreationDate": None},
    )
    figure.savefig(output_dir / "fig1_pipeline.png", dpi=180)
    plt.close(figure)


if __name__ == "__main__":
    main()

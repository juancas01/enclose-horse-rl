"""Draw the report's two figures of the generated maps: figures/generator/.

report-water-styles (.pdf and .png): two training maps of each water style. report-splits: four
maps of each split, with their optimal walls and the pen they make shaded.

Usage:
    python scripts/plot_generated.py       # 8x8 maps (scripts/generate_levels.py first)
"""
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")  # no window: save the figures to files
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from enclose_horse.game import Board  # noqa: E402
from enclose_horse.generator import candidate_style, load_generated  # noqa: E402
from enclose_horse.levels import WALL, map_to_grid, plot_level  # noqa: E402

FIGURES_DIR = Path(__file__).resolve().parents[1] / "figures" / "generator"
PEN_COLOR = "#f1c40f"
# The water-style examples (8x8, seed 0): training map id -> its candidate number in
# generate(). Chosen by eye among the first training maps of each style, to show it clearly.
STYLE_EXAMPLES = {"g8-0-00701": 6512, "g8-0-00708": 6593, "g8-0-00746": 6947, "g8-0-00762": 7068}
SPLIT_NAMES = {"train": "Training", "validation": "Validation", "test": "Test"}


def plot_solved(level, walls, ax):
    """The map with `walls` drawn in and the pen they make shaded."""
    grid = map_to_grid(level["map"])
    for r, c in walls:
        grid[r, c] = WALL
    plot_level(dict(level, map="\n".join("".join(row) for row in grid)), ax=ax, title=False)
    for r, c in Board(level).reachable(walls):
        ax.add_patch(Rectangle((c - 0.5, r - 0.5), 1, 1, fc=PEN_COLOR, alpha=0.35, ec="none",
                               zorder=0.5))


def save_figure(fig, name):
    for suffix in (".pdf", ".png"):
        fig.savefig(FIGURES_DIR / f"{name}{suffix}", dpi=150, bbox_inches="tight")
        print("saved", FIGURES_DIR / f"{name}{suffix}")
    plt.close(fig)


def plot_styles():
    """The STYLE_EXAMPLES maps in one row, each labelled with its water style."""
    levels, _ = load_generated(8, "train")
    by_id = {level["id"]: level for level in levels}
    fig, axes = plt.subplots(1, len(STYLE_EXAMPLES), figsize=(10, 2.8))
    for ax, (level_id, index) in zip(axes, STYLE_EXAMPLES.items()):
        style, map_str = candidate_style(8, 0, index)
        assert map_str == by_id[level_id]["map"], f"{level_id} is not candidate {index}"
        plot_level(by_id[level_id], ax=ax, title=False)
        ax.set_title(style.capitalize(), fontsize=11)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    save_figure(fig, "report-water-styles")


def plot_splits(per_split=4, seed=0):
    """`per_split` random maps of each split, one row each, with their optimal walls and pen."""
    rng = np.random.default_rng(seed)
    fig, axes = plt.subplots(len(SPLIT_NAMES), per_split, figsize=(2.6 * per_split, 8.4))
    for row, (split, name) in zip(axes, SPLIT_NAMES.items()):
        levels, solutions = load_generated(8, split)
        for ax, i in zip(row, rng.choice(len(levels), per_split, replace=False)):
            entry = solutions[levels[i]["id"]]
            plot_solved(levels[i], [tuple(w) for w in entry["walls"]], ax)
            ax.set_title(f"budget {levels[i]['budget']}, optimum {entry['score']}", fontsize=10)
            ax.set_xticks([])
            ax.set_yticks([])
        row[0].set_ylabel(name, fontsize=12)
    fig.tight_layout()
    save_figure(fig, "report-splits")


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plot_styles()
    plot_splits()


if __name__ == "__main__":
    main()

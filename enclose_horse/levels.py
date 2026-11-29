"""Load the saved enclose.horse levels, summarise them, and draw them.

Levels are produced by scripts/scrape_levels.py, one JSON file per level in
data/levels/. A level's map is an ASCII grid using the game's own format:

    .  grass        ~  water        H  horse
    C  cherry       G  golden apple S  bees         W  pre-placed wall
    0-9, a-z        portal: the two tiles sharing a symbol are linked

Coordinates are (row, col) with (0, 0) the top-left tile, like the map text.
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patheffects
from matplotlib.collections import LineCollection
from matplotlib.patches import Circle, Ellipse, Rectangle

DATA_DIR = Path(__file__).resolve().parents[1] / "data"

GRASS, WATER, HORSE = ".", "~", "H"
CHERRY, GOLDEN_APPLE, BEES, WALL = "C", "G", "S", "W"
PORTAL_SYMBOLS = "0123456789abcdefghijklmnopqrstuvwxyz"
KNOWN_SYMBOLS = set(GRASS + WATER + HORSE + CHERRY + GOLDEN_APPLE + BEES + WALL + PORTAL_SYMBOLS)

# Real-level splits for the baselines: only levels that fit SIZE_CAP x SIZE_CAP are used;
# VALIDATION_IDS are validation, every other real level that fits is test.
SIZE_CAP = 16
VALIDATION_IDS = ("qI9snB",)  # daily #212


# --------------------------------------------------------------------------- loading

def load_level(level_id, data_dir=DATA_DIR):
    path = Path(data_dir) / "levels" / f"{level_id}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def load_levels(data_dir=DATA_DIR):
    """All saved levels, dailies first, each type in release order (then by id, so levels that
    share a number load in the same order everywhere)."""
    paths = (Path(data_dir) / "levels").glob("*.json")
    levels = [json.loads(p.read_text(encoding="utf-8")) for p in paths]
    return sorted(levels, key=lambda lv: (lv["type"] != "daily", lv["number"], lv["id"]))


def find_level(key, data_dir=DATA_DIR):
    """A level by id ("qI9snB") or by daily number (212 or "212")."""
    for level in load_levels(data_dir):
        if level["id"] == key or (level["type"] == "daily" and str(level["number"]) == str(key)):
            return level
    raise ValueError(f"no level with id or daily number {key!r}")


def fits(level, cap=SIZE_CAP):
    """True if the level's rows and columns are both at most `cap`."""
    return max(map_to_grid(level["map"]).shape) <= cap


def load_split(name, cap=SIZE_CAP, data_dir=DATA_DIR):
    """The real levels of one split, "validation" or "test", that fit in cap x cap."""
    levels = [level for level in load_levels(data_dir) if fits(level, cap)]
    if name == "validation":
        return [level for level in levels if level["id"] in VALIDATION_IDS]
    if name == "test":
        return [level for level in levels if level["id"] not in VALIDATION_IDS]
    raise ValueError(f"unknown split {name!r}: use 'validation' or 'test'")


def load_solutions(data_dir=DATA_DIR):
    """{level id: {"score", "optimal", "walls", "solve_time", "worst_score", "worst_walls"}},
    from scripts/solve_levels.py. "score" is the optimum, "worst_score" the lowest score that
    still encloses the horse."""
    path = Path(data_dir) / "solutions.json"
    solutions = json.loads(path.read_text(encoding="utf-8"))
    for solution in solutions.values():
        solution["walls"] = tuple(tuple(wall) for wall in solution["walls"])
        solution["worst_walls"] = tuple(tuple(wall) for wall in solution["worst_walls"])
    return solutions


# --------------------------------------------------------------------------- parsing

def map_to_grid(map_str):
    """ASCII map -> (rows, cols) array of one-character strings.

    Short rows are padded with grass, as the game does.
    """
    lines = map_str.strip().split("\n")
    cols = len(lines[0])
    return np.array([list(line.ljust(cols, GRASS)[:cols]) for line in lines])


def positions(grid, symbol):
    """Tuple of (row, col) coordinates where `symbol` appears."""
    return tuple((int(r), int(c)) for r, c in np.argwhere(grid == symbol))


def portal_pairs(grid):
    """{portal symbol: ((row, col), (row, col))} for every portal on the map."""
    pairs = {}
    for symbol in PORTAL_SYMBOLS:
        coords = positions(grid, symbol)
        if coords:
            pairs[symbol] = coords
    return pairs


def summarize(level):
    """One flat row of level features, ready for a pandas DataFrame."""
    grid = map_to_grid(level["map"])
    rows, cols = grid.shape
    cherries, apples, bees = positions(grid, CHERRY), positions(grid, GOLDEN_APPLE), positions(grid, BEES)
    portals = portal_pairs(grid)
    water = int((grid == WATER).sum())
    return {
        "id": level["id"],
        "type": level["type"],
        "number": level["number"],
        "date": level["date"],
        "name": level["name"],
        "rows": rows,
        "cols": cols,
        "grid_size": f"{rows}x{cols}",
        "n_cells": rows * cols,
        "water_count": water,
        "land_count": rows * cols - water,
        "grass_count": int((grid == GRASS).sum()),
        "budget": level["budget"],
        "has_cherry": bool(cherries),
        "has_golden_apple": bool(apples),
        "has_bees": bool(bees),
        "has_portal": bool(portals),
        "n_cherries": len(cherries),
        "n_golden_apples": len(apples),
        "n_bees": len(bees),
        "n_portal_pairs": len(portals),
        "horse": positions(grid, HORSE)[0],
        "cherries": cherries,
        "golden_apples": apples,
        "bees": bees,
        "portals": portals,
        "optimal_score": level["optimal_score"],
        "creator": level["creator"],
        "play_count": level["play_count"],
        "map": level["map"],
    }


# --------------------------------------------------------------------------- drawing

# Palette sampled from the game's artwork.
GRASS_COLORS = ("#3a6837", "#36623a")  # alternating checker shades
WATER_COLOR = "#17283e"
WATER_EDGE_COLOR = "#3b5f86"
BANK_COLOR = "#241510"
CHERRY_COLOR = "#d6202e"
GOLDEN_APPLE_COLOR = "#f1c40f"
BEE_COLOR = "#f5c518"
WALL_COLOR = "#acacac"
PORTAL_COLORS = plt.get_cmap("tab10").colors

_OUTLINE = [patheffects.withStroke(linewidth=2, foreground="black")]


def _water_edges(grid, inset=0.18):
    """Line segments tracing the inner edge of water along its banks with land."""
    rows, cols = grid.shape
    water = grid == WATER
    land = lambda r, c: 0 <= r < rows and 0 <= c < cols and not water[r, c]
    edges, banks = [], []
    for r, c in np.argwhere(water):
        up, down, left, right = land(r - 1, c), land(r + 1, c), land(r, c - 1), land(r, c + 1)
        x0 = c - 0.5 + (inset if left else 0)
        x1 = c + 0.5 - (inset if right else 0)
        y0 = r - 0.5 + (inset if up else 0)
        y1 = r + 0.5 - (inset if down else 0)
        if up:
            edges.append([(x0, y0), (x1, y0)])
            banks.append([(c - 0.5, r - 0.5), (c + 0.5, r - 0.5)])
        if down:
            edges.append([(x0, y1), (x1, y1)])
        if left:
            edges.append([(x0, y0), (x0, y1)])
        if right:
            edges.append([(x1, y0), (x1, y1)])
    return edges, banks


def plot_level(level, ax=None, title=True, cell_size=0.35):
    """Draw a level in the style of the game: grass, water, horse and items."""
    grid = map_to_grid(level["map"])
    rows, cols = grid.shape
    if ax is None:
        _, ax = plt.subplots(figsize=(cols * cell_size, rows * cell_size))

    # Background: checkered grass, dark water.
    checker = (np.add.outer(np.arange(rows), np.arange(cols)) % 2).astype(bool)
    image = np.where(checker[..., None], _rgb(GRASS_COLORS[1]), _rgb(GRASS_COLORS[0]))
    image[grid == WATER] = _rgb(WATER_COLOR)
    ax.imshow(image, interpolation="nearest")

    edges, banks = _water_edges(grid)
    ax.add_collection(LineCollection(banks, colors=BANK_COLOR, linewidths=2.5))
    ax.add_collection(LineCollection(edges, colors=WATER_EDGE_COLOR, linewidths=1, linestyles=(0, (3, 1.5))))

    # Shapes are patches in tile units; glyph font sizes follow the on-screen tile size.
    ax.set_xlim(-0.5, cols - 0.5)
    ax.set_ylim(rows - 0.5, -0.5)
    tile_pt = _tile_points(ax, rows, cols)

    def text(coords, label, size, color):
        for r, c in coords:
            ax.text(c, r, label, ha="center", va="center", fontsize=size, color=color,
                    path_effects=_OUTLINE)

    for r, c in positions(grid, WALL):
        ax.add_patch(Rectangle((c - 0.45, r - 0.45), 0.9, 0.9, fc=WALL_COLOR, ec="#555555"))
    for r, c in positions(grid, CHERRY):
        ax.plot([c + 0.05, c + 0.2], [r - 0.05, r - 0.38], color="#2e7d32", lw=1.5)
        ax.add_patch(Circle((c, r + 0.08), 0.26, fc=CHERRY_COLOR, ec="#5a0a10"))
    for r, c in positions(grid, GOLDEN_APPLE):
        ax.add_patch(Circle((c, r + 0.08), 0.3, fc=GOLDEN_APPLE_COLOR, ec="#7a5a00"))
        ax.plot([c, c + 0.04], [r - 0.18, r - 0.38], color="#5d4037", lw=2)
        ax.add_patch(Ellipse((c + 0.18, r - 0.3), 0.26, 0.13, angle=-30, fc="#43a047", ec="#1b5e20", lw=0.5))
    for r, c in positions(grid, BEES):
        ax.add_patch(Ellipse((c - 0.08, r - 0.2), 0.22, 0.3, angle=-25, fc="#ffffffcc", ec="#555555", lw=0.5))
        ax.add_patch(Ellipse((c + 0.08, r - 0.2), 0.22, 0.3, angle=25, fc="#ffffffcc", ec="#555555", lw=0.5))
        ax.add_patch(Ellipse((c, r + 0.05), 0.52, 0.36, fc=BEE_COLOR, ec="black", lw=1))
        ax.plot([c - 0.07, c - 0.07], [r - 0.1, r + 0.2], color="black", lw=2)
        ax.plot([c + 0.1, c + 0.1], [r - 0.08, r + 0.18], color="black", lw=2)
    for i, (symbol, coords) in enumerate(portal_pairs(grid).items()):
        color = PORTAL_COLORS[i % len(PORTAL_COLORS)]
        for r, c in coords:
            ax.add_patch(Circle((c, r), 0.38, fc="none", ec=color, lw=2.5))
        text(coords, symbol, 0.45 * tile_pt, "white")
    text(positions(grid, HORSE), "♞", 0.95 * tile_pt, "white")
    unknown = set(grid.flat) - KNOWN_SYMBOLS
    for symbol in unknown:
        text(positions(grid, symbol), symbol, 0.5 * tile_pt, "magenta")

    ax.set_xticks([])
    ax.set_yticks([])
    if title:
        ax.set_title(f"{level['name']} ({level['type']} #{level['number']})\n"
                     f"{rows}x{cols} | budget {level['budget']} | optimal {level['optimal_score']}",
                     fontsize=9)
    return ax


def plot_levels(levels, ncols=4, panel_size=3.5):
    """Gallery of several levels side by side."""
    nrows = max(1, -(-len(levels) // ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * panel_size, nrows * (panel_size + 0.6)),
                             squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, level in zip(axes.flat, levels):
        ax.axis("on")
        plot_level(level, ax=ax)
    fig.tight_layout()
    return fig


def _rgb(hex_color):
    return np.array([int(hex_color[i:i + 2], 16) for i in (1, 3, 5)], dtype=np.uint8)


def _tile_points(ax, rows, cols):
    """Size of one map tile in typographic points, given the axes' current size."""
    fig = ax.figure
    bbox = ax.get_window_extent().transformed(fig.dpi_scale_trans.inverted())  # inches
    return min(bbox.width / cols, bbox.height / rows) * 72

"""Generate small plain maps: the levels the agent trains and is tested on.

A map is size x size (SIZE, 8, by default; up to 9) with grass, water and the horse only: no
items and no portals. It is a level like the real ones, with the game's own rules; only the
map is new. Training on many maps and testing on others asks whether the agent learns to
enclose a horse in general, not one level's answer.

How a candidate is made (make_candidate):
    budget  uniform in BUDGETS
    water   a share uniform in WATER_SHARES, in one of two styles that copy the real levels:
              "pieces"  (70%) single tiles, lines, tetrominoes and small rectangles, kept apart
                        from each other by grass, like the hand-made levels
              "blobs"   (30%) random noise, blurred 0-3 times and cut at the share: from
                        scattered tiles to lakes
    horse   a random grass tile off the edge

How it is checked (check, cheapest first). "In band" means inside the middle 90% of the real
daily levels that fit 16x16 (MAP_BANDS, SOLUTION_BANDS). They are shares, so they hold on small
maps too:
    1. the horse escapes when no wall is placed
    2. map features in band (MAP_BANDS): water share overall and per quadrant, mean size of a
       water piece, and the largest piece's share of the water (no lakes)
    3. the optimum is found and proven within the time limit
    4. the optimum needs the whole budget: with one wall fewer it is strictly lower
    5. the worst enclosure is found and proven, and is below the optimum (else every pen
       scores 100 and the level teaches nothing)
    6. solution features in band (SOLUTION_BANDS): optimum per land tile (rules out "just box
       the horse"), share of optimal walls touching water (rules out "water doesn't matter")
       and on the border (rules out "fence the edge"), and random play's mean normalised score
       (far from the optimum)
    7. it isn't a copy of a map already accepted, also rotated or mirrored (generate)

generate() runs candidates in parallel. Each candidate's random generator is seeded from
(seed, size, candidate number) and the solver runs on one thread, so the same seed gives the
same maps. save() writes a set like the real data (levels/<id>.json and solutions.json, plus
config.json), so levels.load_levels(path) and levels.load_solutions(path) read it unchanged.
"""
import json
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from enclose_horse.game import Board, buildable_tiles, normalized_score, solve
from enclose_horse.levels import DATA_DIR, GRASS, HORSE, WATER, load_levels, load_solutions

GENERATED_DIR = DATA_DIR / "generated"
SIZE = 8
SIZES = (8, 9)
BUDGETS = (4, 10)  # inclusive; real levels of 8x8-9x9 have budgets 8 and 10
WATER_SHARES = (0.15, 0.45)  # about the real levels' middle 90% (0.14-0.48)
TIME_LIMIT = 5.0  # seconds per solve; slower maps are rejected
BLOB_SHARE = 0.3  # share of maps with "blobs" water, the rest "pieces"
MAX_BLUR = 3  # blur passes over the water noise: 0 (scattered tiles) to MAX_BLUR (lakes)
PIECE_TRIES = 500  # water pieces tried per map; those that would touch other water are skipped
BATCH = 64  # candidates per parallel batch
RANDOM_PLAYOUTS = 100  # random layouts per map for the random-play feature

# Acceptance bands: the 5th-95th percentiles of the 210 real daily levels that fit 16x16.
# Never tuned on the generated maps.
MAP_BANDS = {
    "water": (0.14, 0.48),
    "water_quadrant_min": (0.08, 0.44),
    "water_quadrant_max": (0.16, 0.55),
    "piece_size": (1.0, 10.72),
    "largest_piece": (0.02, 0.47),
}
SOLUTION_BANDS = {
    "optimum_per_land": (0.24, 0.69),
    "walls_touching_water": (0.15, 0.90),
    "walls_on_border": (0.08, 0.70),
    "random_play": (0.0, 1.2),
}


def _rotations(shape):
    """The shape (a list of (row, col) offsets) in its four 90-degree rotations."""
    shapes = [shape]
    for _ in range(3):
        shapes.append([(c, -r) for r, c in shapes[-1]])
    return shapes


def _rectangle(height, width):
    return [(r, c) for r in range(height) for c in range(width)]


# Water pieces for the "pieces" style: a single tile, lines of 2-4 tiles, the tetromino shapes
# and small rectangles.
PIECES = [rotated for shape in [
    [(0, 0)], *([(0, c) for c in range(length)] for length in range(2, 5)),
    [(0, 0), (1, 0), (2, 0), (2, 1)],  # L
    [(0, 0), (0, 1), (0, 2), (1, 1)],  # T
    [(0, 0), (0, 1), (1, 1), (1, 2)],  # S
    _rectangle(2, 2), _rectangle(2, 3),
] for rotated in _rotations(shape)]


# --------------------------------------------------------------------------- making a map

def _water_blobs(size, n_water, rng):
    """Bool grid with n_water water tiles: noise, blurred 0-MAX_BLUR times, cut at a level."""
    noise = rng.random((size, size))
    for _ in range(int(rng.integers(MAX_BLUR + 1))):  # 3x3 mean, edges repeated
        padded = np.pad(noise, 1, mode="edge")
        noise = sum(padded[dr:dr + size, dc:dc + size] for dr in range(3) for dc in range(3)) / 9
    if n_water == 0:
        return np.zeros((size, size), dtype=bool)
    return noise >= np.sort(noise, axis=None)[-n_water]


def _water_pieces(size, n_water, rng):
    """Bool grid with about n_water water tiles: random PIECES dropped until there are enough
    (or PIECE_TRIES run out), skipping any that would touch other water side by side."""
    water = np.zeros((size, size), dtype=bool)
    for _ in range(PIECE_TRIES):
        if water.sum() >= n_water:
            break
        r0, c0 = int(rng.integers(size)), int(rng.integers(size))
        tiles = [(r0 + dr, c0 + dc) for dr, dc in PIECES[rng.integers(len(PIECES))]
                 if 0 <= r0 + dr < size and 0 <= c0 + dc < size]
        padded = np.pad(water, 1)  # tile (r, c) is padded[r + 1, c + 1]
        if not any(padded[r:r + 3, c + 1].any() or padded[r + 1, c:c + 3].any() for r, c in tiles):
            for tile in tiles:
                water[tile] = True
    return water


def make_candidate(size, rng):
    """(map string, budget) of a random size x size map, or None if no tile is left for the
    horse."""
    budget = int(rng.integers(BUDGETS[0], BUDGETS[1] + 1))
    share = rng.uniform(*WATER_SHARES)
    make_water = _water_blobs if rng.random() < BLOB_SHARE else _water_pieces
    water = make_water(size, round(share * size * size), rng)
    grid = np.where(water, WATER, GRASS)
    inner = [(int(r), int(c)) for r, c in np.argwhere(~water[1:-1, 1:-1]) + 1]
    if not inner:
        return None
    grid[inner[rng.integers(len(inner))]] = HORSE
    return "\n".join("".join(row) for row in grid), budget


def candidate_style(size, seed, index):
    """(water style, map string) of candidate number `index` of generate(size=size, seed=seed).

    Saved maps don't record their style, so this replays the candidate's first draws in
    make_candidate's order: budget, water share, style. The map (None if the candidate had no
    room for the horse) lets the caller check it is the saved map it means.
    """
    rng = np.random.default_rng([seed, size, index])
    rng.integers(BUDGETS[0], BUDGETS[1] + 1)
    rng.uniform(*WATER_SHARES)
    style = "blobs" if rng.random() < BLOB_SHARE else "pieces"
    candidate = make_candidate(size, np.random.default_rng([seed, size, index]))
    return style, candidate[0] if candidate else None


def canonical(map_str):
    """The map in a form shared by its 8 rotations and mirror images, to spot copies."""
    grid = np.array([list(row) for row in map_str.split("\n")])
    forms = []
    for flipped in (grid, grid[:, ::-1]):
        for k in range(4):
            forms.append("\n".join("".join(row) for row in np.rot90(flipped, k)))
    return min(forms)


# --------------------------------------------------------------------------- features

def _piece_sizes(water):
    """Sizes of the pieces of water: groups of water tiles joined side by side."""
    seen, sizes = np.zeros_like(water), []
    for start in map(tuple, np.argwhere(water)):
        if seen[start]:
            continue
        seen[start], stack, size = True, [start], 0
        while stack:
            r, c = stack.pop()
            size += 1
            for tile in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
                if (0 <= tile[0] < water.shape[0] and 0 <= tile[1] < water.shape[1]
                        and water[tile] and not seen[tile]):
                    seen[tile] = True
                    stack.append(tile)
        sizes.append(size)
    return sizes


def map_features(map_str):
    """MAP_BANDS's features of a map: water share overall and in its emptiest and fullest
    quadrant, mean size of a water piece, and the share of the water in the largest piece."""
    water = np.array([list(row) for row in map_str.split("\n")]) == WATER
    rows, cols = water.shape
    quadrants = [water[:rows // 2, :cols // 2], water[:rows // 2, cols // 2:],
                 water[rows // 2:, :cols // 2], water[rows // 2:, cols // 2:]]
    pieces = _piece_sizes(water) or [0]
    return {
        "water": float(water.mean()),
        "water_quadrant_min": float(min(q.mean() for q in quadrants)),
        "water_quadrant_max": float(max(q.mean() for q in quadrants)),
        "piece_size": float(np.mean(pieces)),
        "largest_piece": max(pieces) / max(int(water.sum()), 1),
    }


def solution_features(level, walls, optimum, worst, rng):
    """SOLUTION_BANDS's features: optimum per land tile, share of the optimal walls that touch
    water and that are on the border, and the mean normalised score of random layouts."""
    water = np.array([list(row) for row in level["map"].split("\n")]) == WATER
    rows, cols = water.shape
    touching = sum(any(0 <= r + dr < rows and 0 <= c + dc < cols and water[r + dr, c + dc]
                       for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)))
                   for r, c in walls)
    border = sum(r in (0, rows - 1) or c in (0, cols - 1) for r, c in walls)
    board, grass = Board(level), sorted(buildable_tiles(level))
    random_scores = []
    for _ in range(RANDOM_PLAYOUTS):
        layout = [grass[i] for i in rng.choice(len(grass), level["budget"], replace=False)]
        total, escaped = board.score(layout)
        random_scores.append(0.0 if escaped else normalized_score(total, optimum, worst))
    return {
        "optimum_per_land": optimum / int((~water).sum()),
        "walls_touching_water": touching / len(walls),
        "walls_on_border": border / len(walls),
        "random_play": float(np.mean(random_scores)),
    }


def _out_of_band(features, bands):
    """The first feature outside its band, or None."""
    return next((name for name, (low, high) in bands.items()
                 if not low <= features[name] <= high), None)


# --------------------------------------------------------------------------- checking a map

def check(level, rng, time_limit=TIME_LIMIT):
    """The acceptance test (module docstring, checks 1-6), cheapest first. `rng` (a numpy
    Generator) draws the random layouts of the random-play feature.

    Returns (entry, None) for an accepted level, where entry is its solutions.json entry, or
    (None, reason) naming the first check that failed.
    """
    if not Board(level).score([])[1]:
        return None, "enclosed_without_walls"
    reason = _out_of_band(map_features(level["map"]), MAP_BANDS)
    if reason:
        return None, reason
    try:
        best = solve(level, time_limit=time_limit, threads=1)
        if best is None:
            return None, "no_enclosure"
        if not best.optimal:
            return None, "slow"
        fewer = solve(dict(level, budget=level["budget"] - 1), time_limit=time_limit, threads=1)
        if fewer is not None and fewer.score >= best.score:
            return None, "budget_not_needed"
        if fewer is not None and not fewer.optimal:  # can't tell whether it would catch up
            return None, "slow"
        worst = solve(level, time_limit=time_limit, threads=1, worst=True)
        if not worst.optimal:
            return None, "slow"
    except TimeoutError:  # not even one enclosure found in time
        return None, "slow"
    if worst.score >= best.score:
        return None, "one_score_only"
    reason = _out_of_band(solution_features(level, best.walls, best.score, worst.score, rng),
                          SOLUTION_BANDS)
    if reason:
        return None, reason
    return {
        "score": best.score,
        "optimal": True,
        "walls": [list(wall) for wall in best.walls],
        "solve_time": round(best.solve_time, 3),
        "worst_score": worst.score,
        "worst_walls": [list(wall) for wall in worst.walls],
    }, None


# --------------------------------------------------------------------------- generating

_shared = {}  # set once per worker process by _init: size, seed, time limit


def _init(size, seed, time_limit):
    _shared.update(size=size, seed=seed, time_limit=time_limit)


def _attempt(index):
    """Make and check candidate number `index`: (map, budget, entry, reason)."""
    rng = np.random.default_rng([_shared["seed"], _shared["size"], index])
    candidate = make_candidate(_shared["size"], rng)
    if candidate is None:
        return None, None, None, "no_room"
    map_str, budget = candidate
    level = {"id": f"candidate-{index}", "map": map_str, "budget": budget}
    entry, reason = check(level, rng, _shared["time_limit"])
    return map_str, budget, entry, reason


def generate(count, size=SIZE, seed=0, workers=None, time_limit=TIME_LIMIT, progress=print):
    """Make `count` accepted maps, none a copy of another (rotations and mirror images
    included).

    Candidates are tried in order 0, 1, 2, ... (in parallel batches) and the first `count` that
    pass are kept, so the result depends only on the seed, not on the number of workers.

    Args:
        count: accepted maps to make.
        size: rows and columns, one of SIZES.
        seed: makes the whole set reproducible.
        workers: processes (None: one per CPU; 1: no extra processes).
        time_limit: seconds per solve.
        progress: called with a status line after every batch (None: silent).

    Returns:
        (levels, solutions, stats): the level dicts in the standard format (ids
        g<size>-<seed>-<number>), their solutions.json entries by id, and {"candidates",
        "accepted", "rejected"}.
    """
    if size not in SIZES:
        raise ValueError(f"size must be one of {SIZES}, not {size}")
    _init(size, seed, time_limit)
    pool = None if workers == 1 else Pool(workers, _init, (size, seed, time_limit))
    levels, solutions, rejected, seen, tried = [], {}, Counter(), set(), 0
    try:
        while len(levels) < count:
            batch = range(tried, tried + BATCH)
            results = pool.map(_attempt, batch) if pool else [_attempt(i) for i in batch]
            for map_str, budget, entry, reason in results:
                tried += 1
                if not reason and canonical(map_str) in seen:
                    reason = "copy"
                if reason:
                    rejected[reason] += 1
                    continue
                seen.add(canonical(map_str))
                number = len(levels) + 1
                level = {
                    "id": f"g{size}-{seed}-{number:05d}", "type": "generated", "number": number,
                    "date": None, "name": f"generated {size}x{size} {seed}/{number}",
                    "optimal_score": entry["score"], "budget": budget, "map": map_str,
                    "creator": "enclose_horse.generator", "description": None,
                    "play_count": 0, "created_at": None,
                }
                levels.append(level)
                solutions[level["id"]] = entry
                if len(levels) == count:
                    break
            if progress:
                progress(f"{len(levels)}/{count} accepted from {tried} candidates")
    finally:
        if pool:
            pool.close()
    stats = {"candidates": tried, "accepted": len(levels), "rejected": dict(rejected.most_common())}
    return levels, solutions, stats


def save(levels, solutions, out_dir, config=None):
    """Write maps like data/: levels/<id>.json, solutions.json and config.json. Maps already
    saved in out_dir are removed first, so a rebuilt set has no stale ones."""
    out_dir = Path(out_dir)
    (out_dir / "levels").mkdir(parents=True, exist_ok=True)
    for old in (out_dir / "levels").glob("*.json"):
        old.unlink()
    for level in levels:
        path = out_dir / "levels" / f"{level['id']}.json"
        path.write_text(json.dumps(level, indent=1), encoding="utf-8")
    lines = [f"{json.dumps(level['id'])}: {json.dumps(solutions[level['id']])}" for level in levels]
    (out_dir / "solutions.json").write_text("{\n" + ",\n".join(lines) + "\n}\n", encoding="utf-8")
    (out_dir / "config.json").write_text(json.dumps(config or {}, indent=2), encoding="utf-8")


def load_generated(size, split, data_dir=GENERATED_DIR):
    """(levels, solutions) of one split of the generated maps of a size."""
    folder = Path(data_dir) / f"{size}x{size}" / split
    if not folder.exists():
        raise FileNotFoundError(f"{folder} not found: run scripts/generate_levels.py --size {size}")
    return load_levels(folder), load_solutions(folder)

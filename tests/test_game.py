"""Tests for the game rules: tiny maps worked out on paper and real daily levels."""
import random

import pytest

from enclose_horse.game import Board, buildable_tiles, horse_box, score, solve
from enclose_horse.levels import load_levels, load_solutions

# Horse in a 3x3 field; the only way out is the grass gap at the bottom edge (4, 2).
BASIC = """
~~~~~
~...~
~.H.~
~...~
~~.~~"""

# BASIC with a cherry, a golden apple and bees inside the field.
ITEMS = """
~~~~~
~C.G~
~.H.~
~S..~
~~.~~"""

# A field with no exit except a portal to a region that touches the top edge at (0, 4).
PORTAL = """
~~~~.~
~0.~.~
~.H~0~
~..~~~
~~~~~~"""

# Enclosed by water from the start, with bees on every other tile.
TRAPPED = """
~~~~~
~SSS~
~SHS~
~SSS~
~~~~~"""

# BASIC plus an isolated grass tile at (1, 5) that the horse can never reach.
ISOLATED = """
~~~~~~
~...~.
~.H.~~
~...~~
~~.~~~"""


def level(map_str, budget):
    return {"map": map_str.strip(), "budget": budget}


# --------------------------------------------------------------------------- walls needed

# The horse next to a cherry on the top edge: no wall can stop it (items can't take walls).
OPEN_ITEM = """
~~C~~
~~H~~
~~~~~"""


@pytest.mark.parametrize("map_str, walls, expected", [
    (BASIC, [], 1),            # the gap at (4, 2), or (3, 2) above it
    (BASIC, [(4, 2)], 0),      # already enclosed
    (ITEMS, [], 1),
    (PORTAL, [], 1),           # through the portal: (1, 4) or (0, 4)
    (TRAPPED, [], 0),
    (OPEN_ITEM, [], None),
], ids=["basic", "enclosed", "items", "portal", "trapped", "open item"])
def test_walls_needed_on_hand_made_maps(map_str, walls, expected):
    assert Board(level(map_str, 1)).walls_needed(walls) == expected


def test_walls_needed_matches_brute_force_on_a_real_level():
    """On daily #212: the fewest walls that enclose the horse, by trying every layout of 0, 1,
    2, ... walls."""
    from itertools import combinations

    from enclose_horse.levels import find_level

    real = find_level(212)
    board, grass = Board(real), sorted(buildable_tiles(real))
    fewest = next(k for k in range(len(grass))
                  if any(not board.score(c)[1] for c in combinations(grass, k)))
    assert board.walls_needed() == fewest

# --------------------------------------------------------------------------- score

def test_horse_that_reaches_the_edge_escapes_and_scores_zero():
    result = score(level(BASIC, 1), [])
    assert result.escaped and result.total == 0


def test_score_counts_every_enclosed_tile():
    assert score(level(BASIC, 1), [(3, 2)]).total == 8
    assert score(level(BASIC, 1), [(4, 2)]).total == 9  # walls may stand on edge tiles


def test_item_bonuses():
    result = score(level(ITEMS, 1), [(4, 2)])
    assert (result.area, result.cherry_bonus, result.golden_apple_bonus, result.bees_penalty) == (9, 3, 10, 5)
    assert result.total == 9 + 3 + 10 - 5


def test_portals_link_regions():
    assert score(level(PORTAL, 1), []).escaped
    assert score(level(PORTAL, 1), [(1, 4)]).total == 7
    assert score(level(PORTAL, 1), [(0, 4)]).total == 8


def test_enclosure_can_score_negative():
    assert score(level(TRAPPED, 0), []).total == 9 - 8 * 5


@pytest.mark.parametrize("walls", [[(2, 2)], [(0, 0)], [(1, 1)], [(3, 2), (4, 2)]],
                         ids=["horse", "water", "cherry", "over budget"])
def test_illegal_walls_are_rejected(walls):
    with pytest.raises(ValueError):
        score(level(ITEMS, 1), walls)


# --------------------------------------------------------------------------- Board

@pytest.mark.parametrize("map_str, budget, walls", [
    (BASIC, 1, []), (BASIC, 1, [(3, 2)]), (BASIC, 1, [(4, 2)]), (ITEMS, 1, [(4, 2)]),
    (PORTAL, 1, []), (PORTAL, 1, [(1, 4)]), (PORTAL, 1, [(0, 4)]), (TRAPPED, 0, []),
])
def test_board_matches_score_on_hand_made_maps(map_str, budget, walls):
    lv = level(map_str, budget)
    reference = score(lv, walls)
    assert Board(lv).score(walls) == (reference.total, reference.escaped)
    assert set(Board(lv).reachable(walls)) == reference.reachable


def test_board_matches_score_on_every_level():
    """Same total, escape flag and reachable tiles as score(), on every level: no walls, the
    optimum, the optimum minus one wall, and random layouts."""
    rng = random.Random(0)
    solutions = load_solutions()
    for lv in load_levels():
        board = Board(lv)
        optimum = list(solutions[lv["id"]]["walls"])
        grass = sorted(buildable_tiles(lv))
        layouts = [[], optimum, optimum[:-1]]
        layouts += [rng.sample(grass, min(len(grass), lv["budget"])) for _ in range(5)]
        for walls in layouts:
            reference = score(lv, walls)
            assert board.score(walls) == (reference.total, reference.escaped), (lv["id"], walls)
            assert set(board.reachable(walls)) == reference.reachable, (lv["id"], walls)


# --------------------------------------------------------------------------- solve

@pytest.mark.parametrize("map_str, budget, best, walls", [
    (BASIC, 1, 9, ((4, 2),)),
    (ITEMS, 1, 17, ((4, 2),)),
    (PORTAL, 1, 8, ((0, 4),)),
    (TRAPPED, 0, -31, ()),
], ids=["basic", "items", "portal", "trapped"])
def test_solver_on_hand_made_maps(map_str, budget, best, walls):
    solution = solve(level(map_str, budget))
    assert solution.optimal and solution.score == best and solution.walls == walls


def test_solve_from_partial_state():
    solution = solve(level(BASIC, 2), walls=[(1, 1)])
    assert solution.walls == ((1, 1), (4, 2)) and solution.score == 8


def test_partial_state_keeps_walls_that_touch_nothing():
    solution = solve(level(ISOLATED, 2), walls=[(1, 5)])
    assert solution.walls == ((1, 5), (4, 2)) and solution.score == 9


def test_partial_state_with_no_enclosure_left_returns_none():
    assert solve(level(BASIC, 1), walls=[(1, 1)]) is None


def test_solve_rejects_illegal_placed_walls():
    with pytest.raises(ValueError):
        solve(level(BASIC, 1), walls=[(2, 2)])


@pytest.mark.parametrize("map_str, budget, worst, walls", [
    (BASIC, 1, 8, ((3, 2),)),     # close the field one tile early
    (ITEMS, 1, 16, ((3, 2),)),    # 8 tiles + 3 + 10 - 5
    (TRAPPED, 0, -31, ()),        # the only enclosure is also the worst
], ids=["basic", "items", "trapped"])
def test_solver_finds_the_worst_enclosure(map_str, budget, worst, walls):
    solution = solve(level(map_str, budget), worst=True)
    assert solution.optimal and solution.score == worst and solution.walls == walls


# --------------------------------------------------------------------------- real levels

# Day 1, portals (12, 24), bees (23), apples + bees + portals (29), negative optimum (132),
# budget 30 (287). All solve in well under a second.
DAYS = [1, 12, 23, 24, 29, 132, 287]


@pytest.fixture(scope="module")
def daily_levels():
    return {lv["number"]: lv for lv in load_levels() if lv["type"] == "daily"}


@pytest.mark.parametrize("day", DAYS)
def test_solver_matches_published_optimum(daily_levels, day):
    lv = daily_levels[day]
    solution = solve(lv)
    assert solution.optimal
    assert solution.score == lv["optimal_score"]
    assert score(lv, solution.walls).total == solution.score


def test_horse_box_shortcut_agrees_with_the_solver(daily_levels):
    """Wherever the shortcut applies (205 real levels), the solver's cached worst score is 1 and
    the shortcut's walls score 1. It doesn't apply next to an item or a portal, even without
    bees: #77 (portal, worst 4), #188 (cherry, 5), #267 and #287 (golden apple, 12 and 45)."""
    solutions = load_solutions()
    covered = 0
    for lv in daily_levels.values():
        box = horse_box(lv)
        if box is not None:
            covered += 1
            assert solutions[lv["id"]]["worst_score"] == 1 and score(lv, box).total == 1
    assert covered == 205
    assert all(horse_box(daily_levels[day]) is None for day in (77, 188, 267, 287))
    assert solve(level(BASIC, 4), worst=True).walls == ((1, 2), (2, 1), (2, 3), (3, 2))


def test_cached_worst_scores(daily_levels):
    """data/solutions.json: every worst layout rescores to its worst score, which is never above
    the optimum. #132 and #138 (many bees) checked by hand against earlier clingo runs."""
    solutions = load_solutions()
    for lv in daily_levels.values():
        cached = solutions[lv["id"]]
        assert score(lv, cached["worst_walls"]).total == cached["worst_score"] <= cached["score"]
    assert solutions[daily_levels[132]["id"]]["worst_score"] == -25
    assert solutions[daily_levels[138]["id"]]["worst_score"] == -71


@pytest.mark.parametrize("day", DAYS)
def test_solving_from_part_of_the_optimum_keeps_the_optimum(daily_levels, day):
    lv = daily_levels[day]
    optimum = solve(lv)
    half = optimum.walls[: len(optimum.walls) // 2]
    assert solve(lv, walls=half).score == lv["optimal_score"]


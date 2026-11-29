"""Tests for the small-map generator: what a candidate looks like, the acceptance test, copies,
reproducibility, and saving a set the evaluator can play."""
import numpy as np
import pytest

from enclose_horse.baselines import OptimalPolicy
from enclose_horse.evaluation import evaluate
from enclose_horse.game import Board, buildable_tiles
from enclose_horse.generator import (BUDGETS, MAP_BANDS, SOLUTION_BANDS, canonical, generate,
                                     make_candidate, map_features, save, solution_features)
from enclose_horse.levels import load_levels, load_solutions, map_to_grid


@pytest.fixture(scope="module")
def generated():
    return generate(30, size=8, seed=0, workers=1, progress=None)


@pytest.mark.parametrize("size", [8, 9])
def test_candidates_are_plain_square_maps_with_the_horse_off_the_edge(size):
    rng = np.random.default_rng(0)
    for _ in range(50):
        map_str, budget = make_candidate(size, rng)
        grid = map_to_grid(map_str)
        assert grid.shape == (size, size)
        assert set(grid.ravel()) <= {".", "~", "H"} and (grid == "H").sum() == 1
        (r, c), = np.argwhere(grid == "H")
        assert 0 < r < size - 1 and 0 < c < size - 1
        assert BUDGETS[0] <= budget <= BUDGETS[1]


def test_canonical_form_is_shared_by_rotations_and_mirror_images():
    grid = np.array([list(row) for row in ".~..\n..H.\n....\n~~..".split("\n")])
    forms = {canonical("\n".join("".join(row) for row in np.rot90(g, k)))
             for g in (grid, grid[:, ::-1]) for k in range(4)}
    assert len(forms) == 1
    assert canonical(".~..\n..H.\n....\n~...") not in forms


def test_generated_maps_pass_the_acceptance_test(generated):
    """The horse escapes with no walls, the map and solution features are in band (no lakes,
    no "box the horse" answers), the optimal walls are legal and score the optimum, the worst
    enclosure is below it, and no map is a copy of another."""
    levels, solutions, stats = generated
    assert stats["accepted"] == len(levels) == 30
    for level in levels:
        board, entry = Board(level), solutions[level["id"]]
        assert board.score([])[1]
        walls = [tuple(w) for w in entry["walls"]]
        assert len(walls) <= level["budget"] and set(walls) <= buildable_tiles(level)
        assert board.score(walls) == (level["optimal_score"], False) == (entry["score"], False)
        assert entry["worst_score"] < entry["score"]
        features = map_features(level["map"])
        features.update(solution_features(level, walls, entry["score"], entry["worst_score"],
                                          np.random.default_rng(0)))
        for name, (low, high) in {**MAP_BANDS, **SOLUTION_BANDS}.items():
            if name != "random_play":  # random draws differ from the generator's
                assert low <= features[name] <= high, (level["id"], name)
    assert len({canonical(level["map"]) for level in levels}) == len(levels)


def test_same_seed_same_maps(generated):
    levels, _, _ = generated
    again, _, _ = generate(5, size=8, seed=0, workers=1, progress=None)
    assert [lv["map"] for lv in again] == [lv["map"] for lv in levels[:5]]


def test_saved_maps_play_through_the_evaluator(generated, tmp_path):
    levels, solutions, _ = generated
    save(levels[:5], solutions, tmp_path)
    loaded_levels, loaded = load_levels(tmp_path), load_solutions(tmp_path)
    assert [lv["id"] for lv in loaded_levels] == [lv["id"] for lv in levels[:5]]
    results = evaluate(OptimalPolicy(loaded), loaded_levels, solutions=loaded)
    assert (results["normalized"] == 100).all()

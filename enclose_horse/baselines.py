"""Baseline policies: no learning, just rules. They give the agents' scores meaning.

All follow the evaluation interface policy(obs, info) -> action (evaluation.py), on
EncloseHorseEnv's compact observation, not the layered one: they read obs["grid"] for the
grid's width.

    RandomPolicy    a uniformly random valid wall at every step: the floor
    RolloutPolicy   look-ahead with random completions: the simple rule an agent should beat
    OptimalPolicy   replays the solver's optimal walls: the ceiling (100 by definition), and a
                    check that the evaluation is wired correctly
"""
import math
import random

import numpy as np

from enclose_horse.game import Board
from enclose_horse.levels import load_solutions


def _valid_tiles(obs, info):
    """The (row, col) of every valid action, and the grid's width (to turn tiles into actions)."""
    cols = obs["grid"].shape[1]
    return [divmod(int(action), cols) for action in np.flatnonzero(info["action_mask"])], cols


class RandomPolicy:
    """A uniformly random valid wall at every step."""

    def __init__(self, seed=0):
        self._rng = np.random.default_rng(seed)

    def __call__(self, obs, info):
        return int(self._rng.choice(np.flatnonzero(info["action_mask"])))


class RolloutPolicy:
    """Look-ahead with random completions: level 1 of Nested Monte Carlo Search (Cazenave 2009).

    At every step, each valid wall is tried: the layout is finished `playouts` times with random
    walls and scored with game.Board. The best complete layout found so far in the episode is
    remembered, and the next wall always comes from it, so the final layout is at least as good
    as the best playout seen. If no playout has enclosed the horse yet, the wall is random.

    It plans with the game's rules at decision time (thousands of scored layouts per level),
    which the RL agents don't: say so when comparing them. Cost per episode is about
    budget x grass tiles x playouts scored layouts.
    """

    def __init__(self, levels, playouts=10, seed=0):
        self.playouts = playouts
        self._levels = {level["id"]: level for level in levels}
        self._boards = {}
        self._rng = random.Random(seed)
        self._best_score, self._best_layout = -math.inf, None

    def __call__(self, obs, info):
        walls = list(info["walls"])
        if not walls:  # a new episode: forget the previous one's best layout
            self._best_score, self._best_layout = -math.inf, None
        board = self._board(info["level_id"])
        tiles, cols = _valid_tiles(obs, info)

        walls_after = info["walls_left"] - 1  # random walls to finish a playout
        repeats = self.playouts if walls_after else 1  # the last wall leaves nothing random
        for tile in tiles:
            others = [t for t in tiles if t != tile]
            for _ in range(repeats):
                layout = walls + [tile] + self._rng.sample(others, walls_after)
                total, escaped = board.score(layout)
                if not escaped and total > self._best_score:
                    self._best_score, self._best_layout = total, layout

        if self._best_layout is None:
            row, col = self._rng.choice(tiles)
        else:  # the best layout contains every wall placed so far, so one is always left
            placed = set(walls)
            row, col = next(tile for tile in self._best_layout if tile not in placed)
        return row * cols + col

    def _board(self, level_id):
        if level_id not in self._boards:
            self._boards[level_id] = Board(self._levels[level_id])
        return self._boards[level_id]


class OptimalPolicy:
    """Replays the optimal walls from levels.load_solutions(), one per step."""

    def __init__(self, solutions=None):
        self._solutions = load_solutions() if solutions is None else solutions

    def __call__(self, obs, info):
        placed = set(info["walls"])
        row, col = next(wall for wall in self._solutions[info["level_id"]]["walls"]
                        if wall not in placed)
        return row * obs["grid"].shape[1] + col

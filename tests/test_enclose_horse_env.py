"""Tests for EncloseHorseEnv (both reward types) and the LayeredObservation wrapper.

Grouped by what they cover: construction and spaces, actions and the mask, observations,
reset, step, the Gymnasium checker, rendering, the wrapper, and the reward types. Each test's docstring says what
it checks. Most tests use one env over all 290 daily levels, padded to 23x23, because padding
and non-square maps are where coordinate bugs hide.
"""
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from enclose_horse.envs import EncloseHorseEnv
from enclose_horse.envs.enclose_horse_env import (
    DEFAULT_LEVEL_ID,
    ESCAPE_VALUE,
    NORMALIZED_ESCAPE_VALUE,
    TILE_CODES,
)
from enclose_horse.game import buildable_tiles, score
from enclose_horse.levels import WALL, load_level, load_levels, load_solutions
from enclose_horse.wrappers import LayeredObservation
from enclose_horse.wrappers.layered_observation import (
    LAYER_NAMES,
    N_LAYERS,
    ON_BOARD_LAYER,
    REACHABLE_LAYER,
    WALLS_LEFT_LAYER,
)

# A hand-made level: the horse in a 3x3 field whose only exit is the gap at (4, 2).
# A test level needs at least the keys the env reads: map, budget, id, optimal_score.
BASIC = {
    "id": "basic", "name": "basic", "type": "test", "number": 0, "budget": 1, "optimal_score": 9,
    "map": "~~~~~\n~...~\n~.H.~\n~...~\n~~.~~",
}

PORTAL_LEVEL_ID = "MZLyz3"  # daily #268: 11x11, two portal pairs


@pytest.fixture(scope="module")
def all_levels():
    return load_levels()


@pytest.fixture(scope="module")
def padded_env(all_levels):
    """One env over every daily level, so every grid is padded to (23, 23)."""
    return EncloseHorseEnv(all_levels)


def play_masked(env, info):
    """Finish the current episode with random valid actions; return the last step's results."""
    terminated = False
    while not terminated:
        action = env.action_space.sample(mask=info["action_mask"])
        obs, reward, terminated, truncated, info = env.step(action)
    return obs, reward, terminated, truncated, info


# --------------------------------------------------------------------------- construction

def test_single_level_is_not_padded():
    """The default env (#212, 9x9, budget 8): grid shape (9, 9), 81 actions, walls_left
    Discrete(9)."""
    env = EncloseHorseEnv()
    assert env.shape == (9, 9)
    assert env.observation_space["grid"].shape == (9, 9)
    assert env.action_space.n == 81
    assert env.observation_space["walls_left"].n == 9


def test_levels_are_padded_to_the_largest(all_levels, padded_env):
    """With every level, the grid is (23, 23). A max_shape smaller than some level raises
    ValueError; a larger one pads even a single level."""
    assert padded_env.shape == (23, 23)
    assert padded_env.observation_space["grid"].shape == (23, 23)
    assert padded_env.action_space.n == 23 * 23
    assert padded_env.observation_space["walls_left"].n == 31  # largest budget is 30
    with pytest.raises(ValueError):
        EncloseHorseEnv(all_levels, max_shape=(20, 20))
    assert EncloseHorseEnv(BASIC, max_shape=(6, 6), reward="raw").shape == (6, 6)


# --------------------------------------------------------------------------- actions and the mask

def test_action_and_tile_round_trip(padded_env):
    """tile_to_action and _action_to_tile invert each other on every tile of a padded env,
    and give plain ints."""
    cols = padded_env.shape[1]
    for action in range(padded_env.action_space.n):
        row, col = padded_env._action_to_tile(np.int64(action))  # numpy input, like sample()
        assert type(row) is int and type(col) is int
        assert (row, col) == divmod(action, cols)
        assert padded_env.tile_to_action(row, col) == action


def test_mask_allows_only_free_grass(padded_env):
    """After reset the mask has one 1 per grass tile. Each wall removes exactly its own tile.
    After the last wall the mask is all zeros. Padding tiles are never 1."""
    env = padded_env
    env.action_space.seed(0)
    level = load_level(DEFAULT_LEVEL_ID)  # #212: 9x9, inside the 23x23 grid
    _, info = env.reset(options={"level_id": level["id"]})
    mask = info["action_mask"]

    assert mask.dtype == np.int8 and mask.shape == (env.action_space.n,)
    assert {env._action_to_tile(a) for a in np.flatnonzero(mask)} == buildable_tiles(level)
    padded = mask.reshape(env.shape)
    assert not padded[9:, :].any() and not padded[:, 9:].any()

    terminated = False
    while not terminated:
        action = env.action_space.sample(mask=mask)
        _, _, terminated, _, info = env.step(action)
        if not terminated:
            assert list(np.flatnonzero(info["action_mask"] != mask)) == [action]
        mask = info["action_mask"]
    assert not mask.any()


# --------------------------------------------------------------------------- observation

def test_observation_matches_the_space_and_is_a_copy(padded_env):
    """observation_space.contains(obs) after reset and after every step. An observation kept
    from an earlier step doesn't change when later walls are placed."""
    env = padded_env
    env.action_space.seed(1)
    first, info = env.reset(seed=1)
    first_grid = first["grid"].copy()
    assert env.observation_space.contains(first)

    terminated = False
    while not terminated:
        obs, _, terminated, _, info = env.step(env.action_space.sample(mask=info["action_mask"]))
        assert env.observation_space.contains(obs)
        assert obs["walls_left"] == info["walls_left"]

    assert np.array_equal(first["grid"], first_grid)  # untouched by the later walls
    assert (obs["grid"] == TILE_CODES[WALL]).sum() == len(info["walls"])


def test_reachable_matches_the_scorer(padded_env, all_levels):
    """On every level, obs["reachable"] marks exactly game.score()'s reachable tiles: on the
    empty board, and after the optimal walls (where it is the pen)."""
    solutions = load_solutions()

    def marked(obs):
        return {(int(r), int(c)) for r, c in zip(*np.nonzero(obs["reachable"]))}

    for level in all_levels:
        obs, _ = padded_env.reset(options={"level_id": level["id"]})
        assert marked(obs) == score(level, []).reachable, level["id"]
        walls = solutions[level["id"]]["walls"]
        for row, col in walls:
            obs, *_ = padded_env.step(padded_env.tile_to_action(row, col))
        assert marked(obs) == score(level, walls).reachable, level["id"]


# --------------------------------------------------------------------------- reset

def test_reset_plays_the_requested_level(padded_env, all_levels):
    """options={"level_id": ...} gives that level (info["level_id"]) on an empty board with
    the full budget; an unknown id raises."""
    for level in all_levels[::29]:  # a spread of 10 levels
        obs, info = padded_env.reset(options={"level_id": level["id"]})
        assert info["level_id"] == level["id"]
        assert obs["walls_left"] == level["budget"]
        assert info["walls"] == () and not info["invalid_action"]
    with pytest.raises(ValueError):
        padded_env.reset(options={"level_id": "not-a-level"})


def level_sequence(env, seed, n=20):
    """Level ids of n episodes: one reset with the seed, then n - 1 unseeded resets."""
    ids = [env.reset(seed=seed)[1]["level_id"]]
    ids += [env.reset()[1]["level_id"] for _ in range(n - 1)]
    return ids


def test_same_seed_gives_the_same_levels(padded_env, all_levels):
    """Two envs over all levels, reset with the same seeds, draw the same level ids. A
    different seed gives a different sequence."""
    other = EncloseHorseEnv(all_levels)
    assert level_sequence(padded_env, seed=0) == level_sequence(other, seed=0)
    assert level_sequence(padded_env, seed=1) != level_sequence(other, seed=0)


# --------------------------------------------------------------------------- step

def test_episode_lasts_exactly_the_budget(padded_env, all_levels):
    """With masked random actions, every episode ends after `budget` steps; the reward is 0.0
    before the last step and truncated is always False."""
    budgets = {level["id"]: level["budget"] for level in all_levels}
    env = padded_env
    env.action_space.seed(2)
    for episode in range(50):
        _, info = env.reset(seed=episode)
        steps, terminated = 0, False
        while not terminated:
            _, reward, terminated, truncated, info = env.step(
                env.action_space.sample(mask=info["action_mask"]))
            steps += 1
            assert truncated is False and info["invalid_action"] is False
            assert isinstance(reward, float)
            if not terminated:
                assert reward == 0.0
        assert steps == budgets[info["level_id"]]


def test_replaying_the_optimum_gives_the_optimal_score(all_levels):
    """For every level, placing its walls from data/solutions.json (through tile_to_action)
    gives a raw final reward and info["score"] equal to the level's optimal_score.

    This proves the env, Board and the coordinates agree on all 290 levels, including the
    padded width and the non-square maps."""
    env = EncloseHorseEnv(all_levels, reward="raw")
    solutions = load_solutions()
    for level in all_levels:
        env.reset(options={"level_id": level["id"]})
        walls = solutions[level["id"]]["walls"]
        for i, (row, col) in enumerate(walls):
            _, reward, terminated, _, info = env.step(env.tile_to_action(row, col))
            assert terminated == (i == len(walls) - 1), level["id"]
        assert reward == level["optimal_score"], level["id"]
        assert info["score"] == level["optimal_score"] and not info["escaped"], level["id"]


def test_escape_gives_the_escape_value():
    """On BASIC with the raw reward, a wall that leaves the gap at (4, 2) open ends with
    ESCAPE_VALUE; a wall on (4, 2) ends with 9."""
    env = EncloseHorseEnv(BASIC, reward="raw")
    env.reset(seed=0)
    _, reward, terminated, _, info = env.step(env.tile_to_action(1, 1))
    assert terminated and reward == ESCAPE_VALUE
    assert info["escaped"] and info["score"] == 0 and not info["invalid_action"]

    env.reset(seed=0)
    _, reward, terminated, _, info = env.step(env.tile_to_action(4, 2))
    assert terminated and reward == 9.0 and not info["escaped"]


@pytest.mark.parametrize("tiles", [
    [(0, 0)],          # water
    [(2, 2)],          # the horse
    [(1, 1), (1, 1)],  # a tile that already has a wall
    [(5, 5)],          # padding
], ids=["water", "horse", "existing wall", "padding"])
def test_invalid_action_ends_the_episode(tiles):
    """Water, the horse, an existing wall and padding all count as invalid actions: the episode
    terminates with the escape value, nothing is placed, and info["invalid_action"] is True."""
    # Raw reward; row 5 and column 5 are padding.
    env = EncloseHorseEnv(dict(BASIC, budget=2), max_shape=(6, 6), reward="raw")
    _, info = env.reset(seed=0)
    for tile in tiles[:-1]:  # valid set-up moves, if any
        _, _, _, _, info = env.step(env.tile_to_action(*tile))
    walls_before = info["walls"]

    _, reward, terminated, truncated, info = env.step(env.tile_to_action(*tiles[-1]))
    assert terminated and not truncated
    assert reward == ESCAPE_VALUE
    assert info["invalid_action"]
    assert info["walls"] == walls_before


# --------------------------------------------------------------------------- Gymnasium checker

def test_check_env_with_padding(all_levels):
    """check_env passes on an env over all levels (the registered ID is covered by
    tests/test_envs.py)."""
    check_env(EncloseHorseEnv(all_levels))


# --------------------------------------------------------------------------- rendering

def test_render_rgb_array():
    """With render_mode="rgb_array", render() returns a uint8 (height, width, 3) array, and a
    frame after placing a wall differs from the one before. Without a render mode, None."""
    assert EncloseHorseEnv().render() is None

    env = EncloseHorseEnv(render_mode="rgb_array")
    _, info = env.reset(seed=0)
    before = env.render()
    assert before.dtype == np.uint8 and before.ndim == 3 and before.shape[2] == 3

    env.step(int(np.flatnonzero(info["action_mask"])[0]))  # the first valid tile
    after = env.render()
    assert after.shape == before.shape and not np.array_equal(before, after)
    env.close()


# --------------------------------------------------------------------------- LayeredObservation

def test_layered_observation():
    """On a plain map (#212, 9x9, padded to 16x16): the wrapped observation is in its space
    with 7 layers; every on-board tile is 1 in exactly one tile layer (grass, wall, water,
    horse); padding is 0 on every layer; a placed wall moves a tile from grass to wall; the
    walls-left layer drops by 1/10 per wall; the reachable layer is the env's "reachable".
    check_env passes on the wrapped env."""
    env = LayeredObservation(EncloseHorseEnv(load_level(DEFAULT_LEVEL_ID), max_shape=(16, 16)))
    obs, info = env.reset(seed=0)
    assert env.observation_space.contains(obs) and obs.shape == (N_LAYERS, 16, 16) == (7, 16, 16)
    assert len(LAYER_NAMES) == N_LAYERS + 1  # the last name is the moves-only steps-left layer

    on_board = obs[ON_BOARD_LAYER] == 1
    assert on_board.sum() == 9 * 9
    assert np.array_equal(obs[:ON_BOARD_LAYER].sum(axis=0), on_board.astype(np.float32))
    assert not obs[:, ~on_board].any()  # padding: 0 on every layer
    assert obs[3].sum() == 1  # one horse

    before = obs[WALLS_LEFT_LAYER][on_board]
    action = int(env.action_space.sample(mask=info["action_mask"]))
    obs, *_ = env.step(action)
    row, col = divmod(action, 16)
    assert obs[0, row, col] == 0 and obs[1, row, col] == 1  # grass -> wall
    after = obs[WALLS_LEFT_LAYER][on_board]
    assert np.allclose(before - after, 1 / 10)
    assert np.array_equal(obs[REACHABLE_LAYER], env.unwrapped._get_obs()["reachable"])

    check_env(env)


def test_layered_observation_refuses_items_and_portals(all_levels):
    """Levels with items or portals have no layers here: the wrapper raises ValueError."""
    for level_id in (PORTAL_LEVEL_ID, "vMCeK1"):  # #268 (portals), #222 (bees)
        level = next(lv for lv in all_levels if lv["id"] == level_id)
        env = LayeredObservation(EncloseHorseEnv(level), max_walls=30)
        with pytest.raises(ValueError):
            env.reset(seed=0)


# --------------------------------------------------------------------------- reward types

# A corridor from the horse to the edge: one wall pens 1, 2 or 3 tiles (worst 1, optimum 3).
CORRIDOR = {
    "id": "corridor", "name": "corridor", "type": "test", "number": 0, "budget": 1,
    "optimal_score": 3, "map": "~~~~~\n~H...\n~~~~~",
}


@pytest.mark.parametrize("tile, raw, normalized", [
    ((1, 4), 3, 100.0),
    ((1, 3), 2, 50.0),
    ((1, 2), 1, 0.0),
], ids=["optimum", "middle", "worst pen"])
def test_normalized_and_raw_reward_on_a_corridor(tile, raw, normalized):
    """The default reward is the normalised score, reward="raw" the game's score; info["score"]
    is the raw score either way."""
    for reward_type, expected in (("normalized", normalized), ("raw", raw)):
        env = EncloseHorseEnv(CORRIDOR, reward=reward_type,
                              solutions={"corridor": {"worst_score": 1}})
        env.reset(seed=0)
        _, reward, terminated, _, info = env.step(env.tile_to_action(*tile))
        assert terminated and reward == expected and info["score"] == raw


def test_normalized_reward_escape_and_invalid_action():
    """An escape and an invalid action both end with NORMALIZED_ESCAPE_VALUE (-10); on BASIC
    the only pen is both the worst and the optimum, so it scores 100. check_env passes."""
    env = EncloseHorseEnv(BASIC, solutions={"basic": {"worst_score": 9}})
    env.reset(seed=0)
    _, reward, _, _, info = env.step(env.tile_to_action(1, 1))
    assert reward == NORMALIZED_ESCAPE_VALUE == -10.0 and info["escaped"]

    env.reset(seed=0)
    _, reward, terminated, _, info = env.step(env.tile_to_action(0, 0))  # water
    assert terminated and reward == NORMALIZED_ESCAPE_VALUE and info["invalid_action"]

    env.reset(seed=0)
    _, reward, _, _, _ = env.step(env.tile_to_action(4, 2))
    assert reward == 100.0

    check_env(env)


def test_normalized_reward_gives_100_for_every_optimum(padded_env, all_levels):
    """With the default reward, replaying each level's optimal walls gives 0 on every step but
    the last, then 100."""
    solutions = load_solutions()
    for level in all_levels:
        padded_env.reset(options={"level_id": level["id"]})
        rewards = [padded_env.step(padded_env.tile_to_action(row, col))[1]
                   for row, col in solutions[level["id"]]["walls"]]
        assert rewards[:-1] == [0.0] * (len(rewards) - 1) and rewards[-1] == 100.0, level["id"]

def test_reward_type_and_solutions_are_checked():
    """An unknown reward type raises ValueError, and so does the normalised reward on a level
    with no worst score (BASIC isn't in data/solutions.json)."""
    with pytest.raises(ValueError):
        EncloseHorseEnv(BASIC, reward="score")
    with pytest.raises(ValueError):
        EncloseHorseEnv(BASIC)


# --------------------------------------------------------------------------- moves (removals)

def test_without_moves_a_wall_cant_be_removed():
    """The default env is place-only: a wall's tile is masked, acting on it ends the episode
    as an invalid action, and the observation has no steps left."""
    env = EncloseHorseEnv(load_level(DEFAULT_LEVEL_ID))
    obs, info = env.reset(seed=0)
    assert "steps_left" not in obs and info["steps_left"] == 8
    action = int(env.action_space.sample(mask=info["action_mask"]))
    _, _, _, _, info = env.step(action)
    assert info["action_mask"][action] == 0
    _, reward, terminated, _, info = env.step(action)
    assert terminated and info["invalid_action"] and reward == NORMALIZED_ESCAPE_VALUE


def test_moves_remove_walls_and_keep_the_reward():
    """With moves=0.5 on #212 (budget 8): 8 + 2 * 4 = 16 steps. A wrong wall can be taken back
    (the wall returns to the budget); after the 8 optimal walls, lifting and putting back a wall
    spends the spare steps. Every reward is 0 but the last, which is 100 for the optimal layout,
    exactly as without moves; the episode ends after exactly 16 steps."""
    level = load_level(DEFAULT_LEVEL_ID)
    optimal = [tuple(w) for w in load_solutions()[DEFAULT_LEVEL_ID]["walls"]]
    env = EncloseHorseEnv(level, moves=0.5)
    obs, info = env.reset(seed=0)
    assert obs["steps_left"] == info["steps_left"] == 16 and obs["walls_left"] == 8

    wrong = next(t for t in sorted(buildable_tiles(level)) if t not in optimal)
    actions = [env.tile_to_action(*wrong)] * 2  # place it, then take it back
    actions += [env.tile_to_action(*w) for w in optimal]
    actions += [env.tile_to_action(*optimal[0])] * 6  # lift and put back, three times
    rewards = []
    for i, action in enumerate(actions):
        obs, reward, terminated, _, info = env.step(action)
        rewards.append(reward)
        assert terminated == (i == len(actions) - 1) and not info["invalid_action"]
        if i == 0:
            assert info["walls_left"] == 7 and info["action_mask"][action] == 1  # removable
        if i == 1:
            assert info["walls_left"] == 8 and wrong not in info["walls"]
    assert rewards[:-1] == [0.0] * 15 and rewards[-1] == 100.0
    assert sorted(info["walls"]) == sorted(optimal) and info["steps_left"] == 0
    assert not info["action_mask"].any()


def test_moves_round_down_and_are_checked():
    """K = int(moves * budget): a budget of 1 gets no move with moves=0.5. A negative moves
    raises ValueError."""
    env = EncloseHorseEnv(CORRIDOR, moves=0.5, solutions={"corridor": {"worst_score": 1}})
    obs, _ = env.reset(seed=0)
    assert obs["steps_left"] == 1
    with pytest.raises(ValueError):
        EncloseHorseEnv(CORRIDOR, moves=-1, solutions={"corridor": {"worst_score": 1}})


def test_moves_pass_check_env_and_add_a_steps_left_layer():
    """With moves the env and the layered observation pass check_env; the wrapper adds an
    eighth layer, steps left / 20 (a budget of 10 with moves=0.5) on every on-board tile."""
    env = EncloseHorseEnv(load_level(DEFAULT_LEVEL_ID), moves=0.5, max_shape=(16, 16))
    check_env(env)
    wrapped = LayeredObservation(env)
    obs, _ = wrapped.reset(seed=0)
    assert obs.shape == (N_LAYERS + 1, 16, 16) and wrapped.observation_space.contains(obs)
    on_board = obs[ON_BOARD_LAYER] == 1
    assert np.allclose(obs[N_LAYERS][on_board], 16 / 20) and not obs[N_LAYERS][~on_board].any()
    check_env(wrapped)


# --------------------------------------------------------------------------- improvement reward

def test_improvement_rewards_add_up_to_the_end_only_reward():
    """The improvement reward only spreads the end-only reward over the steps. Playing the same
    actions on #212 (mostly optimal tiles, so pens close and, with moves, open again; one
    episode cut short by an invalid action), with and without moves, an episode's improvement
    rewards add up to its end-only reward + 10 (the horse starts free, a value of -10), and
    info["score"] is the same."""
    level = load_level(DEFAULT_LEVEL_ID)
    rng = np.random.default_rng(0)
    enclosed = 0
    for moves in (0.0, 0.5):
        envs = [EncloseHorseEnv(level, moves=moves, improvement=improvement)
                for improvement in (False, True)]
        optimal = {envs[0].tile_to_action(r, c)
                   for r, c in load_solutions()[DEFAULT_LEVEL_ID]["walls"]}
        for episode in range(30):
            infos = [env.reset(seed=episode)[1] for env in envs]
            totals, terminated, step = [0.0, 0.0], False, 0
            while not terminated:
                valid = np.flatnonzero(infos[0]["action_mask"])
                preferred = [a for a in valid if a in optimal]
                if episode == 0 and step == 3:
                    action = int(np.flatnonzero(infos[0]["action_mask"] == 0)[0])  # invalid
                elif preferred and rng.random() < 0.95:
                    action = int(rng.choice(preferred))
                else:
                    action = int(rng.choice(valid))
                for i, env in enumerate(envs):
                    _, reward, terminated, _, infos[i] = env.step(action)
                    totals[i] += reward
                step += 1
            assert totals[1] == pytest.approx(totals[0] + 10)
            assert infos[0]["score"] == infos[1]["score"]
            enclosed += not infos[0]["escaped"]
    assert enclosed > 10


def test_improvement_reward_pays_when_the_pen_closes_and_takes_it_back():
    """On #212 with moves=0.5, placing the optimal walls earns 0 while the horse can escape,
    and at least 10 for the wall that closes a pen; the 8 walls earn 110 in all (from -10 to
    the optimum's 100). Lifting a wall of the optimum costs (any pen left would be larger than
    the optimum), and putting it back earns the same amount. The env passes check_env."""
    level = load_level(DEFAULT_LEVEL_ID)
    walls = [tuple(w) for w in load_solutions()[DEFAULT_LEVEL_ID]["walls"]]
    env = EncloseHorseEnv(level, moves=0.5, improvement=True)
    env.reset(seed=0)
    actions = [env.tile_to_action(*w) for w in walls] + [env.tile_to_action(*walls[0])] * 8
    rewards, escaped = [], []
    for action in actions:
        _, reward, terminated, _, info = env.step(action)
        rewards.append(reward)
        escaped.append(info["escaped"])
    closing = escaped.index(False)
    assert rewards[:closing] == [0.0] * closing and rewards[closing] >= 10
    assert sum(rewards[:8]) == pytest.approx(110.0) and terminated
    for lift, put_back in zip(rewards[8::2], rewards[9::2]):
        assert lift <= 0 and lift == -put_back
    check_env(EncloseHorseEnv(level, improvement=True))

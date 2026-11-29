"""Measure any policy on any list of levels, the same way every time.

A policy is any function policy(obs, info) -> action. It sees exactly what an agent sees in
training: the observation (after the wrapper, if one is given) and info, which carries the
action mask (info["action_mask"]), the level id and the walls placed so far.

Each episode gets a normalised score from 0 to 100:
    100   the level's optimal score
      0   the level's worst enclosure (the lowest score that still encloses the horse),
          and also any escape or invalid action
This puts every level on the same scale, including those whose optimum is negative (#132).
Escapes and invalid actions are also counted separately.
"""
import pandas as pd

from enclose_horse.envs import EncloseHorseEnv
from enclose_horse.game import normalized_score  # also imported from here by other modules
from enclose_horse.levels import BEES, CHERRY, GOLDEN_APPLE, load_solutions, map_to_grid, portal_pairs


def level_features(level):
    """Columns that describe a level, for grouping results by difficulty.

    "kind", from easiest to hardest: "plain" (no items, no portals), "items" (cherries,
    golden apples or bees, no portals) or "portals" (at least one portal pair).
    """
    grid = map_to_grid(level["map"])
    rows, cols = grid.shape
    items = {name: bool((grid == symbol).any())
             for name, symbol in [("cherry", CHERRY), ("golden_apple", GOLDEN_APPLE), ("bees", BEES)]}
    portals = bool(portal_pairs(grid))
    kind = "portals" if portals else "items" if any(items.values()) else "plain"
    return {
        "level_id": level["id"],
        "number": level.get("number"),
        "rows": rows,
        "cols": cols,
        "budget": level["budget"],
        "kind": kind,
        **{f"has_{name}": present for name, present in items.items()},
        "has_portal": portals,
    }


def evaluate(policy, levels, episodes=1, solutions=None, max_shape=None, wrapper=None, seed=0,
             moves=0.0):
    """Play every level `episodes` times with `policy`.

    Args:
        policy: a function (obs, info) -> action.
        levels: list of level dicts, e.g. levels.load_split("test").
        episodes: episodes per level: 1 for a deterministic policy, more for a random one.
        solutions: levels.load_solutions() of the folder the levels come from, for each level's
            worst score. None means data/ (the real levels).
        max_shape: passed to EncloseHorseEnv. Use (SIZE_CAP, SIZE_CAP) for the deep agent.
        wrapper: optional function env -> wrapped env, e.g. LayeredObservation.
        seed: seeds the env once, before the first episode.
        moves: passed to EncloseHorseEnv: extra moves as a share of the budget (0: place only).

    Returns:
        A pandas DataFrame with one row per episode: level_features() plus "episode",
        "optimal_score", "worst_score", "score" (the game's score of the final layout),
        "escaped", "invalid_action", "normalized" (0-100) and "steps".
    """
    solutions = load_solutions() if solutions is None else solutions
    env = EncloseHorseEnv(levels, max_shape=max_shape, solutions=solutions, moves=moves)
    if wrapper is not None:
        env = wrapper(env)
    env.reset(seed=seed)

    rows = []
    for level in levels:
        features = level_features(level)
        optimal, worst = level["optimal_score"], solutions[level["id"]]["worst_score"]
        for episode in range(episodes):
            obs, info = env.reset(options={"level_id": level["id"]})
            done, steps = False, 0
            while not done:
                obs, _, terminated, truncated, info = env.step(policy(obs, info))
                done, steps = terminated or truncated, steps + 1

            failed = info["escaped"] or info["invalid_action"]
            rows.append({
                **features,
                "episode": episode,
                "optimal_score": optimal,
                "worst_score": worst,
                "score": info["score"],
                "escaped": info["escaped"],
                "invalid_action": info["invalid_action"],
                "normalized": 0.0 if failed else normalized_score(info["score"], optimal, worst),
                "steps": steps,
            })
    env.close()
    return pd.DataFrame(rows)


def summarize(results, by=None):
    """The numbers for the report: one overall row, or one row per group.

    Args:
        results: the DataFrame returned by evaluate().
        by: None, or a column (or list of columns) to group by, e.g. "kind".

    Returns:
        A DataFrame with, per row: "levels", "episodes", the "mean", "median" and "std" of the
        normalised score across levels (each level's episodes are averaged first, so every
        level weighs the same), and, as % of episodes, "optimal_rate" (scored 100),
        "escape_rate" and "invalid_rate".
    """
    def table(df):
        per_level = df.groupby("level_id")["normalized"].mean()
        return pd.Series({
            "levels": len(per_level),
            "episodes": len(df),
            "mean": per_level.mean(),
            "median": per_level.median(),
            "std": per_level.std(ddof=0),
            "optimal_rate": 100 * (df["normalized"] == 100).mean(),
            "escape_rate": 100 * df["escaped"].mean(),
            "invalid_rate": 100 * df["invalid_action"].mean(),
        })

    if by is None:
        summary = pd.DataFrame({"all": table(results)}).T
    else:
        groups = [by] if isinstance(by, str) else list(by)
        tables = {key[0] if len(groups) == 1 else key: table(df)
                  for key, df in results.groupby(groups)}
        summary = pd.DataFrame(tables).T
        summary.index.name = groups[0] if len(groups) == 1 else None
    return summary.astype({"levels": int, "episodes": int})

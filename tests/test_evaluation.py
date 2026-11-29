"""Tests for the level splits, the evaluation tool and the baselines."""
import pandas as pd
import pytest

from enclose_horse.baselines import OptimalPolicy, RandomPolicy, RolloutPolicy
from enclose_horse.evaluation import evaluate, normalized_score, summarize
from enclose_horse.levels import VALIDATION_IDS, fits, load_split


@pytest.fixture(scope="module")
def validation():
    return load_split("validation")


@pytest.fixture(scope="module")
def test_levels():
    return load_split("test")


# --------------------------------------------------------------------------- splits

def test_splits(validation, test_levels):
    """Validation is #212; test is the other 209 levels that fit 16x16; they don't overlap.
    Raising the cap only adds test levels."""
    assert [lv["id"] for lv in validation] == list(VALIDATION_IDS)
    assert len(test_levels) == 209 and all(fits(lv) for lv in test_levels)
    assert not {lv["id"] for lv in test_levels} & set(VALIDATION_IDS)
    assert len(load_split("test", cap=23)) == 289
    with pytest.raises(ValueError):
        load_split("train")


# --------------------------------------------------------------------------- metric

def test_normalized_score():
    """Worst enclosure 0, optimum 100, linear in between, also with a negative optimum (#132)."""
    assert normalized_score(26, optimal=26, worst=1) == 100
    assert normalized_score(1, optimal=26, worst=1) == 0
    assert normalized_score(-14, optimal=-3, worst=-25) == 50
    assert normalized_score(5, optimal=5, worst=5) == 100


def test_summary_weighs_every_level_equally():
    """A level with two episodes counts once in the mean; rates are per episode."""
    results = pd.DataFrame({
        "level_id": ["a", "a", "b"], "kind": ["plain", "plain", "items"],
        "normalized": [100.0, 100.0, 0.0], "escaped": [False, False, True],
        "invalid_action": [False, False, False],
    })
    overall = summarize(results).loc["all"]
    assert (overall["levels"], overall["episodes"], overall["mean"]) == (2, 3, 50)
    assert overall["escape_rate"] == pytest.approx(100 / 3)
    assert summarize(results, by="kind").loc["plain", "mean"] == 100


# --------------------------------------------------------------------------- evaluation + baselines

def test_optimal_policy_scores_100(validation, test_levels):
    """Replaying the optimum through the evaluator gives 100 everywhere: the metric, the worst
    scores and the action numbering are wired together correctly."""
    results = evaluate(OptimalPolicy(), validation + test_levels[::10])
    assert (results["normalized"] == 100).all() and not results["escaped"].any()


def test_random_policy_is_reproducible(validation):
    """Same seed, same results; escapes score 0; every score is within 0-100."""
    first = evaluate(RandomPolicy(seed=0), validation, episodes=30)
    assert first.equals(evaluate(RandomPolicy(seed=0), validation, episodes=30))
    assert len(first) == 30 and first["normalized"].between(0, 100).all()
    assert (first.loc[first["escaped"], "normalized"] == 0).all()


def test_rollout_policy_beats_random(validation):
    """On #212 the rollout baseline encloses the horse and beats the best of 30 random episodes."""
    rollout = evaluate(RolloutPolicy(validation, playouts=5, seed=0), validation)
    random_best = evaluate(RandomPolicy(seed=0), validation, episodes=30)["normalized"].max()
    assert not rollout["escaped"].any()
    assert rollout["normalized"].iloc[0] > random_best

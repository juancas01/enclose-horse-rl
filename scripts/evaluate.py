"""Evaluate a baseline policy on a split of the generated small maps (or of the real levels),
print the table and save it.

The results go to runs/eval/<policy>-generated<size>-<split>/ (or runs/eval/<policy>-<split>/
for the real levels): results.csv (one row per episode), summary.csv (overall and by kind of
level) and config.json (the arguments). The metric is the normalised score, 0-100
(enclose_horse/evaluation.py).

Usage (the report's baselines: random and rollout on the 8x8 test maps):
    python scripts/evaluate.py --policy random --generated 8 --split test
    python scripts/evaluate.py --policy rollout --generated 8 --split test
    python scripts/evaluate.py --policy optimal --generated 8   # a wiring check: prints 100
    python scripts/evaluate.py --policy rollout --split test    # the real daily levels
"""
import argparse
import json
import time
from pathlib import Path

import pandas as pd

from enclose_horse.baselines import OptimalPolicy, RandomPolicy, RolloutPolicy
from enclose_horse.evaluation import evaluate, summarize
from enclose_horse.generator import load_generated
from enclose_horse.levels import SIZE_CAP, load_solutions, load_split

RUNS_DIR = Path(__file__).resolve().parents[1] / "runs" / "eval"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", required=True, choices=["random", "rollout", "optimal"])
    parser.add_argument("--split", default="test", choices=["train", "validation", "test"],
                        help="train exists for generated maps only")
    parser.add_argument("--episodes", type=int, default=1, help="per level")
    parser.add_argument("--playouts", type=int, default=10, help="rollout policy only")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--cap", type=int, default=SIZE_CAP, help="real levels: largest rows/cols")
    parser.add_argument("--generated", type=int, help="size: the generated maps of that size")
    args = parser.parse_args()

    if args.generated:
        levels, solutions = load_generated(args.generated, args.split)
        label = f"generated{args.generated}-{args.split}"
    else:
        levels, solutions, label = load_split(args.split, cap=args.cap), load_solutions(), args.split
    if args.policy == "random":
        policy = RandomPolicy(args.seed)
    elif args.policy == "rollout":
        policy = RolloutPolicy(levels, playouts=args.playouts, seed=args.seed)
    else:
        policy = OptimalPolicy(solutions)

    start = time.perf_counter()
    results = evaluate(policy, levels, episodes=args.episodes, solutions=solutions, seed=args.seed)
    elapsed = time.perf_counter() - start
    summary = pd.concat([summarize(results), summarize(results, by="kind")])

    out = RUNS_DIR / f"{args.policy}-{label}"
    out.mkdir(parents=True, exist_ok=True)
    results.to_csv(out / "results.csv", index=False)
    summary.to_csv(out / "summary.csv")
    (out / "config.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")

    print(f"{args.policy} on {label} ({len(levels)} levels, {elapsed:.0f}s)")
    print(summary.round(1).to_string())
    print(f"saved to {out}")


if __name__ == "__main__":
    main()

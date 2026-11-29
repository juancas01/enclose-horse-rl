"""Solve every saved level and store its optimal and worst walls in data/solutions.json.

Each level is solved from an empty board with game.solve(), once for the best layout and once
for the worst one that still encloses the horse (worst=True, the 0 of the normalised score).
The script checks that the solver's score equals the optimal score published by the game, that
score() agrees with both layouts, and that both were proven, and reports every level where that
fails. Re-run it after scraping new levels. Load the results with levels.load_solutions().

solve_time is machine-dependent and noisy with several threads; treat it as a rough
measure of how hard a level is.

Usage:
    python scripts/solve_levels.py
    python scripts/solve_levels.py --threads 8 --time-limit 120
"""
import argparse
import json
import statistics
from pathlib import Path

from enclose_horse.game import score, solve
from enclose_horse.levels import DATA_DIR, load_levels


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DATA_DIR)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--time-limit", type=float, default=None, help="seconds per level")
    args = parser.parse_args()

    levels = load_levels(args.data)
    solutions, problems = {}, []
    for i, level in enumerate(levels, 1):
        label = f"{level['type']} #{level['number']} {level['id']}"
        try:
            solution = solve(level, time_limit=args.time_limit, threads=args.threads)
            worst = solve(level, time_limit=args.time_limit, threads=args.threads, worst=True)
        except TimeoutError as error:
            problems.append(f"{label}: {error}")
            continue
        if solution is None:
            problems.append(f"{label}: no layout encloses the horse")
            continue

        rescored = score(level, solution.walls).total
        if not (solution.optimal and solution.score == level["optimal_score"] == rescored):
            problems.append(f"{label}: solver {solution.score} (optimal={solution.optimal}), "
                            f"published {level['optimal_score']}, score() {rescored}")
        if not (worst.optimal and worst.score == score(level, worst.walls).total):
            problems.append(f"{label}: worst {worst.score} not proven or not rescored")
        solutions[level["id"]] = {
            "score": solution.score,
            "optimal": solution.optimal,
            "walls": [list(wall) for wall in solution.walls],
            "solve_time": round(solution.solve_time, 3),
            "worst_score": worst.score,
            "worst_walls": [list(wall) for wall in worst.walls],
        }
        print(f"[{i}/{len(levels)}] {label}: score {solution.score}, worst {worst.score} "
              f"in {solution.solve_time + worst.solve_time:.2f}s")

    lines = [f"{json.dumps(level_id)}: {json.dumps(entry)}" for level_id, entry in solutions.items()]
    (args.data / "solutions.json").write_text("{\n" + ",\n".join(lines) + "\n}\n", encoding="utf-8")

    times = [entry["solve_time"] for entry in solutions.values()]
    print(f"solved {len(solutions)}/{len(levels)} levels in {sum(times):.0f}s "
          f"(median {statistics.median(times):.2f}s, max {max(times):.2f}s)")
    print(f"{len(problems)} problems")
    for problem in problems:
        print(f"  {problem}")


if __name__ == "__main__":
    main()

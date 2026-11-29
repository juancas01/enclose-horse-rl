"""Generate the small plain maps of the main experiment: data/generated/<size>x<size>/<split>/.

One run of enclose_horse/generator.py makes every map, none a copy of another (rotations and
mirror images included), and splits them in order: the first --test maps are the test set, the
next --validation the validation set, and the rest the training pool. Training on N maps uses
the first N of the pool (scripts/train_dqn_generated.py --maps N), so smaller training sets are
part of the larger ones. The same --seed always gives the same maps, so data/generated/ is
git-ignored: re-run this to rebuild it.

Usage:
    python scripts/generate_levels.py              # 8x8: 10,000 train, 200 validation, 500 test
    python scripts/generate_levels.py --size 9
"""
import argparse
import time

from enclose_horse.generator import GENERATED_DIR, SIZE, SIZES, TIME_LIMIT, generate, save


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, default=SIZE, choices=SIZES, help="rows and columns")
    parser.add_argument("--train", type=int, default=10000, help="maps in the training pool")
    parser.add_argument("--validation", type=int, default=200)
    parser.add_argument("--test", type=int, default=500)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=None, help="default: one per CPU")
    parser.add_argument("--time-limit", type=float, default=TIME_LIMIT, help="seconds per solve")
    args = parser.parse_args()

    total = args.test + args.validation + args.train
    start, shown = time.perf_counter(), [0]

    def progress(line):  # one line per ~10% of the maps
        accepted = int(line.split("/")[0])
        if accepted >= shown[0] + max(1, total // 10) or accepted == total:
            shown[0] = accepted
            print(f"{line} ({time.perf_counter() - start:.0f}s)", flush=True)

    levels, solutions, stats = generate(total, size=args.size, seed=args.seed,
                                        workers=args.workers, time_limit=args.time_limit,
                                        progress=progress)
    elapsed = round(time.perf_counter() - start)
    splits = {"test": levels[:args.test],
              "validation": levels[args.test:args.test + args.validation],
              "train": levels[args.test + args.validation:]}
    out = GENERATED_DIR / f"{args.size}x{args.size}"
    for name, maps in splits.items():
        save(maps, solutions, out / name,
             config={**vars(args), "split": name, "maps": len(maps), "seconds": elapsed, **stats})
        print(f"  {name:10s} {len(maps):5d} maps")
    print(f"accepted {stats['accepted']} of {stats['candidates']} candidates in {elapsed}s")
    print("rejected by:", ", ".join(f"{k} {v}" for k, v in stats["rejected"].items()))
    print(f"saved to {out}")


if __name__ == "__main__":
    main()

"""Train one DQN on N small generated maps and test it on maps it never saw (the main experiment).

The DQN is the one of enclose_horse/agents/dqn.py, on maps of data/generated/<size>x<size>/
(scripts/generate_levels.py). Every episode plays a map drawn at random from the first --maps
maps of the training pool, so a smaller training set is part of a larger one. Every EVAL_EVERY
steps the greedy policy plays every validation map; the network with the best mean normalised
score there is kept as policy_best.pth. At the end that network plays training maps (up to
FINAL_TRAIN_MAPS), the validation maps and the test maps.

The experiment varies --maps: with few maps the agent can memorise their answers; the test
score against the number of training maps shows when it starts to generalise.

The network is ConvQNetwork (fully convolutional, so any grid size) on LayeredObservation's 7
layers, and the agent plays with the reachable mask (walls only where the horse can reach, until
it is enclosed), in training and in every evaluation. The grid is the maps' own size (8x8).
PyTorch uses --threads threads (default 4): on these small grids more threads only add overhead.

--moves M lets the agent take walls back (EncloseHorseEnv(moves=M)): a map with budget B lasts
B + 2K steps, K = int(M * B) moves, and an action on a wall removes it. The reward is the same,
the layout after the last step is scored, and the observation gains a steps-left layer. Every
evaluation plays with the same moves.

--improvement trains with the improvement reward (EncloseHorseEnv(improvement=True)): every
step earns the change in the layout's value (its normalised score, or -10 while the horse can
escape) instead of one reward at the end. The episode's rewards add up to the final normalised
score + 10, so the logged returns are 10 above the scores; evaluation only reads the score.

Training stops after --steps environment steps or --hours of wall-clock time, whichever comes
first. The networks and the history are saved at every evaluation.

Usage (the report's runs: --maps 10, 100, 1000 or 10000, --seed 42, 1, 2, 3 or 4, 2M steps):
    python scripts/train_dqn_generated.py --maps 1000 --seed 1 --steps 2000000
    python scripts/train_dqn_generated.py --maps 1000 --seed 1 --steps 2000000 --moves 0.5
    python scripts/train_dqn_generated.py --maps 1000 --seed 1 --steps 2000000 --improvement
    python scripts/train_dqn_generated.py --maps 1000 --seed 1 --steps 2000000 --moves 0.5 --improvement
    python scripts/train_dqn_generated.py --smoke               # tiny run to check that it works

Output files, in runs/dqn_generated/<size>x<size>/maps<N>-seed<seed>[-movesM][-improvement]
[-steps<millions>M, when --steps isn't 1M]/:
    policy.pth, policy_best.pth   last network; network with the best validation score
    history.npz                   per training episode: map id, return, normalised score,
                                  escaped, environment steps at its end; per evaluation:
                                  (steps, episodes, mean normalised score, escape rate); losses
    learning_curve.png            training and validation scores against environment steps
    results_<split>.csv           the best network, one row per map (evaluation.evaluate) on
                                  train, validation and test
    summary.csv                   evaluation.summarize of each split
    config.json                   the settings and the results
"""
import argparse
import json
import random
import time
from collections import deque
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from enclose_horse.agents.dqn import (
    ConvQNetwork,
    DQNPolicy,
    epsilon_greedy,
    load_q_network,
    make_env,
    reachable_mask,
    save_weights,
    train_step,
)
from enclose_horse.evaluation import evaluate, summarize
from enclose_horse.game import normalized_score
from enclose_horse.generator import SIZE, SIZES, load_generated
from enclose_horse.wrappers import LayeredObservation

matplotlib.use("Agg")  # no window: save the figure to a file
from matplotlib import pyplot as plt  # noqa: E402

RUNS_DIR = Path(__file__).resolve().parents[1] / "runs" / "dqn_generated"

# Training configuration
TOTAL_STEPS = 1000000            # environment steps (--steps); --hours may stop the run earlier
GAMMA = 1.0
LEARNING_RATE = 0.0001
BATCH_SIZE = 64
BUFFER_SIZE = 40000
MIN_BUFFER = 5000
TRAIN_FREQ = 4
TARGET_UPDATE_STEPS = 500
GRAD_CLIP = 10.0

# Epsilon-greedy exploration schedule (linear in the number of environment steps)
EPSILON_MAX = 1.0
EPSILON_MIN = 0.05
EPSILON_DECAY_FRACTION = 0.1     # of the run's steps

EVAL_EVERY = 20000               # environment steps between two validation evaluations
LOG_EVERY = 10000                # environment steps between two progress lines
FINAL_TRAIN_MAPS = 500           # training maps played in the final evaluation (the first ones)
HOURS = 24.0
SEED = 42
THREADS = 4                      # PyTorch threads (--threads); fastest on 8x8 in a benchmark


def greedy_results(q_net, levels, solutions, device, shape, moves):
    """The greedy policy (with the reachable mask) on each map once (evaluate's DataFrame)."""
    return evaluate(DQNPolicy(q_net, device, use_reachable_mask=True), levels,
                    solutions=solutions, max_shape=shape, wrapper=LayeredObservation,
                    moves=moves)


def save_learning_curve(scores, episode_steps, evaluations, path, title):
    window = 1000
    plt.figure(figsize=(9, 5))
    if len(scores) >= window:
        rolling = np.convolve(np.array(scores), np.ones(window) / window, mode="valid")
        plt.plot(np.array(episode_steps)[window - 1:], rolling,
                 label=f"Training maps, rolling average ({window} episodes, with exploration)")
    if evaluations:
        steps, _, means, _ = zip(*evaluations)
        plt.plot(steps, means, "o-", markersize=3, label="Validation maps, greedy policy")
    plt.xlabel("Environment steps")
    plt.ylabel("Normalised score (escape = 0, optimal = 100)")
    plt.ylim(-5, 105)
    plt.title(title)
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()


def main():
    global MIN_BUFFER, EVAL_EVERY, LOG_EVERY, FINAL_TRAIN_MAPS

    parser = argparse.ArgumentParser()
    parser.add_argument("--maps", type=int, default=10000, help="training maps (the first N)")
    parser.add_argument("--size", type=int, default=SIZE, choices=SIZES, help="map size")
    parser.add_argument("--moves", type=float, default=0.0,
                        help="moves (take a wall back) as a share of the budget (try 0.5)")
    parser.add_argument("--improvement", action="store_true",
                        help="improvement reward: the change in the layout's value every step")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--steps", type=int, default=TOTAL_STEPS, help="environment steps")
    parser.add_argument("--hours", type=float, default=HOURS, help="wall-clock limit")
    parser.add_argument("--threads", type=int, default=THREADS, help="PyTorch threads")
    parser.add_argument("--smoke", action="store_true", help="tiny run to check that it works")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    if args.smoke:
        args.steps, MIN_BUFFER, FINAL_TRAIN_MAPS = 3000, 500, 20
        EVAL_EVERY, LOG_EVERY = 1000, 500
        print("SMOKE TEST: tiny run, the results are meaningless", flush=True)
    epsilon_decay_steps = EPSILON_DECAY_FRACTION * args.steps
    shape = (args.size, args.size)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    # Maps: train on the first --maps of the pool, select the network on the validation maps,
    # test once at the end.
    pool, train_solutions = load_generated(args.size, "train")
    if not 1 <= args.maps <= len(pool):
        raise SystemExit(f"--maps must be between 1 and {len(pool)}")
    train_levels = pool[:args.maps]
    splits = {"train": (train_levels[:FINAL_TRAIN_MAPS], train_solutions),
              "validation": load_generated(args.size, "validation"),
              "test": load_generated(args.size, "test")}
    val_levels, val_solutions = splits["validation"]

    env = make_env(train_levels, train_solutions, max_shape=shape, moves=args.moves,
                   improvement=args.improvement)
    env.action_space.seed(args.seed)
    layers = env.observation_space.shape[0]

    name = (f"{'smoke-' if args.smoke else ''}maps{args.maps}-seed{args.seed}"
            f"{f'-moves{args.moves:g}' if args.moves else ''}"
            f"{'-improvement' if args.improvement else ''}"
            f"{f'-steps{args.steps / 1e6:g}M' if args.steps != TOTAL_STEPS and not args.smoke else ''}")
    out = RUNS_DIR / f"{args.size}x{args.size}" / name
    out.mkdir(parents=True, exist_ok=True)

    print(f"{args.size}x{args.size} maps: training on {len(train_levels)}, validating on "
          f"{len(val_levels)}, testing on {len(splits['test'][0])}", flush=True)
    print("Network: ConvQNetwork; reachable mask", flush=True)
    print("State shape:", env.observation_space.shape, env.observation_space.dtype, flush=True)
    print("Device:", device, "| torch threads:", torch.get_num_threads(), flush=True)
    print(f"Moves: {args.moves:g} x budget; "
          f"reward: {'improvement' if args.improvement else 'end-only'}", flush=True)
    print(f"Stops after {args.steps} steps or {args.hours} hours. Saving to {out}", flush=True)

    # Online network: updated by gradient descent
    q_net = ConvQNetwork(env.observation_space.shape).to(device)

    # Target network: supplies stable Bellman targets
    target_net = ConvQNetwork(env.observation_space.shape).to(device)
    target_net.load_state_dict(q_net.state_dict())
    target_net.eval()

    optimizer = torch.optim.Adam(q_net.parameters(), lr=LEARNING_RATE)
    loss_fn = nn.MSELoss()
    replay_buffer = deque(maxlen=BUFFER_SIZE)

    # ------------------------------------------------------------------ training
    level_ids, returns, scores, escaped, episode_steps = [], [], [], [], []
    evaluations = []                 # (steps, episodes, mean normalised score, escape rate)
    losses = []
    total_steps, episode = 0, 0
    best_val = -np.inf
    next_eval, next_log = EVAL_EVERY, LOG_EVERY

    def save_progress():
        save_weights(q_net, out / "policy.pth")
        np.savez(out / "history.npz", level_ids=np.array(level_ids), returns=np.array(returns),
                 scores=np.array(scores), escaped=np.array(escaped),
                 episode_steps=np.array(episode_steps), evaluations=np.array(evaluations),
                 losses=np.array(losses, dtype=np.float32))
        save_learning_curve(scores, episode_steps, evaluations, out / "learning_curve.png",
                            f"DQN on {args.maps} generated {args.size}x{args.size} maps ({name})")

    start_time = time.time()
    while total_steps < args.steps and time.time() - start_time < args.hours * 3600:
        if episode == 0:
            state, info = env.reset(seed=args.seed)
        else:
            state, info = env.reset()

        episode_return = 0.0

        # Episodes always end after the map's `budget` walls (with moves, budget + 2K steps).
        while True:
            fraction = min(total_steps / epsilon_decay_steps, 1.0)
            epsilon = EPSILON_MAX + fraction * (EPSILON_MIN - EPSILON_MAX)
            action = epsilon_greedy(env, q_net, state, reachable_mask(state, info), epsilon,
                                    device)
            next_state, reward, terminated, truncated, info = env.step(action)
            total_steps += 1

            # float16 halves the memory; the mask of s' (the one the agent plays with) is needed
            # for the target's max
            replay_buffer.append((
                state.astype(np.float16),
                action,
                reward,
                next_state.astype(np.float16),
                reachable_mask(next_state, info),
                terminated,
            ))

            if len(replay_buffer) >= MIN_BUFFER and total_steps % TRAIN_FREQ == 0:
                losses.append(train_step(q_net, target_net, optimizer, loss_fn, replay_buffer,
                                         BATCH_SIZE, GAMMA, GRAD_CLIP, device))

            if total_steps % TARGET_UPDATE_STEPS == 0:
                target_net.load_state_dict(q_net.state_dict())

            state = next_state
            episode_return += reward

            if terminated or truncated:
                break

        # The game's normalised score (escapes 0), not the return (+10 with improvement).
        worst = train_solutions[info["level_id"]]["worst_score"]
        level_ids.append(info["level_id"])
        returns.append(episode_return)
        scores.append(0.0 if info["escaped"]
                      else normalized_score(info["score"], info["optimal_score"], worst))
        escaped.append(info["escaped"])
        episode_steps.append(total_steps)
        episode += 1

        if total_steps >= next_eval:
            results = greedy_results(q_net, val_levels, val_solutions, device, shape, args.moves)
            val_mean = float(results["normalized"].mean())
            evaluations.append((total_steps, episode, val_mean,
                                100 * float(results["escaped"].mean())))
            if val_mean > best_val:
                best_val = val_mean
                save_weights(q_net, out / "policy_best.pth")
            save_progress()
            next_eval += EVAL_EVERY

        if total_steps >= next_log:
            elapsed = time.time() - start_time
            print(
                f"Steps {total_steps:8d}: episodes={episode:7d}, "
                f"train score1000={np.mean(scores[-1000:]):5.1f}, "
                f"escapes={100 * np.mean(escaped[-1000:]):3.0f}%, "
                f"val={evaluations[-1][2] if evaluations else float('nan'):5.1f} "
                f"(best {best_val:5.1f}), "
                f"epsilon={epsilon:.3f}, "
                f"loss={np.mean(losses[-1000:]) if losses else float('nan'):7.2f}, "
                f"speed={total_steps / elapsed:.0f} steps/s, "
                f"time={elapsed / 3600:.2f} h",
                flush=True,
            )
            next_log += LOG_EVERY

    training_hours = (time.time() - start_time) / 3600
    print(f"Training time: {training_hours:.2f} hours", flush=True)
    print(f"Environment steps: {total_steps}, episodes: {episode}", flush=True)
    print(f"NN training updates: {len(losses)}", flush=True)
    save_progress()
    if best_val == -np.inf:  # no evaluation happened: keep the last network as the best
        save_weights(q_net, out / "policy_best.pth")
    env.close()

    # ------------------------------------------------------------------ final evaluation
    best_net = load_q_network(out / "policy_best.pth", shape, layers).to(device)
    summaries, report = [], {}
    for split in ("train", "validation", "test"):
        levels, split_solutions = splits[split]
        results = greedy_results(best_net, levels, split_solutions, device, shape, args.moves)
        results.to_csv(out / f"results_{split}.csv", index=False)
        overall = summarize(results)
        summaries.append(overall.assign(split=split))
        report[split] = {"maps": len(levels), "mean": float(overall["mean"].iloc[0]),
                         "escape_rate": float(overall["escape_rate"].iloc[0]),
                         "optimal_rate": float(overall["optimal_rate"].iloc[0])}
        print(f"{split:10s} {len(levels):4d} maps: mean {report[split]['mean']:5.1f}, "
              f"optimal {report[split]['optimal_rate']:5.1f}%, "
              f"escapes {report[split]['escape_rate']:5.1f}%", flush=True)
    pd.concat(summaries).to_csv(out / "summary.csv")

    settings = {key: value for key, value in globals().items()
                if key.isupper() and isinstance(value, (int, float))}
    config = {**vars(args), "device": str(device), **settings,
              "training_hours": round(training_hours, 2), "environment_steps": total_steps,
              "episodes": episode, "best_validation": best_val, "final": report}
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print("Saved to", out, flush=True)


if __name__ == "__main__":
    main()

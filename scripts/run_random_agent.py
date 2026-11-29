"""Sanity check: run a random policy on the EncloseHorse environment.

Actions are sampled among the valid ones (info["action_mask"]). Each episode's final score is
printed next to the level's optimal score.

Usage:
    python scripts/run_random_agent.py --render
    python scripts/run_random_agent.py --episodes 10
"""
import argparse

import gymnasium as gym

import enclose_horse  # noqa: F401  (registers the environments)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", default="enclose_horse/EncloseHorse-v0")
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--render", action="store_true")
    args = parser.parse_args()

    env = gym.make(args.env, render_mode="human" if args.render else None)
    env.action_space.seed(args.seed)  # makes the sampled actions repeatable too
    for episode in range(args.episodes):
        obs, info = env.reset(seed=args.seed + episode)
        done, total_reward, steps = False, 0.0, 0
        while not done:
            action = env.action_space.sample(mask=info["action_mask"])
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            steps += 1
            done = terminated or truncated

        outcome = "escaped" if info["escaped"] else f"score={info['score']}"
        print(f"episode {episode}: steps={steps} return={total_reward} "
              f"| level {info['level_id']} {outcome} optimal={info['optimal_score']}")
    env.close()


if __name__ == "__main__":
    main()

# Enclose the Horse: reinforcement learning on a grid puzzle

A [Gymnasium](https://gymnasium.farama.org) environment for the browser puzzle
[enclose.horse](https://enclose.horse), and a Deep Q-Network (DQN) trained to solve it. The
agent trains on N small generated maps and is tested on 500 maps it never saw, for
N = 10, 100, 1,000 and 10,000, in four setups: placing walls only or also taking them back, and
a reward at the end or at every step. The paper is in [`report/`](report/main.tex).

## The game

A level is a grid of grass, water and a horse. The player places walls on grass tiles, up to the
level's budget. The horse moves up, down, left and right and can't cross water or walls; if it
can reach the edge of the grid it escapes and the score is 0. Otherwise the score is the number
of tiles it can reach (the real levels also have items and portals; the generated maps don't).
The horse never moves while walls are placed: the puzzle is static and deterministic.

## Layout

```
enclose_horse/            the package (pip install -e .)
├── envs/                 EncloseHorseEnv: the game as a Gymnasium environment
├── wrappers/             LayeredObservation: the board as one-hot layers for the network
├── agents/dqn.py         the DQN: convolutional Q-network, masks, update step, policy
├── game.py               the rules: score a wall layout; optimal and worst layouts (clingo)
├── generator.py          the small generated maps: make, check, save, load
├── evaluation.py         evaluate any policy on any maps (normalised score, 0-100)
├── baselines.py          random, rollout and optimal policies
└── levels.py             load, parse and draw levels
scripts/
├── generate_levels.py    build the generated maps -> data/generated/8x8/
├── train_dqn_generated.py  train one DQN -> runs/dqn_generated/8x8/
├── evaluate.py           the baselines -> runs/eval/
├── plot_generated.py     the report's figures of the maps -> figures/generator/
├── run_random_agent.py   a quick check that the environment runs
├── scrape_levels.py      download the real daily levels -> data/levels/
└── solve_levels.py       their optimal and worst layouts -> data/solutions.json
notebooks/main_experiment.ipynb   the results: every number, table and figure of the report
data/                     the 290 real daily levels and their solutions
figures/                  the report's figures
report/                   the paper (LaTeX)
tests/                    pytest
```

The real daily levels are used to check the scorer and the solver against the game's published
optima, and to set the generator's acceptance bands. The agent never trains or tests on them.

## Setup

Python 3.12:

```shell
python -m venv .venv
.venv\Scripts\activate              # Windows; on Linux or macOS: source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
pytest                              # about 20 s
```

## Reproducing the experiment

1. **The maps.** `python scripts/generate_levels.py` makes 10,000 training, 200 validation and
   500 test maps of 8×8 in a few minutes. They are git-ignored: the same seed always gives the
   same maps.
2. **The baselines** on the test maps:
   `python scripts/evaluate.py --policy random --generated 8` and
   `python scripts/evaluate.py --policy rollout --generated 8`.
3. **Training.** One run per number of maps N, setup and seed (80 runs, 2M environment steps each,
   a few hours per run on a CPU):

   ```shell
   python scripts/train_dqn_generated.py --maps N --seed S --steps 2000000                        # plain
   python scripts/train_dqn_generated.py --maps N --seed S --steps 2000000 --improvement          # improvement
   python scripts/train_dqn_generated.py --maps N --seed S --steps 2000000 --moves 0.5            # removal
   python scripts/train_dqn_generated.py --maps N --seed S --steps 2000000 --moves 0.5 --improvement
   ```

   with N in 10, 100, 1000, 10000 and S in 42, 1, 2, 3, 4. Each run saves its networks, its
   training history and its test results in `runs/dqn_generated/8x8/`.
   `python scripts/train_dqn_generated.py --smoke` checks that training works in a minute.
4. **The results.** `notebooks/main_experiment.ipynb` reads the finished runs (it trains
   nothing) and writes the report's tables (`report/tables/`) and figures
   (`figures/main_experiment/`). It is saved with its outputs, so it can be read without the
   runs, which are not in the repository.
5. **The paper.** `cd report` then `latexmk` builds `report/build/main.pdf`.

In code, `gym.make("enclose_horse/EncloseHorse-v0")` plays daily level #212; pass `levels=` to
play others, and see `enclose_horse/envs/enclose_horse_env.py` for the options (`moves`,
`improvement`). Any policy written as `policy(obs, info) -> action` can be measured with
`enclose_horse.evaluation.evaluate`.

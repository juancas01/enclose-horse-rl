"""Deep Q-network (DQN) for EncloseHorseEnv, built like the course's DQN examples (Lesson 11,
03_DQN_Pong_train.py): a Q-network, epsilon-greedy action choice and one training step on a
replay minibatch with a target network.

scripts/train_dqn_generated.py runs the training loop; evaluation.evaluate() plays a trained
network through DQNPolicy. This file holds what they share, so the network is defined once.

What differs from the Pong code, and why:
    action mask     only empty grass tiles can take a wall. epsilon_greedy explores among valid
                    tiles and exploits the best valid one, and the target's max over Q(s', .)
                    skips invalid tiles, so the replay buffer stores the next state's mask.
    network         3x3 convolutions with stride 1 and padding keep the grid whole
                    (Pong's strided 8x8 ones would shrink it to almost nothing); one Q-value per
                    tile comes out, so action a is tile (a // W, a % W) as in the env.
                    ConvQNetwork is fully convolutional, so what it learns in one place carries
                    over to others, and it works on any grid size.
    reachable mask  reachable_mask: walls only where the horse can reach, until it is
                    enclosed. With moves, removing a wall stays allowed.
    observation     LayeredObservation's 7 float layers (wrappers/layered_observation.py), 8
                    with moves (steps left). The replay buffer keeps them as float16, half the
                    memory: the layers only hold 0, 1 and small fractions.
    reward          the env's default: the normalised score of the final layout, -10 on an
                    escape, not the game's raw score.
    discount        GAMMA = 1 in the training script: every episode on a map has the same
                    length (`budget` steps, with moves budget + 2K), so discounting would only
                    weaken the signal that reaches the first walls.
"""
import random

import numpy as np
import torch
import torch.nn as nn

from enclose_horse.envs import EncloseHorseEnv
from enclose_horse.levels import SIZE_CAP
from enclose_horse.wrappers import LayeredObservation
from enclose_horse.wrappers.layered_observation import (
    N_LAYERS,
    ON_BOARD_LAYER,
    REACHABLE_LAYER,
    WALL_LAYER,
)

MAX_SHAPE = (SIZE_CAP, SIZE_CAP)  # every level padded to 16x16, so one network fits all levels
CHANNELS = 32  # filters per convolution (64 is 2.5x slower on CPU)


def make_env(levels, solutions=None, render_mode=None, max_shape=MAX_SHAPE, moves=0.0,
             improvement=False):
    """EncloseHorseEnv padded to max_shape (normalised reward, so the levels' `solutions` are
    needed: None means the real levels'), with the layered observation the network reads.
    `moves` is the env's extra moves as a share of the budget (0: place only), `improvement`
    its improvement reward (False: end-only). Small generated maps use their own size as
    max_shape: ConvQNetwork works on any grid."""
    env = EncloseHorseEnv(levels, max_shape=max_shape, render_mode=render_mode,
                          solutions=solutions, moves=moves, improvement=improvement)
    return LayeredObservation(env)


class ConvQNetwork(nn.Module):
    """Fully convolutional: the same weights give every tile its Q-value (7, H, W) -> H * W.

    A dense output layer would give each tile its own weights, so what it learned about a wall
    in one place wouldn't carry over to another place or another map. Here only convolutions
    turn the layers into one Q-value per tile, like the per-node Q-values of S2V-DQN (Dai et al. 2017) and FINDER (Fan et al. 2020)
    on graphs; a grid is a graph. Convolutions see only the tiles around each tile (11 x 11 after
    five of them), but whether the horse is enclosed and how large its area is belong to the
    whole board. So after the first three, a summary of the board (each feature's mean and max
    over the level's tiles, through a linear layer) is added to every tile, as KataGo does for
    Go (Wu 2019). About 41,000 weights on 7 or 8 layers, against the dense network's 2.2
    million.
    """

    def __init__(self, observation_shape, channels=CHANNELS):
        super().__init__()
        layers = observation_shape[0]
        self.trunk = nn.Sequential(
            nn.Conv2d(layers, channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.board_summary = nn.Linear(2 * channels, channels)
        self.head = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(channels, 1, kernel_size=1),
        )

    def forward(self, state):
        state = state.float()
        on_board = state[:, ON_BOARD_LAYER:ON_BOARD_LAYER + 1]
        features = self.trunk(state) * on_board  # the padding takes no part in the summary
        tiles = on_board.sum(dim=(2, 3)).clamp(min=1)
        board = torch.cat([features.sum(dim=(2, 3)) / tiles, features.amax(dim=(2, 3))], dim=1)
        features = torch.relu(features + self.board_summary(board)[:, :, None, None])
        return self.head(features).flatten(1)


def reachable_mask(state, info):
    """The env's action mask, restricted to the tiles the horse can reach while it can escape.

    A wall on a tile the horse can't reach never changes what it can reach, now or later, so
    before the horse is enclosed such a wall is wasted. Once it is enclosed every valid tile is
    allowed again, so that spare walls can go outside the pen instead of shrinking it. With
    moves, removing a wall (an action on a wall tile) is always allowed. `state` is the layered
    observation (its layers REACHABLE_LAYER and WALL_LAYER), `info` the env's info.
    """
    mask = info["action_mask"]
    if not info["escaped"]:
        return mask
    kept = (state[REACHABLE_LAYER].ravel() > 0) | (state[WALL_LAYER].ravel() > 0)
    restricted = mask & kept
    return restricted if restricted.any() else mask


def greedy_action(q_net, state, mask, device):
    """The valid action with the largest Q-value."""
    state_tensor = torch.as_tensor(state, device=device).unsqueeze(0)
    with torch.no_grad():
        q_values = q_net(state_tensor)[0]
    valid = torch.as_tensor(mask, dtype=torch.bool, device=device)
    return int(q_values.masked_fill(~valid, -torch.inf).argmax().item())


def epsilon_greedy(env, q_net, state, mask, epsilon, device):
    """Choose a random valid action or the valid action with the largest Q-value."""
    if random.random() < epsilon:
        return int(env.action_space.sample(mask=mask))
    return greedy_action(q_net, state, mask, device)


def train_step(q_net, target_net, optimizer, loss_fn, replay_buffer, batch_size, gamma,
               grad_clip, device):
    """Perform one DQN update from a random replay minibatch and return the loss.

    Each replay entry is (state, action, reward, next_state, next_mask, terminated). The target
    is r + gamma * max over the valid actions of Q_target(s', a'), or just r at the end of an
    episode (no step left, so no valid action either).
    """
    batch = random.sample(replay_buffer, batch_size)
    states, actions, rewards, next_states, next_masks, terminated = zip(*batch)

    states = torch.as_tensor(np.array(states), device=device)
    actions = torch.as_tensor(actions, dtype=torch.int64, device=device).unsqueeze(1)
    rewards = torch.as_tensor(rewards, dtype=torch.float32, device=device).unsqueeze(1)
    next_states = torch.as_tensor(np.array(next_states), device=device)
    next_masks = torch.as_tensor(np.array(next_masks), dtype=torch.bool, device=device)
    terminated = torch.as_tensor(terminated, dtype=torch.bool, device=device).unsqueeze(1)

    all_q_values = q_net(states)
    selected_q_values = all_q_values.gather(1, actions)

    with torch.no_grad():
        all_next_q_values = target_net(next_states).masked_fill(~next_masks, -torch.inf)
        max_next_q_values = all_next_q_values.max(dim=1, keepdim=True)[0]
        # At the end of an episode every action is masked (max = -inf): the target is r alone.
        max_next_q_values = torch.where(terminated, 0.0, max_next_q_values)
        targets = rewards + gamma * max_next_q_values

    loss = loss_fn(selected_q_values, targets)

    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(q_net.parameters(), grad_clip)
    optimizer.step()

    return loss.item()


def save_weights(q_net, path):
    """Save CPU copies of the weights, so the file loads on any machine."""
    torch.save({name: w.cpu() for name, w in q_net.state_dict().items()}, path)


def load_q_network(path, shape=MAX_SHAPE, layers=N_LAYERS):
    """Rebuild a saved ConvQNetwork for grids of `shape` and load its weights (on the CPU).
    `layers`: the observation's layers, N_LAYERS + 1 for a network trained with moves."""
    weights = torch.load(path, map_location="cpu", weights_only=True)
    q_net = ConvQNetwork((layers, *shape))
    q_net.load_state_dict(weights)
    q_net.eval()
    return q_net


class DQNPolicy:
    """A trained network as an evaluation policy: policy(obs, info) -> the best valid action.

    Use it with evaluation.evaluate(policy, levels, max_shape=MAX_SHAPE,
    wrapper=LayeredObservation), so it sees the same observation as in training. A network
    trained with the reachable mask should play with it too (use_reachable_mask=True).
    """

    def __init__(self, q_net, device="cpu", use_reachable_mask=False):
        self.q_net = q_net
        self.device = device
        self.use_reachable_mask = use_reachable_mask

    def __call__(self, obs, info):
        mask = reachable_mask(obs, info) if self.use_reachable_mask else info["action_mask"]
        return greedy_action(self.q_net, obs, mask, self.device)

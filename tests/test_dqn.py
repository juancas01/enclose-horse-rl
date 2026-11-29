"""Tests for the DQN pieces: network shapes, saving and loading, masked action choice (with and
without the reachable mask), the masked target, and playing through the
evaluator."""
import random
from collections import deque

import numpy as np
import torch
import torch.nn as nn

from enclose_horse.agents.dqn import (
    ConvQNetwork,
    DQNPolicy,
    epsilon_greedy,
    greedy_action,
    load_q_network,
    make_env,
    reachable_mask,
    save_weights,
    train_step,
)
from enclose_horse.evaluation import evaluate
from enclose_horse.levels import find_level
from enclose_horse.wrappers import LayeredObservation
from enclose_horse.wrappers.layered_observation import REACHABLE_LAYER

LEVEL = find_level(212)


def test_find_level_by_number_or_id():
    assert find_level("212")["id"] == find_level("qI9snB")["id"] == LEVEL["id"]


def test_network_gives_one_q_value_per_tile():
    env = make_env(LEVEL)
    state, _ = env.reset(seed=0)
    q_net = ConvQNetwork(env.observation_space.shape)
    q_values = q_net(torch.as_tensor(np.stack([state, state])))
    assert q_values.shape == (2, env.action_space.n) == (2, 256)
    small = ConvQNetwork((7, 8, 8))(torch.rand(3, 7, 8, 8))  # any grid size
    assert small.shape == (3, 64)


def test_saved_networks_load_back(tmp_path):
    shape = make_env(LEVEL).observation_space.shape
    state = torch.rand(1, *shape)
    q_net = ConvQNetwork(shape)
    save_weights(q_net, tmp_path / "policy.pth")
    loaded = load_q_network(tmp_path / "policy.pth")
    assert torch.allclose(loaded(state), q_net(state))


def test_policy_with_reachable_mask_walls_only_reachable_tiles():
    """Until the horse is enclosed, every wall goes on a tile it can reach."""
    env = make_env(LEVEL)
    policy = DQNPolicy(ConvQNetwork(env.observation_space.shape), use_reachable_mask=True)
    state, info = env.reset(seed=0)
    terminated = False
    while not terminated:
        action = policy(state, info)
        if info["escaped"]:
            assert state[REACHABLE_LAYER].ravel()[action] > 0
        state, _, terminated, _, info = env.step(action)
    results = evaluate(policy, [LEVEL], max_shape=(16, 16), wrapper=LayeredObservation)
    assert not results["invalid_action"].any()


def test_reachable_mask_keeps_removals_and_the_policy_plays_with_moves(tmp_path):
    """With moves, the reachable mask still allows taking back any wall while the horse can
    escape. An untrained 8-layer network plays whole episodes with moves through the evaluator
    (16 steps on #212), and load_q_network rebuilds it with layers=8."""
    env = make_env(LEVEL, moves=0.5)
    state, info = env.reset(seed=0)
    action = int(np.flatnonzero(reachable_mask(state, info))[0])
    state, _, _, _, info = env.step(action)
    assert info["escaped"] and reachable_mask(state, info)[action] == 1  # removable

    q_net = ConvQNetwork(env.observation_space.shape)
    assert env.observation_space.shape[0] == 8
    results = evaluate(DQNPolicy(q_net, use_reachable_mask=True), [LEVEL], max_shape=(16, 16),
                       wrapper=LayeredObservation, moves=0.5)
    assert not results["invalid_action"].any() and results["steps"].iloc[0] == 16
    save_weights(q_net, tmp_path / "policy.pth")
    loaded = load_q_network(tmp_path / "policy.pth", layers=8)
    assert torch.allclose(loaded(torch.as_tensor(state).unsqueeze(0)),
                          q_net(torch.as_tensor(state).unsqueeze(0)))


def test_epsilon_greedy_only_picks_valid_tiles():
    """Random (epsilon 1) and greedy (epsilon 0) choices both respect the mask."""
    env = make_env(LEVEL)
    env.action_space.seed(0)
    random.seed(0)
    state, info = env.reset(seed=0)
    q_net = ConvQNetwork(env.observation_space.shape)
    valid = set(np.flatnonzero(info["action_mask"]))
    for epsilon in (1.0, 0.0):
        for _ in range(50):
            assert epsilon_greedy(env, q_net, state, info["action_mask"], epsilon, "cpu") in valid


def test_target_uses_only_valid_next_tiles_and_stops_at_the_end():
    """Target = r + max over the valid tiles of Q_target(s'), or r alone when terminated.
    train_step returns the loss before its update, so it can be checked by hand."""
    torch.manual_seed(0)
    env = make_env(LEVEL)
    state, info = env.reset(seed=0)
    q_net = ConvQNetwork(env.observation_space.shape)
    target_net = ConvQNetwork(env.observation_space.shape)
    with torch.no_grad():
        next_q = target_net(torch.as_tensor(state).unsqueeze(0))[0]
    only = int(next_q.argmin())  # the single valid next tile: the worst one, not the max
    mask = np.zeros(256, dtype=np.int8)
    mask[only] = 1
    s = state.astype(np.float16)
    buffer = deque([(s, 3, 0.0, s, mask, False), (s, 5, -100.0, s, np.zeros(256, np.int8), True)])

    with torch.no_grad():
        q = q_net(torch.as_tensor(np.array([s, s])))
    expected = ((q[0, 3] - next_q[only]) ** 2 + (q[1, 5] + 100.0) ** 2) / 2
    optimizer = torch.optim.SGD(q_net.parameters(), lr=0.0)
    loss = train_step(q_net, target_net, optimizer, nn.MSELoss(), buffer, 2, 1.0, 10.0, "cpu")
    assert np.isclose(loss, float(expected), rtol=1e-3)


def test_policy_plays_through_the_evaluator():
    """An untrained network still plays only valid walls and gets a normalised score."""
    env = make_env(LEVEL)
    q_net = ConvQNetwork(env.observation_space.shape)
    results = evaluate(DQNPolicy(q_net), [LEVEL], max_shape=(16, 16), wrapper=LayeredObservation)
    assert not results["invalid_action"].any()
    assert 0 <= results["normalized"].iloc[0] <= 100
    state, info = env.reset(seed=0)
    assert info["action_mask"][greedy_action(q_net, state, info["action_mask"], "cpu")] == 1


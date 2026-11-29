import gymnasium as gym
import pytest
from gymnasium.utils.env_checker import check_env

import enclose_horse  # noqa: F401  (registers the environments)

ENV_IDS = ["enclose_horse/EncloseHorse-v0"]


@pytest.mark.parametrize("env_id", ENV_IDS)
def test_env_passes_gymnasium_checker(env_id):
    env = gym.make(env_id)
    check_env(env.unwrapped)
    env.close()

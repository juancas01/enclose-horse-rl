from gymnasium.envs.registration import register

# The game env. No max_episode_steps: a place-only episode always ends on its own (after the
# budget, or on an invalid action), and a TimeLimit would only add truncations.
register(
    id="enclose_horse/EncloseHorse-v0",
    entry_point="enclose_horse.envs:EncloseHorseEnv",
)

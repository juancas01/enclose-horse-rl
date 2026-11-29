"""Turn EncloseHorseEnv's compact observation into one-hot layers for a neural network.

EncloseHorseEnv describes each tile with an integer code (grass 1, wall 2, water 3, horse 4). A
network would read those codes as quantities, as if the horse (4) were "more" than water (3).
This wrapper replaces them with one 0/1 layer per tile type, the image-like input a
convolutional network expects, plus layers for where the map is, how many walls are left and
which tiles the horse can reach.

Plain maps only (grass, water and the horse), the maps the agent trains and is tested on. The
env itself plays every daily level; only this observation refuses items and portals.

With an env that allows moves (EncloseHorseEnv(moves=m), walls can be taken back) an eighth
layer holds the steps left: the board doesn't show how many moves were used, so without it two
identical boards with different time left would look the same.
"""
import gymnasium as gym
import numpy as np
from gymnasium import spaces
from matplotlib import pyplot as plt

from enclose_horse.envs.enclose_horse_env import PADDING_CODE, TILE_CODES
from enclose_horse.levels import GRASS, HORSE, WALL, WATER

MAX_WALLS = 10  # the walls-left layer's divisor: the largest budget of the generated maps

# Layer layout (see the class docstring).
TILE_LAYER_SYMBOLS = (GRASS, WALL, WATER, HORSE)  # layers 0-3, one per tile type
WALL_LAYER = TILE_LAYER_SYMBOLS.index(WALL)
ON_BOARD_LAYER = 4
WALLS_LEFT_LAYER = 5
REACHABLE_LAYER = 6
N_LAYERS = 7  # without moves
STEPS_LEFT_LAYER = 7  # with moves only: N_LAYERS + 1 layers
LAYER_NAMES = ("grass", "wall", "water", "horse", "on board", "walls left", "reachable",
               "steps left")
_LARGEST_PLAIN_CODE = max(TILE_CODES[symbol] for symbol in TILE_LAYER_SYMBOLS)


class LayeredObservation(gym.ObservationWrapper):
    """One float32 layer per tile type, plus on-board, walls-left and reachable layers.

    Every on-board tile is 1 in exactly one of the tile layers; padding is 0 on every layer.
    Actions, rewards and info pass through unchanged, including info["action_mask"].

    Observation space: Box(0, 1, (7, H, W), float32), channels first (PyTorch's order), or
    (8, H, W) with moves:
        0-3  grass (empty), wall (placed by the agent), water, horse
        4    on board: 1 on the map's tiles, 0 on padding. On a map that fills the grid it is
             all ones, and still useful: the convolutions pad with zeros, so a constant layer
             is what tells them where the grid's edge is, where the horse escapes
        5    walls left / max_walls, on every on-board tile
        6    reachable: 1 on the tiles the horse can reach past the walls placed so far
        7    with moves only: steps left / max_steps, on every on-board tile
    """

    def __init__(self, env, max_walls=MAX_WALLS):
        """Wrap an env and define the layered observation space.

        Args:
            env: an EncloseHorseEnv, possibly already wrapped, whose levels are plain maps.
            max_walls: the divisor of the walls-left layer. A fixed number, not the level's
                budget, so the same count looks the same on every level. With moves, the
                steps-left layer's divisor is the steps a budget of max_walls gets, for the
                same reason.

        Raises:
            TypeError: if the env's observation isn't EncloseHorseEnv's compact Dict.
            ValueError: if the env's walls left can exceed max_walls, which would push the
                walls-left layer above 1 and out of the observation space.
        """
        super().__init__(env)
        space = env.observation_space
        if not (isinstance(space, spaces.Dict) and isinstance(space["grid"], spaces.Box)
                and isinstance(space["walls_left"], spaces.Discrete)
                and isinstance(space["reachable"], spaces.Box)):
            raise TypeError("LayeredObservation expects EncloseHorseEnv's Dict observation")
        grid_space, walls_left_space = space["grid"], space["walls_left"]
        if walls_left_space.n - 1 > max_walls:
            raise ValueError(f"budgets up to {walls_left_space.n - 1} exceed max_walls={max_walls}")
        self.max_walls = max_walls
        self.moves = "steps_left" in space.spaces
        if self.moves:
            self.max_steps = max_walls + 2 * int(env.unwrapped.moves * max_walls)

        # The codes the tile layers look for, shaped (layers, 1, 1) so that comparing them with
        # a (H, W) grid broadcasts to (layers, H, W) in one numpy operation.
        self._tile_codes = np.array([TILE_CODES[s] for s in TILE_LAYER_SYMBOLS]).reshape(-1, 1, 1)

        rows, cols = grid_space.shape
        self._layers_shape = (N_LAYERS + self.moves, rows, cols)
        self.observation_space = spaces.Box(0.0, 1.0, shape=self._layers_shape, dtype=np.float32)

    def observation(self, obs):
        """Turn one compact observation into its layers.

        Args:
            obs: {"grid": int8 (H, W), "walls_left": int, "reachable": int8 (H, W)}, and
                "steps_left": int with moves.

        Returns:
            A float32 array (7, H, W), or (8, H, W) with moves, with values in [0, 1],
            matching observation_space.

        Raises:
            ValueError: if the map has items or portals (codes this observation has no layer
                for).
        """
        grid = obs["grid"]
        if grid.max() > _LARGEST_PLAIN_CODE:
            raise ValueError("LayeredObservation takes plain maps only (grass, water, horse): "
                             "this one has items or portals")
        layers = np.empty(self._layers_shape, dtype=np.float32)
        layers[:ON_BOARD_LAYER] = grid == self._tile_codes  # one-hot, all tile types at once
        on_board = grid != PADDING_CODE
        layers[ON_BOARD_LAYER] = on_board
        layers[WALLS_LEFT_LAYER] = on_board * (obs["walls_left"] / self.max_walls)
        layers[REACHABLE_LAYER] = obs["reachable"]
        if self.moves:
            layers[STEPS_LEFT_LAYER] = on_board * (obs["steps_left"] / self.max_steps)
        return layers


def plot_layers(state, mask=None, title=None, axes=None):
    """Draw every layer of one layered observation side by side, and the action mask if given
    (a flat 0/1 array, as info["action_mask"]). Draws on `axes` (one per panel) if given, else
    on a new figure. Returns the figure."""
    panels = len(state) + (mask is not None)
    new_figure = axes is None
    if new_figure:
        fig, axes = plt.subplots(1, panels, figsize=(2.2 * panels, 2.6))
    else:
        fig = axes[0].figure
    for ax, layer, name in zip(axes, state, LAYER_NAMES):
        ax.imshow(layer, cmap="gray", vmin=0, vmax=1)
        ax.set_title(name, fontsize=9)
    if mask is not None:
        ax = axes[-1]
        ax.imshow(np.asarray(mask).reshape(state.shape[1:]), cmap="Greens", vmin=0, vmax=1)
        ax.set_title(f"valid actions ({int(np.sum(mask))})", fontsize=9)
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    if title:
        fig.suptitle(title, fontsize=10)
    if new_figure:
        fig.tight_layout()
    return fig

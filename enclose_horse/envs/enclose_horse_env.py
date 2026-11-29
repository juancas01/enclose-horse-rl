"""The enclose.horse puzzle as a Gymnasium environment (place-only, or with removals: moves).

The game: a level is a grid of grass, water, a horse and optional items and portals. The
player places walls on grass, up to the level's budget, to pen the horse in. If the horse can
still reach the edge of the grid it escapes; otherwise the score is the size of the pen plus
item bonuses.

How the environment maps onto the game:
    episode       one level, starting from an empty board with the full budget
    action        place one wall, chosen as a flat index over the grid's tiles
    action mask   which tiles can take a wall right now (empty grass, while walls are left)
    observation   the grid as integer codes, the number of walls left, and the tiles the horse
                  can reach past the walls placed so far
    reward        0 until the last wall; then, if the horse is enclosed, the layout's
                  normalised score (0 for the level's worst enclosure, 100 for its optimum;
                  reward="raw": the game's score), or the escape value if it can escape
                  (NORMALIZED_ESCAPE_VALUE, -10; reward="raw": ESCAPE_VALUE, -100)
    improvement   optional (improvement=True): every step earns the change in the layout's
                  value instead, the value being what the end-only reward above would give
                  that layout; the rewards add up to the same final reward, less the empty
                  board's value
    moves         optional (moves=m): an action on a wall removes it and gives it back, and a
                  level with budget B lasts B + 2K steps, K = int(m * B) (the extra steps are
                  K moves: take a wall away, put it down elsewhere). The reward doesn't change:
                  the layout after the last step is scored
    episode end   when the budget is spent (with moves: after B + 2K steps), or at once on an
                  invalid (masked) action

One env can hold many levels; reset() then draws one per episode. All levels are padded to
one shared grid shape, with each level in the top-left corner, so a tile has the same
(row, col) in the level, in the observation and in game.Board. The rules themselves live in
game.Board; this file never re-implements them.

The methods appear in the order an episode uses them: construction, actions and the mask,
observation and info, reset, step, then rendering.
"""
from dataclasses import dataclass

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from enclose_horse.game import Board, normalized_score, score
from enclose_horse.levels import (
    BEES,
    CHERRY,
    GOLDEN_APPLE,
    GRASS,
    HORSE,
    WALL,
    WATER,
    load_level,
    load_solutions,
    map_to_grid,
    plot_level,
    portal_pairs,
)

# The level played when no levels are given: daily #212, 9x9, budget 8, optimum 26.
DEFAULT_LEVEL_ID = "qI9snB"

# Integer code of each tile in the observation grid. The one-hot layers of
# wrappers.LayeredObservation follow this order.
PADDING_CODE = 0  # outside the level, in the padded part of the grid
TILE_CODES = {GRASS: 1, WALL: 2, WATER: 3, HORSE: 4, CHERRY: 5, GOLDEN_APPLE: 6, BEES: 7}
FIRST_PORTAL_CODE = 8  # portal pair k, in levels.portal_pairs() order, is FIRST_PORTAL_CODE + k
MAX_PORTAL_PAIRS = 6  # most pairs on any daily level
N_CODES = FIRST_PORTAL_CODE + MAX_PORTAL_PAIRS

# Reward types. "normalized", the default: the final reward is the normalised score of
# game.normalized_score, so every level runs from 0 (its worst enclosure) to 100 (its optimum).
# "raw": the game's own score.
REWARDS = ("normalized", "raw")

# Final reward when the horse can escape. Both are below every enclosure ("raw": on the 290
# daily levels; "normalized": every pen scores at least 0), so any pen beats an escape. The game
# itself shows 0 for an escape; info["score"] keeps that convention.
NORMALIZED_ESCAPE_VALUE = -10.0
ESCAPE_VALUE = -100.0  # reward="raw"

# Rendering: inches per tile and for the title line (at matplotlib's default 100 dpi), and the
# colour used to shade the enclosed tiles, like the site's gold cells.
TILE_INCHES = 0.4
TITLE_INCHES = 0.35
PEN_COLOR = "#f1c40f"


@dataclass(frozen=True)
class PreparedLevel:
    """Everything about one level that stays fixed during an episode, computed once.

    Built by EncloseHorseEnv._prepare_level when the env is created, so that reset() and step()
    never parse a map.

    Attributes:
        level: the level dict itself (levels.load_level format).
        board: its game.Board, which does all the scoring.
        grid: int8 code grid of the env's padded shape, PADDING_CODE outside the level.
        buildable: flat bool array of length H * W, True only on plain grass tiles.
        escape_value: the final reward if the horse escapes on this level.
        worst_score: the level's worst enclosure, for the normalised reward (None for "raw").
        steps: the episode's length: the budget, plus two per move with moves > 0.
    """

    level: dict
    board: Board
    grid: np.ndarray
    buildable: np.ndarray
    escape_value: float
    worst_score: float | None
    steps: int


class EncloseHorseEnv(gym.Env):
    """Place walls to pen the horse in.

    (H, W) is the padded shape shared by all the env's levels: `max_shape`, or by default the
    most rows and the most columns among the levels, so a single level is not padded at all.

    Action space: Discrete(H * W). Action a places a wall on the tile (a // W, a % W); with
    moves > 0, an action on a tile that has a wall removes it instead.
    Observation space: Dict with
        "grid"        Box(0, N_CODES - 1, (H, W), int8), one code per tile (TILE_CODES)
        "walls_left"  Discrete(largest budget among the levels + 1)
        "reachable"   Box(0, 1, (H, W), int8), 1 on the tiles the horse can reach past the
                      walls placed so far (game.Board.reachable), 0 elsewhere and on padding
        "steps_left"  only with moves > 0: Discrete(longest episode + 1), the steps still to
                      play (the board doesn't show how many moves were used)

    Episode state (set by reset, changed by step):
        _level           the PreparedLevel being played
        _walls           list of (row, col) walls standing, in the order they were placed
        _wall_mask       flat bool array of length H * W, True where a wall stands
        _walls_left      walls still available
        _steps_left      steps still to play (the walls left, without moves)
        _invalid_action  True if the last step's action was invalid
        _value          the layout's value, _layout_value() (only with improvement)
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 4}

    def __init__(self, levels=None, max_shape=None, render_mode=None, reward="normalized",
                 solutions=None, moves=0.0, improvement=False):
        """Create the env: prepare every level and define the spaces.

        Args:
            levels: one level dict (levels.load_level format), a list of them, or None for
                the default level DEFAULT_LEVEL_ID. With one level every episode plays it;
                with several, reset() draws one per episode. Each level needs at least the
                keys "id", "map", "budget" and "optimal_score".
            max_shape: (H, W) to pad every level to, or None for the smallest shape that fits
                all of `levels`.
            render_mode: None, "human" (a window) or "rgb_array" (frames as arrays).
            reward: "normalized" (the default) or "raw", see REWARDS.
            solutions: levels.load_solutions() of the folder the levels come from, for each
                level's worst score (normalised reward only). None means data/ (the real
                levels); generated maps need their own (generator.load_generated).
            moves: m >= 0, extra moves as a share of the budget (0, the default: place only).
                With m > 0 a level with budget B gets K = int(m * B) moves (m = 0.5: half the
                budget, rounded down) and lasts exactly B + 2K steps: a move is two steps,
                taking a wall away and putting it down. B + 2K, not a multiple of B, so that
                an episode can always end with every wall down (all optimal layouts use the
                whole budget). An action on a wall removes it; a finished agent can spend
                spare steps lifting a wall and putting it back. The reward is unchanged: 0,
                then the score of the layout after the last step.
            improvement: False (the default) for the end-only reward above; True for the
                improvement reward: every step earns the layout's value after it minus its
                value before, where a layout's value (_layout_value) is the reward the
                end-only version would give it as the final layout: the pen's normalised
                score, or the escape value while the horse can escape. An episode's rewards
                add up to the end-only reward minus the empty board's value (-10 when the
                horse starts free, as on every generated map), so the best layouts don't
                change: it is potential-based shaping (Ng et al. 1999) with the layout's value
                as the potential. The wall that closes a pen earns its value + 10, a wall
                inside it loses the tiles it takes, and with moves, lifting a wall of the pen
                costs what closing it earned.

        Raises:
            ValueError: if `levels` is empty, `reward` is unknown, moves is negative, a level doesn't fit in max_shape, two levels share an id, or a level
                can't be prepared (see _prepare_level).
        """
        if reward not in REWARDS:
            raise ValueError(f"reward must be one of {REWARDS}, not {reward!r}")
        if moves < 0:
            raise ValueError(f"moves must be >= 0, not {moves}")
        self.reward = reward
        self.moves = float(moves)
        self.improvement = bool(improvement)
        if reward == "normalized" and solutions is None:
            solutions = load_solutions()
        self._solutions = solutions

        # --- Normalise `levels` to a non-empty list of level dicts.
        if levels is None:
            levels = [load_level(DEFAULT_LEVEL_ID)]
        elif isinstance(levels, dict):
            levels = [levels]
        else:
            levels = list(levels)
        if not levels:
            raise ValueError("levels must contain at least one level")

        # --- Padded shape: the most rows and the most columns among the levels, unless given.
        # A level that doesn't fit in max_shape is rejected by _prepare_level.
        if max_shape is None:
            shapes = [map_to_grid(level["map"]).shape for level in levels]
            self.shape = (max(rows for rows, _ in shapes), max(cols for _, cols in shapes))
        else:
            self.shape = (int(max_shape[0]), int(max_shape[1]))

        # --- Precompute every level once, so reset() and step() never parse a map.
        self._levels = [self._prepare_level(level) for level in levels]
        self._levels_by_id = {prepared.level["id"]: prepared for prepared in self._levels}
        if len(self._levels_by_id) != len(self._levels):
            raise ValueError("level ids must be unique (reset(options) looks levels up by id)")

        # --- Spaces. They must match exactly what _get_obs returns and what step accepts.
        rows, cols = self.shape
        max_budget = max(level["budget"] for level in levels)
        self._n_actions = rows * cols
        self.action_space = spaces.Discrete(self._n_actions)
        observation_spaces = {
            "grid": spaces.Box(0, N_CODES - 1, shape=(rows, cols), dtype=np.int8),
            "walls_left": spaces.Discrete(max_budget + 1),
            "reachable": spaces.Box(0, 1, shape=(rows, cols), dtype=np.int8),
        }
        if self.moves:
            max_steps = max(prepared.steps for prepared in self._levels)
            observation_spaces["steps_left"] = spaces.Discrete(max_steps + 1)
        self.observation_space = spaces.Dict(observation_spaces)

        assert render_mode is None or render_mode in self.metadata["render_modes"]
        self.render_mode = render_mode
        # Rendering resources, created on first use: the off-screen canvas, which holds the
        # figure (both modes), and the pygame window and clock ("human" only).
        self._canvas = None
        self._window = None
        self._clock = None

    def _prepare_level(self, level):
        """Precompute everything about one level that stays fixed during an episode.

        Called once per level from __init__, after self.shape is known.

        Args:
            level: a level dict.

        Returns:
            A PreparedLevel: the level dict, its game.Board, its int8 code grid (shape
            self.shape, PADDING_CODE outside the level), its flat buildable mask (True only on
            plain grass), its escape value and its worst score.

        Raises:
            ValueError: if the level doesn't fit in self.shape, has more than
                MAX_PORTAL_PAIRS portal pairs, contains an unknown symbol, has no worst score
                in the solutions (normalised reward), or its escape value isn't below the
                reward of its optimum.
        """
        symbols = map_to_grid(level["map"])  # (rows, cols) array of one-character strings
        rows, cols = symbols.shape
        if rows > self.shape[0] or cols > self.shape[1]:
            raise ValueError(f"level {level['id']} is {rows}x{cols}, larger than {self.shape}")
        pairs = portal_pairs(symbols)
        if len(pairs) > MAX_PORTAL_PAIRS:
            raise ValueError(f"level {level['id']} has {len(pairs)} portal pairs, "
                             f"more than {MAX_PORTAL_PAIRS}")

        # --- Code grid: start all padding, then write the level into the top-left corner.
        grid = np.full(self.shape, PADDING_CODE, dtype=np.int8)
        on_board = grid[:rows, :cols]  # a view: writing to it writes into `grid`
        for symbol, code in TILE_CODES.items():
            on_board[symbols == symbol] = code
        for k, tiles in enumerate(pairs.values()):  # pair k gets code FIRST_PORTAL_CODE + k
            for r, c in tiles:
                grid[r, c] = FIRST_PORTAL_CODE + k
        if (on_board == PADDING_CODE).any():  # a symbol with no code would look like padding
            unknown = sorted(set(symbols[on_board == PADDING_CODE]))
            raise ValueError(f"level {level['id']} has unknown symbols {unknown}")

        worst_score = None
        if self.reward == "normalized":
            if level["id"] not in self._solutions:
                raise ValueError(f"no worst score for level {level['id']}: pass the solutions "
                                 "of its folder, or use reward='raw'")
            worst_score = self._solutions[level["id"]]["worst_score"]

        prepared = PreparedLevel(
            level=level,
            board=Board(level),  # also rejects maps with pre-placed walls (W)
            grid=grid,
            buildable=(grid == TILE_CODES[GRASS]).ravel(),  # padding and other tiles: False
            escape_value=self._escape_value(level),
            worst_score=worst_score,
            steps=level["budget"] + 2 * int(self.moves * level["budget"]),
        )
        if prepared.escape_value >= self._pen_reward(prepared, level["optimal_score"]):
            raise ValueError(f"escaping would beat the optimum of level {level['id']}")
        return prepared

    def _escape_value(self, level):
        """The final reward when the horse can still reach the edge.

        A method rather than a constant so that a per-level value (for example one that
        depends on the number of bees) can replace it without touching the rest of the env.

        Args:
            level: a level dict (unused: the value is the same on every level).

        Returns:
            NORMALIZED_ESCAPE_VALUE (-10.0), or ESCAPE_VALUE (-100.0) for reward="raw".
        """
        return ESCAPE_VALUE if self.reward == "raw" else NORMALIZED_ESCAPE_VALUE

    def _pen_reward(self, prepared, total):
        """The final reward of a layout that encloses the horse with game score `total`."""
        if self.reward == "raw":
            return float(total)
        return normalized_score(total, prepared.level["optimal_score"], prepared.worst_score)

    def _layout_value(self):
        """The current layout's value: the reward the end-only version gives it as the final
        layout (_pen_reward if the horse is enclosed, the escape value if not). The improvement
        reward is the change in this value."""
        total, escaped = self._level.board.score(self._walls)
        return self._level.escape_value if escaped else self._pen_reward(self._level, total)

    def _action_to_tile(self, action):
        """Flat action index -> (row, col) of the tile it places a wall on (or removes it from).

        Args:
            action: an int in [0, H * W). It may arrive as a numpy integer.

        Returns:
            (row, col) as plain Python ints. Row-major over the padded width W.
        """
        row, col = divmod(int(action), self.shape[1])
        return row, col

    def tile_to_action(self, row, col):
        """(row, col) -> flat action index, the inverse of _action_to_tile.

        Public, because tests and baselines replay layouts given as (row, col) walls (for
        example the optimal walls in data/solutions.json).

        Returns:
            The action as a plain Python int, row-major over the padded width W.
        """
        return int(row) * self.shape[1] + int(col)

    def action_masks(self):
        """Which actions are valid in the current state.

        An action is valid if its tile is plain grass in the current level, has no wall yet,
        and at least one wall is left. With moves > 0, an action on a wall (removing it) is
        valid too. Padding is never valid.

        Returns:
            An np.int8 array of shape (H * W,), 1 for a valid action; all zeros once the
            episode is over. The name and the int8 format are what sb3-contrib's MaskablePPO
            and gymnasium's Discrete.sample(mask=...) expect.
        """
        if self._steps_left == 0:
            return np.zeros(self._n_actions, dtype=np.int8)
        # Buildable (plain grass, never padding) and not already walled, while walls are left.
        mask = self._level.buildable & ~self._wall_mask & (self._walls_left > 0)
        if self.moves:
            mask = mask | self._wall_mask  # removing a wall
        return mask.astype(np.int8)

    def _get_obs(self):
        """The observation of the current state.

        Returns:
            {"grid": int8 array (H, W), "walls_left": int, "reachable": int8 array (H, W)},
            plus "steps_left": int with moves > 0, exactly matching observation_space. The
            grid is the level's code grid with TILE_CODES[WALL] on every wall standing;
            "reachable" is 1 on the tiles the horse can reach past those walls.
        """
        # A fresh copy every time: an agent that keeps observations (a replay buffer, a
        # trajectory) must not see them change when later walls are placed.
        grid = self._level.grid.copy()
        grid[self._wall_mask.reshape(self.shape)] = TILE_CODES[WALL]
        reachable = np.zeros(self.shape, dtype=np.int8)
        rows, cols = zip(*self._level.board.reachable(self._walls))  # never empty: the horse
        reachable[rows, cols] = 1
        obs = {"grid": grid, "walls_left": int(self._walls_left), "reachable": reachable}
        if self.moves:
            obs["steps_left"] = int(self._steps_left)
        return obs

    def _get_info(self):
        """Diagnostics for logging and evaluation. Agents don't learn from them.

        Returns a dict with:
            "level_id", "optimal_score"   copied from the level dict
            "walls"                       tuple of (row, col) walls standing, in placing order
            "walls_left", "steps_left"    int
            "score", "escaped"            Board.score() of the current layout: the game's raw
                                          score, whatever the reward type. It is 0 while the
                                          horse can escape, as in the game; the reward uses
                                          the escape value instead.
            "invalid_action"              True only if this step's action was invalid, so the
                                          episode ended on it rather than on an escape
            "action_mask"                 action_masks()
        """
        total, escaped = self._level.board.score(self._walls)
        return {
            "level_id": self._level.level["id"],
            "optimal_score": self._level.level["optimal_score"],
            "walls": tuple(self._walls),
            "walls_left": int(self._walls_left),
            "steps_left": int(self._steps_left),
            "score": total,
            "escaped": escaped,
            "invalid_action": self._invalid_action,
            "action_mask": self.action_masks(),
        }

    def reset(self, seed=None, options=None):
        """Start an episode: choose a level and clear the board.

        Args:
            seed: seeds self.np_random (through super().reset), which makes the sequence of
                levels reproducible.
            options: None, or {"level_id": id} to play that level instead of drawing one.

        Returns:
            (observation, info).

        Raises:
            ValueError: if options asks for a level id that isn't among the env's levels.
        """
        # Seeds self.np_random; every random choice below must come from it.
        super().reset(seed=seed)

        # --- Choose the level: the requested one, or one drawn uniformly at random. The draw
        # happens even with a single level, so the random stream doesn't depend on that.
        if options and "level_id" in options:
            level_id = options["level_id"]
            if level_id not in self._levels_by_id:
                raise ValueError(f"unknown level id {level_id!r}")
            self._level = self._levels_by_id[level_id]
        else:
            self._level = self._levels[int(self.np_random.integers(len(self._levels)))]

        # --- Empty board, full budget.
        self._walls = []
        self._wall_mask = np.zeros(self._n_actions, dtype=bool)
        self._walls_left = self._level.level["budget"]
        self._steps_left = self._level.steps
        self._invalid_action = False
        self._value = self._layout_value() if self.improvement else None

        if self.render_mode == "human":
            self._render_frame()
        return self._get_obs(), self._get_info()

    def step(self, action):
        """Place one wall (or, with moves > 0, remove one).

        A valid action on an empty tile puts a wall there and spends one wall; with moves > 0,
        a valid action on a wall removes it and gives the wall back. The episode terminates
        when no steps are left (without moves: when no walls are left); only then is the
        layout scored. An invalid action (its mask entry is 0, so only possible for a policy
        that ignores the mask) changes nothing and ends the episode at once as a failure, with
        the escape value as the reward. Episodes therefore never last more than the level's
        steps (`budget`, or budget + 2K with moves) and are never truncated.

        Args:
            action: an element of action_space (an int or a numpy integer).

        Returns:
            (observation, reward, terminated, truncated, info). The reward is a float: 0.0
            before the last wall, then the normalised score (or, for reward="raw", the Board
            score) if the horse is enclosed, or the escape value if it can escape; with
            improvement, the change in that value at every step instead (an invalid action:
            the escape value minus the layout's value). truncated is always False.
        """
        action = int(action)  # action_space.sample() returns a numpy integer
        valid = 0 <= action < self._n_actions and self.action_masks()[action] == 1
        self._invalid_action = not valid

        if not valid:
            # --- Invalid action: the episode ends as a failure, nothing is placed.
            reward, terminated = self._level.escape_value, True
            if self.improvement:
                reward -= self._value
        else:
            if self._wall_mask[action]:
                # --- Remove the wall (moves > 0 only: the mask allows it) and give it back.
                self._walls.remove(self._action_to_tile(action))
                self._wall_mask[action] = False
                self._walls_left += 1
            else:
                # --- Place the wall and spend one from the budget.
                self._walls.append(self._action_to_tile(action))
                self._wall_mask[action] = True
                self._walls_left -= 1
            self._steps_left -= 1
            terminated = self._steps_left == 0

            if self.improvement:
                # --- Improvement reward: the change in the layout's value, at every step.
                value = self._layout_value()
                reward = value - self._value
                self._value = value
            else:
                # --- End-only reward: only the last step's layout is scored.
                reward = self._layout_value() if terminated else 0.0

        if self.render_mode == "human":
            self._render_frame()
        return self._get_obs(), float(reward), bool(terminated), False, self._get_info()

    def render(self):
        """Draw the current state.

        Returns:
            For "rgb_array", the frame as a uint8 array (height, width, 3). For "human",
            None (the frame is shown in a window). For no render mode, None.
        """
        if self.render_mode is None:
            return None
        frame = self._render_frame()
        return frame if self.render_mode == "rgb_array" else None

    def _render_frame(self):
        """Draw the current state, show it if render_mode is "human", and return the frame.

        The board is drawn by levels.plot_level on a copy of the level whose map has a W on
        every wall placed, so the env looks exactly like the notebook plots. If the horse is
        enclosed, the tiles of the pen are shaded gold. The title shows the level, the walls
        left, the current score and the optimum.

        Returns:
            The frame, a uint8 array (height, width, 3). Its size follows the current level's
            own shape, not the padded shape.
        """
        level = self._level.level
        symbols = map_to_grid(level["map"])
        rows, cols = symbols.shape

        # --- The level with its walls drawn in, as plot_level expects.
        for r, c in self._walls:
            symbols[r, c] = WALL
        walled_level = dict(level, map="\n".join("".join(row) for row in symbols))

        # --- One off-screen figure, reused and cleared every frame. A bare Figure with an Agg
        # canvas never opens a window and isn't tracked by pyplot, so frames don't leak memory.
        if self._canvas is None:
            self._canvas = FigureCanvasAgg(Figure())
        canvas = self._canvas
        fig = canvas.figure
        fig.clear()
        board_height = rows * TILE_INCHES
        fig.set_size_inches(cols * TILE_INCHES, board_height + TITLE_INCHES)
        ax = fig.add_axes((0, 0, 1, board_height / (board_height + TITLE_INCHES)))
        plot_level(walled_level, ax=ax, title=False)

        # --- Shade the pen, using the readable scorer since it returns the reachable tiles.
        total, escaped = self._level.board.score(self._walls)
        if not escaped:
            for r, c in score(level, self._walls).reachable:
                ax.add_patch(Rectangle((c - 0.5, r - 0.5), 1, 1, fc=PEN_COLOR, alpha=0.35,
                                       ec="none", zorder=0.5))  # above grass, below items
        status = "horse escapes" if escaped else f"score {total}"
        steps = f" | steps left {self._steps_left}" if self.moves else ""
        ax.set_title(f"#{level['number']} | walls left {self._walls_left}{steps} | {status} "
                     f"| optimal {level['optimal_score']}", fontsize=8)

        # --- Rasterise: RGBA buffer -> RGB uint8 array (copied, the buffer is reused).
        canvas.draw()
        frame = np.asarray(canvas.buffer_rgba())[..., :3].copy()

        if self.render_mode == "human":
            self._show(frame)
        return frame

    def _show(self, frame):
        """Show a frame in a pygame window, at metadata["render_fps"] frames per second."""
        import pygame  # imported here so the env works without a display unless "human"

        height, width = frame.shape[:2]
        if self._window is None or self._window.get_size() != (width, height):
            # First frame, or a new level of another size: (re)open the window to fit.
            pygame.init()
            pygame.display.init()
            pygame.display.set_caption("enclose.horse")
            self._window = pygame.display.set_mode((width, height))
        if self._clock is None:
            self._clock = pygame.time.Clock()

        # pygame surfaces are indexed (x, y), numpy images (row, col): swap the first two axes.
        self._window.blit(pygame.surfarray.make_surface(frame.transpose(1, 0, 2)), (0, 0))
        pygame.event.pump()  # keeps the window responsive
        pygame.display.update()
        self._clock.tick(self.metadata["render_fps"])

    def close(self):
        """Close the pygame window and drop the figure, if rendering opened them."""
        if self._window is not None:
            import pygame

            pygame.display.quit()
            pygame.quit()
            self._window = None
            self._clock = None
        self._canvas = None

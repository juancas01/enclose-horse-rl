"""Rules of enclose.horse: score a wall layout, and find the best one.

Both are ports of the game's own code, standard rules only (no bonus-level mechanics):

- score() follows the scoring function in https://enclose.horse/play.js. The horse spreads
  up, down, left and right, and through portals; water and walls stop it. If it reaches a tile
  on the edge of the grid it escapes and scores 0. Otherwise the score is the number of
  enclosed tiles (item and portal tiles included), +3 per cherry, +10 per golden apple and
  -5 per bees tile inside the enclosure.
- Board(level).score(walls) gives the same total much faster, for code that scores many
  layouts of one level (an environment, a baseline). score() stays the readable reference.
- solve() runs the Answer Set Programming model from https://enclose.horse/solver-worker.js
  with clingo, the solver the site uses for a level's optimal score. As there, the horse must
  end up enclosed, so a level's optimum can be negative. Unlike the site, it can also start
  from a partial state (walls already placed), and it adds two rules and solver settings that
  make it faster without changing the optimum.
- normalized_score() puts a score on the project's 0-100 scale, between a level's worst
  enclosure (solve(worst=True)) and its optimum. It is the metric of evaluation.py and the
  env's default reward.

The game's code calls golden apples "gems" and bees "skulls".
Levels are dicts as returned by levels.load_level(); walls are (row, col) tuples and may only
be placed on plain grass, up to the level's budget.
"""
import time
from collections import deque
from dataclasses import dataclass

import clingo

from enclose_horse.levels import (
    BEES,
    CHERRY,
    GOLDEN_APPLE,
    GRASS,
    HORSE,
    PORTAL_SYMBOLS,
    WALL,
    WATER,
    map_to_grid,
    portal_pairs,
    positions,
)

CHERRY_BONUS, GOLDEN_APPLE_BONUS, BEES_PENALTY = 3, 10, 5


@dataclass(frozen=True)
class Score:
    total: int
    escaped: bool
    area: int  # enclosed tiles; 0 if the horse escaped
    cherry_bonus: int
    golden_apple_bonus: int
    bees_penalty: int
    reachable: frozenset  # (row, col) tiles the horse can reach, also when it escapes


@dataclass(frozen=True)
class Solution:
    walls: tuple  # sorted (row, col) wall positions, walls already placed included
    score: int
    optimal: bool  # False if the time limit stopped the search before proving optimality
    solve_time: float  # seconds


# --------------------------------------------------------------------------- scoring

def buildable_tiles(level):
    """Set of (row, col) tiles where a wall may be placed: plain grass."""
    return set(positions(_grid(level), GRASS))


def validate_walls(level, walls):
    """Raise ValueError if the walls break the game's placement rules."""
    walls = set(walls)
    if len(walls) > level["budget"]:
        raise ValueError(f"{len(walls)} walls exceed the budget of {level['budget']}")
    illegal = walls - buildable_tiles(level)
    if illegal:
        raise ValueError(f"walls on tiles that aren't plain grass: {sorted(illegal)}")


def score(level, walls):
    """Score a wall layout exactly as the game does."""
    walls = {tuple(w) for w in walls}
    validate_walls(level, walls)
    grid = _grid(level)
    rows, cols = grid.shape

    linked = {}
    for tiles in portal_pairs(grid).values():
        for tile in tiles:
            linked[tile] = [t for t in tiles if t != tile]

    horse = positions(grid, HORSE)[0]
    reachable, queue, escaped = {horse}, deque([horse]), False
    while queue:
        r, c = queue.popleft()
        if r in (0, rows - 1) or c in (0, cols - 1):
            escaped = True
        for nr, nc in [(r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)] + linked.get((r, c), []):
            tile = (nr, nc)
            if (0 <= nr < rows and 0 <= nc < cols and tile not in reachable
                    and tile not in walls and grid[tile] != WATER):
                reachable.add(tile)
                queue.append(tile)

    if escaped:
        return Score(0, True, 0, 0, 0, 0, frozenset(reachable))
    count = lambda symbol: sum(grid[tile] == symbol for tile in reachable)
    cherry = CHERRY_BONUS * count(CHERRY)
    apple = GOLDEN_APPLE_BONUS * count(GOLDEN_APPLE)
    bees = BEES_PENALTY * count(BEES)
    area = len(reachable)
    return Score(area + cherry + apple - bees, False, area, cherry, apple, bees, frozenset(reachable))


# Points per enclosed tile: 1 for the tile itself plus its item's bonus.
_TILE_VALUE = {CHERRY: 1 + CHERRY_BONUS, GOLDEN_APPLE: 1 + GOLDEN_APPLE_BONUS, BEES: 1 - BEES_PENALTY}


class Board:
    """A level parsed once, for scoring many wall layouts fast.

    Board(level).score(walls) returns the same total and escape flag as score(level, walls),
    roughly 40x faster: the map is parsed here, once, and the flood fill stops as soon as the
    horse reaches the edge. Unlike score(), it doesn't check that the walls are legal (use
    validate_walls for that). Board(level).reachable(walls) gives the reachable tiles, the
    same set as score(level, walls).reachable. Board(level).walls_needed(walls) gives the
    fewest extra walls that would enclose the horse (a map statistic of the generated maps).
    """

    def __init__(self, level):
        grid = _grid(level)
        self.rows, self.cols = rows, cols = grid.shape
        tiles = grid.ravel().tolist()  # tile i is (i // cols, i % cols)
        walkable = [symbol != WATER for symbol in tiles]
        self._walkable = walkable
        self._grass = [symbol == GRASS for symbol in tiles]
        self._cut_graph = None  # built by walls_needed on first use

        self._horse = tiles.index(HORSE)
        self._edge = [r in (0, rows - 1) or c in (0, cols - 1)
                      for r in range(rows) for c in range(cols)]
        self._value = [_TILE_VALUE.get(symbol, 1) for symbol in tiles]
        self._neighbours = [[] for _ in tiles]
        for i in range(rows * cols):
            r, c = divmod(i, cols)
            for nr, nc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
                if 0 <= nr < rows and 0 <= nc < cols and walkable[nr * cols + nc]:
                    self._neighbours[i].append(nr * cols + nc)
        for linked in portal_pairs(grid).values():
            ends = [r * cols + c for r, c in linked]
            for i in ends:
                self._neighbours[i] += [j for j in ends if j != i]

    def score(self, walls):
        """(total, escaped) for a wall layout; total is 0 if the horse escapes."""
        cols = self.cols
        blocked = {r * cols + c for r, c in walls}
        neighbours, edge, value = self._neighbours, self._edge, self._value
        seen, stack, total = {self._horse}, [self._horse], 0
        while stack:
            tile = stack.pop()
            if edge[tile]:
                return 0, True
            total += value[tile]
            for nxt in neighbours[tile]:
                if nxt not in seen and nxt not in blocked:
                    seen.add(nxt)
                    stack.append(nxt)
        return total, False

    def reachable(self, walls):
        """List of (row, col) tiles the horse can reach past the walls: its whole area, also
        when it escapes (the flood fill doesn't stop at the edge)."""
        cols = self.cols
        blocked = {r * cols + c for r, c in walls}
        neighbours = self._neighbours
        seen, stack = {self._horse}, [self._horse]
        while stack:
            for nxt in neighbours[stack.pop()]:
                if nxt not in seen and nxt not in blocked:
                    seen.add(nxt)
                    stack.append(nxt)
        return [divmod(tile, cols) for tile in seen]

    def walls_needed(self, walls=()):
        """Fewest extra walls that would enclose the horse, past the walls already placed.

        0 if the horse is already enclosed; None if no number of walls can enclose it (it
        reaches the edge over tiles that can't take a wall: items, portals). Ignores the
        budget: the answer may be more than the walls left.

        It is a minimum vertex cut between the horse and the edge: every grass tile can be cut
        at the cost of one wall, other walkable tiles can't. Each tile is split into an "in"
        and an "out" node joined by an edge of capacity 1 (grass) or unlimited, and the max
        flow from the horse to the edge, found one augmenting path at a time (breadth-first),
        equals the cut. Each path adds 1, so it takes walls_needed + 1 searches.
        """
        if self._edge[self._horse]:
            return None
        if self._cut_graph is None:
            self._cut_graph = self._build_cut_graph()
        head, to, base_capacity, tile_edge, sink = self._cut_graph
        capacity = base_capacity[:]
        cols = self.cols
        for r, c in walls:
            capacity[tile_edge[r * cols + c]] = 0
        source = 2 * self._horse + 1  # the horse's "out" node
        flow = 0
        while True:
            parent = [-1] * len(head)  # edge used to reach each node in this search
            parent[source] = -2
            queue, k = [source], 0
            while k < len(queue) and parent[sink] == -1:
                node = queue[k]
                k += 1
                for e in head[node]:
                    nxt = to[e]
                    if capacity[e] > 0 and parent[nxt] == -1:
                        parent[nxt] = e
                        queue.append(nxt)
            if parent[sink] == -1:
                return flow
            path, node = [], sink
            while node != source:
                e = parent[node]
                path.append(e)
                node = to[e ^ 1]  # each edge's reverse is its index with the last bit flipped
            if min(capacity[e] for e in path) > _UNLIMITED // 2:  # no grass tile on the path
                return None
            for e in path:
                capacity[e] -= 1
                capacity[e ^ 1] += 1
            flow += 1

    def _build_cut_graph(self):
        """The flow network of walls_needed: (head, to, capacity, tile_edge, sink).

        Node 2i is tile i's "in" node and 2i + 1 its "out" node; the last node is the sink, the
        outside of the grid. head[node] lists the node's edges; edge e goes to to[e] with
        capacity[e], and e ^ 1 is its reverse (capacity 0). tile_edge[i] is tile i's in -> out
        edge, which a wall on the tile closes.
        """
        n = self.rows * self.cols
        sink = 2 * n
        head, to, capacity = [[] for _ in range(2 * n + 1)], [], []
        tile_edge = [None] * n

        def add(u, v, cap):
            head[u].append(len(to))
            to.append(v)
            capacity.append(cap)
            head[v].append(len(to))
            to.append(u)
            capacity.append(0)

        for i in range(n):
            if not self._walkable[i]:
                continue
            tile_edge[i] = len(to)
            add(2 * i, 2 * i + 1, 1 if self._grass[i] else _UNLIMITED)
            for j in self._neighbours[i]:
                add(2 * i + 1, 2 * j, _UNLIMITED)
            if self._edge[i]:
                add(2 * i + 1, sink, _UNLIMITED)
        return head, to, capacity, tile_edge, sink


_UNLIMITED = 10 ** 6  # capacity of the cut graph's edges that no wall can close


# --------------------------------------------------------------------------- solving

# The site's model without the bonus-level rules, plus walls already placed ("fixed") and
# one extra rule for speed. The objective is built from the bonus constants below.
ASP_PROGRAM = """
% Predicates a level may not use (declared so clingo doesn't warn about them)
#defined water/2. #defined cherry/2. #defined golden_apple/2. #defined bees/2.
#defined portal/3. #defined fixed/2.

% Adjacent cells (4-way connectivity)
adj(R,C, R+1,C) :- cell(R,C), cell(R+1,C).
adj(R,C, R-1,C) :- cell(R,C), cell(R-1,C).
adj(R,C, R,C+1) :- cell(R,C), cell(R,C+1).
adj(R,C, R,C-1) :- cell(R,C), cell(R,C-1).

% Portal adjacency - the tiles of a portal are connected
adj(R1,C1, R2,C2) :- portal(R1,C1,CH), portal(R2,C2,CH), (R1,C1) != (R2,C2).

% Walkable = not water
walkable(R,C) :- cell(R,C), not water(R,C).

hasPortal(R,C) :- portal(R,C,_).
hasFruit(R,C) :- cherry(R,C).
hasFruit(R,C) :- golden_apple(R,C).
hasFruit(R,C) :- bees(R,C).

% Choice: place a wall on any walkable cell except the horse, fruits and portals
{ wall(R,C) } :- walkable(R,C), not horse(R,C), not hasFruit(R,C), not hasPortal(R,C).

% Walls already placed (a partial state) stay in place
:- fixed(R,C), not wall(R,C).

% Budget constraint (walls already placed count toward it)
:- #count { R,C : wall(R,C) } > budget.

% Reachability from the horse (z = enclosed cells)
z(R,C) :- horse(R,C).
z(R2,C2) :- z(R1,C1), adj(R1,C1, R2,C2), walkable(R2,C2), not wall(R2,C2).

% The horse cannot reach the boundary (it would escape)
:- z(R,C), boundary(R,C).

% Normalization: every new wall must touch the pen. A wall elsewhere never changes the score,
% so excluding such walls shrinks the search space. Walls already placed are exempt: a
% partial state may contain useless walls.
pen_adj(R,C) :- wall(R,C), adj(R,C, R2,C2), z(R2,C2).
:- wall(R,C), not pen_adj(R,C), not fixed(R,C).

% Speed-up: new walls only on tiles the horse could reach past the walls already placed.
% Implied by the rule above, but stated up front it lets the solver drop those tiles at once.
r0(R,C) :- horse(R,C).
r0(R2,C2) :- r0(R1,C1), adj(R1,C1, R2,C2), walkable(R2,C2), not fixed(R2,C2).
:- wall(R,C), not r0(R,C), not fixed(R,C).

#show wall/2.
"""

# Each enclosed tile counts 1 plus its item's bonus, exactly as in score(). Maximised for the
# best layout, minimised for the worst one.
_ENCLOSED_VALUE = (
    f"{1 + CHERRY_BONUS},R,C : z(R,C), cherry(R,C) ; "
    f"{1 + GOLDEN_APPLE_BONUS},R,C : z(R,C), golden_apple(R,C) ; "
    f"{1 - BEES_PENALTY},R,C : z(R,C), bees(R,C) ; "
    "1,R,C : z(R,C), not hasFruit(R,C)"
)
ASP_OBJECTIVE = "#maximize { " + _ENCLOSED_VALUE + " }.\n"
ASP_WORST_OBJECTIVE = "#minimize { " + _ENCLOSED_VALUE + " }.\n"

# "trendy" was the fastest clingo configuration on the hardest daily levels.
SOLVER_OPTIONS = ["--opt-mode=opt", "--configuration=trendy"]

_FACT_NAMES = {WATER: "water", HORSE: "horse", CHERRY: "cherry",
               GOLDEN_APPLE: "golden_apple", BEES: "bees"}


def solve(level, walls=(), time_limit=None, threads=4, worst=False):
    """Best wall layout for a level, or for a partial state of it, found with clingo.

    `walls` are walls already placed: they stay in place and count toward the budget, and the
    returned layout includes them. So solve(level, walls).score is the best final score still
    reachable from that state, and solve(level).score is the level's optimum.

    With worst=True it finds the lowest-scoring layout that still encloses the horse instead:
    solve(level, worst=True).score is the level's worst enclosure, the 0 of the normalised
    score (evaluation.py). When that is provably 1 (see horse_box) clingo isn't run at all.

    Returns None if no layout can enclose the horse (e.g. the placed walls wasted the budget).
    With a time_limit (seconds) the search may stop early: the best layout found so far is
    returned with optimal=False, or TimeoutError is raised if none was found yet.

    With threads > 1, several differently configured solvers race each other, which is much
    faster on hard levels. When a level has more than one optimal layout, which one is
    returned may then vary between runs (the score doesn't). Use threads=1 to make it repeatable.
    """
    fixed = sorted({tuple(w) for w in walls})
    validate_walls(level, fixed)
    start = time.perf_counter()
    if worst:
        box = horse_box(level, fixed)
        if box is not None:
            return Solution(box, 1, True, time.perf_counter() - start)

    control = clingo.Control(SOLVER_OPTIONS + [f"--parallel-mode={threads}"])
    facts = _facts(_grid(level), level["budget"], fixed)
    objective = ASP_WORST_OBJECTIVE if worst else ASP_OBJECTIVE
    control.add("base", [], facts + ASP_PROGRAM + objective)
    control.ground([("base", [])])

    best = None

    def on_model(model):
        nonlocal best
        walls = sorted((s.arguments[0].number, s.arguments[1].number)
                       for s in model.symbols(shown=True))
        # clingo minimises costs, so a maximised score comes back negated.
        best = (tuple(walls), model.cost[0] if worst else -model.cost[0])

    deadline = None if time_limit is None else start + time_limit
    with control.solve(on_model=on_model, async_=True) as handle:
        # Wait in short slices so the search can be interrupted (e.g. from Jupyter).
        while True:
            remaining = None if deadline is None else deadline - time.perf_counter()
            if remaining is not None and remaining <= 0:
                handle.cancel()
                break
            if handle.wait(0.2 if remaining is None else min(0.2, remaining)):
                break
        result = handle.get()

    if best is None:
        if result.unsatisfiable:
            return None
        raise TimeoutError(f"no layout found within the {time_limit} s time limit")
    walls, best_score = best
    return Solution(walls, best_score, result.exhausted, time.perf_counter() - start)


def normalized_score(score, optimal, worst):
    """An enclosed layout's score on a 0-100 scale: the worst enclosure is 0, the optimum 100."""
    if optimal == worst:  # every enclosure scores the same
        return 100.0
    return 100.0 * (score - worst) / (optimal - worst)


def horse_box(level, walls=()):
    """The walls that pen the horse on its own tile, when that is provably the worst enclosure.

    Without bees every enclosed tile is worth at least 1, so no enclosure scores below 1: the
    horse's own tile. Penning the horse alone scores exactly that when its four neighbours are
    all grass (to wall) or water, and the budget covers them plus the walls already placed. On
    the real levels this holds for 205 of 290. Returns the sorted walls, or None when it doesn't
    apply (bees, or an item or portal next to the horse, or not enough budget).
    """
    grid = _grid(level)
    if (grid == BEES).any():
        return None
    rows, cols = grid.shape
    r, c = positions(grid, HORSE)[0]
    if r in (0, rows - 1) or c in (0, cols - 1):  # on the edge: the horse always escapes
        return None
    neighbours = [(r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)]
    if any(grid[tile] not in (GRASS, WATER) for tile in neighbours):
        return None
    box = {tuple(w) for w in walls} | {tile for tile in neighbours if grid[tile] == GRASS}
    return tuple(sorted(box)) if len(box) <= level["budget"] else None


def _facts(grid, budget, fixed=()):
    """The level as ASP facts, in the same form as the site's solver, plus fixed walls."""
    rows, cols = grid.shape
    facts = [f"#const budget={budget}."]
    for r in range(rows):
        for c in range(cols):
            facts.append(f"cell({r},{c}).")
            if r in (0, rows - 1) or c in (0, cols - 1):
                facts.append(f"boundary({r},{c}).")
            symbol = grid[r, c]
            if symbol in _FACT_NAMES:
                facts.append(f"{_FACT_NAMES[symbol]}({r},{c}).")
            elif symbol in PORTAL_SYMBOLS:
                facts.append(f"portal({r},{c},{PORTAL_SYMBOLS.index(symbol)}).")
    facts += [f"fixed({r},{c})." for r, c in fixed]
    return "\n".join(facts) + "\n"


def _grid(level):
    grid = map_to_grid(level["map"])
    if (grid == WALL).any():
        raise ValueError("pre-placed walls (W) are not supported")
    return grid

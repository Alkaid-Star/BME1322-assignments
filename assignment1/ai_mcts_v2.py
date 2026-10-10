"""MCTS/UCT v2: global tactics, short evaluated rollouts, priors and tree reuse.

Standalone protocol AI. Integer cell indices and incremental K-window counts
avoid repeating hypothetical win checks for every candidate. Only completed
simulations are committed; values always refer to this AI's fixed player_id.
No minimax search, neural network, or third-party dependency is required.
"""

import math
import random
import time

NAME = "MCTS UCT v2 Tactics+Value+Reuse"
DIRECTIONS = ((0, 1), (1, 0), (1, 1), (1, -1))


class _SearchTimeout(Exception):
    pass


class _Node:
    __slots__ = ("move", "player", "prior", "untried", "children", "visits",
                 "value_sum", "solved", "complete", "size")

    def __init__(self, move, player, prior=1.0, solved=None):
        self.move, self.player, self.prior = move, player, prior
        self.untried = None  # None means not yet analysed; [] means expanded.
        self.children = []
        self.visits, self.value_sum = 0, 0.0
        self.solved = solved  # None / 0 draw / 1 black win / 2 white win.
        self.complete = False  # Whether retained candidates cover all replies.
        self.size = 1

    @property
    def mean_value(self):
        return self.value_sum / self.visits if self.visits else 0.0


class _State:
    """Private simulation state; copying is cheap and never changes input."""

    def __init__(self, ai, board):
        self.ai = ai
        self.cells = [cell for row in board for cell in row]
        self.counts = [None, [0] * len(ai.windows), [0] * len(ai.windows)]
        self.empty_count = self.cells.count(0)
        self.frontier = set()
        for cell, player in enumerate(self.cells):
            if player:
                for index in ai.cell_windows[cell]:
                    self.counts[player][index] += 1
                self.frontier.update(ai.neighbors[cell])
        self.frontier = {cell for cell in self.frontier if not self.cells[cell]}
        self.values = [0.0, 0.0, 0.0]
        for index in range(len(ai.windows)):
            for player in (1, 2):
                if not self.counts[3 - player][index]:
                    self.values[player] += ai.weights[self.counts[player][index]]

    def copy(self):
        other = object.__new__(_State)
        other.ai = self.ai
        other.cells = self.cells[:]
        other.counts = [None, self.counts[1][:], self.counts[2][:]]
        other.empty_count = self.empty_count
        other.frontier = self.frontier.copy()
        other.values = self.values[:]
        return other

    def play(self, cell, player):
        if self.cells[cell]:
            raise ValueError("Internal search attempted an occupied move")
        ai = self.ai
        self.cells[cell] = player
        self.empty_count -= 1
        self.frontier.discard(cell)
        self.frontier.update(c for c in ai.neighbors[cell] if not self.cells[c])
        winner = None
        for index in ai.cell_windows[cell]:
            own, enemy = self.counts[player][index], self.counts[3 - player][index]
            if not enemy:
                self.values[player] += ai.weights[own + 1] - ai.weights[own]
            if not own:
                self.values[3 - player] -= ai.weights[enemy]
            self.counts[player][index] += 1
            if own + 1 == ai.win_length:
                winner = player
        return winner if winner is not None else (0 if not self.empty_count else None)


class GomokuAI:
    EXPLORATION = math.sqrt(2.0)
    PRIOR_BIAS = 0.5  # Progressive bias added to UCT; this is not PUCT.
    CANDIDATE_RADIUS = 2
    MAX_CANDIDATES = 14
    MAX_ROLLOUT_PLIES = 6
    ROLLOUT_TOP = 3
    TIME_FRACTION = 0.85
    RANDOM_SEED = 20261010
    USE_REUSE = True
    USE_LEAF_VALUE = True
    MAX_SIMULATIONS = 0  # Optional deterministic experiment cap; 0 = time only.
    MAX_TREE_NODES = 20_000

    def __init__(self, player_id, board_size, win_length):
        if type(player_id) is not int or player_id not in (1, 2):
            raise ValueError("player_id must be 1 or 2")
        if (type(board_size) is not int or type(win_length) is not int
                or not 3 <= win_length <= board_size):
            raise ValueError("Expected integer 3 <= K <= N")
        self.player_id, self.board_size, self.win_length = player_id, board_size, win_length
        self.deadline, self.stats = 0.0, {}
        self.rng = random.Random(self.RANDOM_SEED)
        self._reuse_node, self._reuse_board = None, None
        n, k = board_size, win_length
        # Correct v1's shifted index: weights[c] now means exactly c stones.
        self.weights = [0.0] + [10.0 ** (4 * c / (k - 1)) for c in range(1, k + 1)]
        self.windows, self.cell_windows, self.neighbors = [], [[] for _ in range(n*n)], []
        center = (n - 1) / 2
        self.center_dist = [(r-center)**2 + (c-center)**2 for r in range(n) for c in range(n)]
        for r in range(n):
            for c in range(n):
                radius = self.CANDIDATE_RADIUS
                self.neighbors.append(tuple(rr*n+cc
                    for rr in range(max(0,r-radius),min(n,r+radius+1))
                    for cc in range(max(0,c-radius),min(n,c+radius+1)) if (rr,cc)!=(r,c)))
                for dr, dc in DIRECTIONS:
                    if 0 <= r+(k-1)*dr < n and 0 <= c+(k-1)*dc < n:
                        window = tuple((r+i*dr)*n+c+i*dc for i in range(k))
                        index = len(self.windows)
                        self.windows.append(window)
                        for cell in window:
                            self.cell_windows[cell].append(index)

    def _check_time(self):
        if time.perf_counter() >= self.deadline:
            raise _SearchTimeout

    def _analyse(self, state, player):
        """Global one-ply tactics and local quiet candidates, computed together.

        Returns (ranked cell/prior pairs, exact tactical winner, complete).
        The last flag permits loss/draw proofs only when all possible escapes
        are covered. Quiet candidate truncation must NEVER prove a loss.
        """
        self._check_time()
        if not state.empty_count:
            return [], 0, True
        scores = [0.0] * len(state.cells)
        wins = [None, set(), set()]
        k = self.win_length
        for index, window in enumerate(self.windows):
            if index % 64 == 0:
                self._check_time()
            black, white = state.counts[1][index], state.counts[2][index]
            if black and white:
                continue
            if black == k or white == k:
                return [], 1 if black == k else 2, True
            if not black and not white:
                continue
            owner, count = (1, black) if black else (2, white)
            potential = self.weights[count + 1] - self.weights[count]
            for cell in window:
                if not state.cells[cell]:
                    scores[cell] += potential
                    if count == k - 1:
                        wins[owner].add(cell)
        if wins[player]:
            return [(c, 1.0) for c in sorted(wins[player])], player, True
        if wins[3-player]:
            moves = [(c, 1.0) for c in sorted(wins[3-player])]
            # Distinct winning cells cannot both be occupied by one defender.
            return moves, (3-player if len(moves) > 1 else None), True
        nearby = state.frontier or {c for c,v in enumerate(state.cells) if not v}
        ranked = sorted(nearby, key=lambda c: (-scores[c], self.center_dist[c], c))
        if self.MAX_CANDIDATES:
            ranked = ranked[:self.MAX_CANDIDATES]
        # Normalize log-scores to preserve rank without near-win exponential
        # scores completely suppressing the exploration of alternative moves.
        top = math.log1p(max((scores[c] for c in ranked), default=0.0))
        moves = [(c, math.log1p(scores[c]) / top if top else 0.5) for c in ranked]
        return moves, None, len(moves) == state.empty_count

    def _prepare(self, node, state):
        moves, solved, complete = self._analyse(state, node.player)
        # Commit only after analysis succeeds (it can time out).
        node.untried, node.solved, node.complete = moves, solved, complete

    def _evaluate(self, state):
        own, enemy = state.values[self.player_id], state.values[3-self.player_id]
        # Bounded and independent of arbitrary absolute score scales; static
        # values cannot equal an exact win/loss. This is not a win probability.
        return 0.8 * (own-enemy) / (own+enemy+self.weights[max(1,self.win_length-2)])

    def _reward(self, winner):
        return 0.0 if winner == 0 else (1.0 if winner == self.player_id else -1.0)

    def _select_child(self, node):
        sign = 1 if node.player == self.player_id else -1
        # Avoid a proven losing move if any alternative is not yet proven lost.
        available = [c for c in node.children if c.solved != 3-node.player]
        available = available or node.children
        log_parent = math.log(max(1, node.visits))
        def uct(child):
            if not child.visits:
                return math.inf
            return (sign * child.mean_value
                    + self.EXPLORATION * math.sqrt(log_parent / child.visits)
                    + self.PRIOR_BIAS * child.prior / (1+child.visits))
        return max(available, key=uct)

    def _update_solved(self, node):
        if node.solved is not None:
            return
        if any(child.solved == node.player for child in node.children):
            node.solved = node.player  # One exact winning continuation suffices.
        elif (node.complete and node.untried == [] and node.children
              and all(child.solved is not None for child in node.children)):
            node.solved = 0 if any(c.solved == 0 for c in node.children) else 3-node.player

    def _rollout(self, state, player):
        self.stats['rollouts_started'] += 1
        for ply in range(self.MAX_ROLLOUT_PLIES + 1):
            moves, solved, _ = self._analyse(state, player)
            if solved is not None:
                self.stats['terminal_rollouts'] += 1
                return self._reward(solved)
            if ply == self.MAX_ROLLOUT_PLIES:
                self.stats['evaluated_rollouts'] += 1
                return self._evaluate(state) if self.USE_LEAF_VALUE else 0.0
            # Ranked sampling with a 2/3 bias towards the best candidate.
            count = min(self.ROLLOUT_TOP, len(moves))
            index = 0 if self.rng.random() < 2/3 else self.rng.randrange(count)
            winner = state.play(moves[index][0], player)
            self.stats['rollout_plies'] += 1
            if winner is not None:
                self.stats['terminal_rollouts'] += 1
                return self._reward(winner)
            player = 3-player

    def _simulate(self, root, initial):
        state, node, path = initial.copy(), root, [root]
        while True:
            self._check_time()
            if node.untried is None and node.solved is None:
                self._prepare(node, state)
            if node.solved is not None:
                self.stats['terminal_tree_hits'] += 1
                reward = self._reward(node.solved)
                break
            if node.untried:
                move, prior = node.untried[0]  # Do not pop before rollout succeeds.
                winner = state.play(move, node.player)
                child = _Node(move, 3-node.player, prior, winner)
                reward = (self._reward(winner) if winner is not None
                          else self._rollout(state, child.player))
                node.untried.pop(0)
                node.children.append(child)
                for ancestor in path:
                    ancestor.size += 1
                path.append(child)
                self.stats['expanded_nodes'] += 1
                break
            node = self._select_child(node)
            state.play(node.move, path[-1].player)
            path.append(node)
        self.stats['max_tree_depth'] = max(self.stats['max_tree_depth'], len(path)-1)
        for visited in reversed(path):
            visited.visits += 1
            visited.value_sum += reward
            self._update_solved(visited)
        self.stats['simulations'] += 1

    def _reusable_root(self, cells, last_opponent_move):
        if not self.USE_REUSE or self._reuse_node is None or self._reuse_board is None:
            return None
        if (not isinstance(last_opponent_move, (tuple, list)) or len(last_opponent_move) != 2
                or any(type(v) is not int for v in last_opponent_move)):
            return None
        r, c = last_opponent_move
        n = self.board_size
        if not (0 <= r < n and 0 <= c < n):
            return None
        move = r*n+c
        expected = list(self._reuse_board)
        if expected[move]:
            return None
        expected[move] = 3-self.player_id
        if expected != cells:
            return None
        for child in self._reuse_node.children:
            if child.move == move and child.player == self.player_id:
                return child
        return None

    def get_move(self, board, last_opponent_move, time_limit):
        start = time.perf_counter()
        if not math.isfinite(time_limit) or time_limit <= 0:
            raise ValueError("time_limit must be positive and finite")
        n = self.board_size
        if len(board) != n or any(len(row) != n for row in board):
            raise ValueError("Board dimensions do not match board_size")
        cells = [v for row in board for v in row]
        if any(type(v) is not int or v not in (0,1,2) for v in cells):
            raise ValueError("Board cells must be 0, 1 or 2")
        empties = [c for c,v in enumerate(cells) if not v]
        if not empties:
            raise ValueError("No legal move on a full board")
        fallback = min(empties, key=lambda c:(self.center_dist[c],c))
        self.deadline = start + time_limit*self.TIME_FRACTION
        self.stats = dict(simulations=0, expanded_nodes=0, tree_nodes=0,
            root_visits=0, root_children=0, rollout_plies=0, max_tree_depth=0,
            rollouts_started=0, terminal_rollouts=0, evaluated_rollouts=0,
            terminal_tree_hits=0, selected_move_visits=0, selected_move_mean=0.0,
            tree_reuses=0, reused_visits=0, reused_nodes=0, candidate_count=0,
            timed_out=False, stop_reason='budget', root_moves=[])
        root, selected = None, None
        try:
            self._check_time()
            if len(empties) == n*n:
                self.stats['stop_reason'] = 'opening'
                fallback = (n//2)*n+n//2
                return divmod(fallback,n)
            initial = _State(self,board)
            moves, solved, complete = self._analyse(initial,self.player_id)
            if not moves:
                raise ValueError("Board already has a winner")
            self.stats['candidate_count'] = len(moves)
            fallback = moves[0][0]
            if solved is not None or (complete and len(moves) == 1):
                self.stats['stop_reason'] = 'win' if solved == self.player_id else 'block'
                return divmod(fallback,n)
            root = self._reusable_root(cells,last_opponent_move)
            if root is None:
                root = _Node(None,self.player_id)
                root.untried, root.complete = moves, complete
            else:
                self.stats['tree_reuses'] = 1
                self.stats['reused_visits'], self.stats['reused_nodes'] = root.visits, root.size
            seed = self.RANDOM_SEED+self.player_id*7919
            for cell in cells:
                seed = (seed*31+cell+1)&0xFFFFFFFF
            self.rng.seed(seed)
            while root.solved is None:
                self._check_time()
                if self.MAX_SIMULATIONS and self.stats['simulations'] >= self.MAX_SIMULATIONS:
                    self.stats['stop_reason'] = 'simulation_limit'
                    break
                if root.size >= self.MAX_TREE_NODES:
                    self.stats['stop_reason'] = 'node_limit'
                    break
                self._simulate(root,initial)
            if root.solved is not None:
                self.stats['stop_reason'] = 'proven_tactic'
        except _SearchTimeout:
            self.stats['timed_out'] = True
        finally:
            # Select only children with completed backups. No unvisited child can
            # displace the static fallback, even if the first simulation times out.
            if root is not None:
                self.stats['root_visits'], self.stats['tree_nodes'] = root.visits, root.size
                self.stats['root_children'] = len(root.children)
                visited = [c for c in root.children if c.visits]
                winning = [c for c in visited if c.solved == self.player_id]
                safe = [c for c in visited if c.solved != 3-self.player_id]
                if visited:
                    selected = max(winning or safe or visited,
                        key=lambda c:(c.visits,c.mean_value,c.prior,-c.move))
                    fallback = selected.move
                    self.stats['selected_move_visits'] = selected.visits
                    self.stats['selected_move_mean'] = selected.mean_value
                self.stats['root_moves'] = [dict(move=divmod(c.move,n),visits=c.visits,
                    value=c.mean_value,solved=c.solved) for c in root.children]
            self._reuse_node, self._reuse_board = None, None
            if self.USE_REUSE and selected is not None:
                self._reuse_node = selected  # No parent references/cycles.
                after = cells[:]
                after[fallback] = self.player_id
                self._reuse_board = tuple(after)
            self.stats['elapsed'] = time.perf_counter()-start
        return divmod(fallback,n)

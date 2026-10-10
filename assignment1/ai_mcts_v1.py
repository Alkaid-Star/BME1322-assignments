"""Monte Carlo Tree Search with UCT for the generalized Gomoku protocol.

This is an independent experimental AI.  It keeps the deterministic tactical
checks used by the minimax versions, then uses MCTS/UCT for quiet positions:

* selection uses UCT with root-perspective rewards;
* expansion adds one locally relevant legal move;
* rollout uses a short, threat-aware heuristic policy;
* back-propagation stores visits and root wins/draws/losses.

The board is copied for every simulation so a timeout cannot leave a caller's
board or a tree position mutated.  Candidate generation is intentionally
bounded to keep simulations useful on the 15x15 assignment boards.
"""

import math
import random
import time


NAME = "MCTS UCT v1"
DIRECTIONS = ((0, 1), (1, 0), (1, 1), (1, -1))


class _SearchTimeout(Exception):
    pass


class _Node:
    """A tree node; value_sum is always measured from the root player's view."""

    __slots__ = ("parent", "move", "player_to_move", "untried", "children",
                 "visits", "value_sum", "terminal")

    def __init__(self, parent, move, player_to_move, untried, terminal=None):
        self.parent = parent
        self.move = move
        self.player_to_move = player_to_move
        self.untried = list(untried)
        self.children = []
        self.visits = 0
        self.value_sum = 0.0
        self.terminal = terminal

    @property
    def mean_value(self):
        return self.value_sum / self.visits if self.visits else 0.0


class GomokuAI:
    """Protocol-compatible MCTS player.

    MCTS uses local candidate moves rather than all N² empty cells.  Immediate
    wins and one-move blocks are always retained, so the cap does not discard
    the tactical checks that happen before the tree search.
    """

    EXPLORATION = math.sqrt(2.0)
    CANDIDATE_RADIUS = 2
    MAX_CANDIDATES = 14
    ROLLOUT_CANDIDATES = 10
    MAX_ROLLOUT_PLIES = 32
    TIME_FRACTION = 0.85
    WIN_REWARD = 1.0
    DRAW_REWARD = 0.0
    LOSS_REWARD = -1.0
    RANDOM_SEED = 20261010

    def __init__(self, player_id, board_size, win_length):
        if player_id not in (1, 2):
            raise ValueError("player_id must be 1 or 2")
        if not (3 <= win_length <= board_size):
            raise ValueError("Expected 3 <= K <= N")
        self.player_id = player_id
        self.board_size = board_size
        self.win_length = win_length
        self.deadline = 0.0
        self.rng = random.Random(self.RANDOM_SEED)
        self.stats = {}
        self.weights = [0.0] + [
            10.0 ** (4.0 * count / max(1, win_length - 1))
            for count in range(win_length + 1)
        ]
        self.cell_windows = {(r, c): [] for r in range(board_size)
                             for c in range(board_size)}
        for r in range(board_size):
            for c in range(board_size):
                for dr, dc in DIRECTIONS:
                    er = r + (win_length - 1) * dr
                    ec = c + (win_length - 1) * dc
                    if 0 <= er < board_size and 0 <= ec < board_size:
                        window = tuple((r + i * dr, c + i * dc)
                                       for i in range(win_length))
                        for cell in window:
                            self.cell_windows[cell].append(window)

    def _check_time(self):
        if time.perf_counter() >= self.deadline:
            raise _SearchTimeout

    def _wins(self, board, row, col, player):
        """Check a move already placed at row/col, including overlines."""
        for dr, dc in DIRECTIONS:
            count = 1
            for sign in (-1, 1):
                r, c = row + sign * dr, col + sign * dc
                while (0 <= r < self.board_size and 0 <= c < self.board_size
                       and board[r][c] == player):
                    count += 1
                    r += sign * dr
                    c += sign * dc
            if count >= self.win_length:
                return True
        return False

    def _all_empty(self, board):
        return [(r, c) for r in range(self.board_size)
                for c in range(self.board_size) if board[r][c] == 0]

    def _nearby(self, board, anchor=None):
        """Return empty cells near an existing stone; center for an empty board."""
        n = self.board_size
        radius = self.CANDIDATE_RADIUS
        moves = set()
        # During rollout and tree expansion the latest move is the useful local
        # anchor.  Root generation still uses all stones; this avoids rescanning
        # all N² cells for every short simulation plies on a 15x15 board.
        if anchor is not None:
            sources = [anchor]
        else:
            occupied = [(r, c) for r in range(n) for c in range(n) if board[r][c]]
            if not occupied:
                return [(n // 2, n // 2)]
            sources = occupied
        for r, c in sources:
            for rr in range(max(0, r - radius), min(n, r + radius + 1)):
                for cc in range(max(0, c - radius), min(n, c + radius + 1)):
                    if board[rr][cc] == 0:
                        moves.add((rr, cc))
        if not moves:
            return self._all_empty(board)
        return sorted(moves)

    def _move_score(self, board, row, col, player):
        """Cheap local attack/defence prior used for expansion and rollouts."""
        other = 3 - player
        score = 0.0
        center = (self.board_size - 1) / 2.0
        for window in self.cell_windows[row, col]:
            own = sum(board[r][c] == player for r, c in window)
            enemy = sum(board[r][c] == other for r, c in window)
            if not enemy:
                score += self.weights[min(self.win_length, own + 1)] - self.weights[own]
            if not own:
                score += self.weights[min(self.win_length, enemy + 1)] - self.weights[enemy]
        score -= 0.02 * ((row - center) ** 2 + (col - center) ** 2)
        return score

    def _candidate_moves(self, board, player, cap=None, anchor=None):
        """Generate, classify and rank local moves for a tree node."""
        self._check_time()
        cap = self.MAX_CANDIDATES if cap is None else cap
        nearby = self._nearby(board, anchor)
        wins, blocks, ranked = [], [], []
        opponent = 3 - player
        for row, col in nearby:
            self._check_time()
            board[row][col] = player
            try:
                wins_now = self._wins(board, row, col, player)
            finally:
                board[row][col] = 0
            if wins_now:
                wins.append((row, col))
                continue
            board[row][col] = opponent
            try:
                blocks_now = self._wins(board, row, col, opponent)
            finally:
                board[row][col] = 0
            if blocks_now:
                blocks.append((row, col))
            ranked.append((-self._move_score(board, row, col, player), row, col))
        if wins:
            return wins
        if blocks:
            # Include all urgent blocks; a double threat cannot be repaired by
            # a single move, but silently discarding one would be worse.
            return blocks
        ranked.sort()
        if cap:
            ranked = ranked[:cap]
        return [(row, col) for _, row, col in ranked]

    def _terminal_reward(self, winner):
        if winner == self.player_id:
            return self.WIN_REWARD
        if winner == 3 - self.player_id:
            return self.LOSS_REWARD
        return self.DRAW_REWARD

    def _seed_for_board(self, board):
        value = self.RANDOM_SEED + self.player_id * 7919
        for row in board:
            for cell in row:
                value = (value * 31 + cell + 1) & 0xFFFFFFFF
        return value

    def _select_child(self, node):
        """UCT selection; opponent nodes minimize root-perspective exploitation."""
        log_parent = math.log(max(1, node.visits))
        sign = 1.0 if node.player_to_move == self.player_id else -1.0
        best_score = -math.inf
        best = []
        for child in node.children:
            if child.visits == 0:
                return child
            exploitation = sign * child.mean_value
            exploration = self.EXPLORATION * math.sqrt(log_parent / child.visits)
            score = exploitation + exploration
            if score > best_score + 1e-12:
                best_score, best = score, [child]
            elif abs(score - best_score) <= 1e-12:
                best.append(child)
        return self.rng.choice(best)

    def _rollout(self, board, player, last_move=None):
        """Threat-aware default policy from the current position."""
        for ply in range(self.MAX_ROLLOUT_PLIES):
            self._check_time()
            moves = self._candidate_moves(board, player, self.ROLLOUT_CANDIDATES,
                                          anchor=last_move)
            if not moves:
                return self.DRAW_REWARD
            # The top candidates are close in heuristic value; randomizing among
            # them prevents every simulation from becoming the same deterministic
            # line while retaining immediate tactical priorities.
            choice_count = min(len(moves), 3)
            row, col = moves[self.rng.randrange(choice_count)]
            board[row][col] = player
            self.stats["rollout_plies"] += 1
            if self._wins(board, row, col, player):
                return self._terminal_reward(player)
            last_move = (row, col)
            player = 3 - player
        # A rollout cutoff is a draw outcome. Tree selection still supplies the
        # value signal from many different prefixes, avoiding a random horizon
        # score that would depend on an arbitrary static evaluator.
        return self.DRAW_REWARD

    def _simulate(self, root, root_board):
        board = [row[:] for row in root_board]
        node = root
        player = root.player_to_move
        winner = root.terminal
        path = [root]
        last_move = None

        # Selection follows fully expanded children until a terminal or a node
        # with an untried move is reached.
        while winner is None and not node.untried and node.children:
            self._check_time()
            node = self._select_child(node)
            row, col = node.move
            board[row][col] = player
            last_move = (row, col)
            if self._wins(board, row, col, player):
                winner = player
            else:
                player = 3 - player
            path.append(node)

        if winner is None and node.untried:
            self._check_time()
            # Candidate lists are statically ranked; a random top-three choice
            # gives UCT different first visits without losing tactical priority.
            index = self.rng.randrange(min(3, len(node.untried)))
            row, col = node.untried.pop(index)
            board[row][col] = player
            if self._wins(board, row, col, player):
                winner = player
                child_moves = []
            else:
                next_player = 3 - player
                child_moves = self._candidate_moves(board, next_player, anchor=(row, col))
                player = next_player
            child = _Node(node, (row, col), player, child_moves, winner)
            node.children.append(child)
            self.stats["tree_nodes"] += 1
            node = child
            path.append(node)

        if winner is None:
            reward = self._rollout(board, player, last_move)
        else:
            reward = self._terminal_reward(winner)
        for visited in path:
            visited.visits += 1
            visited.value_sum += reward
        return reward

    def get_move(self, board, last_opponent_move, time_limit):
        """Return a legal move using MCTS until the internal deadline."""
        start = time.perf_counter()
        if not math.isfinite(time_limit) or time_limit <= 0:
            raise ValueError("time_limit must be positive and finite")
        n = self.board_size
        if len(board) != n or any(len(row) != n for row in board):
            raise ValueError("Board dimensions do not match board_size")
        position = [row[:] for row in board]
        empties = self._all_empty(position)
        if not empties:
            raise ValueError("No legal move on a full board")
        center = (n - 1) / 2.0
        fallback = min(empties, key=lambda move: (
            (move[0] - center) ** 2 + (move[1] - center) ** 2, move))
        self.deadline = start + time_limit * self.TIME_FRACTION
        self.stats = {
            "simulations": 0, "tree_nodes": 0, "root_visits": 0,
            "root_children": 0, "rollout_plies": 0, "elapsed": 0.0,
            "stop_reason": "budget", "timed_out": False,
            "selected_move_visits": 0, "selected_move_mean": 0.0,
            "candidate_count": 0,
        }
        try:
            if len(empties) == n * n:
                self.stats["stop_reason"] = "opening"
                return (n // 2, n // 2)
            # Preserve the deterministic tactical guarantees of the minimax
            # family before spending budget on stochastic simulations.
            for player in (self.player_id, 3 - self.player_id):
                forced = []
                for row, col in empties:
                    self._check_time()
                    position[row][col] = player
                    try:
                        if self._wins(position, row, col, player):
                            forced.append((row, col))
                    finally:
                        position[row][col] = 0
                if forced:
                    self.stats["stop_reason"] = "win" if player == self.player_id else "block"
                    return forced[0]

            self.rng.seed(self._seed_for_board(position))
            root_moves = self._candidate_moves(position, self.player_id)
            if not root_moves:
                return fallback
            self.stats["candidate_count"] = len(root_moves)
            root = _Node(None, None, self.player_id, root_moves)
            self.stats["tree_nodes"] = 1
            while True:
                self._check_time()
                self._simulate(root, position)
                self.stats["simulations"] += 1
            # The loop exits through _SearchTimeout under normal operation.
        except _SearchTimeout:
            self.stats["timed_out"] = True
            self.stats["stop_reason"] = "budget"
        finally:
            self.stats["elapsed"] = time.perf_counter() - start

        self.stats["root_visits"] = root.visits if 'root' in locals() else 0
        self.stats["root_children"] = len(root.children) if 'root' in locals() else 0
        if 'root' not in locals() or not root.children:
            return fallback
        # Robust child: visits are the primary decision statistic, with mean
        # value and coordinate as deterministic tie breaks.
        selected = max(root.children, key=lambda child: (
            child.visits, child.mean_value, -child.move[0], -child.move[1]))
        self.stats["selected_move_visits"] = selected.visits
        self.stats["selected_move_mean"] = selected.mean_value
        return selected.move


if __name__ == "__main__":
    # Small protocol smoke test without requiring the GUI.
    ai = GomokuAI(1, 9, 4)
    print(ai.get_move([[0] * 9 for _ in range(9)], None, 0.1), ai.stats)

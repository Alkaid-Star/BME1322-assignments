"""可调参的 MiniMax + Alpha-Beta：迭代加深与有限候选搜索。

决策流程：准备合法保底落点 → 检查直接取胜与防守 → 搜索邻域候选着法。
深度截断后，使用随连珠数 K 自适应的窗口评估函数判断局面优劣。

评估权重与 ai_minimax_v0.py 保持一致；只调整搜索深度、候选范围及数量。
本文件可由课程 arena.py 单独加载，无第三方依赖和本地模块依赖。
"""

import math
import time

NAME = "MiniMax Tuned"  # 与原始基线区分，便于裁判统计。
DIRECTIONS = ((0, 1), (1, 0), (1, 1), (1, -1))  # 横、竖、主对角线、副对角线。


class _SearchTimeout(Exception):
    """内部中断信号：逐层退出搜索，由 get_move 捕获并返回已有结果。"""

    pass


class GomokuAI:
    """每局创建一个实例；棋色、棋盘边长 N 和目标连珠数 K 由裁判传入。"""

    # 默认值来自本机参数筛选与对局实验，详见 tuning_report.md。
    # 深度/半径应至少为 1；候选数量为 0 时表示不限制。
    MAX_DEPTH = 6
    CANDIDATE_RADIUS = 2
    MAX_CANDIDATES = 12
    ITERATIVE_DEEPENING = True
    WIN_SCORE = 1_000_000_000.0  # 终局得分必须明显大于普通局面评估值。

    def __init__(self, player_id, board_size, win_length):
        """保存对局参数，并预计算本局评估所需的窗口与棋子数量权重。"""
        if player_id not in (1, 2):
            raise ValueError("player_id must be 1 or 2")
        if not (3 <= win_length <= board_size):
            raise ValueError("Expected 3 <= K <= N")
        self.player_id = player_id
        self.board_size = board_size
        self.win_length = win_length
        # 窗口是某一方向上连续 K 个格子的坐标；只保留终点未越界的窗口。
        # 构造时预计算坐标，避免每次评估重新生成；相邻窗口允许重叠。
        self.windows = []
        for r in range(board_size):
            for c in range(board_size):
                for dr, dc in DIRECTIONS:
                    er = r + (win_length - 1) * dr
                    ec = c + (win_length - 1) * dc
                    if 0 <= er < board_size and 0 <= ec < board_size:
                        self.windows.append(tuple(
                            (r + i * dr, c + i * dc) for i in range(win_length)
                        ))
        # weights[count] 表示未被对方阻断的窗口中，有 count 枚棋子的价值。
        # 指数增长使接近 K 连的窗口更重要；用 K-1 调整不同规则下的权重。
        # 搜索中形成 K 连时直接给终局分，不再依赖这里的启发式评分。
        self.weights = [0.0] + [
            10.0 ** (4 * count / (win_length - 1))
            for count in range(1, win_length + 1)
        ]
        # 候选排序只需检查经过落点的窗口，不必为每个候选评估整张棋盘。
        self.cell_windows = {(r, c): [] for r in range(board_size) for c in range(board_size)}
        for window in self.windows:
            for cell in window:
                self.cell_windows[cell].append(window)
        self.deadline = 0.0  # 当前这一步搜索的内部截止时刻。
        self.stats = {}  # 每次 get_move 重置，便于实验时读取搜索统计。

    def _check_time(self):
        """使用单调高精度时钟检查预算，避免系统时间调整影响搜索计时。"""
        if time.perf_counter() >= self.deadline:
            raise _SearchTimeout

    def _wins(self, board, r, c, player):
        """假设 player 刚在 (r, c) 落子，检查经过该点是否形成至少 K 连。"""
        n = self.board_size
        for dr, dc in DIRECTIONS:
            # 当前落子计为 1，再沿同一直线的正反两侧累加同色棋子。
            count = 1
            for sign in (-1, 1):
                rr, cc = r + sign * dr, c + sign * dc
                while 0 <= rr < n and 0 <= cc < n and board[rr][cc] == player:
                    count += 1
                    rr, cc = rr + sign * dr, cc + sign * dc
            if count >= self.win_length:  # 长连同样获胜，无禁手。
                return True
        return False

    def _candidates(self, board, player=None):
        """生成指定半径内的空位，按攻防潜力排序后保留前 MAX_CANDIDATES 个。

        每一层都优先保留直接取胜及必须防守的位置，不让数量上限丢掉它们。
        对非强制着法的筛选会损失搜索覆盖范围，因此必须用对局检验参数。
        """
        self._check_time()
        n = self.board_size
        radius = self.CANDIDATE_RADIUS
        player = self.player_id if player is None else player
        candidates = set()  # 多枚棋子的邻域可能重叠，用集合去重。
        occupied = False
        for r in range(n):
            self._check_time()
            for c in range(n):
                if not board[r][c]:
                    continue
                occupied = True
                for rr in range(max(0, r - radius), min(n, r + radius + 1)):
                    for cc in range(max(0, c - radius), min(n, c + radius + 1)):
                        if board[rr][cc] == 0:
                            candidates.add((rr, cc))
        if not occupied:
            self._candidate_counts = (1, 1)
            return [(n // 2, n // 2)]
        ranked, wins, blocks = [], [], []
        center = (n - 1) / 2
        for r, c in sorted(candidates):
            self._check_time()
            score, win, block = 0.0, False, False
            for window in self.cell_windows[r, c]:
                own = other = 0
                for rr, cc in window:
                    value = board[rr][cc]
                    if value == player:
                        own += 1
                    elif value:
                        other += 1
                    if own and other:
                        break
                if not other:
                    score += self.weights[own + 1] - self.weights[own]
                    win |= own == self.win_length - 1
                if not own:
                    score += self.weights[other + 1] - self.weights[other]
                    block |= other == self.win_length - 1
            if win:
                wins.append((r, c))
            if block:
                blocks.append((r, c))
            ranked.append((-score, (r - center) ** 2 + (c - center) ** 2, r, c))
        # 能立即赢时无需考虑其他点；否则有直接威胁时必须先防守。
        if wins or blocks:
            selected = wins or blocks
        else:
            ranked.sort()
            if self.MAX_CANDIDATES:
                ranked = ranked[:self.MAX_CANDIDATES]
            selected = [(r, c) for _, _, r, c in ranked]
        self._candidate_counts = (len(candidates), len(selected))
        return selected

    def _evaluate(self, board):
        """始终从本 AI 的视角评分：正分有利于己方，负分有利于对方。"""
        score = 0.0
        for index, window in enumerate(self.windows):
            # 批量检查时间，兼顾中断响应速度和计时本身的开销。
            if index % 32 == 0:
                self._check_time()
            own = other = 0
            for r, c in window:
                value = board[r][c]
                if value == self.player_id:
                    own += 1
                elif value:
                    other += 1
                if own and other:
                    # 同一窗口已有双方棋子，不可能成为任一方的完整 K 连。
                    break
            # 只含己方棋子的窗口加分，只含对方棋子的窗口减分；空窗口记零。
            if own and not other:
                score += self.weights[own]
            elif other and not own:
                score -= self.weights[other]
        # 用“窗口数 × 单窗口最大权重”归一化，将评估值限制在 ±100 万内，
        # 确保任何普通局面的评分都不会压过 WIN_SCORE 表示的确定胜负。
        normalizer = max(1, len(self.windows)) * self.weights[-1]
        return score / normalizer * 1_000_000

    def _search(self, board, depth, player, alpha, beta, ply):
        """执行带 Alpha-Beta 剪枝的递归 MiniMax 搜索。

        depth：还能搜索多少次落子；player：当前轮到谁落子。
        alpha：最大化一方当前已知的得分下界；beta：最小化一方的得分上界。
        ply：从根节点起的搜索层数，用于优先选择更快获胜、较晚失败的分支。
        """
        self._check_time()
        self.stats["nodes"] += 1
        if depth == 0:
            # 搜索深度耗尽，用启发式评估替代继续展开。
            return self._evaluate(board)
        candidates = self._candidates(board, player)
        if not candidates:
            # 无合法落点且此前未判定获胜，按和棋返回中性分值。
            return 0.0
        # 评分视角始终不变：己方取最大值，对方取最小值。
        maximize = player == self.player_id
        best = -math.inf if maximize else math.inf
        for r, c in candidates:
            self._check_time()
            board[r][c] = player
            try:
                if self._wins(board, r, c, player):
                    # 先判胜再递归，避免把已结束的棋局继续展开。
                    value = (self.WIN_SCORE - ply) * (1 if maximize else -1)
                else:
                    value = self._search(board, depth - 1, 3 - player,
                                         alpha, beta, ply + 1)
            finally:
                # 即使深层搜索因超时抛出异常，也必须撤销当前试探落子。
                board[r][c] = 0
            if maximize:
                best = max(best, value)
                alpha = max(alpha, best)
            else:
                best = min(best, value)
                beta = min(beta, best)
            if alpha >= beta:
                # 该分支已不可能改善祖先节点的选择，跳过剩余兄弟着法。
                self.stats["cutoffs"] += 1
                break
        return best

    def get_move(self, board, last_opponent_move, time_limit):
        """统一协议入口：在时限内返回一个合法的 (row, col) 元组。

        board 中 0 表示空位、1 表示黑棋、2 表示白棋，坐标从 0 开始。
        last_opponent_move 为协议保留参数；直接读取完整棋盘，不依赖它。
        """
        start = time.perf_counter()
        if not math.isfinite(time_limit) or time_limit <= 0:
            raise ValueError("time_limit must be positive and finite")
        self.deadline = start + time_limit * 0.85  # 预留 15% 余量用于退出搜索与返回。
        n = self.board_size
        if len(board) != n or any(len(row) != n for row in board):
            raise ValueError("Board dimensions do not match board_size")
        position = [row[:] for row in board]  # 只修改内部副本，保持传入棋盘不变。
        empties = [(r, c) for r in range(n) for c in range(n) if not position[r][c]]
        if not empties:
            raise ValueError("No legal move on a full board")
        # 搜索开始前就准备保底落点：选择距离中心最近的空位，同分按坐标决定。
        # 即使时间不足以完成第一个搜索分支，也有合法坐标可返回。
        center = (n - 1) / 2
        best_move = min(empties, key=lambda p: (
            (p[0] - center) ** 2 + (p[1] - center) ** 2, p
        ))
        # nodes：递归节点数；cutoffs：剪枝次数；completed_root_moves：
        # 已完成根节点着法搜索的数量（包括通过 Alpha-Beta 剪枝提前返回的分支）。
        self.stats = {"nodes": 0, "cutoffs": 0, "completed_root_moves": 0,
                      "depth": self.MAX_DEPTH, "completed_depth": 0,
                      "root_candidates_generated": 0, "root_candidates_kept": 0,
                      "iterations": [], "stop_reason": "depth_limit", "timed_out": False}
        try:
            if len(empties) == n * n:
                # 空棋盘首手采用中心启发式，不必展开大量对称局面。
                self.stats["stop_reason"] = "opening"
                return best_move
            # 在邻域筛选前遍历全部空位，先找己方一步获胜点，再找对方的威胁。
            for player in (self.player_id, 3 - self.player_id):
                winning_moves = []
                for r, c in empties:
                    self._check_time()
                    position[r][c] = player
                    try:
                        if self._wins(position, r, c, player):
                            winning_moves.append((r, c))
                    finally:
                        position[r][c] = 0
                if winning_moves:
                    # 能直接获胜就取胜，否则阻挡对方的一个直接获胜点。
                    # 若对方有多个不同的获胜点，单步防守通常已无法全部化解。
                    self.stats["stop_reason"] = "win" if player == self.player_id else "block"
                    return winning_moves[0]
            candidates = self._candidates(position, self.player_id)
            self.stats["root_candidates_generated"], self.stats["root_candidates_kept"] = self._candidate_counts
            best_move = candidates[0]
            depth_limit = min(self.MAX_DEPTH, len(empties))
            depths = range(1, depth_limit + 1) if self.ITERATIVE_DEEPENING else [depth_limit]
            for depth in depths:
                iteration_start = time.perf_counter()
                best_value, alpha = -math.inf, -math.inf
                iteration_move = best_move
                # 上一轮最佳着法先搜索，帮助更深一轮尽早建立有效的剪枝边界。
                ordered = [best_move] + [move for move in candidates if move != best_move]
                for r, c in ordered:
                    self._check_time()
                    position[r][c] = self.player_id
                    try:
                        value = self._search(position, depth - 1,
                                             3 - self.player_id, alpha, math.inf, 1)
                    finally:
                        position[r][c] = 0
                    self.stats["completed_root_moves"] += 1
                    if value > best_value:
                        best_value, iteration_move = value, (r, c)
                    alpha = max(alpha, best_value)
                    # 尚无完整迭代时才更新临时保底；否则保留上一轮的完整结果。
                    if self.stats["completed_depth"] == 0:
                        best_move = iteration_move
                best_move = iteration_move
                self.stats["completed_depth"] = depth
                self.stats["iterations"].append({"depth": depth, "move": best_move,
                                                 "elapsed": time.perf_counter() - iteration_start})
                if abs(best_value) >= self.WIN_SCORE - n * n:
                    # 这是当前筛选后的搜索树得出的胜负判断，不是全着法数学证明。
                    self.stats["stop_reason"] = "terminal_in_selected_tree"
                    break
        except _SearchTimeout:
            # 内部预算耗尽并不向裁判抛异常，保留已有最佳着法或最初的保底落点。
            self.stats["timed_out"] = True
            self.stats["stop_reason"] = "budget"
        finally:
            # 直接取胜、空棋盘首手和提前中断等路径也会记录实际耗时。
            self.stats["elapsed"] = time.perf_counter() - start
        return best_move

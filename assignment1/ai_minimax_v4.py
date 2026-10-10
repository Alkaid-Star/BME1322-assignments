"""MiniMax + Alpha-Beta v4：完整 PV 与仅保存着法的置换表。

独立文件，沿用 v3 的评估权重、候选集合和 85% 时间预算。先筛选候选，
再按上一轮匹配路径的 PV、相同局面的 TT 着法、原有静态顺序搜索。
置换表不缓存分数，不直接剪枝；每次 get_move 清空，在迭代之间复用。
两个增量整数位棋盘加行棋方构成精确键，无需概率性的 Zobrist 签名。
"""

import math
import time

NAME = "MiniMax Tuned v4 PV+TT"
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
    USE_PV = True
    USE_TT = True
    MAX_TT_ENTRIES = 20_000

    # 1 秒配对筛选中 balanced 与 threat 均为 5 胜 3 负，按预定同分规则
    # 选择 balanced；详见 weight_tuning_report.md。这些工作参数不是全局最优。
    # 每个元组依次对应 open_ends=0/1/2，即封闭、单端开放、双端开放。
    WEIGHT_EXPONENT = 4.0
    RUN_FACTORS_NEAR = (0.0, 4.0, 12.0)   # K-1 连
    RUN_FACTORS_PRE = (0.0, 1.0, 3.0)    # K-2 连
    RUN_FACTORS_OTHER = (0.0, 0.5, 1.2)  # 更短连续棋段
    GAP_ONE_NEAR_FACTOR = 2.0             # K-1 子、一个空隙
    GAP_ONE_FACTOR = 1.0                  # 其他一个空隙棋型
    GAP_TWO_FACTOR = 0.15                 # 两个空隙棋型
    OPEN_END_BONUS = 0.25
    OPPONENT_SCORE_MULTIPLIER = 1.0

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
        # v2 评估使用四个方向上的最长线。每条线只保存一次，避免在每个
        # 叶节点重复构造行、列和两类对角线的坐标。
        self.lines = self._build_lines()
        # 与 K 自适应的棋型基础权重。K 连本身只作为终局分处理，普通评估
        # 最高只使用 K-1 连，避免启发式分数压过 WIN_SCORE。
        self.pattern_weights = [0.0] + [
            10.0 ** (self.WEIGHT_EXPONENT * count / (win_length - 1))
            for count in range(1, win_length + 1)
        ]
        self.deadline = 0.0  # 当前这一步搜索的内部截止时刻。
        self.stats = {}  # 每次 get_move 重置，便于实验时读取搜索统计。
        self._tt = {}
        self._stones = [0, 0, 0]  # 索引 1/2 为双方占用格子的整数位图。
        self._cell_bits = [[1 << (r * board_size + c) for c in range(board_size)]
                           for r in range(board_size)]
        self._previous_pv = ()
        self._pv_lines = []

    def _position_key(self, player):
        # N/K 固定在实例中；表每步清空，因此键只需棋盘与行棋方。
        return self._stones[1], self._stones[2], player

    def _remember_move(self, player, move):
        """仅在节点正常返回时保存排序建议，含剪枝节点，不保存评分。"""
        if not self.USE_TT or move is None:
            return
        key = self._position_key(player)
        # 满表后仍更新已有键；避免清空或淘汰引入耗时尖峰。
        if key in self._tt or len(self._tt) < self.MAX_TT_ENTRIES:
            self._tt[key] = move
            self.stats["tt_stores"] += 1

    def _order_candidates(self, candidates, player, pv_hint):
        """只重排既有候选；不能添加被筛除的点或削弱取胜/防守优先级。"""
        preferred = []
        if self.USE_PV and pv_hint and pv_hint[0] in candidates:
            preferred.append(pv_hint[0])
            self.stats["pv_hits"] += 1
            self.stats["pv_promotions"] += int(pv_hint[0] != candidates[0])
        if self.USE_TT:
            self.stats["tt_probes"] += 1
            move = self._tt.get(self._position_key(player))
            if move is not None:
                self.stats["tt_hits"] += 1
                if move in candidates:
                    self.stats["tt_usable"] += 1
                    if move not in preferred:
                        self.stats["tt_promotions"] += int(candidates.index(move) > len(preferred))
                        preferred.append(move)
        if not preferred:
            return candidates
        return preferred + [move for move in candidates if move not in preferred]

    def _build_lines(self):
        """预计算四个方向的最长直线坐标。"""
        n = self.board_size
        lines = []
        lines.extend(tuple((r, c) for c in range(n)) for r in range(n))
        lines.extend(tuple((r, c) for r in range(n)) for c in range(n))

        # 主对角线：从第一行和第一列的边界开始。
        for start_c in range(n):
            line = []
            r, c = 0, start_c
            while r < n and c < n:
                line.append((r, c))
                r += 1
                c += 1
            lines.append(tuple(line))
        for start_r in range(1, n):
            line = []
            r, c = start_r, 0
            while r < n and c < n:
                line.append((r, c))
                r += 1
                c += 1
            lines.append(tuple(line))

        # 副对角线：从第一行和最后一列的边界开始。
        for start_c in range(n):
            line = []
            r, c = 0, start_c
            while r < n and c >= 0:
                line.append((r, c))
                r += 1
                c -= 1
            lines.append(tuple(line))
        for start_r in range(1, n):
            line = []
            r, c = start_r, n - 1
            while r < n and c >= 0:
                line.append((r, c))
                r += 1
                c -= 1
            lines.append(tuple(line))
        return tuple(lines)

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

    def _run_value(self, length, open_ends):
        """给一个连续棋子段评分，区分活棋、眠棋和封闭棋。"""
        if length <= 0:
            return 0.0
        if length >= self.win_length:
            return self.WIN_SCORE * 0.25
        base = self.pattern_weights[length]
        k = self.win_length
        if length == k - 1:
            factors = self.RUN_FACTORS_NEAR
        elif length == max(1, k - 2):
            factors = self.RUN_FACTORS_PRE
        else:
            factors = self.RUN_FACTORS_OTHER
        return base * factors[min(open_ends, 2)]

    def _line_score(self, values, player):
        """评分一条线上的连续棋型和带空隙棋型。"""
        k = self.win_length
        other = 3 - player
        total = 0.0

        # 连续棋子段：边界或对手棋子都会阻断棋段，空位才算开放端。
        index = 0
        while index < len(values):
            if values[index] != player:
                index += 1
                continue
            start = index
            while index < len(values) and values[index] == player:
                index += 1
            end = index - 1
            open_ends = 0
            if start > 0 and values[start - 1] == 0:
                open_ends += 1
            if end + 1 < len(values) and values[end + 1] == 0:
                open_ends += 1
            total += self._run_value(end - start + 1, open_ends)

        # 跳连：只统计没有对手棋子、且接近 K 连的窗口，避免把普通空窗
        # 大量计分。窗口外的空位用于区分开放程度。
        minimum_own = max(2, k - 2)
        if k >= 3:
            for start in range(max(0, len(values) - k + 1)):
                segment = values[start:start + k]
                own = segment.count(player)
                gaps = segment.count(0)
                if own < minimum_own or gaps not in (1, 2) or other in segment:
                    continue
                open_ends = 0
                if start > 0 and values[start - 1] == 0:
                    open_ends += 1
                after = start + k
                if after < len(values) and values[after] == 0:
                    open_ends += 1
                base = self.pattern_weights[own]
                if gaps == 1:
                    factor = (self.GAP_ONE_NEAR_FACTOR
                              if own == k - 1 else self.GAP_ONE_FACTOR)
                else:
                    factor = self.GAP_TWO_FACTOR
                total += base * factor * (1.0 + self.OPEN_END_BONUS * open_ends)
        return total

    def _evaluate(self, board):
        """从本 AI 视角评分：开放棋型和跳连威胁会得到额外分数。"""
        own_score = other_score = 0.0
        for index, line in enumerate(self.lines):
            if index % 8 == 0:
                self._check_time()
            values = [board[r][c] for r, c in line]
            own_score += self._line_score(values, self.player_id)
            other_score += self._line_score(values, 3 - self.player_id)

        # 归一化后仍保持普通评估远小于确定胜负分。限制上界也能防止
        # 大棋盘上大量重叠窗口把启发式分数推得过大。
        normalizer = max(1.0, len(self.lines) * self.pattern_weights[-1] * 2.0)
        score = (own_score - self.OPPONENT_SCORE_MULTIPLIER * other_score)
        score = score / normalizer * 1_000_000
        return max(-self.WIN_SCORE * 0.1, min(self.WIN_SCORE * 0.1, score))

    def _search(self, board, depth, player, alpha, beta, ply, pv_hint=()):
        """执行带 Alpha-Beta 剪枝的递归 MiniMax 搜索。

        depth：还能搜索多少次落子；player：当前轮到谁落子。
        alpha：最大化一方当前已知的得分下界；beta：最小化一方的得分上界。
        ply：从根节点起的搜索层数，用于优先选择更快获胜、较晚失败的分支。
        """
        self._check_time()
        self.stats["nodes"] += 1
        self._pv_lines[ply] = ()
        if depth == 0:
            # 搜索深度耗尽，用启发式评估替代继续展开。
            self.stats["evaluations"] += 1
            return self._evaluate(board)
        candidates = self._candidates(board, player)
        if not candidates:
            # 无合法落点且此前未判定获胜，按和棋返回中性分值。
            return 0.0
        candidates = self._order_candidates(candidates, player, pv_hint)
        self.stats["expanded_nodes"] += 1
        # 评分视角始终不变：己方取最大值，对方取最小值。
        maximize = player == self.player_id
        best = -math.inf if maximize else math.inf
        best_move, best_line = None, ()
        for index, (r, c) in enumerate(candidates):
            self._check_time()
            board[r][c] = player
            if self.USE_TT:
                self._stones[player] ^= self._cell_bits[r][c]
            try:
                child_line = ()
                if self._wins(board, r, c, player):
                    # 先判胜再递归，避免把已结束的棋局继续展开。
                    value = (self.WIN_SCORE - ply) * (1 if maximize else -1)
                else:
                    # PV 只沿完全匹配的路径向下传递，兄弟分支不能借用它。
                    child_hint = (pv_hint[1:] if self.USE_PV and pv_hint
                                  and (r, c) == pv_hint[0] else ())
                    value = self._search(board, depth - 1, 3 - player,
                                         alpha, beta, ply + 1, child_hint)
                    child_line = self._pv_lines[ply + 1]
            finally:
                # 即使深层搜索因超时抛出异常，也必须撤销当前试探落子。
                board[r][c] = 0
                if self.USE_TT:
                    self._stones[player] ^= self._cell_bits[r][c]
            if (maximize and value > best) or (not maximize and value < best):
                best_move, best_line = (r, c), ((r, c),) + child_line
            if maximize:
                best = max(best, value)
                alpha = max(alpha, best)
            else:
                best = min(best, value)
                beta = min(beta, best)
            if alpha >= beta:
                # 该分支已不可能改善祖先节点的选择，跳过剩余兄弟着法。
                self.stats["cutoffs"] += 1
                self.stats["first_move_cutoffs"] += int(index == 0)
                break
        self._pv_lines[ply] = best_line
        self._remember_move(player, best_move)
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
                      "iterations": [], "stop_reason": "depth_limit", "timed_out": False,
                      "evaluations": 0, "expanded_nodes": 0, "first_move_cutoffs": 0,
                      "pv_hits": 0, "pv_promotions": 0, "tt_probes": 0,
                      "tt_hits": 0, "tt_usable": 0, "tt_promotions": 0,
                      "tt_stores": 0, "pv": (), "root_value": None}
        # 每次请求从冷表开始，跨迭代共享。撤销落子时也同步恢复位棋盘。
        self._tt.clear()
        self._stones = [0, 0, 0]
        self._previous_pv = ()
        self._pv_lines = [()] * (min(self.MAX_DEPTH, len(empties)) + 1)
        try:
            if self.USE_TT:
                for r, row in enumerate(position):
                    self._check_time()
                    for c, player in enumerate(row):
                        if player:
                            self._stones[player] |= self._cell_bits[r][c]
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
                nodes_start = self.stats["nodes"]
                best_value, alpha = -math.inf, -math.inf
                iteration_move = best_move
                iteration_pv = ()
                # 上一轮最佳着法先搜索，帮助更深一轮尽早建立有效的剪枝边界。
                ordered = [best_move] + [move for move in candidates if move != best_move]
                hint = self._previous_pv if self.USE_PV else ()
                ordered = self._order_candidates(ordered, self.player_id, hint)
                for r, c in ordered:
                    self._check_time()
                    position[r][c] = self.player_id
                    if self.USE_TT:
                        self._stones[self.player_id] ^= self._cell_bits[r][c]
                    try:
                        child_hint = hint[1:] if hint and (r, c) == hint[0] else ()
                        value = self._search(position, depth - 1,
                                             3 - self.player_id, alpha, math.inf, 1, child_hint)
                    finally:
                        position[r][c] = 0
                        if self.USE_TT:
                            self._stones[self.player_id] ^= self._cell_bits[r][c]
                    self.stats["completed_root_moves"] += 1
                    if value > best_value:
                        best_value, iteration_move = value, (r, c)
                        iteration_pv = ((r, c),) + self._pv_lines[1]
                    alpha = max(alpha, best_value)
                    # 尚无完整迭代时才更新临时保底；否则保留上一轮的完整结果。
                    if self.stats["completed_depth"] == 0:
                        best_move = iteration_move
                best_move = iteration_move
                # 只有完整迭代才提交 PV 和根评分；中断时继续使用上一轮。
                self._previous_pv = iteration_pv
                self.stats["pv"] = iteration_pv
                self.stats["root_value"] = best_value
                self._remember_move(self.player_id, best_move)
                self.stats["completed_depth"] = depth
                self.stats["iterations"].append({"depth": depth, "move": best_move,
                                                 "value": best_value, "pv": iteration_pv,
                                                 "nodes": self.stats["nodes"] - nodes_start,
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
            self.stats["tt_entries"] = len(self._tt)
        return best_move

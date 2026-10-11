"""Tkinter interface for human/human, human/AI, and AI/AI Gomoku."""

import math
from pathlib import Path
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from ai_runner import AIPlayer
from gomoku_game import BLACK, WHITE, GomokuGame

BASE_DIR = Path(__file__).resolve().parent
MODES = ("人人对战", "人机对战", "机机对战")
PLAYER_NAMES = {BLACK: "黑方", WHITE: "白方"}
BG = "#edf1f4"
INK = "#182b39"
MUTED = "#647583"
ACCENT = "#176b58"
BOARD_BG = "#f3e7ce"
FONT = "Microsoft YaHei UI"


class GomokuApp:
    def __init__(self, root, board_size=15, win_length=5, time_limit=5.0):
        self.root = root
        self.root.title("Gomoku · 广义五子棋")
        self.root.geometry("1180x850")
        self.root.minsize(1020, 790)
        self.root.configure(bg=BG)
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.models = {
            "正式版 · MiniMax v6": BASE_DIR / "gomoku_ai.py",
            "MiniMax v0": BASE_DIR / "ai_minimax_v0.py",
            "MiniMax v1 · 迭代加深": BASE_DIR / "ai_minimax_v1.py",
            "MiniMax v2 · 棋型评估": BASE_DIR / "ai_minimax_v2.py",
            "MiniMax v3 · 棋型调权": BASE_DIR / "ai_minimax_v3.py",
            "MiniMax v4 · PV/TT 排序": BASE_DIR / "ai_minimax_v4.py",
            "MiniMax v5 · 增量威胁/PVS": BASE_DIR / "ai_minimax_v5.py",
            "MiniMax v6 · 连续冲四/减深": BASE_DIR / "ai_minimax_v6.py",
            "MCTS/UCT v1": BASE_DIR / "ai_mcts_v1.py",
            "MCTS/UCT v2": BASE_DIR / "ai_mcts_v2.py",
            "随机 AI": BASE_DIR / "random_ai.py",
        }
        self.board_var = tk.StringVar(value=str(board_size))
        self.win_var = tk.StringVar(value=str(win_length))
        self.time_var = tk.StringVar(value=str(time_limit))
        self.mode_var = tk.StringVar(value=MODES[1])
        self.human_var = tk.StringVar(value="黑方（先手）")
        self.ai_vars = {p: tk.StringVar(value=next(iter(self.models))) for p in (BLACK, WHITE)}
        self.status_var = tk.StringVar()
        self.detail_var = tk.StringVar()
        self.players_var = tk.StringVar()
        self.moves_var = tk.StringVar(value="0 手")
        self.rule_var = tk.StringVar()
        self.game = None
        self.workers = {}
        self.humans = set()
        self.active_names = {}
        self.closed = False
        self.paused = False
        self.after_id = None
        self.next_move_at = 0.0
        self.hover_cell = None
        self.geometry = None
        self.active_time_limit = time_limit
        self.active_mode = self.mode_var.get()
        self._build()
        self._update_controls()
        self.start_game()
        self.after_id = self.root.after(30, self._tick)

    def _label(self, parent, text, size=10, color=INK, bold=False, **kwargs):
        return tk.Label(parent, text=text, bg=parent.cget("bg"), fg=color,
                        font=(FONT, size, "bold" if bold else "normal"), **kwargs)

    def _build(self):
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure("TCombobox", font=(FONT, 10), padding=4)
        style.configure("TSpinbox", font=(FONT, 10), padding=4)
        style.configure("TEntry", padding=5)
        style.map("TCombobox", fieldbackground=[("readonly", "#ffffff")],
                  foreground=[("disabled", "#9ba5ac")])

        header = tk.Frame(self.root, bg=INK, height=84)
        header.pack(fill="x")
        header.pack_propagate(False)
        self._label(header, "GOMOKU", 22, "white", True).pack(side="left", padx=(26, 16))
        self._label(header, "广义五子棋", 13, "#c5d3dc").pack(side="left")
        self._label(header, "连接思考 · 落子成局", 10, "#a7beb9").pack(side="right", padx=26)

        body = tk.Frame(self.root, bg=BG)
        body.pack(fill="both", expand=True, padx=20, pady=18)
        sidebar = tk.Frame(body, bg="white", width=296)
        sidebar.pack(side="left", fill="y", padx=(0, 18))
        sidebar.pack_propagate(False)
        config = tk.Frame(sidebar, bg="white")
        config.pack(fill="x", padx=20, pady=(14, 4))
        self._label(config, "对局设置", 14, bold=True).pack(anchor="w", pady=(0, 8))

        self._label(config, "对战模式", 9, MUTED).pack(anchor="w")
        self.mode_combo = ttk.Combobox(config, textvariable=self.mode_var, values=MODES,
                                       state="readonly")
        self.mode_combo.pack(fill="x", pady=(4, 7))
        self.mode_combo.bind("<<ComboboxSelected>>", self._update_controls)

        rules = tk.Frame(config, bg="white")
        rules.pack(fill="x")
        rules.columnconfigure((0, 1), weight=1)
        self._label(rules, "棋盘大小 N", 9, MUTED).grid(row=0, column=0, sticky="w")
        self._label(rules, "连珠数 K", 9, MUTED).grid(row=0, column=1, sticky="w", padx=(10, 0))
        self.n_spin = ttk.Spinbox(rules, from_=5, to=15, width=8, textvariable=self.board_var)
        self.n_spin.grid(row=1, column=0, sticky="ew", pady=(4, 7))
        self.k_spin = ttk.Spinbox(rules, from_=3, to=15, width=8, textvariable=self.win_var)
        self.k_spin.grid(row=1, column=1, sticky="ew", padx=(10, 0), pady=(4, 7))
        self.board_var.trace_add("write", self._sync_k_range)

        timing = tk.Frame(config, bg="white")
        timing.pack(fill="x")
        self._label(timing, "AI 每步时限（秒）", 9, MUTED).pack(side="left")
        ttk.Spinbox(timing, from_=0.1, to=30, increment=0.5, width=7,
                    textvariable=self.time_var).pack(side="right")

        human_row = tk.Frame(config, bg="white")
        human_row.pack(fill="x", pady=(8, 8))
        self._label(human_row, "玩家执棋", 9, MUTED).pack(side="left")
        self.human_combo = ttk.Combobox(human_row, textvariable=self.human_var, width=13,
                                        values=("黑方（先手）", "白方（后手）"), state="readonly")
        self.human_combo.pack(side="right")
        self.human_combo.bind("<<ComboboxSelected>>", self._update_controls)
        self.ai_combos = {}
        for player in (BLACK, WHITE):
            self._label(config, f"{PLAYER_NAMES[player]} AI", 9, MUTED).pack(anchor="w")
            combo = ttk.Combobox(config, textvariable=self.ai_vars[player],
                                 values=list(self.models), state="readonly")
            combo.pack(fill="x", pady=(3, 6))
            self.ai_combos[player] = combo

        self._button(config, "＋ 添加 AI 文件", self.add_ai, "#eaf0f2", INK).pack(fill="x")
        self._label(config, "设置将在新对局中生效", 9, MUTED).pack(anchor="w", pady=(6, 7))
        self._button(config, "开始 / 重新开始", self.start_game, ACCENT, "white").pack(fill="x")
        self.pause_button = self._button(config, "暂停对局", self.toggle_pause, "#eaf0f2", INK)
        self.pause_button.pack(fill="x", pady=(6, 0))

        log_frame = tk.Frame(sidebar, bg="white")
        log_frame.pack(fill="both", expand=True, padx=20, pady=(8, 16))
        self._label(log_frame, "落子记录", 10, bold=True).pack(anchor="w", pady=(0, 6))
        self.log = tk.Text(log_frame, height=4, bg="#f5f7f8", fg=MUTED, relief="flat",
                           font=(FONT, 9), padx=8, pady=6, state="disabled", wrap="word")
        scrollbar = ttk.Scrollbar(log_frame, command=self.log.yview)
        scrollbar.pack(side="right", fill="y")
        self.log.configure(yscrollcommand=scrollbar.set)
        self.log.pack(side="left", fill="both", expand=True)

        play_area = tk.Frame(body, bg="white")
        play_area.pack(side="left", fill="both", expand=True)
        info = tk.Frame(play_area, bg="white")
        info.pack(fill="x", padx=22, pady=(16, 12))
        tk.Label(info, textvariable=self.status_var, bg="white", fg=INK,
                 font=(FONT, 16, "bold")).pack(anchor="w")
        self.detail_label = tk.Label(info, textvariable=self.detail_var, bg="white", fg=MUTED,
                                      font=(FONT, 9), wraplength=690, justify="left")
        self.detail_label.pack(anchor="w", pady=(5, 0))
        self.players_label = tk.Label(info, textvariable=self.players_var, bg="white", fg=ACCENT,
                                       font=(FONT, 9), wraplength=690, justify="left")
        self.players_label.pack(anchor="w", pady=(7, 0))
        play_area.bind("<Configure>", lambda event: self._wrap_status(event.width))
        self.canvas = tk.Canvas(play_area, bg=BOARD_BG, highlightthickness=0)
        self.canvas.pack(fill="both", expand=True, padx=16)
        self.canvas.bind("<Configure>", lambda event: self._draw_board())
        self.canvas.bind("<Button-1>", self._on_click)
        self.canvas.bind("<Motion>", self._on_hover)
        self.canvas.bind("<Leave>", self._clear_hover)
        footer = tk.Frame(play_area, bg="white")
        footer.pack(fill="x", padx=22, pady=12)
        tk.Label(footer, textvariable=self.rule_var, bg="white", fg=MUTED,
                 font=(FONT, 9)).pack(side="left")
        tk.Label(footer, textvariable=self.moves_var, bg="white", fg=INK,
                 font=(FONT, 10, "bold")).pack(side="right")

    def _button(self, parent, text, command, bg, fg):
        return tk.Button(parent, text=text, command=command, bg=bg, fg=fg,
                         activebackground=bg, activeforeground=fg, relief="flat",
                         borderwidth=0, font=(FONT, 10, "bold"), pady=6, cursor="hand2")

    def _wrap_status(self, width):
        for label in (self.detail_label, self.players_label):
            label.configure(wraplength=max(200, width - 44))

    def _sync_k_range(self, *_):
        try:
            n = int(self.board_var.get())
            if 5 <= n <= 15:
                self.k_spin.configure(to=n)
        except ValueError:
            pass

    def _selected_humans(self):
        mode = self.mode_var.get()
        if mode == MODES[0]:
            return {BLACK, WHITE}
        if mode == MODES[1]:
            return {BLACK if self.human_var.get().startswith("黑") else WHITE}
        return set()

    def _update_controls(self, event=None):
        self.human_combo.configure(state="readonly" if self.mode_var.get() == MODES[1] else "disabled")
        humans = self._selected_humans()
        for player, combo in self.ai_combos.items():
            combo.configure(state="disabled" if player in humans else "readonly")

    def add_ai(self):
        filename = filedialog.askopenfilename(parent=self.root, title="选择符合统一协议的 AI 文件",
                                              filetypes=[("Python AI", "*.py")])
        if not filename:
            return
        path = Path(filename).resolve()
        existing = next((name for name, value in self.models.items() if value == path), None)
        name = existing or path.stem
        if not existing:
            suffix = 2
            while name in self.models:
                name = f"{path.stem} ({suffix})"
                suffix += 1
            self.models[name] = path
        for combo in self.ai_combos.values():
            combo.configure(values=list(self.models))
        humans = self._selected_humans()
        target = WHITE if WHITE not in humans else BLACK
        self.ai_vars[target].set(name)

    def start_game(self):
        try:
            game = GomokuGame(int(self.board_var.get()), int(self.win_var.get()))
            limit = float(self.time_var.get())
            if not math.isfinite(limit) or not 0.1 <= limit <= 30:
                raise ValueError("每步时限必须在 0.1～30 秒之间。")
            humans = self._selected_humans()
            paths = {p: self.models[self.ai_vars[p].get()] for p in (BLACK, WHITE) if p not in humans}
            if any(not path.is_file() for path in paths.values()):
                raise ValueError("选中的 AI 文件不存在，请重新选择。")
        except (ValueError, KeyError) as exc:
            messagebox.showerror("设置无效", str(exc), parent=self.root)
            return
        self._stop_workers()
        self.game = game
        self.humans = humans
        self.active_time_limit = limit
        self.active_mode = self.mode_var.get()
        self.active_names = {p: "玩家" if p in humans else self.ai_vars[p].get() for p in (BLACK, WHITE)}
        self.players_var.set("   ·   ".join(f"{PLAYER_NAMES[p]}：{self.active_names[p]}" for p in (BLACK, WHITE)))
        self.rule_var.set(f"{game.board_size} × {game.board_size}  /  {game.win_length} 子及以上获胜  /  无禁手")
        self.paused = False
        self.pause_button.configure(text="暂停对局", state="normal")
        self.hover_cell = None
        self.next_move_at = time.perf_counter() + 0.25
        self.log.configure(state="normal")
        self.log.delete("1.0", "end")
        self.log.configure(state="disabled")
        self._append_log(f"新对局 · {self.active_mode} · 每步 {limit:g} 秒")
        for player, path in paths.items():
            try:
                self.workers[player] = AIPlayer(path, player, game.board_size, game.win_length)
            except Exception as exc:
                self.game.forfeit(player, f"{PLAYER_NAMES[player]} AI 启动失败：{exc}")
                self._stop_workers()
                break
        self._refresh_status()
        self._draw_board()

    def _stop_workers(self):
        for worker in self.workers.values():
            worker.close()
        self.workers.clear()

    def _ready(self):
        return not any(worker.state == "starting" for worker in self.workers.values())

    def _can_human_play(self):
        return (self.game is not None and not self.game.finished and not self.paused
                and self._ready() and self.game.current_player in self.humans)

    def _tick(self):
        if self.closed:
            return
        try:
            if self.game and not self.game.finished:
                for player, worker in list(self.workers.items()):
                    event = worker.poll()
                    if event is None:
                        continue
                    kind, payload, elapsed = event
                    if kind in ("error", "timeout"):
                        self._fail_ai(player, payload)
                        break
                    if kind == "move":
                        try:
                            if player != self.game.current_player:
                                raise ValueError("AI 在错误的回合返回落子")
                            self.game.play(*payload)
                        except (ValueError, TypeError) as exc:
                            self._fail_ai(player, f"非法落子：{exc}")
                            break
                        self._after_move(elapsed)
                        if self.game.finished:
                            break
                if not self.game.finished and not self.paused and self._ready():
                    player = self.game.current_player
                    worker = self.workers.get(player)
                    if (worker is not None and worker.state == "ready"
                            and time.perf_counter() >= self.next_move_at):
                        try:
                            worker.request_move(self.game.snapshot(), self.game.last_moves[3 - player],
                                                self.active_time_limit)
                        except (OSError, RuntimeError) as exc:
                            self._fail_ai(player, f"AI 调用失败：{exc}")
                self._refresh_status()
        finally:
            if not self.closed:
                self.after_id = self.root.after(30, self._tick)

    def _fail_ai(self, player, reason):
        self.game.forfeit(player, f"{PLAYER_NAMES[player]}：{reason}")
        self._append_log(self.game.result_reason)
        self._stop_workers()
        self._refresh_status()
        self._draw_board()

    def _after_move(self, elapsed=None):
        move = self.game.history[-1]
        timing = f" · {elapsed:.3f}s" if elapsed is not None else ""
        self._append_log(f"{len(self.game.history):02d}  {PLAYER_NAMES[move.player]}  ({move.row}, {move.col}){timing}")
        self.hover_cell = None
        self.next_move_at = time.perf_counter() + 0.30
        if self.game.finished:
            self._stop_workers()
            outcome = "和棋" if self.game.winner == 0 else f"{PLAYER_NAMES[self.game.winner]}获胜"
            self._append_log(f"{outcome} · {self.game.result_reason}")
        self._refresh_status()
        self._draw_board()

    def _refresh_status(self):
        game = self.game
        if game is None:
            return
        self.moves_var.set(f"{len(game.history)} 手")
        if game.finished:
            self.status_var.set("本局和棋" if game.winner == 0 else f"{PLAYER_NAMES[game.winner]}获胜")
            self.detail_var.set(game.result_reason)
            self.pause_button.configure(state="disabled")
        elif self.paused:
            self.status_var.set("对局已暂停")
            self.detail_var.set("正在计算的 AI 会完成当前一步；点击继续恢复对局。")
        elif not self._ready():
            self.status_var.set("正在准备 AI…")
            self.detail_var.set("准备完成后自动开始，黑方先行。")
        else:
            player = game.current_player
            if player in self.humans:
                self.status_var.set(f"轮到{PLAYER_NAMES[player]} · 请落子")
                self.detail_var.set("点击棋盘交点落子，坐标从 0 开始。")
            else:
                worker = self.workers.get(player)
                thinking = worker is not None and worker.state == "thinking"
                self.status_var.set(f"{PLAYER_NAMES[player]} AI {'正在思考…' if thinking else '准备落子'}")
                elapsed = time.perf_counter() - worker.started if thinking else 0.0
                self.detail_var.set(f"{self.active_names[player]}  ·  {elapsed:.1f} / {self.active_time_limit:g} 秒")
        self.canvas.configure(cursor="crosshair" if self._can_human_play() else "arrow")

    def _append_log(self, text):
        self.log.configure(state="normal")
        self.log.insert("end", text + "\n")
        self.log.see("end")
        self.log.configure(state="disabled")

    def toggle_pause(self):
        if self.game is None or self.game.finished:
            return
        self.paused = not self.paused
        self.pause_button.configure(text="继续对局" if self.paused else "暂停对局")
        self._clear_hover()
        self._refresh_status()

    def _cell_at(self, x, y):
        if self.geometry is None:
            return None
        ox, oy, step = self.geometry
        c, r = round((x - ox) / step), round((y - oy) / step)
        n = self.game.board_size
        if (0 <= r < n and 0 <= c < n
                and abs(x - (ox + c * step)) <= step * 0.44
                and abs(y - (oy + r * step)) <= step * 0.44):
            return r, c
        return None

    def _on_click(self, event):
        if not self._can_human_play():
            return
        cell = self._cell_at(event.x, event.y)
        if cell is None:
            return
        try:
            self.game.play(*cell)
        except ValueError as exc:
            self.detail_var.set(str(exc))
            return
        self._after_move()

    def _on_hover(self, event):
        cell = self._cell_at(event.x, event.y) if self._can_human_play() else None
        if cell is not None and self.game.board[cell[0]][cell[1]]:
            cell = None
        if cell != self.hover_cell:
            self.hover_cell = cell
            self._draw_hover()

    def _clear_hover(self, event=None):
        self.hover_cell = None
        self.canvas.delete("hover")

    def _draw_hover(self):
        self.canvas.delete("hover")
        if self.hover_cell is None or self.geometry is None:
            return
        r, c = self.hover_cell
        ox, oy, step = self.geometry
        x, y, radius = ox + c * step, oy + r * step, step * 0.37
        self.canvas.create_oval(x - radius, y - radius, x + radius, y + radius,
                                outline=ACCENT, width=2, dash=(3, 3), tags="hover")

    def _draw_board(self):
        if self.game is None:
            return
        canvas, n = self.canvas, self.game.board_size
        canvas.delete("all")
        width, height = canvas.winfo_width(), canvas.winfo_height()
        if min(width, height) < 30:
            return
        side = max(20, min(width, height) - 88)
        step = side / (n - 1)
        ox, oy = (width - side) / 2, (height - side) / 2
        self.geometry = (ox, oy, step)
        for i in range(n):
            x, y = ox + i * step, oy + i * step
            canvas.create_line(ox, y, ox + side, y, fill="#a79470", width=1)
            canvas.create_line(x, oy, x, oy + side, fill="#a79470", width=1)
            canvas.create_text(x, oy - 22, text=str(i), font=(FONT, 9), fill="#796c53")
            canvas.create_text(ox - 24, y, text=str(i), font=(FONT, 9), fill="#796c53")
        if n % 2:
            center = n // 2
            marks = [(center, center)]
            if n >= 11:
                marks += [(3, 3), (3, n - 4), (n - 4, 3), (n - 4, n - 4)]
            for r, c in marks:
                x, y = ox + c * step, oy + r * step
                canvas.create_oval(x - 3, y - 3, x + 3, y + 3, fill="#978463", outline="")
        radius = min(step * 0.41, 27)
        for r in range(n):
            for c in range(n):
                player = self.game.board[r][c]
                if not player:
                    continue
                x, y = ox + c * step, oy + r * step
                canvas.create_oval(x - radius + 1, y - radius + 2,
                                    x + radius + 1, y + radius + 2,
                                    fill="#c5b693", outline="")
                fill, outline = ("#24323a", "#17242c") if player == BLACK else ("#fffdf7", "#b3aca0")
                canvas.create_oval(x - radius, y - radius, x + radius, y + radius,
                                    fill=fill, outline=outline, width=1)
                if player == BLACK:
                    canvas.create_oval(x - radius * .48, y - radius * .55,
                                        x - radius * .08, y - radius * .20,
                                        fill="#41505a", outline="")
        if self.game.history:
            last = self.game.history[-1]
            x, y = ox + last.col * step, oy + last.row * step
            dot = max(3, min(5, radius * .24))
            canvas.create_oval(x - dot, y - dot, x + dot, y + dot, fill="#db7655", outline="")
        if self.game.winning_cells:
            first, last = self.game.winning_cells[0], self.game.winning_cells[-1]
            canvas.create_line(ox + first[1] * step, oy + first[0] * step,
                                ox + last[1] * step, oy + last[0] * step,
                                fill="#d27646", width=4, capstyle="round")
        self._draw_hover()

    def close(self):
        if self.closed:
            return
        self.closed = True
        if self.after_id is not None:
            self.root.after_cancel(self.after_id)
        self._stop_workers()
        self.root.destroy()


def launch(board_size=15, win_length=5, time_limit=5.0):
    root = tk.Tk()
    GomokuApp(root, board_size, win_length, time_limit)
    root.mainloop()

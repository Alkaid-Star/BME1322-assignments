"""Load protocol-v1 AI files and run persistent players in isolated processes."""

import importlib.util
import multiprocessing as mp
from pathlib import Path
import sys
import time


def _worker(connection, path, player, board_size, win_length):
    try:
        spec = importlib.util.spec_from_file_location("_selected_gomoku_ai", path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        ai = module.GomokuAI(player, board_size, win_length)
        connection.send(("ready", None, 0.0))
        while True:
            command = connection.recv()
            if command is None:
                break
            board, last_opponent_move, time_limit = command
            start = time.perf_counter()
            try:
                move = ai.get_move(board, last_opponent_move, time_limit)
                elapsed = time.perf_counter() - start
                if (type(move) is not tuple or len(move) != 2
                        or any(type(value) is not int for value in move)):
                    raise ValueError("AI 必须返回 (int, int) 元组")
                connection.send(("move", move, elapsed))
            except BaseException as exc:
                connection.send(("error", f"{type(exc).__name__}: {exc}",
                                 time.perf_counter() - start))
                break
    except (EOFError, BrokenPipeError, OSError):
        pass
    except BaseException as exc:
        try:
            connection.send(("error", f"AI 初始化失败：{type(exc).__name__}: {exc}", 0.0))
        except (BrokenPipeError, OSError):
            pass
    finally:
        connection.close()


class AIPlayer:
    """Nonblocking parent-side API. poll() is intended for a GUI event loop."""

    STARTUP_TIMEOUT = 15.0

    def __init__(self, path, player, board_size, win_length):
        path = Path(path).resolve()
        if not path.is_file():
            raise ValueError(f"AI 文件不存在：{path}")
        context = mp.get_context("spawn")
        self.connection, child = context.Pipe()
        self.process = context.Process(
            target=_worker, args=(child, str(path), player, board_size, win_length),
            daemon=True,
        )
        self.state = "starting"
        self.started = time.perf_counter()
        self.time_limit = None
        try:
            self.process.start()
        except BaseException:
            self.connection.close()
            raise
        finally:
            child.close()

    def request_move(self, board, last_opponent_move, time_limit):
        if self.state != "ready":
            raise RuntimeError("AI is not ready")
        self.started = time.perf_counter()
        self.time_limit = time_limit
        self.state = "thinking"
        self.connection.send((board, last_opponent_move, time_limit))

    def poll(self):
        if self.state == "closed":
            return None
        try:
            if self.connection.poll():
                event = self.connection.recv()
                kind, payload, elapsed = event
                if kind == "move" and elapsed > self.time_limit:
                    event = ("timeout", "AI 超出每步时限", elapsed)
                    self.close()
                elif kind in ("error", "timeout"):
                    self.close()
                else:
                    self.state = "ready"
                return event
        except (EOFError, BrokenPipeError, OSError):
            self.close()
            return ("error", "AI 进程意外退出", 0.0)
        elapsed = time.perf_counter() - self.started
        limit = self.STARTUP_TIMEOUT if self.state == "starting" else self.time_limit
        if self.state in ("starting", "thinking") and elapsed > limit:
            initializing = self.state == "starting"
            self.close()
            return ("timeout", "AI 初始化超时" if initializing else "AI 超出每步时限", elapsed)
        if not self.process.is_alive():
            self.close()
            return ("error", "AI 进程意外退出", elapsed)
        return None

    def close(self):
        if self.state == "closed":
            return
        self.state = "closed"
        self.connection.close()
        if self.process.is_alive():
            self.process.terminate()
        self.process.join(timeout=0.15)
        if self.process.is_alive():
            self.process.kill()
            self.process.join(timeout=0.15)
        if not self.process.is_alive():
            self.process.close()

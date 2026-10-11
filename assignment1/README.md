# 广义五子棋 · Assignment 1

> 五子棋游戏程序运行在 `main.py`，支持 GUI 界面。已实现可配置规则的 人人 / 人机 / 机机对战。
>
> 最终 AI 算法版本为 **`gomoku_ai.py`**，与 **`ai_minimax_v6.py` 内容完全一致**，可作为单文件独立加载。
>
> 按课程 PDF 整理的 Markdown 报告见 **[report.md](report.md)**。当前保留 MiniMax v0～v6，最终版本为 v6。
>
> 另提供 **[AlphaZero 扩展](gomoku_alphazero_v3/README.md)**，入口为 **[gomoku_alphazero_v3/gomoku_az.py](gomoku_alphazero_v3/gomoku_az.py)**，使用已选 v2 网络权重与 v3 搜索，可通过 GUI 加载。
>
> **本文件不起到替代最终report的作用，仅作为如何使用和阅读本库的提示。**

## 一、关于五子棋游戏程序

### 1.1 运行

基础游戏、MiniMax 和传统 MCTS 需要 Python 3.10 或更新版本及 Tkinter，无需第三方 Python 依赖。AlphaZero 扩展还需要 NumPy 和 PyTorch，安装与加载方法见下文 1.4。

Windows 官方 Python 安装程序通常包含 Tkinter；可用 `python -m tkinter` 检查。

在本目录运行：

```powershell
python main.py
```

开始游戏。

### 1.2 规则

坐标从 0 开始。棋盘边长支持 `5 ≤ N ≤ 15`，连珠数满足 `3 ≤ K ≤ N`。

横、竖、两条斜线上连续 **K 子及以上**获胜，长连获胜、无禁手。

棋盘下满且无人获胜为和棋。橙色小点标记最后一手，终局连线标记获胜棋子。

每步时限默认为 5 秒，也可设置为 0.1～30 秒供本地测试。AI 超时、异常、越界、返回已占用位置或不符合协议的坐标时直接判负。

### 1.3 GUI界面

在界面左侧可以设置对战模式、棋盘大小 N、获胜连珠数 K 和 AI 每步时限，点击“开始 / 重新开始”使设置生效。设置的修改不会影响正在进行的对局。

- **人人对战**：双方轮流点击棋盘交点，黑方先行。
- **人机对战**：可选择玩家执黑或执白，并选择对方的 AI。
- **机机对战**：分别选择黑方与白方 AI，自动进行对局。
- **AI 选择**：默认选择正式版 MiniMax v6，另可选择 MiniMax v0～v6、MCTS/UCT v1/v2 和随机 AI。选择“添加 AI 文件”可加载 AlphaZero 入口 `gomoku_alphazero_v3/gomoku_az.py` 或其他符合统一协议的 `.py` 文件。模型在新对局启动时初始化，黑白双方可分别选择。
- **暂停**：暂停后不开始下一步；已经计算中的 AI 会完成当前一步。
- **重新开始 / 关闭窗口**：终止当前 AI 进程，旧对局的结果不会落入新棋盘。

### 1.4 使用 AlphaZero 扩展

AlphaZero 使用策略—价值网络与 PUCT 搜索，支持同样的棋盘大小和连珠规则。当前包用于本机推理，默认使用 CPU，权重已随目录提供。该扩展建议使用 64 位 Python 3.10～3.12。

在项目根目录，用同一个 Python 环境安装扩展依赖并启动 GUI：

```powershell
python -m pip install -r gomoku_alphazero_v3/requirements.txt
python main.py
```

点击“添加 AI 文件”，选择 `gomoku_alphazero_v3/gomoku_az.py`，再为黑方或白方选择该 AI。请保留整个 `gomoku_alphazero_v3/` 目录，入口依赖同目录下的 `az/` 推理代码与 `models/alphazero_v3/network_selected.pt` 权重。

从项目根目录也可以直接调用：

```python
from gomoku_alphazero_v3.gomoku_az import GomokuAI

ai = GomokuAI(player_id=1, board_size=15, win_length=5)
board = [[0] * 15 for _ in range(15)]
move = ai.get_move(board, last_opponent_move=None, time_limit=2.0)
print(move)
```

每局、每个 AI 玩家创建一次实例，之后每回合复用。接口、依赖与时间控制的详细说明见 [AlphaZero README](gomoku_alphazero_v3/README.md)。

## 二、文件结构

| 文件 | 职责 |
|---|---|
| `main.py` | GUI 入口，命令行初始参数 |
| `gui.py` | 棋盘绘制、三种模式、AI 选择、对局状态与落子记录 |
| `gomoku_game.py` | 与界面无关的游戏规则和状态 |
| `ai_runner.py` | 动态加载 AI，管理每局实例、子进程与超时 |
| `gomoku_ai.py` | 正式提交入口，与 v6 完全一致，GUI 默认 AI |
| `ai_minimax_v0.py` | 当前 MiniMax + Alpha-Beta baseline |
| `ai_minimax_v1.py` | 可调深度和候选的迭代加深版本 |
| `ai_minimax_v2.py` | 增强开放/封闭棋型与跳连评估的实验版本 |
| `ai_minimax_v3.py` | 保留 v2 搜索框架、调节棋型相对权重的独立版本 |
| `ai_minimax_v4.py` | 在 v3 上加入完整 PV 与仅用于排序的置换表，保持候选集合及评估权重 |
| `ai_minimax_v5.py` | 增量威胁评估、TT 分数界、PVS 和安静搜索 |
| `ai_minimax_v6.py` | 最终选定版本：增加连续冲四搜索与后段着法减深，调整候选数和安静搜索深度 |
| `ai_mcts_v1.py` | 独立的 MCTS/UCT 版本：局部候选、威胁感知 rollout 和时间预算 |
| `ai_mcts_v2.py` | MCTS 优化分支：全盘战术检查、增量窗口、短 rollout 估值、UCT 先验及树复用 |
| `random_ai.py` | 符合协议的随机测试对手 |
| [`gomoku_alphazero_v3/gomoku_az.py`](gomoku_alphazero_v3/gomoku_az.py) | AlphaZero 扩展入口，加载已选网络权重并调用 v3 搜索 |
| `gomoku_alphazero_v3/az/` | AlphaZero 网络、编码、战术检查与树搜索实现 |
| `gomoku_alphazero_v3/models/alphazero_v3/network_selected.pt` | AlphaZero 本机推理所用的网络权重 |
| [`gomoku_alphazero_v3/requirements.txt`](gomoku_alphazero_v3/requirements.txt) | AlphaZero 扩展依赖：NumPy、PyTorch |
| `requirements.txt` | 基础游戏、MiniMax 与传统 MCTS 的环境说明，无第三方 Python 依赖 |
| `/assets` | Markdown 文档中的图像附件 |


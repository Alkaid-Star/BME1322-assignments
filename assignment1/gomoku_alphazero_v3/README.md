# 本机调用：AlphaZero v3 搜索版

这是当前选中的统一 v2 第 8 轮网络 + ThreatPUCT v3 搜索，供下载后本机运行。
它与原 MiniMax AI 使用相同调用接口。
无需 BME、Slurm、联网服务或 GPU。网络权重随包提供，不在运行时下载。

## 安装和调用

建议使用 64 位 Python 3.10–3.12。进入包含 `gomoku_az.py` 的文件夹：

```bash
python -m pip install -r requirements.txt
python example.py
```

Windows 可把 `python` 换成 `py -3.11`；macOS/Linux 根据环境使用 `python3`。
没有 NVIDIA GPU 时也可以运行。Windows/Linux 如需只安装 CPU 版 PyTorch，可先执行：

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

在代码中：

```python
from gomoku_az import GomokuAI

ai = GomokuAI(player_id=1, board_size=15, win_length=5)
board = [[0] * 15 for _ in range(15)]
move = ai.get_move(board, last_opponent_move=None, time_limit=2.0)
print(move)  # (行, 列)，均从 0 开始
```

每局、每个 AI 玩家创建一次实例，之后每回合复用。不要每步重新加载模型。
棋盘采用 Python 整数二维列表：`0` 为空，`1` 为黑，`2` 为白，黑方先行。
`last_opponent_move` 传对手上一步的 `(row, col)`，首步或未知时传 `None`。
例如白方首回合：

```python
white = GomokuAI(2, 15, 5)
board = [[0] * 15 for _ in range(15)]
board[7][7] = 1
move = white.get_move(board, (7, 7), 2.0)
```

支持 `5 <= N <= 15`、`3 <= K <= N`，共 88 组规则；同一份权重适配全部规则。
调用时必须轮到该实例的棋色，棋局未结束。输入棋盘不被修改，返回两个 Python 整数的元组。
`ai.stats` 可查看模拟数、用时、战术原因等；`ai.initialization_seconds` 是初始化耗时。
初始化加载权重并预热网络，发生在每步计时之前。

## 在现有 GUI 中导入

用安装了以上依赖的同一个 Python 环境启动原五子棋 GUI，在“导入 AI”中选择本包内的
`gomoku_az.py`。现有 `ai_runner.py` 可直接按路径加载，无需改动。
从项目根目录选择时，路径为 `gomoku_alphazero_v3/gomoku_az.py`。
自写使用 multiprocessing 的启动脚本应将启动代码放在 `if __name__ == '__main__':` 内。

请保留完整目录结构，**不要只拷贝 gomoku_az.py**：

```text
gomoku_alphazero_v3/
  gomoku_az.py
  az/                         # 最小推理与搜索实现
  models/alphazero_v3/network_selected.pt
  requirements.txt
  example.py
  README.md
  manifest.json
```

权重通过脚本所在目录定位，与终端当前目录无关。`manifest.json` 记录源码与权重哈希。
模型 SHA256：`a36787132049cf14a15dfe3dc7b9286232e0e5f4383cff4cb57b0d4da5ea731e`。

## 时间与环境

默认 CPU 推理、PyTorch 单线程，适合每步 1–3 秒。原生数值库默认单线程；PyTorch
线程设置会作用于所在进程，因此 GUI 的独立 AI 子进程是推荐的承载方式。
搜索保留约 15% 的时间余量；这里使用软截止，单次推理无法被强制抢占。
本机速度会影响模拟次数，不保证与集群得到相同落子或成绩；实际超时仍由调用方/GUI 判定。
当前封装是在 Linux 计算节点验证，未实测 Windows/macOS；代码没有 Linux/Slurm 专用调用。

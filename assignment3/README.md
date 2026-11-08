# Assignment 3：血糖调控智能体

文件夹下包含计数模型与同步价值迭代、离线表格 Q-Learning、两个模型共享的 2000 条训练轨迹、每策略 500 条评估轨迹、**10/20/50/100/200/500/1000/2000** 条模型数据量消融，以及固定/衰减 ε 各 5 个种子的在线学习曲线（每种子 2000 回合，滑动窗口 50）。另有五个独立训练数据种子的补充比较。

`audit_experiments.py` 增加独立数组参考、线性方程校验、第二个评估器和控制策略，并扩展至 10/20/25/50/100/200 条小预算，在主种子与五个补充种子上重复。`main.py` 会一并运行 `audit_experiments.py`。

## 项目文件

| 文件或目录 | 内容与功能 |
| --- | --- |
| [report.md](report.md) | 完整实验报告：算法设计、策略与价值表、性能比较、数据量消融、在线探索实验及讨论 |
| [model_based.py](model_based.py) | `ModelBasedAgent`：从经验计数估计转移概率与平均奖励，执行同步价值迭代并提取贪心策略 |
| [q_learning.py](q_learning.py) | `QLearningAgent`：离线有序表格 Q 更新，以及附加在线实验使用的 ε-greedy 动作选择与 ε 衰减 |
| [main.py](main.py) | 实验入口：共享数据采集、训练与评估、八档模型消融、在线探索对比、图表生成及独立核查 |
| [requirements.txt](requirements.txt) | 绘图的运行依赖：NumPy、Matplotlib；两个智能体的算法实现仅依赖 Python 标准库 |
| [analysis.md](analysis.md) | 两道简答题的回答：稀疏访问的影响，以及两条路线策略不一致的实例与可能原因 |
| [test_agents.py](test_agents.py) | 12 项算法测试：模型估计、未访问处理、同步扫描、终止边界、Q 更新和探索参数行为 |
| [audit_experiments.py](audit_experiments.py) | 独立数组参考与线性方程校验、逐步 Q 更新核对、独立评估器、控制策略和多种子小预算实验 |
| [audit.md](audit.md) | 算法与实验独立复核记录：数值一致性、评估状态覆盖、控制实验及补充学习曲线 |
| [figures/](figures/) | 报告引用的图表：访问次数、离线性能、八档模型消融、在线学习曲线、Q 热图及补充实验 |
| [.gitignore](.gitignore) | 排除课程原文件、实验日志、临时文件及 Python 缓存 |

## 运行与复现

从仓库根目录运行：

```powershell
python assignment3/main.py
python -m unittest discover -s assignment3 -p test_agents.py -v
python assignment3/sanity_check.py
```

绘图需要 `requirements.txt` 中的 NumPy 和 Matplotlib；算法与测试本身只依赖标准库。可自行安装：

```powershell
python -m pip install -r assignment3/requirements.txt
```

`main.py` 会重新采集数据、运行全部实验，并覆盖本目录 `figures/`、`results/`、`report.md` 和 `analysis.md`。

当前报告来自全新采集的主训练种子 `20261108`，共 2000 条轨迹、22038 条转移。评估环境基数为 `21261108`，在线环境基数为 `22261108`，在线动作 RNG 基数为 `23261108`；五组补充训练基数在主种子上依次加 10000 至 50000。各组环境种子区间分离，全精度结果记录于本地 `results/summary.json`。

默认运行命令复现当前报告；要生成另一套新数据，可使用 `python assignment3/main.py --train-seed <整数>`，评估、在线和补充种子会按相同偏移规则一并更换。两个算法始终共享当轮的主训练数据，八档消融始终取其嵌套前缀。10/20 条结果也通过五个补充训练种子的独立复核。

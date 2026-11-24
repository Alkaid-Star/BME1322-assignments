# Assignment 4：医学数据的分类与回归

本作业使用 UCI Cleveland Heart Disease 数据，在课程固定五折上比较 SVM 双核分类、回归树和正则化线性回归，并通过消融与补充实验解释结果。

实验设计、结果和补充分析统一放在 [report.md](report.md)，三道讨论题的回答见 [analysis.md](analysis.md)。

## 运行方法

在本目录下使用 Python 3.13 运行，依赖版本见 `requirements.txt`。运行前，将课程提供的以下四个文件放入 `assignment4-data/`：

- `heart_cleveland.csv`
- `splits.json`
- `baselines.py`
- `README.md`

安装依赖并运行全部实验：

```bash
python -m pip install -r requirements.txt
python main.py
```

`main.py` 会运行主实验、消融和补充实验，与课程基线核对，生成图表与报告，并在最后调用独立核验。重新运行会覆盖 `results/`、`figures/` 中的生成文件，以及 `report.md` 和 `analysis.md`；课程输入保持原样。

数据位于其他目录时，可以指定路径：

```bash
python main.py --data-dir /path/to/assignment4-data
```

已有实验输出时，也可以只复算保存的指标：

```bash
python verify.py
```

这一步读取 `results/` 中的折外预测，不重新训练模型。独立运行 `verify.py` 时，课程文件需位于默认的 `assignment4-data/` 目录；使用其他数据路径的一键运行则由 `main.py` 将路径传给核验函数。

## 项目结构

```text
assignment4/
├── main.py              # 一键运行
├── classify.py          # 分类实验
├── regress.py           # 回归实验
├── ablations.py         # 消融与补充验证
├── common.py            # 共用的数据和评估函数
├── reporting.py         # 图表与报告生成
├── verify.py            # 独立核验
├── requirements.txt
├── README.md
├── report.md
├── analysis.md
├── figures/             # 报告配图
└── results/             # 实验输出与核验记录
```

课程输入放在本地的 `assignment4-data/`，不随代码上传。运行记录写入 `results/` 并随代码提交，方便核对报告数字。

## 代码与文件说明

| 代码、文件或目录 | 功能 |
|---|---|
| `main.py` | 一键运行全部实验、基线核对、图表和报告生成，记录环境与文件哈希，并调用独立核验。 |
| `common.py` | 提供数据读取、固定折检查、折内预处理、逐折训练与评分，以及结果保存等共用函数。 |
| `classify.py` | 运行线性核与 RBF 核 SVM，扫描 C 和 gamma，保存训练与验证指标，并计算多数类参考线。 |
| `regress.py` | 扫描回归树深度和剪枝路径、岭回归正则强度，检查 Lasso 系数归零，保存逐折系数与训练均值参考线。 |
| `ablations.py` | 完成四项必做消融；补充扩展 RBF 搜索、核几何分析、固定 ccp_alpha 扫描、树结构与误差追踪、Lasso 稳定性及缺失值处理对照。 |
| `reporting.py` | 根据全部实验结果生成图表、完整报告和讨论题回答。 |
| `verify.py` | 从保存的折外预测独立复算指标，检查基线差值、固定折覆盖、输入哈希、部分机制对照及报告链接。 |
| `requirements.txt` | 列出实际运行所用的 Python 依赖版本。 |
| `README.md` | 说明运行方法、文件用途和提交范围。 |
| `report.md` | 主报告，包含实验设置、结果表、图、解释、实验日志和 AI 使用声明。 |
| `analysis.md` | 作业 4.6 节三道讨论题的简答。 |
| `figures/` | 报告引用的标签分布、特征关系、相关矩阵、SVM 扫描和剪枝树等图像。 |
| `results/` | 主实验逐折指标、折外预测、汇总表、系数、剪枝路径及核验记录。 |
| `results/followup/` | 补充实验输出，包括扩展扫描、树结构、逐患者误差、训练扰动和 Lasso 系数记录。 |
| `.gitignore` | 排除课程输入、PDF 副本、编辑器配置、临时文件和缓存。 |

## 实验输出的复核方式

| 输出文件 | 内容 |
|---|---|
| `*_summary.csv` | 各设置的五折汇总指标。 |
| `*_folds.csv` | 每一折的指标，便于观察结果在不同测试折之间的变化。 |
| `*_oof.csv` | 折外预测，包含原始行号、折号、预测值和分数；每位患者由未见过其数据的模型预测。 |
| `results/coefficients.csv`、`results/pruning_paths.csv` | 正则化模型的逐折系数，以及各训练折的实际剪枝候选路径。 |
| `results/baseline.json`、`results/mine.json`、`results/reproduction_check.csv` | 课程基线、自行实现的固定参数指标及逐项差值。 |
| `results/baseline_verify.txt` | 课程基线核对的完整日志。 |
| `results/manifest.json` | 环境版本、种子、输入和源码的 SHA-256，以及评估口径。 |
| `results/verification.json` | 独立核验结果。 |


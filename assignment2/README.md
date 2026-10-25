# Assignment 2：手写数字分类

> **本文件不起到替代最终report的作用，仅作为如何使用和阅读本库的提示。**

本项目基于标准 MNIST 数据集，分别实现伯努利朴素贝叶斯（NB）与小型手工离散贝叶斯网络（BN），比较像素表示与离散形状特征在数字分类中的表现。两种模型的概率估计、平滑处理和预测逻辑均由本项目实现，未直接调用外部现有模型。

本文件提供项目导览与运行说明。模型推导、特征定义、DAG 边的语义、实验对照及误分类分析详见 [实验报告](report.md)。

## 项目文件

| 文件或目录 | 内容 |
| --- | --- |
| [report.md](report.md) | 完整实验报告 |
| [naive_bayes.py](naive_bayes.py) | `NaiveBayesClassifier`：基于二值像素的伯努利朴素贝叶斯 |
| [bayes_net.py](bayes_net.py) | `BayesNetClassifier`、特征提取、分箱与 CPT 估计 |
| [main.py](main.py) | 数据校验、完整训练与评估、图表及结果生成 |
| [requirements.txt](requirements.txt) | 运行依赖 |
| [test_models.py](test_models.py) | 工程检查代码：测试概率计算、特征、DAG、接口与数据读取是否正常 |
| [optimize_bayes.py](optimize_bayes.py) | 训练集内部的特征、分箱与预设 DAG 对照实验 |
| [figures/](figures/) | 网络结构、特征分布、混淆矩阵与误分类图像 |
| [experiments/optimization/](experiments/optimization/) | 27 个预设方案的验证记录、消融结果与特征分布统计 |

## 环境与数据准备

使用 Python 3.10 或更新版本，在 `assignment2/` 目录中安装依赖：

```powershell
python -m pip install -r requirements.txt
```

依赖包括 NumPy、SciPy 与 Matplotlib，具体版本要求见 `requirements.txt`。其中，NumPy 用于基础数值运算，SciPy 用于图像连通性分析，Matplotlib 用于绘图。

将课程提供的四个 MNIST 压缩文件按以下结构放置，无须手动解压：

```text
assignment2/
└── assignment2-data/
    └── mnist/
        ├── train-images-idx3-ubyte.gz
        ├── train-labels-idx1-ubyte.gz
        ├── t10k-images-idx3-ubyte.gz
        └── t10k-labels-idx1-ubyte.gz
```

程序使用代码中记录的课程文件 SHA-256 值进行校验，并检查 IDX 格式、数组形状与有效负载长度。数据读取逻辑已集成于 `main.py`，无需另行提供 `mnist_loader.py`。原始数据保留在本地，不纳入课程仓库。

## 训练与评估

完成环境与数据准备后，运行单元测试及完整评估：

```powershell
python -m unittest -v test_models
python main.py
```

`main.py` 使用全部 60,000 张训练图像拟合两种模型，并在 10,000 张测试图像上计算 Accuracy、Macro Precision、Macro Recall、Macro F1 和混淆矩阵。两种模型均采用 `alpha=1.0` 的拉普拉斯平滑，图像统一以 `pixel > 0` 二值化。

如需指定其他数据位置或独立输出目录，可运行：

```powershell
python main.py --data-dir "D:/path/to/mnist" --output-dir "outputs"
```

默认数据目录和默认输出目录均以脚本所在目录为基准。默认运行会更新当前目录中的同名结果文件与图表；指定 `--output-dir` 可将本次输出保存至其他目录。

### 输出文件

| 文件 | 内容 |
| --- | --- |
| [results.json](results.json) | 环境与数据记录、总体及逐类别指标、混淆矩阵、分箱阈值和 CPT 支持度 |
| [test_predictions.csv](test_predictions.csv) | 测试索引、真实标签及两种模型的逐样本预测 |
| [figures/bayesian_network_structure.png](figures/bayesian_network_structure.png) | 手工设计的贝叶斯网络结构 |
| [figures/feature_distributions.png](figures/feature_distributions.png) | 训练集连续特征分布与分箱边界 |
| [figures/confusion_matrices.png](figures/confusion_matrices.png) | 两种模型的完整测试集混淆矩阵 |
| [figures/misclassified_examples.png](figures/misclassified_examples.png) | 误分类图像样例 |

## 模型设计

NB 直接使用 784 个二值像素，在给定类别的条件下独立估计各像素的伯努利分布。BN 使用 12 个图像特征：墨迹包围盒内的九格密度、宽高比、左右前景对称性与孔洞数。前 11 个特征在最终模型中采用四档训练集分位数分箱，孔洞数按 `0/1/≥2` 自然分为三档。分箱阈值仅在拟合阶段估计，预测阶段固定复用。

BN 中，类别根节点 `Y` 连接全部特征，并加入以下三条纵向特征链：

```text
F0 → F3 → F6    左列密度
F1 → F4 → F7    中列密度
F2 → F5 → F8    右列密度
```

网络共包含 13 个节点、12 条类别边与 6 条特征间有向边，每个特征最多具有两个父节点，自由参数共 899 个。全部边均预先人工指定，未使用自动结构学习算法。两种模型均以平滑后的对数联合概率进行类别比较。

### 模型接口

两个分类器均提供 `fit(X, y)` 与 `predict(X)`。标准输入为 `(n_samples, 784)` 的像素数组，亦支持 `(n_samples, 28, 28)`；输出为 `(n_samples,)` 的整数标签数组。

`bayes_net.py` 还提供可复用的 `extract_features(X)`。独立调用时，该函数使用代码中公布的完整训练集参考阈值；对于重新拟合的模型，应使用 `model.transform(X)` 或 `extract_features(X, model.bin_edges_)`，以保证特征分箱与模型一致。

## 已有实验结果

以下指标来自已保存的完整测试集评估，精确值见 [results.json](results.json)。

| 模型 | Accuracy | Macro Precision | Macro Recall | Macro F1 |
| --- | ---: | ---: | ---: | ---: |
| Bernoulli Naive Bayes | 84.13% | 84.26% | 83.84% | 83.92% |
| Small Bayesian Network | 82.07% | 81.94% | 81.90% | 81.90% |

本实验中，NB 的 Accuracy 高于 BN 2.06 个百分点。两者采用不同的输入表示，因此该差异反映的是两套完整建模方案的表现，不能仅归因于是否包含特征间依赖。

### 可选：复现训练集内部对照

```powershell
python optimize_bayes.py
```

该脚本仅使用官方训练数据，在三个固定的分层划分上比较 27 个预设的特征、分箱与 DAG 组合；每次使用 50,000 张图像拟合、10,000 张图像验证。模型选择以平均 Macro F1 为依据，Accuracy 用于同分比较。运行后将更新 `experiments/optimization/` 中的验证与特征分布记录；复现当前模型的完整测试结果可直接运行 `main.py`。

选定 BN 的平均验证 Accuracy 为 81.01%，Macro F1 为 80.84%；采用相同特征与分箱、移除特征间依赖的消融模型分别为 77.58% 和 77.32%。完整记录见 [validation.json](experiments/optimization/validation.json)。

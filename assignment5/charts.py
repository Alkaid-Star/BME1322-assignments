"""Plots reconstructed from checkpoints' epoch logs and exported test probabilities."""
import numpy as np
from matplotlib.ticker import PercentFormatter
from matplotlib.colors import LinearSegmentedColormap

from data import CLASSES
from metrics import selective
from plotting import plt, save, COLORS, NAMES


def samples(arrays):
    images, y = arrays["train"]
    fig, axes = plt.subplots(3, 7, figsize=(11, 5.35), layout="constrained")
    for k, label in enumerate(CLASSES):
        for row, index in enumerate(np.flatnonzero(y == k)[:3]):
            ax = axes[row, k]
            ax.imshow(images[index], interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if row == 0:
                ax.set_title(f"{label}  ·  {(y==k).sum()}")
            ax.set_xlabel(f"#{index}", fontsize=9)
    save(fig, "samples.png")


def band(ax, x, values, m, marker=None):
    arr = np.asarray(values)
    mean, std = arr.mean(0), arr.std(0)
    ax.fill_between(x, mean-std, mean+std, color=COLORS[m], alpha=.13, linewidth=0)
    ax.plot(x, mean, color=COLORS[m], lw=1.9, label=NAMES[m], marker=marker, ms=5)


def training(logs):
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.7), layout="constrained")
    for ax, key, label in zip(axes, ["train_loss", "val_acc", "val_macro_f1"],
                              ["训练集交叉熵", "验证集准确率", "验证集 macro-F1"]):
        for m in NAMES:
            band(ax, np.arange(1, 41), [l[key] for l in logs[m]], m)
        ax.set(title=label, xlabel="Epoch", xlim=(1,40), xticks=[1,10,20,30,40])
        ax.grid(axis="y", color="#e5e9ef")
    axes[0].legend()
    save(fig, "training.png")


def confusion(scores):
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.25), layout="constrained")
    cmap = LinearSegmentedColormap.from_list("blue", ["#f1f5fa", "#9ccccc", "#005366"])
    for ax, m in zip(axes, NAMES):
        mat = np.mean([s["confusion"] for s in scores[m]], axis=0)
        mat /= mat.sum(1, keepdims=True)
        ax.imshow(mat, cmap=cmap, vmin=0, vmax=1)
        for i, j in np.ndindex(7, 7):
            ax.text(j, i, f"{mat[i,j]*100:.1f}" if mat[i,j] else "·", ha="center", va="center",
                    color="white" if mat[i,j]>.65 else "#193553", fontsize=8.5)
        ax.set(xticks=range(7), yticks=range(7), yticklabels=CLASSES, title=NAMES[m], xlabel="预测类别")
        ax.set_xticklabels(CLASSES, rotation=30, ha="right")
        ax.tick_params(length=0)
    axes[0].set_ylabel("真实类别")
    save(fig, "confusion.png")


def reliability(scores):
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.2), layout="constrained")
    for ax, m in zip(axes, NAMES):
        ax.plot([0,1], [0,1], "--", color="#65728a", lw=1, zorder=0)
        for after, marker, color, label in [(False, "o", COLORS[m], "原始"), (True, "s", "#c44532", "温度缩放后")]:
            # Pool within each bin only for display. ECE itself is always computed per seed.
            bins = np.array([(s["calibrated"] if after else s)["bins"]
                             for s in scores[m]], dtype=float)
            count = bins[:, :, 0]
            total = count.sum(0)
            keep = total > 0
            xy = (np.nan_to_num(bins[:, :, 1:]) * count[...,None]).sum(0)[keep] / total[keep, None]
            ax.plot(*xy.T, color=color, lw=1.4, label=label)
            ax.scatter(*xy.T, color=color, marker=marker, s=10+38*np.sqrt(total[keep]/total.max()), zorder=3)
        ax.set(title=NAMES[m], xlabel="分箱平均置信度", xlim=(0,1.01), ylim=(0,1.01), aspect="equal")
        ax.grid(color="#e5e9ef")
    axes[0].set_ylabel("箱内正确率")
    axes[0].legend(loc="upper left", fontsize=9)
    save(fig, "calibration.png")


def risk_curve(probs, y):
    fig, ax = plt.subplots(figsize=(8.1, 4.1), layout="constrained")
    x = np.arange(1, len(y)+1)/len(y)
    for m in NAMES:
        band(ax, x, [selective(p, y)[0] for p in probs[m]], m)
    ax.axhline(.1, color="#536478", lw=1, linestyle="--")
    ax.axvline(.8, color="#536478", lw=1, linestyle=":")
    ax.set(xlim=(0,1), ylim=(0,.27), xlabel="覆盖率", ylabel="保留样本中的错误率")
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(axis="y", color="#e5e9ef")
    ax.legend()
    save(fig, "risk.png")


def ablation_curve(curves):
    fig, ax = plt.subplots(figsize=(8.1, 4.1), layout="constrained")
    for (m, values), symbol in zip(curves.items(), ("o","s","^")):
        ax.plot([10,25,50,100], values, marker=symbol, color=COLORS[m], lw=2, ms=6, label=NAMES[m])
    ax.set(xticks=[10,25,50,100], xlabel="保留的训练样本比例", ylabel="测试集 macro-F1")
    ax.xaxis.set_major_formatter(PercentFormatter(100))
    ax.grid(axis="y", color="#e5e9ef")
    ax.legend()
    save(fig, "fractions.png")

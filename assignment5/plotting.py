"""Shared figure conventions for Markdown output."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from data import ROOT

FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)
COLORS = {"mlp": "#91613b", "cnn": "#007b75", "vit": "#5155b4"}
NAMES = {"mlp": "MLP", "cnn": "CNN", "vit": "ViT"}
fonts = {f.name for f in font_manager.fontManager.ttflist}
zh = next((f for f in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "PingFang SC") if f in fonts), "DejaVu Sans")
plt.rcParams.update({
    "font.family": ["DejaVu Sans", zh], "axes.unicode_minus": False, "font.size": 10,
    "axes.titleweight": "bold", "axes.titlepad": 10, "axes.spines.right": False,
    "axes.spines.top": False, "axes.edgecolor": "#b2bdc5", "axes.labelcolor": "#34455b",
    "text.color": "#172c44", "xtick.color": "#34455b", "ytick.color": "#34455b",
    "legend.frameon": False, "figure.facecolor": "white", "axes.axisbelow": True,
})


def save(fig, filename):
    fig.savefig(FIG / filename, dpi=175, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)

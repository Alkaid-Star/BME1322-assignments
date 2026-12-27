"""FP64 integrated gradients of the MLP's predicted logit on the report images."""
from pathlib import Path

import numpy as np
import torch
from torch import nn

from cpu_check import read, save
from data import ROOT, CLASSES, load_splits, normalize
from infer import restore
from wsl_mlp_precision import OUT, RUN


def integrated_gradients(model, x, target):
    """Integrate exactly on each linear piece of the path from zero to x."""
    assert x.dtype == torch.float64 and x.shape == (1, 3, 28, 28)
    assert not model.training and not torch.is_autocast_enabled("cpu")
    layers = list(model.children())
    assert [i for i, layer in enumerate(layers) if isinstance(layer, nn.ReLU)] == [3, 6]
    edges = x.new_tensor([0., 1.])
    with torch.no_grad():
        # Each pre-activation is affine between the earlier layers' breakpoints.
        for stop in (3, 6):
            prefix = nn.Sequential(*layers[:stop]).eval()
            z = prefix(edges[:, None, None, None] * x)
            i, j = torch.where(z[:-1] * z[1:] < 0)
            t = z[i, j] / (z[i, j] - z[i + 1, j])
            edges = torch.cat([edges, edges[i] + t * (edges[i + 1] - edges[i])]).unique(sorted=True)
        delta = (model(x) - model(torch.zeros_like(x)))[0, target]
    mid = (edges[1:] + edges[:-1]) * .5
    points = (mid[:, None, None, None] * x).requires_grad_(True)
    grad, = torch.autograd.grad(model(points)[:, target].sum(), points)
    assert grad.dtype == torch.float64
    attribution = x[0] * (grad * edges.diff()[:, None, None, None]).sum(0)
    error = (attribution.sum() - delta).abs().item()
    assert error < 1e-10
    return attribution.numpy(), dict(intervals=len(mid), logit_delta=delta.item(), residual=error)


def figure(images, labels, ids, maps, predictions):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import font_manager, pyplot as plt

    for font in ("msyh", "msyhbd"):
        path = Path("/mnt/c/Windows/Fonts") / (font + ".ttc")
        if path.is_file():
            font_manager.fontManager.addfont(path)
    plt.rcParams.update({"font.family": ["Microsoft YaHei", "DejaVu Sans"], "text.color": "#182C3B"})
    fig = plt.figure(figsize=(13.6, 14.7), facecolor="#FAFBFC")
    fig.text(.043, .965, "MLP 的像素归因", fontsize=21, weight="bold", va="top")
    fig.text(.043, .919, "6 张固定测试图  ·  FP64 积分梯度  ·  颜色越亮，像素对预测类别得分的影响幅度越大", fontsize=12)
    fig.text(.953, .961, "WSL 2    /    CPU    /    MLP", ha="right", color="#346172", weight="bold", fontsize=12)
    centers = [.098, .247, .363, .517, .633, .787, .903]
    fig.text(centers[0], .88, "原图及真值", ha="center", weight="bold", fontsize=12)
    for seed in range(3):
        cx = (centers[1+seed*2] + centers[2+seed*2]) / 2
        fig.text(cx, .88, f"种子 {seed}     热图与叠加图", ha="center", weight="bold", fontsize=12)
    size = .112
    for i, idx in enumerate(ids):
        bottom = .76 - i * .135
        for col, cx in enumerate(centers):
            ax = fig.add_axes([cx - size/2, bottom, size, size * 13.6/14.7])
            ax.set_axis_off()
            if col % 2 == 0:
                ax.imshow(images[idx], interpolation="nearest")
            if col:
                seed = (col-1) // 2
                ax.imshow(maps[seed, i], cmap="inferno", interpolation="nearest",
                          vmin=0, vmax=1, alpha=1 if col % 2 else .4)
                if col % 2:
                    pred, prob = predictions[seed][i]
                    color = "#166558" if pred == labels[idx] else "#AA402B"
                    fig.text((cx+centers[col+1])/2, bottom-.015,
                             f"{CLASSES[pred]}   {prob:.3f}", ha="center", fontsize=11, color=color)
            else:
                fig.text(cx, bottom-.015, f"#{idx}   {CLASSES[labels[idx]]}", ha="center", fontsize=11)
    cax = fig.add_axes([.043, .028, .215, .009])
    from matplotlib.cm import ScalarMappable
    cb = fig.colorbar(ScalarMappable(cmap="inferno", norm=plt.Normalize(0,1)), cax=cax,
                      orientation="horizontal", ticks=[0,.5,1])
    cb.outline.set_visible(False)
    fig.text(.29, .028, "每张热图独立归一化。图下注明预测类别及概率。", fontsize=10.5)
    fig.text(.804, .028, "预测正确", color="#166558", fontsize=10.5)
    fig.text(.902, .028, "预测错误", color="#AA402B", fontsize=10.5)
    fig.savefig(OUT / "integrated_gradients.png", dpi=140)
    plt.close(fig)


def main():
    torch.set_num_threads(4)
    ids = read(ROOT / "results/attention.json")["ids"]
    images, y = load_splits()["test"]
    x = normalize(images[ids]).double()
    audit, maps, predictions = {}, [], []
    for seed in range(3):
        key = f"mlp_s{seed}"
        folder = ROOT / "runs" / RUN / key
        net, _ = restore(folder / "best.pt", torch.device("cpu"))
        net.requires_grad_(False)
        p = net(x).softmax(1).numpy()
        expected = np.loadtxt(folder/"test.csv", delimiter=",", skiprows=1)[ids, 1:8]
        np.testing.assert_allclose(p, expected, rtol=0, atol=1e-12)
        audit[key], attr, pred = [], [], []
        for i, idx in enumerate(ids):
            target = int(p[i].argmax())
            raw, info = integrated_gradients(net, x[i:i+1], target)
            info.update(index=idx, label=CLASSES[y[idx]], predicted=CLASSES[target],
                        probability=float(p[i,target]), dtype=str(raw.dtype))
            attr.append(raw)
            pred.append((target, p[i,target]))
            audit[key].append(info)
        maps.append(attr)
        predictions.append(pred)
        print(key, "max completeness residual", max(item["residual"] for item in audit[key]))
    raw = np.array(maps)
    magnitude = np.abs(raw).sum(axis=2)
    norm = magnitude / magnitude.max(axis=(-2,-1), keepdims=True)
    assert np.isfinite(norm).all() and raw.dtype == np.float64
    np.savez_compressed(OUT / "integrated_gradients.npz", ids=ids, signed_rgb=raw, normalized=norm)
    save(OUT / "attribution.json", audit)
    figure(images, y, ids, norm, predictions)


if __name__ == "__main__":
    main()

"""Grad-CAM, residual attention rollout and paired controls, implemented directly."""
import json

import numpy as np
import torch
from torch.nn import functional as F

from data import CLASSES, ROOT, load_splits, mask_input
from infer import prepare, restore
from plotting import plt, save


def grad_cam(net, x):
    cache = {}

    def capture(module, args, features):
        cache["features"] = features
        features.register_hook(lambda g: cache.update(gradient=g))

    hook = net.features.register_forward_hook(capture)
    try:
        net.zero_grad(set_to_none=True)
        logits = net(x)
        pred = logits.argmax(1)
        selected = logits.gather(1, pred[:, None]).flatten()
        selected.sum().backward()
        features = cache["features"].detach()
        weights = cache["gradient"].mean((2, 3), keepdim=True)
        signed = (features * weights).sum(1)
        cam = signed.relu()
        # For linear(GAP(A)), the channel weights must be W_c / 49.
        direct = net.head.weight.detach()[pred, :, None, None] / 49
        expected = (features * direct).sum(1)
        residual = selected.detach() - net.head.bias.detach()[pred] - signed.sum((1, 2))
        checks = dict(shape=list(features.shape), negative=int((signed < 0).sum()),
                      positive=int((signed > 0).sum()), relu_error=float((cam-signed.clamp_min(0)).abs().max()),
                      weight_error=float((weights-direct).abs().max()),
                      map_error=float((signed-expected).abs().max()),
                      logit_error=float(residual.abs().max()))
        assert max(checks[k] for k in checks if k.endswith("error")) < 1e-10
        return logits.detach(), cam, checks
    finally:
        hook.remove()


@torch.no_grad()
def rollout(net, x):
    logits, matrices = net(x, return_attention=True)
    eye = torch.eye(50, device=x.device, dtype=x.dtype)
    joint = eye.expand(len(x), -1, -1)
    for attn in matrices:
        assert attn.shape[1:] == (4, 50, 50)
        mixed = (attn.mean(1) + eye) / 2
        joint = mixed @ joint
    err = float((joint.sum(-1)-1).abs().max())
    assert err < 1e-10
    return logits, joint[:, 0, 1:].reshape(-1, 7, 7), err


def scale(maps):
    flat = maps.flatten(1)
    low = flat.min(1).values[:, None, None]
    return (maps-low) / (flat.max(1).values[:, None, None]-low).clamp_min(1e-14)


def upsample(maps):
    return scale(F.interpolate(maps[:, None], size=(28, 28), mode="bilinear",
                               align_corners=False)[:, 0]).cpu().numpy()


def select_pairs(y, cnn, vit):
    # Paired selection without reading any heatmap. Aim for several true classes.
    pc, pv = cnn.argmax(1), vit.argmax(1)
    correct = (pc == y) & (pv == y)
    wrong = (pc != y) & (pv != y)
    strong = np.minimum(cnn.max(1), vit.max(1))
    weak = np.maximum(cnn.max(1), vit.max(1))
    high = correct & (strong >= .80)
    low = correct & (weak < .60)
    selected = []

    def choose(mask, preferred):
        if selected:
            mask = mask.copy()
            mask[selected] = False
        preferred_ids = np.flatnonzero(mask & preferred)
        selected.append(int((preferred_ids if len(preferred_ids) else np.flatnonzero(mask))[0]))

    choose(high, y == 5)
    choose(high, y != 5)
    choose(low, y == 4)
    choose(low, y == 2)
    choose(wrong, (y == 4) & (pc == 5) & (pv == 5))
    choose(wrong, y == 3)
    return selected


def triplets(images, labels, ids, maps, prob, method, name):
    fig, axes = plt.subplots(6, 3, figsize=(7.5, 15.8), layout="constrained")
    for i, idx in enumerate(ids):
        group = ("正确 · 高置信", "正确 · 低置信", "错误")[i//2]
        pred = prob[idx].argmax()
        titles = [f"{i+1}   #{idx}   {CLASSES[labels[idx]]}", method,
                  f"{CLASSES[pred]}  {prob[idx,pred]:.3f}  {group}"]
        axes[i, 0].imshow(images[idx], interpolation="nearest")
        heat = axes[i, 1].imshow(maps[i], cmap="inferno", vmin=0, vmax=1, interpolation="nearest")
        fig.colorbar(heat, ax=axes[i, 1], shrink=.77, ticks=[0, .5, 1], aspect=17, pad=.03)
        axes[i, 2].imshow(images[idx], interpolation="nearest")
        axes[i, 2].imshow(maps[i], cmap="inferno", vmin=0, vmax=1, alpha=.4, interpolation="nearest")
        for ax, title in zip(axes[i], titles):
            ax.set_title(title, fontsize=10)
            ax.set_axis_off()
    save(fig, name + "_triplets.png")


def grid_comparison(images, ids, grids):
    fig, axes = plt.subplots(4, 6, figsize=(12, 8), layout="constrained")
    for col, idx in enumerate(ids):
        axes[0, col].imshow(images[idx], interpolation="nearest")
        axes[0, col].set_title(f"#{idx}")
        for row, values in enumerate(grids, 1):
            axes[row, col].imshow(values[col], vmin=0, vmax=1, cmap="inferno", interpolation="nearest")
        for ax in axes[:, col]:
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
    for ax, label in zip(axes[:, 0], ["原图", "CNN", "ViT", "ViT 无位置编码"]):
        ax.set_ylabel(label, fontweight="bold")
    save(fig, "grids.png")


@torch.no_grad()
def swap_patches(net, x, logits, heat):
    # An image-independent permutation applied to all 49 nonoverlapping patches.
    p = torch.randperm(49, generator=torch.Generator().manual_seed(42)).to(x.device)
    patches = F.unfold(x, 4, stride=4)
    shuffled = F.fold(patches[:, :, p], (28, 28), 4, stride=4)
    new_logits, new_heat, _ = rollout(net, shuffled)
    return dict(max_logit_change=float((new_logits-logits).abs().max()),
                max_map_change=float((new_heat.flatten(1)-heat.flatten(1)[:, p]).abs().max()))


def get_probs(name):
    return np.loadtxt(ROOT / "preds" / (name + ".csv"), delimiter=",", skiprows=1)[:, 1:8]


@torch.no_grad()
def probe_inputs(net, x, name, ids):
    """Change the input only, keeping the full-image model and BN statistics fixed."""
    assert not net.training
    results = {}
    for mode in ("full", "center", "border"):
        p = net(mask_input(x, mode)).softmax(1).cpu().numpy()
        if mode == "full":
            np.testing.assert_allclose(p, get_probs(name)[ids], rtol=0, atol=1e-10)
        results[mode] = p.tolist()
    if name == "cnn_s0":
        # Decompose the logit difference before rectification; negative terms matter.
        nv, mel = CLASSES.index("nv"), CLASSES.index("mel")
        features = net.features(x)
        weights = net.head.weight[nv] - net.head.weight[mel]
        bias = (net.head.bias[nv] - net.head.bias[mel]).item()
        terms = (features * weights[:, None, None]).sum(1) / (features.size(2) * features.size(3))
        p = np.asarray(results["full"])
        np.testing.assert_allclose(terms.sum((1, 2)).cpu().numpy() + bias,
                                   np.log(p[:, nv] / p[:, mel]), rtol=0, atol=1e-10)
        results["nv_minus_mel"] = dict(bias=bias, spatial_terms=terms.cpu().tolist())
    return results


def explain(device="cuda"):
    torch.set_num_threads(4)
    images, y = load_splits()["test"]
    cnn_p, vit_p = get_probs("cnn_s0"), get_probs("vit_s0")
    ids = select_pairs(y, cnn_p, vit_p)
    cnn, ck = restore(ROOT/"runs/cnn_s0/best.pt", device)
    x = prepare(images[ids], ck).to(device=device, dtype=torch.float64)
    # Run before the zero-input control changes the CNN's padding mode.
    probe = dict(ids=ids, classes=CLASSES, cnn_s0=probe_inputs(cnn, x, "cnn_s0", ids))
    logits, cam, checks = grad_cam(cnn, x)
    np.testing.assert_allclose(logits.softmax(1).cpu().numpy(), cnn_p[ids], atol=1e-8)
    zeros = torch.zeros_like(x[:1])
    zlogits, zero_map, zchecks = grad_cam(cnn, zeros)
    # Inspect the effect of convolutional boundary padding on a constant input.
    for module in cnn.modules():
        if isinstance(module, torch.nn.Conv2d):
            module.padding_mode = "replicate"
    _, replicated, _ = grad_cam(cnn, zeros)
    zchecks.update(pred=int(zlogits.argmax()), low=float(zero_map.min()), high=float(zero_map.max()),
                   replicate_range=float(replicated.max()-replicated.min()))
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), layout="constrained")
    for ax, matrix, title in zip(axes, (zero_map, replicated), ("原网络 · 零填充", "对照 · 复制填充")):
        image = ax.imshow(matrix[0].cpu().numpy(), cmap="inferno", interpolation="nearest",
                          vmin=0, vmax=max(float(zero_map.max()), float(replicated.max())))
        ax.set_title(title)
        ax.set_axis_off()
    fig.colorbar(image, ax=axes, shrink=.82, label="原始 Grad-CAM 值")
    save(fig, "zero_control.png")
    triplets(images, y, ids, upsample(cam), cnn_p, "Grad-CAM", "cnn")
    raw = [cam]
    audit = dict(ids=ids, gradcam=checks, zero=zchecks)
    for name in ("vit_s0", "vit_nopos"):
        model, meta = restore(ROOT / "runs" / name / "best.pt", device)
        if name == "vit_nopos":
            assert model.pos_embed.count_nonzero() == 0 and not model.pos_embed.requires_grad
        logits, maps, err = rollout(model, x)
        np.testing.assert_allclose(logits.softmax(1).cpu().numpy(), get_probs(name)[ids], atol=1e-8)
        audit[name] = dict(row_error=err, **swap_patches(model, x, logits, maps))
        raw.append(maps)
        if name == "vit_s0":
            probe[name] = probe_inputs(model, x, name, ids)
            triplets(images, y, ids, upsample(maps), vit_p, "Rollout", "vit")
    grids = [scale(m).cpu().numpy() for m in raw]
    grid_comparison(images, ids, grids)
    audit["pairs"] = []
    for i, idx in enumerate(ids):
        a, b, c = [g[i].flatten() for g in grids]
        peaks = [[int(m.argmax()//7+1), int(m.argmax()%7+1)] if np.ptp(m) else None for m in (a,b,c)]
        def corr(u, v):
            return float(np.corrcoef(u, v)[0, 1]) if np.ptp(u) and np.ptp(v) else None
        audit["pairs"].append(dict(index=idx, peaks=peaks, corr=corr(a,b), no_pos_corr=corr(b,c)))
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    (out / "mask_probe.json").write_text(json.dumps(probe, indent=2), encoding="utf-8")
    (out / "attention.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    np.savez_compressed(out / "maps.npz", ids=ids, grad_cam=cam.cpu().numpy(),
                        rollout=raw[1].cpu().numpy(), no_pos=raw[2].cpu().numpy(),
                        zero=zero_map.cpu().numpy(), replicate=replicated.cpu().numpy())
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    explain()

"""Standalone checkpoint -> CSV + JSON. No training state is imported."""
import argparse
import csv
import hashlib
import io
import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy.special import softmax

from data import ROOT, load_splits, mask_input, normalize
from metrics import calibration, evaluate, fit_temperature
from models import build


def restore(path, device):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    # Convert before loading to preserve any FP64 checkpoint without rounding.
    model = build(ckpt["model"], ckpt["config"]).double()
    model.load_state_dict(ckpt.pop("state_dict"), strict=True)
    # FP64 keeps the batch-size check well below 1e-6 even for different BLAS kernels.
    return model.to(device=device, dtype=torch.float64).eval(), ckpt


def prepare(images, ckpt):
    return mask_input(normalize(images, ckpt["mean"], ckpt["std"]), ckpt["mask"])


@torch.no_grad()
def predict(model, x, bs):
    model.eval()
    device = next(model.parameters()).device
    return torch.cat([model(chunk.to(device=device, dtype=torch.float64))
                      for chunk in x.split(bs)]).cpu().numpy()


def csv_bytes(p, classes):
    buf = io.StringIO(newline="")
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["index", *["prob_" + label for label in classes], "pred", "confidence"])
    for i, (row, pred) in enumerate(zip(p, p.argmax(1))):
        writer.writerow([i, *row, pred, row[pred]])
    return buf.getvalue().encode("utf-8")


def infer(ckpt, arrays, device, split, out, bs=256, verify=False):
    net, meta = restore(ckpt, device)
    val_x, val_y = arrays["val"]
    val_logits = predict(net, prepare(val_x, meta), bs)
    t = fit_temperature(val_logits, val_y)
    images, y = arrays[split]
    x = prepare(images, meta)
    predict(net, x[:bs], bs)  # warm up device, including host readback
    start = time.perf_counter()
    z = predict(net, x, bs)
    elapsed = time.perf_counter() - start
    p = softmax(z, axis=1)
    assert np.max(abs(p.sum(axis=1)-1)) < 1e-5
    payload = csv_bytes(p, meta["classes"])
    metrics = evaluate(p, y)
    metrics.update(model=meta["model"], seed=meta["seed"], params=meta["params"],
                   split=split, temperature=t, calibrated=calibration(softmax(z/t, axis=1), y),
                   device=str(device), hardware=torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
                   images_per_second=len(y)/elapsed, batch_size=bs, precision="float64",
                   md5=hashlib.md5(payload).hexdigest())
    if verify:
        second = csv_bytes(softmax(predict(net, x, bs), axis=1), meta["classes"])
        assert payload == second
        other = 37 if bs != 37 else 128
        diff = float(np.max(abs(p - softmax(predict(net, x, other), axis=1))))
        assert diff < 1e-6
        metrics.update(repeat_identical=True, other_bs=other, batch_max_abs=diff)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(payload)
    if split == "test":
        # Keep checkpoint metrics intact when a user exports to a scratch location.
        if out.resolve() == (ROOT / "preds" / (ckpt.parent.name + ".csv")).resolve():
            (ckpt.parent / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        else:
            (out.parent / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    out.with_suffix(".metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"{ckpt.parent.name} {split} acc={metrics['acc']:.5f} F1={metrics['macro_f1']:.5f} "
          f"ECE={metrics['ece']:.5f} T={t:.4f} {metrics['images_per_second']:.0f} img/s", flush=True)
    return metrics


def infer_all(device):
    torch.set_num_threads(4)
    arrays = load_splits()
    paths = sorted((ROOT / "runs").glob("*/best.pt"))
    if not paths:
        raise FileNotFoundError("Run python main.py --stage train first.")
    for path in paths:
        name = path.parent.name
        infer(path, arrays, torch.device(device), "test", ROOT / "preds" / f"{name}.csv",
              verify=name[-3:] in ("_s0", "_s1", "_s2"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--split", choices=["val", "test", "train"], default="test")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--verify", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    infer(args.ckpt, load_splits(), torch.device(args.device), args.split, args.out, args.batch_size, args.verify)

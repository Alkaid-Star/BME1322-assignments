"""Run the four missed baselines on CPU, extending to nine only if all pass."""
import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import json
import sys

import torch
import torchvision
import numpy as np

from data import ROOT, Loaders, load_splits, normalize
from models import build
from train import device_for, train_one


FIRST = ("mlp_s0", "cnn_s1", "cnn_s2", "vit_s2")
REMAINING = ("mlp_s1", "mlp_s2", "cnn_s0", "vit_s0", "vit_s1")
OUT = ROOT / "runs" / "cpu_fp32"
KEYS = ("acc", "macro_f1")
TOL = 0.015


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temp.replace(path)


@torch.no_grad()
def test(folder, arrays):
    from infer import csv_bytes
    from metrics import evaluate

    ck = torch.load(folder / "best.pt", weights_only=True, map_location="cpu")
    assert ck["device"] == "cpu" and not ck["amp"] and ck["epochs"] == 40
    net = build(ck["model"], ck["config"])
    net.load_state_dict(ck["state_dict"])
    net.eval()
    assert all(p.device.type == "cpu" and p.dtype == torch.float32 for p in net.parameters())
    images, labels = arrays["test"]
    prob = torch.cat([net(batch).softmax(dim=1) for batch in normalize(images).split(256)])
    assert prob.dtype == torch.float32 and prob.shape == (2005, 7)
    p = prob.numpy()
    np.testing.assert_allclose(p.sum(1), 1., atol=1e-6)
    metrics = evaluate(p, labels)
    metrics.update(device="cpu", precision="float32", split="test", batch_size=256)
    (folder / "test.csv").write_bytes(csv_bytes(p, ck["classes"]))
    save(folder / "metrics.json", metrics)
    return metrics


def compare(metrics, ref):
    delta = {k: metrics[k] - ref[k] for k in KEYS}
    return {**{k: metrics[k] for k in KEYS}, "delta": delta,
            "passed": all(abs(d) <= TOL for d in delta.values())}


def main():
    device = device_for("cpu")
    assert not torch.cuda.is_available() and torch.get_default_dtype() == torch.float32
    print(sys.executable, torch.__version__, torchvision.__version__, np.__version__,
          "device=cpu FP32 threads=", torch.get_num_threads(), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    arrays = load_splits()
    loaders = Loaders(arrays, cuda=False)
    refs = read(ROOT / "assignment5-data" / "baseline_scores.json")
    results = {}
    for name in FIRST + REMAINING:
        if name == REMAINING[0] and not all(results[n]["cpu"]["passed"] for n in FIRST):
            print("STOP: first four did not all pass. Remaining five not started.", flush=True)
            break
        model, seed = name.split("_s")
        folder = OUT / name
        if not (folder / "training.json").exists() or not (folder / "best.pt").exists():
            train_one(loaders, device, f"cpu_fp32/{name}", model, int(seed))
        meta = read(folder / "training.json")
        assert (meta["model"], meta["seed"], meta["device"], meta["amp"]) == (model, int(seed), "cpu", False)
        cpu = test(folder, arrays)
        gpu = read(ROOT / "preds" / f"{name}.metrics.json")
        ref = refs[model]["seeds"][seed]
        row = dict(reference={k: ref[k] for k in KEYS}, cpu=compare(cpu, ref), gpu=compare(gpu, ref),
                   best_epoch=meta["best_epoch"], seconds=meta["seconds"])
        results[name] = row
        save(ROOT / "results" / "cpu_check.json", results)
        print(name, row, flush=True)
    print("CPU passed", sum(r["cpu"]["passed"] for r in results.values()), "of", len(results), flush=True)


if __name__ == "__main__":
    main()

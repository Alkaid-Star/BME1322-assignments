"""CPU FP64 training and paired comparison for the three baseline MLP seeds."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import sys
import numpy as np
import torch
import torchvision

from cpu_check import compare, read, save
from data import ROOT, Loaders, load_splits
from train import device_for, train_one


def main():
    from infer import infer

    device = device_for("cpu")
    assert not torch.cuda.is_available() and torch.get_default_dtype() == torch.float32
    print(sys.executable, torch.__version__, torchvision.__version__, np.__version__,
          "CPU, FP64, threads", torch.get_num_threads(), flush=True)
    arrays = load_splits()
    loaders = Loaders(arrays, cuda=False)
    refs = read(ROOT / "assignment5-data/baseline_scores.json")["mlp"]["seeds"]
    out = ROOT / "results" / "mlp_cpu_fp64.json"
    out.parent.mkdir(exist_ok=True)
    results = {}
    for seed in range(3):
        name = f"mlp_s{seed}"
        folder = ROOT / "runs" / "cpu_fp64" / name
        path = folder / "best.pt"
        if not (path.exists() and (folder / "training.json").exists()):
            train_one(loaders, device, f"cpu_fp64/{name}", "mlp", seed, dtype=torch.float64)
        ck = torch.load(path, map_location="cpu", weights_only=True)
        assert ck["model"] == "mlp" and ck["seed"] == seed and ck["epochs"] == 40
        assert ck["device"] == "cpu" and not ck["amp"] and ck["fp64_first_update_verified"]
        assert all(t.dtype == torch.float64 for t in ck["state_dict"].values() if t.is_floating_point())
        test = infer(path, arrays, device, "test", folder / "test.csv", bs=256, verify=True)
        ref = refs[str(seed)]
        single = read(ROOT / "runs" / "cpu_fp32" / name / "metrics.json")
        gpu = read(ROOT / "preds" / f"{name}.metrics.json")
        row = dict(reference={k: ref[k] for k in ("acc", "macro_f1")},
                   cpu_fp64=compare(test, ref), cpu_fp32=compare(single, ref),
                   gpu_amp=compare(gpu, ref), best_epoch=ck["best_epoch"],
                   val_macro_f1=ck["best_val_macro_f1"], seconds=ck["seconds"])
        results[name] = row
        save(out, results)
        print(name, row, flush=True)
    for key in ("reference", "cpu_fp64", "cpu_fp32", "gpu_amp"):
        print(key, {metric: float(np.mean([r[key][metric] for r in results.values()]))
                    for metric in ("acc", "macro_f1")}, flush=True)


if __name__ == "__main__":
    main()

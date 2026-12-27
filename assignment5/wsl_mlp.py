"""Train and evaluate three MLP seeds with the Windows CPU protocol on Linux."""
import platform
import sys

import numpy as np
import torch
import torchvision

from cpu_check import KEYS, compare, read, save, test
from data import ROOT, Loaders, load_splits
from train import device_for, train_one


def main():
    versions = (str(torch.__version__), torchvision.__version__, np.__version__)
    if platform.system() != "Linux" or versions != ("2.9.1+cpu", "0.24.1+cpu", "2.5.4"):
        raise RuntimeError(f"Expected Linux CPU wheels, got {platform.system()} {versions}")
    device = device_for("cpu")
    assert torch.get_default_dtype() == torch.float32 and torch.version.cuda is None
    assert not torch.is_autocast_enabled("cpu")
    environment = dict(kernel=platform.release(), os=platform.freedesktop_os_release()["PRETTY_NAME"],
                       python=platform.python_version(), executable=sys.executable,
                       torch=versions[0], torchvision=versions[1], numpy=versions[2],
                       threads=torch.get_num_threads(), device=str(device), amp=False, dtype="float32")
    print(environment, flush=True)
    arrays = load_splits()
    loaders = Loaders(arrays, cuda=False)
    references = read(ROOT / "assignment5-data/baseline_scores.json")["mlp"]["seeds"]
    results = {}
    out = ROOT / "results/mlp_wsl_fp32.json"
    out.parent.mkdir(exist_ok=True)
    for seed in range(3):
        name = f"mlp_s{seed}"
        folder = ROOT / "runs/wsl_fp32" / name
        if not all((folder / f).is_file() for f in ("training.json", "log.csv", "best.pt")):
            train_one(loaders, device, f"wsl_fp32/{name}", "mlp", seed, dtype=torch.float32)
        meta = read(folder / "training.json")
        assert meta["seed"] == seed and meta["parameter_dtype"] == "torch.float32"
        assert meta["torch_version"] == versions[0] and meta["device"] == "cpu" and not meta["amp"]
        result = test(folder, arrays)
        reference = references[str(seed)]
        row = dict(reference={k: reference[k] for k in KEYS}, wsl=compare(result, reference),
                   best_epoch=meta["best_epoch"], best_val_macro_f1=meta["best_val_macro_f1"],
                   seconds=meta["seconds"])
        windows = ROOT / "runs/cpu_fp32" / name / "metrics.json"
        if windows.exists():
            row["windows"] = compare(read(windows), reference)
        results[name] = row
        save(out, dict(environment=environment, runs=results))
        print(name, row, flush=True)
    print("WSL passed", sum(r["wsl"]["passed"] for r in results.values()), "of 3", flush=True)


if __name__ == "__main__":
    main()

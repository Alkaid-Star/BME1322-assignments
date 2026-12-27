"""MLP CPU experiment with FP32 training and validation, FP64 test and attribution."""
import platform
import sys

import numpy as np
import torch
import torchvision

from cpu_check import KEYS, compare, read, save
from data import ROOT, Loaders, load_splits, normalize
from infer import csv_bytes
from metrics import evaluate
from models import build
from train import device_for, train_one


RUN = "wsl_mlp_fp32_test64"
OUT = ROOT / "results" / RUN


@torch.no_grad()
def evaluate_pair(folder, original, arrays, reference):
    ck = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
    assert ck["device"] == "cpu" and not ck["amp"] and ck["epochs"] == 40
    assert ck["parameter_dtype"] == "torch.float32"
    model = build("mlp", ck["config"]).eval()
    model.load_state_dict(ck["state_dict"], strict=True)
    previous = torch.load(original / "best.pt", map_location="cpu", weights_only=True)
    same_weights = all(torch.equal(t, previous["state_dict"][k]) for k, t in ck["state_dict"].items())
    logs = [np.genfromtxt(path / "log.csv", delimiter=",", names=True) for path in (folder, original)]
    assert np.array_equal(logs[0]["epoch"], np.arange(1, 41))
    assert np.argmax(logs[0]["val_macro_f1"]) + 1 == ck["best_epoch"]
    same_logs = all(np.array_equal(logs[0][k], logs[1][k]) for k in logs[0].dtype.names if k != "seconds")
    images, y = arrays["test"]
    x = normalize(images)

    def probabilities(dtype, bs):
        model.to(dtype=dtype)
        p = torch.cat([model(batch.to(dtype=dtype)).softmax(1) for batch in x.split(bs)])
        assert p.dtype == dtype and p.shape == (2005, 7) and p.isfinite().all()
        return p.numpy()

    # Only change the math precision on the same normalized inputs and weights.
    p32 = probabilities(torch.float32, 256)
    p64 = probabilities(torch.float64, 256)
    assert np.array_equal(p64, probabilities(torch.float64, 256))
    batch_diff = float(np.max(np.abs(p64 - probabilities(torch.float64, 37))))
    assert batch_diff < 1e-6
    np.testing.assert_allclose(p64.sum(1), 1., rtol=0, atol=1e-12)
    prev = np.loadtxt(original / "test.csv", delimiter=",", skiprows=1)[:, 1:8].astype(np.float32)
    scores = evaluate(p64, y)
    scores.update(precision="float64", device="cpu", split="test", batch_size=256)
    save(folder / "metrics.json", scores)
    (folder / "test.csv").write_bytes(csv_bytes(p64, ck["classes"]))
    (folder / "control_fp32.csv").write_bytes(csv_bytes(p32, ck["classes"]))
    diff = np.abs(p64 - p32)
    return dict(reference={k: reference[k] for k in KEYS}, fp32=compare(evaluate(p32, y), reference),
                fp64=compare(scores, reference), best_epoch=ck["best_epoch"], seconds=ck["seconds"],
                same_training_history=same_logs, same_checkpoint=same_weights,
                identical_fp32_probs_to_prior_run=bool(np.array_equal(prev, p32)),
                changed_ids=np.flatnonzero(p64.argmax(1) != p32.argmax(1)).tolist(),
                max_abs_probability_change=float(diff.max()), mean_abs_probability_change=float(diff.mean()),
                fp64_batch_change=batch_diff, fp64_repeat_identical=True, n_test=len(y))


def main():
    device = device_for("cpu")
    assert platform.system() == "Linux" and torch.version.cuda is None
    assert torch.get_default_dtype() == torch.float32 and not torch.is_autocast_enabled("cpu")
    versions = (str(torch.__version__), torchvision.__version__, np.__version__)
    assert versions == ("2.9.1+cpu", "0.24.1+cpu", "2.5.4")
    environment = dict(os=platform.freedesktop_os_release()["PRETTY_NAME"], kernel=platform.release(),
                       executable=sys.executable, python=platform.python_version(), torch=versions[0],
                       torchvision=versions[1], numpy=versions[2], threads=torch.get_num_threads(),
                       device="cpu", amp=False, train="float32", validation="float32", test="float64")
    print(environment, flush=True)
    arrays = load_splits()
    loaders = Loaders(arrays, cuda=False)
    refs = read(ROOT / "assignment5-data/baseline_scores.json")["mlp"]["seeds"]
    OUT.mkdir(parents=True, exist_ok=True)
    results = {}
    for seed in range(3):
        name = f"mlp_s{seed}"
        folder = ROOT / "runs" / RUN / name
        if not all((folder / path).exists() for path in ("training.json", "log.csv", "best.pt")):
            train_one(loaders, device, f"{RUN}/{name}", "mlp", seed, dtype=torch.float32)
        results[name] = evaluate_pair(folder, ROOT / "runs/wsl_fp32" / name, arrays, refs[str(seed)])
        save(OUT / "comparison.json", dict(environment=environment, runs=results))
        print(name, results[name], flush=True)


if __name__ == "__main__":
    main()

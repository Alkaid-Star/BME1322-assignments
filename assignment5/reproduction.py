"""Apply the 2026-12-27 Assignment 5 erratum to saved scores, without training."""
import json
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
LIMITS = {"acc": 0.015, "macro_f1": 0.03}
KEYS = tuple(LIMITS)
MODELS = ("mlp", "cnn", "vit")
# These runs were independently repeated before the erratum. Keep them as controls.
REPEAT_CASES = ("mlp_s0", "cnn_s1", "cnn_s2", "vit_s2")
SUPPLEMENTS = {
    "cpu_check.json": ("cpu", "gpu"),
    "mlp_cpu_fp64.json": ("cpu_fp64", "cpu_fp32", "gpu_amp"),
    "mlp_wsl_fp32.json": ("wsl", "windows"),
    "wsl_mlp_fp32_test64/comparison.json": ("fp32", "fp64"),
}


def compare(metrics, ref):
    delta = {k: metrics[k] - ref[k] for k in KEYS}
    # Compare the original decimal values, including exact boundary cases.
    passed = all(abs(Decimal(str(metrics[k])) - Decimal(str(ref[k]))) <= Decimal(str(limit))
                 for k, limit in LIMITS.items())
    return {**{k: metrics[k] for k in KEYS}, "delta": delta, "passed": passed}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def reference(refs, name):
    model, seed = name.split("_s")
    return {k: refs[model]["seeds"][seed][k] for k in KEYS}


def assess_main(refs, metrics):
    rows = {}
    for model in MODELS:
        for seed in range(3):
            name = f"{model}_s{seed}"
            ref = reference(refs, name)
            rows[name] = {"reference": ref, **compare(metrics[name], ref)}
    return dict(erratum="2026-12-27", max_abs_delta=LIMITS,
                passed=sum(r["passed"] for r in rows.values()), total=len(rows), runs=rows)


def check_supplements(refs, update=False):
    """Check the archived comparisons. When requested, change only pass flags."""
    for file, configs in SUPPLEMENTS.items():
        path = RESULTS / file
        if not path.exists():
            continue
        data = read(path)
        rows = data.get("runs", data)
        changed = False
        for name, row in rows.items():
            ref = reference(refs, name)
            assert ref == row["reference"], (file, name)
            for key in configs:
                saved = row[key]
                expected = compare(saved, ref)
                assert expected["delta"] == saved["delta"], (file, name, key)
                if saved["passed"] != expected["passed"]:
                    if not update:
                        raise ValueError(f"Stale verdict in {file}: {name}/{key}")
                    saved["passed"] = expected["passed"]
                    changed = True
        if changed:
            newline = "\r\n" if b"\r\n" in path.read_bytes() else "\n"
            path.write_text(json.dumps(data, indent=2), encoding="utf-8", newline=newline)
        for key in configs:
            misses = [name for name, row in rows.items() if not row[key]["passed"]]
            print(file, key, f"{len(rows)-len(misses)}/{len(rows)}", misses)


if __name__ == "__main__":
    refs = read(ROOT / "assignment5-data/baseline_scores.json")
    metrics = {p.name.split(".")[0]: read(p) for p in (ROOT / "preds").glob("*_s?.metrics.json")}
    result = assess_main(refs, metrics)
    (RESULTS / "reproduction.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("Main runs", result["passed"], "/", result["total"])
    check_supplements(refs, update=True)

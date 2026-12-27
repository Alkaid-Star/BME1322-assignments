"""Training plan. All controls use seed 0 and reuse their 100% main experiment."""
from data import ROOT, Loaders, load_splits
from train import train_one, device_for


def plan():
    for seed in range(3):
        for model in ("cnn", "vit", "mlp"):
            yield dict(name=f"{model}_s{seed}", model=model, seed=seed)
    yield dict(name="mlp_wide", model="mlp", seed=0, hidden=512)
    for percent in (10, 25, 50):
        for model in ("mlp", "cnn", "vit"):
            yield dict(name=f"{model}_p{percent}", model=model, seed=0, percent=percent)
    yield dict(name="vit_nopos", model="vit", seed=0, position=False)
    for mask in ("border", "center"):
        yield dict(name=f"cnn_{mask}", model="cnn", seed=0, mask=mask)


def fit_all(device, resume=False, only_controls=False):
    loaders = Loaders(load_splits(), device.type == "cuda")
    for job in list(plan())[9 if only_controls else 0:]:
        directory = ROOT / "runs" / job["name"]
        if resume and all((directory / f).exists() for f in ("best.pt", "log.csv", "training.json")):
            print("Reusing", job["name"])
            continue
        train_one(loaders, device, **job)


if __name__ == "__main__":
    fit_all(device_for("cuda"), only_controls=True)

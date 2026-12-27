"""Check the original four controls and any new §2.5 misses on the same device."""
import argparse
import json
import sys

import torch
from torch.utils.data import DataLoader, Dataset, RandomSampler, SequentialSampler, BatchSampler

from data import ROOT, DATA
from reproduction import REPEAT_CASES, compare as compare_scores

sys.path.insert(0, str(ROOT / "assignment5-data"))


class ReferenceData(Dataset):
    """Route every sample through the course's own Derma.__getitem__."""
    def __init__(self, datasets):
        self.datasets = datasets

    def __getitem__(self, item):
        split, index, seed = item
        if seed is not None:
            torch.manual_seed(seed + torch.utils.data.get_worker_info().id)
        return self.datasets[split][index]


class ReferenceBatches:
    """Keep the reference per-image transforms, sampler and default collation."""
    def __iter__(self):
        base = torch.empty((), dtype=torch.int64).random_().item()
        for i, batch in enumerate(self.batches):
            yield [(self.split, idx, base if i < 4 and j == 0 else None)
                   for j, idx in enumerate(batch)]


class Split:
    def __init__(self, loader, key, dataset):
        self.loader = loader
        self.key = key
        train = key == "train"
        sampler = RandomSampler(dataset) if train else SequentialSampler(dataset)
        self.batches = BatchSampler(sampler, 128 if train else 256, drop_last=train)

    def __len__(self):
        return len(self.batches)

    def __iter__(self):
        self.loader.batch_sampler.split = self.key
        self.loader.batch_sampler.batches = self.batches
        return iter(self.loader)


def compare(device):
    import baselines as ref
    torch.set_num_threads(4)
    d = ref.load_arrays(DATA)
    datasets = {k: ref.Derma(d[k+"_x"], d[k+"_y"], k=="train") for k in ("train","val","test")}
    loader = DataLoader(ReferenceData(datasets), batch_sampler=ReferenceBatches(),
                        num_workers=4, persistent_workers=True, generator=torch.Generator(),
                        pin_memory=device.type == "cuda")
    splits = tuple(Split(loader,k,v) for k,v in datasets.items())
    scores = json.loads((ROOT / "assignment5-data/baseline_scores.json").read_text())
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    checks = {}
    for model, constructor in (("mlp", ref.SmallMLP), ("cnn", ref.SmallCNN), ("vit", ref.SmallViT)):
        for seed in range(3):
            name = f"{model}_s{seed}"
            reference = scores[model]["seeds"][str(seed)]
            own = json.loads((ROOT / "preds" / f"{name}.metrics.json").read_text())
            if name not in REPEAT_CASES and compare_scores(own, reference)["passed"]:
                continue
            print("Auditing", name, flush=True)
            ref.set_seed(seed)
            net = constructor().to(device)
            metrics, val, seconds = ref.train(net, splits, device)
            ck = torch.load(ROOT / "runs" / name / "best.pt", weights_only=True, map_location="cpu")
            weights = all(torch.equal(a.cpu(), b) for a, b in
                          zip(net.state_dict().values(), ck["state_dict"].values(), strict=True))
            checks[name] = dict(acc=metrics["acc"], macro_f1=metrics["macro_f1"],
                                best_val_macro_f1=float(val), same_weights=weights,
                                same_confusion=metrics["confusion"] == own["confusion"],
                                seconds=seconds, device=str(device))
            print(name, checks[name], flush=True)
    (out / "reference_check.json").write_text(json.dumps(checks, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    compare(torch.device(parser.parse_args().device))

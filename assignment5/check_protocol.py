"""Audit against the shipped code without importing it into the solution itself."""
import json
import sys

import torch
from torch.utils.data import DataLoader

from data import ROOT, Loaders, load_splits, subset
from models import CONFIG, build
from train import set_seed


def audit():
    sys.path.insert(0, str(ROOT / "assignment5-data"))
    import baselines as ref
    torch.set_num_threads(4)
    arrays = load_splits()
    for name, model in zip(("mlp", "cnn", "vit"), (ref.SmallMLP, ref.SmallCNN, ref.SmallViT)):
        for s in range(3):
            set_seed(s)
            net = build(name, CONFIG[name]).eval()
            state = torch.get_rng_state()
            ref.set_seed(s)
            control = model().eval()
            assert torch.equal(state, torch.get_rng_state())
            for a, b in zip(net.parameters(), control.parameters(), strict=True):
                assert torch.equal(a, b)
            x = torch.randn(4, 3, 28, 28)
            assert torch.equal(net(x), control(x))
        print(name, "identical initialization and forward, seeds 0/1/2")
    control_train = DataLoader(ref.Derma(*arrays["train"], train=True), batch_size=128,
                               shuffle=True, drop_last=True, num_workers=4, pin_memory=True)
    control_val = DataLoader(ref.Derma(*arrays["val"]), batch_size=256, num_workers=4)
    set_seed(0)
    build("cnn", CONFIG["cnn"])
    counts = []
    examples = []
    for epoch in (1, 2):
        for reference, indices in [(control_train, subset(100)), (control_val, None)]:
            start = torch.get_rng_state()
            batches = [(x.clone(),y.clone()) for x,y in reference]
            end = torch.get_rng_state()
            examples.append((epoch, indices, start, end, batches))
    ours = Loaders(arrays, True)
    for epoch, indices, start, end, batches in examples:
        torch.set_rng_state(start)
        for (x, y), (xx, yy) in zip(batches, ours.epoch(indices), strict=True):
            assert torch.equal(x, xx) and torch.equal(y, yy)
        assert torch.equal(end, torch.get_rng_state())
        counts.append(len(batches))
        print(epoch, len(batches), "batches bitwise identical including final RNG state")
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results/protocol.json").write_text(json.dumps(
        dict(initialization_and_forward={m:[0,1,2] for m in CONFIG}, loader_model="cnn_s0",
             identical_train_val_batches=counts, rng_equal=True), indent=2))


if __name__ == "__main__":
    audit()

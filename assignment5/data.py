"""Official splits, deterministic preprocessing and four-worker augmentation."""
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import BatchSampler, DataLoader, Dataset, RandomSampler, SequentialSampler
from torchvision import transforms as T

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "assignment5-data" / "dermamnist_28.npz"
CLASSES = ("akiec", "bcc", "bkl", "df", "mel", "nv", "vasc")
MEAN = (0.7631, 0.5381, 0.5614)
STD = (0.1366, 0.1543, 0.1692)
SIZES = {"train": 7007, "val": 1003, "test": 2005}


def load_splits(path=DATA):
    arrays = {}
    with np.load(path, allow_pickle=False) as archive:
        for name, size in SIZES.items():
            x, y = archive[name + "_images"], archive[name + "_labels"].ravel()
            assert x.shape == (size, 28, 28, 3) and x.dtype == np.uint8
            assert y.shape == (size,) and np.array_equal(np.unique(y), np.arange(7))
            arrays[name] = x, y.astype(np.int64)
    return arrays


def normalize(images, mean=MEAN, std=STD):
    x = torch.from_numpy(images).permute(0, 3, 1, 2).contiguous().float().div_(255)
    return T.functional.normalize(x, mean, std)


def mask_input(x, mode):
    if mode == "full":
        return x
    if mode not in ("center", "border"):
        raise ValueError(mode)
    center = torch.zeros_like(x[:1, :1], dtype=torch.bool)
    center[:, :, 4:24, 4:24] = True
    return x.masked_fill(center if mode == "border" else ~center, 0.0)


def subset(percent):
    # One fixed permutation, independent of the training RNG. Keep official order at 100%.
    n = SIZES["train"]
    if percent == 100:
        return np.arange(n)
    return np.sort(np.random.default_rng(0).permutation(n)[:round(n * percent / 100)])


class EpochBatches:
    """Reproduce the non-persistent DataLoader RNG sequence without Windows respawns.

    A new iterator normally consumes one int64 for base_seed, then RandomSampler
    draws its own seed. Give the persistent loader a separate generator and
    recreate those draws here. Validation consumes a base_seed too.
    """
    def configure(self, split, indices):
        self.split, self.indices = split, indices
        train = split == "train"
        sampler = RandomSampler(indices) if train else SequentialSampler(indices)
        self.batches = BatchSampler(sampler, 128 if train else 256, drop_last=train)

    def __iter__(self):
        base = torch.empty((), dtype=torch.int64).random_().item()
        for number, batch in enumerate(self.batches):
            yield self.split, self.indices[batch], base if number < 4 else None

    def __len__(self):
        return len(self.batches)


class BatchDataset(Dataset):
    def __init__(self, arrays):
        self.images, self.labels = arrays["train"]
        vx, vy = arrays["val"]
        self.val = normalize(vx), torch.from_numpy(vy)
        self.augment = T.Compose([
            T.RandomResizedCrop(28, scale=(0.7, 1.0), antialias=True),
            T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
            T.ColorJitter(0.1, 0.1, 0.1, 0.02),
            T.ToTensor(), T.Normalize(MEAN, STD),
        ])

    def __getitem__(self, key):
        split, ids, base = key
        if split == "val":
            return self.val[0][ids], self.val[1][ids]
        if base is not None:
            # All random torchvision transforms above use the worker's torch RNG.
            torch.manual_seed(base + torch.utils.data.get_worker_info().id)
        x = torch.stack([self.augment(Image.fromarray(self.images[i])) for i in ids])
        return x, torch.from_numpy(self.labels[ids])


class Loaders:
    def __init__(self, arrays, cuda):
        self.sampler = EpochBatches()
        self.loader = DataLoader(BatchDataset(arrays), sampler=self.sampler, batch_size=None,
                                 num_workers=4, persistent_workers=True, pin_memory=cuda,
                                 generator=torch.Generator().manual_seed(0))

    def epoch(self, indices=None):
        if indices is None:
            self.sampler.configure("val", np.arange(SIZES["val"]))
        else:
            self.sampler.configure("train", indices)
        return self.loader

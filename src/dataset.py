"""
PyTorch Dataset for Shard pair images. (Owner: Raghad)
Each sample: 64x128 RGB pair image -> label 0 right, 1 left, 2 above, 3 below, 4 none
"""
import os
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
CLASS_NAMES = ["right", "left", "above", "below", "none"]


def get_transforms(train):
    steps = []
    if train:
        # small colour changes + light blur; NO flips/rotations (they would change the label)
        steps += [T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02),
                  T.RandomApply([T.GaussianBlur(3)], p=0.2)]
    steps += [T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    return T.Compose(steps)


class PairDataset(Dataset):
    def __init__(self, root, split, max_samples=None):
        self.dir = os.path.join(root, split)
        self.df = pd.read_csv(os.path.join(self.dir, "labels.csv"))
        if max_samples:  # used later for the dataset-size curve
            self.df = self.df.sample(n=min(max_samples, len(self.df)), random_state=42)
        self.tf = get_transforms(train=(split == "train"))

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        img = Image.open(os.path.join(self.dir, row["file"])).convert("RGB")
        return self.tf(img), int(row["label"])


def get_loaders(root, batch_size=64, num_workers=0, max_train=None):
    train = PairDataset(root, "train", max_samples=max_train)
    val = PairDataset(root, "val")
    test = PairDataset(root, "test")
    return (DataLoader(train, batch_size, shuffle=True, num_workers=num_workers),
            DataLoader(val, batch_size, shuffle=False, num_workers=num_workers),
            DataLoader(test, batch_size, shuffle=False, num_workers=num_workers))


if __name__ == "__main__":
    # quick self-test:  python src/dataset.py
    tr, va, te = get_loaders("data/toy_pairs")
    print("samples  train/val/test:", len(tr.dataset), len(va.dataset), len(te.dataset))
    x, y = next(iter(tr))
    print("one batch  images:", tuple(x.shape), " labels:", y[:10].tolist())
    counts = tr.dataset.df["label"].value_counts().sort_index()
    print("train class counts:", {CLASS_NAMES[k]: int(v) for k, v in counts.items()})
"""
Toy pair generator (Owner: Raghad)
Cuts each image into a straight 3x3 grid and builds 5-class pair samples:
  0 right, 1 left, 2 above, 3 below, 4 none
Each sample = 'plus' layout: A in the centre, B copied on all 4 sides -> 192x192 image.
Usage (from repo root):  python src/make_toy_pairs.py --src toy_images --out data/toy_pairs
"""
import argparse, csv, os, random
from glob import glob
import cv2
import numpy as np

PIECE = 64
GRID = 3
LABELS = {"right": 0, "left": 1, "above": 2, "below": 3, "none": 4}


def cut_grid(img, grid=GRID):
    h, w = img.shape[:2]
    ph, pw = h // grid, w // grid
    pieces = {}
    for r in range(grid):
        for c in range(grid):
            pieces[(r, c)] = img[r * ph:(r + 1) * ph, c * pw:(c + 1) * pw]
    return pieces


def relation(a, b):
    (ra, ca), (rb, cb) = a, b
    if ra == rb and cb == ca + 1: return "right"
    if ra == rb and cb == ca - 1: return "left"
    if ca == cb and rb == ra - 1: return "above"
    if ca == cb and rb == ra + 1: return "below"
    return "none"


def make_pair_image(pa, pb):
    """'Plus' layout: A in the centre, a copy of B on each of its 4 sides.
    Every candidate boundary is now physically touching, so all 4 directions
    are equally easy to see. The class = which side has the seamless join (or none)."""
    P = PIECE
    pa = cv2.resize(pa, (P, P), interpolation=cv2.INTER_AREA)
    pb = cv2.resize(pb, (P, P), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((3 * P, 3 * P, 3), np.uint8)   # 192 x 192, black corners
    canvas[P:2 * P, P:2 * P] = pa        # A in the centre
    canvas[P:2 * P, 2 * P:3 * P] = pb    # B on the right
    canvas[P:2 * P, 0:P] = pb            # B on the left
    canvas[0:P, P:2 * P] = pb            # B above
    canvas[2 * P:3 * P, P:2 * P] = pb    # B below
    return canvas


def main(src, out, seed=42):
    random.seed(seed)
    exts = ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG")
    paths = sorted({p for e in exts for p in glob(os.path.join(src, "**", e), recursive=True)})
    if not paths:
        raise SystemExit(f"No images found in '{src}'")
    random.shuffle(paths)
    n = len(paths)
    splits = {"train": paths[:int(.7 * n)],
              "val": paths[int(.7 * n):int(.85 * n)],
              "test": paths[int(.85 * n):]}
    for split, imgs in splits.items():
        d = os.path.join(out, split)
        os.makedirs(d, exist_ok=True)
        rows, k = [], 0
        for img_id, p in enumerate(imgs):
            img = cv2.imread(p)
            if img is None or min(img.shape[:2]) < GRID * 32:
                continue
            pieces = cut_grid(img)
            pos, neg = [], []
            for a in pieces:
                for b in pieces:
                    if a == b:
                        continue
                    rel = relation(a, b)
                    (pos if rel != "none" else neg).append((a, b, rel))
            neg = random.sample(neg, len(pos))
            for a, b, rel in pos + neg:
                fname = f"{k:06d}.png"
                cv2.imwrite(os.path.join(d, fname), make_pair_image(pieces[a], pieces[b]))
                rows.append([fname, LABELS[rel], f"{split}_{img_id}"])
                k += 1
        with open(os.path.join(d, "labels.csv"), "w", newline="") as f:
            csv.writer(f).writerows([["file", "label", "image_id"]] + rows)
        print(f"{split}: {len(imgs)} images -> {k} pairs")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="toy_images")
    ap.add_argument("--out", default="data/toy_pairs")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    main(a.src, a.out, a.seed)
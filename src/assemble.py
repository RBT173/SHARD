"""
Puzzle assembly for Shard. (Owner: Raghad)

How it works:
  1. pair_probs():    the CNN looks at EVERY ordered pair of pieces (A, B) and gives
                      5 probabilities: B is right / left / above / below A, or none.
  2. compatibility(): turns them into two score tables
                      H[i, j] = how likely piece j sits directly RIGHT of piece i
                      V[i, j] = how likely piece j sits directly BELOW piece i
                      (each uses both views, e.g. "j right of i" AND "i left of j")
  3. assemble():      greedy placement. Start from the most confident pair, then keep
                      adding the (empty cell, piece) combination that fits best with
                      the pieces already placed, never growing past rows x cols.
  4. Every join keeps its confidence, so the app can mark weak joins in red.

Demo (from repo root):
  python src/assemble.py                          -> random unseen COCO image, best model
  python src/assemble.py --image my_photo.jpg --grid 3 --run <run_name>
Saves results/figures/assembly/<image>_<model>.png
"""
import argparse, os, random, sys, time
from glob import glob

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(__file__))
from dataset import get_transforms
from make_toy_pairs import cut_grid, make_pair_image

RIGHT, LEFT, ABOVE, BELOW, NONE = 0, 1, 2, 3, 4
OFFSETS = [(0, 1), (0, -1), (-1, 0), (1, 0)]  # right, left, above, below


# ---------------------------------------------------------------- 1. CNN scores
@torch.no_grad()
def pair_probs(model, pieces, device, batch=128):
    """P[i, j] = softmax over the 5 classes for the pair (A = piece i, B = piece j)."""
    n = len(pieces)
    tf = get_transforms(train=False)
    pairs = [(i, j) for i in range(n) for j in range(n) if i != j]
    P = np.zeros((n, n, 5), np.float32)
    for k in range(0, len(pairs), batch):
        chunk = pairs[k:k + batch]
        x = torch.stack([
            tf(Image.fromarray(cv2.cvtColor(make_pair_image(pieces[i], pieces[j]), cv2.COLOR_BGR2RGB)))
            for i, j in chunk]).to(device)
        probs = torch.softmax(model(x).float(), dim=1).cpu().numpy()
        for (i, j), p in zip(chunk, probs):
            P[i, j] = p
    return P


# ---------------------------------------------------------------- 2. score tables
def compatibility(P):
    Pt = P.transpose(1, 0, 2)               # Pt[i, j] = P[j, i]
    H = (P[:, :, RIGHT] + Pt[:, :, LEFT]) / 2   # j right of i  ==  i left of j
    V = (P[:, :, BELOW] + Pt[:, :, ABOVE]) / 2  # j below i     ==  i above j
    np.fill_diagonal(H, 0)
    np.fill_diagonal(V, 0)
    return H, V


def link_score(H, V, a, b, dr, dc):
    """Score that piece b sits at offset (dr, dc) from piece a."""
    if (dr, dc) == (0, 1):  return H[a, b]
    if (dr, dc) == (0, -1): return H[b, a]
    if (dr, dc) == (1, 0):  return V[a, b]
    return V[b, a]                           # (-1, 0): b above a


# ---------------------------------------------------------------- 3. greedy placement
def assemble(H, V, rows, cols):
    """Returns grid (rows x cols array of piece indices) and a list of joins
    (piece_a, piece_b, 'h' or 'v', confidence) for every neighbouring pair in the result."""
    n = H.shape[0]
    occ = {}                                 # (r, c) -> piece, in free coordinates
    i, j = np.unravel_index(H.argmax(), H.shape)
    k, l = np.unravel_index(V.argmax(), V.shape)
    if H[i, j] >= V[k, l]:
        occ[(0, 0)], occ[(0, 1)] = int(i), int(j)
    else:
        occ[(0, 0)], occ[(1, 0)] = int(k), int(l)

    while len(occ) < n:
        placed = set(occ.values())
        unplaced = [p for p in range(n) if p not in placed]
        rs = [r for r, _ in occ]
        cs = [c for _, c in occ]
        best = (-1, None, None)
        for (r, c) in list(occ):
            for dr, dc in OFFSETS:
                cell = (r + dr, c + dc)
                if cell in occ:
                    continue
                if max(rs + [cell[0]]) - min(rs + [cell[0]]) + 1 > rows:
                    continue
                if max(cs + [cell[1]]) - min(cs + [cell[1]]) + 1 > cols:
                    continue
                nbrs = [(occ[(cell[0] + a, cell[1] + b)], a, b) for a, b in OFFSETS
                        if (cell[0] + a, cell[1] + b) in occ]
                for p in unplaced:
                    # neighbour q is at cell+(a,b), so p is at offset (-a,-b) from q
                    s = np.mean([link_score(H, V, q, p, -a, -b) for q, a, b in nbrs])
                    s += 0.01 * (len(nbrs) - 1)  # small bonus: more neighbours = more evidence
                    if s > best[0]:
                        best = (s, cell, p)
        _, cell, p = best
        occ[cell] = p

    r0 = min(r for r, _ in occ)
    c0 = min(c for _, c in occ)
    grid = -np.ones((rows, cols), int)
    for (r, c), p in occ.items():
        grid[r - r0, c - c0] = p

    joins = []
    for r in range(rows):
        for c in range(cols):
            if c + 1 < cols:
                joins.append((grid[r, c], grid[r, c + 1], "h", float(H[grid[r, c], grid[r, c + 1]])))
            if r + 1 < rows:
                joins.append((grid[r, c], grid[r + 1, c], "v", float(V[grid[r, c], grid[r + 1, c]])))
    return grid, joins


# ---------------------------------------------------------------- 4. render + score
def render(pieces, grid, joins=None, threshold=0.6, tile=None):
    """Stitch pieces into one image. Joins below the threshold get a red line."""
    th, tw = tile or pieces[0].shape[:2]
    rows, cols = grid.shape
    out = np.zeros((rows * th, cols * tw, 3), np.uint8)
    pos = {}
    for r in range(rows):
        for c in range(cols):
            out[r * th:(r + 1) * th, c * tw:(c + 1) * tw] = cv2.resize(pieces[grid[r, c]], (tw, th))
            pos[grid[r, c]] = (r, c)
    for a, b, kind, conf in (joins or []):
        if conf >= threshold:
            continue
        r, c = pos[a]
        if kind == "h":
            x = (c + 1) * tw
            cv2.line(out, (x, r * th), (x, (r + 1) * th), (0, 0, 255), max(2, tw // 40))
        else:
            y = (r + 1) * th
            cv2.line(out, (c * tw, y), ((c + 1) * tw, y), (0, 0, 255), max(2, th // 40))
    return out


def puzzle_metrics(grid, true_pos):
    """direct: piece in exactly the right cell. neighbor: true neighbour links recovered."""
    rows, cols = grid.shape
    direct = np.mean([true_pos[grid[r, c]] == (r, c) for r in range(rows) for c in range(cols)])
    good, total = 0, 0
    for r in range(rows):
        for c in range(cols):
            for dr, dc in [(0, 1), (1, 0)]:
                if r + dr < rows and c + dc < cols:
                    (ra, ca), (rb, cb) = true_pos[grid[r, c]], true_pos[grid[r + dr, c + dc]]
                    good += (rb - ra, cb - ca) == (dr, dc)
                    total += 1
    return direct, good / total


# ---------------------------------------------------------------- demo
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default=None, help="any photo; default = random COCO image not used for training")
    ap.add_argument("--run", default=None, help="model run name; default = best validation F1 in results/runs.csv")
    ap.add_argument("--grid", type=int, default=3, help="cut into grid x grid pieces")
    ap.add_argument("--threshold", type=float, default=0.6, help="joins below this confidence are drawn red")
    ap.add_argument("--seed", type=int, default=None)
    a = ap.parse_args()
    if a.seed is not None:
        random.seed(a.seed)

    from evaluate import load_model  # imported here so the core functions need no sklearn
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if a.run is None:
        r = pd.read_csv("results/runs.csv")
        r = r[r["run"].apply(lambda x: os.path.exists(f"models/{x}.pt"))]
        a.run = r.sort_values("val_f1").iloc[-1]["run"]
    if a.image is None:
        used = set(os.listdir("toy_images")) if os.path.isdir("toy_images") else set()
        pool = [p for p in glob("data/val2017/*.jpg") if os.path.basename(p) not in used]
        a.image = random.choice(pool)

    img = cv2.imread(a.image)
    true_cells = cut_grid(img, a.grid)                     # {(r, c): piece}
    order = list(true_cells)
    random.shuffle(order)                                  # shuffle so the model can't cheat
    pieces = [true_cells[k] for k in order]
    true_pos = {i: k for i, k in enumerate(order)}

    model = load_model(a.run, device)
    t = time.time()
    H, V = compatibility(pair_probs(model, pieces, device))
    grid, joins = assemble(H, V, a.grid, a.grid)
    secs = time.time() - t
    direct, neigh = puzzle_metrics(grid, true_pos)
    weak = sum(conf < a.threshold for *_, conf in joins)

    shuffled = render(pieces, np.arange(len(pieces)).reshape(a.grid, a.grid))
    result = render(pieces, grid, joins, a.threshold)
    gap = np.full((shuffled.shape[0], 20, 3), 255, np.uint8)
    canvas = np.hstack([shuffled, gap, result])
    os.makedirs("results/figures/assembly", exist_ok=True)
    name = f"{os.path.splitext(os.path.basename(a.image))[0]}_{a.run.split('_lr')[0]}_{a.grid}x{a.grid}.png"
    cv2.imwrite(f"results/figures/assembly/{name}", canvas)

    print(f"model: {a.run}\nimage: {a.image}  ({a.grid}x{a.grid} = {len(pieces)} pieces)")
    print(f"direct accuracy {direct:.2f} | neighbor accuracy {neigh:.2f} | "
          f"perfect: {'YES' if direct == 1 else 'no'} | weak joins: {weak} | {secs:.2f} s")
    print(f"saved results/figures/assembly/{name}  (left: shuffled, right: assembled)")


if __name__ == "__main__":
    main()
"""Dataset integrity audit and leakage-aware splitting.

Usage:
    python -I scripts/data_prep.py --root /path/to/sartaj --out results/sartaj/data

Steps
1. Enumerate every image in Training/ and Testing/ (official split kept as metadata).
2. Exact duplicates: MD5 of decoded grayscale pixels (resized to 256x256 to ignore
   container/format differences) and MD5 of raw file bytes.
3. Near duplicates: 64-bit perceptual hash (pHash) and difference hash (dHash) on the
   grayscale image; two images are linked when BOTH Hamming distances are <= thresholds.
   Linked images are merged with union-find into "duplicate groups".
4. Reports: duplicate pairs within/between official splits and within/between classes
   (label conflicts).
5. Group-aware stratified split of the de-duplicated pool into
   train / val / cal / test so that no duplicate group crosses partitions.
   Images belonging to label-conflicting groups are excluded.
"""
import argparse, hashlib, json, os, sys
from collections import Counter, defaultdict

import numpy as np
from PIL import Image
import imagehash

CLASSES = os.environ.get("MRI_CLASSES", "glioma_tumor,meningioma_tumor,no_tumor,pituitary_tumor").split(",")
# Nickparvar (Kaggle): MRI_CLASSES=glioma,meningioma,notumor,pituitary


def enumerate_images(root):
    rows = []
    # nested layout root/{Training,Testing}/<class> or flat layout root/<class> (split="all")
    splits = ["Training", "Testing"] if os.path.isdir(os.path.join(root, "Training")) else [""]
    for split in splits:
        for ci, c in enumerate(CLASSES):
            d = os.path.join(root, split, c)
            for f in sorted(os.listdir(d)):
                if f.lower().endswith((".jpg", ".jpeg", ".png")):
                    rows.append(dict(path=os.path.join(split, c, f), official_split=split or "all",
                                     label=ci, cls=c))
    return rows


class UF:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, a):
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b:
            self.p[max(a, b)] = min(a, b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--phash_thr", type=int, default=6)
    ap.add_argument("--dhash_thr", type=int, default=8)
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    rows = enumerate_images(a.root)
    n = len(rows)
    ph, dh = [], []
    for r in rows:
        fp = os.path.join(a.root, r["path"])
        raw = open(fp, "rb").read()
        r["md5_bytes"] = hashlib.md5(raw).hexdigest()
        im = Image.open(fp)
        r["width"], r["height"] = im.size
        r["mode"] = im.mode
        g = im.convert("L")
        r["md5_pix"] = hashlib.md5(np.asarray(g.resize((256, 256))).tobytes()).hexdigest()
        p = imagehash.phash(g, hash_size=8)
        d = imagehash.dhash(g, hash_size=8)
        ph.append(np.array(p.hash, dtype=bool).ravel())
        dh.append(np.array(d.hash, dtype=bool).ravel())
    ph = np.stack(ph); dh = np.stack(dh)

    # pairwise Hamming distances (n ~ 3k -> 10M pairs, fine in chunks)
    uf = UF(n)
    pairs = []
    for i in range(n):
        dp = (ph[i + 1:] != ph[i]).sum(1)
        dd = (dh[i + 1:] != dh[i]).sum(1)
        js = np.where((dp <= a.phash_thr) & (dd <= a.dhash_thr))[0] + i + 1
        for j in js:
            uf.union(i, j)
            pairs.append((i, int(j), int(dp[j - i - 1]), int(dd[j - i - 1])))
    # exact duplicates are also near duplicates; make sure they are linked
    by_md5 = defaultdict(list)
    for i, r in enumerate(rows):
        by_md5[r["md5_pix"]].append(i)
    for v in by_md5.values():
        for j in v[1:]:
            uf.union(v[0], j)

    for i, r in enumerate(rows):
        r["group"] = uf.find(i)

    groups = defaultdict(list)
    for i, r in enumerate(rows):
        groups[r["group"]].append(i)

    # statistics
    stats = {}
    stats["n_images"] = n
    stats["per_split_class"] = {s: dict(Counter(r["cls"] for r in rows if r["official_split"] == s))
                               for s in sorted(set(r["official_split"] for r in rows))}
    stats["exact_dup_bytes_extra_copies"] = n - len(set(r["md5_bytes"] for r in rows))
    stats["exact_dup_pixels_extra_copies"] = n - len(by_md5)
    stats["near_dup_pairs"] = len(pairs)
    stats["n_groups"] = len(groups)
    stats["n_groups_size_gt1"] = sum(1 for g in groups.values() if len(g) > 1)
    stats["images_in_dup_groups"] = sum(len(g) for g in groups.values() if len(g) > 1)
    cross_split = [p for p in pairs if rows[p[0]]["official_split"] != rows[p[1]]["official_split"]]
    cross_class = [p for p in pairs if rows[p[0]]["label"] != rows[p[1]]["label"]]
    stats["pairs_cross_official_split"] = len(cross_split)
    stats["test_images_with_train_neardup"] = len(set(
        (p[0] if rows[p[0]]["official_split"] == "Testing" else p[1]) for p in cross_split))
    stats["pairs_label_conflict"] = len(cross_class)
    conflict_groups = {g for g, idx in groups.items() if len({rows[i]["label"] for i in idx}) > 1}
    stats["label_conflict_groups"] = len(conflict_groups)
    stats["images_in_label_conflict_groups"] = sum(len(groups[g]) for g in conflict_groups)
    stats["image_sizes_top10"] = Counter(f'{r["width"]}x{r["height"]}' for r in rows).most_common(10)
    stats["modes"] = dict(Counter(r["mode"] for r in rows))
    stats["thresholds"] = dict(phash=a.phash_thr, dhash=a.dhash_thr)

    # ---- group-aware stratified split (60/10/15/15) ----
    rng = np.random.default_rng(a.seed)
    keep_groups = [g for g in groups if g not in conflict_groups]
    by_label = defaultdict(list)
    for g in keep_groups:
        by_label[rows[groups[g][0]]["label"]].append(g)
    frac = dict(train=0.60, val=0.10, cal=0.15, test=0.15)
    assign = {}
    for lab, gl in by_label.items():
        gl = list(gl); rng.shuffle(gl)
        tot = sum(len(groups[g]) for g in gl)
        targets = {k: v * tot for k, v in frac.items()}
        filled = Counter()
        order = ["test", "cal", "val", "train"]  # fill small partitions first
        for g in gl:
            sz = len(groups[g])
            # choose partition with largest remaining deficit (relative)
            k = max(order, key=lambda k: (targets[k] - filled[k]) / targets[k])
            assign[g] = k; filled[k] += sz
    for r in rows:
        r["partition"] = assign.get(r["group"], "excluded_conflict")
    stats["partition_counts"] = {k: dict(Counter(r["cls"] for r in rows if r["partition"] == k))
                                 for k in ["train", "val", "cal", "test", "excluded_conflict"]}
    # verification: no group crosses partitions
    gp = defaultdict(set)
    for r in rows:
        gp[r["group"]].add(r["partition"])
    stats["groups_crossing_partitions"] = sum(1 for v in gp.values() if len(v) > 1)
    # verify no near-dup pair crosses partitions
    stats["neardup_pairs_crossing_partitions"] = sum(
        1 for p in pairs if rows[p[0]]["partition"] != rows[p[1]]["partition"])

    import csv
    with open(os.path.join(a.out, "manifest.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    with open(os.path.join(a.out, "neardup_pairs.csv"), "w") as f:
        f.write("i,j,path_i,path_j,label_i,label_j,phash_dist,dhash_dist\n")
        for i, j, dp, dd in pairs:
            f.write(f'{i},{j},{rows[i]["path"]},{rows[j]["path"]},{rows[i]["label"]},{rows[j]["label"]},{dp},{dd}\n')
    json.dump(stats, open(os.path.join(a.out, "data_audit.json"), "w"), indent=2)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()

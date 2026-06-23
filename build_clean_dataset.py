"""
Build a CLEAN, leakage-free dataset.

1. Pool all images per class (train + test together).
2. Cluster near-duplicates (dHash + union-find) -> each cluster = one unique 'scene'.
3. Split by CLUSTER (group-aware) so duplicates never straddle train/val/test.
   -> a test image is never a near-copy of any training image (no leakage).
Outputs dataset_clean/{train,val,test}/<class>/ with symlinked/copied images,
and prints how many genuinely unique images exist per class.
"""
import os, glob, shutil, random
from collections import defaultdict
import numpy as np
from PIL import Image

random.seed(42); np.random.seed(42)
HERE = os.path.dirname(os.path.abspath(__file__))
SRC  = os.path.join(HERE, "dataset")
DST  = os.path.join(HERE, "dataset_clean")
HASH_SIZE = 8
NEAR_DUP_THRESH = 6
VAL_FRAC, TEST_FRAC = 0.15, 0.15

def dhash(path):
    img = Image.open(path).convert("L").resize((HASH_SIZE + 1, HASH_SIZE))
    a = np.asarray(img, dtype=np.int16)
    return (a[:, 1:] > a[:, :-1]).flatten()

def hamming(a, b): return int(np.count_nonzero(a != b))

# ---- union-find ----
class UF:
    def __init__(self, n): self.p = list(range(n))
    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]; x = self.p[x]
        return x
    def union(self, a, b): self.p[self.find(a)] = self.find(b)

classes = sorted(os.listdir(os.path.join(SRC, "train")))

if os.path.exists(DST): shutil.rmtree(DST)

summary = []
for cls in classes:
    # pool train+test for this class
    files = []
    for split in ["train", "test"]:
        files += glob.glob(os.path.join(SRC, split, cls, "*"))
    files = [f for f in files if os.path.isfile(f)]
    hashes = [dhash(f) for f in files]

    # cluster near-duplicates
    uf = UF(len(files))
    for i in range(len(files)):
        for j in range(i + 1, len(files)):
            if hamming(hashes[i], hashes[j]) <= NEAR_DUP_THRESH:
                uf.union(i, j)
    clusters = defaultdict(list)
    for i in range(len(files)):
        clusters[uf.find(i)].append(files[i])
    cluster_reps = list(clusters.values())          # each = list of near-dup paths
    random.shuffle(cluster_reps)

    # group-aware split: whole clusters go to one split
    n = len(cluster_reps)
    n_test = max(1, round(n * TEST_FRAC))
    n_val  = max(1, round(n * VAL_FRAC))
    split_map = {"test": cluster_reps[:n_test],
                 "val":  cluster_reps[n_test:n_test + n_val],
                 "train": cluster_reps[n_test + n_val:]}

    # keep ONE representative image per cluster (drop exact redundancy / noise)
    counts = {}
    for split, cl in split_map.items():
        outdir = os.path.join(DST, split, cls); os.makedirs(outdir, exist_ok=True)
        k = 0
        for members in cl:
            rep = members[0]                         # one representative per unique scene
            shutil.copy(rep, os.path.join(outdir, f"{cls}_{k:03d}.jpg")); k += 1
        counts[split] = k
    summary.append((cls, len(files), n, counts))

print(f"{'class':16s} {'raw imgs':>9s} {'unique':>7s} {'train':>6s} {'val':>5s} {'test':>5s}")
tot = [0, 0, 0, 0, 0]
for cls, raw, uniq, c in summary:
    print(f"{cls:16s} {raw:9d} {uniq:7d} {c['train']:6d} {c['val']:5d} {c['test']:5d}")
    tot[0]+=raw; tot[1]+=uniq; tot[2]+=c['train']; tot[3]+=c['val']; tot[4]+=c['test']
print(f"{'TOTAL':16s} {tot[0]:9d} {tot[1]:7d} {tot[2]:6d} {tot[3]:5d} {tot[4]:5d}")
print(f"\nClean dataset written to {DST} (1 representative per unique scene, leakage-free split)")

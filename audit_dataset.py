"""
Dataset auditor — finds the 'noise' the model may be exploiting:
  * corrupt / unreadable images
  * exact & near-duplicate images WITHIN a split
  * train<->test LEAKAGE (near-duplicates across splits -> fake high accuracy)
  * class imbalance and image-size sanity
Uses a difference-hash (dHash) computed with PIL+NumPy (no extra deps).
"""
import os, glob
from collections import defaultdict
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "dataset")
HASH_SIZE = 8                      # 64-bit hash
NEAR_DUP_THRESH = 6                # Hamming distance <= this => near-duplicate

def dhash(path):
    img = Image.open(path).convert("L").resize((HASH_SIZE + 1, HASH_SIZE))
    a = np.asarray(img, dtype=np.int16)
    bits = a[:, 1:] > a[:, :-1]
    return bits.flatten()

def hamming(a, b):
    return int(np.count_nonzero(a != b))

# ---- scan ----
records = []          # (split, cls, path, hash, size)
corrupt = []
for split in ["train", "test"]:
    for cls in sorted(os.listdir(os.path.join(DATA, split))):
        d = os.path.join(DATA, split, cls)
        if not os.path.isdir(d):
            continue
        for f in glob.glob(os.path.join(d, "*")):
            try:
                with Image.open(f) as im:
                    im.verify()
                size = Image.open(f).size
                records.append((split, cls, f, dhash(f), size))
            except Exception as e:
                corrupt.append((f, str(e)[:60]))

print(f"Scanned {len(records)} images | corrupt/unreadable: {len(corrupt)}")
for f, e in corrupt:
    print("   CORRUPT:", os.path.relpath(f, HERE), "->", e)

# ---- class balance ----
print("\n--- class balance ---")
bal = defaultdict(lambda: [0, 0])
for split, cls, *_ in records:
    bal[cls][0 if split == "train" else 1] += 1
for cls, (tr, te) in sorted(bal.items()):
    print(f"   {cls:16s} train={tr:4d}  test={te:3d}")

# ---- size sanity ----
ws = [s[0] for *_, s in records]; hs = [s[1] for *_, s in records]
print(f"\n--- image sizes ---  width {min(ws)}-{max(ws)}  height {min(hs)}-{max(hs)}")

# ---- duplicates within split ----
print("\n--- exact/near duplicates WITHIN a split ---")
for split in ["train", "test"]:
    recs = [r for r in records if r[0] == split]
    dup_pairs = 0
    seen = []
    for r in recs:
        for s in seen:
            if s[1] == r[1] and hamming(r[3], s[3]) <= NEAR_DUP_THRESH:
                dup_pairs += 1
                break
        seen.append(r)
    print(f"   {split}: ~{dup_pairs} near-duplicate images (same class)")

# ---- LEAKAGE: test images that match a train image ----
print("\n--- TRAIN<->TEST LEAKAGE (the important one) ---")
train_recs = [r for r in records if r[0] == "train"]
test_recs = [r for r in records if r[0] == "test"]
leaks = []
for tr in test_recs:
    best = min(((hamming(tr[3], x[3]), x) for x in train_recs), key=lambda t: t[0])
    dist, match = best
    if dist <= NEAR_DUP_THRESH:
        leaks.append((tr, match, dist))

print(f"   {len(leaks)} / {len(test_recs)} test images are near-duplicates of a TRAIN image")
for tr, match, dist in leaks[:25]:
    same = "SAME-CLASS" if tr[1] == match[1] else "*** CROSS-CLASS ***"
    print(f"     test/{tr[1]}/{os.path.basename(tr[2])}  ~=  "
          f"train/{match[1]}/{os.path.basename(match[2])}  (dist={dist}, {same})")
pct = 100 * len(leaks) / max(len(test_recs), 1)
print(f"\n   => {pct:.0f}% of the test set leaks from training. "
      f"This is why test accuracy looks like 100%.")

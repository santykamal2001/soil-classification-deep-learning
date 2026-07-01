"""Build a montage grid per class from the unique-scene images, for visual inspection."""
import os, glob, math
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
SRC  = os.path.join(HERE, "dataset_clean")
OUT  = os.path.join(HERE, "_montages"); os.makedirs(OUT, exist_ok=True)
CELL, COLS = 160, 6

classes = sorted(os.listdir(os.path.join(SRC, "train")))
for c in classes:
    files = []
    for sp in ["train", "val", "test"]:
        files += sorted(glob.glob(os.path.join(SRC, sp, c, "*.jpg")))
    rows = math.ceil(len(files) / COLS)
    grid = Image.new("RGB", (COLS * CELL, rows * CELL), (30, 30, 30))
    for i, f in enumerate(files):
        im = Image.open(f).convert("RGB").resize((CELL, CELL))
        grid.paste(im, ((i % COLS) * CELL, (i // COLS) * CELL))
    grid.save(os.path.join(OUT, f"{c}.jpg"))
    print(f"{c}: {len(files)} unique scenes -> {c}.jpg")

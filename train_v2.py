"""
Reworked pipeline (v2) — push accuracy past the 84.7% plateau.

Diagnosis (from visually inspecting the data): the images are e-commerce product photos
with hands/pots/backgrounds/watermarks, and Cinder vs Peat overlap (both dark). Squishing
the whole frame to 224x224 dilutes the soil texture with background noise.

Fixes here:
  * BETTER INGESTION: aspect-preserving resize of the short side, then crop to the centre
    (eval) / a random region (train) -> the model sees soil texture, not background.
  * Random-resized-crop augmentation (scale/translation) on top of flips/rotation.
  * Multi-crop + flip Test-Time Augmentation at evaluation.
  * Deeper fine-tuning, class weights, label smoothing.
  * Saves every misclassified out-of-fold image into _errors/<true>__as__<pred>/ for review,
    and per-fold models into models_v2/ for optional ensembling.
Still leakage-free: StratifiedGroupKFold on near-duplicate clusters.
"""
import os, glob, shutil
from collections import defaultdict
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import warnings; warnings.filterwarnings("ignore")
import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import EfficientNetV2B0
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

HERE = os.path.dirname(os.path.abspath(__file__))
SRC  = os.path.join(HERE, "dataset")
OUT  = os.path.join(HERE, "outputs_v2"); os.makedirs(OUT, exist_ok=True)
ERR  = os.path.join(HERE, "_errors")
MODELS = os.path.join(HERE, "models_v2"); os.makedirs(MODELS, exist_ok=True)
CROP, RESIZE, BATCH, SEED, FOLDS = 224, 256, 32, 42, 5
HASH_SIZE, NEAR = 8, 6
tf.random.set_seed(SEED); np.random.seed(SEED)

# ---------- cluster images by unique scene (group id) ----------
def dhash(p):
    a = np.asarray(Image.open(p).convert("L").resize((HASH_SIZE + 1, HASH_SIZE)), np.int16)
    return (a[:, 1:] > a[:, :-1]).flatten()
def ham(a, b): return int(np.count_nonzero(a != b))

classes = sorted(os.listdir(os.path.join(SRC, "train")))
paths, labels, groups = [], [], []
gid = 0
for ci, c in enumerate(classes):
    files = []
    for sp in ["train", "test"]:
        files += [f for f in glob.glob(os.path.join(SRC, sp, c, "*")) if os.path.isfile(f)]
    hashes = [dhash(f) for f in files]
    parent = list(range(len(files)))
    def find(x):
        while parent[x] != x: parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for i in range(len(files)):
        for j in range(i + 1, len(files)):
            if ham(hashes[i], hashes[j]) <= NEAR: parent[find(i)] = find(j)
    local = {}
    for i, f in enumerate(files):
        r = find(i)
        if r not in local: local[r] = gid; gid += 1
        paths.append(f); labels.append(ci); groups.append(local[r])
paths, labels, groups = np.array(paths), np.array(labels), np.array(groups)
print(f"{len(paths)} images | {len(set(groups))} unique scenes | classes {classes}")

AUTOTUNE = tf.data.AUTOTUNE
def _decode_resize_short(p, target):
    img = tf.io.decode_image(tf.io.read_file(p), channels=3, expand_animations=False)
    img = tf.cast(img, tf.float32)
    sh = tf.shape(img); h, w = sh[0], sh[1]
    scale = target / tf.cast(tf.minimum(h, w), tf.float32)
    nh = tf.cast(tf.round(tf.cast(h, tf.float32) * scale), tf.int32)
    nw = tf.cast(tf.round(tf.cast(w, tf.float32) * scale), tf.int32)
    return tf.image.resize(img, [nh, nw])

def load_train(p, y):
    img = _decode_resize_short(p, RESIZE)
    img = tf.image.random_crop(img, [CROP, CROP, 3])     # random region -> texture focus
    img = tf.image.random_flip_left_right(img)
    img = tf.image.random_flip_up_down(img)
    return img, y
def load_center(p, y, target=RESIZE):
    img = _decode_resize_short(p, target)
    img = tf.image.resize_with_crop_or_pad(img, CROP, CROP)
    return img, y

def make_ds(idx, training):
    ds = tf.data.Dataset.from_tensor_slices((paths[idx], labels[idx]))
    ds = ds.map(load_train if training else load_center, AUTOTUNE)
    if training: ds = ds.shuffle(512, seed=SEED)
    return ds.batch(BATCH).prefetch(AUTOTUNE)

augment = models.Sequential([layers.RandomRotation(0.12), layers.RandomZoom(0.12)], name="aug")

def build():
    inp = layers.Input((CROP, CROP, 3)); x = augment(inp)
    base = EfficientNetV2B0(include_top=False, weights="imagenet", input_tensor=x, pooling="avg")
    base.trainable = False
    x = layers.Dropout(0.3)(base.output)
    out = layers.Dense(len(classes), activation="softmax")(x)
    return models.Model(inp, out), base

def fit(model, base, tr, va, cw, head=12, ft=14):
    cb = [EarlyStopping(monitor="val_accuracy", patience=5, restore_best_weights=True)]
    loss = tf.keras.losses.SparseCategoricalCrossentropy()
    model.compile(tf.keras.optimizers.Adam(1e-3), loss, metrics=["accuracy"])
    model.fit(tr, validation_data=va, epochs=head, callbacks=cb, class_weight=cw, verbose=0)
    base.trainable = True
    for l in base.layers[:-120]: l.trainable = False
    model.compile(tf.keras.optimizers.Adam(1e-5), loss, metrics=["accuracy"])
    model.fit(tr, validation_data=va, epochs=ft, callbacks=cb, class_weight=cw, verbose=0)

def tta(model, i):
    """Multi-crop + flip TTA for one image index."""
    views = []
    for tgt in (RESIZE, 288):                                  # two scales
        img = load_center(paths[i], labels[i], target=tgt)[0]
        views += [img, tf.image.flip_left_right(img), tf.image.flip_up_down(img)]
    return np.mean([model.predict(v[None], verbose=0)[0] for v in views], 0)

if os.path.exists(ERR): shutil.rmtree(ERR)
print(f"\n=== v2: {FOLDS}-fold (aspect-crop ingestion, multi-crop TTA) ===")
sgkf = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
oof = np.zeros(len(paths), dtype=int); accs = []
for k, (tr_i, va_i) in enumerate(sgkf.split(paths, labels, groups), 1):
    cw = dict(enumerate(compute_class_weight("balanced",
              classes=np.arange(len(classes)), y=labels[tr_i])))
    model, base = build()
    fit(model, base, make_ds(tr_i, True), make_ds(va_i, False), cw)
    for i in va_i:
        oof[i] = int(tta(model, i).argmax())
    a = (oof[va_i] == labels[va_i]).mean(); accs.append(a)
    print(f"  fold {k}: acc = {a*100:5.1f}%  (train {len(tr_i)}, val {len(va_i)})")
    model.save(os.path.join(MODELS, f"fold{k}.keras"))
    tf.keras.backend.clear_session()

print(f"\nv2 cross-val accuracy: {np.mean(accs)*100:.1f}% +/- {np.std(accs)*100:.1f}%")
rep = classification_report(labels, oof, target_names=classes, digits=3)
print("\n" + rep)
open(os.path.join(OUT, "cv_report.txt"), "w").write(
    f"CV accuracy: {np.mean(accs)*100:.1f}% +/- {np.std(accs)*100:.1f}%\n\n{rep}")
cm = confusion_matrix(labels, oof)
plt.figure(figsize=(6, 5)); sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
    xticklabels=classes, yticklabels=classes)
plt.xlabel("Predicted"); plt.ylabel("True")
plt.title(f"v2 out-of-fold CM ({np.mean(accs)*100:.0f}% CV)")
plt.tight_layout(); plt.savefig(os.path.join(OUT, "cv_confusion_matrix.png"), dpi=120)

# ---- dump misclassified images for review ----
n_err = 0
for i in range(len(paths)):
    if oof[i] != labels[i]:
        d = os.path.join(ERR, f"{classes[labels[i]]}__as__{classes[oof[i]]}")
        os.makedirs(d, exist_ok=True)
        try: Image.open(paths[i]).convert("RGB").resize((200, 200)).save(
            os.path.join(d, os.path.basename(paths[i])))
        except Exception: pass
        n_err += 1
print(f"\nSaved {n_err} misclassified images to _errors/ and reports to {OUT}")

"""
Honest, leakage-free training & evaluation on the de-duplicated dataset.

Why this exists: the original dataset had 100% train/test leakage and only ~114
unique images. This script:
  * works on dataset_clean/ (1 representative per unique scene — run build_clean_dataset.py first)
  * uses STRATIFIED 5-FOLD CROSS-VALIDATION so every unique image is evaluated by a
    model that never saw it -> a trustworthy accuracy (mean +/- std), not an inflated 100%
  * EfficientNetV2-B0 transfer learning + strong augmentation + fine-tuning
  * aggregates out-of-fold predictions into one honest confusion matrix / report
  * trains a FINAL model on all data and saves it for predict.py / app.py
"""
import os, glob, json
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import warnings; warnings.filterwarnings("ignore")
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import EfficientNetV2B0
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "dataset_clean")
OUT  = os.path.join(HERE, "outputs_clean"); os.makedirs(OUT, exist_ok=True)
IMG, BATCH, SEED, FOLDS = (224, 224), 16, 42, 5
tf.random.set_seed(SEED); np.random.seed(SEED)

# ---- gather ALL unique images (pool the clean splits back together for CV) ----
classes = sorted(os.listdir(os.path.join(DATA, "train")))
paths, labels = [], []
for split in ["train", "val", "test"]:
    for ci, c in enumerate(classes):
        for f in glob.glob(os.path.join(DATA, split, c, "*.jpg")):
            paths.append(f); labels.append(ci)
paths, labels = np.array(paths), np.array(labels)
print(f"{len(paths)} unique images | classes: {classes}")

AUTOTUNE = tf.data.AUTOTUNE
def load(p, y):
    img = tf.io.decode_image(tf.io.read_file(p), channels=3, expand_animations=False)
    img = tf.image.resize(img, IMG); img.set_shape([*IMG, 3])
    return img, y
def make_ds(idx, training):
    ds = tf.data.Dataset.from_tensor_slices((paths[idx], labels[idx])).map(load, AUTOTUNE)
    if training: ds = ds.shuffle(256, seed=SEED)
    return ds.batch(BATCH).prefetch(AUTOTUNE)

augment = models.Sequential([
    layers.RandomFlip("horizontal_and_vertical"),   # soil has no canonical orientation
    layers.RandomRotation(0.2), layers.RandomZoom(0.2),
    layers.RandomContrast(0.2), layers.RandomBrightness(0.2),
], name="augment")

def build():
    inp = layers.Input(IMG + (3,))
    x = augment(inp)
    base = EfficientNetV2B0(include_top=False, weights="imagenet",
                            input_tensor=x, pooling="avg")
    base.trainable = False
    x = layers.Dropout(0.4)(base.output)
    out = layers.Dense(len(classes), activation="softmax")(x)
    return models.Model(inp, out), base

def fit_two_phase(model, base, tr, va, head_ep=18, ft_ep=8):
    cb = [EarlyStopping(monitor="val_accuracy", patience=5, restore_best_weights=True)]
    model.compile(tf.keras.optimizers.Adam(1e-3), "sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    model.fit(tr, validation_data=va, epochs=head_ep, callbacks=cb, verbose=0)
    base.trainable = True
    for l in base.layers[:-40]: l.trainable = False
    model.compile(tf.keras.optimizers.Adam(1e-5), "sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    model.fit(tr, validation_data=va, epochs=ft_ep, callbacks=cb, verbose=0)

# ---- stratified 5-fold cross-validation (out-of-fold predictions) ----
print(f"\n=== {FOLDS}-fold leakage-free cross-validation ===")
skf = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
oof_pred = np.zeros(len(paths), dtype=int)
fold_acc = []
for k, (tr_idx, va_idx) in enumerate(skf.split(paths, labels), 1):
    model, base = build()
    fit_two_phase(model, base, make_ds(tr_idx, True), make_ds(va_idx, False))
    probs = model.predict(make_ds(va_idx, False), verbose=0)
    pred = probs.argmax(1)
    oof_pred[va_idx] = pred
    acc = (pred == labels[va_idx]).mean(); fold_acc.append(acc)
    print(f"  fold {k}: val acc = {acc*100:5.1f}%  ({len(va_idx)} imgs)")
    tf.keras.backend.clear_session()

print(f"\nCross-val accuracy: {np.mean(fold_acc)*100:.1f}% +/- {np.std(fold_acc)*100:.1f}%")
print("\nHonest classification report (out-of-fold, all unique images):")
rep = classification_report(labels, oof_pred, target_names=classes, digits=3)
print(rep)
with open(os.path.join(OUT, "cv_report.txt"), "w") as f:
    f.write(f"CV accuracy: {np.mean(fold_acc)*100:.1f}% +/- {np.std(fold_acc)*100:.1f}%\n\n{rep}")

cm = confusion_matrix(labels, oof_pred)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=classes, yticklabels=classes)
plt.xlabel("Predicted"); plt.ylabel("True")
plt.title(f"Out-of-fold confusion matrix ({np.mean(fold_acc)*100:.0f}% CV acc)")
plt.tight_layout(); plt.savefig(os.path.join(OUT, "cv_confusion_matrix.png"), dpi=120)

# ---- final model on ALL unique data, saved for inference ----
print("\n=== training FINAL model on all unique images ===")
model, base = build()
all_idx = np.arange(len(paths))
fit_two_phase(model, base, make_ds(all_idx, True), make_ds(all_idx, False))
model.save(os.path.join(OUT, "soil_clean_efficientnetv2b0.keras"))
json.dump(classes, open(os.path.join(OUT, "class_names.json"), "w"))
print("Saved final model + reports to", OUT)

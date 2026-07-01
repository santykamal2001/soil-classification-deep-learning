"""
Train ONE final model with the improved recipe (the 84.7%-CV pipeline) on all images
and save it for deployment (dashboard / predict.py).

Same recipe as train_improved.py: full-frame bilinear resize, colour-preserving
augmentation, EfficientNetV2-B0 two-phase transfer learning + deep fine-tune, class weights.
(Cross-validation already measured the honest accuracy; this just produces a servable model.)
"""
import os, glob, json
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import warnings; warnings.filterwarnings("ignore")
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import EfficientNetV2B0
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

HERE = os.path.dirname(os.path.abspath(__file__))
SRC  = os.path.join(HERE, "dataset")
OUT  = os.path.join(HERE, "outputs_improved"); os.makedirs(OUT, exist_ok=True)
IMG, BATCH, SEED = (224, 224), 32, 42
tf.random.set_seed(SEED); np.random.seed(SEED)

classes = sorted(os.listdir(os.path.join(SRC, "train")))
paths, labels = [], []
for ci, c in enumerate(classes):
    for sp in ["train", "test"]:
        for f in glob.glob(os.path.join(SRC, sp, c, "*")):
            if os.path.isfile(f):
                paths.append(f); labels.append(ci)
paths, labels = np.array(paths), np.array(labels)
tr, va = train_test_split(np.arange(len(paths)), test_size=0.1,
                          stratify=labels, random_state=SEED)
print(f"{len(paths)} images | classes {classes} | train {len(tr)} / monitor {len(va)}")

AUTOTUNE = tf.data.AUTOTUNE
def load(p, y):
    img = tf.io.decode_image(tf.io.read_file(p), channels=3, expand_animations=False)
    img = tf.image.resize(img, IMG); img.set_shape([*IMG, 3]); return img, y
def make_ds(idx, training):
    ds = tf.data.Dataset.from_tensor_slices((paths[idx], labels[idx])).map(load, AUTOTUNE)
    if training: ds = ds.shuffle(512, seed=SEED)
    return ds.batch(BATCH).prefetch(AUTOTUNE)

augment = models.Sequential([
    layers.RandomFlip("horizontal_and_vertical"),
    layers.RandomRotation(0.12), layers.RandomZoom(0.12),
], name="augment")

inp = layers.Input(IMG + (3,)); x = augment(inp)
base = EfficientNetV2B0(include_top=False, weights="imagenet", input_tensor=x, pooling="avg")
base.trainable = False
x = layers.Dropout(0.3)(base.output)
out = layers.Dense(len(classes), activation="softmax")(x)
model = models.Model(inp, out)

cw = dict(enumerate(compute_class_weight("balanced",
          classes=np.arange(len(classes)), y=labels[tr])))
cb = [EarlyStopping(monitor="val_accuracy", patience=5, restore_best_weights=True)]
loss = tf.keras.losses.SparseCategoricalCrossentropy()

print("Phase 1: train head (frozen backbone)…")
model.compile(tf.keras.optimizers.Adam(1e-3), loss, metrics=["accuracy"])
model.fit(make_ds(tr, True), validation_data=make_ds(va, False),
          epochs=12, callbacks=cb, class_weight=cw, verbose=0)
print("Phase 2: fine-tune top layers…")
base.trainable = True
for l in base.layers[:-120]: l.trainable = False
model.compile(tf.keras.optimizers.Adam(1e-5), loss, metrics=["accuracy"])
model.fit(make_ds(tr, True), validation_data=make_ds(va, False),
          epochs=14, callbacks=cb, class_weight=cw, verbose=0)

model.save(os.path.join(OUT, "soil_improved_efficientnetv2b0.keras"))
json.dump(classes, open(os.path.join(OUT, "class_names.json"), "w"))
print("Saved deployable model ->", os.path.join(OUT, "soil_improved_efficientnetv2b0.keras"))

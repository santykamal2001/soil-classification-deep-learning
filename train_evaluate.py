"""
Modernized soil-type image classifier
======================================
Replaces the 2023 from-scratch LeNet/AlexNet/ResNet notebooks with a single
transfer-learning pipeline using an ImageNet-pretrained EfficientNetV2-B0 backbone.

Modern practices applied:
  * tf.data input pipeline via image_dataset_from_directory (replaces ImageDataGenerator)
  * Keras augmentation LAYERS baked into the model graph
  * Transfer learning + fine-tuning (the right strategy for ~1k images)
  * Proper evaluation: classification report (precision/recall/F1) + confusion matrix
  * EarlyStopping / ReduceLROnPlateau callbacks, modern .keras save format

Run:  python train_evaluate.py
"""
import os, json
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import warnings; warnings.filterwarnings("ignore")

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import EfficientNetV2B0
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix

# ----------------------------------------------------------------------------- config
HERE      = os.path.dirname(os.path.abspath(__file__))
DATA_DIR  = os.path.join(HERE, "dataset")
TRAIN_DIR = os.path.join(DATA_DIR, "train")
TEST_DIR  = os.path.join(DATA_DIR, "test")
OUT_DIR   = os.path.join(HERE, "outputs"); os.makedirs(OUT_DIR, exist_ok=True)

IMG_SIZE   = (224, 224)          # EfficientNetV2-B0 native resolution
BATCH      = 32
SEED       = 42
HEAD_EPOCHS = int(os.environ.get("HEAD_EPOCHS", 14))   # train new head (frozen backbone)
FT_EPOCHS   = int(os.environ.get("FT_EPOCHS", 8))      # fine-tune top of backbone

# ----------------------------------------------------------------------------- data
# 80/20 split of the train folder for train/validation; the original test/ folder
# is kept as a truly held-out test set used only for final evaluation.
train_ds = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR, validation_split=0.2, subset="training", seed=SEED,
    image_size=IMG_SIZE, batch_size=BATCH, label_mode="int")
val_ds = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR, validation_split=0.2, subset="validation", seed=SEED,
    image_size=IMG_SIZE, batch_size=BATCH, label_mode="int")
test_ds = tf.keras.utils.image_dataset_from_directory(
    TEST_DIR, image_size=IMG_SIZE, batch_size=BATCH, label_mode="int", shuffle=False)

CLASS_NAMES = train_ds.class_names
NUM_CLASSES = len(CLASS_NAMES)
print("Classes:", CLASS_NAMES)

AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().prefetch(AUTOTUNE)
val_ds   = val_ds.cache().prefetch(AUTOTUNE)
test_ds  = test_ds.cache().prefetch(AUTOTUNE)

# ----------------------------------------------------------------------------- model
data_augmentation = models.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.1),
    layers.RandomZoom(0.15),
    layers.RandomContrast(0.1),
], name="augmentation")

def build_model():
    inputs = layers.Input(shape=IMG_SIZE + (3,))
    x = data_augmentation(inputs)
    # EfficientNetV2 expects raw [0,255] inputs; normalization is built in.
    base = EfficientNetV2B0(include_top=False, weights="imagenet",
                            input_tensor=x, pooling="avg")
    base.trainable = False                      # phase 1: freeze backbone
    x = layers.Dropout(0.3)(base.output)
    outputs = layers.Dense(NUM_CLASSES, activation="softmax")(x)
    model = models.Model(inputs, outputs)
    return model, base

model, base = build_model()
model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
              loss="sparse_categorical_crossentropy", metrics=["accuracy"])

callbacks = [
    EarlyStopping(monitor="val_accuracy", patience=4, restore_best_weights=True),
    ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=2, min_lr=1e-6),
]

print("\n=== PHASE 1: train classification head (backbone frozen) ===")
h1 = model.fit(train_ds, validation_data=val_ds, epochs=HEAD_EPOCHS, callbacks=callbacks)

print("\n=== PHASE 2: fine-tune top of EfficientNetV2 backbone ===")
base.trainable = True
for l in base.layers[:-40]:                     # unfreeze only the top ~40 layers
    l.trainable = False
model.compile(optimizer=tf.keras.optimizers.Adam(1e-5),   # low LR for fine-tuning
              loss="sparse_categorical_crossentropy", metrics=["accuracy"])
h2 = model.fit(train_ds, validation_data=val_ds, epochs=FT_EPOCHS, callbacks=callbacks)

# ----------------------------------------------------------------------------- save
model_path = os.path.join(OUT_DIR, "soil_efficientnetv2b0.keras")
model.save(model_path)
with open(os.path.join(OUT_DIR, "class_names.json"), "w") as f:
    json.dump(CLASS_NAMES, f)
print("Saved model ->", model_path)

# ----------------------------------------------------------------------------- evaluate
print("\n=== FINAL EVALUATION on held-out test set ===")
y_true, y_pred = [], []
for images, labels in test_ds:
    probs = model.predict(images, verbose=0)
    y_pred.extend(np.argmax(probs, axis=1))
    y_true.extend(labels.numpy())
y_true, y_pred = np.array(y_true), np.array(y_pred)

acc = (y_true == y_pred).mean()
report = classification_report(y_true, y_pred, target_names=CLASS_NAMES, digits=3)
print(f"\nTest accuracy: {acc*100:.2f}%\n")
print(report)
with open(os.path.join(OUT_DIR, "classification_report.txt"), "w") as f:
    f.write(f"Test accuracy: {acc*100:.2f}%\n\n{report}")

# confusion matrix heatmap
cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
plt.xlabel("Predicted"); plt.ylabel("True"); plt.title("Confusion Matrix (test set)")
plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, "confusion_matrix.png"), dpi=120)

# training-curve plot (combined phases)
def merge(k): return h1.history.get(k, []) + h2.history.get(k, [])
plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(merge("accuracy"), label="train"); plt.plot(merge("val_accuracy"), label="val")
plt.axvline(len(h1.history["accuracy"]) - .5, ls="--", c="grey")
plt.title("Accuracy"); plt.xlabel("epoch"); plt.legend()
plt.subplot(1, 2, 2)
plt.plot(merge("loss"), label="train"); plt.plot(merge("val_loss"), label="val")
plt.axvline(len(h1.history["loss"]) - .5, ls="--", c="grey")
plt.title("Loss"); plt.xlabel("epoch"); plt.legend()
plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, "training_curves.png"), dpi=120)
print("\nSaved outputs to", OUT_DIR)

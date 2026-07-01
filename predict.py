"""
Predict soil type for a single image, using the honest (leakage-free) model.

Uses Test-Time Augmentation (TTA): the image is classified in several flipped
orientations and the probabilities are averaged -> more robust predictions.

Usage:  python predict.py /path/to/soil.jpg
"""
import os, sys, json
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import warnings; warnings.filterwarnings("ignore")
import numpy as np
import tensorflow as tf

HERE = os.path.dirname(os.path.abspath(__file__))
# Prefer the best (improved, 84.7%) model; fall back to clean, then legacy.
CANDIDATES = [
    ("outputs_improved", "soil_improved_efficientnetv2b0.keras"),
    ("outputs_clean",    "soil_clean_efficientnetv2b0.keras"),
    ("outputs",          "soil_efficientnetv2b0.keras"),
]
for folder, fname in CANDIDATES:
    if os.path.exists(os.path.join(HERE, folder, fname)):
        OUT, MODEL = os.path.join(HERE, folder), os.path.join(HERE, folder, fname)
        break
else:
    raise SystemExit("No trained model found — run save_final_improved.py first.")
IMG_SIZE = (224, 224)

model = tf.keras.models.load_model(MODEL)
class_names = json.load(open(os.path.join(OUT, "class_names.json")))

def predict(path, tta=True):
    img = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
    img = tf.image.resize(img, IMG_SIZE)                   # bilinear, matches training
    views = [img, tf.image.flip_left_right(img), tf.image.flip_up_down(img)] if tta else [img]
    probs = np.mean([model.predict(v[None, ...], verbose=0)[0] for v in views], axis=0)
    idx = int(np.argmax(probs))
    print(f"\nImage: {path}")
    print(f"Prediction: {class_names[idx].replace('_', ' ')}  "
          f"(confidence {probs[idx]*100:.1f}%{'  · TTA' if tta else ''})")
    print("All probabilities:")
    for c, p in sorted(zip(class_names, probs), key=lambda t: -t[1]):
        print(f"   {c.replace('_',' '):16s} {p*100:5.1f}%")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("Usage: python predict.py <image_path>")
    predict(sys.argv[1])

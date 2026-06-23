"""
Predict the soil type of a single image with the modernized model.
Usage:  python predict.py /path/to/soil.jpg
"""
import os, sys, json
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import warnings; warnings.filterwarnings("ignore")
import numpy as np
import tensorflow as tf

HERE = os.path.dirname(os.path.abspath(__file__))
OUT  = os.path.join(HERE, "outputs")
IMG_SIZE = (224, 224)

model = tf.keras.models.load_model(os.path.join(OUT, "soil_efficientnetv2b0.keras"))
class_names = json.load(open(os.path.join(OUT, "class_names.json")))

def predict(path):
    # Use tf.image.resize (bilinear) to EXACTLY match the training/eval pipeline
    # (image_dataset_from_directory). load_img defaults to nearest-neighbour, which
    # subtly shifts pixels and can flip borderline predictions.
    raw = tf.io.read_file(path)
    img = tf.io.decode_image(raw, channels=3, expand_animations=False)
    arr = tf.image.resize(img, IMG_SIZE)[None, ...]        # model handles normalization
    probs = model.predict(arr, verbose=0)[0]
    idx = int(np.argmax(probs))
    print(f"\nImage: {path}")
    print(f"Prediction: {class_names[idx]}  (confidence {probs[idx]*100:.1f}%)")
    print("All probabilities:")
    for c, p in sorted(zip(class_names, probs), key=lambda t: -t[1]):
        print(f"   {c:16s} {p*100:5.1f}%")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("Usage: python predict.py <image_path>")
    predict(sys.argv[1])

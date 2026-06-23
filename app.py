"""
Soil Classifier — Modern UI (Streamlit)
=======================================
Replaces the old Django app with an interactive dashboard:
  * Predict        : upload a soil image -> class + confidence chart
  * Performance    : test accuracy, precision/recall/F1, confusion matrix, curves
  * Analytics      : dataset distribution + sample gallery

Run:  streamlit run app.py
"""
import os, json, glob
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import warnings; warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix

HERE     = os.path.dirname(os.path.abspath(__file__))
OUT      = os.path.join(HERE, "outputs")
DATA     = os.path.join(HERE, "dataset")
IMG_SIZE = (224, 224)

st.set_page_config(page_title="Soil Classifier", page_icon="🌱", layout="wide")

# ----------------------------------------------------------------- cached resources
@st.cache_resource(show_spinner="Loading model…")
def load_model():
    import tensorflow as tf
    model = tf.keras.models.load_model(os.path.join(OUT, "soil_efficientnetv2b0.keras"))
    classes = json.load(open(os.path.join(OUT, "class_names.json")))
    return model, classes

def preprocess(path_or_bytes):
    """Match training pipeline exactly: decode -> bilinear resize to 224, raw [0,255]."""
    import tensorflow as tf
    if isinstance(path_or_bytes, (bytes, bytearray)):
        img = tf.io.decode_image(path_or_bytes, channels=3, expand_animations=False)
    else:
        img = tf.io.decode_image(tf.io.read_file(path_or_bytes), channels=3,
                                 expand_animations=False)
    return tf.image.resize(img, IMG_SIZE)[None, ...]

@st.cache_data(show_spinner="Evaluating on held-out test set…")
def evaluate_testset():
    model, classes = load_model()
    y_true, y_pred, confs = [], [], []
    for ci, c in enumerate(classes):
        for f in sorted(glob.glob(os.path.join(DATA, "test", c, "*.jpg"))):
            p = model.predict(preprocess(f), verbose=0)[0]
            y_pred.append(int(np.argmax(p))); y_true.append(ci); confs.append(float(p.max()))
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    rep = classification_report(y_true, y_pred, target_names=classes,
                                output_dict=True, zero_division=0)
    cm = confusion_matrix(y_true, y_pred)
    acc = float((y_true == y_pred).mean())
    return acc, rep, cm, classes, float(np.mean(confs))

@st.cache_data
def dataset_counts():
    rows = []
    for split in ["train", "test"]:
        for c in sorted(os.listdir(os.path.join(DATA, split))):
            d = os.path.join(DATA, split, c)
            if os.path.isdir(d):
                rows.append({"class": c, "split": split,
                             "count": len(glob.glob(os.path.join(d, "*.jpg")))})
    return pd.DataFrame(rows)

# ----------------------------------------------------------------- header
st.title("🌱 Soil Type Classifier")
st.caption("EfficientNetV2-B0 (transfer learning) · 4 classes · modernized 2026 rebuild")

tab_pred, tab_perf, tab_data = st.tabs(
    ["🔮 Predict", "📊 Model Performance", "📈 Dataset Analytics"])

# ----------------------------------------------------------------- TAB 1: Predict
with tab_pred:
    st.subheader("Upload a soil image")
    up = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"])
    use_sample = st.checkbox("…or try a random test sample")

    img_bytes, caption = None, None
    if use_sample:
        model, classes = load_model()
        c = np.random.choice(classes)
        f = np.random.choice(glob.glob(os.path.join(DATA, "test", c, "*.jpg")))
        img_bytes = open(f, "rb").read(); caption = f"Sample (true label: {c})"
    elif up is not None:
        img_bytes = up.read(); caption = up.name

    if img_bytes:
        model, classes = load_model()
        col1, col2 = st.columns([1, 1])
        with col1:
            st.image(img_bytes, caption=caption, use_container_width=True)
        with col2:
            probs = model.predict(preprocess(img_bytes), verbose=0)[0]
            idx = int(np.argmax(probs))
            st.metric("Prediction", classes[idx].replace("_", " "),
                      f"{probs[idx]*100:.1f}% confidence")
            df = (pd.DataFrame({"class": [c.replace('_', ' ') for c in classes],
                                "probability": probs})
                  .set_index("class").sort_values("probability", ascending=False))
            st.bar_chart(df, horizontal=True)
    else:
        st.info("Upload an image or tick the sample box to see a prediction.")

# ----------------------------------------------------------------- TAB 2: Performance
with tab_perf:
    st.subheader("Evaluation on held-out test set (90 images)")
    acc, rep, cm, classes, mean_conf = evaluate_testset()

    m1, m2, m3 = st.columns(3)
    m1.metric("Test Accuracy", f"{acc*100:.1f}%")
    m2.metric("Macro F1-score", f"{rep['macro avg']['f1-score']:.3f}")
    m3.metric("Mean Confidence", f"{mean_conf*100:.1f}%")

    st.markdown("#### Per-class metrics")
    pc = pd.DataFrame({c: rep[c] for c in classes}).T[
        ["precision", "recall", "f1-score", "support"]]
    pc.index = [c.replace("_", " ") for c in pc.index]
    st.dataframe(pc.style.format({"precision": "{:.3f}", "recall": "{:.3f}",
                                  "f1-score": "{:.3f}", "support": "{:.0f}"}),
                 use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Confusion matrix")
        fig, ax = plt.subplots(figsize=(5, 4))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Greens",
                    xticklabels=[c.replace("_", " ") for c in classes],
                    yticklabels=[c.replace("_", " ") for c in classes], ax=ax)
        ax.set_xlabel("Predicted"); ax.set_ylabel("True")
        st.pyplot(fig)
    with c2:
        st.markdown("#### Training curves")
        curves = os.path.join(OUT, "training_curves.png")
        if os.path.exists(curves):
            st.image(curves, use_container_width=True)
        else:
            st.info("Run train_evaluate.py to generate training curves.")

# ----------------------------------------------------------------- TAB 3: Analytics
with tab_data:
    st.subheader("Dataset analytics")
    df = dataset_counts()
    total = int(df["count"].sum())
    a1, a2, a3 = st.columns(3)
    a1.metric("Total images", f"{total}")
    a2.metric("Classes", df["class"].nunique())
    a3.metric("Train / Test", f"{df[df.split=='train']['count'].sum()} / "
                              f"{df[df.split=='test']['count'].sum()}")

    st.markdown("#### Class distribution")
    pivot = df.pivot(index="class", columns="split", values="count").fillna(0)
    st.bar_chart(pivot)

    st.markdown("#### Sample images")
    classes = sorted(df["class"].unique())
    cols = st.columns(len(classes))
    for col, c in zip(cols, classes):
        files = glob.glob(os.path.join(DATA, "train", c, "*.jpg"))
        if files:
            col.image(np.random.choice(files), caption=c.replace("_", " "),
                      use_container_width=True)

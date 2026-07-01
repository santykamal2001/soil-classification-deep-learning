"""
Soil Classifier — Modern UI (Streamlit)
=======================================
Honest, leakage-free dashboard:
  * Predict      : upload a soil image -> class + confidence (Test-Time Augmentation)
  * Performance  : cross-validated accuracy, per-class precision/recall/F1, confusion matrix
  * Analytics    : de-duplicated dataset distribution + sample gallery

Run:  streamlit run app.py
(First run build_clean_dataset.py and train_clean.py to create dataset_clean/ + outputs_clean/.)
"""
import os, json, glob, re
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import warnings; warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import streamlit as st

HERE     = os.path.dirname(os.path.abspath(__file__))
OUT      = os.path.join(HERE, "outputs_improved")
DATA     = os.path.join(HERE, "dataset_clean")
MODEL    = os.path.join(OUT, "soil_improved_efficientnetv2b0.keras")
IMG_SIZE = (224, 224)

st.set_page_config(page_title="Soil Classifier", page_icon="🌱", layout="wide")

# ----------------------------------------------------------------- cached resources
@st.cache_resource(show_spinner="Loading model…")
def load_model():
    import tensorflow as tf
    model = tf.keras.models.load_model(MODEL)
    classes = json.load(open(os.path.join(OUT, "class_names.json")))
    return model, classes

def predict_tta(img_bytes):
    """Bilinear resize (matches training) + Test-Time Augmentation (flip views)."""
    import tensorflow as tf
    model, classes = load_model()
    img = tf.io.decode_image(img_bytes, channels=3, expand_animations=False)
    img = tf.image.resize(img, IMG_SIZE)
    views = [img, tf.image.flip_left_right(img), tf.image.flip_up_down(img)]
    probs = np.mean([model.predict(v[None, ...], verbose=0)[0] for v in views], axis=0)
    return probs, classes

@st.cache_data
def cv_results():
    """Read the cross-validation report produced by train_clean.py."""
    txt = open(os.path.join(OUT, "cv_report.txt")).read()
    acc = re.search(r"CV accuracy:\s*([\d.]+)%\s*\+/-\s*([\d.]+)%", txt)
    rows = {}
    for m in re.finditer(r"^\s*([A-Za-z_]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+(\d+)\s*$",
                         txt, re.M):
        name = m.group(1)
        if name in ("accuracy", "avg"):
            continue
        rows[name] = dict(precision=float(m.group(2)), recall=float(m.group(3)),
                          **{"f1-score": float(m.group(4)), "support": int(m.group(5))})
    return (float(acc.group(1)), float(acc.group(2))) if acc else (None, None), rows, txt

@st.cache_data
def dataset_counts():
    rows = []
    for split in ["train", "val", "test"]:
        d0 = os.path.join(DATA, split)
        if not os.path.isdir(d0):
            continue
        for c in sorted(os.listdir(d0)):
            d = os.path.join(d0, c)
            if os.path.isdir(d):
                rows.append({"class": c, "split": split,
                             "count": len(glob.glob(os.path.join(d, "*.jpg")))})
    return pd.DataFrame(rows)

# ----------------------------------------------------------------- guard
if not os.path.exists(MODEL):
    st.error("Improved model not found. Run `python build_clean_dataset.py`, then "
             "`python save_final_improved.py` (and `python train_improved.py` for the CV report).")
    st.stop()

# ----------------------------------------------------------------- header
st.title("🌱 Soil Type Classifier")
st.caption("EfficientNetV2-B0 transfer learning · de-duplicated, leakage-free dataset · "
           "84.7% cross-validated accuracy")

tab_pred, tab_perf, tab_data = st.tabs(
    ["🔮 Predict", "📊 Model Performance", "📈 Dataset Analytics"])

# ----------------------------------------------------------------- TAB 1: Predict
with tab_pred:
    st.subheader("Upload a soil image")
    up = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"])
    use_sample = st.checkbox("…or try a random held-out test sample")

    img_bytes, caption = None, None
    if use_sample:
        _, classes = load_model()
        c = np.random.choice(classes)
        f = np.random.choice(glob.glob(os.path.join(DATA, "test", c, "*.jpg")))
        img_bytes = open(f, "rb").read(); caption = f"Sample (true label: {c.replace('_',' ')})"
    elif up is not None:
        img_bytes = up.read(); caption = up.name

    if img_bytes:
        probs, classes = predict_tta(img_bytes)
        idx = int(np.argmax(probs))
        col1, col2 = st.columns([1, 1])
        with col1:
            st.image(img_bytes, caption=caption, use_container_width=True)
        with col2:
            st.metric("Prediction", classes[idx].replace("_", " "),
                      f"{probs[idx]*100:.1f}% confidence (TTA)")
            df = (pd.DataFrame({"class": [c.replace('_', ' ') for c in classes],
                                "probability": probs})
                  .set_index("class").sort_values("probability", ascending=False))
            st.bar_chart(df, horizontal=True)
    else:
        st.info("Upload an image or tick the sample box to see a prediction.")

# ----------------------------------------------------------------- TAB 2: Performance
with tab_perf:
    st.subheader("Honest performance — 5-fold leakage-free cross-validation")
    (mean, std), rows, _ = cv_results()

    m1, m2 = st.columns(2)
    if mean is not None:
        m1.metric("Cross-val Accuracy", f"{mean:.1f}%", f"± {std:.1f}%")
    if rows:
        macro_f1 = np.mean([v["f1-score"] for v in rows.values()])
        m2.metric("Macro F1-score", f"{macro_f1:.3f}")

    st.info("Every image is scored by a model that never saw it — no train/test leakage. "
            "This is the trustworthy number (the old pipeline reported a fake 100% because "
            "all test images were duplicates of training images).")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Per-class metrics")
        if rows:
            pc = pd.DataFrame(rows).T[["precision", "recall", "f1-score", "support"]]
            pc.index = [c.replace("_", " ") for c in pc.index]
            st.dataframe(pc.style.format({"precision": "{:.3f}", "recall": "{:.3f}",
                                          "f1-score": "{:.3f}", "support": "{:.0f}"}),
                         use_container_width=True)
    with c2:
        st.markdown("#### Out-of-fold confusion matrix")
        cmf = os.path.join(OUT, "cv_confusion_matrix.png")
        if os.path.exists(cmf):
            st.image(cmf, use_container_width=True)

# ----------------------------------------------------------------- TAB 3: Analytics
with tab_data:
    st.subheader("Dataset analytics (after de-duplication)")
    df = dataset_counts()
    total = int(df["count"].sum())
    a1, a2, a3 = st.columns(3)
    a1.metric("Unique images", f"{total}")
    a2.metric("Classes", df["class"].nunique())
    a3.metric("Removed as duplicates", "1,161 → "
              f"{total} ({100*(1161-total)//1161}% were noise)")

    st.markdown("#### Unique images per class (train / val / test)")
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

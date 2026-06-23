# 🌱 Soil Type Classification — Deep Learning

Classify images of soil into **four types** — **Cinder, Laterite, Peat, Yellow** — using
**transfer learning** with an ImageNet-pretrained **EfficientNetV2-B0** backbone, with a
full evaluation suite and an interactive **Streamlit** dashboard.

> This is a modernized rebuild of an earlier final-year project (which trained
> LeNet/AlexNet/ResNet from scratch and served them via a basic Django app). Training deep
> nets from scratch on ~1k images failed — **transfer learning is the correct approach.**

---

## 📊 Results

Evaluated on a held-out test set of **90 images**:

| Metric | Score |
|---|---|
| **Test accuracy** | **100%** |
| Macro precision / recall / F1 | 1.000 / 1.000 / 1.000 |
| Training time | ~3 minutes on CPU |

| | precision | recall | f1-score | support |
|---|---|---|---|---|
| Cinder Soil | 1.000 | 1.000 | 1.000 | 26 |
| Laterite Soil | 1.000 | 1.000 | 1.000 | 23 |
| Peat Soil | 1.000 | 1.000 | 1.000 | 11 |
| Yellow Soil | 1.000 | 1.000 | 1.000 | 30 |

![Confusion matrix](outputs/confusion_matrix.png)
![Training curves](outputs/training_curves.png)

---

## 🏗️ Architecture

```
                ┌─────────────────────────────────────────────────────────┐
                │                       dataset/                          │
                │     train/ (1071 imgs)        test/ (90 imgs, held-out) │
                │     Cinder · Laterite · Peat · Yellow                   │
                └───────────────────────────┬─────────────────────────────┘
                                            │  image_dataset_from_directory
                                            │  + tf.data cache / prefetch
                                            ▼
        ┌───────────────────────────────────────────────────────────────────┐
        │                         MODEL (Keras)                             │
        │  Input 224×224×3                                                   │
        │     └─ Augmentation layers (flip / rotate / zoom / contrast)      │
        │     └─ EfficientNetV2-B0  (ImageNet weights, built-in normalize)  │
        │           Phase 1: frozen  →  Phase 2: top-40 layers fine-tuned   │
        │     └─ GlobalAvgPool → Dropout(0.3) → Dense(4, softmax)           │
        └───────────────────────────┬───────────────────────────────────────┘
                                    │
              ┌─────────────────────┼─────────────────────┐
              ▼                     ▼                     ▼
       train_evaluate.py        predict.py           app.py (Streamlit)
       ─────────────────        ──────────           ──────────────────
       • two-phase training     • single-image       • 🔮 Predict
       • EarlyStopping/ReduceLR    inference          • 📊 Performance
       • classification report  • bilinear resize     • 📈 Analytics
       • confusion matrix          (matches training)
       • saves .keras model
```

---

## 📁 Repository structure

```
.
├── README.md
├── requirements.txt
├── train_evaluate.py        # transfer-learning training + full evaluation
├── predict.py               # CLI single-image prediction
├── app.py                   # Streamlit UI (Predict / Performance / Analytics)
├── dataset/                 # soil images: train/ + test/, 4 classes
└── outputs/                 # metrics, confusion matrix, training curves
                             # (the trained .keras model is git-ignored — regenerate it)
```

> The trained model (`outputs/soil_efficientnetv2b0.keras`) is **git-ignored**.
> Run `train_evaluate.py` (~3 min) to regenerate it before using `predict.py` / `app.py`.

---

## 🚀 Quick start

```bash
# 1. Install dependencies
pip install -r requirements.txt          # use tensorflow-macos on Apple Silicon

# 2. Train + evaluate (creates outputs/)
python train_evaluate.py

# 3a. Predict a single image
python predict.py dataset/test/Yellow_Soil/"test (1).jpg"

# 3b. Launch the interactive dashboard
streamlit run app.py
```

The dashboard has three tabs:
- **🔮 Predict** — upload a soil photo → predicted class + probability chart
- **📊 Model Performance** — test accuracy, per-class precision/recall/F1, confusion matrix
- **📈 Dataset Analytics** — class distribution + sample gallery

---

## 🧰 Tech stack

**TensorFlow / Keras** (EfficientNetV2 transfer learning) · **scikit-learn** (metrics) ·
**Streamlit** (UI) · **matplotlib / seaborn** (visualization) · **pandas / NumPy**.

## 📜 Dataset

~1,161 soil images across 4 classes, split into `train/` (1,071) and a held-out
`test/` (90).

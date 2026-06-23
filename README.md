# 🌱 Soil Type Classification — Deep Learning

Classify images of soil into **four types** — **Cinder, Laterite, Peat, Yellow** — using
**transfer learning** (EfficientNetV2-B0), with a **leakage-free, de-duplicated dataset**,
honest **cross-validated** evaluation, and an interactive **Streamlit** dashboard.

---

## ⚠️ Important: the dataset had to be cleaned first

A perceptual-hash audit ([`audit_dataset.py`](audit_dataset.py)) of the original 1,161
images revealed serious problems that made earlier accuracy numbers meaningless:

| Problem | Finding |
|---|---|
| **Train/test leakage** | **100% of test images were exact duplicates of training images** |
| **Massive redundancy** | Only **114 of 1,161 images are genuinely unique** (~28 per class) |
| Class imbalance | Peat had 360 train images but only 11 in test |
| Inconsistent sizes | 130–999 px wide |

A naïve model "scores 100%" simply by memorizing training images that reappear in the
test set. **That number is fake.** This project fixes it.

---

## 📊 Honest results (5-fold leakage-free cross-validation, 114 unique images)

| Metric | Score |
|---|---|
| **Cross-validated accuracy** | **69.2% ± 10.4%** |
| Macro precision / recall / F1 | 0.697 / 0.695 / 0.691 |

| class | precision | recall | f1-score | support |
|---|---|---|---|---|
| Cinder Soil | 0.686 | 0.800 | 0.738 | 30 |
| Laterite Soil | 0.613 | 0.704 | 0.655 | 27 |
| Peat Soil | 0.682 | 0.500 | 0.577 | 30 |
| Yellow Soil | 0.808 | 0.778 | 0.792 | 27 |

![Confusion matrix](outputs_clean/cv_confusion_matrix.png)

> Every image is scored by a model that **never saw it** during training, so this number is
> trustworthy. It is lower than the old "100%" because it is *real*. The hardest class is
> **Peat** (often confused with others). **The main bottleneck is data: only ~114 unique
> images.** Collecting more genuinely distinct photos per class is the single biggest lever
> for higher accuracy.

---

## 🏗️ Pipeline

```
  dataset/ (1,161 raw imgs, heavy duplication, 100% train/test leakage)
        │
        ▼  audit_dataset.py          → quantifies corruption / duplicates / leakage
        ▼  build_clean_dataset.py    → dHash clustering → keep 1 image per unique scene,
        │                              group-aware split (no scene spans train & test)
        ▼
  dataset_clean/ (114 unique imgs, train/val/test, leakage-free)
        │
        ▼  train_clean.py
        ├── EfficientNetV2-B0 (ImageNet) + strong augmentation + fine-tuning
        ├── 5-fold stratified cross-validation → honest accuracy + out-of-fold report
        └── final model saved for inference
        │
        ├──► predict.py   single image + Test-Time Augmentation
        └──► app.py       Streamlit dashboard (Predict / Performance / Analytics)
```

---

## 📁 Repository structure

```
.
├── README.md
├── requirements.txt
├── audit_dataset.py          # dataset noise / duplicate / leakage audit
├── build_clean_dataset.py    # de-duplicate + build leakage-free split
├── train_clean.py            # ⭐ honest cross-validated training (recommended)
├── train_evaluate.py         # original single-split transfer-learning script
├── predict.py                # single-image prediction with Test-Time Augmentation
├── app.py                    # Streamlit UI (Predict / Performance / Analytics)
├── dataset/                  # raw images (kept for the audit / reproducibility)
└── outputs_clean/            # cross-val report + confusion matrix
                              # (trained .keras model is git-ignored — regenerate it)
```

> Trained weights and `dataset_clean/` are **git-ignored** (derived artifacts). Regenerate
> them with the commands below (~5 min total).

---

## 🚀 Quick start

```bash
pip install -r requirements.txt          # tensorflow-macos on Apple Silicon

python audit_dataset.py                  # (optional) see the leakage/noise report
python build_clean_dataset.py            # -> dataset_clean/  (de-duplicated, leakage-free)
python train_clean.py                    # -> cross-val results + final model in outputs_clean/

python predict.py dataset_clean/test/Yellow_Soil/Yellow_Soil_000.jpg   # single prediction (TTA)
streamlit run app.py                     # interactive dashboard
```

The dashboard has three tabs:
- **🔮 Predict** — upload a soil photo → class + confidence (Test-Time Augmentation)
- **📊 Model Performance** — cross-validated accuracy, per-class P/R/F1, confusion matrix
- **📈 Dataset Analytics** — de-duplicated class distribution + sample gallery

---

## 🧰 Tech stack

**TensorFlow / Keras** (EfficientNetV2 transfer learning) · **scikit-learn**
(StratifiedKFold, metrics) · **Pillow + NumPy** (perceptual-hash de-duplication) ·
**Streamlit** (UI) · **matplotlib / seaborn**.

## 🔭 How to push accuracy higher (honestly)

1. **More unique data** — the dataset has only ~114 distinct images; this caps accuracy.
2. Higher-resolution backbone (EfficientNetV2-S) once more data exists.
3. Per-class hard-example review (Peat is the weakest class).
4. Test-Time Augmentation (already used in `predict.py`) and model ensembling.

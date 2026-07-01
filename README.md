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

## 📊 Honest results (5-fold leakage-free cross-validation)

| Pipeline | Cross-validated accuracy |
|---|---|
| `train_clean.py` (1 image/scene, strong aug) | 69.2% ± 10.4% |
| **`train_improved.py` (all images, color-preserving aug, deeper fine-tune, TTA)** | **84.7% ± 4.0%** |

Best model — per-class metrics (out-of-fold over all 1,161 images):

| class | precision | recall | f1-score | support |
|---|---|---|---|---|
| Cinder Soil | 0.712 | 0.932 | 0.807 | 265 |
| Laterite Soil | 0.870 | 0.840 | 0.855 | 263 |
| Peat Soil | 0.907 | 0.709 | 0.796 | 371 |
| Yellow Soil | 0.937 | 0.966 | 0.951 | 262 |

![Confusion matrix](outputs_improved/cv_confusion_matrix.png)

> Every image is scored by a model that **never saw it** during training (group-aware
> cluster split), so this number is trustworthy — unlike the old fake "100%". **Yellow** is
> essentially solved (F1 0.95); **Peat** (recall 0.71, confused with the visually similar
> dark Cinder) is the main remaining error. Next levers: fold ensembling, EfficientNetV2-S,
> higher input resolution, and more Peat-vs-Cinder examples.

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
        ▼  train_improved.py   ⭐ best pipeline (84.7%)
        ├── ALL images, split by CLUSTER (StratifiedGroupKFold) → leakage-free, ~10x data
        ├── EfficientNetV2-B0 + colour-preserving augmentation + deep fine-tune + class weights
        ├── 5-fold cross-validation with Test-Time Augmentation → honest out-of-fold report
        │
        ▼  train_clean.py       baseline (69.2%, 1 image/scene)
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
├── train_improved.py         # ⭐ best pipeline: cluster-split CV, 84.7% (recommended)
├── save_final_improved.py    # trains ONE deployable model with the 84.7% recipe
├── train_clean.py            # baseline: 1 image/scene, 69.2%
├── train_v2.py               # experiment: crop ingestion + error dump (81.9%, kept for reference)
├── train_evaluate.py         # original single-split transfer-learning script
├── make_montages.py          # per-class image grids used for visual error analysis
├── predict.py                # single-image prediction with Test-Time Augmentation
├── app.py                    # Streamlit UI (Predict / Performance / Analytics)
├── dataset/                  # raw images (kept for the audit / reproducibility)
├── outputs_improved/         # ⭐ best cross-val report + confusion matrix
└── outputs_clean/            # baseline cross-val report + confusion matrix
                              # (trained .keras models are git-ignored — regenerate them)
```

> Trained weights and `dataset_clean/` are **git-ignored** (derived artifacts). Regenerate
> them with the commands below (~5 min total).

---

## 🚀 Quick start

```bash
pip install -r requirements.txt          # tensorflow-macos on Apple Silicon

python audit_dataset.py                  # (optional) see the leakage/noise report
python build_clean_dataset.py            # -> dataset_clean/  (de-duplicated, leakage-free)

python train_improved.py                 # ⭐ best pipeline -> 84.7% CV report, outputs_improved/
python save_final_improved.py            # trains the deployable model the dashboard/predict use
# python train_clean.py                  #   baseline -> 69.2% CV, outputs_clean/

python predict.py dataset/test/Yellow_Soil/"test (1).jpg"   # single prediction (TTA)
streamlit run app.py                     # interactive dashboard (shows 84.7% + predictions)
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

## 🔭 How to push accuracy past 84.7% (honestly)

1. **Fold ensembling** — average the 5 cross-validation models (~+2–4%, basically free).
2. **EfficientNetV2-S** backbone + **higher input resolution** (260–300px) for the dark
   Cinder/Peat texture separation.
3. **More Peat-vs-Cinder examples** — Peat (recall 0.71) is the only weak class left.
4. The dataset has only ~114 genuinely unique scenes; more distinct photos is the ceiling-lifter.

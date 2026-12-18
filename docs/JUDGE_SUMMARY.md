# One-Page Summary for Judges: Diabetic Retinopathy Screening Prototype

> **Disclaimer:** Screening aid only, not a diagnosis. People with diabetes need regular eye exams whatever this result says.

---

## 1. Problem & Goal
Diabetic retinopathy (DR) is a leading cause of preventable blindness, yet many patients lack timely access to retinal specialists. This student prototype screens colour retinal **fundus camera** photos to flag likely **referable DR** (APTOS grades **2–4**) versus **no referable signs** (grades **0–1**) so higher-risk cases can be prioritized for an eye doctor.

---

## 2. How the Pipeline Works
1. **Data Hygiene & Leakage Prevention (`data_check.py`)**
   - Audits all 3,662 APTOS 2019 images (`0` missing, `0` corrupt; raw grades `0`: 1,805, `1`: 370, `2`: 999, `3`: 193, `4`: 295).
   - Clusters exact (SHA-256) and verified near-duplicate images (`256-bit dHash <= 12` and `32×32` correlation `>= 0.990`) so duplicate groups stay in the same split (`70% / 15% / 15%`, stratified by binary label). Conflicting binary-label clusters (`8` clusters, `190` images) are dropped, leaving `3,472` clean images (`2,459` train / `511` val / `502` test).
2. **Preprocessing & Two-Phase Transfer Learning (`preprocess.py`, `dataset.py`, `train.py`)**
   - Crops black outer borders, square-pads, and resizes once (`224×224`) into cache.
   - Trains **pretrained EfficientNet-B0** using class-weighted `BCEWithLogitsLoss` (`pos_weight`) and mild lesion-preserving augmentations: head warmup first, then full fine-tuning with early stopping.
3. **Sensitivity-First Triage (`evaluate.py`)**
   - Tunes the referral threshold on validation data favouring sensitivity (`>= 0.90`), plus a lower bound creating an **`"Unsure"`** middle zone alongside **`"Refer to eye doctor"`** and **`"No referable signs detected"`**.
4. **Mobile-Friendly App & Explainability (`app.py`, `gradcam.py`)**
   - Rejects dark, blurry, or non-retina uploads before running inference.
   - Shows the decision, model score, **Grad-CAM** attention overlay, and optional clinical report; processes uploads strictly in RAM with zero disk storage.

---

## 3. Measured Kaggle Results (Test 2 Run)
Measured from `artifacts/eval_metrics.json` and `artifacts/data_report.json` (`n = 3,472` clean images: `2,459` train / `511` val / `502` test):

| Metric | Validation (`n = 511`) | Held-Out Test (`n = 502`) |
| --- | --- | --- |
| Selected Threshold (`threshold_refer` / `threshold_low`) | `0.7783` / `0.5942` | `0.7783` / `0.5942` |
| Sensitivity (Recall, grades 2–4) | **0.9018** (`202 / 224`) | **0.8507** (`188 / 221`) |
| Specificity (grades 0–1) | **0.9617** (`276 / 287`) | **0.9288** (`261 / 281`) |
| Precision | **0.9484** | **0.9038** |
| ROC-AUC | **0.9852** | **0.9722** |
| Confusion Matrix `[[TN, FP], [FN, TP]]` | `[[276, 11], [22, 202]]` | `[[261, 20], [33, 188]]` |
| 3-Way Test Triage (`Refer` / `Unsure` / `No refer`) | — | `208` / `27` / `267` |

### Experimental Lesion Segmentation (IDRiD, Optional Module)
Measured from `artifacts/idrid_eval_metrics.json` (`43` train / `11` val split by image; `27` untouched official test images; ResNet34 U-Net on `512×512` patches):

| Lesion Class (Untouched Official Test, `n = 27`) | Val Threshold (`pixel` / `area`) | Test Dice (`mean image`) | Test PR-AUC |
| --- | --- | --- | --- |
| **Haemorrhages** | `0.20` / `0.001397` | **0.6121** (`0.5220`) | **0.5488** |
| **Hard Exudates** | `0.20` / `0.000276` | **0.7883** (`0.7003`) | **0.8146** |

---

## 4. Key Limitations
- **Single-dataset training:** Built on **APTOS 2019** only; performance may drop across other cameras, lighting, or patient demographics.
- **Not clinically validated:** Student prototype only, not an approved medical device or diagnosis.
- **Requires a retinal fundus camera:** **Ordinary smartphone photos of the eye will not work.**
- **Heuristic quality gates:** Dark/blur/non-retina checks catch common bad inputs, not every possible out-of-distribution upload.

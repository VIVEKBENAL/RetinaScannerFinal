---
title: Retina Screening Aid
emoji: "👁️"
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# Diabetic Retinopathy Screening Aid (Student Prototype)

A mobile-friendly, multilingual student prototype that screens retinal **fundus camera** photos for signs of referable diabetic retinopathy (**grades 2–4 = Refer** vs **grades 0–1 = No referral**) using pretrained **EfficientNet-B0**, sensitivity-first thresholding, pre-screening quality filters, **Grad-CAM** explanations, a rule-based clinical report with multilingual PDF export, an optional experimental **IDRiD** lesion overlay (**ResNet34 U-Net**), and optional **Google Gemini** medical-report pre-fill.

> **Screening aid only, not a diagnosis. People with diabetes need regular eye exams whatever this result says.**

---

## Project Structure

```text
├── app.py                        # Minimalist, editorial multilingual Streamlit UI (in-memory)
├── Dockerfile                    # Docker deployment config for Hugging Face Spaces (port 7860)
├── requirements.txt              # Python dependencies
├── .streamlit/config.toml        # Editorial light theme (Manrope, #FFFFFF / #1A1A1A, sharp corners)
├── artifacts/                    # Pre-trained checkpoints & evaluation metrics
│   ├── best_model.pt             # EfficientNet-B0 APTOS classifier + thresholds (Git LFS)
│   ├── eval_metrics.json         # Held-out APTOS test metrics
│   ├── lesion_unet.pt            # Experimental ResNet34 U-Net IDRiD lesion model (Git LFS)
│   └── idrid_eval_metrics.json   # Held-out IDRiD segmentation metrics
├── locales/                      # Local JSON translations (en, hi, kn, ta, te, ml, mr, bn)
├── assets/fonts/                 # Embedded Google Noto Sans TTF fonts for PDF export
├── notebooks/
│   ├── train_kaggle.ipynb        # Kaggle Notebook for APTOS 2019 EfficientNet-B0 training
│   └── train_idrid_kaggle.ipynb  # Kaggle Notebook for IDRiD lesion segmentation
├── docs/
│   └── JUDGE_SUMMARY.md          # One-page summary & limitations for judges
├── src/
│   ├── config.py                 # Paths, image size, normalization, disclaimer text
│   ├── preprocess.py             # Black-border crop, square pad, quality & non-retina gates
│   ├── data_check.py             # Corrupt/duplicate checks, conflict policy, 70/15/15 split
│   ├── dataset.py                # Resize-once image cache, mild augmentations, class weights
│   ├── model.py                  # EfficientNet-B0 binary classifier & checkpoint helpers
│   ├── train.py                  # Head warmup -> fine-tuning with early stopping
│   ├── evaluate.py               # Validation threshold tuning (favouring sensitivity) & test eval
│   ├── gradcam.py                # Grad-CAM overlay generator
│   ├── inference.py              # In-memory quality gate + model + Grad-CAM pipeline
│   ├── i18n.py                   # Offline 8-language loader with English fallback
│   ├── clinical_report.py        # Rule-based medical report & HarfBuzz Noto PDF exporter
│   ├── report_extract.py         # Optional consent-gated Gemini structured report extractor
│   ├── lesion_data.py            # IDRiD segmentation dataset loader & patch sampler
│   ├── lesion_model.py           # Pretrained ResNet34 U-Net & sliding-window inference
│   └── lesion_train.py           # Dice + Focal loss, PR-AUC/Dice metrics, threshold reporter
└── tests/                        # Automated unit & integration tests
```

---

## Running Locally & Running Tests

Create and activate a virtual environment, then install dependencies:

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
pip install -r requirements.txt
```

To enable the optional **Fill from medical reports** feature locally, create `.streamlit/secrets.toml` (never commit this file):

```toml
GEMINI_API_KEY = "your-google-ai-studio-api-key"
GEMINI_MODEL = "gemini-3.5-flash"
```

Launch the app:

```bash
streamlit run app.py
```

Run the full test suite:

```bash
pytest -v
```

---

## App Guarantees, Privacy & Limitations

- **Privacy:** Uploaded retinal fundus images and manually entered clinical details are processed strictly in memory and are **never saved or logged** by this app. If you choose to use the optional **Fill from medical reports** feature, selected report files (PDF, PNG, JPG) are sent strictly in memory to **Google's Gemini API** only after you tick the explicit consent checkbox and click **Read reports**; this app never writes uploaded reports or extracted values to disk or logs.
- **Quality rejection:** Rejects corrupt, low-resolution, too-dark, blurry, or non-retina uploads before model inference.
- **Urgent red-flag override:** Sudden vision loss, new floaters, flashes, or a curtain/shadow over vision always triggers an urgent same-day eye care recommendation regardless of the AI score.
- **Limitations:** Trained on APTOS 2019 (referral) and IDRiD (experimental lesions only), **not clinically validated**, and requires a **retinal fundus camera** photo—ordinary phone photos of the eye will not work.

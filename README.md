# 🧠 Human Behaviour Analysis — Unified ML Dashboard

Three separate, lightweight machine-learning pipelines for classifying **cognitive workload**, **human activity**, and **expressed emotion in text**, using public datasets and a transparent, repeatable evaluation procedure that runs on a standard laptop.

> **Scope:** Only public datasets are used, no new data is collected, the data streams are not fused, and no accuracy target is set in advance.

---

## 🎯 Objectives & Consistent Evaluation

| Pipeline | Task & Dataset | Features & Models | Split (Leakage-Free) | Metrics & Matrix |
|---|---|---|---|---|
| **1. Cognitive Workload** | [STEW EEG](https://ieee-dataport.org/open-access/stew-simultaneous-task-eeg-workload-dataset) — Rest vs. Multitasking *(workload-related proxy, not a complete measure of cognition)* | 70 `log1p(Welch PSD)` features (14 ch × 5 bands, 4s windows) · **Logistic Regression** & **SVM** | 38 train / 10 held-out test subjects (**0 overlap**) · 5-fold `GroupKFold` CV | Accuracy, Macro F1, **2×2 CM** |
| **2. Human Activity** | [UCI HAR](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones) — 6 smartphone activities | 561 prepared sensor features · **Logistic Regression** & **SVM** | 21 train / 9 held-out test subjects (**0 overlap**) · 5-fold `GroupKFold` CV | Accuracy, Macro F1, **6×6 CM** |
| **3. Text Emotion** | [GoEmotions](https://github.com/google-research/google-research/tree/master/goemotions/data) — single-label 28-class subset *(emotion expressed in text, not necessarily felt)* | TF-IDF · **Logistic Regression**, **Multinomial NB** (+ Majority Baseline) | Official `train`/`dev`/`test` TSV splits (deduplicated & leak-checked) | Accuracy, Macro F1, **28×28 CM** |

- **Within-task comparisons only:** Classifiers are compared strictly within their own task — never across tasks.
- **Repeatability:** Fixed random seed (`42`) across training and split scripts.
- **Optional semantic live predictor (Emotion tab):** Live text prediction also supports the pretrained local CPU transformer `SamLowe/roberta-base-go_emotions` for stronger contextual/synonym handling alongside both TF-IDF baseline models.

---

## 🏗️ Project Structure

```
Human-Behaviour-Analysis/
├── server.py                       # Unified HTTP + live Emotion API server (port 8080)
├── dashboard.html                  # Single dashboard: Overview, Cognitive, Activity & Emotion
├── requirements.txt                # Core dependencies (+ optional RoBERTa semantic extras)
├── train_cognitive.py              # Pipeline 1: leakage-free STEW training & evaluation
├── cognitive_models.joblib         # Pipeline 1: saved LR & SVM pipelines (0 overlap split)
├── stew_logistic_regression.joblib # Original pre-trained STEW artifact (preserved untouched)
├── run_inference.py                # Legacy STEW batch inference script for the original .joblib
├── results.json                    # Pipeline 1: metrics, 2×2 CMs & held-out test timelines
├── activity/                       # Pipeline 2: Human Activity Recognition (UCI HAR)
│   ├── load_data.py                # Loads & validates split files (shapes, NaNs, 0 overlap)
│   ├── train.py                    # Tunes LR & SVM via 5-fold GroupKFold CV
│   ├── evaluate.py                 # Evaluates both on 9 test subjects → activity/results.json
│   ├── test_pipeline.py            # Automated tests (shape, leakage, reload, bad input)
│   ├── har_model.joblib            # Saved StandardScaler + tuned LR & SVM models
│   ├── results.json                # Precomputed metrics, 6×6 CMs & subject timelines
│   └── sample_input.txt            # 6 test rows (1 per activity) for live dashboard replay
├── text-emotions/                  # Pipeline 3: Text Emotion Classification (GoEmotions)
│   ├── text_emotion_pipeline.py    # Training, audit, dedup & evaluation pipeline
│   ├── run_all_pipelines.py        # Legacy Cognitive + Emotion bundler/server (with compat shim)
│   ├── run_inference.py            # Copy of STEW inference script
│   ├── dashboard.html              # Standalone Overview + Cognitive + Emotion dashboard
│   ├── emotion_logreg.joblib       # Trained TF-IDF + Logistic Regression model
│   ├── emotion_nb.joblib           # Trained TF-IDF + Multinomial Naive Bayes model
│   ├── emotion_results.json        # Precomputed metrics, audit, 28×28 CMs & sample predictions
│   ├── combined_dashboard.json     # Bundled Cognitive + Emotion JSON
│   └── README.md                   # Pipeline-specific notes
├── STEW_Dataset/                   # Raw STEW data (gitignored)
├── UCI HAR Dataset/                # Raw UCI HAR data (gitignored)
└── GoEmotions_Dataset/             # Raw GoEmotions TSVs (gitignored)
```

---

## 🚀 Quick Start (One Command, One Link)

### 1. Install dependencies
```bash
git clone https://github.com/Pravitta/Human-Behaviour-Analysis.git
cd Human-Behaviour-Analysis
pip install -r requirements.txt
```

**Optional (for the live RoBERTa-GoEmotions semantic predictor in the Emotion tab):**
```bash
pip install torch transformers
```
On first use, `SamLowe/roberta-base-go_emotions` (~500 MB) downloads once from Hugging Face and caches locally, then runs on CPU (~55–85 ms per prediction).

### 2. Start the unified server
```bash
python server.py
```
*(Optional custom port: `python server.py --port 8080`)*

### 3. Open the dashboard
👉 **`http://localhost:8080/dashboard.html`**

All precomputed results (`results.json`, `activity/results.json`, `text-emotions/emotion_results.json`) and trained `.joblib` artifacts are already included, so you **do not** need the raw datasets just to explore the dashboard or run live predictions.

---

## 📊 Verified Results (Within-Task Only)

### Pipeline 1: Cognitive Workload (STEW EEG — 38 train / 10 test subjects, 0 overlap)
- **Windowing & Features:** 4s non-overlapping windows (512 samples @ 128 Hz), 14 Emotiv EPOC channels (`AF3, F7, F3, FC5, T7, P7, O1, O2, P8, T8, FC6, F4, F8, AF4`), 5 canonical bands ($\delta$ 1–4, $\theta$ 4–8, $\alpha$ 8–13, $\beta$ 13–30, $\gamma$ 30–45 Hz) → 70 `log1p(Welch PSD)` features.
- **Test set:** 740 unseen windows (`Rest` vs. `Multitasking`).

| Classifier | Best Params | 5-Fold CV Macro F1 | Test Accuracy | Test Macro F1 | Confusion Matrix (`[[TN, FP], [FN, TP]]`) |
|---|---|---:|---:|---:|---|
| **Logistic Regression** | `C=0.01` | 76.78% | 82.43% | 82.39% | `[[287, 83], [47, 323]]` |
| **SVM (CV Winner)** | `linear, C=0.01` | 76.81% | **83.24%** | **83.21%** | `[[291, 79], [45, 325]]` |

### Pipeline 2: Human Activity Recognition (UCI HAR — 21 train / 9 test subjects, 0 overlap)
- **Activities (6):** `WALKING`, `WALKING_UPSTAIRS`, `WALKING_DOWNSTAIRS`, `SITTING`, `STANDING`, `LAYING`.

| Classifier | Test Accuracy | Test Macro F1 | Confusion Matrix |
|---|---:|---:|---|
| **Logistic Regression** | 94.98% | 95.01% | 6×6 (in dashboard) |
| **SVM** | **96.17%** | **96.15%** | 6×6 (in dashboard) |

### Pipeline 3: Text Emotion Classification (GoEmotions — 28 single-label classes)
- **Dataset audit:** Official simplified TSV splits (`train`/`dev`/`test`), multi-label rows excluded (`36,308` / `4,548` / `4,590` single-label kept), deduplicated & leak-checked (`192` train dups, `44` dev, `45` test leaks removed → **4,545** test samples evaluated).

| Classifier | Test Accuracy | Test Macro F1 | Confusion Matrix |
|---|---:|---:|---|
| Majority Baseline | 35.07% | 0.0185 | 28×28 |
| **Logistic Regression** | 42.09% | **0.4005** | 28×28 (in dashboard) |
| **Multinomial Naive Bayes** | **42.29%** | 0.1043 | 28×28 (in dashboard) |

> **TF-IDF vs. Live Semantic Transformer:** Bag-of-words TF-IDF models only match exact vocabulary tokens (20k cap), so unseen synonyms like *"thrilled"* can produce flat, low-confidence predictions. For live demos, the Emotion tab defaults to the pretrained **`SamLowe/roberta-base-go_emotions`** multi-label transformer (kept separate from the TF-IDF benchmark table), while letting you switch live between RoBERTa and both TF-IDF baselines. No model is flawless — sarcasm, irony, and subtle context can still be misread.

---

## 🖥️ Dashboard Guide (`dashboard.html`)

- **📊 Overview** — Summary cards for all 3 independent pipelines, evaluation protocol, leakage status, and one-click tab navigation (no cross-task comparison).
- **🧠 Cognitive** — Switch between **Logistic Regression** and **SVM**, view Accuracy, Macro F1, 2×2 confusion matrix, per-class metrics, held-out test subject timelines, EEG band power, prediction split donut, and optional browser-side FFT heuristic preview for uploaded `.txt` files.
- **⚡ Activity** — Switch between **Logistic Regression** and **SVM**, view Accuracy, Macro F1, 6×6 confusion matrix, subject timelines, and replay/upload 561-feature rows (`activity/sample_input.txt`).
- **💛 Emotion** — Switch between **Logistic Regression**, **Multinomial NB**, and **Majority Baseline**, view Accuracy, Macro F1, 28×28 confusion matrix heatmap, per-class Test F1 bar chart, top confused pairs, sample test predictions, dataset audit, and **Live Text Prediction** (Top 5 expressed emotions with probability bars).

### API Endpoints (`server.py`)
- `GET  /api/health` — Server status, loaded `.joblib` model presence, and semantic model ID.
- `POST /api/predict-emotion` — JSON body `{"text": "...", "model": "roberta_go_emotions" | "logistic_regression" | "multinomial_nb"}` → returns `prediction`, `confidence`, `mode`, `top3`, and `top5`.

---

## 🔄 Retraining Pipelines Locally (Optional)

Raw datasets are excluded from git via `.gitignore`. To retrain any pipeline:

### Pipeline 1: STEW EEG
Place the extracted `STEW Dataset/` folder in the repo root (or `STEW_Dataset/STEW Dataset/`), then run:
```bash
python train_cognitive.py
```

### Pipeline 2: UCI HAR
Place the extracted `UCI HAR Dataset/` folder in the repo root, then run:
```bash
python activity/load_data.py
python activity/train.py
python activity/evaluate.py
python activity/test_pipeline.py
```

### Pipeline 3: GoEmotions Text Emotion
Download `train.tsv`, `dev.tsv`, and `test.tsv` (plus optional `emotions.txt`) from [`google-research/google-research/tree/master/goemotions/data`](https://github.com/google-research/google-research/tree/master/goemotions/data) into `text-emotions/GoEmotions_Dataset/`, then run:
```bash
cd text-emotions
python text_emotion_pipeline.py             # all 28 single-label classes
python text_emotion_pipeline.py --top-k 8   # optional smaller 8-class subset
```
*(Or supply a CSV with `python text_emotion_pipeline.py --csv path/to/goemotions.csv --min-support 50`.)*

---

## ⚙️ Compatibility Notes
- Both `server.py` and `text-emotions/run_all_pipelines.py` include a compatibility shim for `LogisticRegression` artifacts serialized in scikit-learn `>= 1.8` running under scikit-learn `1.5–1.7` (`multi_class="deprecated"`).
- `server.py` sets `USE_TF=0` / `TRANSFORMERS_NO_TF=1` so `transformers` runs cleanly on PyTorch CPU without colliding with Keras 3.

---

## 📜 License
Distributed under the MIT License. See `LICENSE` for more information.

# 🧠 Human Behaviour Analysis — EEG Cognitive Workload Dashboard

An end-to-end Machine Learning and Visual Analytics platform designed to evaluate **cognitive workload levels** from multi-channel EEG recordings using the benchmark **STEW (Simultaneous Task EEG Workload) Dataset**.

---

## 📌 Project Overview

This project provides a complete machine learning pipeline and a sleek, interactive frontend dashboard (Navy Blue Theme) tailored for cognitive workload assessment. It processes 14-channel electroencephalogram (EEG) signals, extracts frequency-domain band power representations, and performs classification to discriminate between **Rest (Low Workload)** and **Multitasking (High Cognitive Workload)** mental states.

---

## 🏗️ Architecture & Features

```
Human-Behaviour-Analysis/
├── dashboard.html                  # Interactive frontend dashboard (Cognitive + Activity tabs)
├── run_inference.py                # Pipeline 1: STEW EEG batch feature extraction & inference
├── stew_logistic_regression.joblib # Pipeline 1: Trained Logistic Regression pipeline
├── results.json                    # Pipeline 1: Precomputed EEG results (48 subjects, 96 conditions)
├── activity/                       # Pipeline 2: Human Activity Recognition (UCI HAR)
│   ├── load_data.py                # Loads & validates 6 split files (shapes, NaNs, 0 overlap)
│   ├── train.py                    # Tunes LR & SVM via 5-fold GroupKFold CV, saves har_model.joblib
│   ├── evaluate.py                 # Evaluates both on 9 test subjects, writes activity/results.json
│   ├── test_pipeline.py            # Automated tests T1-T4 (shape, leakage, reload, bad input)
│   ├── har_model.joblib            # Saved StandardScaler + tuned models (CV winner + both)
│   ├── results.json                # Precomputed metrics, confusion matrices & subject timelines
│   └── sample_input.txt            # 6 test rows (1 per activity) for live dashboard replay
├── README.md                       # Documentation
├── STEW_Dataset/                   # Raw EEG text data (ignored from git)
└── UCI HAR Dataset/                # Raw UCI HAR dataset (ignored from git)
```

### Key Highlights
- **ML Pipeline**: StandardScaler normalization + Logistic Regression (`lbfgs`, C=1.0) saved via `joblib`.
- **Signal Processing**: Non-overlapping 4.0-second sliding windows (512 samples at 128 Hz) converted to power spectral density via Welch PSD.
- **70 EEG Features**: 5 frequency bands ($\delta, \theta, \alpha, \beta, \gamma$) $\times$ 14 electrode channels (Emotiv EPOC layout).
- **Interactive UI**:
  - Live EEG file upload (`.txt`) with client-side Cooley-Tukey FFT inference.
  - Multi-subject browser filtering by condition (`Rest` vs `Multitasking`).
  - Dynamic KPI cards displaying Prediction, Confidence, Model Accuracy, and Self-Rated Ratings (SIMKAP task difficulty & fatigue).
  - Window-by-window P(Multitasking) probability timeline with 50% threshold line.
  - EEG band power bar distributions and window-level prediction donuts.

---

## 🔬 Dataset & Preprocessing Details

- **Dataset**: [STEW (Simultaneous Task EEG Workload) Dataset](https://ieee-dataport.org/open-access/stew-simultaneous-task-eeg-workload-dataset)
- **Subjects**: 48 participants recorded across two conditions:
  - `_lo`: Baseline Rest condition (Class `0`)
  - `_hi`: Multitasking SIMKAP test condition (Class `1`)
- **Sampling Frequency**: $128\text{ Hz}$
- **Channels (14)**: AF3, F7, F3, FC5, T7, P7, O1, O2, P8, T8, FC6, F4, F8, AF4
- **Frequency Bands**:
  - **Delta ($\delta$)**: 1 – 4 Hz
  - **Theta ($\theta$)**: 4 – 8 Hz
  - **Alpha ($\alpha$)**: 8 – 13 Hz
  - **Beta ($\beta$)**: 13 – 30 Hz
  - **Gamma ($\gamma$)**: 30 – 45 Hz

---

## 🚀 Quick Start Guide

### 1. Prerequisites & Environment Setup
Clone the repository and install required Python packages:

```bash
git clone https://github.com/Pravitta/Human-Behaviour-Analysis.git
cd Human-Behaviour-Analysis
pip install scikit-learn numpy scipy joblib
```

### 2. Run Offline Feature Extraction & Model Inference
To re-run inference across the entire STEW dataset and regenerate `results.json`:

```bash
python run_inference.py
```

### 3. Launch the Dashboard
Serve the workspace over a local HTTP server (required to avoid browser CORS restrictions when fetching `results.json`):

```bash
python -m http.server 8080
```

Navigate to:
```
http://localhost:8080/dashboard.html
```

---

## 🖥️ Using the Dashboard

1. **Dataset Browser**: Select any subject (S01 to S48) on the left sidebar to inspect ground truth, model classification, confidence, and self-reported difficulty scores.
2. **Filter Conditions**: Toggle between `All`, `🔴 Multitasking`, and `🟢 Rest` to quickly view condition-specific results.
3. **Live File Upload**: 
   - Click **Select EEG file** under *Cognitive Workload Analysis*.
   - Upload any raw 14-channel `.txt` recording.
   - Hit **Analyze Workload** to compute frequency band power and display real-time predictions and confidence scores.

---

## 📈 Model Performance Note

Inter-subject EEG variability is a well-documented phenomenon in cognitive state estimation. While the generalized model achieves up to **100% accuracy** on specific participants (e.g., `sub23_hi`, `sub38_hi`, `sub40_lo`), domain adaptation and subject-specific calibration curves yield the strongest classification boundaries.

---

## 🏃 Pipeline 2: Human Activity Recognition (UCI HAR)

- **Dataset**: [UCI Human Activity Recognition Using Smartphones](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones)
- **Split (Leakage-Free)**: Official subject-independent split — **21 training subjects** and **9 held-out test subjects** (0 participant overlap verified in code).
- **Features**: 561 smartphone accelerometer & gyroscope time/frequency features.
- **Activities (6)**: `WALKING`, `WALKING_UPSTAIRS`, `WALKING_DOWNSTAIRS`, `SITTING`, `STANDING`, `LAYING`.
- **Lightweight Classifiers** (tuned via 5-fold `GroupKFold` grouped by person, scored by macro F1):
  1. `StandardScaler + LogisticRegression` (`C ∈ {0.01, 0.1, 1, 10}`)
  2. `StandardScaler + SVC` (`kernel ∈ {linear, rbf}`, `C ∈ {0.1, 1, 10, 100}`, `gamma ∈ {scale, 0.001}`)
- **Evaluation**: Accuracy, Macro F1-score, per-activity Recall, 6×6 confusion matrix, inference latency, and model size. Scores are **not** compared across tasks.

### Run Pipeline 2
Place the extracted `UCI HAR Dataset/` folder in the repository root, then run in order:

```bash
python activity/load_data.py
python activity/train.py
python activity/evaluate.py
python activity/test_pipeline.py
```

Open `http://localhost:8080/dashboard.html` and click the **⚡ Activity** tab to inspect CV & test metrics, confusion matrices, per-activity recall/F1 scores, subject-level timelines, and replay test-set rows using `activity/sample_input.txt`.

---

## 📜 License
Distributed under the MIT License. See `LICENSE` for more information.

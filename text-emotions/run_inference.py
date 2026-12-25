"""
STEW EEG Cognitive Workload – Inference Pipeline
Reads all subject files, extracts band-power features, runs the
pre-trained logistic-regression model, and writes results to JSON.
"""

import os, json, warnings
import numpy as np
import joblib
from scipy.signal import welch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

warnings.filterwarnings("ignore")

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "STEW_Dataset", "STEW Dataset")
MODEL_PATH  = os.path.join(BASE_DIR, "stew_logistic_regression.joblib")
OUTPUT_PATH = os.path.join(BASE_DIR, "results.json")

# ── Load model metadata ────────────────────────────────────────────────────────
print("Loading model …")
artifact      = joblib.load(MODEL_PATH)
pipeline      = artifact["model"]
FS            = artifact["sampling_rate"]       # 128 Hz
WIN_SEC       = artifact["window_seconds"]       # 4 s
STEP_SEC      = artifact["step_seconds"]         # 4 s
BANDS         = artifact["bands"]               # dict of (lo, hi)
N_CHANNELS    = artifact["channel_count"]       # 14
CLASS_LABELS  = artifact["class_labels"]        # {0:'Rest', 1:'Multitasking'}

WIN_SAMPLES  = int(WIN_SEC  * FS)   # 512
STEP_SAMPLES = int(STEP_SEC * FS)   # 512

CHANNEL_NAMES = [
    "AF3","F7","F3","FC5","T7","P7",
    "O1","O2","P8","T8","FC6","F4","F8","AF4"
]

# ── Feature extraction ─────────────────────────────────────────────────────────
_trapezoid = getattr(np, "trapezoid", np.trapz)

def bandpower(signal, fs, fmin, fmax):
    # Note: Do not change filtering/scaling here without retraining the saved
    # joblib model, otherwise features will mismatch its fitted StandardScaler.
    freqs, psd = welch(signal, fs=fs, nperseg=min(256, len(signal)))
    idx = np.logical_and(freqs >= fmin, freqs <= fmax)
    return _trapezoid(psd[idx], freqs[idx])

def extract_features(epoch):
    """epoch: (N_CHANNELS, WIN_SAMPLES) → feature vector of length 70"""
    feats = []
    for ch in range(N_CHANNELS):
        for band, (lo, hi) in BANDS.items():
            feats.append(bandpower(epoch[ch], FS, lo, hi))
    return np.array(feats)

# ── Process all subjects ───────────────────────────────────────────────────────
ratings_path = os.path.join(DATASET_DIR, "ratings.txt")
ratings = {}
with open(ratings_path) as f:
    for line in f:
        parts = [x.strip() for x in line.strip().split(",")]
        if len(parts) == 3:
            sub_id, difficulty, fatigue = int(parts[0]), int(parts[1]), int(parts[2])
            ratings[sub_id] = {"difficulty": difficulty, "fatigue": fatigue}

subjects_data = []

files = sorted([f for f in os.listdir(DATASET_DIR) if f.endswith(".txt") and f.startswith("sub")])
print(f"Found {len(files)} subject files …")

for fname in files:
    parts   = fname.replace(".txt","").split("_")
    sub_id  = int(parts[0].replace("sub",""))
    cond    = parts[1]  # 'hi' or 'lo'
    true_label = 1 if cond == "hi" else 0

    fpath   = os.path.join(DATASET_DIR, fname)
    raw     = np.loadtxt(fpath)          # shape: (T, 14)
    raw     = raw.T                      # → (14, T)

    n_samples = raw.shape[1]
    windows, probs, preds = [], [], []
    band_names = list(BANDS.keys())
    n_bands = len(band_names)
    band_powers = {band: [] for band in band_names}

    start = 0
    while start + WIN_SAMPLES <= n_samples:
        epoch = raw[:, start:start + WIN_SAMPLES]
        feats = extract_features(epoch)
        feats_2d = feats.reshape(1, -1)
        prob  = float(pipeline.predict_proba(feats_2d)[0][1])  # P(Multitasking)
        pred  = int(prob >= 0.5)
        windows.append(start / FS)                             # time in seconds
        probs.append(round(prob, 4))
        preds.append(pred)

        # Average band power across channels for this window (reuses feats)
        ch_band = feats.reshape(N_CHANNELS, n_bands).mean(axis=0)
        for b_idx, band in enumerate(band_names):
            band_powers[band].append(float(ch_band[b_idx]))

        start += STEP_SAMPLES

    n_windows   = len(preds)
    n_correct   = sum(1 for p in preds if p == true_label)
    accuracy    = round(n_correct / n_windows * 100, 2) if n_windows else 0
    mean_prob   = round(float(np.mean(probs)), 4) if probs else 0.0
    band_avg    = {b: round(float(np.mean(v)), 4) if v else 0.0 for b, v in band_powers.items()}

    subjects_data.append({
        "subject":      sub_id,
        "condition":    cond,
        "true_label":   CLASS_LABELS[true_label],
        "n_windows":    n_windows,
        "accuracy":     accuracy,
        "mean_prob_multitasking": mean_prob,
        "windows_time": windows,
        "probabilities": probs,
        "predictions":  preds,
        "band_avg":     band_avg,
        "ratings":      ratings.get(sub_id, {}),
    })

    print(f"  sub{sub_id:02d}_{cond}: {n_windows} windows | acc={accuracy}% | mean_P={mean_prob:.3f}")

# ── Summary stats ──────────────────────────────────────────────────────────────
all_acc = [s["accuracy"] for s in subjects_data]
overall = round(float(np.mean(all_acc)), 2) if all_acc else 0.0

y_true_win, y_pred_win, y_prob_win = [], [], []
y_true_rec, y_pred_rec = [], []
for s in subjects_data:
    t = 1 if s["condition"] == "hi" else 0
    y_true_rec.append(t)
    y_pred_rec.append(1 if s["mean_prob_multitasking"] >= 0.5 else 0)
    y_true_win.extend([t] * len(s["predictions"]))
    y_pred_win.extend(s["predictions"])
    y_prob_win.extend(s["probabilities"])

win_acc = round(float(accuracy_score(y_true_win, y_pred_win) * 100), 2) if y_true_win else 0.0
win_macro_f1 = round(float(f1_score(y_true_win, y_pred_win, labels=[0, 1], average="macro", zero_division=0)), 4) if y_true_win else 0.0
win_cm = confusion_matrix(y_true_win, y_pred_win, labels=[0, 1]).tolist() if y_true_win else [[0, 0], [0, 0]]

rec_acc = round(float(accuracy_score(y_true_rec, y_pred_rec) * 100), 2) if y_true_rec else 0.0
rec_macro_f1 = round(float(f1_score(y_true_rec, y_pred_rec, labels=[0, 1], average="macro", zero_division=0)), 4) if y_true_rec else 0.0
rec_cm = confusion_matrix(y_true_rec, y_pred_rec, labels=[0, 1]).tolist() if y_true_rec else [[0, 0], [0, 0]]

n_exact_0 = sum(1 for p in y_prob_win if p == 0.0)
n_exact_1 = sum(1 for p in y_prob_win if p == 1.0)
n_total_win = len(y_prob_win)
sat_pct = round(100.0 * (n_exact_0 + n_exact_1) / n_total_win, 2) if n_total_win else 0.0

output = {
    "overall_accuracy": overall,
    "window_level": {
        "n_windows": n_total_win,
        "accuracy": win_acc,
        "macro_f1": win_macro_f1,
        "confusion_matrix": win_cm,
        "label_order": [0, 1],
    },
    "recording_level": {
        "n_records": len(y_true_rec),
        "accuracy": rec_acc,
        "macro_f1": rec_macro_f1,
        "confusion_matrix": rec_cm,
        "label_order": [0, 1],
    },
    "probability_saturation": {
        "exact_0": n_exact_0,
        "exact_1": n_exact_1,
        "between_0_and_1": n_total_win - n_exact_0 - n_exact_1,
        "saturated_pct": sat_pct,
    },
    "n_subjects":       len(set(s["subject"] for s in subjects_data)),
    "n_records":        len(subjects_data),
    "class_labels":     CLASS_LABELS,
    "channel_names":    CHANNEL_NAMES,
    "bands":            {k: list(v) for k, v in BANDS.items()},
    "subjects":         subjects_data
}

with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
    json.dump(output, f, indent=2)

print(f"\nDone! Window Acc: {win_acc}% | Macro F1: {win_macro_f1} | Rec Acc: {rec_acc}% | Rec Macro F1: {rec_macro_f1}")
print(f"Confusion Matrix (window, [Rest, Multi]): {win_cm}")
if sat_pct >= 80.0:
    print(f"WARNING: {sat_pct}% of probabilities are saturated at 0.0 or 1.0 — check preprocessing/scaling alignment.")
print(f"Results saved -> {OUTPUT_PATH}")


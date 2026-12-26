"""
Pipeline 1: STEW EEG Cognitive Workload — Subject-Independent Training & Evaluation
-----------------------------------------------------------------------------------
Trains and compares two lightweight classifiers on 14-channel STEW EEG recordings
using a strict subject-independent split (0 participant overlap):

  1. StandardScaler + LogisticRegression
  2. StandardScaler + SVC (linear / RBF)

Features (70-dim per 4s non-overlapping window @ 128 Hz):
  log1p(Welch PSD band power) across 5 bands (delta, theta, alpha, beta, gamma)
  x 14 Emotiv EPOC channels.

Outputs:
  - cognitive_models.joblib   (saved models + split metadata; original stew_logistic_regression.joblib is untouched)
  - results.json              (consistent evaluation: accuracy, macro F1, 2x2 confusion matrix, held-out test timelines)
"""

import json
import os
import time
import warnings
import joblib
import numpy as np
from scipy.signal import welch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import GroupKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if os.path.isdir(os.path.join(BASE_DIR, "STEW Dataset")):
    DATASET_DIR = os.path.join(BASE_DIR, "STEW Dataset")
elif os.path.isdir(os.path.join(BASE_DIR, "STEW_Dataset", "STEW Dataset")):
    DATASET_DIR = os.path.join(BASE_DIR, "STEW_Dataset", "STEW Dataset")
else:
    DATASET_DIR = os.path.join(BASE_DIR, "STEW_Dataset")

MODELS_OUT = os.path.join(BASE_DIR, "cognitive_models.joblib")
RESULTS_OUT = os.path.join(BASE_DIR, "results.json")

FS = 128
WIN_SEC = 4
STEP_SEC = 4
WIN_SAMPLES = FS * WIN_SEC  # 512
N_CHANNELS = 14
N_TEST_SUBJECTS = 10
RANDOM_STATE = 42

BANDS = {
    "delta": (1, 4),
    "theta": (4, 8),
    "alpha": (8, 13),
    "beta": (13, 30),
    "gamma": (30, 45),
}
CHANNEL_NAMES = [
    "AF3", "F7", "F3", "FC5", "T7", "P7",
    "O1", "O2", "P8", "T8", "FC6", "F4", "F8", "AF4",
]
CLASS_LABELS = {0: "Rest", 1: "Multitasking"}

_TRAPZ = getattr(np, "trapezoid", None) or np.trapz


def load_ratings(dataset_dir: str) -> dict:
    ratings_path = os.path.join(dataset_dir, "ratings.txt")
    ratings = {}
    if not os.path.isfile(ratings_path):
        return ratings
    with open(ratings_path, encoding="utf-8") as f:
        for line in f:
            parts = [x.strip() for x in line.strip().split(",")]
            if len(parts) == 3:
                sub_id, difficulty, fatigue = int(parts[0]), int(parts[1]), int(parts[2])
                ratings[sub_id] = {"difficulty": difficulty, "fatigue": fatigue}
    return ratings


def extract_dataset(dataset_dir: str):
    files = sorted(
        f for f in os.listdir(dataset_dir) if f.endswith(".txt") and f.startswith("sub")
    )
    if not files:
        raise FileNotFoundError(f"No sub*.txt files found in {dataset_dir}")

    ratings = load_ratings(dataset_dir)
    X_parts, y_parts, g_parts, meta = [], [], [], []

    for fname in files:
        parts = fname.replace(".txt", "").split("_")
        sub_id = int(parts[0].replace("sub", ""))
        cond = parts[1]  # 'hi' or 'lo'
        true_label = 1 if cond == "hi" else 0

        raw = np.loadtxt(os.path.join(dataset_dir, fname)).T  # (14, T)
        if raw.shape[0] != N_CHANNELS:
            raise ValueError(f"{fname}: expected {N_CHANNELS} channels, got {raw.shape[0]}")

        n_win = raw.shape[1] // WIN_SAMPLES
        epochs = raw[:, : n_win * WIN_SAMPLES].reshape(N_CHANNELS, n_win, WIN_SAMPLES).transpose(1, 0, 2)
        freqs, psd = welch(epochs, fs=FS, nperseg=min(256, WIN_SAMPLES), axis=2)

        raw_feats = []
        band_avg = {}
        for ch in range(N_CHANNELS):
            for band, (lo, hi) in BANDS.items():
                idx = (freqs >= lo) & (freqs <= hi)
                raw_feats.append(_TRAPZ(psd[:, ch, idx], freqs[idx], axis=1))
        for band, (lo, hi) in BANDS.items():
            idx = (freqs >= lo) & (freqs <= hi)
            bp = _TRAPZ(psd[:, :, idx], freqs[idx], axis=2)  # (n_win, 14)
            band_avg[band] = round(float(np.mean(bp)), 4)

        X_raw = np.column_stack(raw_feats)  # (n_win, 70)
        X_log = np.log1p(np.maximum(X_raw, 0.0))

        X_parts.append(X_log)
        y_parts.append(np.full(n_win, true_label, dtype=int))
        g_parts.append(np.full(n_win, sub_id, dtype=int))
        meta.append({
            "subject": sub_id,
            "condition": cond,
            "true_label": CLASS_LABELS[true_label],
            "true_label_id": true_label,
            "n_windows": int(n_win),
            "windows_time": [round(float(w * STEP_SEC), 2) for w in range(n_win)],
            "band_avg": band_avg,
            "ratings": ratings.get(sub_id, {}),
        })

    X = np.vstack(X_parts)
    y = np.concatenate(y_parts)
    groups = np.concatenate(g_parts)
    if np.isnan(X).any() or np.isinf(X).any():
        raise ValueError("Extracted features contain NaN or Inf values.")
    return X, y, groups, meta


def tune_group_cv(X_tr, y_tr, g_tr, model_factory, param_grid, n_splits=5):
    gkf = GroupKFold(n_splits=n_splits)
    candidates = []
    best_score = -1.0
    best_params = None

    for params in param_grid:
        scores = []
        for tr_idx, va_idx in gkf.split(X_tr, y_tr, groups=g_tr):
            assert len(set(g_tr[tr_idx]) & set(g_tr[va_idx])) == 0
            pipe = model_factory(params)
            pipe.fit(X_tr[tr_idx], y_tr[tr_idx])
            pred = pipe.predict(X_tr[va_idx])
            scores.append(f1_score(y_tr[va_idx], pred, average="macro"))
        mean_f1 = float(np.mean(scores))
        candidates.append({"params": params, "cv_macro_f1": round(mean_f1 * 100, 2)})
        if mean_f1 > best_score:
            best_score = mean_f1
            best_params = params

    return best_params, round(best_score * 100, 2), candidates


def evaluate_model(key, name, pipe, X_te, y_te, te_meta_records, X_all, groups_all, train_time_sec, cv_f1, best_params, cv_candidates):
    t0 = time.perf_counter()
    probs_all = pipe.predict_proba(X_te)[:, 1]
    preds_all = (probs_all >= 0.5).astype(int)
    infer_ms = (time.perf_counter() - t0) * 1000.0

    acc = accuracy_score(y_te, preds_all)
    macro_f1 = f1_score(y_te, preds_all, average="macro")
    weighted_f1 = f1_score(y_te, preds_all, average="weighted")
    cm = confusion_matrix(y_te, preds_all, labels=[0, 1]).tolist()
    prec, rec, f1_cls, sup = precision_recall_fscore_support(y_te, preds_all, labels=[0, 1], zero_division=0)

    per_class = {}
    for i, cid in enumerate([0, 1]):
        per_class[CLASS_LABELS[cid]] = {
            "precision": round(float(prec[i]), 4),
            "recall": round(float(rec[i]), 4),
            "f1": round(float(f1_cls[i]), 4),
            "support": int(sup[i]),
        }

    # Build held-out test recording timelines
    subjects_out = []
    for rec_info, start, end in te_meta_records:
        r_probs = probs_all[start:end]
        r_preds = preds_all[start:end]
        r_acc = float(np.mean(r_preds == rec_info["true_label_id"])) * 100.0
        subjects_out.append({
            "subject": rec_info["subject"],
            "condition": rec_info["condition"],
            "true_label": rec_info["true_label"],
            "n_windows": rec_info["n_windows"],
            "accuracy": round(r_acc, 2),
            "mean_prob_multitasking": round(float(np.mean(r_probs)), 4),
            "windows_time": rec_info["windows_time"],
            "probabilities": [round(float(p), 4) for p in r_probs],
            "predictions": [int(p) for p in r_preds],
            "band_avg": rec_info["band_avg"],
            "ratings": rec_info["ratings"],
        })

    # Estimate single-model serialized size
    tmp_path = os.path.join(BASE_DIR, f"_tmp_{key}.joblib")
    joblib.dump(pipe, tmp_path)
    size_kb = round(os.path.getsize(tmp_path) / 1024.0, 1)
    os.remove(tmp_path)

    return {
        "key": key,
        "name": name,
        "best_params": best_params,
        "cv_macro_f1": cv_f1,
        "cv_candidates": cv_candidates,
        "accuracy": round(acc * 100, 2),
        "macro_f1": round(macro_f1 * 100, 2),
        "weighted_f1": round(weighted_f1 * 100, 2),
        "mean_confidence": round(float(np.mean(np.maximum(probs_all, 1.0 - probs_all))) * 100, 2),
        "train_time_sec": round(train_time_sec, 3),
        "inference_time_ms": round(infer_ms, 2),
        "latency_per_sample_ms": round(infer_ms / max(len(y_te), 1), 4),
        "model_size_kb": size_kb,
        "per_class": per_class,
        "confusion_matrix": cm,
        "subjects": subjects_out,
    }


def main():
    print(f"Loading STEW dataset from {DATASET_DIR} …")
    t0 = time.time()
    X, y, groups, meta = extract_dataset(DATASET_DIR)
    print(f"Extracted {X.shape[0]} windows x {X.shape[1]} log1p(Welch) features across {len(meta)} recordings in {time.time() - t0:.2f}s")

    unique_subs = np.unique(groups)
    train_subs, test_subs = train_test_split(
        unique_subs, test_size=N_TEST_SUBJECTS, random_state=RANDOM_STATE
    )
    train_subs = sorted(int(s) for s in train_subs)
    test_subs = sorted(int(s) for s in test_subs)
    overlap = sorted(set(train_subs) & set(test_subs))
    assert len(overlap) == 0, f"Subject leakage detected: {overlap}"

    tr_mask = np.isin(groups, train_subs)
    te_mask = np.isin(groups, test_subs)
    X_tr, y_tr, g_tr = X[tr_mask], y[tr_mask], groups[tr_mask]

    # Slice held-out test records in deterministic order
    te_X_parts, te_y_parts, te_meta_records = [], [], []
    cursor_all = 0
    cursor_te = 0
    test_set = set(test_subs)
    for rec in meta:
        nw = rec["n_windows"]
        if rec["subject"] in test_set:
            te_X_parts.append(X[cursor_all : cursor_all + nw])
            te_y_parts.append(y[cursor_all : cursor_all + nw])
            te_meta_records.append((rec, cursor_te, cursor_te + nw))
            cursor_te += nw
        cursor_all += nw

    X_te = np.vstack(te_X_parts)
    y_te = np.concatenate(te_y_parts)
    assert len(y_te) == int(te_mask.sum())

    print(f"Split: {len(train_subs)} train subjects ({len(y_tr)} windows) | {len(test_subs)} held-out test subjects ({len(y_te)} windows) | overlap = {len(overlap)}")

    # 1. Logistic Regression (5-fold GroupKFold by subject)
    lr_grid = [{"C": c} for c in (0.01, 0.1, 1.0, 10.0)]
    lr_factory = lambda p: Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(C=p["C"], max_iter=2000, random_state=RANDOM_STATE)),
    ])
    print("Tuning Logistic Regression (5-fold GroupKFold by subject) …")
    lr_best, lr_cv, lr_cands = tune_group_cv(X_tr, y_tr, g_tr, lr_factory, lr_grid)
    t_lr = time.perf_counter()
    lr_pipe = lr_factory(lr_best).fit(X_tr, y_tr)
    lr_train_s = time.perf_counter() - t_lr
    lr_eval = evaluate_model(
        "logistic_regression", "Logistic Regression", lr_pipe, X_te, y_te, te_meta_records,
        X, groups, lr_train_s, lr_cv, lr_best, lr_cands,
    )
    print(f"  LR  best={lr_best} | CV F1={lr_cv}% | Test Acc={lr_eval['accuracy']}% | Macro F1={lr_eval['macro_f1']}% | CM={lr_eval['confusion_matrix']}")

    # 2. SVM (5-fold GroupKFold by subject)
    svm_grid = [
        {"kernel": "linear", "C": c} for c in (0.01, 0.1, 1.0)
    ] + [
        {"kernel": "rbf", "C": c, "gamma": "scale"} for c in (0.1, 1.0, 10.0)
    ]
    svm_factory = lambda p: Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", SVC(
            kernel=p["kernel"], C=p["C"], gamma=p.get("gamma", "scale"),
            probability=True, random_state=RANDOM_STATE,
        )),
    ])
    print("Tuning SVM (5-fold GroupKFold by subject) …")
    svm_best, svm_cv, svm_cands = tune_group_cv(X_tr, y_tr, g_tr, svm_factory, svm_grid)
    t_svm = time.perf_counter()
    svm_pipe = svm_factory(svm_best).fit(X_tr, y_tr)
    svm_train_s = time.perf_counter() - t_svm
    svm_eval = evaluate_model(
        "svm", "Support Vector Machine (SVM)", svm_pipe, X_te, y_te, te_meta_records,
        X, groups, svm_train_s, svm_cv, svm_best, svm_cands,
    )
    print(f"  SVM best={svm_best} | CV F1={svm_cv}% | Test Acc={svm_eval['accuracy']}% | Macro F1={svm_eval['macro_f1']}% | CM={svm_eval['confusion_matrix']}")

    models = {"logistic_regression": lr_eval, "svm": svm_eval}
    cv_winner = "logistic_regression" if lr_cv >= svm_cv else "svm"
    best_model = max(models.values(), key=lambda m: m["macro_f1"])["key"]
    fastest_model = min(models.values(), key=lambda m: m["latency_per_sample_ms"])["key"]

    artifact = {
        "task": "cognitive_workload",
        "dataset": "STEW EEG Dataset",
        "feature_transform": "log1p(welch_band_power)",
        "sampling_rate": FS,
        "window_seconds": WIN_SEC,
        "step_seconds": STEP_SEC,
        "bands": BANDS,
        "channel_count": N_CHANNELS,
        "feature_count": int(X.shape[1]),
        "class_labels": CLASS_LABELS,
        "train_subjects": train_subs,
        "test_subjects": test_subs,
        "subject_overlap": 0,
        "cv_winner": cv_winner,
        "models": {"logistic_regression": lr_pipe, "svm": svm_pipe},
    }
    joblib.dump(artifact, MODELS_OUT)

    output = {
        "dataset": "STEW (Simultaneous Task EEG Workload)",
        "feature_transform": "log1p(Welch PSD band power)",
        "sampling_rate_hz": FS,
        "window_seconds": WIN_SEC,
        "n_features": int(X.shape[1]),
        "n_subjects": len(unique_subs),
        "n_records": len(meta),
        "n_train_subjects": len(train_subs),
        "n_test_subjects": len(test_subs),
        "n_train_samples": int(len(y_tr)),
        "n_test_samples": int(len(y_te)),
        "train_subjects": train_subs,
        "test_subjects": test_subs,
        "subject_overlap": 0,
        "cv_winner": cv_winner,
        "recommended_model": best_model,
        "fastest_model": fastest_model,
        "overall_accuracy": models[cv_winner]["accuracy"],
        "overall_macro_f1": models[cv_winner]["macro_f1"],
        "class_labels": {str(k): v for k, v in CLASS_LABELS.items()},
        "channel_names": CHANNEL_NAMES,
        "bands": {k: list(v) for k, v in BANDS.items()},
        "models": models,
        # Default top-level subjects list = held-out test subjects for cv_winner
        "subjects": models[cv_winner]["subjects"],
    }

    with open(RESULTS_OUT, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    print(f"\nSaved models  -> {MODELS_OUT}")
    print(f"Saved results -> {RESULTS_OUT}")
    print(f"CV Winner (by Macro F1): {cv_winner} | Overlap: 0")


if __name__ == "__main__":
    main()

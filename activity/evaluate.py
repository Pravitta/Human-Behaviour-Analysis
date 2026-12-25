"""
UCI HAR Human Activity Recognition – Held-Out Evaluation (Step 3)

Loads activity/har_model.joblib (containing both CV-tuned pipelines and the
CV winner), evaluates both models once on the 9 held-out test participants,
reports Accuracy, Macro F1, per-activity Recall, 6x6 Confusion Matrix, and
Sitting-vs-Standing confusion, and saves activity/results.json + sample_input.txt.
"""

import json
import os
import sys
import time
import warnings
import joblib
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

# Ensure compatibility if a model was pickled with NumPy 2.x under NumPy 1.x
try:
    import numpy._core  # noqa: F401
except ModuleNotFoundError:
    import numpy.core

    sys.modules["numpy._core"] = numpy.core
    sys.modules["numpy._core.multiarray"] = numpy.core.multiarray

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from load_data import ACTIVITY_DIR, load_uci_har  # noqa: E402

warnings.filterwarnings("ignore")

MODEL_PATH = os.path.join(ACTIVITY_DIR, "har_model.joblib")
RESULTS_PATH = os.path.join(ACTIVITY_DIR, "results.json")
SAMPLE_PATH = os.path.join(ACTIVITY_DIR, "sample_input.txt")

SHORT_LABELS = {
    "WALKING": "Walking",
    "WALKING_UPSTAIRS": "Upstairs",
    "WALKING_DOWNSTAIRS": "Downstairs",
    "SITTING": "Sitting",
    "STANDING": "Standing",
    "LAYING": "Laying",
}


def evaluate_model(entry, X_test, y_test, subj_test, class_labels, model_size_kb):
    """Evaluate one tuned pipeline on the 9 held-out test subjects."""
    pipe = entry["pipeline"]
    label_ids = sorted(class_labels.keys())

    # Steady-state batch inference timing (warm-up + 5 runs)
    _ = pipe.predict(X_test)
    timings = []
    preds = None
    for _ in range(5):
        t0 = time.perf_counter()
        preds = pipe.predict(X_test)
        timings.append((time.perf_counter() - t0) * 1000.0)
    infer_ms = round(float(np.median(timings)), 2)
    per_sample_ms = round(infer_ms / len(X_test), 4)

    probs = pipe.predict_proba(X_test)
    confidences = np.max(probs, axis=1)

    acc = round(float(accuracy_score(y_test, preds) * 100.0), 2)
    macro_f1 = round(float(f1_score(y_test, preds, average="macro") * 100.0), 2)
    weighted_f1 = round(float(f1_score(y_test, preds, average="weighted") * 100.0), 2)
    mean_conf = round(float(np.mean(confidences) * 100.0), 2)

    precision, recall, f1, support = precision_recall_fscore_support(
        y_test, preds, labels=label_ids, zero_division=0
    )
    per_class = [
        {
            "id": int(cid),
            "label": class_labels[cid],
            "short_label": SHORT_LABELS.get(class_labels[cid], class_labels[cid]),
            "precision": round(float(precision[i] * 100.0), 2),
            "recall": round(float(recall[i] * 100.0), 2),
            "f1": round(float(f1[i] * 100.0), 2),
            "support": int(support[i]),
        }
        for i, cid in enumerate(label_ids)
    ]

    cm = confusion_matrix(y_test, preds, labels=label_ids).tolist()

    # Per-subject breakdown (9 unseen test participants)
    subjects_out = []
    for sid in sorted(int(s) for s in np.unique(subj_test)):
        mask = subj_test == sid
        yt = y_test[mask]
        yp = preds[mask]
        cf = confidences[mask]
        s_acc = round(float(accuracy_score(yt, yp) * 100.0), 2)
        s_f1 = round(float(f1_score(yt, yp, average="macro", zero_division=0) * 100.0), 2)
        subjects_out.append(
            {
                "subject": sid,
                "n_windows": int(np.sum(mask)),
                "accuracy": s_acc,
                "macro_f1": s_f1,
                "mean_confidence": round(float(np.mean(cf) * 100.0), 2),
                "true_counts": [int(np.sum(yt == cid)) for cid in label_ids],
                "pred_counts": [int(np.sum(yp == cid)) for cid in label_ids],
                "timeline": [
                    [int(t), int(p), round(float(c), 4)]
                    for t, p, c in zip(yt, yp, cf)
                ],
            }
        )

    return {
        "key": entry["key"],
        "name": entry["name"],
        "best_params": entry["best_params"],
        "cv_macro_f1": entry["cv_macro_f1"],
        "cv_candidates": entry.get("cv_candidates", []),
        "accuracy": acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "mean_confidence": mean_conf,
        "train_time_sec": entry["train_time_sec"],
        "inference_time_ms": infer_ms,
        "latency_per_sample_ms": per_sample_ms,
        "model_size_kb": model_size_kb,
        "per_class": per_class,
        "confusion_matrix": cm,
        "sit_stand_errors": {
            "sitting_as_standing": int(cm[3][4]),
            "standing_as_sitting": int(cm[4][3]),
        },
        "subjects": subjects_out,
    }


def export_lr_live_params(lr_pipe, feature_count):
    """Export StandardScaler + LogisticRegression weights for exact browser replay."""
    scaler = lr_pipe.named_steps["scaler"]
    clf = lr_pipe.named_steps["classifier"]
    return {
        "model_name": "Logistic Regression",
        "feature_count": int(feature_count),
        "mean": [round(float(x), 6) for x in scaler.mean_],
        "scale": [round(float(x), 6) for x in scaler.scale_],
        "coef": [[round(float(v), 6) for v in row] for row in clf.coef_],
        "intercept": [round(float(b), 6) for b in clf.intercept_],
    }


def write_sample_file(X_test, y_test, class_labels):
    """Save 6 held-out test rows (1 per activity) for live dashboard replay."""
    rows = []
    for cid in sorted(class_labels.keys()):
        idxs = np.where(y_test == cid)[0]
        if len(idxs) > 0:
            rows.append(X_test[idxs[0]])
    if rows:
        np.savetxt(SAMPLE_PATH, np.vstack(rows), fmt="%.6f")
        print(f"Sample replay file saved -> {SAMPLE_PATH} ({len(rows)} rows, 1 per activity)")


def main():
    if not os.path.isfile(MODEL_PATH):
        raise FileNotFoundError(
            f"Missing '{MODEL_PATH}'. Run 'python activity/train.py' first."
        )

    data = load_uci_har(verbose=False)
    X_test, y_test, subj_test = data["X_test"], data["y_test"], data["subj_test"]
    class_labels = data["class_labels"]

    artifact = joblib.load(MODEL_PATH)
    model_size_kb = round(os.path.getsize(MODEL_PATH) / 1024.0, 2)

    # Leakage sanity check
    overlap = sorted(set(artifact["train_subjects"]) & set(data["test_subjects"]))
    assert not overlap, f"Subject leakage detected: {overlap}"

    models_out = {}
    for key in ("logistic_regression", "svm"):
        entry = artifact["models"][key]
        rep = evaluate_model(entry, X_test, y_test, subj_test, class_labels, model_size_kb)
        models_out[key] = rep
        print(
            f"[{rep['name']}] params={rep['best_params']} | "
            f"CV F1={rep['cv_macro_f1']}% | Test Acc={rep['accuracy']}% | "
            f"Test Macro F1={rep['macro_f1']}% | Infer={rep['inference_time_ms']}ms | "
            f"Sit->Stand={rep['sit_stand_errors']['sitting_as_standing']}, "
            f"Stand->Sit={rep['sit_stand_errors']['standing_as_sitting']}"
        )

    lr_live = export_lr_live_params(
        artifact["models"]["logistic_regression"]["pipeline"],
        artifact["feature_count"],
    )

    fastest_key = min(
        ("logistic_regression", "svm"),
        key=lambda k: models_out[k]["inference_time_ms"],
    )

    output = {
        "dataset": "UCI HAR (Human Activity Recognition Using Smartphones)",
        "n_features": int(artifact["feature_count"]),
        "n_train_samples": int(artifact["train_samples"]),
        "n_test_samples": int(len(X_test)),
        "n_train_subjects": len(artifact["train_subjects"]),
        "n_test_subjects": len(artifact["test_subjects"]),
        "train_subjects": artifact["train_subjects"],
        "test_subjects": artifact["test_subjects"],
        "subject_overlap": 0,
        "window_seconds": 2.56,
        "sampling_rate_hz": 50,
        "class_labels": {str(k): v for k, v in class_labels.items()},
        "short_labels": [
            SHORT_LABELS.get(class_labels[k], class_labels[k])
            for k in sorted(class_labels.keys())
        ],
        "cv_winner": artifact["cv_winner_key"],
        "recommended_model": artifact["cv_winner_key"],
        "fastest_model": fastest_key,
        "models": models_out,
        "live_model": lr_live,
    }

    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(output, f)

    res_kb = round(os.path.getsize(RESULTS_PATH) / 1024.0, 2)
    print(f"\nResults saved -> {RESULTS_PATH} ({res_kb} KB)")
    print(f"CV Winner (selected without test peeking): {artifact['cv_winner_name']}")
    write_sample_file(X_test, y_test, class_labels)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)

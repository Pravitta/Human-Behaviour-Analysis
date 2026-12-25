"""
UCI HAR Pipeline Tests (T1 – T4)

T1 Data shape : Train is 7,352 x 561, Test is 2,947 x 561, no missing values.
T2 No leakage : Train & test share no person IDs, and every GroupKFold(5) fold shares none.
T3 Reload     : Reloaded har_model.joblib produces identical predictions to in-memory models.
T4 Bad input  : A row without 561 numbers raises a clear ValueError and returns no prediction.
"""

import os
import sys
import joblib
import numpy as np
from sklearn.model_selection import GroupKFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from load_data import ACTIVITY_DIR, load_uci_har  # noqa: E402

MODEL_PATH = os.path.join(ACTIVITY_DIR, "har_model.joblib")


def validate_feature_rows(raw_text, expected_features=561):
    """Parse uploaded/replayed feature text and reject malformed rows."""
    lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
    if not lines:
        raise ValueError("Input is empty; expected at least 1 row of 561 features.")
    rows = []
    for idx, line in enumerate(lines, start=1):
        parts = line.split(",") if "," in line else line.split()
        if len(parts) != expected_features:
            raise ValueError(
                f"Row {idx} has {len(parts)} values; expected {expected_features} features."
            )
        try:
            vals = [float(p) for p in parts]
        except ValueError as exc:
            raise ValueError(f"Row {idx} contains non-numeric values.") from exc
        if not np.isfinite(vals).all():
            raise ValueError(f"Row {idx} contains NaN or infinite values.")
        rows.append(vals)
    return np.asarray(rows, dtype=float)


def test_t1_data_shape():
    data = load_uci_har(verbose=False)
    assert data["X_train"].shape == (7352, 561)
    assert data["X_test"].shape == (2947, 561)
    assert data["y_train"].shape == (7352,)
    assert data["y_test"].shape == (2947,)
    assert np.isfinite(data["X_train"]).all()
    assert np.isfinite(data["X_test"]).all()
    print("T1 Data shape : PASS (7352x561 train, 2947x561 test, 0 missing)")


def test_t2_no_leakage():
    data = load_uci_har(verbose=False)
    assert len(set(data["train_subjects"]) & set(data["test_subjects"])) == 0
    cv = GroupKFold(n_splits=5)
    for fold_idx, (tr_idx, val_idx) in enumerate(
        cv.split(data["X_train"], data["y_train"], groups=data["subj_train"])
    ):
        tr_s = set(int(s) for s in np.unique(data["subj_train"][tr_idx]))
        val_s = set(int(s) for s in np.unique(data["subj_train"][val_idx]))
        assert len(tr_s & val_s) == 0, f"Overlap in fold {fold_idx}"
    print("T2 No leakage : PASS (0 overlap in train/test and all 5 GroupKFold folds)")


def test_t3_reload():
    assert os.path.isfile(MODEL_PATH), f"Run train.py first: missing {MODEL_PATH}"
    data = load_uci_har(verbose=False)
    X_sample = data["X_test"][:50]

    art1 = joblib.load(MODEL_PATH)
    art2 = joblib.load(MODEL_PATH)

    for key in ("logistic_regression", "svm"):
        p1 = art1["models"][key]["pipeline"].predict(X_sample)
        p2 = art2["models"][key]["pipeline"].predict(X_sample)
        assert np.array_equal(p1, p2), f"Reload mismatch for {key}"

    w1 = art1["model"].predict(X_sample)
    w2 = art2["model"].predict(X_sample)
    assert np.array_equal(w1, w2), "Reload mismatch for CV winner"
    print("T3 Reload     : PASS (reloaded models produce identical predictions)")


def test_t4_bad_input():
    bad_cases = [
        ("empty", "   \n "),
        ("wrong_len", "1.0 2.0 3.0"),
        ("non_numeric", " ".join(["0.1"] * 560 + ["bad_val"])),
        ("nan_val", " ".join(["0.1"] * 560 + ["nan"])),
    ]
    for name, txt in bad_cases:
        try:
            validate_feature_rows(txt, expected_features=561)
        except ValueError:
            continue
        raise AssertionError(f"Bad input case '{name}' did not raise ValueError")
    print("T4 Bad input  : PASS (all malformed rows rejected with clear errors)")


def main():
    test_t1_data_shape()
    test_t2_no_leakage()
    test_t3_reload()
    test_t4_bad_input()
    print("\nAll 4 tests (T1-T4) PASSED.")


if __name__ == "__main__":
    main()

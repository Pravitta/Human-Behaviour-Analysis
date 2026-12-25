"""
UCI HAR Dataset Loader & Integrity Checker (Step 1)

Reads the six official UCI HAR files (X_train, y_train, subject_train,
X_test, y_test, subject_test) plus activity labels and feature names,
verifies exact shapes (7,352 x 561 and 2,947 x 561), checks for missing
values, counts windows per activity, and verifies zero subject overlap.
"""

import os
import sys
import numpy as np

ACTIVITY_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(ACTIVITY_DIR)


def find_dataset_dir():
    """Locate the extracted UCI HAR Dataset directory."""
    candidates = [
        os.path.join(BASE_DIR, "UCI HAR Dataset"),
        os.path.join(BASE_DIR, "UCI_HAR_Dataset", "UCI HAR Dataset"),
        os.path.join(BASE_DIR, "UCI HAR Dataset", "UCI HAR Dataset"),
        os.path.join(ACTIVITY_DIR, "UCI HAR Dataset"),
    ]
    for path in candidates:
        if os.path.isfile(os.path.join(path, "train", "X_train.txt")) and os.path.isfile(
            os.path.join(path, "test", "X_test.txt")
        ):
            return path
    raise FileNotFoundError(
        "Could not locate 'UCI HAR Dataset'. Download dataset 240 from "
        "https://archive.ics.uci.edu/dataset/240 and extract it to:\n"
        f"  {os.path.join(BASE_DIR, 'UCI HAR Dataset')}"
    )


def load_uci_har(dataset_dir=None, verbose=True):
    """Load and validate all UCI HAR train/test arrays and metadata."""
    if dataset_dir is None:
        dataset_dir = find_dataset_dir()

    # Activity labels (1..6 -> 0..5)
    class_labels = {}
    with open(os.path.join(dataset_dir, "activity_labels.txt"), encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 2:
                class_labels[int(parts[0]) - 1] = parts[1]

    # Feature names (561)
    feature_names = []
    with open(os.path.join(dataset_dir, "features.txt"), encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 2:
                feature_names.append(parts[1])

    # Load the six split files
    X_train = np.loadtxt(os.path.join(dataset_dir, "train", "X_train.txt"))
    y_train = np.loadtxt(os.path.join(dataset_dir, "train", "y_train.txt"), dtype=int) - 1
    subj_train = np.loadtxt(os.path.join(dataset_dir, "train", "subject_train.txt"), dtype=int)

    X_test = np.loadtxt(os.path.join(dataset_dir, "test", "X_test.txt"))
    y_test = np.loadtxt(os.path.join(dataset_dir, "test", "y_test.txt"), dtype=int) - 1
    subj_test = np.loadtxt(os.path.join(dataset_dir, "test", "subject_test.txt"), dtype=int)

    # ── Integrity Checks ──────────────────────────────────────────────────────
    assert X_train.shape == (7352, 561), f"Expected X_train (7352, 561), got {X_train.shape}"
    assert X_test.shape == (2947, 561), f"Expected X_test (2947, 561), got {X_test.shape}"
    assert y_train.shape == (7352,) and subj_train.shape == (7352,)
    assert y_test.shape == (2947,) and subj_test.shape == (2947,)
    assert not np.isnan(X_train).any() and np.isfinite(X_train).all(), "Missing/non-finite values in X_train"
    assert not np.isnan(X_test).any() and np.isfinite(X_test).all(), "Missing/non-finite values in X_test"

    train_subjects = sorted(int(s) for s in np.unique(subj_train))
    test_subjects = sorted(int(s) for s in np.unique(subj_test))
    overlap = sorted(set(train_subjects) & set(test_subjects))
    assert not overlap, f"Subject leakage detected! Overlapping IDs: {overlap}"

    if verbose:
        print(f"Dataset directory: {dataset_dir}")
        print(f"Train shape      : {X_train.shape[0]} x {X_train.shape[1]} (no NaNs)")
        print(f"Test shape       : {X_test.shape[0]} x {X_test.shape[1]} (no NaNs)")
        print(f"Train subjects ({len(train_subjects)}): {train_subjects}")
        print(f"Test subjects  ({len(test_subjects)}): {test_subjects}")
        print("Subject overlap  : NONE (0 shared IDs)\n")
        print(f"{'ID':<4} {'Activity':<22} {'Train':>8} {'Test':>8}")
        print("-" * 46)
        for cid in sorted(class_labels.keys()):
            n_tr = int(np.sum(y_train == cid))
            n_te = int(np.sum(y_test == cid))
            print(f"{cid+1:<4} {class_labels[cid]:<22} {n_tr:>8} {n_te:>8}")

    return {
        "X_train": X_train,
        "y_train": y_train,
        "subj_train": subj_train,
        "X_test": X_test,
        "y_test": y_test,
        "subj_test": subj_test,
        "train_subjects": train_subjects,
        "test_subjects": test_subjects,
        "class_labels": class_labels,
        "feature_names": feature_names,
    }


if __name__ == "__main__":
    try:
        load_uci_har(verbose=True)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)

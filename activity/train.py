"""
UCI HAR Human Activity Recognition – Training & GroupKFold Tuning (Step 2)

Builds two subject-leakage-free pipelines:
  1. StandardScaler + LogisticRegression
  2. StandardScaler + SVC (linear & rbf)

Tunes hyperparameters strictly on the 21 training participants using
GroupKFold(n_splits=5) scored by macro F1, verifies zero person overlap
in every fold, selects the winner by CV macro F1 (never the test set),
and saves activity/har_model.joblib.
"""

import os
import sys
import time
import warnings
import joblib
import numpy as np
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from load_data import ACTIVITY_DIR, load_uci_har  # noqa: E402

warnings.filterwarnings("ignore")

MODEL_PATH = os.path.join(ACTIVITY_DIR, "har_model.joblib")


def verify_group_kfold(cv, X, y, groups):
    """Ensure no participant appears in both train and validation of any fold."""
    folds = list(cv.split(X, y, groups=groups))
    for fold_idx, (tr_idx, val_idx) in enumerate(folds):
        tr_subj = set(int(s) for s in np.unique(groups[tr_idx]))
        val_subj = set(int(s) for s in np.unique(groups[val_idx]))
        overlap = tr_subj & val_subj
        assert not overlap, f"Fold {fold_idx} leakage: {overlap}"
    return folds


def main():
    data = load_uci_har(verbose=False)
    X_train, y_train, subj_train = data["X_train"], data["y_train"], data["subj_train"]

    cv = GroupKFold(n_splits=5)
    folds = verify_group_kfold(cv, X_train, y_train, subj_train)
    print(f"GroupKFold(5) verified: {len(folds)} folds, 0 subject overlap in every fold.\n")

    specs = [
        {
            "key": "logistic_regression",
            "name": "Logistic Regression",
            "pipeline": Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("classifier", LogisticRegression(max_iter=5000, random_state=42)),
                ]
            ),
            "param_grid": {
                "classifier__C": [0.01, 0.1, 1, 10],
            },
        },
        {
            "key": "svm",
            "name": "SVM",
            "pipeline": Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("classifier", SVC(probability=False, random_state=42)),
                ]
            ),
            "param_grid": [
                {
                    "classifier__kernel": ["linear"],
                    "classifier__C": [0.1, 1, 10, 100],
                },
                {
                    "classifier__kernel": ["rbf"],
                    "classifier__C": [0.1, 1, 10, 100],
                    "classifier__gamma": ["scale", 0.001],
                },
            ],
        },
    ]

    tuned_models = {}

    for spec in specs:
        print(f"Tuning {spec['name']} via 5-fold GroupKFold (scoring=f1_macro) ...")
        t0 = time.perf_counter()
        gs = GridSearchCV(
            estimator=spec["pipeline"],
            param_grid=spec["param_grid"],
            cv=folds,
            scoring="f1_macro",
            n_jobs=1,
            verbose=1,
            refit=True,
        )
        gs.fit(X_train, y_train)
        cv_time_sec = round(time.perf_counter() - t0, 2)

        # Measure clean single-fit time of the winning configuration
        best_pipe = sklearn.base.clone(gs.best_estimator_)
        if spec["key"] == "svm":
            best_pipe.set_params(classifier__probability=True)
        t_fit0 = time.perf_counter()
        best_pipe.fit(X_train, y_train)
        refit_time_sec = round(time.perf_counter() - t_fit0, 2)

        cv_macro_f1 = round(float(gs.best_score_ * 100.0), 2)
        clean_params = {
            k.replace("classifier__", ""): v for k, v in gs.best_params_.items()
        }

        # Record all CV candidates cleanly for transparency
        cv_candidates = []
        for params, mean_s, std_s in zip(
            gs.cv_results_["params"],
            gs.cv_results_["mean_test_score"],
            gs.cv_results_["std_test_score"],
        ):
            cv_candidates.append(
                {
                    "params": {k.replace("classifier__", ""): v for k, v in params.items()},
                    "cv_macro_f1": round(float(mean_s * 100.0), 2),
                    "cv_std": round(float(std_s * 100.0), 2),
                }
            )

        tuned_models[spec["key"]] = {
            "key": spec["key"],
            "name": spec["name"],
            "pipeline": best_pipe,
            "best_params": clean_params,
            "cv_macro_f1": cv_macro_f1,
            "cv_search_time_sec": cv_time_sec,
            "train_time_sec": refit_time_sec,
            "cv_candidates": cv_candidates,
        }

        print(f"  Best params   : {clean_params}")
        print(f"  CV Macro F1   : {cv_macro_f1}%")
        print(f"  CV search time: {cv_time_sec}s | Single refit: {refit_time_sec}s\n")

    winner_key = max(tuned_models.keys(), key=lambda k: tuned_models[k]["cv_macro_f1"])
    winner = tuned_models[winner_key]
    print(
        f"CV Winner: {winner['name']} "
        f"(CV Macro F1 = {winner['cv_macro_f1']}%, params={winner['best_params']})"
    )

    artifact = {
        "model": winner["pipeline"],
        "cv_winner_key": winner_key,
        "cv_winner_name": winner["name"],
        "models": tuned_models,
        "feature_count": int(X_train.shape[1]),
        "class_labels": data["class_labels"],
        "feature_names": data["feature_names"],
        "train_subjects": data["train_subjects"],
        "test_subjects": data["test_subjects"],
        "train_samples": int(X_train.shape[0]),
        "test_samples": int(data["X_test"].shape[0]),
        "sklearn_version": sklearn.__version__,
        "numpy_version": np.__version__,
    }

    joblib.dump(artifact, MODEL_PATH, compress=3)
    size_kb = round(os.path.getsize(MODEL_PATH) / 1024.0, 2)
    print(f"Saved -> {MODEL_PATH} ({size_kb} KB)")
    print("Next step: python activity/evaluate.py")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)

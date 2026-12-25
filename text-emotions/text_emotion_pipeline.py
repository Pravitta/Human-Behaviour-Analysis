"""
GoEmotions Text-Based Emotion Classification Pipeline
Implements the Text-Based Emotion pipeline specified in the project survey paper:
  - Dataset: GoEmotions (27 emotion categories + Neutral; single-label subset)
  - Splitting: Preserves official train/dev/test splits when present, or uses
               author-grouped splitting when an author column is provided.
               Deduplicates exact texts across splits to prevent leakage.
  - Features: TF-IDF (word unigrams & bigrams), fit ONLY on the training split
              inside a scikit-learn Pipeline.
  - Models: Majority-class baseline + two lightweight classifiers:
              1. Logistic Regression (discriminative linear model)
              2. Multinomial Naive Bayes (probabilistic generative model)
  - Evaluation: Accuracy, Macro F1-score, Weighted F1-score, Confusion Matrix,
                per-class Precision/Recall/F1, train/inference timing, model size,
                and top confused label pairs.
  - Note: Scores are evaluated strictly within this task and are NOT compared
          against EEG Cognitive Workload or UCI HAR Activity metrics.

Expected local dataset location (either format works):
  Option A (official GoEmotions simplified TSV splits):
    GoEmotions_Dataset/
      train.tsv       (columns: text \\t label_ids \\t id)
      dev.tsv
      test.tsv
      emotions.txt    (optional; defaults to canonical 28 GoEmotions labels)

  Option B (single CSV file):
    GoEmotions_Dataset/goemotions.csv
      Required column: text
      Label format: either a single 'label' / 'emotion' column, OR the 28
      GoEmotions binary one-hot emotion columns.
      Optional column: author (enables author-separated GroupShuffleSplit)

Usage:
  python text_emotion_pipeline.py
  python text_emotion_pipeline.py --data-dir path/to/GoEmotions_Dataset --top-k 8
  python text_emotion_pipeline.py --csv path/to/goemotions.csv --min-support 50
  python text_emotion_pipeline.py --predict "I am so grateful for your help today!"
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from collections import Counter
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATA_DIR = os.path.join(BASE_DIR, "GoEmotions_Dataset")
DEFAULT_OUTPUT_JSON = os.path.join(BASE_DIR, "emotion_results.json")
DEFAULT_LOGREG_MODEL = os.path.join(BASE_DIR, "emotion_logreg.joblib")
DEFAULT_NB_MODEL = os.path.join(BASE_DIR, "emotion_nb.joblib")

# Canonical GoEmotions 28-label taxonomy (index 0..27) from Demszky et al. (2020)
CANONICAL_EMOTIONS: List[str] = [
    "admiration",
    "amusement",
    "anger",
    "annoyance",
    "approval",
    "caring",
    "confusion",
    "curiosity",
    "desire",
    "disappointment",
    "disapproval",
    "disgust",
    "embarrassment",
    "excitement",
    "fear",
    "gratitude",
    "grief",
    "joy",
    "love",
    "nervousness",
    "optimism",
    "pride",
    "realization",
    "relief",
    "remorse",
    "sadness",
    "surprise",
    "neutral",
]


# ── Dataset loading & single-label filtering ───────────────────────────────────
def load_emotions_list(data_dir: str) -> List[str]:
    emotions_path = os.path.join(data_dir, "emotions.txt")
    if os.path.isfile(emotions_path):
        with open(emotions_path, "r", encoding="utf-8") as f:
            labels = [line.strip() for line in f if line.strip()]
        if labels:
            return labels
    return list(CANONICAL_EMOTIONS)


def normalize_text(text: str) -> str:
    return " ".join(text.strip().lower().split())


def read_goemotions_tsv(
    path: str, emotions: List[str]
) -> Tuple[List[Dict], Dict[str, int]]:
    """
    Read an official GoEmotions simplified TSV split (text \\t label_ids \\t id).
    Retains strictly single-label, non-empty rows with valid label indices.
    """
    records: List[Dict] = []
    audit = {
        "raw_rows": 0,
        "malformed_rows": 0,
        "empty_text": 0,
        "missing_label": 0,
        "multi_label_excluded": 0,
        "invalid_label_id": 0,
        "single_label_kept": 0,
    }

    n_labels = len(emotions)
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        reader = csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE)
        for row in reader:
            audit["raw_rows"] += 1
            if len(row) < 2:
                audit["malformed_rows"] += 1
                continue

            text = row[0].strip()
            raw_labels = row[1].strip()
            sample_id = row[2].strip() if len(row) >= 3 else ""

            if not text:
                audit["empty_text"] += 1
                continue
            if not raw_labels:
                audit["missing_label"] += 1
                continue

            label_parts = [p.strip() for p in raw_labels.split(",") if p.strip()]
            if len(label_parts) != 1:
                audit["multi_label_excluded"] += 1
                continue

            try:
                label_idx = int(label_parts[0])
            except ValueError:
                audit["invalid_label_id"] += 1
                continue

            if not (0 <= label_idx < n_labels):
                audit["invalid_label_id"] += 1
                continue

            records.append(
                {
                    "text": text,
                    "label": emotions[label_idx],
                    "id": sample_id,
                    "author": None,
                }
            )
            audit["single_label_kept"] += 1

    return records, audit


def read_goemotions_csv(path: str) -> Tuple[List[Dict], Dict[str, int]]:
    """
    Read a single CSV file containing GoEmotions examples.
    Supports either:
      - a single 'label' / 'emotion' column, OR
      - the 28 GoEmotions binary one-hot emotion columns.
    Preserves optional 'author' column for author-separated splitting.
    """
    records: List[Dict] = []
    audit = {
        "raw_rows": 0,
        "empty_text": 0,
        "missing_label": 0,
        "multi_label_excluded": 0,
        "single_label_kept": 0,
    }

    with open(path, "r", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError(f"CSV file has no header: {path}")

        field_map = {col.strip().lower(): col for col in reader.fieldnames}
        if "text" not in field_map:
            raise ValueError(f"CSV must contain a 'text' column. Found: {reader.fieldnames}")

        text_col = field_map["text"]
        author_col = field_map.get("author")
        id_col = field_map.get("id")

        single_label_col = field_map.get("label") or field_map.get("emotion")
        one_hot_cols = [
            (em, field_map[em]) for em in CANONICAL_EMOTIONS if em in field_map
        ]

        if not single_label_col and not one_hot_cols:
            raise ValueError(
                "CSV must contain either a 'label'/'emotion' column or GoEmotions "
                "binary emotion columns."
            )

        for row in reader:
            audit["raw_rows"] += 1
            text = (row.get(text_col) or "").strip()
            if not text:
                audit["empty_text"] += 1
                continue

            if single_label_col:
                raw_lbl = (row.get(single_label_col) or "").strip()
                if not raw_lbl:
                    audit["missing_label"] += 1
                    continue
                if "," in raw_lbl:
                    audit["multi_label_excluded"] += 1
                    continue
                label = raw_lbl.lower()
            else:
                active = []
                for em, col in one_hot_cols:
                    val = (row.get(col) or "").strip()
                    if val in {"1", "1.0", "true", "True"}:
                        active.append(em)
                if len(active) == 0:
                    audit["missing_label"] += 1
                    continue
                if len(active) > 1:
                    audit["multi_label_excluded"] += 1
                    continue
                label = active[0]

            records.append(
                {
                    "text": text,
                    "label": label,
                    "id": (row.get(id_col) or "").strip() if id_col else "",
                    "author": (row.get(author_col) or "").strip() if author_col else None,
                }
            )
            audit["single_label_kept"] += 1

    return records, audit


def deduplicate_splits(
    train: List[Dict], val: List[Dict], test: List[Dict]
) -> Tuple[List[Dict], List[Dict], List[Dict], Dict[str, int]]:
    """
    Remove exact duplicate texts (case-insensitive, whitespace-normalized)
    within each split and across splits (priority: train > val > test)
    so validation and test sets never leak text seen during training.
    """
    seen = set()
    stats = {
        "train_dups_removed": 0,
        "val_dups_or_leaks_removed": 0,
        "test_dups_or_leaks_removed": 0,
    }

    def _filter(items: List[Dict], key: str) -> List[Dict]:
        kept = []
        for item in items:
            norm = normalize_text(item["text"])
            if norm in seen:
                stats[key] += 1
                continue
            seen.add(norm)
            kept.append(item)
        return kept

    train_clean = _filter(train, "train_dups_removed")
    val_clean = _filter(val, "val_dups_or_leaks_removed")
    test_clean = _filter(test, "test_dups_or_leaks_removed")
    return train_clean, val_clean, test_clean, stats


def split_single_table(
    records: List[Dict], seed: int
) -> Tuple[List[Dict], List[Dict], List[Dict], str]:
    """
    Split a single CSV table into train / val / test (~70/15/15).
    Uses GroupShuffleSplit by 'author' if author IDs are present to prevent
    user/author overlap across splits; otherwise uses stratified random split.
    """
    has_authors = sum(1 for r in records if r.get("author")) >= len(records) * 0.9
    labels = [r["label"] for r in records]

    # Drop classes with < 3 samples before stratified splitting
    counts = Counter(labels)
    valid_labels = {lbl for lbl, c in counts.items() if c >= 3}
    records = [r for r in records if r["label"] in valid_labels]
    labels = [r["label"] for r in records]

    if has_authors:
        groups = np.array([r["author"] or f"__missing_{i}" for i, r in enumerate(records)])
        gss1 = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
        train_idx, temp_idx = next(gss1.split(records, labels, groups))
        train = [records[i] for i in train_idx]
        temp = [records[i] for i in temp_idx]
        temp_labels = [r["label"] for r in temp]
        temp_groups = np.array([r["author"] or f"__missing_{i}" for i, r in enumerate(temp)])

        gss2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=seed)
        val_rel, test_rel = next(gss2.split(temp, temp_labels, temp_groups))
        val = [temp[i] for i in val_rel]
        test = [temp[i] for i in test_rel]
        strategy = "author_grouped_70_15_15"
    else:
        train, temp = train_test_split(
            records, test_size=0.30, random_state=seed, stratify=labels
        )
        temp_labels = [r["label"] for r in temp]
        temp_counts = Counter(temp_labels)
        strat = temp_labels if min(temp_counts.values()) >= 2 else None
        val, test = train_test_split(
            temp, test_size=0.50, random_state=seed, stratify=strat
        )
        strategy = "stratified_random_70_15_15_no_author_ids"

    return train, val, test, strategy


def filter_and_subset(
    train: List[Dict],
    val: List[Dict],
    test: List[Dict],
    top_k: int,
    min_support: int,
    max_train: int,
    seed: int,
) -> Tuple[List[Dict], List[Dict], List[Dict], List[str], Dict]:
    """
    Filter label taxonomy strictly using TRAINING split counts (to avoid peeking
    at val/test distributions). Optionally cap training size for fast prototyping.
    """
    train_counts = Counter(r["label"] for r in train)
    allowed = [lbl for lbl, cnt in train_counts.most_common() if cnt >= min_support]
    if top_k > 0:
        allowed = allowed[:top_k]
    allowed_set = set(allowed)

    train_f = [r for r in train if r["label"] in allowed_set]
    val_f = [r for r in val if r["label"] in allowed_set]
    test_f = [r for r in test if r["label"] in allowed_set]

    if max_train > 0 and len(train_f) > max_train:
        train_labels = [r["label"] for r in train_f]
        train_f, _ = train_test_split(
            train_f,
            train_size=max_train,
            random_state=seed,
            stratify=train_labels if min(Counter(train_labels).values()) >= 2 else None,
        )

    # Keep alphabetical label ordering for deterministic confusion matrix indices
    labels_sorted = sorted(allowed_set)
    subset_info = {
        "top_k_requested": top_k if top_k > 0 else "all",
        "min_support_train": min_support,
        "max_train_samples": max_train if max_train > 0 else "all",
        "n_classes_retained": len(labels_sorted),
        "classes_dropped": sorted(set(train_counts.keys()) - allowed_set),
    }
    return train_f, val_f, test_f, labels_sorted, subset_info


# ── Model construction & evaluation ────────────────────────────────────────────
def build_models(seed: int) -> Dict[str, Pipeline]:
    """
    Build majority baseline + two distinct lightweight classifiers.
    TfidfVectorizer is inside every Pipeline so it is fit ONLY on X_train.
    """
    def make_tfidf() -> TfidfVectorizer:
        return TfidfVectorizer(
            lowercase=True,
            strip_accents="unicode",
            ngram_range=(1, 2),
            min_df=2,
            max_features=20000,
            sublinear_tf=True,
        )

    return {
        "majority_baseline": Pipeline(
            [
                ("clf", DummyClassifier(strategy="most_frequent")),
            ]
        ),
        "logistic_regression": Pipeline(
            [
                ("tfidf", make_tfidf()),
                (
                    "clf",
                    LogisticRegression(
                        C=1.0,
                        max_iter=1000,
                        class_weight="balanced",
                        random_state=seed,
                    ),
                ),
            ]
        ),
        "multinomial_nb": Pipeline(
            [
                ("tfidf", make_tfidf()),
                ("clf", MultinomialNB(alpha=0.5)),
            ]
        ),
    }


def top_confused_pairs(
    cm: np.ndarray, labels: List[str], limit: int = 10
) -> List[Dict]:
    pairs = []
    n = len(labels)
    for i in range(n):
        for j in range(n):
            if i == j or cm[i, j] == 0:
                continue
            pairs.append(
                {
                    "true_label": labels[i],
                    "predicted_label": labels[j],
                    "count": int(cm[i, j]),
                }
            )
    pairs.sort(key=lambda x: x["count"], reverse=True)
    return pairs[:limit]


def evaluate_split(
    model: Pipeline, X: List[str], y: List[str], labels: List[str]
) -> Dict:
    t0 = time.perf_counter()
    preds = model.predict(X)
    infer_sec = time.perf_counter() - t0

    acc = accuracy_score(y, preds)
    macro_f1 = f1_score(y, preds, labels=labels, average="macro", zero_division=0)
    weighted_f1 = f1_score(y, preds, labels=labels, average="weighted", zero_division=0)
    cm = confusion_matrix(y, preds, labels=labels)
    report = classification_report(
        y, preds, labels=labels, output_dict=True, zero_division=0
    )

    per_class = {
        lbl: {
            "precision": round(float(report[lbl]["precision"]), 4),
            "recall": round(float(report[lbl]["recall"]), 4),
            "f1": round(float(report[lbl]["f1-score"]), 4),
            "support": int(report[lbl]["support"]),
        }
        for lbl in labels
    }

    return {
        "n_samples": len(y),
        "accuracy": round(float(acc), 4),
        "accuracy_pct": round(float(acc * 100), 2),
        "macro_f1": round(float(macro_f1), 4),
        "weighted_f1": round(float(weighted_f1), 4),
        "infer_time_sec": round(float(infer_sec), 4),
        "infer_ms_per_1000": round(float(infer_sec / max(len(y), 1) * 1_000_000), 2),
        "confusion_matrix": cm.tolist(),
        "top_confused_pairs": top_confused_pairs(cm, labels, limit=10),
        "per_class": per_class,
    }


def save_artifact(
    path: str,
    model: Pipeline,
    model_name: str,
    labels: List[str],
    split_strategy: str,
    metrics: Dict,
) -> float:
    artifact = {
        "task": "text_emotion",
        "dataset": "GoEmotions (single-label subset)",
        "model_name": model_name,
        "model": model,
        "labels": labels,
        "split_strategy": split_strategy,
        "test_accuracy": metrics["accuracy"],
        "test_macro_f1": metrics["macro_f1"],
    }
    joblib.dump(artifact, path)
    return round(os.path.getsize(path) / 1024.0, 2)


def print_missing_data_help(data_dir: str) -> None:
    print(f"\nGoEmotions dataset not found at: {data_dir}")
    print("\nPlace either of the following in that folder and re-run:")
    print("  Option A (recommended — official GoEmotions simplified splits):")
    print(f"    {os.path.join(data_dir, 'train.tsv')}")
    print(f"    {os.path.join(data_dir, 'dev.tsv')}")
    print(f"    {os.path.join(data_dir, 'test.tsv')}")
    print(f"    {os.path.join(data_dir, 'emotions.txt')}  (optional)")
    print("  Source: https://github.com/google-research/google-research/tree/master/goemotions/data")
    print("\n  Option B (single CSV file with 'text' + 'label' or 28 one-hot columns):")
    print(f"    python text_emotion_pipeline.py --csv path/to/goemotions.csv")


def predict_single(text: str, model_path: str) -> None:
    if not os.path.isfile(model_path):
        raise FileNotFoundError(
            f"Saved model not found: {model_path}. Run training first."
        )
    artifact = joblib.load(model_path)
    pipe: Pipeline = artifact["model"]
    pred = pipe.predict([text])[0]
    print(f"\nText:       {text}")
    print(f"Model:      {artifact['model_name']}")
    print(f"Prediction: {pred}")
    if hasattr(pipe, "predict_proba"):
        probs = pipe.predict_proba([text])[0]
        classes = pipe.classes_
        top_idx = np.argsort(probs)[::-1][:5]
        print("Top probabilities:")
        for idx in top_idx:
            print(f"  {classes[idx]:<15s} {probs[idx] * 100:5.2f}%")


# ── Main ───────────────────────────────────────────────────────────────────────
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="GoEmotions single-label text emotion pipeline (two lightweight classifiers)."
    )
    parser.add_argument("--data-dir", default=DEFAULT_DATA_DIR, help="Folder with train.tsv/dev.tsv/test.tsv")
    parser.add_argument("--csv", default="", help="Optional single CSV file path instead of TSV splits")
    parser.add_argument("--output-json", default=DEFAULT_OUTPUT_JSON, help="Output JSON results path")
    parser.add_argument("--top-k", type=int, default=0, help="Keep only top-K most frequent train classes (0 = all)")
    parser.add_argument("--min-support", type=int, default=1, help="Minimum train samples required to keep a class")
    parser.add_argument("--max-train", type=int, default=0, help="Optional cap on train samples for fast subset runs (0 = all)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument("--predict", default="", help="Run single-text prediction with a saved model")
    parser.add_argument("--model-path", default=DEFAULT_LOGREG_MODEL, help="Model joblib path for --predict")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.predict:
        predict_single(args.predict, args.model_path)
        return

    # 1. Load dataset
    if args.csv:
        if not os.path.isfile(args.csv):
            raise FileNotFoundError(f"CSV file not found: {args.csv}")
        records, csv_audit = read_goemotions_csv(args.csv)
        train, val, test, split_strategy = split_single_table(records, args.seed)
        load_audit = {"csv": csv_audit}
        dataset_source = os.path.basename(args.csv)
    else:
        train_path = os.path.join(args.data_dir, "train.tsv")
        dev_path = os.path.join(args.data_dir, "dev.tsv")
        test_path = os.path.join(args.data_dir, "test.tsv")
        if not all(os.path.isfile(p) for p in (train_path, dev_path, test_path)):
            print_missing_data_help(args.data_dir)
            raise SystemExit(1)

        emotions = load_emotions_list(args.data_dir)
        train, train_audit = read_goemotions_tsv(train_path, emotions)
        val, val_audit = read_goemotions_tsv(dev_path, emotions)
        test, test_audit = read_goemotions_tsv(test_path, emotions)
        split_strategy = "official_goemotions_train_dev_test_splits"
        load_audit = {"train": train_audit, "dev": val_audit, "test": test_audit}
        dataset_source = "official_simplified_tsv"

    # 2. Deduplicate strictly across splits (train > val > test)
    train, val, test, dedup_stats = deduplicate_splits(train, val, test)

    # 3. Apply documented single-label subset filtering using ONLY train counts
    train, val, test, labels, subset_info = filter_and_subset(
        train,
        val,
        test,
        top_k=args.top_k,
        min_support=args.min_support,
        max_train=args.max_train,
        seed=args.seed,
    )

    if len(train) == 0 or len(val) == 0 or len(test) == 0 or len(labels) < 2:
        raise ValueError(
            "Filtered dataset is too small. Check input files and --top-k/--min-support flags."
        )

    X_train = [r["text"] for r in train]
    y_train = [r["label"] for r in train]
    X_val = [r["text"] for r in val]
    y_val = [r["label"] for r in val]
    X_test = [r["text"] for r in test]
    y_test = [r["label"] for r in test]

    print("=" * 72)
    print("GoEmotions Single-Label Text Emotion Pipeline")
    print("=" * 72)
    print(f"Dataset source : {dataset_source}")
    print(f"Split strategy : {split_strategy}")
    print(f"Classes ({len(labels):2d})  : {', '.join(labels)}")
    print(f"Split sizes    : train={len(X_train)} | dev={len(X_val)} | test={len(X_test)}")
    print(f"Dedup stats    : {dedup_stats}")

    # 4. Train & evaluate baseline + two lightweight classifiers
    models = build_models(args.seed)
    results_models: Dict[str, Dict] = {}
    saved_paths = {
        "logistic_regression": DEFAULT_LOGREG_MODEL,
        "multinomial_nb": DEFAULT_NB_MODEL,
    }

    print("\n--- Results (within-task only; no cross-task comparison) ---")
    header = f"{'Model':<22} {'Val Acc':>8} {'Val F1':>8} {'Test Acc':>9} {'Test F1':>8} {'Train(s)':>9} {'Size(KB)':>9}"
    print(header)
    print("-" * len(header))

    for name, pipe in models.items():
        t0 = time.perf_counter()
        pipe.fit(X_train, y_train)
        train_sec = round(time.perf_counter() - t0, 3)

        train_metrics = evaluate_split(pipe, X_train, y_train, labels)
        val_metrics = evaluate_split(pipe, X_val, y_val, labels)
        test_metrics = evaluate_split(pipe, X_test, y_test, labels)

        size_kb = None
        if name in saved_paths:
            size_kb = save_artifact(
                saved_paths[name], pipe, name, labels, split_strategy, test_metrics
            )

        results_models[name] = {
            "train_time_sec": train_sec,
            "model_size_kb": size_kb,
            "train_summary": {
                "accuracy": train_metrics["accuracy"],
                "macro_f1": train_metrics["macro_f1"],
            },
            "validation": val_metrics,
            "test": test_metrics,
        }

        size_str = f"{size_kb:9.1f}" if size_kb is not None else f"{'—':>9}"
        print(
            f"{name:<22} "
            f"{val_metrics['accuracy_pct']:7.2f}% "
            f"{val_metrics['macro_f1']:8.4f} "
            f"{test_metrics['accuracy_pct']:8.2f}% "
            f"{test_metrics['macro_f1']:8.4f} "
            f"{train_sec:9.3f} "
            f"{size_str}"
        )

    # 5. Build sample predictions from Logistic Regression for dashboard inspection
    logreg = models["logistic_regression"]
    sample_count = min(20, len(X_test))
    sample_probs = logreg.predict_proba(X_test[:sample_count])
    sample_preds = logreg.predict(X_test[:sample_count])
    sample_classes = list(logreg.classes_)
    sample_predictions = []
    for i in range(sample_count):
        conf = float(np.max(sample_probs[i]))
        sample_predictions.append(
            {
                "text": X_test[i],
                "true_label": y_test[i],
                "predicted_label": str(sample_preds[i]),
                "confidence": round(conf, 4),
                "correct": bool(sample_preds[i] == y_test[i]),
                "top3": [
                    {"label": sample_classes[j], "prob": round(float(sample_probs[i][j]), 4)}
                    for j in np.argsort(sample_probs[i])[::-1][:3]
                ],
            }
        )

    # 6. Write JSON summary (accuracy, macro F1, confusion matrices, audit)
    output = {
        "task": "text_emotion",
        "dataset": "GoEmotions (single-label subset)",
        "dataset_source": dataset_source,
        "split_strategy": split_strategy,
        "seed": args.seed,
        "labels": labels,
        "audit": {
            "loading": load_audit,
            "deduplication": dedup_stats,
            "subset_filter": subset_info,
        },
        "class_distribution": {
            "train": dict(sorted(Counter(y_train).items())),
            "validation": dict(sorted(Counter(y_val).items())),
            "test": dict(sorted(Counter(y_test).items())),
        },
        "models": results_models,
        "sample_test_predictions_logreg": sample_predictions,
        "note": (
            "Reported metrics apply strictly to this GoEmotions single-label subset "
            "and must not be compared numerically to EEG workload or UCI HAR tasks."
        ),
    }

    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    print(f"\nSaved results -> {args.output_json}")
    print(f"Saved models  -> {DEFAULT_LOGREG_MODEL}, {DEFAULT_NB_MODEL}")


if __name__ == "__main__":
    main()

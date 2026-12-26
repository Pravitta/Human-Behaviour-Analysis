"""
Unified Runner & Optional Local API Server for Human Behaviour Analysis Pipelines

Integrates:
  1. Pipeline 1 — Cognitive Workload (STEW EEG, run_inference.py -> results.json)
  2. Pipeline 2 — Text-Based Emotion (GoEmotions, text_emotion_pipeline.py -> emotion_results.json)

Outputs:
  - combined_dashboard.json: bundles both independent pipeline outputs side-by-side
    for dashboard.html's Overview tab. Metrics remain strictly separate per task
    (no cross-task score comparisons or multimodal fusion).

Usage:
  # Run available pipelines (or reuse existing JSONs) and build combined_dashboard.json
  python run_all_pipelines.py

  # Pass custom GoEmotions CSV or top-k subset options
  python run_all_pipelines.py --emotion-csv path/to/goemotions.csv --top-k 8

  # Build combined_dashboard.json AND serve dashboard.html with live /api/predict-emotion
  python run_all_pipelines.py --serve --port 8080

  # Skip re-running scripts and only merge existing JSONs + serve
  python run_all_pipelines.py --skip-run --serve
"""

from __future__ import annotations

import argparse
import functools
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, Optional

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STEW_DIR = os.path.join(BASE_DIR, "STEW_Dataset", "STEW Dataset")
GOEMOTIONS_DIR = os.path.join(BASE_DIR, "GoEmotions_Dataset")

COG_SCRIPT = os.path.join(BASE_DIR, "run_inference.py")
EMO_SCRIPT = os.path.join(BASE_DIR, "text_emotion_pipeline.py")

COG_JSON = os.path.join(BASE_DIR, "results.json")
EMO_JSON = os.path.join(BASE_DIR, "emotion_results.json")
COMBINED_JSON = os.path.join(BASE_DIR, "combined_dashboard.json")

EMO_MODELS = {
    "logistic_regression": os.path.join(BASE_DIR, "emotion_logreg.joblib"),
    "multinomial_nb": os.path.join(BASE_DIR, "emotion_nb.joblib"),
}


def load_json_if_exists(path: str) -> Optional[Dict[str, Any]]:
    if not os.path.isfile(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def has_stew_data() -> bool:
    if not os.path.isdir(STEW_DIR):
        return False
    return any(f.startswith("sub") and f.endswith(".txt") for f in os.listdir(STEW_DIR))


def has_goemotions_tsv() -> bool:
    return all(
        os.path.isfile(os.path.join(GOEMOTIONS_DIR, name))
        for name in ("train.tsv", "dev.tsv", "test.tsv")
    )


def run_step(cmd: list[str], label: str) -> bool:
    print(f"\n── Running {label} ──")
    print("   Command:", " ".join(cmd))
    proc = subprocess.run(cmd, cwd=BASE_DIR)
    if proc.returncode != 0:
        print(f"   WARNING: {label} exited with code {proc.returncode}")
        return False
    return True


def build_combined_json(
    cog_status: str, emo_status: str
) -> Dict[str, Any]:
    cog_data = load_json_if_exists(COG_JSON)
    emo_data = load_json_if_exists(EMO_JSON)

    combined = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "note": (
            "Independent task outputs bundled for unified viewing only. "
            "Do not compare accuracy or F1 scores across different tasks."
        ),
        "status": {
            "cognitive": {
                "available": cog_data is not None,
                "source_file": "results.json",
                "run_status": cog_status,
            },
            "emotion": {
                "available": emo_data is not None,
                "source_file": "emotion_results.json",
                "run_status": emo_status,
            },
            "activity": {
                "available": False,
                "source_file": None,
                "run_status": "not_implemented",
            },
        },
        "cognitive": cog_data,
        "emotion": emo_data,
    }

    with open(COMBINED_JSON, "w", encoding="utf-8") as f:
        json.dump(combined, f, indent=2)

    print(f"\nSaved combined dashboard bundle -> {COMBINED_JSON}")
    print(
        f"  Cognitive: {'ready' if cog_data else 'missing'} ({cog_status}) | "
        f"Emotion: {'ready' if emo_data else 'missing'} ({emo_status})"
    )
    return combined


# ── Optional local HTTP server with real /api/predict-emotion ──────────────────
_loaded_emo_models: Dict[str, Any] = {}


def get_emotion_artifact(model_key: str) -> Dict[str, Any]:
    if model_key not in EMO_MODELS:
        raise ValueError(f"Unsupported model '{model_key}'. Choose from: {list(EMO_MODELS)}")
    path = EMO_MODELS[model_key]
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Model file not found: {os.path.basename(path)}. Run text_emotion_pipeline.py first.")
    if model_key not in _loaded_emo_models:
        import joblib
        artifact = joblib.load(path)
        # Compatibility shim: LogisticRegression saved in sklearn >=1.8 omits
        # `multi_class`, which sklearn 1.5-1.7 still reads inside predict_proba().
        pipe = artifact.get("model")
        steps = getattr(pipe, "named_steps", {})
        for step in steps.values():
            if step.__class__.__name__ == "LogisticRegression" and not hasattr(step, "multi_class"):
                step.multi_class = "deprecated"
        _loaded_emo_models[model_key] = artifact
    return _loaded_emo_models[model_key]


class DashboardHandler(SimpleHTTPRequestHandler):
    def _send_json(self, code: int, payload: Dict[str, Any]) -> None:
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:
        if self.path == "/api/health":
            self._send_json(
                200,
                {
                    "ok": True,
                    "live_emotion_api": True,
                    "emotion_models_present": {
                        k: os.path.isfile(p) for k, p in EMO_MODELS.items()
                    },
                },
            )
            return
        super().do_GET()

    def do_POST(self) -> None:
        if self.path != "/api/predict-emotion":
            self._send_json(404, {"error": "Endpoint not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length).decode("utf-8")
            req = json.loads(body) if body else {}
            text = str(req.get("text", "")).strip()
            model_key = str(req.get("model", "logistic_regression")).strip()
            if not text:
                self._send_json(400, {"error": "Please enter non-empty text."})
                return

            artifact = get_emotion_artifact(model_key)
            pipe = artifact["model"]
            pred = str(pipe.predict([text])[0])
            top3 = []
            confidence = None
            if hasattr(pipe, "predict_proba"):
                import numpy as np
                probs = pipe.predict_proba([text])[0]
                classes = list(pipe.classes_)
                order = np.argsort(probs)[::-1]
                confidence = round(float(probs[order[0]]), 4)
                top3 = [
                    {"label": str(classes[i]), "prob": round(float(probs[i]), 4)}
                    for i in order[:3]
                ]

            self._send_json(
                200,
                {
                    "model": model_key,
                    "prediction": pred,
                    "confidence": confidence,
                    "top3": top3,
                },
            )
        except FileNotFoundError as exc:
            self._send_json(503, {"error": str(exc)})
        except ValueError as exc:
            self._send_json(400, {"error": str(exc)})
        except Exception as exc:
            self._send_json(500, {"error": f"Prediction failed: {exc}"})

    def log_message(self, format: str, *args: Any) -> None:
        print(f"[HTTP] {self.address_string()} - {format % args}")


def serve_dashboard(port: int) -> None:
    handler = functools.partial(DashboardHandler, directory=BASE_DIR)
    server = ThreadingHTTPServer(("127.0.0.1", port), handler)
    print(f"\nServing unified dashboard at http://localhost:{port}/dashboard.html")
    print("Live Emotion API enabled at POST /api/predict-emotion (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping server.")
    finally:
        server.server_close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Cognitive + Text Emotion pipelines and bundle results for dashboard.html."
    )
    parser.add_argument("--skip-run", action="store_true", help="Do not execute pipeline scripts; only bundle existing JSONs.")
    parser.add_argument("--emotion-csv", default="", help="Optional CSV path passed to text_emotion_pipeline.py --csv.")
    parser.add_argument("--top-k", type=int, default=0, help="Optional --top-k passed to text_emotion_pipeline.py.")
    parser.add_argument("--min-support", type=int, default=1, help="Optional --min-support passed to text_emotion_pipeline.py.")
    parser.add_argument("--max-train", type=int, default=0, help="Optional --max-train passed to text_emotion_pipeline.py.")
    parser.add_argument("--serve", action="store_true", help="Start local HTTP server with live /api/predict-emotion endpoint.")
    parser.add_argument("--port", type=int, default=8080, help="Port for --serve (default: 8080).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cog_status = "reused_existing" if os.path.isfile(COG_JSON) else "dataset_missing"
    emo_status = "reused_existing" if os.path.isfile(EMO_JSON) else "dataset_missing"

    if not args.skip_run:
        # Pipeline 1: STEW EEG
        if has_stew_data() and os.path.isfile(os.path.join(BASE_DIR, "stew_logistic_regression.joblib")):
            ok = run_step([sys.executable, COG_SCRIPT], "Pipeline 1 (STEW EEG)")
            cog_status = "executed_ok" if ok else "execution_failed"
        elif os.path.isfile(COG_JSON):
            print("\nPipeline 1 (STEW EEG): STEW_Dataset/ not found; reusing existing results.json.")
            cog_status = "reused_existing"
        else:
            print("\nPipeline 1 (STEW EEG): STEW_Dataset/ and results.json not found.")
            cog_status = "dataset_missing"

        # Pipeline 2: GoEmotions Text Emotion
        if args.emotion_csv or has_goemotions_tsv():
            emo_cmd = [sys.executable, EMO_SCRIPT]
            if args.emotion_csv:
                emo_cmd.extend(["--csv", args.emotion_csv])
            if args.top_k > 0:
                emo_cmd.extend(["--top-k", str(args.top_k)])
            if args.min_support > 1:
                emo_cmd.extend(["--min-support", str(args.min_support)])
            if args.max_train > 0:
                emo_cmd.extend(["--max-train", str(args.max_train)])
            ok = run_step(emo_cmd, "Pipeline 2 (GoEmotions Text Emotion)")
            emo_status = "executed_ok" if ok else "execution_failed"
        elif os.path.isfile(EMO_JSON):
            print("\nPipeline 2 (Text Emotion): GoEmotions_Dataset/ not found; reusing existing emotion_results.json.")
            emo_status = "reused_existing"
        else:
            print("\nPipeline 2 (Text Emotion): GoEmotions_Dataset/ and emotion_results.json not found.")
            emo_status = "dataset_missing"

    build_combined_json(cog_status, emo_status)

    if args.serve:
        serve_dashboard(args.port)


if __name__ == "__main__":
    main()

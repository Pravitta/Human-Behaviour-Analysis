"""
Unified Local Server — Human Behavior Analysis Dashboard
Serves all three independent pipelines from a single URL:
  http://localhost:8080/dashboard.html

Endpoints:
  GET  /*                    Static files (dashboard.html, results.json, activity/*, text-emotions/*)
  GET  /api/health           Server & emotion-model status
  POST /api/predict-emotion  Live text-emotion prediction (GoEmotions LR / Multinomial NB)
"""

import argparse
import functools
import json
import os
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict

# Avoid importing TensorFlow/Keras 3 inside transformers on CPU
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SEMANTIC_MODEL_ID = "SamLowe/roberta-base-go_emotions"
EMO_MODELS = {
    "logistic_regression": os.path.join(BASE_DIR, "text-emotions", "emotion_logreg.joblib"),
    "multinomial_nb": os.path.join(BASE_DIR, "text-emotions", "emotion_nb.joblib"),
}
_LOADED_EMO_MODELS: Dict[str, Any] = {}
_SEMANTIC_PIPE: Any = None
_MODEL_LOCK = threading.Lock()


def get_semantic_pipeline() -> Any:
    global _SEMANTIC_PIPE
    with _MODEL_LOCK:
        if _SEMANTIC_PIPE is None:
            from transformers import pipeline

            _SEMANTIC_PIPE = pipeline(
                "text-classification",
                model=SEMANTIC_MODEL_ID,
                framework="pt",
                top_k=None,
                device=-1,
            )
    return _SEMANTIC_PIPE


def get_emotion_artifact(model_key: str) -> Dict[str, Any]:
    if model_key not in EMO_MODELS:
        raise ValueError(f"Unsupported model '{model_key}'. Choose from: {list(EMO_MODELS)}")
    path = EMO_MODELS[model_key]
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Model file not found: {path}")
    if model_key not in _LOADED_EMO_MODELS:
        import joblib

        artifact = joblib.load(path)
        # Compatibility shim: LogisticRegression saved in sklearn >=1.8 omits
        # `multi_class`, which sklearn 1.5-1.7 reads inside predict_proba().
        pipe = artifact.get("model")
        for step in getattr(pipe, "named_steps", {}).values():
            if step.__class__.__name__ == "LogisticRegression" and not hasattr(step, "multi_class"):
                step.multi_class = "deprecated"
        _LOADED_EMO_MODELS[model_key] = artifact
    return _LOADED_EMO_MODELS[model_key]


class UnifiedHandler(SimpleHTTPRequestHandler):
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
                    "emotion_models_present": {k: os.path.isfile(p) for k, p in EMO_MODELS.items()},
                    "semantic_model": SEMANTIC_MODEL_ID,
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
            model_key = str(req.get("model", "roberta_go_emotions")).strip()
            if not text:
                self._send_json(400, {"error": "Please enter non-empty text."})
                return

            if model_key == "roberta_go_emotions":
                clf_pipe = get_semantic_pipeline()
                scores = clf_pipe(text)[0]  # sorted descending by score
                top5 = [
                    {"label": str(item["label"]), "prob": round(float(item["score"]), 4)}
                    for item in scores[:5]
                ]
                self._send_json(
                    200,
                    {
                        "model": model_key,
                        "mode": "multi_label_semantic",
                        "prediction": top5[0]["label"],
                        "confidence": top5[0]["prob"],
                        "top3": top5[:3],
                        "top5": top5,
                    },
                )
                return

            artifact = get_emotion_artifact(model_key)
            pipe = artifact["model"]
            pred = str(pipe.predict([text])[0])
            top5 = []
            confidence = None
            if hasattr(pipe, "predict_proba"):
                import numpy as np

                probs = pipe.predict_proba([text])[0]
                classes = list(pipe.classes_)
                order = np.argsort(probs)[::-1]
                confidence = round(float(probs[order[0]]), 4)
                top5 = [
                    {"label": str(classes[i]), "prob": round(float(probs[i]), 4)}
                    for i in order[:5]
                ]

            self._send_json(
                200,
                {
                    "model": model_key,
                    "mode": "single_label_tfidf",
                    "prediction": pred,
                    "confidence": confidence,
                    "top3": top5[:3],
                    "top5": top5,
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve unified Human Behavior Analysis dashboard.")
    parser.add_argument("--port", type=int, default=8080, help="Port to listen on (default: 8080)")
    args = parser.parse_args()

    handler = functools.partial(UnifiedHandler, directory=BASE_DIR)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), handler)
    print(f"Serving unified dashboard at http://localhost:{args.port}/dashboard.html")
    print("Live Emotion API enabled at POST /api/predict-emotion (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping server.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()

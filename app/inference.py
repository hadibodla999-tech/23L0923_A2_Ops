"""Local and remote (Hugging Face Space) inference for VisionGuard (23L0923)."""

from pathlib import Path

import numpy as np
import requests
from PIL import Image


def predict_local(img: Image.Image) -> tuple[str, float]:
    """Run local inference using champion_model.keras if present, else deterministic heuristic."""
    model_path = Path("models/champion_model.keras")
    arr = np.asarray(img.resize((224, 224)), dtype=np.float32) / 255.0

    if model_path.exists():
        import tensorflow as tf
        model = tf.keras.models.load_model(model_path)
        prob_ai = float(model.predict(np.expand_dims(arr, 0), verbose=0)[0][0])
    else:
        # Lightweight deterministic fallback when running without TF model artifact
        prob_ai = float(np.clip(arr.std() * 2.1, 0.05, 0.95))

    label = "AI-Generated" if prob_ai >= 0.5 else "Real"
    confidence = prob_ai if label == "AI-Generated" else (1.0 - prob_ai)
    return label, round(confidence, 4)


def predict_remote(raw_bytes: bytes, filename: str, api_url: str, api_key: str) -> tuple[str, float]:
    """Forward image to Hugging Face Space API with X-API-Key."""
    headers = {"X-API-Key": api_key} if api_key else {}
    resp = requests.post(
        api_url,
        headers=headers,
        files={"file": (filename, raw_bytes)},
        timeout=30,
    )
    resp.raise_for_status()
    data = resp.json()
    return str(data["label"]), float(data["confidence"])

"""
ModelService wraps the trained model bundle.

The original lab called joblib.load() inside predict_data(), i.e. the model was
read from disk on *every request*. Here the bundle is loaded once (at app
startup via FastAPI's lifespan hook) and kept in memory; it can be hot-swapped
with reload() without restarting the server.
"""
import threading
from pathlib import Path

import joblib
import numpy as np


class ModelNotLoadedError(RuntimeError):
    pass


class ModelService:
    def __init__(self, model_path: Path):
        self.model_path = Path(model_path)
        self._pipeline = None
        self._metadata: dict | None = None
        self._lock = threading.Lock()

    @property
    def is_loaded(self) -> bool:
        return self._pipeline is not None

    @property
    def metadata(self) -> dict:
        if self._metadata is None:
            raise ModelNotLoadedError("Model is not loaded")
        return self._metadata

    def load(self) -> None:
        bundle = joblib.load(self.model_path)
        with self._lock:  # swap atomically so in-flight requests see a consistent model
            self._pipeline = bundle["pipeline"]
            self._metadata = bundle["metadata"]

    def reload(self) -> dict:
        self.load()
        return self.metadata

    def predict(self, rows: list[list[float]]) -> list[dict]:
        """Return label, class name, confidence and per-class probabilities for each row."""
        with self._lock:
            pipeline, metadata = self._pipeline, self._metadata
        if pipeline is None or metadata is None:
            raise ModelNotLoadedError("Model is not loaded")

        X = np.asarray(rows, dtype=float)
        probas = pipeline.predict_proba(X)
        class_names = metadata["class_names"]
        ranges = metadata["feature_ranges"]
        feature_names = metadata["feature_names"]

        results = []
        for row, p in zip(X, probas):
            idx = int(np.argmax(p))
            warnings = [
                f"{name}={value} is outside training range "
                f"[{ranges[name]['min']}, {ranges[name]['max']}]"
                for name, value in zip(feature_names, row)
                if not ranges[name]["min"] <= value <= ranges[name]["max"]
            ]
            results.append(
                {
                    "label": idx,
                    "cultivar": class_names[idx],
                    "confidence": round(float(p[idx]), 4),
                    "probabilities": {c: round(float(v), 4) for c, v in zip(class_names, p)},
                    "warnings": warnings,
                }
            )
        return results

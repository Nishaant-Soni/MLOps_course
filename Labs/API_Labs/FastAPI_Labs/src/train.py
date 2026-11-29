"""
Train a StandardScaler + RandomForest pipeline on the Wine dataset and save a
single *model bundle* (pipeline + metadata) that the API loads at startup.
"""
from datetime import datetime, timezone

import joblib
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config import MODEL_PATH
from data import CLASS_NAMES, FEATURE_NAMES, load_data, split_data


def build_pipeline() -> Pipeline:
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("clf", RandomForestClassifier(n_estimators=200, max_depth=6, random_state=42)),
        ]
    )


def fit_model(X_train, y_train, X_test, y_test) -> dict:
    """Fit the pipeline, evaluate on the held-out set, and persist the bundle."""
    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    trained_at = datetime.now(timezone.utc)

    metadata = {
        "model_name": "wine-cultivar-classifier",
        "model_version": trained_at.strftime("%Y%m%d%H%M%S"),
        "trained_at": trained_at.isoformat(),
        "algorithm": "StandardScaler + RandomForestClassifier(n_estimators=200, max_depth=6)",
        "sklearn_version": sklearn.__version__,
        "feature_names": FEATURE_NAMES,
        "class_names": CLASS_NAMES,
        "n_train_samples": int(len(X_train)),
        "n_test_samples": int(len(X_test)),
        "metrics": {
            "test_accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "test_f1_macro": round(float(f1_score(y_test, y_pred, average="macro")), 4),
        },
        # Training ranges let the API warn when an input is outside what the model has seen.
        "feature_ranges": {
            name: {"min": float(X_train[:, i].min()), "max": float(X_train[:, i].max())}
            for i, name in enumerate(FEATURE_NAMES)
        },
    }

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": pipeline, "metadata": metadata}, MODEL_PATH)
    return metadata


if __name__ == "__main__":
    X, y = load_data()
    X_train, X_test, y_train, y_test = split_data(X, y)
    meta = fit_model(X_train, y_train, X_test, y_test)
    print(f"Saved model bundle to {MODEL_PATH}")
    print(f"  version       : {meta['model_version']}")
    print(f"  test accuracy : {meta['metrics']['test_accuracy']}")
    print(f"  test F1 macro : {meta['metrics']['test_f1_macro']}")

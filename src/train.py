import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.config import (
    BASELINE_DATA_PATH,
    BASELINE_METRICS_PATH,
    MODELS_DIR,
    PRODUCTION_MODEL_PATH,
    RANDOM_STATE,
    TEST_SIZE,
)
from src.evaluate import classification_metrics
from src.preprocess import build_preprocessor, split_xy
from src.registry import register_model
from src.utils import ensure_directories, save_json


def train_baseline():
    ensure_directories([MODELS_DIR])
    df = pd.read_csv(BASELINE_DATA_PATH)
    X, y = split_xy(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=260,
                    max_depth=12,
                    min_samples_split=10,
                    min_samples_leaf=4,
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                    class_weight="balanced_subsample",
                ),
            ),
        ]
    )

    pipeline.fit(X_train, y_train)
    pred = pipeline.predict(X_test)
    proba = pipeline.predict_proba(X_test)[:, 1]
    metrics = classification_metrics(y_test, pred, proba)

    artifact = {
        "pipeline": pipeline,
        "version": "v1_baseline",
        "metrics": metrics,
        "training_rows": int(len(df)),
    }
    joblib.dump(artifact, PRODUCTION_MODEL_PATH)
    save_json(BASELINE_METRICS_PATH, metrics)
    register_model("v1_baseline", metrics, "Initial baseline training", PRODUCTION_MODEL_PATH)

    print(f"Saved production model to: {PRODUCTION_MODEL_PATH}")
    print("Baseline metrics:")
    for key, value in metrics.items():
        print(f"  {key}: {value:.4f}")


if __name__ == "__main__":
    train_baseline()

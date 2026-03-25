import joblib
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.config import MODELS_DIR, RANDOM_STATE, TEST_SIZE
from src.evaluate import classification_metrics
from src.preprocess import build_preprocessor, split_xy
from src.utils import ensure_directories


def train_challenger_model(training_df: pd.DataFrame, version_name: str):
    ensure_directories([MODELS_DIR])
    X, y = split_xy(training_df)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    candidates = [
        (
            "random_forest",
            RandomForestClassifier(
                n_estimators=300,
                max_depth=14,
                min_samples_split=8,
                min_samples_leaf=3,
                random_state=RANDOM_STATE,
                n_jobs=-1,
                class_weight="balanced_subsample",
            ),
        ),
        (
            "gradient_boosting",
            GradientBoostingClassifier(
                n_estimators=180,
                learning_rate=0.06,
                max_depth=3,
                random_state=RANDOM_STATE,
            ),
        ),
    ]

    best_artifact = None
    best_f1 = -1.0

    for model_name, estimator in candidates:
        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("model", estimator),
            ]
        )
        pipeline.fit(X_train, y_train)
        pred = pipeline.predict(X_test)
        proba = pipeline.predict_proba(X_test)[:, 1]
        metrics = classification_metrics(y_test, pred, proba)

        if metrics["f1"] > best_f1:
            best_f1 = metrics["f1"]
            best_artifact = {
                "pipeline": pipeline,
                "version": version_name,
                "metrics": metrics,
                "model_name": model_name,
                "training_rows": int(len(training_df)),
            }

    artifact_path = MODELS_DIR / f"{version_name}.joblib"
    joblib.dump(best_artifact, artifact_path)
    return best_artifact, artifact_path

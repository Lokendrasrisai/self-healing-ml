import json
from pathlib import Path

import joblib
import pandas as pd

from src.config import (
    BASELINE_DATA_PATH,
    BATCHES_DIR,
    BATCH_SUMMARY_PATH,
    HEALTH_LOG_PATH,
    PRODUCTION_LOG_PATH,
    PRODUCTION_MODEL_PATH,
)
from src.evaluate import classification_metrics, compute_drift_summary
from src.preprocess import split_xy
from src.registry import register_model
from src.retrain import train_challenger_model
from src.utils import ensure_directories, load_json, save_json, utc_now


DRIFT_THRESHOLD_COUNT = 2
F1_DROP_THRESHOLD = 0.08
PROMOTION_MARGIN = 0.01
ROLLING_WINDOW_BATCHES = 3


def load_production_artifact():
    return joblib.load(PRODUCTION_MODEL_PATH)


def evaluate_pipeline(artifact, df):
    X, y = split_xy(df)
    pipeline = artifact["pipeline"]
    pred = pipeline.predict(X)
    proba = pipeline.predict_proba(X)[:, 1]
    return classification_metrics(y, pred, proba)


def process_batches():
    ensure_directories([Path(PRODUCTION_LOG_PATH).parent])

    reference_df = pd.read_csv(BASELINE_DATA_PATH)
    production_log = []
    health_rows = []
    batch_summaries = []
    rolling_frames = [reference_df.copy()]

    artifact = load_production_artifact()
    baseline_f1 = artifact["metrics"]["f1"]

    for batch_file in sorted(BATCHES_DIR.glob("batch_*.csv")):
        batch_df = pd.read_csv(batch_file)
        batch_id = int(batch_df["batch_id"].iloc[0])
        production_metrics = evaluate_pipeline(artifact, batch_df)
        drift_rows = compute_drift_summary(reference_df, batch_df)
        drift_count = sum(row["drift_flag"] for row in drift_rows)
        retrain_required = (drift_count >= DRIFT_THRESHOLD_COUNT) or (
            baseline_f1 - production_metrics["f1"] >= F1_DROP_THRESHOLD
        )

        decision = "keep_current_model"
        promoted_version = artifact["version"]
        challenger_f1 = None
        current_f1 = production_metrics["f1"]

        if retrain_required:
            rolling_frames.append(batch_df.drop(columns=["batch_id", "drift_strength", "performance_shift"], errors="ignore"))
            rolling_training_df = pd.concat(rolling_frames[-ROLLING_WINDOW_BATCHES:], ignore_index=True)
            new_version = f"v{len(load_json(Path(PRODUCTION_MODEL_PATH).parent / 'model_registry.json', {'versions': []}).get('versions', [])) + 1}_batch_{batch_id:02d}"
            challenger_artifact, challenger_path = train_challenger_model(rolling_training_df, new_version)
            challenger_eval = evaluate_pipeline(challenger_artifact, batch_df)
            challenger_f1 = challenger_eval["f1"]

            if challenger_f1 >= current_f1 + PROMOTION_MARGIN:
                artifact = challenger_artifact
                joblib.dump(challenger_artifact, PRODUCTION_MODEL_PATH)
                register_model(new_version, challenger_artifact["metrics"], f"Promoted after batch {batch_id}", challenger_path)
                decision = "promote_challenger"
                promoted_version = new_version
            else:
                decision = "retrain_but_reject_challenger"

        batch_summary = {
            "batch_id": batch_id,
            "timestamp": utc_now(),
            "active_model_version": promoted_version,
            "accuracy": round(production_metrics["accuracy"], 4),
            "f1": round(production_metrics["f1"], 4),
            "roc_auc": round(production_metrics["roc_auc"], 4),
            "drift_feature_count": int(drift_count),
            "retrain_required": bool(retrain_required),
            "decision": decision,
            "challenger_f1": round(challenger_f1, 4) if challenger_f1 is not None else None,
            "current_model_f1": round(current_f1, 4),
        }
        batch_summaries.append(batch_summary)
        production_log.append(batch_summary)

        for row in drift_rows:
            row["batch_id"] = batch_id
            health_rows.append(row)

        report_path = Path("reports") / f"batch_{batch_id:02d}_drift_report.json"
        save_json(Path(PRODUCTION_MODEL_PATH).parents[1] / report_path, drift_rows)

    pd.DataFrame(production_log).to_csv(PRODUCTION_LOG_PATH, index=False)
    pd.DataFrame(health_rows).to_csv(HEALTH_LOG_PATH, index=False)
    pd.DataFrame(batch_summaries).to_csv(BATCH_SUMMARY_PATH, index=False)

    print(f"Saved production log to: {PRODUCTION_LOG_PATH}")
    print(f"Saved drift health log to: {HEALTH_LOG_PATH}")
    print(f"Saved batch summary to: {BATCH_SUMMARY_PATH}")
    print(pd.DataFrame(batch_summaries).to_string(index=False))


if __name__ == "__main__":
    process_batches()

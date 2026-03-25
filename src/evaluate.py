from typing import Dict

import numpy as np
from scipy.stats import ks_2samp
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

from src.data_generation import NUMERIC_COLUMNS


def classification_metrics(y_true, y_pred, y_proba) -> Dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred)),
        "recall": float(recall_score(y_true, y_pred)),
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
    }


def population_stability_index(reference, current, bins: int = 10) -> float:
    reference = np.asarray(reference)
    current = np.asarray(current)
    breaks = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if len(breaks) < 3:
        return 0.0
    ref_counts, _ = np.histogram(reference, bins=breaks)
    cur_counts, _ = np.histogram(current, bins=breaks)
    ref_pct = np.clip(ref_counts / max(ref_counts.sum(), 1), 1e-6, None)
    cur_pct = np.clip(cur_counts / max(cur_counts.sum(), 1), 1e-6, None)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def compute_drift_summary(reference_df, current_df):
    rows = []
    for col in NUMERIC_COLUMNS:
        psi = population_stability_index(reference_df[col], current_df[col])
        ks_stat, p_value = ks_2samp(reference_df[col], current_df[col])
        rows.append(
            {
                "feature": col,
                "psi": round(psi, 4),
                "ks_stat": round(float(ks_stat), 4),
                "ks_p_value": round(float(p_value), 6),
                "drift_flag": int(psi >= 0.20 or p_value < 0.01),
            }
        )
    return rows

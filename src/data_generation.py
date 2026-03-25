import numpy as np
import pandas as pd

from src.config import (
    BATCHES_DIR,
    BASELINE_DATA_PATH,
    BATCH_SIZE,
    N_BATCHES,
    N_REFERENCE_ROWS,
    PROCESSED_DIR,
    RANDOM_STATE,
)
from src.utils import ensure_directories


RNG = np.random.default_rng(RANDOM_STATE)

CATEGORICAL_COLUMNS = ["device_type", "merchant_category", "region"]
NUMERIC_COLUMNS = [
    "transaction_amount",
    "account_age_days",
    "transactions_last_24h",
    "chargeback_rate_30d",
    "geo_distance_km",
    "hour_of_day",
    "merchant_risk_score",
]
TARGET_COLUMN = "is_fraud"


def _sample_categories(n_rows: int, drift_strength: float = 0.0):
    mobile_p = min(0.30 + 0.15 * drift_strength, 0.65)
    web_p = max(0.55 - 0.10 * drift_strength, 0.20)
    pos_p = 1.0 - mobile_p - web_p

    device = RNG.choice(["mobile", "web", "pos"], size=n_rows, p=[mobile_p, web_p, pos_p])

    merchant_base = np.array([0.30, 0.20, 0.15, 0.12, 0.08, 0.15])
    merchant_shift = np.array([0.00, 0.00, 0.03, -0.02, 0.08, -0.09]) * drift_strength
    merchant_probs = np.clip(merchant_base + merchant_shift, 0.02, None)
    merchant_probs = merchant_probs / merchant_probs.sum()
    merchant = RNG.choice(
        ["grocery", "electronics", "travel", "fashion", "crypto", "gaming"],
        size=n_rows,
        p=merchant_probs,
    )

    region_base = np.array([0.28, 0.22, 0.20, 0.18, 0.12])
    region_shift = np.array([0.00, -0.02, 0.03, 0.04, -0.05]) * drift_strength
    region_probs = np.clip(region_base + region_shift, 0.03, None)
    region_probs = region_probs / region_probs.sum()
    region = RNG.choice(["midwest", "south", "northeast", "west", "international"], size=n_rows, p=region_probs)

    return device, merchant, region


def _generate_frame(n_rows: int, drift_strength: float = 0.0, performance_shift: float = 0.0) -> pd.DataFrame:
    device, merchant, region = _sample_categories(n_rows, drift_strength)

    amount = RNG.lognormal(mean=3.3 + 0.08 * drift_strength, sigma=0.7 + 0.05 * drift_strength, size=n_rows)
    account_age = RNG.gamma(shape=5.5 - 0.4 * drift_strength, scale=130, size=n_rows).clip(5, None)
    txn_24h = RNG.poisson(lam=2.2 + 1.0 * drift_strength, size=n_rows)
    chargeback = RNG.beta(a=1.6 + 0.6 * drift_strength, b=25 - 3 * drift_strength, size=n_rows)
    geo_distance = RNG.gamma(shape=2.4 + 0.6 * drift_strength, scale=18 + 6 * drift_strength, size=n_rows)
    hour = RNG.integers(0, 24, size=n_rows)
    merchant_risk = RNG.normal(loc=48 + 10 * drift_strength, scale=14, size=n_rows).clip(1, 99)

    df = pd.DataFrame(
        {
            "transaction_amount": amount,
            "account_age_days": account_age,
            "transactions_last_24h": txn_24h,
            "chargeback_rate_30d": chargeback,
            "geo_distance_km": geo_distance,
            "hour_of_day": hour,
            "merchant_risk_score": merchant_risk,
            "device_type": device,
            "merchant_category": merchant,
            "region": region,
        }
    )

    is_night = ((df["hour_of_day"] <= 5) | (df["hour_of_day"] >= 22)).astype(int)
    is_mobile = (df["device_type"] == "mobile").astype(int)
    is_crypto = (df["merchant_category"] == "crypto").astype(int)
    is_gaming = (df["merchant_category"] == "gaming").astype(int)
    is_international = (df["region"] == "international").astype(int)

    # Drift can change the label function as well, making old models degrade.
    logit = (
        -5.7
        + 0.0105 * df["transaction_amount"]
        + 0.95 * df["chargeback_rate_30d"] * 10
        + 0.055 * df["geo_distance_km"]
        + 0.42 * df["transactions_last_24h"]
        + 0.018 * df["merchant_risk_score"]
        - 0.0016 * df["account_age_days"]
        + 0.40 * is_night
        + 0.33 * is_mobile
        + 1.05 * is_crypto
        + 0.48 * is_gaming
        + 0.82 * is_international
        + performance_shift * (0.45 * is_mobile + 0.75 * is_crypto + 0.30 * is_night)
    )

    probability = 1.0 / (1.0 + np.exp(-logit))
    df[TARGET_COLUMN] = RNG.binomial(1, probability)
    return df


def generate_all_data() -> None:
    ensure_directories([BATCHES_DIR, PROCESSED_DIR])

    baseline_df = _generate_frame(N_REFERENCE_ROWS, drift_strength=0.0, performance_shift=0.0)
    baseline_df.to_csv(BASELINE_DATA_PATH, index=False)

    drift_plan = [
        (0.05, 0.00),
        (0.10, 0.00),
        (0.18, 0.10),
        (0.35, 0.20),
        (0.55, 0.32),
        (0.70, 0.45),
        (0.25, 0.05),
        (0.12, 0.00),
    ]

    for batch_id in range(1, N_BATCHES + 1):
        drift_strength, performance_shift = drift_plan[batch_id - 1]
        batch_df = _generate_frame(
            BATCH_SIZE,
            drift_strength=drift_strength,
            performance_shift=performance_shift,
        )
        batch_df["batch_id"] = batch_id
        batch_df["drift_strength"] = drift_strength
        batch_df["performance_shift"] = performance_shift
        batch_path = BATCHES_DIR / f"batch_{batch_id:02d}.csv"
        batch_df.to_csv(batch_path, index=False)

    print(f"Saved baseline dataset to: {BASELINE_DATA_PATH}")
    print(f"Saved {N_BATCHES} production batches to: {BATCHES_DIR}")


if __name__ == "__main__":
    generate_all_data()

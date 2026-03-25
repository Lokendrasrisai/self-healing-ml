from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
BATCHES_DIR = DATA_DIR / "batches"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

RANDOM_STATE = 42
N_REFERENCE_ROWS = 12000
N_BATCHES = 8
BATCH_SIZE = 1800
TEST_SIZE = 0.20
VALIDATION_SIZE = 0.20

BASELINE_DATA_PATH = PROCESSED_DIR / "baseline_dataset.csv"
PRODUCTION_LOG_PATH = OUTPUTS_DIR / "production_log.csv"
HEALTH_LOG_PATH = OUTPUTS_DIR / "health_log.csv"
PRODUCTION_MODEL_PATH = MODELS_DIR / "production_model.joblib"
MODEL_REGISTRY_PATH = MODELS_DIR / "model_registry.json"
BASELINE_METRICS_PATH = OUTPUTS_DIR / "baseline_metrics.json"
BATCH_SUMMARY_PATH = OUTPUTS_DIR / "batch_summary.csv"

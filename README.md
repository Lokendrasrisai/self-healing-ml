# Self-Healing ML

Self-Healing ML is a production-style simulation that detects drift in incoming transaction-risk batches, evaluates model degradation, retrains a challenger model when health thresholds are crossed, and promotes the challenger only when it beats the active production model.

## What this project demonstrates

- baseline model training
- synthetic production batch simulation with controlled drift
- drift detection using PSI + KS test
- automatic retraining when model health degrades
- governed challenger promotion
- dashboard-level visibility into model health over time

## Folder structure

```text
self-healing-ml/
├── app/
├── data/
├── models/
├── outputs/
├── reports/
├── src/
├── README.md
└── requirements.txt
```

## Install

On macOS, use `python3` for the virtual environment command.

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Run the full project

```bash
python -m src.pipeline
streamlit run app/streamlit_app.py
```

## Run each step separately

```bash
python -m src.data_generation
python -m src.train
python -m src.monitor
streamlit run app/streamlit_app.py
```

## What files get created

### `data/processed/baseline_dataset.csv`
Reference training data.

### `data/batches/`
Incoming production-style batches with different drift levels.

### `models/production_model.joblib`
Currently active production model artifact.

### `models/model_registry.json`
Simple local registry of model versions and promotions.

### `outputs/production_log.csv`
Per-batch decisions, metrics, retraining triggers, and promotion outcomes.

### `outputs/health_log.csv`
Per-feature drift statistics.

### `reports/`
Batch-level drift reports.

## Suggested resume line

Built a self-healing ML system that monitors production batches for drift, evaluates model degradation, triggers automated retraining, and promotes improved challenger models using governed model versioning and decision logs.

## Notes

This project is intentionally built without heavy platform dependencies such as Docker, Kubernetes, MLflow servers, or cloud services so it runs smoothly on a local machine while still demonstrating the production logic recruiters care about.

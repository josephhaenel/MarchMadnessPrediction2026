# March Madness Prediction 2026

Repo-only modeling pipeline for Kaggle's March Machine Learning Mania 2026 competition. The workflow builds pre-tournament team features, trains separate men's and women's ensembles, backtests on 2022-2025, and generates a `submission.csv` for the current `SampleSubmissionStage2.csv`.

## Pipeline

1. `build_features.py`
   Reads the Kaggle CSV files, builds season-end team features through Day 132, and writes team/matchup artifacts into `artifacts/features/`.
2. `train_models.py`
   Trains three models per division:
   - `baseline_logit`
   - `full_history_xgb`
   - `rich_xgb`
   Then fits blend weights and a Platt calibrator, and writes outputs into `artifacts/models/` and `artifacts/outputs/`.
3. `predict_submission.py`
   Loads the saved bundles and writes `artifacts/outputs/submission.csv`.

## Setup

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Usage

```powershell
.\.venv\Scripts\python.exe build_features.py
.\.venv\Scripts\python.exe train_models.py
.\.venv\Scripts\python.exe predict_submission.py
```

To force GPU training for the XGBoost models:

```powershell
.\.venv\Scripts\python.exe train_models.py --device cuda
```

To let the script auto-detect CUDA and fall back to CPU if needed:

```powershell
.\.venv\Scripts\python.exe train_models.py --device auto
```

Optional flags:

```powershell
.\.venv\Scripts\python.exe train_models.py --tuning-seasons 2016,2017,2018,2019,2021 --backtest-seasons 2022,2023,2024,2025
.\.venv\Scripts\python.exe train_models.py --device cpu
.\.venv\Scripts\python.exe predict_submission.py --output submission.csv
```

## Outputs

- `artifacts/features/<division>/team_features.pkl.gz`
- `artifacts/features/<division>/train_matchups.pkl.gz`
- `artifacts/features/<division>/stage1_matchups.pkl.gz`
- `artifacts/features/<division>/stage2_matchups.pkl.gz`
- `artifacts/models/<division>/bundle.joblib`
- `artifacts/models/<division>/metrics.json`
- `artifacts/outputs/stage1_backtest_predictions_<division>.csv`
- `artifacts/outputs/submission.csv`

## Modeling Notes

- Separate men's and women's models
- Bradley-Terry team quality, Elo, conference proxies, seed features, detailed efficiency features, and men-only Massey summaries
- Stable-feature selection over rolling validation seasons
- Non-negative blend weights constrained to sum to 1
- Platt-calibrated final probabilities clipped to `[0.025, 0.975]`

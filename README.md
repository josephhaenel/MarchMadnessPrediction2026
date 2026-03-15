# March Madness Prediction 2026

Repo-only modeling pipeline for Kaggle's March Machine Learning Mania 2026 competition. The workflow builds pre-tournament team features, optionally ingests public external data, runs an Elo-first model search separately for men and women, backtests on 2022-2025, and generates a `submission.csv` for the current `SampleSubmissionStage2.csv`.

## Pipeline

1. `build_features.py`
   Reads the Kaggle CSV files, builds season-end team features through Day 132, and writes team/matchup artifacts into `artifacts/features/`.
2. `ingest_external.py`
   Downloads and caches free/public external sources into `artifacts/external/`, including NCAA team-stat tables, current NCAA NET pages, and historical CBB Ratings for men.
3. `train_models.py`
   Trains an Elo-first candidate registry per division:
   - `seed_logit`
   - `core_logit`
   - `elo_logit`
   - `elo_elastic_net`
   - `hist_gbdt`
   - `xgb_compact`
   - `xgb_public`
   - `detail_challenger`
   Then keeps the top non-redundant models, fits convex blend weights, selects the best calibrator from `none`, `platt`, and `isotonic`, and writes outputs into `artifacts/models/` and `artifacts/outputs/`.
4. `predict_submission.py`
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

To include external/public data in the feature build:

```powershell
.\.venv\Scripts\python.exe ingest_external.py --start-season 2022 --end-season 2026
.\.venv\Scripts\python.exe build_features.py --include-external
.\.venv\Scripts\python.exe train_models.py --device cuda --model-set elo_first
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
- `artifacts/external/manifest.json`
- `artifacts/external/processed/public_team_features_<division>.pkl.gz`
- `artifacts/models/<division>/bundle.joblib`
- `artifacts/models/<division>/metrics.json`
- `artifacts/outputs/stage1_backtest_predictions_<division>.csv`
- `artifacts/outputs/submission.csv`

## Modeling Notes

- Separate men's and women's models
- Kaggle-only core features plus an Elo family: base, margin, recent-form, conference-prior, and uncertainty
- Public-feature track from NCAA team stats and NET pages, plus men-only CBB Ratings
- Stable-feature selection over rolling validation seasons
- Automatic candidate leaderboard, correlation-aware model selection, and convex blending
- Calibrator search over `none`, `platt`, and `isotonic`
- Final probabilities clipped to `[0.025, 0.975]`

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from .config import DEFAULT_BACKTEST_SEASONS, DEFAULT_TUNING_SEASONS, DIVISION_CONFIGS, PROBABILITY_CLIP, PipelinePaths
from .features import DivisionFeaturePack, load_division_feature_pack
from .utils import brier_score, clip_probabilities, ensure_directories, save_json


BASE_XGB_GRID = [
    {
        "learning_rate": 0.0093,
        "subsample": 0.6,
        "colsample_bynode": 0.8,
        "num_parallel_tree": 2,
        "min_child_weight": 4,
        "max_depth": 4,
        "max_bin": 38,
        "n_estimators": 704,
    },
    {
        "learning_rate": 0.0125,
        "subsample": 0.65,
        "colsample_bynode": 0.8,
        "num_parallel_tree": 1,
        "min_child_weight": 3,
        "max_depth": 4,
        "max_bin": 48,
        "n_estimators": 580,
    },
    {
        "learning_rate": 0.0100,
        "subsample": 0.7,
        "colsample_bynode": 0.75,
        "num_parallel_tree": 2,
        "min_child_weight": 5,
        "max_depth": 3,
        "max_bin": 32,
        "n_estimators": 760,
    },
    {
        "learning_rate": 0.0085,
        "subsample": 0.6,
        "colsample_bynode": 0.9,
        "num_parallel_tree": 2,
        "min_child_weight": 4,
        "max_depth": 5,
        "max_bin": 40,
        "n_estimators": 820,
    },
]


@dataclass
class DivisionModelBundle:
    division: str
    models: dict
    feature_sets: dict[str, list[str]]
    blend_weights: dict[str, float]
    calibrator: LogisticRegression
    xgb_params: dict[str, dict]
    metrics: dict
    metadata: dict


def resolve_xgb_device(requested: str) -> str:
    normalized = requested.lower()
    if normalized not in {"auto", "cpu", "cuda"}:
        raise ValueError("device must be one of: auto, cpu, cuda")
    if normalized in {"cpu", "cuda"}:
        return normalized

    try:
        probe_x = np.random.RandomState(0).randn(32, 4)
        probe_y = (probe_x[:, 0] > 0).astype(float)
        probe = XGBRegressor(
            objective="reg:squarederror",
            booster="gbtree",
            tree_method="hist",
            grow_policy="lossguide",
            device="cuda",
            n_estimators=4,
            max_depth=2,
            learning_rate=0.2,
            random_state=0,
            n_jobs=0,
        )
        probe.fit(probe_x, probe_y)
        return "cuda"
    except Exception:
        return "cpu"


def train_all_models(
    paths: PipelinePaths,
    tuning_seasons: list[int] | None = None,
    backtest_seasons: list[int] | None = None,
    device: str = "auto",
) -> dict[str, DivisionModelBundle]:
    ensure_directories(paths.models_dir, paths.outputs_dir)
    tuning = tuning_seasons or DEFAULT_TUNING_SEASONS
    backtest = backtest_seasons or DEFAULT_BACKTEST_SEASONS
    resolved_device = resolve_xgb_device(device)

    bundles: dict[str, DivisionModelBundle] = {}
    stage1_prediction_frames = []
    for division in DIVISION_CONFIGS:
        pack = load_division_feature_pack(paths.features_dir, division)
        bundle, stage1_predictions = train_division_models(
            division=division,
            feature_pack=pack,
            current_season=int(pack.metadata["current_season"]),
            tuning_seasons=tuning,
            backtest_seasons=backtest,
            device=resolved_device,
        )
        persist_bundle(paths.models_dir, bundle)
        stage1_predictions.to_csv(paths.outputs_dir / f"stage1_backtest_predictions_{division.lower()}.csv", index=False)
        stage1_prediction_frames.append(stage1_predictions)
        bundles[division] = bundle

    if stage1_prediction_frames:
        combined = pd.concat(stage1_prediction_frames, ignore_index=True)
        combined.to_csv(paths.outputs_dir / "stage1_backtest_predictions_all.csv", index=False)
    save_json(
        {
            "divisions": sorted(bundles),
            "tuning_seasons": tuning,
            "backtest_seasons": backtest,
            "device": resolved_device,
        },
        paths.models_dir / "train_metadata.json",
    )
    return bundles


def persist_bundle(models_dir: Path, bundle: DivisionModelBundle) -> None:
    division_dir = models_dir / bundle.division.lower()
    ensure_directories(division_dir)
    joblib.dump(
        {
            "division": bundle.division,
            "models": bundle.models,
            "feature_sets": bundle.feature_sets,
            "blend_weights": bundle.blend_weights,
            "calibrator": bundle.calibrator,
            "xgb_params": bundle.xgb_params,
            "metrics": bundle.metrics,
            "metadata": bundle.metadata,
        },
        division_dir / "bundle.joblib",
        compress=3,
    )
    save_json(bundle.metrics, division_dir / "metrics.json")
    save_json(bundle.metadata, division_dir / "metadata.json")


def load_bundle(models_dir: Path, division: str) -> dict:
    return joblib.load(models_dir / division.lower() / "bundle.joblib")


def train_division_models(
    division: str,
    feature_pack: DivisionFeaturePack,
    current_season: int,
    tuning_seasons: list[int],
    backtest_seasons: list[int],
    device: str,
) -> tuple[DivisionModelBundle, pd.DataFrame]:
    config = DIVISION_CONFIGS[division]
    train_df = feature_pack.train_matchups.copy()
    stage1_df = feature_pack.stage1_matchups.copy()

    train_df = train_df.dropna(subset=["target"]).reset_index(drop=True)
    stage1_df["target"] = stage1_df["target"].astype(float)

    baseline_features = feature_pack.feature_catalog["baseline"]
    compact_candidates = feature_pack.feature_catalog["compact"]
    rich_candidates = feature_pack.feature_catalog["rich"]

    compact_features = select_stable_features(
        train_df=train_df,
        candidate_features=compact_candidates,
        tuning_seasons=tuning_seasons,
        division=division,
        rich_only=False,
        max_features=60,
    )
    rich_features = select_stable_features(
        train_df=train_df,
        candidate_features=rich_candidates,
        tuning_seasons=tuning_seasons,
        division=division,
        rich_only=True,
        max_features=60,
    )

    compact_params = tune_xgb_params(
        train_df=train_df,
        features=compact_features,
        tuning_seasons=tuning_seasons,
        rich_only=False,
        detailed_start=config.detailed_start_season,
        device=device,
    )
    rich_params = tune_xgb_params(
        train_df=train_df,
        features=rich_features,
        tuning_seasons=tuning_seasons,
        rich_only=True,
        detailed_start=config.detailed_start_season,
        device=device,
    )

    actual_oof, stage1_backtest, benchmarks = run_backtest_predictions(
        train_df=train_df,
        stage1_df=stage1_df,
        backtest_seasons=backtest_seasons,
        detailed_start=config.detailed_start_season,
        feature_sets={
            "baseline_logit": baseline_features,
            "full_history_xgb": compact_features,
            "rich_xgb": rich_features,
        },
        xgb_params={
            "full_history_xgb": compact_params,
            "rich_xgb": rich_params,
        },
        device=device,
    )

    blend_weights = fit_blend_weights(actual_oof)
    actual_oof["blended_pred"] = blend_predictions(actual_oof, blend_weights)
    calibrator = fit_platt_calibrator(actual_oof["blended_pred"].to_numpy(), actual_oof["target"].to_numpy())
    actual_oof["calibrated_pred"] = clip_probabilities(
        calibrator.predict_proba(actual_oof[["blended_pred"]].to_numpy())[:, 1],
        *PROBABILITY_CLIP,
    )
    stage1_backtest["blended_pred"] = blend_predictions(stage1_backtest, blend_weights)
    stage1_backtest["Pred"] = clip_probabilities(
        calibrator.predict_proba(stage1_backtest[["blended_pred"]].to_numpy())[:, 1],
        *PROBABILITY_CLIP,
    )

    final_models = {
        "baseline_logit": fit_logistic_model(train_df, baseline_features),
        "full_history_xgb": fit_xgb_model(train_df, compact_features, compact_params, device=device),
        "rich_xgb": fit_xgb_model(
            train_df[train_df["Season"] >= config.detailed_start_season],
            rich_features,
            rich_params,
            device=device,
        ),
    }

    metrics = build_metrics(actual_oof, stage1_backtest, benchmarks, blend_weights)
    metadata = {
        "division": division,
        "current_season": current_season,
        "training_rows": int(len(train_df)),
        "selected_compact_features": compact_features,
        "selected_rich_features": rich_features,
        "baseline_features": baseline_features,
        "xgb_device": device,
    }
    bundle = DivisionModelBundle(
        division=division,
        models=final_models,
        feature_sets={
            "baseline_logit": baseline_features,
            "full_history_xgb": compact_features,
            "rich_xgb": rich_features,
        },
        blend_weights=blend_weights,
        calibrator=calibrator,
        xgb_params={"full_history_xgb": compact_params, "rich_xgb": rich_params},
        metrics=metrics,
        metadata=metadata,
    )
    return bundle, stage1_backtest


def select_stable_features(
    train_df: pd.DataFrame,
    candidate_features: list[str],
    tuning_seasons: list[int],
    division: str,
    rich_only: bool,
    max_features: int,
    min_features: int = 20,
) -> list[str]:
    detailed_start = DIVISION_CONFIGS[division].detailed_start_season
    season_importance_frames: list[pd.DataFrame] = []
    for season in tuning_seasons:
        train_split = train_df[train_df["Season"] < season]
        valid_split = train_df[train_df["Season"] == season]
        if rich_only:
            train_split = train_split[train_split["Season"] >= detailed_start]
            valid_split = valid_split[valid_split["Season"] >= detailed_start]
        if train_split.empty or valid_split.empty:
            continue

        params = BASE_XGB_GRID[0].copy()
        model = XGBRegressor(
            objective="reg:squarederror",
            booster="gbtree",
            tree_method="hist",
            grow_policy="lossguide",
            device="cpu",
            eval_metric="rmse",
            random_state=season,
            n_jobs=0,
            **params,
        )
        model.fit(train_split[candidate_features], train_split["target"])
        importances = pd.DataFrame(
            {
                "feature": candidate_features,
                "importance": model.feature_importances_,
                "season": season,
            }
        )
        season_importance_frames.append(importances)

    if not season_importance_frames:
        return candidate_features[:max_features]

    importance_df = pd.concat(season_importance_frames, ignore_index=True)
    summary = importance_df.groupby("feature", as_index=False).agg(
        folds_with_signal=("importance", lambda values: int(np.sum(values > 0))),
        mean_importance=("importance", "mean"),
    )
    total_folds = int(importance_df["season"].nunique())
    summary = summary.sort_values(["folds_with_signal", "mean_importance"], ascending=[False, False]).reset_index(drop=True)
    threshold = max(2, total_folds // 2)
    selected = summary[summary["folds_with_signal"] >= threshold]["feature"].tolist()
    if len(selected) < min_features:
        selected = summary.head(min(min_features, len(summary)))["feature"].tolist()
    if len(selected) > max_features:
        selected = summary.head(max_features)["feature"].tolist()
    return selected


def tune_xgb_params(
    train_df: pd.DataFrame,
    features: list[str],
    tuning_seasons: list[int],
    rich_only: bool,
    detailed_start: int,
    device: str,
) -> dict:
    best_params = BASE_XGB_GRID[0]
    best_score = float("inf")

    for params in BASE_XGB_GRID:
        fold_scores = []
        for season in tuning_seasons:
            train_split = train_df[train_df["Season"] < season]
            valid_split = train_df[train_df["Season"] == season]
            if rich_only:
                train_split = train_split[train_split["Season"] >= detailed_start]
                valid_split = valid_split[valid_split["Season"] >= detailed_start]
            if train_split.empty or valid_split.empty:
                continue

            model = XGBRegressor(
                objective="reg:squarederror",
                booster="gbtree",
                tree_method="hist",
                grow_policy="lossguide",
                device=device,
                eval_metric="rmse",
                random_state=season,
                n_jobs=0,
                **params,
            )
            model.fit(train_split[features], train_split["target"])
            booster = model.get_booster()
            if device == "cuda":
                booster.set_param({"device": "cpu"})
            predictions = clip_probabilities(
                booster.inplace_predict(valid_split[features].to_numpy(), validate_features=False),
                0.0,
                1.0,
            )
            fold_scores.append(brier_score(valid_split["target"].to_numpy(), predictions))

        if fold_scores:
            avg_score = float(np.mean(fold_scores))
            if avg_score < best_score:
                best_score = avg_score
                best_params = params.copy()
    return best_params


def run_backtest_predictions(
    train_df: pd.DataFrame,
    stage1_df: pd.DataFrame,
    backtest_seasons: list[int],
    detailed_start: int,
    feature_sets: dict[str, list[str]],
    xgb_params: dict[str, dict],
    device: str,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    actual_frames = []
    stage1_frames = []
    benchmark_frames = []

    for season in backtest_seasons:
        train_split = train_df[train_df["Season"] < season].copy()
        valid_split = train_df[train_df["Season"] == season].copy()
        stage1_split = stage1_df[stage1_df["Season"] == season].copy()
        if train_split.empty or valid_split.empty or stage1_split.empty:
            continue

        baseline_model = fit_logistic_model(train_split, feature_sets["baseline_logit"])
        compact_model = fit_xgb_model(train_split, feature_sets["full_history_xgb"], xgb_params["full_history_xgb"], device=device)
        rich_train = train_split[train_split["Season"] >= detailed_start]
        rich_model = fit_xgb_model(rich_train, feature_sets["rich_xgb"], xgb_params["rich_xgb"], device=device)

        valid_pred = valid_split[["ID", "Season", "target"]].copy()
        valid_pred["pred_baseline_logit"] = predict_model(baseline_model, valid_split, feature_sets["baseline_logit"])
        valid_pred["pred_full_history_xgb"] = predict_model(compact_model, valid_split, feature_sets["full_history_xgb"])
        valid_pred["pred_rich_xgb"] = predict_model(rich_model, valid_split, feature_sets["rich_xgb"])
        actual_frames.append(valid_pred)

        stage1_pred = stage1_split[["ID", "Season", "target", "played"]].copy()
        stage1_pred["pred_baseline_logit"] = predict_model(baseline_model, stage1_split, feature_sets["baseline_logit"])
        stage1_pred["pred_full_history_xgb"] = predict_model(compact_model, stage1_split, feature_sets["full_history_xgb"])
        stage1_pred["pred_rich_xgb"] = predict_model(rich_model, stage1_split, feature_sets["rich_xgb"])
        stage1_frames.append(stage1_pred)

        benchmark_frames.append(
            build_benchmark_predictions(
                train_split=train_split,
                valid_split=valid_split,
                rich_features=feature_sets["rich_xgb"],
                season=season,
                device=device,
            )
        )

    actual_oof = pd.concat(actual_frames, ignore_index=True)
    stage1_backtest = pd.concat(stage1_frames, ignore_index=True)
    benchmarks = summarize_benchmarks(pd.concat(benchmark_frames, ignore_index=True))
    return actual_oof, stage1_backtest, benchmarks


def fit_logistic_model(train_split: pd.DataFrame, features: list[str]) -> Pipeline:
    pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=4000, C=0.75)),
        ]
    )
    pipeline.fit(train_split[features].to_numpy(), train_split["target"].to_numpy())
    return pipeline


def fit_xgb_model(train_split: pd.DataFrame, features: list[str], params: dict, device: str) -> XGBRegressor:
    model = XGBRegressor(
        objective="reg:squarederror",
        booster="gbtree",
        tree_method="hist",
        grow_policy="lossguide",
        device=device,
        eval_metric="rmse",
        random_state=42,
        n_jobs=0,
        **params,
    )
    model.fit(train_split[features], train_split["target"])
    if device == "cuda":
        model.set_params(device="cpu")
        model.get_booster().set_param({"device": "cpu"})
    return model


def predict_model(model, frame: pd.DataFrame, features: list[str]) -> np.ndarray:
    matrix = frame[features].to_numpy()
    if isinstance(model, XGBRegressor):
        booster = model.get_booster()
        booster.set_param({"device": "cpu"})
        predictions = booster.inplace_predict(matrix, validate_features=False)
    elif hasattr(model, "predict_proba"):
        predictions = model.predict_proba(matrix)[:, 1]
    else:
        predictions = model.predict(matrix)
    return clip_probabilities(np.asarray(predictions, dtype=float), 0.0, 1.0)


def fit_blend_weights(actual_oof: pd.DataFrame) -> dict[str, float]:
    columns = ["pred_baseline_logit", "pred_full_history_xgb", "pred_rich_xgb"]
    design = actual_oof[columns].to_numpy()
    target = actual_oof["target"].to_numpy()

    def objective(weights: np.ndarray) -> float:
        predictions = design @ weights
        return float(np.mean((target - predictions) ** 2))

    result = minimize(
        objective,
        x0=np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]),
        bounds=[(0.0, 1.0)] * len(columns),
        constraints=[{"type": "eq", "fun": lambda weights: float(np.sum(weights) - 1.0)}],
        method="SLSQP",
    )
    if not result.success:
        weights = np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0])
    else:
        weights = result.x
    weights = weights / weights.sum()
    return {
        "baseline_logit": float(weights[0]),
        "full_history_xgb": float(weights[1]),
        "rich_xgb": float(weights[2]),
    }


def blend_predictions(frame: pd.DataFrame, blend_weights: dict[str, float]) -> np.ndarray:
    return (
        blend_weights["baseline_logit"] * frame["pred_baseline_logit"].to_numpy()
        + blend_weights["full_history_xgb"] * frame["pred_full_history_xgb"].to_numpy()
        + blend_weights["rich_xgb"] * frame["pred_rich_xgb"].to_numpy()
    )


def fit_platt_calibrator(blended_pred: np.ndarray, target: np.ndarray) -> LogisticRegression:
    calibrator = LogisticRegression(max_iter=1000, C=1e6)
    calibrator.fit(blended_pred.reshape(-1, 1), target)
    return calibrator


def build_benchmark_predictions(
    train_split: pd.DataFrame,
    valid_split: pd.DataFrame,
    rich_features: list[str],
    season: int,
    device: str,
) -> pd.DataFrame:
    benchmark = valid_split[["Season", "target"]].copy()
    benchmark["benchmark"] = "constant_0_5"
    benchmark["pred"] = 0.5
    frames = [benchmark]

    seed_features = [feature for feature in ["T1_seed_num", "T2_seed_num", "seed_num_diff", "seed_num_gap", "T1_seed_available", "T2_seed_available"] if feature in train_split.columns]
    if seed_features:
        seed_model = fit_logistic_model(train_split, seed_features)
        seed_frame = valid_split[["Season", "target"]].copy()
        seed_frame["benchmark"] = "seed_only_logit"
        seed_frame["pred"] = predict_model(seed_model, valid_split, seed_features)
        frames.append(seed_frame)

    winner_style_features = [
        feature
        for feature in [
            "T1_seed_num",
            "T2_seed_num",
            "seed_num_diff",
            "T1_avg_Score",
            "T1_avg_FGA",
            "T1_avg_OR",
            "T1_avg_DR",
            "T1_avg_Blk",
            "T1_avg_PF",
            "T1_avg_opponent_FGA",
            "T1_avg_opponent_Blk",
            "T1_avg_opponent_PF",
            "T1_avg_PointDiff",
            "T2_avg_Score",
            "T2_avg_FGA",
            "T2_avg_OR",
            "T2_avg_DR",
            "T2_avg_Blk",
            "T2_avg_PF",
            "T2_avg_opponent_FGA",
            "T2_avg_opponent_Blk",
            "T2_avg_opponent_PF",
            "T2_avg_PointDiff",
            "T1_elo_rating",
            "T2_elo_rating",
            "elo_rating_diff",
            "T1_team_quality",
            "T2_team_quality",
        ]
        if feature in valid_split.columns
    ]
    if winner_style_features:
        winner_train = train_split.dropna(subset=winner_style_features, how="all").copy()
        if not winner_train.empty:
            winner_style_model = fit_xgb_model(
                winner_train,
                winner_style_features,
                BASE_XGB_GRID[0],
                device=device,
            )
            winner_frame = valid_split[["Season", "target"]].copy()
            winner_frame["benchmark"] = "winner_style_xgb"
            winner_frame["pred"] = predict_model(winner_style_model, valid_split, winner_style_features)
            frames.append(winner_frame)

    output = pd.concat(frames, ignore_index=True)
    output["Season"] = season
    return output


def summarize_benchmarks(benchmark_frame: pd.DataFrame) -> dict:
    if benchmark_frame.empty:
        return {}
    summary = {}
    for benchmark, group in benchmark_frame.groupby("benchmark"):
        summary[benchmark] = brier_score(group["target"].to_numpy(), group["pred"].to_numpy())
    return summary


def calibration_table(target: np.ndarray, prediction: np.ndarray, bins: int = 10) -> list[dict]:
    frame = pd.DataFrame({"target": target, "prediction": prediction})
    frame["bin"] = pd.cut(frame["prediction"], bins=np.linspace(0.0, 1.0, bins + 1), include_lowest=True)
    table = frame.groupby("bin", observed=True).agg(
        count=("target", "size"),
        avg_prediction=("prediction", "mean"),
        avg_target=("target", "mean"),
    )
    return table.reset_index().to_dict(orient="records")


def brier_decomposition(target: np.ndarray, prediction: np.ndarray, bins: int = 10) -> dict[str, float]:
    frame = pd.DataFrame({"target": target, "prediction": prediction})
    frame["bin"] = pd.cut(frame["prediction"], bins=np.linspace(0.0, 1.0, bins + 1), include_lowest=True)
    grouped = frame.groupby("bin", observed=True)
    overall_rate = float(frame["target"].mean())
    n = len(frame)
    reliability = 0.0
    resolution = 0.0
    for _, group in grouped:
        weight = len(group) / n
        avg_pred = float(group["prediction"].mean())
        avg_target = float(group["target"].mean())
        reliability += weight * ((avg_pred - avg_target) ** 2)
        resolution += weight * ((avg_target - overall_rate) ** 2)
    uncertainty = overall_rate * (1.0 - overall_rate)
    return {
        "reliability": float(reliability),
        "resolution": float(resolution),
        "uncertainty": float(uncertainty),
    }


def build_metrics(
    actual_oof: pd.DataFrame,
    stage1_backtest: pd.DataFrame,
    benchmarks: dict,
    blend_weights: dict[str, float],
) -> dict:
    actual_score = brier_score(actual_oof["target"].to_numpy(), actual_oof["calibrated_pred"].to_numpy())
    by_season = pd.DataFrame(
        [
            {
                "Season": int(season),
                "brier": brier_score(group["target"].to_numpy(), group["calibrated_pred"].to_numpy()),
            }
            for season, group in actual_oof.groupby("Season")
        ]
    )

    stage1_played = stage1_backtest[stage1_backtest["played"] == 1].copy()
    stage1_score = brier_score(stage1_played["target"].to_numpy(), stage1_played["Pred"].to_numpy())
    return {
        "backtest_brier": float(actual_score),
        "stage1_played_brier": float(stage1_score),
        "by_season": by_season.to_dict(orient="records"),
        "blend_weights": blend_weights,
        "calibration_table": calibration_table(actual_oof["target"].to_numpy(), actual_oof["calibrated_pred"].to_numpy()),
        "brier_decomposition": brier_decomposition(actual_oof["target"].to_numpy(), actual_oof["calibrated_pred"].to_numpy()),
        "benchmarks": benchmarks,
    }


def predict_stage_frame(bundle: dict, frame: pd.DataFrame) -> pd.DataFrame:
    output = frame[["ID", "Season", "T1_TeamID", "T2_TeamID"]].copy()
    output["pred_baseline_logit"] = predict_model(
        bundle["models"]["baseline_logit"],
        frame,
        bundle["feature_sets"]["baseline_logit"],
    )
    output["pred_full_history_xgb"] = predict_model(
        bundle["models"]["full_history_xgb"],
        frame,
        bundle["feature_sets"]["full_history_xgb"],
    )
    output["pred_rich_xgb"] = predict_model(
        bundle["models"]["rich_xgb"],
        frame,
        bundle["feature_sets"]["rich_xgb"],
    )
    output["blended_pred"] = blend_predictions(output, bundle["blend_weights"])
    output["Pred"] = clip_probabilities(
        bundle["calibrator"].predict_proba(output[["blended_pred"]].to_numpy())[:, 1],
        *PROBABILITY_CLIP,
    )
    return output

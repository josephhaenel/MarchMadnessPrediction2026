from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


def _json_default(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, pd.Interval):
        return str(value)
    return str(value)


def ensure_directories(*paths: Path) -> None:
    for path in paths:
        path.mkdir(parents=True, exist_ok=True)


def save_json(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=_json_default), encoding="utf-8")


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def save_frame(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_pickle(path, compression="gzip")


def load_frame(path: Path) -> pd.DataFrame:
    return pd.read_pickle(path, compression="gzip")


def seed_to_number(seed: str | float | int | None) -> float:
    if seed is None or (isinstance(seed, float) and np.isnan(seed)):
        return np.nan
    text = str(seed)
    digits = "".join(ch for ch in text if ch.isdigit())
    if not digits:
        return np.nan
    return float(int(digits[:2]))


def invert_location(location: str) -> str:
    if location == "H":
        return "A"
    if location == "A":
        return "H"
    return "N"


def parse_submission_ids(frame: pd.DataFrame) -> pd.DataFrame:
    parsed = frame["ID"].str.split("_", expand=True)
    out = frame.copy()
    out["Season"] = parsed[0].astype(int)
    out["T1_TeamID"] = parsed[1].astype(int)
    out["T2_TeamID"] = parsed[2].astype(int)
    return out


def build_matchup_id(season: pd.Series, t1_team_id: pd.Series, t2_team_id: pd.Series) -> pd.Series:
    return season.astype(str) + "_" + t1_team_id.astype(str) + "_" + t2_team_id.astype(str)


def brier_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean((y_true - y_pred) ** 2))


def clip_probabilities(predictions: np.ndarray, low: float, high: float) -> np.ndarray:
    return np.clip(predictions, low, high)

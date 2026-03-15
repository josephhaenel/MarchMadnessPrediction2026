from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression

from .config import DIVISION_CONFIGS, PipelinePaths, RECENT_WINDOW
from .external import load_external_division_features
from .utils import (
    build_matchup_id,
    ensure_directories,
    load_frame,
    load_json,
    invert_location,
    parse_submission_ids,
    save_frame,
    save_json,
    seed_to_number,
)


COMPACT_STATS = {
    "Season": "int16",
    "DayNum": "int16",
    "WTeamID": "int32",
    "WScore": "int16",
    "LTeamID": "int32",
    "LScore": "int16",
    "WLoc": "string",
    "NumOT": "int16",
}

DETAILED_EXTRA_STATS = {
    "WFGM": "int16",
    "WFGA": "int16",
    "WFGM3": "int16",
    "WFGA3": "int16",
    "WFTM": "int16",
    "WFTA": "int16",
    "WOR": "int16",
    "WDR": "int16",
    "WAst": "int16",
    "WTO": "int16",
    "WStl": "int16",
    "WBlk": "int16",
    "WPF": "int16",
    "LFGM": "int16",
    "LFGA": "int16",
    "LFGM3": "int16",
    "LFGA3": "int16",
    "LFTM": "int16",
    "LFTA": "int16",
    "LOR": "int16",
    "LDR": "int16",
    "LAst": "int16",
    "LTO": "int16",
    "LStl": "int16",
    "LBlk": "int16",
    "LPF": "int16",
}

CONFERENCE_FEATURES = [
    "conf_nonconf_win_pct",
    "conf_nonconf_margin",
    "conf_quality_mean",
    "conf_quality_max",
    "conf_bid_count",
    "conf_champ",
]

MATCHUP_RATING_FEATURES = [
    "elo_base_neutral_win_prob",
    "elo_margin_neutral_win_prob",
    "elo_recent_neutral_win_prob",
    "elo_conf_prior_neutral_win_prob",
    "elo_mean_neutral_win_prob",
    "elo_base_neutral_spread",
    "elo_margin_neutral_spread",
    "elo_recent_neutral_spread",
    "elo_conf_prior_neutral_spread",
]


@dataclass
class DivisionFeaturePack:
    team_features: pd.DataFrame
    train_matchups: pd.DataFrame
    stage1_matchups: pd.DataFrame
    stage2_matchups: pd.DataFrame
    feature_catalog: dict
    metadata: dict


def build_features(paths: PipelinePaths, include_external: bool = False) -> dict[str, DivisionFeaturePack]:
    ensure_directories(
        paths.artifacts_dir,
        paths.features_dir,
        paths.models_dir,
        paths.outputs_dir,
        paths.external_dir,
        paths.external_raw_dir,
        paths.external_processed_dir,
    )

    stage1 = parse_submission_ids(
        pd.read_csv(paths.data_dir / "SampleSubmissionStage1.csv", dtype={"ID": "string", "Pred": "float32"})
    )
    stage2 = parse_submission_ids(
        pd.read_csv(paths.data_dir / "SampleSubmissionStage2.csv", dtype={"ID": "string", "Pred": "float32"})
    )
    current_season = int(stage2["Season"].mode().iat[0])

    output: dict[str, DivisionFeaturePack] = {}
    for code, config in DIVISION_CONFIGS.items():
        frames = load_division_frames(paths.data_dir, code)
        division_stage1 = stage1[stage1["T1_TeamID"].between(config.team_id_floor, config.team_id_ceiling)].copy()
        division_stage2 = stage2[stage2["T1_TeamID"].between(config.team_id_floor, config.team_id_ceiling)].copy()
        external_features, external_report = load_external_division_features(paths.external_processed_dir, code) if include_external else (
            pd.DataFrame(columns=["Season", "TeamID"]),
            {"available": False, "reason": "External features not requested."},
        )
        feature_pack = build_division_feature_pack(
            config=config,
            frames=frames,
            division_stage1=division_stage1,
            division_stage2=division_stage2,
            current_season=current_season,
            external_features=external_features,
            external_report=external_report,
        )
        persist_feature_pack(paths.features_dir, code, feature_pack)
        output[code] = feature_pack

    save_json(
        {
            "current_season": current_season,
            "recent_window": RECENT_WINDOW,
            "divisions": sorted(output),
            "include_external": include_external,
        },
        paths.features_dir / "build_metadata.json",
    )
    return output


def persist_feature_pack(features_dir: Path, division: str, feature_pack: DivisionFeaturePack) -> None:
    division_dir = features_dir / division.lower()
    ensure_directories(division_dir)
    save_frame(feature_pack.team_features, division_dir / "team_features.pkl.gz")
    save_frame(feature_pack.train_matchups, division_dir / "train_matchups.pkl.gz")
    save_frame(feature_pack.stage1_matchups, division_dir / "stage1_matchups.pkl.gz")
    save_frame(feature_pack.stage2_matchups, division_dir / "stage2_matchups.pkl.gz")
    save_json(feature_pack.feature_catalog, division_dir / "feature_catalog.json")
    save_json(feature_pack.metadata, division_dir / "feature_metadata.json")


def load_division_feature_pack(features_dir: Path, division: str) -> DivisionFeaturePack:
    division_dir = features_dir / division.lower()
    return DivisionFeaturePack(
        team_features=load_frame(division_dir / "team_features.pkl.gz"),
        train_matchups=load_frame(division_dir / "train_matchups.pkl.gz"),
        stage1_matchups=load_frame(division_dir / "stage1_matchups.pkl.gz"),
        stage2_matchups=load_frame(division_dir / "stage2_matchups.pkl.gz"),
        feature_catalog=load_json(division_dir / "feature_catalog.json"),
        metadata=load_json(division_dir / "feature_metadata.json"),
    )


def load_division_frames(data_dir: Path, division: str) -> dict[str, pd.DataFrame]:
    compact_dtype = COMPACT_STATS.copy()
    detailed_dtype = COMPACT_STATS | DETAILED_EXTRA_STATS

    frames = {
        "teams": pd.read_csv(data_dir / f"{division}Teams.csv"),
        "seasons": pd.read_csv(data_dir / f"{division}Seasons.csv"),
        "seeds": pd.read_csv(data_dir / f"{division}NCAATourneySeeds.csv"),
        "regular_compact": pd.read_csv(data_dir / f"{division}RegularSeasonCompactResults.csv", dtype=compact_dtype),
        "regular_detailed": pd.read_csv(data_dir / f"{division}RegularSeasonDetailedResults.csv", dtype=detailed_dtype),
        "tourney_compact": pd.read_csv(data_dir / f"{division}NCAATourneyCompactResults.csv", dtype=compact_dtype),
        "conference_games": pd.read_csv(data_dir / f"{division}ConferenceTourneyGames.csv"),
        "team_conferences": pd.read_csv(data_dir / f"{division}TeamConferences.csv"),
    }
    if division == "M":
        frames["massey"] = pd.read_csv(
            data_dir / "MMasseyOrdinals.csv",
            usecols=["Season", "RankingDayNum", "SystemName", "TeamID", "OrdinalRank"],
            dtype={
                "Season": "int16",
                "RankingDayNum": "int16",
                "SystemName": "string",
                "TeamID": "int32",
                "OrdinalRank": "int16",
            },
        )
    return frames


def build_division_feature_pack(
    config,
    frames: dict[str, pd.DataFrame],
    division_stage1: pd.DataFrame,
    division_stage2: pd.DataFrame,
    current_season: int,
    external_features: pd.DataFrame,
    external_report: dict,
) -> DivisionFeaturePack:
    compact_games = frames["regular_compact"].query("DayNum <= 132").copy()
    detailed_games = frames["regular_detailed"].query("DayNum <= 132").copy()
    validate_leakage(compact_games, detailed_games, frames.get("massey"))

    compact_long = compact_games_to_long(compact_games)
    detail_long = detailed_games_to_long(detailed_games)
    quality = compute_bradley_terry_quality(compact_games)
    compact_summary, compact_feature_names = aggregate_compact_features(compact_long)
    schedule_strength = build_schedule_strength(compact_long, quality)
    conference_features = build_conference_features(
        compact_long=compact_long,
        team_conferences=frames["team_conferences"],
        quality=quality,
        seeds=frames["seeds"],
        conference_games=frames["conference_games"],
    )
    detail_summary, detail_feature_names = aggregate_detail_features(detail_long)
    rating_family = compute_rating_family(compact_games, frames["team_conferences"])
    seed_features = build_seed_features(frames["seeds"])
    massey_features = build_massey_features(frames.get("massey")) if config.code == "M" else pd.DataFrame()

    stage_team_pool = build_stage_team_pool(division_stage1, division_stage2)
    team_features = assemble_team_features(
        config=config,
        teams=frames["teams"],
        compact_games=compact_games,
        stage_team_pool=stage_team_pool,
        compact_summary=compact_summary,
        detail_summary=detail_summary,
        quality=quality,
        rating_family=rating_family,
        schedule_strength=schedule_strength,
        conference_features=conference_features,
        seed_features=seed_features,
        massey_features=massey_features,
        external_features=external_features,
    )
    team_features, feature_groups = add_derived_team_features(
        team_features=team_features,
        division=config.code,
        compact_feature_names=compact_feature_names,
        detail_feature_names=detail_feature_names,
    )

    train_pairs = build_tournament_training_pairs(frames["tourney_compact"])
    labels = train_pairs[["ID", "target"]].copy()
    train_matchups = build_matchup_features(train_pairs, team_features, config.code)
    stage1_matchups = build_matchup_features(
        division_stage1[["ID", "Season", "T1_TeamID", "T2_TeamID"]].copy(),
        team_features,
        config.code,
    ).merge(labels, on="ID", how="left")
    stage1_matchups["played"] = stage1_matchups["target"].notna().astype(int)
    stage2_matchups = build_matchup_features(
        division_stage2[["ID", "Season", "T1_TeamID", "T2_TeamID"]].copy(),
        team_features,
        config.code,
    )
    stage2_matchups["played"] = 0

    feature_catalog = build_feature_catalog(matchup_frame=train_matchups, team_feature_groups=feature_groups)

    metadata = {
        "division": config.code,
        "label": config.label,
        "current_season": current_season,
        "train_rows": int(len(train_matchups)),
        "stage1_rows": int(len(stage1_matchups)),
        "stage2_rows": int(len(stage2_matchups)),
        "team_feature_rows": int(len(team_features)),
        "max_regular_daynum": int(compact_games["DayNum"].max()),
        "max_detailed_daynum": int(detailed_games["DayNum"].max()),
        "external_report": external_report,
    }
    return DivisionFeaturePack(
        team_features=team_features,
        train_matchups=train_matchups,
        stage1_matchups=stage1_matchups,
        stage2_matchups=stage2_matchups,
        feature_catalog=feature_catalog,
        metadata=metadata,
    )


def validate_leakage(
    compact_games: pd.DataFrame,
    detailed_games: pd.DataFrame,
    massey: pd.DataFrame | None,
) -> None:
    if compact_games["DayNum"].max() > 132:
        raise ValueError("Regular compact games exceed Selection Sunday cutoff.")
    if detailed_games["DayNum"].max() > 132:
        raise ValueError("Regular detailed games exceed Selection Sunday cutoff.")
    if massey is not None and not massey.empty and massey["RankingDayNum"].max() > 133:
        raise ValueError("Massey rankings exceed pre-tournament cutoff.")


def build_stage_team_pool(stage1: pd.DataFrame, stage2: pd.DataFrame) -> pd.DataFrame:
    team_pool = pd.concat(
        [
            stage1[["Season", "T1_TeamID"]].rename(columns={"T1_TeamID": "TeamID"}),
            stage1[["Season", "T2_TeamID"]].rename(columns={"T2_TeamID": "TeamID"}),
            stage2[["Season", "T1_TeamID"]].rename(columns={"T1_TeamID": "TeamID"}),
            stage2[["Season", "T2_TeamID"]].rename(columns={"T2_TeamID": "TeamID"}),
        ],
        ignore_index=True,
    ).drop_duplicates()
    team_pool["Season"] = team_pool["Season"].astype(int)
    team_pool["TeamID"] = team_pool["TeamID"].astype(int)
    return team_pool


def compact_games_to_long(compact_games: pd.DataFrame) -> pd.DataFrame:
    winners = compact_games.rename(
        columns={
            "WTeamID": "TeamID",
            "LTeamID": "OppTeamID",
            "WScore": "Score",
            "LScore": "OppScore",
        }
    ).copy()
    winners["Win"] = 1.0
    winners["TeamLoc"] = winners["WLoc"]

    losers = compact_games.rename(
        columns={
            "LTeamID": "TeamID",
            "WTeamID": "OppTeamID",
            "LScore": "Score",
            "WScore": "OppScore",
        }
    ).copy()
    losers["Win"] = 0.0
    losers["TeamLoc"] = losers["WLoc"].map(invert_location)

    long = pd.concat(
        [
            winners[["Season", "DayNum", "TeamID", "OppTeamID", "Score", "OppScore", "NumOT", "Win", "TeamLoc"]],
            losers[["Season", "DayNum", "TeamID", "OppTeamID", "Score", "OppScore", "NumOT", "Win", "TeamLoc"]],
        ],
        ignore_index=True,
    )
    long["PointDiff"] = long["Score"] - long["OppScore"]
    long["IsHome"] = (long["TeamLoc"] == "H").astype(float)
    long["IsAway"] = (long["TeamLoc"] == "A").astype(float)
    long["IsNeutral"] = (long["TeamLoc"] == "N").astype(float)
    long["IsCloseGame"] = (long["PointDiff"].abs() <= 5).astype(float)
    long["CloseGameWin"] = long["Win"].where(long["IsCloseGame"] == 1.0)
    long = long.sort_values(["Season", "TeamID", "DayNum", "OppTeamID"]).reset_index(drop=True)
    return add_recent_features(long, ["Win", "PointDiff"])


def detailed_games_to_long(detailed_games: pd.DataFrame) -> pd.DataFrame:
    winners = pd.DataFrame(
        {
            "Season": detailed_games["Season"],
            "DayNum": detailed_games["DayNum"],
            "TeamID": detailed_games["WTeamID"],
            "OppTeamID": detailed_games["LTeamID"],
            "Score": detailed_games["WScore"],
            "OppScore": detailed_games["LScore"],
            "FGM": detailed_games["WFGM"],
            "FGA": detailed_games["WFGA"],
            "FGM3": detailed_games["WFGM3"],
            "FGA3": detailed_games["WFGA3"],
            "FTM": detailed_games["WFTM"],
            "FTA": detailed_games["WFTA"],
            "OR": detailed_games["WOR"],
            "DR": detailed_games["WDR"],
            "Ast": detailed_games["WAst"],
            "TO": detailed_games["WTO"],
            "Stl": detailed_games["WStl"],
            "Blk": detailed_games["WBlk"],
            "PF": detailed_games["WPF"],
            "OppFGM": detailed_games["LFGM"],
            "OppFGA": detailed_games["LFGA"],
            "OppFGM3": detailed_games["LFGM3"],
            "OppFGA3": detailed_games["LFGA3"],
            "OppFTM": detailed_games["LFTM"],
            "OppFTA": detailed_games["LFTA"],
            "OppOR": detailed_games["LOR"],
            "OppDR": detailed_games["LDR"],
            "OppAst": detailed_games["LAst"],
            "OppTO": detailed_games["LTO"],
            "OppStl": detailed_games["LStl"],
            "OppBlk": detailed_games["LBlk"],
            "OppPF": detailed_games["LPF"],
        }
    )
    losers = pd.DataFrame(
        {
            "Season": detailed_games["Season"],
            "DayNum": detailed_games["DayNum"],
            "TeamID": detailed_games["LTeamID"],
            "OppTeamID": detailed_games["WTeamID"],
            "Score": detailed_games["LScore"],
            "OppScore": detailed_games["WScore"],
            "FGM": detailed_games["LFGM"],
            "FGA": detailed_games["LFGA"],
            "FGM3": detailed_games["LFGM3"],
            "FGA3": detailed_games["LFGA3"],
            "FTM": detailed_games["LFTM"],
            "FTA": detailed_games["LFTA"],
            "OR": detailed_games["LOR"],
            "DR": detailed_games["LDR"],
            "Ast": detailed_games["LAst"],
            "TO": detailed_games["LTO"],
            "Stl": detailed_games["LStl"],
            "Blk": detailed_games["LBlk"],
            "PF": detailed_games["LPF"],
            "OppFGM": detailed_games["WFGM"],
            "OppFGA": detailed_games["WFGA"],
            "OppFGM3": detailed_games["WFGM3"],
            "OppFGA3": detailed_games["WFGA3"],
            "OppFTM": detailed_games["WFTM"],
            "OppFTA": detailed_games["WFTA"],
            "OppOR": detailed_games["WOR"],
            "OppDR": detailed_games["WDR"],
            "OppAst": detailed_games["WAst"],
            "OppTO": detailed_games["WTO"],
            "OppStl": detailed_games["WStl"],
            "OppBlk": detailed_games["WBlk"],
            "OppPF": detailed_games["WPF"],
        }
    )

    long = pd.concat([winners, losers], ignore_index=True)
    long["PointDiff"] = long["Score"] - long["OppScore"]
    team_possessions = long["FGA"] - long["OR"] + long["TO"] + 0.475 * long["FTA"]
    opp_possessions = long["OppFGA"] - long["OppOR"] + long["OppTO"] + 0.475 * long["OppFTA"]
    long["Possessions"] = 0.5 * (team_possessions + opp_possessions)
    long["OffEff"] = 100.0 * long["Score"] / long["Possessions"].replace(0, np.nan)
    long["DefEff"] = 100.0 * long["OppScore"] / long["Possessions"].replace(0, np.nan)
    long["NetEff"] = long["OffEff"] - long["DefEff"]
    long["eFG"] = (long["FGM"] + 0.5 * long["FGM3"]) / long["FGA"].replace(0, np.nan)
    long["Opp_eFG"] = (long["OppFGM"] + 0.5 * long["OppFGM3"]) / long["OppFGA"].replace(0, np.nan)
    long["TOVRate"] = long["TO"] / long["Possessions"].replace(0, np.nan)
    long["ORRate"] = long["OR"] / (long["OR"] + long["OppDR"]).replace(0, np.nan)
    long["FTRate"] = long["FTA"] / long["FGA"].replace(0, np.nan)
    long["ThreeRate"] = long["FGA3"] / long["FGA"].replace(0, np.nan)
    long = long.sort_values(["Season", "TeamID", "DayNum", "OppTeamID"]).reset_index(drop=True)
    return add_recent_features(
        long,
        ["Score", "PointDiff", "OffEff", "DefEff", "NetEff", "eFG", "Opp_eFG", "TOVRate", "ORRate", "FTRate", "ThreeRate"],
    )


def add_recent_features(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    for column in columns:
        frame[f"recent_{column}"] = (
            frame.groupby(["Season", "TeamID"], sort=False)[column]
            .transform(lambda values: values.rolling(RECENT_WINDOW, min_periods=1).mean())
            .astype(float)
        )
    return frame


def aggregate_compact_features(compact_long: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    work = compact_long.copy()
    work["HomeWin"] = work["Win"].where(work["IsHome"] == 1.0)
    work["AwayWin"] = work["Win"].where(work["IsAway"] == 1.0)
    work["NeutralWin"] = work["Win"].where(work["IsNeutral"] == 1.0)

    grouped = work.groupby(["Season", "TeamID"], as_index=False)
    summary = grouped.agg(
        games_played=("Win", "size"),
        win_pct=("Win", "mean"),
        close_game_win_pct=("CloseGameWin", "mean"),
        avg_score=("Score", "mean"),
        avg_allowed=("OppScore", "mean"),
        avg_point_diff=("PointDiff", "mean"),
        avg_num_ot=("NumOT", "mean"),
        home_win_pct=("HomeWin", "mean"),
        away_win_pct=("AwayWin", "mean"),
        neutral_win_pct=("NeutralWin", "mean"),
    )

    recent = (
        work.groupby(["Season", "TeamID"], as_index=False)
        .tail(1)[["Season", "TeamID", "recent_Win", "recent_PointDiff"]]
        .rename(columns={"recent_Win": "recent_win_pct", "recent_PointDiff": "recent_point_diff"})
    )
    summary = summary.merge(recent, on=["Season", "TeamID"], how="left")
    compact_features = [column for column in summary.columns if column not in {"Season", "TeamID"}]
    return summary, compact_features


def aggregate_detail_features(detail_long: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    grouped = detail_long.groupby(["Season", "TeamID"], as_index=False)
    summary = grouped.agg(
        avg_Score=("Score", "mean"),
        avg_FGA=("FGA", "mean"),
        avg_OR=("OR", "mean"),
        avg_DR=("DR", "mean"),
        avg_Blk=("Blk", "mean"),
        avg_PF=("PF", "mean"),
        avg_opponent_FGA=("OppFGA", "mean"),
        avg_opponent_Blk=("OppBlk", "mean"),
        avg_opponent_PF=("OppPF", "mean"),
        avg_PointDiff=("PointDiff", "mean"),
        avg_possessions=("Possessions", "mean"),
        off_eff=("OffEff", "mean"),
        def_eff=("DefEff", "mean"),
        net_eff=("NetEff", "mean"),
        efg=("eFG", "mean"),
        opp_efg=("Opp_eFG", "mean"),
        tov_rate=("TOVRate", "mean"),
        or_rate=("ORRate", "mean"),
        ftr=("FTRate", "mean"),
        three_rate=("ThreeRate", "mean"),
    )
    recent = (
        detail_long.groupby(["Season", "TeamID"], as_index=False)
        .tail(1)[
            [
                "Season",
                "TeamID",
                "recent_Score",
                "recent_PointDiff",
                "recent_OffEff",
                "recent_DefEff",
                "recent_NetEff",
                "recent_eFG",
                "recent_Opp_eFG",
                "recent_TOVRate",
                "recent_ORRate",
                "recent_FTRate",
                "recent_ThreeRate",
            ]
        ]
        .rename(
            columns={
                "recent_Score": "recent_score",
                "recent_PointDiff": "recent_point_diff_detail",
                "recent_OffEff": "recent_off_eff",
                "recent_DefEff": "recent_def_eff",
                "recent_NetEff": "recent_net_eff",
                "recent_eFG": "recent_efg",
                "recent_Opp_eFG": "recent_opp_efg",
                "recent_TOVRate": "recent_tov_rate",
                "recent_ORRate": "recent_or_rate",
                "recent_FTRate": "recent_ftr",
                "recent_ThreeRate": "recent_three_rate",
            }
        )
    )
    summary = summary.merge(recent, on=["Season", "TeamID"], how="left")
    detail_features = [column for column in summary.columns if column not in {"Season", "TeamID"}]
    return summary, detail_features


def compute_bradley_terry_quality(compact_games: pd.DataFrame) -> pd.DataFrame:
    records: list[dict] = []
    for season, season_games in compact_games.groupby("Season"):
        teams = pd.Index(sorted(set(season_games["WTeamID"]).union(season_games["LTeamID"])))
        team_to_index = {team_id: idx for idx, team_id in enumerate(teams)}
        row_index: list[int] = []
        col_index: list[int] = []
        data: list[float] = []
        y = np.empty(len(season_games) * 2, dtype=np.int8)

        for idx, game in enumerate(season_games.itertuples(index=False)):
            winner_idx = team_to_index[game.WTeamID]
            loser_idx = team_to_index[game.LTeamID]
            row_index.extend([2 * idx, 2 * idx, 2 * idx + 1, 2 * idx + 1])
            col_index.extend([winner_idx, loser_idx, winner_idx, loser_idx])
            data.extend([1.0, -1.0, -1.0, 1.0])
            y[2 * idx] = 1
            y[2 * idx + 1] = 0

        design = sparse.csr_matrix((data, (row_index, col_index)), shape=(len(y), len(teams)))
        model = LogisticRegression(
            fit_intercept=False,
            solver="lbfgs",
            C=0.5,
            max_iter=500,
        )
        model.fit(design, y)
        coefs = model.coef_[0] - model.coef_[0].mean()
        records.extend(
            {"Season": int(season), "TeamID": int(team_id), "team_quality": float(coefs[idx])}
            for idx, team_id in enumerate(teams)
        )
    return pd.DataFrame.from_records(records)


def compute_rating_family(compact_games: pd.DataFrame, team_conferences: pd.DataFrame) -> pd.DataFrame:
    base_rating = 1500.0
    home_edge = 60.0
    carryover = 0.75
    team_conf_lookup = team_conferences.set_index(["Season", "TeamID"])["ConfAbbrev"].to_dict()

    base_state: dict[int, float] = {}
    margin_state: dict[int, float] = {}
    recent_state: dict[int, float] = {}
    conf_state: dict[int, float] = {}
    uncertainty_state: dict[int, float] = {}
    conference_prior: dict[str, float] = {}
    records: list[dict] = []

    for season, season_games in compact_games.sort_values(["Season", "DayNum", "WTeamID", "LTeamID"]).groupby("Season"):
        season_teams = sorted(set(season_games["WTeamID"]).union(season_games["LTeamID"]))
        season_conf = {team_id: team_conf_lookup.get((int(season), int(team_id))) for team_id in season_teams}

        base_ratings: dict[int, float] = {}
        margin_ratings: dict[int, float] = {}
        recent_ratings: dict[int, float] = {}
        conf_ratings: dict[int, float] = {}
        uncertainty_ratings: dict[int, float] = {}

        for team_id in season_teams:
            conf_name = season_conf.get(team_id)
            conf_prior = conference_prior.get(str(conf_name), base_rating)
            base_ratings[team_id] = carryover * base_state.get(team_id, base_rating) + (1.0 - carryover) * base_rating
            margin_ratings[team_id] = carryover * margin_state.get(team_id, base_rating) + (1.0 - carryover) * base_rating
            recent_ratings[team_id] = 0.65 * recent_state.get(team_id, base_rating) + 0.35 * base_rating
            conf_seed = conf_state.get(team_id)
            conf_ratings[team_id] = (0.65 * conf_seed + 0.35 * conf_prior) if conf_seed is not None else (0.45 * base_rating + 0.55 * conf_prior)
            uncertainty_ratings[team_id] = min(350.0, uncertainty_state.get(team_id, 250.0) * 0.72 + 65.0)

        for game in season_games.itertuples(index=False):
            winner = int(game.WTeamID)
            loser = int(game.LTeamID)
            location_edge = home_edge if game.WLoc == "H" else (-home_edge if game.WLoc == "A" else 0.0)
            margin = max(int(game.WScore) - int(game.LScore), 1)
            mov_multiplier = np.log1p(margin)
            recent_weight = float(np.exp((float(game.DayNum) - 132.0) / 55.0))

            base_expected = elo_expected(base_ratings[winner] + location_edge, base_ratings[loser])
            margin_expected = elo_expected(margin_ratings[winner] + location_edge, margin_ratings[loser])
            recent_expected = elo_expected(recent_ratings[winner] + location_edge, recent_ratings[loser])
            conf_expected = elo_expected(conf_ratings[winner] + location_edge, conf_ratings[loser])

            base_delta = 18.0 * (1.0 - base_expected)
            margin_delta = 20.0 * mov_multiplier * (1.0 - margin_expected)
            recent_delta = 18.0 * mov_multiplier * recent_weight * (1.0 - recent_expected)
            conf_delta = 16.0 * (1.0 - conf_expected)

            base_ratings[winner] += base_delta
            base_ratings[loser] -= base_delta
            margin_ratings[winner] += margin_delta
            margin_ratings[loser] -= margin_delta
            recent_ratings[winner] += recent_delta
            recent_ratings[loser] -= recent_delta
            conf_ratings[winner] += conf_delta
            conf_ratings[loser] -= conf_delta

            uncertainty_ratings[winner] = max(60.0, uncertainty_ratings[winner] * 0.985)
            uncertainty_ratings[loser] = max(60.0, uncertainty_ratings[loser] * 0.985)

        conference_groups: dict[str, list[float]] = {}
        for team_id, rating in conf_ratings.items():
            conf_name = season_conf.get(team_id)
            if conf_name is None or pd.isna(conf_name):
                continue
            conference_groups.setdefault(str(conf_name), []).append(float(rating))
        conference_prior = {conf_name: float(np.mean(values)) for conf_name, values in conference_groups.items()}

        for team_id in season_teams:
            base_state[team_id] = base_ratings[team_id]
            margin_state[team_id] = margin_ratings[team_id]
            recent_state[team_id] = recent_ratings[team_id]
            conf_state[team_id] = conf_ratings[team_id]
            uncertainty_state[team_id] = uncertainty_ratings[team_id]
            records.append(
                {
                    "Season": int(season),
                    "TeamID": int(team_id),
                    "elo_rating": float(base_ratings[team_id]),
                    "elo_base_rating": float(base_ratings[team_id]),
                    "elo_margin_rating": float(margin_ratings[team_id]),
                    "elo_recent_rating": float(recent_ratings[team_id]),
                    "elo_conf_prior_rating": float(conf_ratings[team_id]),
                    "elo_uncertainty": float(uncertainty_ratings[team_id]),
                }
            )
    return pd.DataFrame.from_records(records)


def elo_expected(rating_a: float, rating_b: float) -> float:
    return 1.0 / (1.0 + 10.0 ** (-(rating_a - rating_b) / 400.0))


def build_schedule_strength(compact_long: pd.DataFrame, quality: pd.DataFrame) -> pd.DataFrame:
    opp_quality = quality.rename(columns={"TeamID": "OppTeamID", "team_quality": "opp_team_quality"})
    merged = compact_long.merge(opp_quality, on=["Season", "OppTeamID"], how="left")
    summary = merged.groupby(["Season", "TeamID"], as_index=False).agg(schedule_strength=("opp_team_quality", "mean"))
    recent = (
        merged.groupby(["Season", "TeamID"], as_index=False)
        .tail(RECENT_WINDOW)[["Season", "TeamID", "opp_team_quality"]]
        .groupby(["Season", "TeamID"], as_index=False)
        .agg(recent_schedule_strength=("opp_team_quality", "mean"))
    )
    return summary.merge(recent, on=["Season", "TeamID"], how="left")


def build_conference_features(
    compact_long: pd.DataFrame,
    team_conferences: pd.DataFrame,
    quality: pd.DataFrame,
    seeds: pd.DataFrame,
    conference_games: pd.DataFrame,
) -> pd.DataFrame:
    team_conf = team_conferences.rename(columns={"ConfAbbrev": "team_conf"})
    opp_conf = team_conferences.rename(columns={"TeamID": "OppTeamID", "ConfAbbrev": "opp_conf"})
    merged = compact_long.merge(team_conf, on=["Season", "TeamID"], how="left").merge(
        opp_conf[["Season", "OppTeamID", "opp_conf"]],
        on=["Season", "OppTeamID"],
        how="left",
    )
    inter_conf = merged[merged["team_conf"].notna() & merged["opp_conf"].notna() & (merged["team_conf"] != merged["opp_conf"])].copy()
    conf_strength = inter_conf.groupby(["Season", "team_conf"], as_index=False).agg(
        conf_nonconf_win_pct=("Win", "mean"),
        conf_nonconf_margin=("PointDiff", "mean"),
    )

    quality_by_conf = team_conf.merge(quality, on=["Season", "TeamID"], how="left").groupby(["Season", "team_conf"], as_index=False).agg(
        conf_quality_mean=("team_quality", "mean"),
        conf_quality_max=("team_quality", "max"),
    )

    seeded = team_conf.merge(seeds[["Season", "TeamID"]].assign(is_seeded=1.0), on=["Season", "TeamID"], how="left")
    bid_counts = seeded.groupby(["Season", "team_conf"], as_index=False).agg(conf_bid_count=("is_seeded", "sum"))
    seed_season_counts = seeds.groupby("Season").size().rename("season_seed_count")
    bid_counts = bid_counts.merge(seed_season_counts, on="Season", how="left")
    bid_counts.loc[bid_counts["season_seed_count"].isna(), "conf_bid_count"] = np.nan
    bid_counts = bid_counts.drop(columns=["season_seed_count"])

    if conference_games.empty:
        champions = pd.DataFrame(columns=["Season", "team_conf", "conf_champion_team_id"])
    else:
        champions = (
            conference_games.sort_values(["Season", "ConfAbbrev", "DayNum", "WTeamID"])
            .groupby(["Season", "ConfAbbrev"], as_index=False)
            .tail(1)[["Season", "ConfAbbrev", "WTeamID"]]
            .rename(columns={"ConfAbbrev": "team_conf", "WTeamID": "conf_champion_team_id"})
        )

    features = team_conf.merge(conf_strength, on=["Season", "team_conf"], how="left")
    features = features.merge(quality_by_conf, on=["Season", "team_conf"], how="left")
    features = features.merge(bid_counts, on=["Season", "team_conf"], how="left")
    features = features.merge(champions, on=["Season", "team_conf"], how="left")
    features["conf_champ"] = (features["TeamID"] == features["conf_champion_team_id"]).astype(float)
    return features[["Season", "TeamID", "team_conf", *CONFERENCE_FEATURES]]


def build_seed_features(seeds: pd.DataFrame) -> pd.DataFrame:
    seed_features = seeds[["Season", "TeamID", "Seed"]].copy()
    seed_features["seed_num"] = seed_features["Seed"].map(seed_to_number)
    seed_features["seed_available"] = 1.0
    seed_features["play_in_flag"] = seed_features["Seed"].astype(str).str.endswith(("a", "b")).astype(float)
    return seed_features[["Season", "TeamID", "seed_num", "seed_available", "play_in_flag"]]


def build_massey_features(massey: pd.DataFrame | None) -> pd.DataFrame:
    if massey is None or massey.empty:
        return pd.DataFrame()
    filtered = massey.loc[massey["RankingDayNum"] <= 133].copy()
    latest_by_system = filtered.sort_values(["Season", "SystemName", "RankingDayNum"]).groupby(
        ["Season", "SystemName", "TeamID"],
        as_index=False,
    ).tail(1)
    summary = latest_by_system.groupby(["Season", "TeamID"], as_index=False).agg(
        massey_median_rank=("OrdinalRank", "median"),
        massey_best_rank=("OrdinalRank", "min"),
        massey_worst_rank=("OrdinalRank", "max"),
        massey_rank_std=("OrdinalRank", "std"),
        massey_system_count=("OrdinalRank", "size"),
    )
    summary["massey_rank_std"] = summary["massey_rank_std"].fillna(0.0)
    return summary


def assemble_team_features(
    config,
    teams: pd.DataFrame,
    compact_games: pd.DataFrame,
    stage_team_pool: pd.DataFrame,
    compact_summary: pd.DataFrame,
    detail_summary: pd.DataFrame,
    quality: pd.DataFrame,
    rating_family: pd.DataFrame,
    schedule_strength: pd.DataFrame,
    conference_features: pd.DataFrame,
    seed_features: pd.DataFrame,
    massey_features: pd.DataFrame,
    external_features: pd.DataFrame,
) -> pd.DataFrame:
    regular_teams = pd.concat(
        [
            compact_games[["Season", "WTeamID"]].rename(columns={"WTeamID": "TeamID"}),
            compact_games[["Season", "LTeamID"]].rename(columns={"LTeamID": "TeamID"}),
        ],
        ignore_index=True,
    ).drop_duplicates()
    base = pd.concat([regular_teams, stage_team_pool], ignore_index=True).drop_duplicates()
    base = base.merge(teams[["TeamID", "TeamName"]], on="TeamID", how="left")
    for frame in [
        compact_summary,
        detail_summary,
        quality,
        rating_family,
        schedule_strength,
        conference_features,
        seed_features,
        external_features,
    ]:
        if frame is not None and not frame.empty:
            base = base.merge(frame, on=["Season", "TeamID"], how="left")
    if not massey_features.empty:
        base = base.merge(massey_features, on=["Season", "TeamID"], how="left")

    base["seed_available"] = base["seed_available"].fillna(0.0)
    base["play_in_flag"] = base["play_in_flag"].fillna(0.0)
    base["rich_track_available"] = (base["Season"] >= config.detailed_start_season).astype(float)
    return base


def add_derived_team_features(
    team_features: pd.DataFrame,
    division: str,
    compact_feature_names: list[str],
    detail_feature_names: list[str],
) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    frame = team_features.copy()
    frame["net_strength"] = frame["net_eff"].fillna(frame["avg_point_diff"])
    frame["recent_net_strength"] = frame["recent_net_eff"].fillna(frame["recent_point_diff"])
    frame["seed_num"] = frame["seed_num"].astype(float)

    for base_feature in ["elo_base_rating", "elo_margin_rating", "elo_recent_rating", "elo_conf_prior_rating"]:
        adjusted_name = f"{base_feature.replace('_rating', '')}_adjusted"
        frame[adjusted_name] = frame[base_feature] + 75.0 * frame["schedule_strength"].fillna(0.0)

    frame["elo_mean_rating"] = frame[
        ["elo_base_rating", "elo_margin_rating", "elo_recent_rating", "elo_conf_prior_rating"]
    ].mean(axis=1)
    frame["elo_rating_spread"] = frame[
        ["elo_base_rating", "elo_margin_rating", "elo_recent_rating", "elo_conf_prior_rating"]
    ].std(axis=1)

    if "public_net_rank" in frame.columns:
        frame["public_net_strength"] = -frame["public_net_rank"]
    else:
        frame["public_net_strength"] = np.nan
    if "public_cbb_rating" in frame.columns:
        frame["public_cbb_rating_z"] = season_zscore(frame, "public_cbb_rating")
    else:
        frame["public_cbb_rating_z"] = np.nan

    consensus_inputs = [
        "elo_base_rating",
        "elo_margin_rating",
        "elo_recent_rating",
        "elo_conf_prior_rating",
        "net_strength",
        "schedule_strength",
    ]
    frame["consensus_rating"] = np.nanmean(
        np.column_stack([season_zscore(frame, column).to_numpy() for column in consensus_inputs]),
        axis=1,
    )

    seed_team_features = ["seed_num", "seed_available", "play_in_flag"]
    core_compact_team_features = compact_feature_names + [
        "team_quality",
        "schedule_strength",
        "recent_schedule_strength",
        *CONFERENCE_FEATURES,
        "net_strength",
        "recent_net_strength",
        "rich_track_available",
    ]
    rating_family_team_features = [
        "elo_rating",
        "elo_base_rating",
        "elo_margin_rating",
        "elo_recent_rating",
        "elo_conf_prior_rating",
        "elo_uncertainty",
        "elo_base_adjusted",
        "elo_margin_adjusted",
        "elo_recent_adjusted",
        "elo_conf_prior_adjusted",
        "elo_mean_rating",
        "elo_rating_spread",
        "consensus_rating",
    ]
    public_team_features = [column for column in frame.columns if column.startswith("public_")]
    detail_track_team_features = detail_feature_names + ["net_strength", "recent_net_strength", "consensus_rating"]
    if division == "M":
        detail_track_team_features.extend(
            [
                "massey_median_rank",
                "massey_best_rank",
                "massey_worst_rank",
                "massey_rank_std",
                "massey_system_count",
            ]
        )

    groups = {
        "seed": sorted(set(seed_team_features)),
        "baseline_current": sorted(
            set(
                seed_team_features
                + [
                    "team_quality",
                    "elo_base_rating",
                    "elo_margin_rating",
                    "elo_recent_rating",
                    "elo_conf_prior_rating",
                    "schedule_strength",
                    "net_strength",
                    "recent_net_strength",
                ]
            )
        ),
        "core_compact": sorted(set(feature for feature in core_compact_team_features if feature in frame.columns)),
        "rating_family": sorted(set(feature for feature in rating_family_team_features if feature in frame.columns)),
        "public_ratings": sorted(set(feature for feature in public_team_features if feature in frame.columns)),
        "detail_track": sorted(set(feature for feature in detail_track_team_features if feature in frame.columns)),
    }
    return frame, groups


def season_zscore(frame: pd.DataFrame, column: str) -> pd.Series:
    group = frame.groupby("Season")[column]
    mean = group.transform("mean")
    std = group.transform("std").replace(0, np.nan)
    return (frame[column] - mean) / std


def build_tournament_training_pairs(tourney_compact: pd.DataFrame) -> pd.DataFrame:
    pairs = pd.DataFrame(
        {
            "Season": tourney_compact["Season"].astype(int),
            "T1_TeamID": np.minimum(tourney_compact["WTeamID"], tourney_compact["LTeamID"]).astype(int),
            "T2_TeamID": np.maximum(tourney_compact["WTeamID"], tourney_compact["LTeamID"]).astype(int),
        }
    )
    pairs["ID"] = build_matchup_id(pairs["Season"], pairs["T1_TeamID"], pairs["T2_TeamID"])
    pairs["target"] = (tourney_compact["WTeamID"] == pairs["T1_TeamID"]).astype(float)
    pairs["played"] = 1
    return pairs


def build_matchup_features(pairs: pd.DataFrame, team_features: pd.DataFrame, division: str) -> pd.DataFrame:
    numeric_features = [
        column
        for column in team_features.columns
        if column not in {"Season", "TeamID", "TeamName", "team_conf"} and pd.api.types.is_numeric_dtype(team_features[column])
    ]

    t1_features = team_features[["Season", "TeamID"] + numeric_features].rename(
        columns={"TeamID": "T1_TeamID", **{column: f"T1_{column}" for column in numeric_features}}
    )
    t2_features = team_features[["Season", "TeamID"] + numeric_features].rename(
        columns={"TeamID": "T2_TeamID", **{column: f"T2_{column}" for column in numeric_features}}
    )

    matchup = pairs.merge(t1_features, on=["Season", "T1_TeamID"], how="left")
    matchup = matchup.merge(t2_features, on=["Season", "T2_TeamID"], how="left")
    extra_columns = {}
    for feature in numeric_features:
        diff = matchup[f"T1_{feature}"] - matchup[f"T2_{feature}"]
        extra_columns[f"{feature}_diff"] = diff
        extra_columns[f"{feature}_gap"] = diff.abs()
    extra_columns["division_flag"] = pd.Series(1.0 if division == "M" else 0.0, index=matchup.index, dtype=float)
    extra_columns["elo_base_neutral_win_prob"] = 1.0 / (1.0 + 10.0 ** (-extra_columns["elo_base_rating_diff"] / 400.0))
    extra_columns["elo_margin_neutral_win_prob"] = 1.0 / (1.0 + 10.0 ** (-extra_columns["elo_margin_rating_diff"] / 400.0))
    extra_columns["elo_recent_neutral_win_prob"] = 1.0 / (1.0 + 10.0 ** (-extra_columns["elo_recent_rating_diff"] / 400.0))
    extra_columns["elo_conf_prior_neutral_win_prob"] = 1.0 / (1.0 + 10.0 ** (-extra_columns["elo_conf_prior_rating_diff"] / 400.0))
    extra_columns["elo_mean_neutral_win_prob"] = 1.0 / (1.0 + 10.0 ** (-extra_columns["elo_mean_rating_diff"] / 400.0))
    for feature in ["elo_base_rating", "elo_margin_rating", "elo_recent_rating", "elo_conf_prior_rating"]:
        extra_columns[f"{feature.replace('_rating', '')}_neutral_spread"] = extra_columns[f"{feature}_diff"] / 25.0
    if "public_cbb_rating_diff" in extra_columns:
        extra_columns["public_cbb_implied_neutral_spread"] = extra_columns["public_cbb_rating_diff"]
    return pd.concat([matchup, pd.DataFrame(extra_columns)], axis=1)


def build_feature_catalog(matchup_frame: pd.DataFrame, team_feature_groups: dict[str, list[str]]) -> dict:
    excluded = {"ID", "Season", "T1_TeamID", "T2_TeamID", "target", "played"}
    matchup_only_groups = {
        "seed": [],
        "baseline_current": MATCHUP_RATING_FEATURES,
        "core_compact": [],
        "rating_family": MATCHUP_RATING_FEATURES + ["public_cbb_implied_neutral_spread"],
        "public_ratings": ["public_cbb_implied_neutral_spread"],
        "detail_track": [],
    }

    def expand_feature_group(team_features: list[str]) -> list[str]:
        expanded: list[str] = []
        for feature in team_features:
            for candidate in (f"T1_{feature}", f"T2_{feature}", f"{feature}_diff", f"{feature}_gap"):
                if candidate in matchup_frame.columns:
                    expanded.append(candidate)
        return expanded

    groups: dict[str, list[str]] = {}
    for group_name, team_features in team_feature_groups.items():
        expanded = expand_feature_group(team_features)
        expanded.extend(
            feature for feature in matchup_only_groups.get(group_name, []) if feature in matchup_frame.columns
        )
        groups[group_name] = sorted(set(expanded))

    all_numeric = [
        column
        for column in matchup_frame.columns
        if column not in excluded and pd.api.types.is_numeric_dtype(matchup_frame[column])
    ]
    return {
        "groups": groups,
        "all_numeric": sorted(all_numeric),
    }

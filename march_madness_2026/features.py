from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression

from .config import DIVISION_CONFIGS, PipelinePaths, RECENT_WINDOW
from .utils import (
    build_matchup_id,
    ensure_directories,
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


@dataclass
class DivisionFeaturePack:
    team_features: pd.DataFrame
    train_matchups: pd.DataFrame
    stage1_matchups: pd.DataFrame
    stage2_matchups: pd.DataFrame
    feature_catalog: dict
    metadata: dict


def build_features(paths: PipelinePaths) -> dict[str, DivisionFeaturePack]:
    ensure_directories(paths.artifacts_dir, paths.features_dir, paths.models_dir, paths.outputs_dir)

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
        feature_pack = build_division_feature_pack(
            config=config,
            frames=frames,
            division_stage1=division_stage1,
            division_stage2=division_stage2,
            current_season=current_season,
        )
        persist_feature_pack(paths.features_dir, code, feature_pack)
        output[code] = feature_pack

    save_json(
        {
            "current_season": current_season,
            "recent_window": RECENT_WINDOW,
            "divisions": sorted(output),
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
    from .utils import load_frame, load_json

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
) -> DivisionFeaturePack:
    compact_games = frames["regular_compact"].query("DayNum <= 132").copy()
    detailed_games = frames["regular_detailed"].query("DayNum <= 132").copy()
    validate_leakage(compact_games, detailed_games, frames.get("massey"))

    compact_long = compact_games_to_long(compact_games)
    detail_long = detailed_games_to_long(detailed_games)
    quality = compute_bradley_terry_quality(compact_games)
    elo = compute_elo_ratings(compact_games)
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
        elo=elo,
        schedule_strength=schedule_strength,
        conference_features=conference_features,
        seed_features=seed_features,
        massey_features=massey_features,
    )
    team_features, derived_feature_names = add_derived_team_features(team_features, config.code)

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

    compact_track = compact_feature_names + [
        "seed_num",
        "seed_available",
        "play_in_flag",
        "team_quality",
        "elo_rating",
        "schedule_strength",
        "recent_schedule_strength",
        "conf_nonconf_win_pct",
        "conf_nonconf_margin",
        "conf_quality_mean",
        "conf_quality_max",
        "conf_bid_count",
        "conf_champ",
        "net_strength",
        "recent_net_strength",
    ]
    rich_track = detail_feature_names + derived_feature_names
    if config.code == "M":
        rich_track.extend(
            [
                "massey_median_rank",
                "massey_best_rank",
                "massey_worst_rank",
                "massey_rank_std",
                "massey_system_count",
            ]
        )
    else:
        rich_track.append("consensus_rating")

    compact_track = sorted(set(compact_track))
    rich_track = sorted(set(feature for feature in rich_track if feature in team_features.columns))

    baseline_team_features = [
        "seed_num",
        "seed_available",
        "play_in_flag",
        "elo_rating",
        "team_quality",
        "schedule_strength",
        "net_strength",
        "recent_net_strength",
    ]
    feature_catalog = build_feature_catalog(
        matchup_frame=train_matchups,
        compact_team_features=compact_track,
        rich_team_features=rich_track,
        baseline_team_features=baseline_team_features,
    )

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


def compute_elo_ratings(compact_games: pd.DataFrame) -> pd.DataFrame:
    base_rating = 1500.0
    home_edge = 65.0
    k_factor = 20.0
    carryover = 0.75

    ratings: dict[int, float] = {}
    records: list[dict] = []
    for season, season_games in compact_games.sort_values(["Season", "DayNum"]).groupby("Season"):
        ratings = {team_id: carryover * value + (1.0 - carryover) * base_rating for team_id, value in ratings.items()}
        season_teams = sorted(set(season_games["WTeamID"]).union(season_games["LTeamID"]))
        for team_id in season_teams:
            ratings.setdefault(int(team_id), base_rating)

        for game in season_games.itertuples(index=False):
            winner = int(game.WTeamID)
            loser = int(game.LTeamID)
            winner_rating = ratings[winner]
            loser_rating = ratings[loser]
            location_edge = home_edge if game.WLoc == "H" else (-home_edge if game.WLoc == "A" else 0.0)
            expected_win = 1.0 / (1.0 + 10.0 ** (-(winner_rating + location_edge - loser_rating) / 400.0))
            margin = max(int(game.WScore) - int(game.LScore), 1)
            margin_multiplier = np.log(margin + 1.0) * (2.2 / (((winner_rating - loser_rating) * 0.001) + 2.2))
            rating_delta = k_factor * margin_multiplier * (1.0 - expected_win)
            ratings[winner] += rating_delta
            ratings[loser] -= rating_delta

        records.extend({"Season": int(season), "TeamID": team_id, "elo_rating": float(ratings[team_id])} for team_id in season_teams)
    return pd.DataFrame.from_records(records)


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
    return features[
        [
            "Season",
            "TeamID",
            "team_conf",
            "conf_nonconf_win_pct",
            "conf_nonconf_margin",
            "conf_quality_mean",
            "conf_quality_max",
            "conf_bid_count",
            "conf_champ",
        ]
    ]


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
    elo: pd.DataFrame,
    schedule_strength: pd.DataFrame,
    conference_features: pd.DataFrame,
    seed_features: pd.DataFrame,
    massey_features: pd.DataFrame,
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
    base = base.merge(compact_summary, on=["Season", "TeamID"], how="left")
    base = base.merge(detail_summary, on=["Season", "TeamID"], how="left")
    base = base.merge(quality, on=["Season", "TeamID"], how="left")
    base = base.merge(elo, on=["Season", "TeamID"], how="left")
    base = base.merge(schedule_strength, on=["Season", "TeamID"], how="left")
    base = base.merge(conference_features, on=["Season", "TeamID"], how="left")
    base = base.merge(seed_features, on=["Season", "TeamID"], how="left")
    if not massey_features.empty:
        base = base.merge(massey_features, on=["Season", "TeamID"], how="left")

    base["seed_available"] = base["seed_available"].fillna(0.0)
    base["play_in_flag"] = base["play_in_flag"].fillna(0.0)
    base["rich_track_available"] = (base["Season"] >= config.detailed_start_season).astype(float)
    return base


def add_derived_team_features(team_features: pd.DataFrame, division: str) -> tuple[pd.DataFrame, list[str]]:
    frame = team_features.copy()
    frame["net_strength"] = frame["net_eff"].fillna(frame["avg_point_diff"])
    frame["recent_net_strength"] = frame["recent_net_eff"].fillna(frame["recent_point_diff"])
    frame["seed_num"] = frame["seed_num"].astype(float)

    if division == "W":
        frame["consensus_rating"] = season_zscore(frame, "elo_rating")
        frame["consensus_rating"] += season_zscore(frame, "net_strength")
        frame["consensus_rating"] += season_zscore(frame, "schedule_strength")
        frame["consensus_rating"] = frame["consensus_rating"] / 3.0
    else:
        frame["consensus_rating"] = np.nan

    derived = ["net_strength", "recent_net_strength", "rich_track_available"]
    if division == "W":
        derived.append("consensus_rating")
    return frame, derived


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
    extra_columns["division"] = pd.Series(division, index=matchup.index, dtype="string")
    return pd.concat([matchup, pd.DataFrame(extra_columns)], axis=1)


def build_feature_catalog(
    matchup_frame: pd.DataFrame,
    compact_team_features: list[str],
    rich_team_features: list[str],
    baseline_team_features: list[str],
) -> dict:
    excluded = {"ID", "Season", "T1_TeamID", "T2_TeamID", "target", "played", "division"}

    def expand_feature_group(team_features: list[str]) -> list[str]:
        expanded: list[str] = []
        for feature in team_features:
            for candidate in (f"T1_{feature}", f"T2_{feature}", f"{feature}_diff", f"{feature}_gap"):
                if candidate in matchup_frame.columns:
                    expanded.append(candidate)
        return sorted(set(expanded))

    all_numeric = [
        column
        for column in matchup_frame.columns
        if column not in excluded and pd.api.types.is_numeric_dtype(matchup_frame[column])
    ]
    return {
        "baseline": expand_feature_group(baseline_team_features),
        "compact": expand_feature_group(compact_team_features),
        "rich": sorted(set(expand_feature_group(compact_team_features + rich_team_features))),
        "all_numeric": sorted(all_numeric),
    }

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass
from datetime import datetime, timezone
from io import StringIO
from pathlib import Path

import pandas as pd
import requests

from .config import DEFAULT_EXTERNAL_START_SEASON, DIVISION_CONFIGS, PipelinePaths
from .utils import ensure_directories, load_frame, load_json, save_frame, save_json


REQUEST_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/135.0.0.0 Safari/537.36",
}

NCAA_TEAM_STATS = {
    "M": [
        {"category_id": 147, "name": "scoring_margin", "value_column": "SCR MAR"},
        {"category_id": 145, "name": "scoring_offense", "value_column": "PPG"},
        {"category_id": 146, "name": "scoring_defense", "value_column": "OPP PPG"},
        {"category_id": 148, "name": "field_goal_pct", "value_column": "FG%"},
        {"category_id": 149, "name": "opp_field_goal_pct", "value_column": "OPP FG%"},
        {"category_id": 151, "name": "rebound_margin", "value_column": "REB MAR"},
        {"category_id": 152, "name": "three_point_pct", "value_column": "3FG%"},
        {"category_id": 214, "name": "blocks_per_game", "value_column": "BKPG"},
        {"category_id": 215, "name": "steals_per_game", "value_column": "STPG"},
        {"category_id": 216, "name": "assists_per_game", "value_column": "APG"},
        {"category_id": 217, "name": "turnovers_per_game", "value_column": "TOPG"},
        {"category_id": 474, "name": "assist_turnover_ratio", "value_column": "Ratio"},
    ],
    "W": [
        {"category_id": 113, "name": "scoring_margin", "value_column": "SCR MAR"},
        {"category_id": 111, "name": "scoring_offense", "value_column": "PPG"},
        {"category_id": 112, "name": "scoring_defense", "value_column": "OPP PPG"},
        {"category_id": 114, "name": "field_goal_pct", "value_column": "FG%"},
        {"category_id": 115, "name": "opp_field_goal_pct", "value_column": "OPP FG%"},
        {"category_id": 117, "name": "rebound_margin", "value_column": "Margin"},
        {"category_id": 118, "name": "three_point_pct", "value_column": "3FG%"},
        {"category_id": 218, "name": "blocks_per_game", "value_column": "BKPG"},
        {"category_id": 219, "name": "steals_per_game", "value_column": "STPG"},
        {"category_id": 220, "name": "assists_per_game", "value_column": "APG"},
        {"category_id": 472, "name": "assist_turnover_ratio", "value_column": "Ratio"},
        {"category_id": 516, "name": "turnover_margin", "value_column": "Margin"},
        {"category_id": 517, "name": "opp_three_point_pct", "value_column": "Pct"},
        {"category_id": 853, "name": "offensive_rebounds_pg", "value_column": "RPG"},
        {"category_id": 855, "name": "defensive_rebounds_pg", "value_column": "RPG"},
    ],
}

NCAA_NET_URLS = {
    "M": "https://www.ncaa.com/rankings/basketball-men/d1/ncaa-mens-basketball-net-rankings",
    "W": "https://www.ncaa.com/rankings/basketball-women/d1/ncaa-womens-basketball-net-rankings",
}

CBB_RATINGS_URL = "https://www.cbbratings.com/historical/"


@dataclass(frozen=True)
class MatchResult:
    team_id: int | None
    match_type: str
    matched_name: str | None


def ingest_external_data(
    paths: PipelinePaths,
    start_season: int | None = None,
    end_season: int | None = None,
) -> dict:
    ensure_directories(paths.external_dir, paths.external_raw_dir, paths.external_processed_dir)
    current_season = infer_current_season(paths.data_dir)
    min_season = start_season or DEFAULT_EXTERNAL_START_SEASON
    max_season = end_season or current_season

    manifest = {
        "generated_at": utc_now(),
        "start_season": min_season,
        "end_season": max_season,
        "current_season": current_season,
        "divisions": {},
    }

    for division in DIVISION_CONFIGS:
        lookup = build_team_lookup(paths.data_dir, division)
        public_frames: list[pd.DataFrame] = []
        source_rows: list[dict] = []
        unmapped_rows: list[dict] = []

        ncaa_public, ncaa_sources, ncaa_unmapped = ingest_ncaa_team_stats(
            division=division,
            lookup=lookup,
            start_season=min_season,
            end_season=max_season,
        )
        if not ncaa_public.empty:
            public_frames.append(ncaa_public)
        source_rows.extend(ncaa_sources)
        unmapped_rows.extend(ncaa_unmapped)

        net_public, net_sources, net_unmapped = ingest_current_net_rankings(
            division=division,
            lookup=lookup,
            season=current_season,
        )
        if not net_public.empty:
            public_frames.append(net_public)
        source_rows.extend(net_sources)
        unmapped_rows.extend(net_unmapped)

        if division == "M":
            cbb_public, cbb_sources, cbb_unmapped = ingest_cbb_ratings(
                lookup=lookup,
                start_season=min_season,
                end_season=max_season,
            )
            if not cbb_public.empty:
                public_frames.append(cbb_public)
            source_rows.extend(cbb_sources)
            unmapped_rows.extend(cbb_unmapped)

        public_features = merge_public_frames(public_frames)
        source_frame = pd.DataFrame(source_rows)
        unmapped_frame = pd.DataFrame(unmapped_rows)
        mapping_report = build_mapping_report(public_features, source_frame, unmapped_frame)

        save_frame(public_features, paths.external_processed_dir / f"public_team_features_{division.lower()}.pkl.gz")
        save_frame(source_frame, paths.external_raw_dir / f"source_manifest_{division.lower()}.pkl.gz")
        save_frame(unmapped_frame, paths.external_raw_dir / f"unmapped_{division.lower()}.pkl.gz")
        save_json(mapping_report, paths.external_processed_dir / f"mapping_report_{division.lower()}.json")

        manifest["divisions"][division] = {
            "public_feature_rows": int(len(public_features)),
            "mapped_rows": int(source_frame["team_id"].notna().sum()) if not source_frame.empty else 0,
            "unmapped_rows": int(len(unmapped_frame)),
            "mapping_report_path": str((paths.external_processed_dir / f"mapping_report_{division.lower()}.json").resolve()),
        }

    save_json(manifest, paths.external_dir / "manifest.json")
    return manifest


def load_external_division_features(processed_dir: Path, division: str) -> tuple[pd.DataFrame, dict]:
    feature_path = processed_dir / f"public_team_features_{division.lower()}.pkl.gz"
    report_path = processed_dir / f"mapping_report_{division.lower()}.json"
    if not feature_path.exists():
        return pd.DataFrame(columns=["Season", "TeamID"]), {
            "available": False,
            "reason": "External features have not been ingested yet.",
        }
    return load_frame(feature_path), load_json(report_path)


def infer_current_season(data_dir: Path) -> int:
    stage2 = pd.read_csv(data_dir / "SampleSubmissionStage2.csv", usecols=["ID"])
    return int(stage2["ID"].str.split("_", expand=True)[0].astype(int).mode().iat[0])


def build_team_lookup(data_dir: Path, division: str) -> dict[str, int]:
    teams = pd.read_csv(data_dir / f"{division}Teams.csv")
    spellings = pd.read_csv(data_dir / f"{division}TeamSpellings.csv")

    lookup: dict[str, int] = {}
    raw_names = pd.concat(
        [
            teams[["TeamName", "TeamID"]].rename(columns={"TeamName": "name"}),
            spellings[["TeamNameSpelling", "TeamID"]].rename(columns={"TeamNameSpelling": "name"}),
        ],
        ignore_index=True,
    )
    for row in raw_names.itertuples(index=False):
        for variant in generate_name_variants(str(row.name)):
            lookup.setdefault(variant, int(row.TeamID))
    return lookup


def generate_name_variants(name: str) -> set[str]:
    normalized = normalize_team_name(name)
    tokens = normalized.split()
    variants = {normalized, normalized.replace(" ", "")}
    if tokens[:2] == ["st", ""] or tokens[:1] == ["st"]:
        variants.add(normalized.replace("st", "saint", 1))
    if "saint" in tokens:
        variants.add(normalized.replace("saint", "st"))
    variants.add(normalized.replace("state", "st"))
    variants.add(normalized.replace("st", "state"))
    variants.add(normalized.replace("and", ""))
    variants.add(re.sub(r"\buniversity\b", "", normalized).strip())
    variants.add(re.sub(r"\bof\b", "", normalized).strip())
    return {re.sub(r"\s+", " ", item).strip() for item in variants if item.strip()}


def normalize_team_name(value: str) -> str:
    text = unicodedata.normalize("NFKD", str(value)).encode("ascii", "ignore").decode("ascii")
    text = text.lower().replace("&", " and ")
    text = re.sub(r"\(.*?\)", lambda match: " " + match.group(0)[1:-1] + " ", text)
    text = re.sub(r"[^a-z0-9]+", " ", text)
    text = re.sub(r"\bthe\b", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def resolve_team_id(name: str, lookup: dict[str, int]) -> MatchResult:
    for variant in generate_name_variants(name):
        if variant in lookup:
            return MatchResult(lookup[variant], "exact", variant)

    normalized = normalize_team_name(name)
    compact = normalized.replace(" ", "")
    for key, team_id in lookup.items():
        if key.replace(" ", "") == compact:
            return MatchResult(team_id, "space_insensitive", key)

    candidates = [key for key in lookup if key.startswith(normalized) or normalized.startswith(key)]
    if len(candidates) == 1:
        matched = candidates[0]
        return MatchResult(lookup[matched], "prefix", matched)

    return MatchResult(None, "unmapped", None)


def fetch_text(url: str) -> str:
    response = requests.get(url, headers=REQUEST_HEADERS, timeout=60)
    response.raise_for_status()
    return response.text


def fetch_html_table(url: str) -> pd.DataFrame:
    html = fetch_text(url)
    tables = pd.read_html(StringIO(html))
    for table in tables:
        columns = [str(column) for column in table.columns]
        if "Team" in columns and "Rank" in columns:
            return table.copy()
    raise ValueError(f"No ranked team table found at {url}")


def ingest_ncaa_team_stats(
    division: str,
    lookup: dict[str, int],
    start_season: int,
    end_season: int,
) -> tuple[pd.DataFrame, list[dict], list[dict]]:
    sport_slug = "basketball-men" if division == "M" else "basketball-women"
    public_rows: list[pd.DataFrame] = []
    source_rows: list[dict] = []
    unmapped_rows: list[dict] = []

    for season in range(start_season, end_season + 1):
        season_token = "current" if season == end_season else str(season)
        for config in NCAA_TEAM_STATS[division]:
            url = f"https://www.ncaa.com/stats/{sport_slug}/d1/{season_token}/team/{config['category_id']}"
            try:
                table = fetch_html_table(url)
            except Exception as exc:
                source_rows.append(
                    {
                        "source": "ncaa_team_stats",
                        "division": division,
                        "season": season,
                        "url": url,
                        "fetched_at": utc_now(),
                        "feature_name": config["name"],
                        "status": f"error:{type(exc).__name__}",
                        "team_name": None,
                        "team_id": None,
                    }
                )
                continue

            table = table.rename(columns={column: str(column).strip() for column in table.columns})
            table["Season"] = season
            table["source_feature"] = config["name"]
            table["source_url"] = url
            table["fetched_at"] = utc_now()

            mapped_rows = []
            for row in table.to_dict(orient="records"):
                team_name = str(row["Team"])
                result = resolve_team_id(team_name, lookup)
                value = to_float(row.get(config["value_column"]))
                rank = to_float(row.get("Rank"))
                source_rows.append(
                    {
                        "source": "ncaa_team_stats",
                        "division": division,
                        "season": season,
                        "url": url,
                        "fetched_at": utc_now(),
                        "feature_name": config["name"],
                        "status": result.match_type,
                        "team_name": team_name,
                        "team_id": result.team_id,
                    }
                )
                if result.team_id is None:
                    unmapped_rows.append(
                        {
                            "source": "ncaa_team_stats",
                            "division": division,
                            "season": season,
                            "feature_name": config["name"],
                            "team_name": team_name,
                            "normalized_team_name": normalize_team_name(team_name),
                            "url": url,
                        }
                    )
                    continue
                mapped_rows.append(
                    {
                        "Season": season,
                        "TeamID": result.team_id,
                        f"public_ncaa_{config['name']}": value,
                        f"public_ncaa_{config['name']}_rank": rank,
                    }
                )
            if mapped_rows:
                public_rows.append(pd.DataFrame(mapped_rows))

    return merge_public_frames(public_rows), source_rows, dedupe_unmapped_rows(unmapped_rows)


def ingest_current_net_rankings(
    division: str,
    lookup: dict[str, int],
    season: int,
) -> tuple[pd.DataFrame, list[dict], list[dict]]:
    url = NCAA_NET_URLS[division]
    source_rows: list[dict] = []
    unmapped_rows: list[dict] = []
    try:
        table = fetch_html_table(url)
    except Exception as exc:
        return (
            pd.DataFrame(columns=["Season", "TeamID"]),
            [
                {
                    "source": "ncaa_net",
                    "division": division,
                    "season": season,
                    "url": url,
                    "fetched_at": utc_now(),
                    "feature_name": "net_rank",
                    "status": f"error:{type(exc).__name__}",
                    "team_name": None,
                    "team_id": None,
                }
            ],
            [],
        )

    table = table.rename(columns={column: str(column).strip() for column in table.columns})
    mapped_rows = []
    for row in table.itertuples(index=False):
        team_name = str(getattr(row, "School"))
        result = resolve_team_id(team_name, lookup)
        rank = to_float(getattr(row, "Rank"))
        source_rows.append(
            {
                "source": "ncaa_net",
                "division": division,
                "season": season,
                "url": url,
                "fetched_at": utc_now(),
                "feature_name": "net_rank",
                "status": result.match_type,
                "team_name": team_name,
                "team_id": result.team_id,
            }
        )
        if result.team_id is None:
            unmapped_rows.append(
                {
                    "source": "ncaa_net",
                    "division": division,
                    "season": season,
                    "feature_name": "net_rank",
                    "team_name": team_name,
                    "normalized_team_name": normalize_team_name(team_name),
                    "url": url,
                }
            )
            continue

        mapped_rows.append(
            {
                "Season": season,
                "TeamID": result.team_id,
                "public_net_rank": rank,
                "public_net_rank_bucket": compute_rank_bucket(rank),
            }
        )
    return merge_public_frames([pd.DataFrame(mapped_rows)]), source_rows, dedupe_unmapped_rows(unmapped_rows)


def ingest_cbb_ratings(
    lookup: dict[str, int],
    start_season: int,
    end_season: int,
) -> tuple[pd.DataFrame, list[dict], list[dict]]:
    html = fetch_text(CBB_RATINGS_URL)
    script_paths = re.findall(r'src="([^"]+\.js)"', html)
    page_script = next(path for path in script_paths if "historical-js" in path)
    data_script = max(script_paths, key=lambda path: 999 if "e69378a7078642935b2a2dcb51818ea4e602e3a3" in path else 0)

    season_meta_payload = extract_json_payloads(fetch_text(qualify_url(page_script)))[0]
    season_metadata = json.loads(season_meta_payload)

    data_payloads = extract_json_payloads(fetch_text(qualify_url(data_script)))
    team_metadata = pd.DataFrame(json.loads(data_payloads[-1]))
    team_metadata["normalized_school"] = team_metadata["school"].map(normalize_team_name)
    team_metadata["normalized_full_name"] = team_metadata["full_name"].str.replace("-", " ", regex=False).map(normalize_team_name)

    rating_payloads = [json.loads(payload) for payload in data_payloads[: len(season_metadata)]]
    record_payloads = [json.loads(payload) for payload in data_payloads[len(season_metadata) : (2 * len(season_metadata))]]

    public_rows: list[pd.DataFrame] = []
    source_rows: list[dict] = []
    unmapped_rows: list[dict] = []

    for season_info, ratings_payload, records_payload in zip(season_metadata, rating_payloads, record_payloads, strict=False):
        season = season_code_to_year(season_info["code"])
        if season < start_season or season > end_season:
            continue

        ratings_frame = pd.DataFrame(ratings_payload["teams"]).rename(columns={"ordinal": "public_cbb_rank"})
        ratings_frame["public_cbb_rating"] = ratings_frame["rating"].astype(float)
        ratings_frame["public_cbb_rank"] = ratings_frame["public_cbb_rank"].astype(float)
        ratings_frame["public_cbb_home_edge"] = float(ratings_payload.get("home_edge", 0.0))
        ratings_frame["Season"] = season

        records_rows = []
        for team_code, record in records_payload["teams"].items():
            overall = record.get("overall", {})
            conf = record.get("conference", {})
            total_games = overall.get("W", 0) + overall.get("L", 0)
            conf_games = conf.get("W", 0) + conf.get("L", 0)
            records_rows.append(
                {
                    "team_code": team_code,
                    "public_cbb_overall_win_pct": (overall.get("W", 0) / total_games) if total_games else None,
                    "public_cbb_conf_win_pct": (conf.get("W", 0) / conf_games) if conf_games else None,
                }
            )
        records_frame = pd.DataFrame(records_rows)

        merged = ratings_frame.merge(team_metadata, left_on="team_code", right_on="id", how="left").merge(
            records_frame,
            on="team_code",
            how="left",
        )
        mapped_rows = []
        for row in merged.itertuples(index=False):
            candidate_names = [row.school, row.full_name.replace("-", " ") if isinstance(row.full_name, str) else None]
            result = MatchResult(None, "unmapped", None)
            for candidate in candidate_names:
                if not candidate:
                    continue
                result = resolve_team_id(candidate, lookup)
                if result.team_id is not None:
                    break

            source_rows.append(
                {
                    "source": "cbb_ratings",
                    "division": "M",
                    "season": season,
                    "url": CBB_RATINGS_URL,
                    "fetched_at": utc_now(),
                    "feature_name": "rating",
                    "status": result.match_type,
                    "team_name": row.school,
                    "team_id": result.team_id,
                }
            )
            if result.team_id is None:
                unmapped_rows.append(
                    {
                        "source": "cbb_ratings",
                        "division": "M",
                        "season": season,
                        "feature_name": "rating",
                        "team_name": row.school,
                        "normalized_team_name": normalize_team_name(row.school),
                        "url": CBB_RATINGS_URL,
                    }
                )
                continue
            mapped_rows.append(
                {
                    "Season": season,
                    "TeamID": result.team_id,
                    "public_cbb_rating": float(row.public_cbb_rating),
                    "public_cbb_rank": float(row.public_cbb_rank),
                    "public_cbb_home_edge": float(row.public_cbb_home_edge),
                    "public_cbb_overall_win_pct": to_float(row.public_cbb_overall_win_pct),
                    "public_cbb_conf_win_pct": to_float(row.public_cbb_conf_win_pct),
                }
            )
        if mapped_rows:
            public_rows.append(pd.DataFrame(mapped_rows))

    return merge_public_frames(public_rows), source_rows, dedupe_unmapped_rows(unmapped_rows)


def merge_public_frames(frames: list[pd.DataFrame]) -> pd.DataFrame:
    usable = [frame for frame in frames if frame is not None and not frame.empty]
    if not usable:
        return pd.DataFrame(columns=["Season", "TeamID"])

    merged = pd.concat(usable, ignore_index=True, sort=False)
    merged = merged.sort_values(["Season", "TeamID"]).groupby(["Season", "TeamID"], as_index=False).first()
    merged = merged.sort_values(["Season", "TeamID"]).reset_index(drop=True)
    return merged


def build_mapping_report(public_features: pd.DataFrame, source_frame: pd.DataFrame, unmapped_frame: pd.DataFrame) -> dict:
    feature_columns = [column for column in public_features.columns if column not in {"Season", "TeamID"}]
    availability = {
        feature: float(public_features[feature].notna().mean()) if feature in public_features else 0.0 for feature in feature_columns
    }
    return {
        "available": not public_features.empty,
        "feature_row_count": int(len(public_features)),
        "feature_column_count": int(len(feature_columns)),
        "source_row_count": int(len(source_frame)),
        "mapped_source_rows": int(source_frame["team_id"].notna().sum()) if not source_frame.empty else 0,
        "unmapped_row_count": int(len(unmapped_frame)),
        "feature_availability": availability,
        "sources_present": sorted(source_frame["source"].dropna().astype(str).unique().tolist()) if not source_frame.empty else [],
    }


def dedupe_unmapped_rows(rows: list[dict]) -> list[dict]:
    if not rows:
        return rows
    return pd.DataFrame(rows).drop_duplicates().to_dict(orient="records")


def extract_json_payloads(script_text: str) -> list[str]:
    payloads = re.findall(r"JSON\.parse\('((?:\\.|[^'])*)'\)", script_text)
    return [payload.encode("utf-8").decode("unicode_escape") for payload in payloads]


def qualify_url(path: str) -> str:
    if path.startswith("http"):
        return path
    return f"https://www.cbbratings.com{path}"


def season_code_to_year(code: str) -> int:
    return 2000 + int(str(code)[-2:])


def compute_rank_bucket(rank: float | int | None) -> float | None:
    if rank is None or pd.isna(rank):
        return None
    rank_value = float(rank)
    if rank_value <= 25:
        return 1.0
    if rank_value <= 50:
        return 2.0
    if rank_value <= 100:
        return 3.0
    return 4.0


def safe_column_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]+", "_", name).strip("_")


def to_float(value) -> float | None:
    if value is None:
        return None
    if isinstance(value, str):
        cleaned = value.replace("%", "").replace(",", "").strip()
        if cleaned in {"", "-"}:
            return None
        value = cleaned
    try:
        return float(value)
    except Exception:
        return None


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()

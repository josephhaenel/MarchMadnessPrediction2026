from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


RECENT_WINDOW = 10
PROBABILITY_CLIP = (0.025, 0.975)
DEFAULT_TUNING_SEASONS = list(range(2016, 2022))
DEFAULT_BACKTEST_SEASONS = [2022, 2023, 2024, 2025]
DEFAULT_EXTERNAL_START_SEASON = 2015
MAX_SELECTED_MODELS = 3
MODEL_CORRELATION_THRESHOLD = 0.985
DIVISION_GUARDRAIL_DELTA = 0.002


@dataclass(frozen=True)
class DivisionConfig:
    code: str
    label: str
    detailed_start_season: int
    tournament_start_season: int
    team_id_floor: int
    team_id_ceiling: int

    @property
    def rich_track_name(self) -> str:
        return "rich_detail_track"


DIVISION_CONFIGS = {
    "M": DivisionConfig(
        code="M",
        label="men",
        detailed_start_season=2003,
        tournament_start_season=1985,
        team_id_floor=1000,
        team_id_ceiling=1999,
    ),
    "W": DivisionConfig(
        code="W",
        label="women",
        detailed_start_season=2010,
        tournament_start_season=1998,
        team_id_floor=3000,
        team_id_ceiling=3999,
    ),
}


@dataclass(frozen=True)
class PipelinePaths:
    project_root: Path
    data_dir: Path
    artifacts_dir: Path
    features_dir: Path
    models_dir: Path
    outputs_dir: Path
    external_dir: Path
    external_raw_dir: Path
    external_processed_dir: Path

    @classmethod
    def from_project_root(
        cls,
        project_root: Path,
        data_dir: Path | None = None,
        artifacts_dir: Path | None = None,
    ) -> "PipelinePaths":
        resolved_root = project_root.resolve()
        resolved_data = (data_dir or resolved_root / "march-machine-learning-mania-2026-data").resolve()
        resolved_artifacts = (artifacts_dir or resolved_root / "artifacts").resolve()
        return cls(
            project_root=resolved_root,
            data_dir=resolved_data,
            artifacts_dir=resolved_artifacts,
            features_dir=resolved_artifacts / "features",
            models_dir=resolved_artifacts / "models",
            outputs_dir=resolved_artifacts / "outputs",
            external_dir=resolved_artifacts / "external",
            external_raw_dir=resolved_artifacts / "external" / "raw",
            external_processed_dir=resolved_artifacts / "external" / "processed",
        )

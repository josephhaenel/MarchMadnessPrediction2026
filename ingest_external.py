from __future__ import annotations

import argparse
from pathlib import Path

from march_madness_2026.config import PipelinePaths
from march_madness_2026.external import ingest_external_data


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest public external ratings and team-stat sources.")
    parser.add_argument("--data-dir", type=Path, default=None, help="Directory containing the Kaggle CSV files.")
    parser.add_argument("--artifacts-dir", type=Path, default=None, help="Directory for generated artifacts.")
    parser.add_argument("--start-season", type=int, default=None, help="First season to ingest.")
    parser.add_argument("--end-season", type=int, default=None, help="Last season to ingest.")
    args = parser.parse_args()

    paths = PipelinePaths.from_project_root(Path(__file__).resolve().parent, args.data_dir, args.artifacts_dir)
    ingest_external_data(paths, start_season=args.start_season, end_season=args.end_season)


if __name__ == "__main__":
    main()

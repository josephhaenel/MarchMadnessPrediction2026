from __future__ import annotations

import argparse
from pathlib import Path

from march_madness_2026.config import PipelinePaths
from march_madness_2026.features import build_features


def main() -> None:
    parser = argparse.ArgumentParser(description="Build March Madness team and matchup features.")
    parser.add_argument("--data-dir", type=Path, default=None, help="Directory containing the Kaggle CSV files.")
    parser.add_argument("--artifacts-dir", type=Path, default=None, help="Directory for generated artifacts.")
    args = parser.parse_args()

    paths = PipelinePaths.from_project_root(Path(__file__).resolve().parent, args.data_dir, args.artifacts_dir)
    build_features(paths)


if __name__ == "__main__":
    main()

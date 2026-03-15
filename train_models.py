from __future__ import annotations

import argparse
from pathlib import Path

from march_madness_2026.config import PipelinePaths
from march_madness_2026.modeling import train_all_models


def parse_seasons(raw: str | None) -> list[int] | None:
    if not raw:
        return None
    return [int(part.strip()) for part in raw.split(",") if part.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Train March Madness division models and backtests.")
    parser.add_argument("--data-dir", type=Path, default=None, help="Directory containing the Kaggle CSV files.")
    parser.add_argument("--artifacts-dir", type=Path, default=None, help="Directory for generated artifacts.")
    parser.add_argument("--tuning-seasons", type=str, default=None, help="Comma-separated tuning seasons.")
    parser.add_argument("--backtest-seasons", type=str, default=None, help="Comma-separated backtest seasons.")
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="XGBoost device selection. 'auto' prefers CUDA when available.",
    )
    parser.add_argument(
        "--model-set",
        type=str,
        default="elo_first",
        choices=["elo_first"],
        help="Model registry to train. Current implementation uses the Elo-first candidate search stack.",
    )
    args = parser.parse_args()

    paths = PipelinePaths.from_project_root(Path(__file__).resolve().parent, args.data_dir, args.artifacts_dir)
    train_all_models(
        paths=paths,
        tuning_seasons=parse_seasons(args.tuning_seasons),
        backtest_seasons=parse_seasons(args.backtest_seasons),
        device=args.device,
        model_set=args.model_set,
    )


if __name__ == "__main__":
    main()

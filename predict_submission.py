from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from march_madness_2026.config import PipelinePaths
from march_madness_2026.features import load_division_feature_pack
from march_madness_2026.modeling import load_bundle, predict_stage_frame
from march_madness_2026.utils import ensure_directories


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the current Kaggle submission file.")
    parser.add_argument("--data-dir", type=Path, default=None, help="Directory containing the Kaggle CSV files.")
    parser.add_argument("--artifacts-dir", type=Path, default=None, help="Directory for generated artifacts.")
    parser.add_argument("--output", type=Path, default=None, help="Output CSV path.")
    args = parser.parse_args()

    paths = PipelinePaths.from_project_root(Path(__file__).resolve().parent, args.data_dir, args.artifacts_dir)
    ensure_directories(paths.outputs_dir)

    prediction_frames = []
    for division in ("M", "W"):
        feature_pack = load_division_feature_pack(paths.features_dir, division)
        bundle = load_bundle(paths.models_dir, division)
        prediction_frames.append(predict_stage_frame(bundle, feature_pack.stage2_matchups))

    submission = pd.concat(prediction_frames, ignore_index=True)[["ID", "Pred"]].sort_values("ID").reset_index(drop=True)
    output_path = (args.output or paths.outputs_dir / "submission.csv").resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(output_path, index=False)


if __name__ == "__main__":
    main()

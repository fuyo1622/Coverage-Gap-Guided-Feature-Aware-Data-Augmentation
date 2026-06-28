"""Copy generated angle features that land in underrepresented bins.

Generated images are useful only if their recomputed features actually fall into
the target bins. This script keeps accepted feature JSON files in a separate
folder and leaves rejected files untouched for debugging.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from typing import Any

try:
    from .common import find_square_id, iter_feature_files, load_angle_point, load_json, square_id
except ImportError:
    from common import find_square_id, iter_feature_files, load_angle_point, load_json, square_id


def _target_square_ids(less_than_ideal: list[dict[str, Any]]) -> set[int]:
    return {square_id(square) for square in less_than_ideal}


def filter_new_features(
    feature_dir: str | Path,
    output_dir: str | Path,
    squares: dict[str, Any] | list[dict[str, Any]],
    less_than_ideal: list[dict[str, Any]],
    *,
    clean_output: bool = False,
) -> list[str]:
    source_root = Path(feature_dir)
    destination_root = Path(output_dir)
    if clean_output and destination_root.exists():
        shutil.rmtree(destination_root)
    destination_root.mkdir(parents=True, exist_ok=True)

    target_ids = _target_square_ids(less_than_ideal)
    copied_files: list[str] = []

    for feature_path in iter_feature_files(source_root):
        # Re-evaluate the generated feature against the original bin boundaries
        # instead of trusting the source image's bin.
        point = load_angle_point(feature_path)
        if point is None:
            continue
        square_id = find_square_id(point[0], point[1], squares)
        if square_id not in target_ids:
            continue

        relative_path = feature_path.relative_to(source_root)
        destination_path = destination_root / relative_path
        destination_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(feature_path, destination_path)
        copied_files.append(str(destination_path))

    return copied_files


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Keep generated feature files whose angles fall into underrepresented bins."
    )
    parser.add_argument("--feature-dir", default="output_r_angle_features", help="Directory containing generated feature JSON files.")
    parser.add_argument("--output-dir", default="output_r_angle_features_used", help="Directory for accepted generated feature files.")
    parser.add_argument("--squares", default="theta_squares.json", help="Input bin metadata JSON.")
    parser.add_argument("--less", default="theta_less_than_ideal.json", help="Input underrepresented bins JSON.")
    parser.add_argument("--clean-output", action="store_true", help="Remove the output directory before copying accepted features.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    squares = load_json(args.squares)
    less_than_ideal = load_json(args.less)
    copied_files = filter_new_features(
        args.feature_dir,
        args.output_dir,
        squares,
        less_than_ideal,
        clean_output=args.clean_output,
    )
    print(f"Copied {len(copied_files)} accepted generated features to {args.output_dir}")


if __name__ == "__main__":
    main()

"""Build a deterministic feature filename to numeric id mapping.

The augmentation pipeline stores processed images by numeric ids instead of
paths. Sorting the feature files before assigning ids makes the mapping stable
across runs as long as the feature directory contents do not change.
"""

from __future__ import annotations

import argparse
from pathlib import Path

try:
    from .common import dump_json, iter_feature_files, relative_stem
except ImportError:
    from common import dump_json, iter_feature_files, relative_stem


def build_filename_map(input_dir: str | Path, suffix: str) -> dict[str, int]:
    root = Path(input_dir)
    files = iter_feature_files(root, suffix=suffix)
    # Use relative stems rather than full paths so the mapping can be reused from
    # another machine or workspace checkout.
    return {relative_stem(file_path, root): index for index, file_path in enumerate(files)}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Encode feature file names as deterministic numeric ids."
    )
    parser.add_argument(
        "--input-dir",
        default="feature",
        help="Directory containing feature JSON files.",
    )
    parser.add_argument(
        "--output",
        default="filename_to_number.json",
        help="Output JSON path for filename-to-number mapping.",
    )
    parser.add_argument(
        "--suffix",
        default=".json",
        help="File suffix to include when building the mapping.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    filename_to_number = build_filename_map(args.input_dir, args.suffix)
    dump_json(filename_to_number, args.output)
    print(f"Saved {len(filename_to_number)} entries to {args.output}")


if __name__ == "__main__":
    main()

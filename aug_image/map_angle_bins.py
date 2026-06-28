"""Map original angle feature files into their reference bins.

This utility creates the lookup used by generate_videos.py: for each
underrepresented bin, it tells the generator which image hashes can be sampled
as source images.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from typing import Any

try:
    from .common import dump_json, find_square_id, load_angle_points, load_json
except ImportError:
    from common import dump_json, find_square_id, load_angle_points, load_json


def build_square_hash_map(
    feature_dir: str,
    squares: dict[str, Any] | list[dict[str, Any]],
    filename_to_number: dict[str, int],
    *,
    filename_contains: str | None = None,
) -> dict[str, list[int]]:
    points = load_angle_points(feature_dir, filename_contains=filename_contains)
    square_to_hashes: dict[str, list[int]] = defaultdict(list)

    for point in points:
        # A point is useful only when it has both a stable hash id and a matching
        # reference bin. Missing ids usually mean the filename map is stale.
        image_hash = filename_to_number.get(point["key"])
        if image_hash is None:
            continue

        square_id = find_square_id(point["theta_a"], point["theta_e"], squares)
        if square_id is None:
            continue
        square_to_hashes[str(square_id)].append(int(image_hash))

    return {square_id: sorted(set(values)) for square_id, values in sorted(square_to_hashes.items(), key=lambda item: int(item[0]))}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Map each angle bin to the hashed feature/image ids inside it."
    )
    parser.add_argument("--feature-dir", default="feature", help="Directory containing original feature JSON files.")
    parser.add_argument("--squares", default="theta_squares.json", help="Input bin metadata JSON.")
    parser.add_argument("--filename-to-number", default="filename_to_number.json", help="Input filename-to-number JSON.")
    parser.add_argument("--output", default="r_square_id_to_hashes.json", help="Output bin-to-hashes JSON.")
    parser.add_argument("--filename-contains", default=None, help="Optional substring filter for feature file names.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    squares = load_json(args.squares)
    filename_to_number = load_json(args.filename_to_number)
    square_to_hashes = build_square_hash_map(
        args.feature_dir,
        squares,
        filename_to_number,
        filename_contains=args.filename_contains,
    )
    dump_json(square_to_hashes, args.output)
    print(f"Saved hashes for {len(square_to_hashes)} populated bins to {args.output}")


if __name__ == "__main__":
    main()

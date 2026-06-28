"""Update remaining angle bins after accepting generated features.

This is the angle-only standalone version of the update step. The integrated
pipeline uses the generalized implementation in feature_space.py, but this file
is kept as a small command-line utility for inspecting or reproducing angle runs.
"""

from __future__ import annotations

import argparse
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

try:
    from .common import dump_json, find_square_id, load_angle_points, load_json, square_id as get_square_id
except ImportError:
    from common import dump_json, find_square_id, load_angle_points, load_json, square_id as get_square_id


def _needed_count(square: dict[str, Any]) -> int:
    if "needed_count" in square:
        return int(square["needed_count"])
    if "diff" in square:
        return max(0, int(round(float(square["diff"]))))
    return max(0, int(square.get("ideal_count", 0)) - int(square.get("real_count", 0)))


def select_added_features(
    used_feature_dir: str | Path,
    squares: dict[str, Any] | list[dict[str, Any]],
    less_than_ideal: list[dict[str, Any]],
    *,
    seed: int = 0,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rng = random.Random(seed)
    less_by_id = {get_square_id(square): square for square in less_than_ideal}
    candidates_by_square: dict[int, list[dict[str, Any]]] = defaultdict(list)

    for point in load_angle_points(used_feature_dir):
        # Accepted generated features are still capped by each bin's needed
        # count, so a noisy generation batch cannot overfill a target bin.
        square_id = find_square_id(point["theta_a"], point["theta_e"], squares)
        if square_id in less_by_id:
            candidates_by_square[int(square_id)].append(point)

    selected: list[dict[str, Any]] = []
    less_after: list[dict[str, Any]] = []

    for square_id, square in sorted(less_by_id.items()):
        needed = _needed_count(square)
        candidates = candidates_by_square.get(square_id, [])
        if len(candidates) > needed:
            candidates = rng.sample(candidates, needed)

        for candidate in candidates:
            selected.append(
                {
                    "square_id": square_id,
                    "feature_key": candidate["key"],
                    "feature_path": candidate["path"],
                    "theta_a": candidate["theta_a"],
                    "theta_e": candidate["theta_e"],
                }
            )

        remaining = needed - len(candidates)
        if remaining > 0:
            less_after.append({**square, "needed_count": remaining})

    return selected, less_after


def save_plot(
    original_feature_dir: str | Path,
    selected_features: list[dict[str, Any]],
    output_path: str | Path,
) -> None:
    import matplotlib.pyplot as plt

    # The optional plot is for experiment review only; JSON outputs remain the
    # source of truth for the next augmentation iteration.
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    original_points = load_angle_points(original_feature_dir)
    plt.figure(figsize=(7, 6))
    if original_points:
        plt.scatter(
            [item["theta_a"] for item in original_points],
            [item["theta_e"] for item in original_points],
            s=14,
            alpha=0.55,
            label="original",
        )
    if selected_features:
        plt.scatter(
            [item["theta_a"] for item in selected_features],
            [item["theta_e"] for item in selected_features],
            s=22,
            alpha=0.85,
            label="added",
        )
    plt.xlabel("theta_a")
    plt.ylabel("theta_e")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output, dpi=160)
    plt.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Update underrepresented bins after accepting generated features."
    )
    parser.add_argument("--feature-dir", default="feature", help="Directory containing original feature JSON files.")
    parser.add_argument("--used-feature-dir", default="output_r_angle_features_used", help="Directory containing accepted generated feature JSON files.")
    parser.add_argument("--squares", default="theta_squares.json", help="Input bin metadata JSON.")
    parser.add_argument("--less", default="theta_less_than_ideal.json", help="Input underrepresented bins JSON.")
    parser.add_argument("--greater", default="theta_greater_than_ideal.json", help="Input overrepresented bins JSON kept for workflow compatibility.")
    parser.add_argument("--output-selected", default="theta_selected_added_features.json", help="Output selected generated feature list JSON.")
    parser.add_argument("--output-less-after", default="theta_less_than_ideal_after.json", help="Output remaining underrepresented bins JSON.")
    parser.add_argument("--seed", type=int, default=0, help="Seed used when too many generated features are available for a bin.")
    parser.add_argument("--plot-output", default=None, help="Optional path for an updated distribution plot.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    squares = load_json(args.squares)
    less_than_ideal = load_json(args.less)
    if args.greater:
        load_json(args.greater, default=[])

    selected, less_after = select_added_features(
        args.used_feature_dir,
        squares,
        less_than_ideal,
        seed=args.seed,
    )

    dump_json(selected, args.output_selected)
    dump_json(less_after, args.output_less_after)
    if args.plot_output:
        save_plot(args.feature_dir, selected, args.plot_output)

    print(
        f"Selected {len(selected)} generated features; "
        f"{len(less_after)} bins still need more samples."
    )


if __name__ == "__main__":
    main()

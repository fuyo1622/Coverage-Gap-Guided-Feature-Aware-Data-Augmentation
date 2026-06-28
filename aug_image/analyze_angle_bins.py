"""Analyze 2D angle bins and compare counts with a normal distribution.

This angle-only utility mirrors the first augmentation step. The main pipeline
now uses feature_space.py so angle and 3D position features share the same
implementation, but this script remains useful for quick angle diagnostics.
"""

from __future__ import annotations

import argparse
import math
import warnings
from pathlib import Path
from typing import Any

import numpy as np

try:
    from .common import dump_json, load_angle_points
except ImportError:
    from common import dump_json, load_angle_points


def _build_edges(values: np.ndarray, n_bins: int) -> np.ndarray:
    """Build inclusive outer edges with tiny padding for max-boundary samples."""
    value_min = float(np.min(values))
    value_max = float(np.max(values))
    if value_min == value_max:
        padding = 0.5
    else:
        padding = (value_max - value_min) * 1e-6
    return np.linspace(value_min - padding, value_max + padding, n_bins + 1)


def _independent_normal_expected_counts(data: np.ndarray, x_edges: np.ndarray, y_edges: np.ndarray) -> np.ndarray:
    mean = np.mean(data, axis=0)
    std = np.std(data, axis=0)
    std = np.where(std == 0, 1.0, std)

    def cdf(value: float, axis: int) -> float:
        z_value = (value - mean[axis]) / (std[axis] * math.sqrt(2.0))
        return 0.5 * (1.0 + math.erf(z_value))

    x_prob = np.diff([cdf(float(edge), 0) for edge in x_edges])
    y_prob = np.diff([cdf(float(edge), 1) for edge in y_edges])
    probabilities = np.outer(x_prob, y_prob)
    probabilities = np.clip(probabilities, 0.0, None)
    total_probability = float(np.sum(probabilities))
    if total_probability > 0:
        probabilities = probabilities / total_probability
    return probabilities * len(data)


def _normal_expected_counts(data: np.ndarray, x_edges: np.ndarray, y_edges: np.ndarray) -> np.ndarray:
    try:
        from scipy.stats import multivariate_normal
    except ImportError:
        warnings.warn(
            "scipy is not installed; using an independent normal approximation for expected counts.",
            RuntimeWarning,
        )
        return _independent_normal_expected_counts(data, x_edges, y_edges)

    mean = np.mean(data, axis=0)
    covariance = np.cov(data, rowvar=False)
    if np.ndim(covariance) == 0:
        covariance = np.array([[float(covariance), 0.0], [0.0, float(covariance)]])

    distribution = multivariate_normal(mean=mean, cov=covariance, allow_singular=True)
    grid_x, grid_y = np.meshgrid(x_edges, y_edges, indexing="ij")
    cdf_values = distribution.cdf(np.dstack((grid_x, grid_y)))
    probabilities = np.diff(np.diff(cdf_values, axis=0), axis=1)
    probabilities = np.clip(probabilities, 0.0, None)
    total_probability = float(np.sum(probabilities))
    if total_probability > 0:
        probabilities = probabilities / total_probability
    return probabilities * len(data)


def analyze_feature_distribution(points: list[dict[str, Any]], n_bins: int) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    if not points:
        raise ValueError("No valid feature files with an angle field were found.")

    data = np.array([[item["theta_a"], item["theta_e"]] for item in points], dtype=float)
    x_edges = _build_edges(data[:, 0], n_bins)
    y_edges = _build_edges(data[:, 1], n_bins)
    real_counts, _, _ = np.histogram2d(data[:, 0], data[:, 1], bins=[x_edges, y_edges])
    # Ideal counts are not uniform; they are the fitted normal distribution's
    # expected counts for each angle bin.
    expected_counts = _normal_expected_counts(data, x_edges, y_edges)

    squares: dict[str, Any] = {}
    less_than_ideal: list[dict[str, Any]] = []
    greater_than_ideal: list[dict[str, Any]] = []
    square_id = 0

    for x_index in range(n_bins):
        for y_index in range(n_bins):
            real_count = int(round(real_counts[x_index, y_index]))
            ideal_count = int(round(expected_counts[x_index, y_index]))
            square = {
                "square_id": square_id,
                "theta_a_min": float(x_edges[x_index]),
                "theta_a_max": float(x_edges[x_index + 1]),
                "theta_e_min": float(y_edges[y_index]),
                "theta_e_max": float(y_edges[y_index + 1]),
                "real_count": real_count,
                "ideal_count": ideal_count,
            }
            squares[str(square_id)] = square

            difference = ideal_count - real_count
            if difference > 0:
                less_than_ideal.append({**square, "needed_count": difference})
            elif difference < 0:
                greater_than_ideal.append({**square, "extra_count": -difference})

            square_id += 1

    return squares, less_than_ideal, greater_than_ideal


def save_plot(points: list[dict[str, Any]], output_path: str | Path) -> None:
    import matplotlib.pyplot as plt

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    theta_a = [item["theta_a"] for item in points]
    theta_e = [item["theta_e"] for item in points]

    plt.figure(figsize=(7, 6))
    plt.scatter(theta_a, theta_e, s=16, alpha=0.75)
    plt.xlabel("theta_a")
    plt.ylabel("theta_e")
    plt.title("Original feature distribution")
    plt.tight_layout()
    plt.savefig(output, dpi=160)
    plt.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Split feature angles into bins and compare them with a normal distribution."
    )
    parser.add_argument("--feature-dir", default="feature", help="Directory containing original feature JSON files.")
    parser.add_argument("--bins", type=int, default=17, help="Number of bins per angle axis.")
    parser.add_argument("--output-squares", default="theta_squares.json", help="Output bin metadata JSON.")
    parser.add_argument("--output-less", default="theta_less_than_ideal.json", help="Output underrepresented bins JSON.")
    parser.add_argument("--output-greater", default="theta_greater_than_ideal.json", help="Output overrepresented bins JSON.")
    parser.add_argument("--filename-contains", default=None, help="Optional substring filter for feature file names.")
    parser.add_argument("--plot-output", default=None, help="Optional path for a scatter plot image.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    points = load_angle_points(args.feature_dir, filename_contains=args.filename_contains)
    squares, less_than_ideal, greater_than_ideal = analyze_feature_distribution(points, args.bins)

    dump_json(squares, args.output_squares)
    dump_json(less_than_ideal, args.output_less)
    dump_json(greater_than_ideal, args.output_greater)
    if args.plot_output:
        save_plot(points, args.plot_output)

    print(
        "Saved "
        f"{len(squares)} bins, {len(less_than_ideal)} underrepresented bins, "
        f"and {len(greater_than_ideal)} overrepresented bins."
    )


if __name__ == "__main__":
    main()

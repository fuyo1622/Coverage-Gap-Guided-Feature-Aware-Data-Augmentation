"""Feature-space binning utilities shared by angle and position augmentation.

The public pipeline can operate on either 2D angle features or 3D driver
position features. This module implements the shared binning, normal-distribution
comparison, generated-feature filtering, and per-bin sample selection.
"""

from __future__ import annotations

import math
import shutil
import warnings
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

try:
    from .common import dump_json, iter_feature_files, load_json, relative_stem
except ImportError:
    from common import dump_json, iter_feature_files, load_json, relative_stem


MODE_SPECS = {
    # "square" and "cube" are kept in JSON keys for compatibility with the
    # original scripts, but user-facing documentation calls them bins.
    "angle": {
        "value_key": "angle",
        "dimensions": 2,
        "labels": ["theta_a", "theta_e"],
        "cell_name": "square",
    },
    "pos": {
        "value_key": "position",
        "dimensions": 3,
        "labels": ["x", "y", "z"],
        "cell_name": "cube",
    },
}


def feature_mode_spec(mode: str) -> dict[str, Any]:
    if mode not in MODE_SPECS:
        raise ValueError(f"Unsupported feature mode: {mode}")
    return MODE_SPECS[mode]


def feature_value_from_json(data: dict[str, Any], mode: str) -> list[float] | None:
    spec = feature_mode_spec(mode)
    values = data.get(spec["value_key"])
    if not isinstance(values, list) or len(values) < spec["dimensions"]:
        return None
    if mode == "angle":
        # Historical angle files store [theta_e, theta_a]; the binning code uses
        # [theta_a, theta_e] so ranges match the standalone angle-bin scripts.
        return [float(values[1]), float(values[0])]
    return [float(values[index]) for index in range(spec["dimensions"])]


def load_feature_points(
    feature_dir: str | Path,
    mode: str,
    *,
    filename_contains: str | None = None,
    filename_to_number: dict[str, int] | None = None,
) -> list[dict[str, Any]]:
    """Load valid feature vectors and attach optional numeric hash ids."""
    root = Path(feature_dir)
    points: list[dict[str, Any]] = []
    for file_path in iter_feature_files(root, filename_contains=filename_contains):
        values = feature_value_from_json(load_json(file_path), mode)
        if values is None:
            continue
        key = relative_stem(file_path, root)
        point = {
            "path": str(file_path),
            "key": key,
            "values": values,
        }
        if filename_to_number is not None and key in filename_to_number:
            point["hash_id"] = int(filename_to_number[key])
        points.append(point)
    return points


def filter_iqr_outliers(
    points: list[dict[str, Any]],
    *,
    k: float = 2.0,
) -> tuple[list[dict[str, Any]], list[int]]:
    """Remove broad position outliers before building the initial pos bins."""
    if not points:
        return [], []

    data = np.array([point["values"] for point in points], dtype=float)
    q1 = np.percentile(data, 25, axis=0)
    q3 = np.percentile(data, 75, axis=0)
    iqr = q3 - q1
    lower = q1 - k * iqr
    upper = q3 + k * iqr
    outlier_mask = np.any((data < lower) | (data > upper), axis=1)

    kept_points = [point for point, is_outlier in zip(points, outlier_mask) if not is_outlier]
    outlier_hashes = [
        int(point["hash_id"])
        for point, is_outlier in zip(points, outlier_mask)
        if is_outlier and "hash_id" in point
    ]
    return kept_points, outlier_hashes


def _centered_edges(values: np.ndarray, n_bins: int) -> np.ndarray:
    """Build symmetric bin edges around the sample mean."""
    mean = float(np.mean(values))
    max_deviation = float(np.max(np.abs(values - mean)))
    if max_deviation == 0:
        max_deviation = 0.5
    return np.linspace(mean - max_deviation, mean + max_deviation, n_bins + 1)


def _independent_normal_expected_counts(data: np.ndarray, edges: list[np.ndarray]) -> np.ndarray:
    mean = np.mean(data, axis=0)
    std = np.std(data, axis=0)
    std = np.where(std == 0, 1.0, std)

    probabilities: list[np.ndarray] = []
    for axis, axis_edges in enumerate(edges):
        cdf_values = []
        for edge in axis_edges:
            z_value = (float(edge) - mean[axis]) / (std[axis] * math.sqrt(2.0))
            cdf_values.append(0.5 * (1.0 + math.erf(z_value)))
        probabilities.append(np.diff(cdf_values))

    expected = probabilities[0]
    for axis_probabilities in probabilities[1:]:
        expected = np.multiply.outer(expected, axis_probabilities)
    expected = np.clip(expected, 0.0, None)
    total_probability = float(np.sum(expected))
    if total_probability > 0:
        expected = expected / total_probability
    return expected * len(data)


def _normal_expected_counts(data: np.ndarray, edges: list[np.ndarray]) -> np.ndarray:
    try:
        from scipy.stats import multivariate_normal
    except ImportError:
        warnings.warn(
            "scipy is not installed; using an independent normal approximation for expected counts.",
            RuntimeWarning,
        )
        return _independent_normal_expected_counts(data, edges)

    mean = np.mean(data, axis=0)
    covariance = np.cov(data, rowvar=False)
    if np.ndim(covariance) == 0:
        covariance = np.eye(data.shape[1]) * float(covariance)

    distribution = multivariate_normal(mean=mean, cov=covariance, allow_singular=True)
    mesh = np.meshgrid(*edges, indexing="ij")
    grid = np.stack(mesh, axis=-1)
    # Expected counts come from the multivariate normal probability mass inside
    # each bin, then are normalized back to the observed sample count.
    cdf_values = distribution.cdf(grid.reshape(-1, data.shape[1])).reshape(grid.shape[:-1])
    probabilities = cdf_values
    for axis in range(data.shape[1]):
        probabilities = np.diff(probabilities, axis=axis)
    probabilities = np.clip(probabilities, 0.0, None)
    total_probability = float(np.sum(probabilities))
    if total_probability > 0:
        probabilities = probabilities / total_probability
    return probabilities * len(data)


def _cell_record(
    mode: str,
    cell_id: int,
    ranges: list[tuple[float, float]],
    real_count: int,
    ideal_count: int,
) -> dict[str, Any]:
    spec = feature_mode_spec(mode)
    record = {
        "id": cell_id,
        f"{spec['cell_name']}_id": cell_id,
        "real_count": real_count,
        "ideal_count": ideal_count,
    }
    for label, value_range in zip(spec["labels"], ranges):
        record[f"{label}_range"] = [float(value_range[0]), float(value_range[1])]

    if mode == "angle":
        record.update(
            {
                "square_id": cell_id,
                "theta_a_min": float(ranges[0][0]),
                "theta_a_max": float(ranges[0][1]),
                "theta_e_min": float(ranges[1][0]),
                "theta_e_max": float(ranges[1][1]),
            }
        )
    return record


def analyze_feature_distribution(
    points: list[dict[str, Any]],
    *,
    mode: str,
    bins: int,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    if not points:
        raise ValueError(f"No valid {mode} feature points were found.")

    data = np.array([point["values"] for point in points], dtype=float)
    # Each axis uses the same number of bins. The expected count for each bin is
    # the probability mass of a fitted normal distribution multiplied by N.
    edges = [_centered_edges(data[:, axis], bins) for axis in range(data.shape[1])]
    real_counts, edge_values = np.histogramdd(data, bins=edges)
    ideal_counts = np.round(_normal_expected_counts(data, list(edge_values)))

    cells: dict[str, Any] = {}
    less_than_ideal: list[dict[str, Any]] = []
    greater_than_ideal: list[dict[str, Any]] = []
    cell_id = 0

    for index in np.ndindex(real_counts.shape):
        ranges = [
            (float(edge_values[axis][axis_index]), float(edge_values[axis][axis_index + 1]))
            for axis, axis_index in enumerate(index)
        ]
        real_count = int(round(float(real_counts[index])))
        ideal_count = int(round(float(ideal_counts[index])))
        cell = _cell_record(mode, cell_id, ranges, real_count, ideal_count)
        cells[str(cell_id)] = cell

        difference = ideal_count - real_count
        if difference > 0:
            less_than_ideal.append({**cell, "diff": difference, "needed_count": difference})
        elif difference < 0:
            greater_than_ideal.append({**cell, "diff": -difference, "extra_count": -difference})

        cell_id += 1

    return cells, less_than_ideal, greater_than_ideal


def cell_id(item: dict[str, Any]) -> int:
    for key in ("id", "square_id", "cube_id"):
        if key in item:
            return int(item[key])
    raise KeyError("Cell item is missing id/square_id/cube_id.")


def needed_count(item: dict[str, Any]) -> int:
    if "needed_count" in item:
        return max(0, int(math.ceil(float(item["needed_count"]))))
    if "diff" in item:
        return max(0, int(math.ceil(float(item["diff"]))))
    return max(0, int(math.ceil(float(item.get("ideal_count", 0)) - float(item.get("real_count", 0)))))


def normalize_cells(cells: dict[str, Any] | list[dict[str, Any]]) -> list[dict[str, Any]]:
    values = cells.values() if isinstance(cells, dict) else cells
    return sorted((dict(value) for value in values), key=cell_id)


def _range_for_axis(cell: dict[str, Any], mode: str, axis: int) -> tuple[float, float]:
    label = feature_mode_spec(mode)["labels"][axis]
    if f"{label}_range" in cell:
        value_range = cell[f"{label}_range"]
        return float(value_range[0]), float(value_range[1])
    if mode == "angle":
        if axis == 0:
            return float(cell["theta_a_min"]), float(cell["theta_a_max"])
        return float(cell["theta_e_min"]), float(cell["theta_e_max"])
    fallback = ["x_range", "y_range", "z_range"][axis]
    value_range = cell[fallback]
    return float(value_range[0]), float(value_range[1])


def cell_contains(cell: dict[str, Any], values: list[float], mode: str, *, epsilon: float = 1e-5) -> bool:
    for axis, value in enumerate(values):
        lower, upper = _range_for_axis(cell, mode, axis)
        if not (lower - epsilon <= float(value) < upper + epsilon):
            return False
    return True


def find_cell_id(
    values: list[float],
    cells: dict[str, Any] | list[dict[str, Any]],
    *,
    mode: str,
) -> int | None:
    for cell in normalize_cells(cells):
        if cell_contains(cell, values, mode):
            return cell_id(cell)
    return None


def build_cell_hash_map(
    points: list[dict[str, Any]],
    cells: dict[str, Any] | list[dict[str, Any]],
    *,
    mode: str,
    outlier_hashes: set[int] | None = None,
) -> dict[str, list[int]]:
    outlier_hashes = outlier_hashes or set()
    cell_to_hashes: dict[str, list[int]] = defaultdict(list)
    for point in points:
        image_hash = point.get("hash_id")
        if image_hash is None or int(image_hash) in outlier_hashes:
            continue
        assigned_id = find_cell_id(point["values"], cells, mode=mode)
        if assigned_id is not None:
            cell_to_hashes[str(assigned_id)].append(int(image_hash))
    return {key: sorted(set(values)) for key, values in sorted(cell_to_hashes.items(), key=lambda item: int(item[0]))}


def filter_generated_features(
    feature_dir: str | Path,
    output_dir: str | Path,
    cells: dict[str, Any] | list[dict[str, Any]],
    less_than_ideal: list[dict[str, Any]],
    *,
    mode: str,
    clean_output: bool,
) -> list[str]:
    """Copy only generated features that actually land in target underfilled bins."""
    source_root = Path(feature_dir)
    destination_root = Path(output_dir)
    if clean_output and destination_root.exists():
        shutil.rmtree(destination_root)
    destination_root.mkdir(parents=True, exist_ok=True)

    target_ids = {cell_id(item) for item in less_than_ideal}
    copied_files: list[str] = []
    for point in load_feature_points(source_root, mode):
        assigned_id = find_cell_id(point["values"], cells, mode=mode)
        if assigned_id not in target_ids:
            continue

        source = Path(point["path"])
        destination = destination_root / source.relative_to(source_root)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        copied_files.append(str(destination))
    return copied_files


def select_added_features(
    used_feature_dir: str | Path,
    cells: dict[str, Any] | list[dict[str, Any]],
    less_than_ideal: list[dict[str, Any]],
    *,
    mode: str,
    seed: int = 0,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rng = np.random.default_rng(seed)
    less_by_id = {cell_id(item): item for item in less_than_ideal}
    candidates_by_cell: dict[int, list[dict[str, Any]]] = defaultdict(list)

    for point in load_feature_points(used_feature_dir, mode):
        assigned_id = find_cell_id(point["values"], cells, mode=mode)
        if assigned_id in less_by_id:
            candidates_by_cell[int(assigned_id)].append(point)

    selected: list[dict[str, Any]] = []
    less_after: list[dict[str, Any]] = []
    labels = feature_mode_spec(mode)["labels"]

    for current_id, less_item in sorted(less_by_id.items()):
        needed = needed_count(less_item)
        candidates = candidates_by_cell.get(current_id, [])
        # When a bin receives too many generated samples, keep a seeded subset so
        # repeated runs are reproducible.
        if len(candidates) > needed:
            chosen_indices = rng.choice(len(candidates), size=needed, replace=False)
            candidates = [candidates[int(index)] for index in chosen_indices]

        for candidate in candidates:
            selected_item = {
                "id": current_id,
                f"{feature_mode_spec(mode)['cell_name']}_id": current_id,
                "feature_key": candidate["key"],
                "feature_path": candidate["path"],
            }
            selected_item.update({label: value for label, value in zip(labels, candidate["values"])})
            selected.append(selected_item)

        remaining = needed - len(candidates)
        if remaining > 0:
            updated = {**less_item, "diff": remaining, "needed_count": remaining}
            less_after.append(updated)

    return selected, less_after

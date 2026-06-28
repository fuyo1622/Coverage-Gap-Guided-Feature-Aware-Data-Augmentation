"""Shared JSON, feature-file, and legacy bin helpers for augmentation scripts.

The augmentation code still accepts several JSON shapes produced by earlier
experiments. These helpers centralize that compatibility layer so the pipeline
can use clearer "bin" terminology without breaking old result folders.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable


JSON_INDENT = 2


def load_json(path: str | Path, default: Any | None = None) -> Any:
    file_path = Path(path)
    if not file_path.exists():
        if default is not None:
            return default
        raise FileNotFoundError(f"JSON file not found: {file_path}")
    with file_path.open("r", encoding="utf-8") as file:
        return json.load(file)


def dump_json(data: Any, path: str | Path) -> None:
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with file_path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=JSON_INDENT, ensure_ascii=False)


def iter_feature_files(
    feature_dir: str | Path,
    *,
    suffix: str = ".json",
    filename_contains: str | None = None,
    exclude_dirs: Iterable[str | Path] | None = None,
) -> list[Path]:
    """Collect feature JSON files while optionally excluding generated outputs."""
    root = Path(feature_dir)
    excluded = {Path(path).resolve() for path in (exclude_dirs or [])}
    files: list[Path] = []
    for file_path in root.rglob(f"*{suffix}"):
        if not file_path.is_file():
            continue
        resolved_parent = file_path.parent.resolve()
        if any(resolved_parent == item or item in resolved_parent.parents for item in excluded):
            continue
        if filename_contains and filename_contains not in file_path.name:
            continue
        files.append(file_path)
    return sorted(files)


def relative_stem(path: str | Path, root: str | Path) -> str:
    """Return a stable slash-separated key used by filename hash mappings."""
    return Path(path).resolve().relative_to(Path(root).resolve()).with_suffix("").as_posix()


def load_angle_point(feature_path: str | Path) -> tuple[float, float] | None:
    """Return (theta_a, theta_e) from a feature JSON whose angle is [theta_e, theta_a]."""
    data = load_json(feature_path)
    angles = data.get("angle")
    if not isinstance(angles, list) or len(angles) < 2:
        return None
    return float(angles[1]), float(angles[0])


def load_angle_points(
    feature_dir: str | Path,
    *,
    filename_contains: str | None = None,
    exclude_dirs: Iterable[str | Path] | None = None,
) -> list[dict[str, Any]]:
    root = Path(feature_dir)
    points: list[dict[str, Any]] = []
    for file_path in iter_feature_files(
        root,
        filename_contains=filename_contains,
        exclude_dirs=exclude_dirs,
    ):
        point = load_angle_point(file_path)
        if point is None:
            continue
        points.append(
            {
                "path": str(file_path),
                "key": relative_stem(file_path, root),
                "theta_a": point[0],
                "theta_e": point[1],
            }
        )
    return points


def square_contains(square: dict[str, Any], theta_a: float, theta_e: float) -> bool:
    """Check whether an angle point falls inside a legacy square/bin record."""
    if "theta_a_min" in square:
        x_min = float(square["theta_a_min"])
        x_max = float(square["theta_a_max"])
        y_min = float(square["theta_e_min"])
        y_max = float(square["theta_e_max"])
    else:
        x_min = float(square["x_range"][0])
        x_max = float(square["x_range"][1])
        y_min = float(square["y_range"][0])
        y_max = float(square["y_range"][1])
    if theta_a == x_max and theta_e == y_max:
        return True
    return x_min <= theta_a < x_max and y_min <= theta_e < y_max


def square_id(square: dict[str, Any]) -> int:
    if "square_id" in square:
        return int(square["square_id"])
    return int(square["id"])


def normalize_squares(squares: dict[str, Any] | list[dict[str, Any]]) -> list[dict[str, Any]]:
    if isinstance(squares, dict):
        items = squares.values()
    else:
        items = squares
    return sorted((dict(item) for item in items), key=square_id)


def find_square_id(
    theta_a: float,
    theta_e: float,
    squares: dict[str, Any] | list[dict[str, Any]],
) -> int | None:
    for square in normalize_squares(squares):
        if square_contains(square, theta_a, theta_e):
            return square_id(square)
    return None

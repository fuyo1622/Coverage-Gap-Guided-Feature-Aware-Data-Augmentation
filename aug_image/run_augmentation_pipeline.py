"""Orchestrate one Chapter 4.2 feature-balancing augmentation iteration.

The pipeline analyzes the current feature distribution, chooses source images
from underrepresented bins, generates augmentation videos, converts videos back
to images, optionally runs gen_feature on those images, and records a summary of
what changed in this iteration.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:
    from .common import dump_json, load_json
    from .feature_space import (
        analyze_feature_distribution,
        build_cell_hash_map,
        filter_generated_features,
        filter_iqr_outliers,
        load_feature_points,
        select_added_features,
    )
    from .build_filename_map import build_filename_map
    from .invert_filename_map import invert_mapping
except ImportError:
    from common import dump_json, load_json
    from feature_space import (
        analyze_feature_distribution,
        build_cell_hash_map,
        filter_generated_features,
        filter_iqr_outliers,
        load_feature_points,
        select_added_features,
    )
    from build_filename_map import build_filename_map
    from invert_filename_map import invert_mapping


MODE_PATHS = {
    # Output filenames keep the angle/position families separate while using the
    # current theta_* naming for angle-bin artifacts.
    "angle": {
        "cells": "theta_squares.json",
        "less": "theta_less_than_ideal.json",
        "greater": "theta_greater_than_ideal.json",
        "hashes": "r_square_id_to_hashes.json",
        "processed": "r_processed_images.json",
        "selected": "r_selected_images.json",
        "videos": "output_r_angle_videos",
        "generated_videos": "r_generated_videos.json",
        "rotated_videos": "output_r_angle_videos_done",
        "rotated_manifest": "r_rotated_videos.json",
        "images": "output_r_angle_images",
        "frames_manifest": "r_extracted_frames.json",
        "features": "output_r_angle_features",
        "used_features": "output_r_angle_features_used",
        "selected_added": "theta_selected_added_features.json",
        "less_after": "theta_less_than_ideal_after.json",
        "outliers": None,
        "default_lora_config": "aug_image/lora_config.example.yaml",
        "legacy_candidates": {},
    },
    "pos": {
        "cells": "pos_cubes.json",
        "less": "pos_less_than_ideal.json",
        "greater": "pos_greater_than_ideal.json",
        "hashes": "pos_cube_to_hashes.json",
        "processed": "processed_images_pos.json",
        "selected": "pos_selected_images.json",
        "videos": "output_pos_videos",
        "generated_videos": "pos_generated_videos.json",
        "rotated_videos": "output_pos_videos_done",
        "rotated_manifest": "pos_rotated_videos.json",
        "images": "output_pos_images",
        "frames_manifest": "pos_extracted_frames.json",
        "features": "output_pos_features",
        "used_features": "output_pos_features_used",
        "selected_added": "pos_selected_added_features.json",
        "less_after": "pos_less_than_ideal_after.json",
        "outliers": "pos_outliers.json",
        "default_lora_config": "aug_image/pos_lora_config.example.yaml",
        "legacy_candidates": {
            "cells": ["pos_cubes_part.json"],
            "less": ["pos_less_than_ideal_part.json"],
            "greater": ["pos_greater_than_ideal_part.json"],
            "hashes": ["pos_cube_to_hashes_part.json"],
            "less_after": ["pos_less_than_ideal_after_part.json"],
            "outliers": ["pos_outliers_part.json"],
            "used_features": ["output_pos_features_used_part"],
        },
    },
}


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def resolve_path(path: str | Path | None, base_dir: str | Path | None = None) -> Path | None:
    if path is None:
        return None
    value = Path(path)
    if value.is_absolute():
        return value
    return (Path(base_dir) if base_dir else repo_root()) / value


def run_command(command: list[Any]) -> None:
    """Run a child stage with cache folders pinned inside the project tree."""
    print("\n" + " ".join(str(part) for part in command))

    env = os.environ.copy()
    cache_root = repo_root() / ".cache"
    cache_root.mkdir(exist_ok=True)
    env.setdefault("MPLCONFIGDIR", str(cache_root / "matplotlib"))
    env.setdefault("HF_HOME", str(cache_root / "huggingface"))
    subprocess.run([str(part) for part in command], check=True, env=env)


def build_paths(args: argparse.Namespace) -> dict[str, Path]:
    work_dir = args.work_dir
    mode_paths = MODE_PATHS[args.feature_mode]
    # All intermediate files are centralized under work_dir so one augmentation
    # iteration can be inspected, archived, or reused as a reference run.
    return {
        "filename_to_number": work_dir / "filename_to_number.json",
        "number_to_filename": work_dir / "number_to_filename.json",
        "squares": work_dir / mode_paths["cells"],
        "less": work_dir / mode_paths["less"],
        "greater": work_dir / mode_paths["greater"],
        "square_hashes": work_dir / mode_paths["hashes"],
        "processed": work_dir / mode_paths["processed"],
        "selected_images": work_dir / mode_paths["selected"],
        "videos": work_dir / mode_paths["videos"],
        "generated_videos": work_dir / mode_paths["generated_videos"],
        "rotated_videos": work_dir / mode_paths["rotated_videos"],
        "rotated_manifest": work_dir / mode_paths["rotated_manifest"],
        "extracted_images": work_dir / mode_paths["images"],
        "extracted_manifest": work_dir / mode_paths["frames_manifest"],
        "generated_features": work_dir / mode_paths["features"],
        "used_features": work_dir / mode_paths["used_features"],
        "selected_added": work_dir / mode_paths["selected_added"],
        "less_after": work_dir / mode_paths["less_after"],
        "outliers": work_dir / mode_paths["outliers"] if mode_paths["outliers"] else None,
        "summary": work_dir / "augmentation_summary.json",
    }


def _reference_candidate(args: argparse.Namespace, key: str) -> Path | None:
    if not args.reference_work_dir:
        return None
    mode_paths = MODE_PATHS[args.feature_mode]
    candidates = [mode_paths[key], *mode_paths.get("legacy_candidates", {}).get(key, [])]
    for filename in candidates:
        candidate = args.reference_work_dir / filename
        if candidate.exists():
            return candidate
    return args.reference_work_dir / mode_paths[key]


def _existing(path: Path | None) -> Path | None:
    return path if path and path.exists() else None


def _load_current_less(args: argparse.Namespace) -> tuple[list[dict[str, Any]], Path | None]:
    if args.less_file:
        return load_json(args.less_file), args.less_file
    if args.reference_work_dir:
        less_after = _reference_candidate(args, "less_after")
        if less_after.exists():
            return load_json(less_after), less_after
        less_initial = _reference_candidate(args, "less")
        return load_json(less_initial), less_initial
    raise FileNotFoundError("No current less-than-ideal file was provided.")


def _load_or_build_filename_maps(args: argparse.Namespace, paths: dict[str, Path]) -> tuple[dict[str, int], dict[str, str]]:
    # Hash maps give every feature/image pair a stable numeric id. Reusing them
    # across iterations keeps processed-image tracking consistent.
    filename_source = _existing(args.filename_to_number_file) or _existing(
        args.reference_work_dir / "filename_to_number.json" if args.reference_work_dir else None
    )
    number_source = _existing(args.number_to_filename_file) or _existing(
        args.reference_work_dir / "number_to_filename.json" if args.reference_work_dir else None
    )

    if filename_source:
        filename_to_number = load_json(filename_source)
    else:
        filename_to_number = build_filename_map(args.feature_dir, ".json")

    if number_source:
        number_to_filename = load_json(number_source)
    else:
        number_to_filename = invert_mapping(filename_to_number)

    dump_json(filename_to_number, paths["filename_to_number"])
    dump_json(number_to_filename, paths["number_to_filename"])
    return filename_to_number, number_to_filename


def _copy_processed_state(args: argparse.Namespace, paths: dict[str, Path]) -> None:
    processed_source = _existing(args.processed_file) or _existing(_reference_candidate(args, "processed"))
    if processed_source:
        dump_json(load_json(processed_source, default=[]), paths["processed"])
    elif not paths["processed"].exists():
        dump_json([], paths["processed"])


def run_distribution_stages(args: argparse.Namespace, paths: dict[str, Path]) -> dict[str, Any]:
    reference_squares = _existing(args.squares_file) or _existing(_reference_candidate(args, "cells"))
    if reference_squares:
        # Later augmentation rounds must reuse the original bin boundaries; only
        # the remaining underrepresented-bin list is allowed to change.
        print("\n[1/5] Reusing reference feature-space bins and current less-than-ideal file")
        filename_to_number, _number_to_filename = _load_or_build_filename_maps(args, paths)
        squares = load_json(reference_squares)
        less_than_ideal, less_source = _load_current_less(args)

        greater_source = _existing(args.greater_file) or _existing(
            _reference_candidate(args, "greater")
        )
        square_hashes_source = _existing(args.square_hashes_file) or _existing(
            _reference_candidate(args, "hashes")
        )

        dump_json(squares, paths["squares"])
        dump_json(less_than_ideal, paths["less"])
        dump_json(load_json(greater_source, default=[]) if greater_source else [], paths["greater"])

        if square_hashes_source:
            square_to_hashes = load_json(square_hashes_source)
        else:
            points = load_feature_points(
                args.feature_dir,
                args.feature_mode,
                filename_contains=args.filename_contains,
                filename_to_number=filename_to_number,
            )
            outlier_hashes = set(load_json(_reference_candidate(args, "outliers"), default=[])) if paths["outliers"] else set()
            square_to_hashes = build_cell_hash_map(
                points,
                squares,
                mode=args.feature_mode,
                outlier_hashes={int(value) for value in outlier_hashes},
            )
        dump_json(square_to_hashes, paths["square_hashes"])
        _copy_processed_state(args, paths)

        print(
            f"Reused {len(squares)} reference bins from {reference_squares}; "
            f"current less file: {less_source}; hashes for {len(square_to_hashes)} populated bins."
        )
        return {
            "reused_reference_bins": True,
            "reference_bins_file": str(reference_squares),
            "current_less_file": str(less_source),
            "bin_count": len(squares),
            "less_bin_count": len(less_than_ideal),
            "greater_bin_count": len(load_json(paths["greater"], default=[])),
            "populated_bin_count": len(square_to_hashes),
            "outlier_count": len(load_json(paths["outliers"], default=[])) if paths["outliers"] and paths["outliers"].exists() else 0,
        }

    print(f"\n[1/5] Building initial {args.feature_mode} feature-space distribution files")
    filename_to_number, _number_to_filename = _load_or_build_filename_maps(args, paths)

    # The first iteration builds bin boundaries from the original feature set.
    # Later iterations should pass --reference-work-dir to reuse those boundaries.
    points = load_feature_points(
        args.feature_dir,
        args.feature_mode,
        filename_contains=args.filename_contains,
        filename_to_number=filename_to_number,
    )
    outlier_hashes: list[int] = []
    if args.feature_mode == "pos" and args.pos_outlier_method == "iqr":
        points, outlier_hashes = filter_iqr_outliers(points, k=args.pos_iqr_k)
        if paths["outliers"]:
            dump_json(outlier_hashes, paths["outliers"])

    squares, less_than_ideal, greater_than_ideal = analyze_feature_distribution(
        points,
        mode=args.feature_mode,
        bins=args.bins,
    )
    dump_json(squares, paths["squares"])
    dump_json(less_than_ideal, paths["less"])
    dump_json(greater_than_ideal, paths["greater"])

    square_to_hashes = build_cell_hash_map(
        points,
        squares,
        mode=args.feature_mode,
        outlier_hashes=set(outlier_hashes),
    )
    dump_json(square_to_hashes, paths["square_hashes"])

    _copy_processed_state(args, paths)

    print(
        f"Saved {len(squares)} bins, {len(less_than_ideal)} underrepresented bins, "
        f"hashes for {len(square_to_hashes)} populated bins, and {len(outlier_hashes)} outliers."
    )
    return {
        "reused_reference_bins": False,
        "reference_bins_file": None,
        "current_less_file": str(paths["less"]),
        "bin_count": len(squares),
        "less_bin_count": len(less_than_ideal),
        "greater_bin_count": len(greater_than_ideal),
        "populated_bin_count": len(square_to_hashes),
        "outlier_count": len(outlier_hashes),
    }


def run_generation_stage(args: argparse.Namespace, paths: dict[str, Path]) -> None:
    if args.generation_mode == "skip":
        print("\n[2/5] Skipping video generation stage")
        return

    print("\n[2/5] Selecting/generating augmentation videos with generate_videos.py")
    command: list[Any] = [
        args.python_exe,
        Path(__file__).resolve().parent / "generate_videos.py",
        "--less-file",
        paths["less"],
        "--square-hashes",
        paths["square_hashes"],
        "--number-to-filename",
        paths["number_to_filename"],
        "--processed-file",
        paths["processed"],
        "--image-root",
        args.image_dir,
        "--image-extensions",
        ",".join(args.image_extensions),
        "--output-dir",
        paths["videos"],
        "--selection-output",
        paths["selected_images"],
        "--generated-output",
        paths["generated_videos"],
        "--num-images",
        args.num_images,
        "--seed",
        args.seed,
        "--model-id",
        args.model_id,
        "--height",
        args.video_height,
        "--width",
        args.video_width,
        "--num-frames",
        args.num_frames,
        "--fps",
        args.fps,
        "--guidance-scale",
        args.guidance_scale,
        "--num-inference-steps",
        args.num_inference_steps,
        "--decode-chunk-size",
        args.decode_chunk_size,
    ]
    if args.lora_config:
        command.extend(["--lora-config", args.lora_config])
    if args.update_processed:
        command.append("--update-processed")
    if not args.cpu_offload:
        command.append("--no-cpu-offload")

    run_command(command)


def run_video_to_image_stages(args: argparse.Namespace, paths: dict[str, Path]) -> None:
    if args.generation_mode != "run":
        print("\n[3/5] Skipping rotate/v2i because generation-mode is not 'run'")
        return

    print("\n[3/5] Restoring generated video orientation and extracting frames")
    run_command(
        [
            args.python_exe,
            Path(__file__).resolve().parent / "restore_video_orientation.py",
            "--input-dir",
            paths["videos"],
            "--output-dir",
            paths["rotated_videos"],
            "--manifest",
            paths["generated_videos"],
            "--manifest-output",
            paths["rotated_manifest"],
        ]
    )
    run_command(
        [
            args.python_exe,
            Path(__file__).resolve().parent / "extract_video_frames.py",
            "--source-dir",
            paths["rotated_videos"],
            "--output-dir",
            paths["extracted_images"],
            "--manifest",
            paths["rotated_manifest"],
            "--manifest-output",
            paths["extracted_manifest"],
        ]
    )


def run_generated_feature_stage(args: argparse.Namespace, paths: dict[str, Path]) -> Path | None:
    if args.generated_feature_dir:
        print("\n[4/5] Using provided generated feature directory")
        return args.generated_feature_dir

    if not args.run_gen_feature:
        print("\n[4/5] Skipping gen_feature for generated images")
        return None

    print("\n[4/5] Running gen_feature on extracted augmented images")
    command: list[Any] = [
        args.python_exe,
        args.gen_feature_script,
        "--image-dir",
        paths["extracted_images"],
        "--feature-dir",
        paths["generated_features"],
    ]
    if args.gen_feature_config:
        command.extend(["--config", args.gen_feature_config])
    run_command(command)
    return paths["generated_features"]


def run_update_stage(args: argparse.Namespace, paths: dict[str, Path], generated_feature_dir: Path | None) -> None:
    if generated_feature_dir is None:
        print(
            "\n[5/5] No generated features were provided. "
            f"Selection output is available at {paths['selected_images']}."
        )
        return

    print("\n[5/5] Filtering generated features and updating less-than-ideal bins")
    copied_files = filter_generated_features(
        generated_feature_dir,
        paths["used_features"],
        load_json(paths["squares"]),
        load_json(paths["less"]),
        mode=args.feature_mode,
        clean_output=args.clean_used_features,
    )
    selected, less_after = select_added_features(
        paths["used_features"],
        load_json(paths["squares"]),
        load_json(paths["less"]),
        mode=args.feature_mode,
        seed=args.seed,
    )
    dump_json(selected, paths["selected_added"])
    dump_json(less_after, paths["less_after"])
    print(
        f"Accepted {len(copied_files)} generated feature files; "
        f"selected {len(selected)} additions; {len(less_after)} bins still need samples."
    )


def _load_count(path: Path | None) -> int:
    if not path or not path.exists():
        return 0
    data = load_json(path, default=[])
    if isinstance(data, dict):
        return len(data)
    return len(data or [])


def _selected_image_preview(path: Path, limit: int = 10) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    selected = load_json(path, default=[])
    preview = []
    for item in selected[:limit]:
        preview.append(
            {
                "bin_id": item.get("square_id", item.get("cube_id", item.get("id"))),
                "image_hash": item.get("image_hash"),
                "filename_key": item.get("filename_key"),
                "image_path": item.get("image_path"),
            }
        )
    return preview


def _count_json_files(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(1 for file_path in path.rglob("*.json") if file_path.is_file())


def _count_lora_configs(args: argparse.Namespace) -> int:
    try:
        from generate_videos import load_lora_configs
    except ImportError:
        from .generate_videos import load_lora_configs

    lora_args = argparse.Namespace(lora_config=args.lora_config, lora_path=[])
    return len(load_lora_configs(lora_args))


def _verify_reference_bins(args: argparse.Namespace, paths: dict[str, Path]) -> bool | None:
    if not args.reference_work_dir:
        return None
    reference_bins = _existing(args.squares_file) or _existing(_reference_candidate(args, "cells"))
    if not reference_bins or not paths["squares"].exists():
        return None
    return reference_bins.read_text(encoding="utf-8") == paths["squares"].read_text(encoding="utf-8")


def write_summary(
    args: argparse.Namespace,
    paths: dict[str, Path],
    distribution_summary: dict[str, Any],
    generated_feature_dir: Path | None,
) -> None:
    # This summary is deliberately file-path heavy so a run can be audited or
    # resumed without reading every intermediate JSON by hand.
    selected_image_count = _load_count(paths["selected_images"])
    generated_video_count = _load_count(paths["generated_videos"])
    rotated_video_count = _load_count(paths["rotated_manifest"])
    extracted_video_count = _load_count(paths["extracted_manifest"])
    extracted_frame_count = 0
    if paths["extracted_manifest"].exists():
        extracted_frame_count = sum(int(item.get("frame_count", 0)) for item in load_json(paths["extracted_manifest"], default=[]))
    lora_config_count = _count_lora_configs(args)

    summary = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "feature_mode": args.feature_mode,
        "generation_mode": args.generation_mode,
        "image_dir": str(args.image_dir),
        "feature_dir": str(args.feature_dir),
        "work_dir": str(args.work_dir),
        "reference_work_dir": str(args.reference_work_dir) if args.reference_work_dir else None,
        "reference_bins_match": _verify_reference_bins(args, paths),
        "bins": {
            "file": str(paths["squares"]),
            "count": distribution_summary.get("bin_count", 0),
            "reused_reference": distribution_summary.get("reused_reference_bins", False),
            "reference_file": distribution_summary.get("reference_bins_file"),
        },
        "less": {
            "input_file": str(paths["less"]),
            "source_file": distribution_summary.get("current_less_file"),
            "before_count": distribution_summary.get("less_bin_count", 0),
            "after_file": str(paths["less_after"]) if paths["less_after"].exists() else None,
            "after_count": _load_count(paths["less_after"]),
        },
        "greater": {
            "file": str(paths["greater"]),
            "count": distribution_summary.get("greater_bin_count", 0),
        },
        "hashing": {
            "filename_to_number": str(paths["filename_to_number"]),
            "number_to_filename": str(paths["number_to_filename"]),
            "bin_to_hashes": str(paths["square_hashes"]),
            "populated_bin_count": distribution_summary.get("populated_bin_count", 0),
            "processed_file": str(paths["processed"]),
            "processed_count": _load_count(paths["processed"]),
        },
        "outliers": {
            "file": str(paths["outliers"]) if paths["outliers"] else None,
            "count": distribution_summary.get("outlier_count", 0),
        },
        "selection": {
            "file": str(paths["selected_images"]),
            "selected_image_count": selected_image_count,
            "num_images_requested": args.num_images,
            "preview": _selected_image_preview(paths["selected_images"]),
        },
        "generation": {
            "lora_config": str(args.lora_config) if args.lora_config else None,
            "lora_config_count": lora_config_count,
            "generated_videos_file": str(paths["generated_videos"]),
            "generated_video_count": generated_video_count,
            "planned_video_count": selected_image_count * lora_config_count,
        },
        "video_to_image": {
            "rotated_manifest": str(paths["rotated_manifest"]),
            "rotated_video_count": rotated_video_count,
            "extracted_manifest": str(paths["extracted_manifest"]),
            "extracted_video_count": extracted_video_count,
            "extracted_frame_count": extracted_frame_count,
        },
        "generated_features": {
            "source_dir": str(generated_feature_dir) if generated_feature_dir else None,
            "used_dir": str(paths["used_features"]),
            "accepted_feature_file_count": _count_json_files(paths["used_features"]),
            "selected_added_count": _load_count(paths["selected_added"]),
            "selected_added_file": str(paths["selected_added"]) if paths["selected_added"].exists() else None,
        },
    }
    dump_json(summary, paths["summary"])
    print(f"\nsummary={paths['summary']}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run one Chapter 4.2 augmentation iteration from original images and features."
    )
    parser.add_argument("--feature-mode", choices=["angle", "pos"], default="angle", help="Feature distribution to balance.")
    parser.add_argument("--image-dir", required=True, help="Original image directory.")
    parser.add_argument("--feature-dir", required=True, help="Original feature directory from gen_feature.")
    parser.add_argument("--work-dir", default="aug_image_run", help="Directory for all intermediate and final augmentation outputs.")
    parser.add_argument("--reference-work-dir", default=None, help="Previous/initial pipeline work directory whose bin and mapping files should be reused.")
    parser.add_argument("--squares-file", default=None, help="Explicit reference bin JSON. Prevents recomputing bin boundaries.")
    parser.add_argument("--less-file", default=None, help="Explicit current less-than-ideal JSON, usually a previous *_less_than_ideal_after.json.")
    parser.add_argument("--greater-file", default=None, help="Optional reference greater-than-ideal JSON.")
    parser.add_argument("--filename-to-number-file", default=None, help="Optional reference filename_to_number.json.")
    parser.add_argument("--number-to-filename-file", default=None, help="Optional reference number_to_filename.json.")
    parser.add_argument("--square-hashes-file", default=None, help="Optional reference bin-to-hashes JSON.")
    parser.add_argument("--processed-file", default=None, help="Optional processed image hash JSON to carry across iterations.")
    parser.add_argument("--python-exe", default=sys.executable, help="Python executable used for subprocess stages.")
    parser.add_argument("--bins", type=int, default=17, help="Number of bins per feature axis.")
    parser.add_argument("--pos-outlier-method", choices=["iqr", "none"], default="iqr", help="Outlier filtering used before initial pos bin analysis.")
    parser.add_argument("--pos-iqr-k", type=float, default=2.0, help="IQR multiplier for pos outlier filtering.")
    parser.add_argument("--filename-contains", default=None, help="Optional feature filename substring filter.")
    parser.add_argument("--image-extensions", nargs="+", default=[".jpg", ".jpeg", ".png"], help="Image extensions generate_videos.py may use.")
    parser.add_argument("--num-images", type=int, default=3, help="Number of source images to select for this iteration.")
    parser.add_argument("--seed", type=int, default=3759, help="Seed for selection and generation.")
    parser.add_argument("--generation-mode", choices=["run", "skip"], default="run", help="Run video generation or skip it when generated features are supplied separately.")
    parser.add_argument("--lora-config", default=None, help="YAML/JSON lora_configs file for generate_videos.py. Defaults depend on --feature-mode.")
    parser.add_argument("--model-id", default="THUDM/CogVideoX1.5-5B-I2V", help="CogVideoX model id or local path.")
    parser.add_argument("--cpu-offload", action=argparse.BooleanOptionalAction, default=True, help="Forwarded to generate_videos.py.")
    parser.add_argument("--update-processed", action="store_true", help="Update processed image hashes after successful generation.")
    parser.add_argument("--video-height", type=int, default=720, help="Generated video height.")
    parser.add_argument("--video-width", type=int, default=720, help="Generated video width.")
    parser.add_argument("--num-frames", type=int, default=41, help="Generated video frame count.")
    parser.add_argument("--fps", type=int, default=8, help="Generated video fps.")
    parser.add_argument("--guidance-scale", type=float, default=7.0, help="Generation guidance scale.")
    parser.add_argument("--num-inference-steps", type=int, default=50, help="Generation inference steps.")
    parser.add_argument("--decode-chunk-size", type=int, default=2, help="CPU VAE decode chunk size.")
    parser.add_argument("--run-gen-feature", action="store_true", help="Run gen_feature on extracted augmented images.")
    parser.add_argument("--gen-feature-script", default="gen_feature/run_feature_pipeline.py", help="Path to gen_feature/run_feature_pipeline.py.")
    parser.add_argument("--gen-feature-config", default=None, help="Optional gen_feature YAML config.")
    parser.add_argument("--generated-feature-dir", default=None, help="Existing generated feature directory to filter/update directly.")
    parser.add_argument("--clean-used-features", action=argparse.BooleanOptionalAction, default=True, help="Clean accepted generated feature directory before filtering.")
    args = parser.parse_args()

    args.image_dir = resolve_path(args.image_dir)
    args.feature_dir = resolve_path(args.feature_dir)
    args.work_dir = resolve_path(args.work_dir)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    args.reference_work_dir = resolve_path(args.reference_work_dir) if args.reference_work_dir else None
    args.squares_file = resolve_path(args.squares_file) if args.squares_file else None
    args.less_file = resolve_path(args.less_file) if args.less_file else None
    args.greater_file = resolve_path(args.greater_file) if args.greater_file else None
    args.filename_to_number_file = resolve_path(args.filename_to_number_file) if args.filename_to_number_file else None
    args.number_to_filename_file = resolve_path(args.number_to_filename_file) if args.number_to_filename_file else None
    args.square_hashes_file = resolve_path(args.square_hashes_file) if args.square_hashes_file else None
    args.processed_file = resolve_path(args.processed_file) if args.processed_file else None
    if args.lora_config:
        args.lora_config = resolve_path(args.lora_config)
    else:
        args.lora_config = resolve_path(MODE_PATHS[args.feature_mode]["default_lora_config"])
    args.gen_feature_script = resolve_path(args.gen_feature_script)
    args.gen_feature_config = resolve_path(args.gen_feature_config) if args.gen_feature_config else None
    args.generated_feature_dir = resolve_path(args.generated_feature_dir) if args.generated_feature_dir else None
    return args


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    args = parse_args()
    paths = build_paths(args)
    distribution_summary = run_distribution_stages(args, paths)
    run_generation_stage(args, paths)
    run_video_to_image_stages(args, paths)
    generated_feature_dir = run_generated_feature_stage(args, paths)
    run_update_stage(args, paths, generated_feature_dir)
    write_summary(args, paths, distribution_summary, generated_feature_dir)
    print(f"\nwork_dir={args.work_dir}")


if __name__ == "__main__":
    main()

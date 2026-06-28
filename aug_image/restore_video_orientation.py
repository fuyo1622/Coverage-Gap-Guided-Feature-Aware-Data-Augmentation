"""Restore generated video orientation before frame extraction.

Some LoRAs are driven by rotating the input image before generation. The
generated video must be rotated back before frames are extracted and passed to
gen_feature, otherwise the feature calculation sees an unintended viewpoint.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from typing import Any

try:
    from .common import dump_json, load_json
except ImportError:
    from common import dump_json, load_json


def _video_file_clip() -> Any:
    try:
        from moviepy import VideoFileClip
    except ImportError:
        from moviepy.editor import VideoFileClip
    return VideoFileClip


def infer_restore_degrees(video_path: str | Path) -> float:
    """Infer inverse rotation from the original suffix convention: *_90 or *_neg90."""
    suffix_part = Path(video_path).stem.split("_")[-1].lower()
    if suffix_part == "90":
        return -90.0
    if suffix_part == "neg90":
        return 90.0
    return 0.0


def rotate_video(input_path: str | Path, output_path: str | Path, degrees: float | None = None) -> None:
    source = Path(input_path)
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    restore_degrees = infer_restore_degrees(source) if degrees is None else float(degrees)

    if restore_degrees == 0:
        if source.resolve() != destination.resolve():
            shutil.copy2(source, destination)
        return

    VideoFileClip = _video_file_clip()
    clip = VideoFileClip(str(source))
    try:
        if hasattr(clip, "rotated"):
            rotated_clip = clip.rotated(restore_degrees)
        else:
            rotated_clip = clip.rotate(restore_degrees)
        try:
            rotated_clip.write_videofile(str(destination), codec="libx264", audio_codec="aac")
        finally:
            rotated_clip.close()
    finally:
        clip.close()


def _iter_videos(input_dir: str | Path, recursive: bool) -> list[Path]:
    root = Path(input_dir)
    pattern = "**/*.mp4" if recursive else "*.mp4"
    return sorted(path for path in root.glob(pattern) if path.is_file())


def _jobs_from_manifest(manifest_path: str | Path, input_dir: str | Path, output_dir: str | Path) -> list[dict[str, Any]]:
    input_root = Path(input_dir).resolve()
    output_root = Path(output_dir)
    jobs: list[dict[str, Any]] = []

    for item in load_json(manifest_path):
        # The manifest records the exact input rotation used by generate_videos,
        # so it is more reliable than filename suffix inference.
        source = Path(item["video_path"])
        restore_degrees = -float(item.get("rotation", 0))
        try:
            relative = source.resolve().relative_to(input_root)
        except ValueError:
            relative = Path(source.name)
        jobs.append(
            {
                **item,
                "input_video_path": str(source),
                "restore_degrees": restore_degrees,
                "rotated_video_path": str(output_root / relative),
            }
        )
    return jobs


def _jobs_from_folder(input_dir: str | Path, output_dir: str | Path, recursive: bool) -> list[dict[str, Any]]:
    input_root = Path(input_dir).resolve()
    output_root = Path(output_dir)
    jobs: list[dict[str, Any]] = []
    for source in _iter_videos(input_root, recursive):
        relative = source.resolve().relative_to(input_root)
        jobs.append(
            {
                "input_video_path": str(source),
                "restore_degrees": infer_restore_degrees(source),
                "rotated_video_path": str(output_root / relative),
            }
        )
    return jobs


def process_videos(
    input_dir: str | Path,
    output_dir: str | Path,
    *,
    manifest: str | Path | None = None,
    recursive: bool = False,
) -> list[dict[str, Any]]:
    if manifest:
        jobs = _jobs_from_manifest(manifest, input_dir, output_dir)
    else:
        jobs = _jobs_from_folder(input_dir, output_dir, recursive)

    processed: list[dict[str, Any]] = []
    for job in jobs:
        rotate_video(job["input_video_path"], job["rotated_video_path"], job["restore_degrees"])
        processed.append(job)
        print(f"Saved {job['rotated_video_path']}")
    return processed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Restore generated videos to the original image orientation."
    )
    parser.add_argument("--input-dir", default="output_r_angle_videos", help="Directory containing generated mp4 videos.")
    parser.add_argument("--output-dir", default="output_r_angle_videos_done", help="Directory for orientation-restored videos.")
    parser.add_argument("--manifest", default=None, help="Optional r_generated_videos.json manifest from generate_videos.py.")
    parser.add_argument("--manifest-output", default="r_rotated_videos.json", help="Output JSON manifest for restored videos.")
    parser.add_argument("--recursive", action="store_true", help="Search input-dir recursively when no manifest is provided.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    processed = process_videos(
        args.input_dir,
        args.output_dir,
        manifest=args.manifest,
        recursive=args.recursive,
    )
    dump_json(processed, args.manifest_output)
    print(f"Processed {len(processed)} videos.")


if __name__ == "__main__":
    main()

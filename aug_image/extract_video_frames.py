"""Extract image frames from generated mp4 videos.

The output folder becomes the image input for gen_feature. Frames are nested
under a folder named after each video so that features from different generated
videos do not collide.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

try:
    from .common import dump_json, load_json
except ImportError:
    from common import dump_json, load_json


def _iter_videos(source_dir: str | Path, recursive: bool) -> list[Path]:
    root = Path(source_dir)
    pattern = "**/*.mp4" if recursive else "*.mp4"
    return sorted(path for path in root.glob(pattern) if path.is_file())


def _jobs_from_manifest(manifest_path: str | Path, source_dir: str | Path) -> list[Path]:
    source_root = Path(source_dir)
    video_paths: list[Path] = []
    for item in load_json(manifest_path):
        # Prefer the manifest path because it preserves the generated-video
        # metadata. Fall back to source_dir/name when moving run folders.
        video_path = Path(item.get("rotated_video_path", item.get("video_path", "")))
        if video_path.exists():
            video_paths.append(video_path)
        else:
            candidate = source_root / video_path.name
            if candidate.exists():
                video_paths.append(candidate)
    return sorted(video_paths)


def extract_frames_from_video(
    video_path: str | Path,
    output_folder: str | Path,
    *,
    image_extension: str = ".jpg",
    frame_prefix: str = "frame",
    stride: int = 1,
) -> list[str]:
    import cv2

    source = Path(video_path)
    target = Path(output_folder)
    target.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(source))
    frame_index = 0
    saved_index = 0
    frame_paths: list[str] = []
    try:
        while True:
            success, frame = cap.read()
            if not success:
                break
            # Stride makes it possible to reduce near-duplicate frames if a
            # generation run produces more frames than the feature pipeline needs.
            if frame_index % stride == 0:
                frame_path = target / f"{frame_prefix}_{saved_index:05d}{image_extension}"
                cv2.imwrite(str(frame_path), frame)
                frame_paths.append(str(frame_path))
                saved_index += 1
            frame_index += 1
    finally:
        cap.release()
    return frame_paths


def extract_frames_from_folder(
    source_dir: str | Path,
    output_dir: str | Path,
    *,
    manifest: str | Path | None = None,
    recursive: bool = False,
    image_extension: str = ".jpg",
    frame_prefix: str = "frame",
    stride: int = 1,
) -> list[dict[str, Any]]:
    videos = _jobs_from_manifest(manifest, source_dir) if manifest else _iter_videos(source_dir, recursive)
    source_root = Path(source_dir).resolve()
    output_root = Path(output_dir)
    extracted: list[dict[str, Any]] = []

    for video_path in videos:
        try:
            relative_parent = video_path.resolve().parent.relative_to(source_root)
        except ValueError:
            relative_parent = Path()
        video_name = video_path.stem
        # Keep one subfolder per video to preserve provenance through gen_feature.
        target_folder = output_root / relative_parent / video_name
        frames = extract_frames_from_video(
            video_path,
            target_folder,
            image_extension=image_extension,
            frame_prefix=frame_prefix,
            stride=stride,
        )
        extracted.append(
            {
                "video_path": str(video_path),
                "image_dir": str(target_folder),
                "frame_count": len(frames),
                "frames": frames,
            }
        )
        print(f"Extracted {len(frames)} frames from {video_path}")
    return extracted


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract image frames from generated mp4 videos.")
    parser.add_argument("--source-dir", default="output_r_angle_videos_done", help="Directory containing orientation-restored mp4 videos.")
    parser.add_argument("--output-dir", default="output_r_angle_images", help="Directory for extracted frames.")
    parser.add_argument("--manifest", default=None, help="Optional r_rotated_videos.json manifest from restore_video_orientation.py.")
    parser.add_argument("--manifest-output", default="r_extracted_frames.json", help="Output JSON manifest for extracted frames.")
    parser.add_argument("--recursive", action="store_true", help="Search source-dir recursively when no manifest is provided.")
    parser.add_argument("--image-extension", default=".jpg", help="Output frame image extension.")
    parser.add_argument("--frame-prefix", default="frame", help="Output frame filename prefix.")
    parser.add_argument("--stride", type=int, default=1, help="Save every Nth frame.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    extracted = extract_frames_from_folder(
        args.source_dir,
        args.output_dir,
        manifest=args.manifest,
        recursive=args.recursive,
        image_extension=args.image_extension,
        frame_prefix=args.frame_prefix,
        stride=args.stride,
    )
    dump_json(extracted, args.manifest_output)
    print(f"Processed {len(extracted)} videos.")


if __name__ == "__main__":
    main()

"""Shared filesystem and JSON helpers for the feature-generation stages.

All feature-generation stages preserve the input folder layout in their output
folders. For example, `images/session/a.jpg` becomes
`images_pose/session/a.json` or `images_depth/session/a.npz`. Keeping that
contract in one module prevents path mismatches between stages.
"""

import json
from pathlib import Path


DEFAULT_IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")


def parse_extensions(values):
    """Normalize CLI extension values such as `jpg` and `.JPG`."""
    return tuple(ext.lower() if ext.startswith(".") else f".{ext.lower()}" for ext in values)


def iter_image_files(image_dir, extensions=DEFAULT_IMAGE_EXTENSIONS):
    """Yield input images in deterministic order for reproducible batch runs."""
    image_dir = Path(image_dir)
    extensions = {ext.lower() for ext in extensions}
    for path in sorted(image_dir.rglob("*")):
        if path.is_file() and path.suffix.lower() in extensions:
            yield path


def mirrored_path(source_path, input_root, output_root, suffix="", extension=None):
    """Map one input file to its matching output path while preserving subfolders."""
    source_path = Path(source_path).resolve()
    input_root = Path(input_root).resolve()
    output_root = Path(output_root).resolve()
    relative_path = source_path.relative_to(input_root)
    target_extension = extension if extension is not None else relative_path.suffix
    return output_root / relative_path.with_name(f"{relative_path.stem}{suffix}{target_extension}")


def ensure_parent(path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)


def dump_json(path, data, indent=None):
    ensure_parent(path)
    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=indent)


def load_json(path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def candidate_pose_stems(image_stem, fallback_prefix="WB_"):
    """Return possible pose stems for datasets that mix raw and WB_ filenames."""
    yield image_stem
    if not fallback_prefix:
        return

    if image_stem.startswith(fallback_prefix):
        yield image_stem[len(fallback_prefix):]
    else:
        yield f"{fallback_prefix}{image_stem}"


def candidate_pose_paths(image_path, image_root, pose_root, world=False, fallback_prefix="WB_"):
    """Yield candidate 2D or world-pose JSON paths for one image."""
    image_path = Path(image_path).resolve()
    image_root = Path(image_root).resolve()
    pose_root = Path(pose_root).resolve()
    relative_path = image_path.relative_to(image_root)
    suffix = "_world" if world else ""

    for stem in candidate_pose_stems(relative_path.stem, fallback_prefix=fallback_prefix):
        yield pose_root / relative_path.with_name(f"{stem}{suffix}.json")


def candidate_pose_pairs(image_path, image_root, pose_root, fallback_prefix="WB_"):
    """Yield paired 2D/world pose JSON paths for plane estimation."""
    image_path = Path(image_path).resolve()
    image_root = Path(image_root).resolve()
    pose_root = Path(pose_root).resolve()
    relative_path = image_path.relative_to(image_root)

    for stem in candidate_pose_stems(relative_path.stem, fallback_prefix=fallback_prefix):
        yield (
            pose_root / relative_path.with_name(f"{stem}.json"),
            pose_root / relative_path.with_name(f"{stem}_world.json"),
        )

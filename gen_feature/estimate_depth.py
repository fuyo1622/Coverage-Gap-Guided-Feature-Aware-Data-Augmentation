"""Estimate per-pixel depth maps with Depth-Anything-V2.

Depth-Anything-V2 produces relative depth, not metric depth. The later
`estimate_driver_plane.py` stage rescales these maps using pose z-coordinates,
so this script stores the raw model depth as compressed `.npz` files.
"""

import argparse
from pathlib import Path
import sys

import numpy as np

from io_utils import ensure_parent, iter_image_files, mirrored_path, parse_extensions


MODEL_CONFIGS = {
    # These shapes mirror the official Depth-Anything-V2 model definitions.
    "vits": {"encoder": "vits", "features": 64, "out_channels": [48, 96, 192, 384]},
    "vitb": {"encoder": "vitb", "features": 128, "out_channels": [96, 192, 384, 768]},
    "vitl": {"encoder": "vitl", "features": 256, "out_channels": [256, 512, 1024, 1024]},
    "vitg": {"encoder": "vitg", "features": 384, "out_channels": [1536, 1536, 1536, 1536]},
}


def select_device(requested_device, torch):
    """Prefer CUDA/MPS when available, while allowing explicit CLI override."""
    if requested_device != "auto":
        return requested_device
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_depth_model(encoder, checkpoint_path, device, torch, depth_model_class):
    """Construct the selected encoder and load its checkpoint weights."""
    model = depth_model_class(**MODEL_CONFIGS[encoder])
    state_dict = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state_dict)
    return model.to(device).eval()


def run_depth_estimation(args):
    import cv2
    import torch

    if args.repo_dir:
        sys.path.insert(0, str(Path(args.repo_dir).resolve()))
    from depth_anything_v2.dpt import DepthAnythingV2

    image_dir = Path(args.image_dir).resolve()
    output_dir = Path(args.output_dir or f"{image_dir}_depth").resolve()
    device = select_device(args.device, torch)
    model = load_depth_model(args.encoder, args.checkpoint, device, torch, DepthAnythingV2)

    processed_count = 0
    skipped_count = 0

    for image_path in iter_image_files(image_dir, args.extensions):
        # OpenCV reads BGR arrays, which is the expected input format for the
        # Depth-Anything-V2 `infer_image` helper.
        raw_image = cv2.imread(str(image_path))
        if raw_image is None:
            skipped_count += 1
            print(f"skip unreadable image: {image_path}")
            continue

        depth = model.infer_image(raw_image).round(args.round_digits)
        depth_path = mirrored_path(image_path, image_dir, output_dir, extension=".npz")
        ensure_parent(depth_path)
        np.savez_compressed(depth_path, depth)

        processed_count += 1
        if args.log_interval and processed_count % args.log_interval == 0:
            print(processed_count)

    print(f"processed={processed_count} skipped={skipped_count} device={device}")


def build_arg_parser():
    parser = argparse.ArgumentParser(description="Generate DepthAnythingV2 relative depth maps for an image folder.")
    parser.add_argument("--image-dir", required=True, help="Input image folder.")
    parser.add_argument("--output-dir", help="Output depth folder. Defaults to '<image-dir>_depth'.")
    parser.add_argument("--checkpoint", default="checkpoints/depth_anything_v2_vitl.pth", help="DepthAnythingV2 checkpoint path.")
    parser.add_argument("--repo-dir", help="Optional Depth-Anything-V2 repository path.")
    parser.add_argument("--encoder", choices=sorted(MODEL_CONFIGS), default="vitl", help="DepthAnythingV2 encoder size.")
    parser.add_argument("--device", default="auto", help="Device: auto, cuda, mps, or cpu.")
    parser.add_argument("--extensions", nargs="+", default=[".jpg"], type=str, help="Image extensions to process.")
    parser.add_argument("--round-digits", type=int, default=4, help="Decimal places stored in the depth map.")
    parser.add_argument("--log-interval", type=int, default=100, help="Print progress every N images. Use 0 to disable.")
    return parser


def main():
    args = build_arg_parser().parse_args()
    args.extensions = parse_extensions(args.extensions)
    run_depth_estimation(args)


if __name__ == "__main__":
    main()

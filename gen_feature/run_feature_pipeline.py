"""Command-line orchestrator for the Chapter 4.1 feature-generation stages.

The script wires the individual feature extraction stages together. It keeps
model-specific logic inside each stage file and is responsible for resolving
input/output folders, forwarding shared CLI options, and reporting the final
feature directory.
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path


DEFAULTS = {
    "image_dir": None,
    "python_exe": sys.executable,
    "pose_dir": None,
    "depth_dir": None,
    "remove_dir": None,
    "plane_dir": None,
    "feature_dir": None,
    "extensions": [".jpg"],
    "log_interval": 10,
    "metrabs_model_dir": "models/metrabs_eff2l_y4_360",
    "depth_repo_dir": None,
    "depth_checkpoint": "models/depth_anything_v2_vitl.pth",
    "depth_encoder": "vitl",
    "depth_device": "auto",
    "birefnet_repo_dir": None,
    "birefnet_checkpoint": "models/BiRefNet-HRSOD_DH-epoch_135.pth",
    "remove_device": "auto",
    "remove_image_size": [1024, 1024],
    "half": True,
    "background_threshold": 0,
    "intrinsics_method": "average",
    "orient_plane_normal": True,
    "pose_space": "3d",
    "pose_name_fallback_prefix": "WB_",
    "skip_errors": False,
}


PATH_KEYS = {
    "image_dir",
    "pose_dir",
    "depth_dir",
    "remove_dir",
    "plane_dir",
    "feature_dir",
    "metrabs_model_dir",
    "depth_repo_dir",
    "depth_checkpoint",
    "birefnet_repo_dir",
    "birefnet_checkpoint",
}


def repo_root():
    return Path(__file__).resolve().parents[1]


def default_stage_dir(image_dir, suffix):
    return Path(f"{Path(image_dir).resolve()}_{suffix}")


def flatten_config(data):
    flat = {}
    for key, value in (data or {}).items():
        if isinstance(value, dict):
            flat.update(flatten_config(value))
        else:
            flat[key.replace("-", "_")] = value
    return flat


def load_config(path):
    if not path:
        return {}

    # YAML keeps model paths and stage directories outside the script while
    # command-line arguments remain available for one-off overrides.
    try:
        import yaml
    except ImportError as exc:
        raise SystemExit("PyYAML is required for --config. Install it with: pip install pyyaml") from exc

    with open(path, "r", encoding="utf-8") as file:
        return flatten_config(yaml.safe_load(file) or {})


def build_defaults(config_path):
    defaults = DEFAULTS.copy()
    config_values = load_config(config_path)
    unknown_keys = sorted(set(config_values) - set(defaults))
    if unknown_keys:
        raise SystemExit(f"Unknown config keys: {', '.join(unknown_keys)}")
    defaults.update(config_values)
    return defaults


def resolve_path(value, base_dir):
    if value is None:
        return None
    path = Path(value)
    return path if path.is_absolute() else base_dir / path


def resolve_executable(value, base_dir):
    if value is None:
        return None
    if any(separator in str(value) for separator in ("/", "\\")) or str(value).startswith("."):
        return str(resolve_path(value, base_dir))
    return value


def normalize_args(args):
    root = repo_root()
    for key in PATH_KEYS:
        value = getattr(args, key)
        if value is not None:
            setattr(args, key, resolve_path(value, root))
    args.python_exe = resolve_executable(args.python_exe, root)
    return args


def run_command(command):
    """Print and execute one pipeline stage with stable cache locations."""
    print("\n" + " ".join(str(part) for part in command))

    env = os.environ.copy()
    cache_root = repo_root() / ".cache"
    cache_root.mkdir(exist_ok=True)
    env.setdefault("MPLCONFIGDIR", str(cache_root / "matplotlib"))
    env.setdefault("HF_HOME", str(cache_root / "huggingface"))
    subprocess.run(command, check=True, env=env)


def add_common_arguments(parser, defaults):
    parser.add_argument("--config", help="YAML config file. CLI options override values from the config.")
    parser.add_argument("--image-dir", default=defaults["image_dir"], help="Input image folder.")
    parser.add_argument("--python-exe", default=defaults["python_exe"], help="Python executable used to run each stage.")
    parser.add_argument("--pose-dir", default=defaults["pose_dir"], help="Pose output folder. Defaults to '<image-dir>_pose'.")
    parser.add_argument("--depth-dir", default=defaults["depth_dir"], help="Depth output folder. Defaults to '<image-dir>_depth'.")
    parser.add_argument("--remove-dir", "--mask-dir", dest="remove_dir", default=defaults["remove_dir"], help="Mask output folder. Defaults to '<image-dir>_remove'.")
    parser.add_argument("--plane-dir", default=defaults["plane_dir"], help="Plane output folder. Defaults to '<image-dir>_plane'.")
    parser.add_argument("--feature-dir", default=defaults["feature_dir"], help="Final feature folder. Defaults to '<image-dir>_feature'.")
    parser.add_argument("--extensions", nargs="+", default=defaults["extensions"], help="Image extensions to process.")
    parser.add_argument("--log-interval", type=int, default=defaults["log_interval"], help="Progress interval for each stage.")
    return parser


def build_arg_parser(defaults):
    parser = argparse.ArgumentParser(description="Run the complete Chapter 4.1 feature-generation pipeline.")
    add_common_arguments(parser, defaults)

    parser.add_argument("--metrabs-model-dir", default=defaults["metrabs_model_dir"], help="MeTRAbs SavedModel directory.")
    parser.add_argument("--depth-repo-dir", default=defaults["depth_repo_dir"], help="Depth-Anything-V2 repository path.")
    parser.add_argument("--depth-checkpoint", default=defaults["depth_checkpoint"], help="DepthAnythingV2 checkpoint path.")
    parser.add_argument("--depth-encoder", choices=["vits", "vitb", "vitl", "vitg"], default=defaults["depth_encoder"])
    parser.add_argument("--depth-device", default=defaults["depth_device"], help="Device for depth estimation.")

    parser.add_argument("--birefnet-repo-dir", default=defaults["birefnet_repo_dir"], help="BiRefNet repository path.")
    parser.add_argument("--birefnet-checkpoint", default=defaults["birefnet_checkpoint"], help="BiRefNet .pth or .safetensors checkpoint path.")
    parser.add_argument("--remove-device", "--mask-device", dest="remove_device", default=defaults["remove_device"], help="Device for mask generation.")
    parser.add_argument("--remove-image-size", "--mask-image-size", dest="remove_image_size", nargs=2, type=int, default=defaults["remove_image_size"], metavar=("WIDTH", "HEIGHT"))
    parser.add_argument("--half", action=argparse.BooleanOptionalAction, default=defaults["half"], help="Use fp16 in BiRefNet when CUDA is available.")

    parser.add_argument("--background-threshold", type=int, default=defaults["background_threshold"])
    parser.add_argument("--intrinsics-method", choices=["average", "pnp"], default=defaults["intrinsics_method"])
    parser.add_argument("--orient-plane-normal", action=argparse.BooleanOptionalAction, default=defaults["orient_plane_normal"], help="Flip the plane normal so c <= 0.")
    parser.add_argument("--pose-space", choices=["2d", "3d"], default=defaults["pose_space"])
    parser.add_argument("--pose-name-fallback-prefix", default=defaults["pose_name_fallback_prefix"], help="Fallback prefix for legacy paired image names. Use '' to disable.")
    parser.add_argument("--skip-errors", action=argparse.BooleanOptionalAction, default=defaults["skip_errors"])
    return parser


def stage_paths(args):
    # Stage outputs live beside the input image folder by default:
    # images -> images_pose -> images_depth/remove/plane -> images_feature.
    image_dir = Path(args.image_dir).resolve()
    return {
        "image": image_dir,
        "pose": Path(args.pose_dir).resolve() if args.pose_dir else default_stage_dir(image_dir, "pose"),
        "depth": Path(args.depth_dir).resolve() if args.depth_dir else default_stage_dir(image_dir, "depth"),
        "remove": Path(args.remove_dir).resolve() if args.remove_dir else default_stage_dir(image_dir, "remove"),
        "plane": Path(args.plane_dir).resolve() if args.plane_dir else default_stage_dir(image_dir, "plane"),
        "feature": Path(args.feature_dir).resolve() if args.feature_dir else default_stage_dir(image_dir, "feature"),
    }


def run_pose_stage(args, paths, script_dir):
    # MeTRAbs writes one 2D pose JSON and one world-coordinate pose JSON per image.
    run_command(
        [
            args.python_exe,
            script_dir / "estimate_pose.py",
            "--image-dir",
            paths["image"],
            "--output-dir",
            paths["pose"],
            "--model-dir",
            args.metrabs_model_dir,
            "--extensions",
            *args.extensions,
            "--log-interval",
            str(args.log_interval),
        ]
    )


def run_depth_stage(args, paths, script_dir):
    # Depth-Anything-V2 outputs relative depth maps; plane estimation later
    # rescales them with pose z-coordinates.
    command = [
        args.python_exe,
        script_dir / "estimate_depth.py",
        "--image-dir",
        paths["image"],
        "--output-dir",
        paths["depth"],
        "--checkpoint",
        args.depth_checkpoint,
        "--encoder",
        args.depth_encoder,
        "--device",
        args.depth_device,
        "--extensions",
        *args.extensions,
        "--log-interval",
        str(args.log_interval),
    ]
    if args.depth_repo_dir:
        command.extend(["--repo-dir", args.depth_repo_dir])
    run_command(command)


def run_remove_stage(args, paths, script_dir):
    # The mask stage separates driver foreground from background so the plane
    # stage can measure background pixels against the driver plane.
    command = [
        args.python_exe,
        script_dir / "segment_driver.py",
        "--image-dir",
        paths["image"],
        "--output-dir",
        paths["remove"],
        "--checkpoint",
        args.birefnet_checkpoint,
        "--device",
        args.remove_device,
        "--image-size",
        *[str(value) for value in args.remove_image_size],
        "--extensions",
        *args.extensions,
        "--log-interval",
        str(args.log_interval),
    ]
    if not args.half:
        command.append("--no-half")
    if args.birefnet_repo_dir:
        command.extend(["--repo-dir", args.birefnet_repo_dir])
    run_command(command)


def run_plane_stage(args, paths, script_dir):
    # Plane estimation combines pose, depth, and masks into driver-plane geometry
    # plus background-distance statistics.
    command = [
        args.python_exe,
        script_dir / "estimate_driver_plane.py",
        "--image-dir",
        paths["image"],
        "--pose-dir",
        paths["pose"],
        "--depth-dir",
        paths["depth"],
        "--remove-dir",
        paths["remove"],
        "--output-dir",
        paths["plane"],
        "--extensions",
        *args.extensions,
        "--intrinsics-method",
        args.intrinsics_method,
        "--background-threshold",
        str(args.background_threshold),
        "--orient-plane-normal" if args.orient_plane_normal else "--no-orient-plane-normal",
        "--pose-name-fallback-prefix",
        args.pose_name_fallback_prefix,
        "--log-interval",
        str(args.log_interval),
    ]
    if args.skip_errors:
        command.append("--skip-errors")
    run_command(command)


def run_feature_stage(args, paths, script_dir):
    # The final stage writes the compact feature schema consumed by aug_image.
    command = [
        args.python_exe,
        script_dir / "extract_self_features.py",
        "--image-dir",
        paths["image"],
        "--pose-dir",
        paths["pose"],
        "--plane-dir",
        paths["plane"],
        "--output-dir",
        paths["feature"],
        "--pose-space",
        args.pose_space,
        "--orient-plane-normal" if args.orient_plane_normal else "--no-orient-plane-normal",
        "--pose-name-fallback-prefix",
        args.pose_name_fallback_prefix,
        "--extensions",
        *args.extensions,
        "--log-interval",
        str(args.log_interval),
    ]
    if args.skip_errors:
        command.append("--skip-errors")
    run_command(command)


def parse_args():
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument("--config")
    pre_args, _unknown = pre_parser.parse_known_args()
    defaults = build_defaults(pre_args.config)
    parser = build_arg_parser(defaults)
    args = parser.parse_args()
    if args.image_dir is None:
        parser.error("--image-dir is required unless it is provided by --config")
    args = normalize_args(args)
    if isinstance(args.extensions, str):
        args.extensions = [args.extensions]
    return args


def main():
    args = parse_args()
    script_dir = Path(__file__).resolve().parent
    paths = stage_paths(args)

    run_pose_stage(args, paths, script_dir)
    run_depth_stage(args, paths, script_dir)
    run_remove_stage(args, paths, script_dir)
    run_plane_stage(args, paths, script_dir)
    run_feature_stage(args, paths, script_dir)

    print(f"\nfeature_dir={paths['feature']}")


if __name__ == "__main__":
    main()

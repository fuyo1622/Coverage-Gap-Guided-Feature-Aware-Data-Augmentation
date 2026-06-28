"""Select source images and generate augmentation videos with CogVideoX LoRAs.

This stage is intentionally separate from the distribution analysis code because
it requires the heaviest runtime environment. It takes the underrepresented-bin
metadata produced by run_augmentation_pipeline.py, selects source images, and
generates one video for each selected image and enabled LoRA configuration.
"""

from __future__ import annotations

import argparse
import gc
import random
import re
from pathlib import Path
from typing import Any

try:
    from .common import dump_json, load_json
except ImportError:
    from common import dump_json, load_json


DEFAULT_PROMPT = "A driver seated in a car interior, realistic, high detail."
DEFAULT_NEGATIVE_PROMPT = (
    "head turning, looking around, waving, talking, large body motion, pose change, "
    "morphing, warping, identity drift, camera shake, jitter, flicker"
)

DEFAULT_LORA_CONFIGS = [
    # The default LoRAs come from the original experiment setup. Some motions are
    # produced by rotating the input before generation; restore_video_orientation
    # reverses that rotation before frames are extracted.
    {
        "repo": "ShuoChen20/DimensionX_4_orbit_camera_lora",
        "weight_name": "orbit_left_lora_weights.safetensors",
        "adapter_name": "orbit_left",
        "scale": 1.0 / 192,
        "rotation": 0,
        "suffix": "left_0",
    },
    {
        "repo": "ShuoChen20/DimensionX_4_orbit_camera_lora",
        "weight_name": "orbit_right_lora_weights.safetensors",
        "adapter_name": "orbit_right",
        "scale": 1.0 / 192,
        "rotation": 0,
        "suffix": "right_0",
    },
    {
        "repo": "ShuoChen20/DimensionX_4_orbit_camera_lora",
        "weight_name": "orbit_left_lora_weights.safetensors",
        "adapter_name": "orbit_left",
        "scale": 1.0 / 192,
        "rotation": 90,
        "suffix": "up_90",
    },
    {
        "repo": "ShuoChen20/DimensionX_4_orbit_camera_lora",
        "weight_name": "orbit_right_lora_weights.safetensors",
        "adapter_name": "orbit_right",
        "scale": 1.0 / 192,
        "rotation": 90,
        "suffix": "down_90",
    },
    {
        "repo": "ShuoChen20/DimensionX_4_orbit_camera_lora",
        "weight_name": "orbit_left_lora_weights.safetensors",
        "adapter_name": "orbit_left",
        "scale": 1.0 / 192,
        "rotation": -90,
        "suffix": "down_neg90",
    },
    {
        "repo": "ShuoChen20/DimensionX_4_orbit_camera_lora",
        "weight_name": "orbit_right_lora_weights.safetensors",
        "adapter_name": "orbit_right",
        "scale": 1.0 / 192,
        "rotation": -90,
        "suffix": "up_neg90",
    },
]


def _safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_") or "item"


def _load_config_file(config_path: str | Path | None) -> dict[str, Any] | list[dict[str, Any]] | None:
    """Load LoRA configuration from YAML or JSON.

    PyYAML is optional so the script can still run in a minimal inference
    environment; the fallback parser supports the simple config shape used here.
    """
    if not config_path:
        return None

    path = Path(config_path)
    if path.suffix.lower() in {".yaml", ".yml"}:
        try:
            import yaml
        except ImportError:
            return _load_simple_lora_yaml(path)
        with path.open("r", encoding="utf-8") as file:
            return yaml.safe_load(file) or {}

    return load_json(path)


def _parse_scalar(value: str) -> Any:
    value = value.strip()
    if value == "":
        return ""
    if (value.startswith('"') and value.endswith('"')) or (value.startswith("'") and value.endswith("'")):
        return value[1:-1]
    if value.lower() in {"true", "false"}:
        return value.lower() == "true"
    try:
        if any(char in value for char in (".", "e", "E")):
            return float(value)
        return int(value)
    except ValueError:
        return value


def _split_yaml_key_value(text: str) -> tuple[str, Any]:
    key, value = text.split(":", 1)
    return key.strip(), _parse_scalar(value.split("#", 1)[0].strip())


def _load_simple_lora_yaml(path: Path) -> dict[str, Any]:
    """Small fallback parser for this repo's defaults + lora_configs YAML shape."""
    data: dict[str, Any] = {}
    current_section: str | None = None
    current_item: dict[str, Any] | None = None

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        if not raw_line.strip() or raw_line.lstrip().startswith("#"):
            continue
        line = raw_line.rstrip()
        stripped = line.strip()
        indent = len(line) - len(line.lstrip(" "))

        if indent == 0 and stripped.endswith(":"):
            current_section = stripped[:-1]
            if current_section in {"lora_configs", "loras"}:
                data[current_section] = []
            else:
                data[current_section] = {}
            current_item = None
            continue

        if current_section in {"lora_configs", "loras"}:
            if stripped.startswith("- "):
                current_item = {}
                data[current_section].append(current_item)
                remainder = stripped[2:].strip()
                if remainder:
                    key, value = _split_yaml_key_value(remainder)
                    current_item[key] = value
            elif current_item is not None and ":" in stripped:
                key, value = _split_yaml_key_value(stripped)
                current_item[key] = value
        elif current_section and ":" in stripped:
            key, value = _split_yaml_key_value(stripped)
            data[current_section][key] = value

    return data


def _raw_lora_configs(config_data: dict[str, Any] | list[dict[str, Any]] | None) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if config_data is None:
        return {}, [dict(item) for item in DEFAULT_LORA_CONFIGS]
    if isinstance(config_data, list):
        return {}, [dict(item) for item in config_data]

    defaults = dict(config_data.get("defaults", {}))
    raw_configs = config_data.get("lora_configs", config_data.get("loras", DEFAULT_LORA_CONFIGS))
    if isinstance(raw_configs, dict):
        items = []
        for name, value in raw_configs.items():
            if isinstance(value, str):
                items.append({"adapter_name": name, "repo": value})
            else:
                items.append({"adapter_name": name, **value})
        return defaults, items
    return defaults, [dict(item) for item in raw_configs]


def _simple_lora_configs(lora_paths: list[str]) -> list[dict[str, Any]]:
    configs: list[dict[str, Any]] = []
    for item in lora_paths:
        if "=" in item:
            adapter_name, repo = item.split("=", 1)
        else:
            repo = item
            adapter_name = Path(repo).stem
        configs.append(
            {
                "repo": repo,
                "adapter_name": adapter_name,
                "scale": 1.0,
                "rotation": 0,
                "suffix": _safe_name(adapter_name),
            }
        )
    return configs


def load_lora_configs(args: argparse.Namespace) -> list[dict[str, Any]]:
    config_data = _load_config_file(args.lora_config)
    defaults, raw_configs = _raw_lora_configs(config_data)
    raw_configs.extend(_simple_lora_configs(args.lora_path))

    # Normalize several supported config styles into the exact fields needed by
    # Diffusers and by the output manifest.
    normalized: list[dict[str, Any]] = []
    used_suffixes: set[str] = set()
    for index, raw_config in enumerate(raw_configs):
        if raw_config.get("enabled", True) is False:
            continue

        config = {**defaults, **raw_config}
        repo = config.get("repo", config.get("path"))
        if not repo:
            raise ValueError(f"LoRA config #{index} is missing 'repo' or 'path'.")

        adapter_name = str(
            config.get("adapter_name")
            or config.get("name")
            or Path(str(config.get("weight_name", repo))).stem
        )
        suffix = _safe_name(str(config.get("suffix") or config.get("output_name") or adapter_name))
        if suffix in used_suffixes:
            suffix = f"{suffix}_{index:02d}"
        used_suffixes.add(suffix)

        config["repo"] = str(repo)
        config["adapter_name"] = adapter_name
        config["scale"] = float(config.get("scale", config.get("adapter_weight", config.get("weight", 1.0))))
        config["rotation"] = float(config.get("rotation", 0))
        config["suffix"] = suffix
        normalized.append(config)

    return normalized


def _square_id_from_less_item(item: dict[str, Any]) -> str:
    if "id" in item:
        return str(item["id"])
    if "square_id" in item:
        return str(item["square_id"])
    raise KeyError("Less-than-ideal bin item is missing 'id' or 'square_id'.")


def _needed_count(item: dict[str, Any]) -> float:
    if "diff" in item:
        return float(item["diff"])
    if "needed_count" in item:
        return float(item["needed_count"])
    return float(item.get("ideal_count", 0)) - float(item.get("real_count", 0))


def _load_processed_hashes(processed_file: str | Path) -> set[str]:
    data = load_json(processed_file, default=[])
    if isinstance(data, dict):
        data = data.get("processed_hashes", [])
    return {str(value) for value in data}


def _save_processed_hashes(processed_file: str | Path, processed_hashes: set[str]) -> None:
    dump_json(sorted(processed_hashes), processed_file)


def _resolve_image_path(image_root: str | Path, filename_key: str, extensions: list[str]) -> Path | None:
    root = Path(image_root)
    base_path = root / filename_key
    if base_path.suffix and base_path.exists():
        return base_path
    for extension in extensions:
        candidate = base_path.with_suffix(extension)
        if candidate.exists():
            return candidate
    return None


def select_source_images(
    less_file: str | Path,
    square_hashes_file: str | Path,
    number_to_filename_file: str | Path,
    processed_file: str | Path,
    image_root: str | Path,
    *,
    image_extensions: list[str],
    num_images: int,
    seed: int,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    less_than_ideal = load_json(less_file)
    square_to_hashes = load_json(square_hashes_file)
    number_to_filename = load_json(number_to_filename_file)
    processed_hashes = _load_processed_hashes(processed_file)

    # Candidate images must come from bins that still need samples and must not
    # have been used in a previous augmentation round.
    possible_squares: dict[str, list[str]] = {}
    for item in less_than_ideal:
        if _needed_count(item) <= 0:
            continue
        square_id = _square_id_from_less_item(item)
        available_hashes = [
            str(image_hash)
            for image_hash in square_to_hashes.get(square_id, [])
            if str(image_hash) not in processed_hashes
        ]
        if available_hashes:
            possible_squares[square_id] = available_hashes

    selections: list[dict[str, Any]] = []
    while len(selections) < num_images and possible_squares:
        square_ids = list(possible_squares.keys())
        rng.shuffle(square_ids)

        # Cycle through bins instead of exhausting one bin first. This keeps a
        # small run from over-focusing on a single underrepresented region.
        for square_id in square_ids:
            if len(selections) >= num_images:
                break

            image_hash = str(rng.choice(possible_squares[square_id]))
            filename_key = number_to_filename.get(image_hash)
            possible_squares[square_id].remove(image_hash)
            if not possible_squares[square_id]:
                del possible_squares[square_id]

            if filename_key is None:
                continue

            image_path = _resolve_image_path(image_root, filename_key, image_extensions)
            if image_path is None:
                continue

            selections.append(
                {
                    "square_id": int(square_id),
                    "image_hash": image_hash,
                    "filename_key": filename_key,
                    "image_path": str(image_path),
                }
            )

    return selections


def _from_pretrained(cls: Any, model_id: str, **kwargs: Any) -> Any:
    try:
        return cls.from_pretrained(model_id, **kwargs)
    except TypeError:
        if "torch_dtype" in kwargs:
            kwargs["dtype"] = kwargs.pop("torch_dtype")
        return cls.from_pretrained(model_id, **kwargs)


def _config_value(config: dict[str, Any], args: argparse.Namespace, key: str) -> Any:
    return config.get(key, getattr(args, key))


def _load_lora(pipe: Any, config: dict[str, Any]) -> None:
    kwargs: dict[str, Any] = {"adapter_name": config["adapter_name"]}
    for key in ("weight_name", "subfolder", "cache_dir", "local_files_only"):
        if key in config:
            kwargs[key] = config[key]
    # One adapter is loaded at a time to keep memory usage predictable.
    pipe.load_lora_weights(config["repo"], **kwargs)
    pipe.set_adapters([config["adapter_name"]], [config["scale"]])


def _decode_latents_on_cpu(pipe: Any, vae_cpu: Any, latents: Any, num_frames: int, chunk_size: int) -> Any:
    import torch

    # CogVideoX produces latent video frames on GPU. Decoding them with a CPU VAE
    # is slower but avoids a large extra VRAM spike near the end of generation.
    patch_t = pipe.transformer.config.patch_size_t
    latent_frames_count = (num_frames - 1) // pipe.vae_scale_factor_temporal + 1
    additional = (patch_t - latent_frames_count % patch_t) % patch_t if patch_t is not None else 0
    latents = latents[:, additional:]

    vae_in = latents.permute(0, 2, 1, 3, 4) / pipe.vae_scaling_factor_image
    vae_in = vae_in.to(device="cpu", dtype=torch.float32)

    decoded_parts = []
    with torch.inference_mode():
        frame_count = vae_in.shape[2]
        for start in range(0, frame_count, chunk_size):
            decoded_parts.append(vae_cpu.decode(vae_in[:, :, start : start + chunk_size]).sample)

    frames_tensor = torch.cat(decoded_parts, dim=2)
    video = pipe.video_processor.postprocess_video(frames_tensor, output_type="np")
    return video[0]


def _cleanup_torch() -> None:
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def generate_videos(
    selections: list[dict[str, Any]],
    args: argparse.Namespace,
    lora_configs: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    import torch
    from diffusers import AutoencoderKLCogVideoX, CogVideoXImageToVideoPipeline
    from diffusers.utils import export_to_video, load_image

    dtype = torch.bfloat16 if args.device.startswith("cuda") else torch.float32
    print("Loading base pipeline...")
    pipe = _from_pretrained(CogVideoXImageToVideoPipeline, args.model_id, torch_dtype=dtype)
    if args.cpu_offload:
        pipe.enable_sequential_cpu_offload()
    else:
        pipe.to(args.device)
    pipe.vae.enable_slicing()
    pipe.vae.enable_tiling()

    print("Loading CPU VAE for decoding...")
    vae_cpu = _from_pretrained(
        AutoencoderKLCogVideoX,
        args.model_id,
        subfolder="vae",
        torch_dtype=torch.float32,
    )
    vae_cpu.enable_slicing()
    vae_cpu.enable_tiling()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    generated: list[dict[str, Any]] = []

    for lora_index, config in enumerate(lora_configs):
        print(
            f"\n=== Loading LoRA {lora_index + 1}/{len(lora_configs)}: "
            f"{config['adapter_name']} ({config['suffix']}) ==="
        )
        _load_lora(pipe, config)

        try:
            for selection_index, selection in enumerate(selections):
                image_path = Path(selection["image_path"])
                if not image_path.exists():
                    print(f"Skipping missing file: {image_path}")
                    continue

                height = int(_config_value(config, args, "height"))
                width = int(_config_value(config, args, "width"))
                num_frames = int(_config_value(config, args, "num_frames"))
                generator_seed = args.seed + selection_index * len(lora_configs) + lora_index + int(config.get("seed_offset", 0))

                print(
                    f"   > Processing {image_path.name} | "
                    f"rotation={config['rotation']} | seed={generator_seed}"
                )
                # Rotation is part of the LoRA-specific control strategy. The
                # generated video is restored later by restore_video_orientation.
                image = load_image(str(image_path)).resize((width, height)).rotate(config["rotation"])
                out = pipe(
                    image=image,
                    prompt=_config_value(config, args, "prompt"),
                    negative_prompt=_config_value(config, args, "negative_prompt"),
                    height=height,
                    width=width,
                    num_inference_steps=int(_config_value(config, args, "num_inference_steps")),
                    num_frames=num_frames,
                    guidance_scale=float(_config_value(config, args, "guidance_scale")),
                    output_type="latent",
                    return_dict=True,
                    generator=torch.Generator().manual_seed(generator_seed),
                )

                video_np = _decode_latents_on_cpu(pipe, vae_cpu, out.frames, num_frames, args.decode_chunk_size)
                filename_base = _safe_name(str(selection["filename_key"]).replace("/", "__").replace("\\", "__"))
                output_path = output_dir / f"output_{filename_base}_{config['suffix']}.mp4"
                export_to_video(video_np, str(output_path), fps=int(_config_value(config, args, "fps")))
                print(f"     Saved {output_path}")

                generated.append(
                    {
                        **selection,
                        "lora_repo": config["repo"],
                        "weight_name": config.get("weight_name"),
                        "adapter_name": config["adapter_name"],
                        "scale": config["scale"],
                        "rotation": config["rotation"],
                        "suffix": config["suffix"],
                        "seed": generator_seed,
                        "video_path": str(output_path),
                    }
                )

                del out, video_np
                _cleanup_torch()
        finally:
            print(f"--- Unloading LoRA: {config['adapter_name']} ---")
            pipe.unload_lora_weights()
            _cleanup_torch()

    return generated


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Select source images for underrepresented bins and generate CogVideoX LoRA videos."
    )
    parser.add_argument("--less-file", default="theta_less_than_ideal_after.json", help="Input underrepresented bins JSON.")
    parser.add_argument("--square-hashes", default="r_square_id_to_hashes.json", help="Input bin-to-hashes JSON.")
    parser.add_argument("--number-to-filename", default="number_to_filename.json", help="Input number-to-filename JSON.")
    parser.add_argument("--processed-file", default="r_processed_images.json", help="JSON file storing image hashes already used for generation.")
    parser.add_argument("--image-root", default="original", help="Directory containing original images.")
    parser.add_argument("--image-extensions", default=".jpg,.jpeg,.png", help="Comma-separated source image extensions to search.")
    parser.add_argument("--output-dir", default="output_r_angle_videos", help="Directory for generated videos.")
    parser.add_argument("--selection-output", default="r_selected_images.json", help="Output JSON for selected source images.")
    parser.add_argument("--generated-output", default="r_generated_videos.json", help="Output JSON manifest for generated videos.")
    parser.add_argument("--num-images", type=int, default=3, help="Maximum number of source images to process.")
    parser.add_argument("--seed", type=int, default=3759, help="Random seed for source image selection and generation.")
    parser.add_argument("--update-processed", action="store_true", help="Append successfully generated image hashes to processed-file.")

    parser.add_argument("--model-id", default="THUDM/CogVideoX1.5-5B-I2V", help="CogVideoX image-to-video model id or local path.")
    parser.add_argument("--lora-config", default=None, help="YAML or JSON file with original-style lora_configs.")
    parser.add_argument("--lora-path", action="append", default=[], help="Simple fallback LoRA repo/path. Use adapter_name=repo.")
    parser.add_argument("--device", default="cuda", help="Torch device used when CPU offload is disabled.")
    parser.add_argument("--cpu-offload", action=argparse.BooleanOptionalAction, default=True, help="Enable sequential CPU offload for the main pipeline.")
    parser.add_argument("--height", type=int, default=720, help="Generated video height.")
    parser.add_argument("--width", type=int, default=720, help="Generated video width.")
    parser.add_argument("--num-frames", type=int, default=41, help="Number of generated video frames.")
    parser.add_argument("--fps", type=int, default=8, help="Output video frames per second.")
    parser.add_argument("--guidance-scale", type=float, default=7.0, help="Diffusion guidance scale.")
    parser.add_argument("--num-inference-steps", type=int, default=50, help="Diffusion inference steps.")
    parser.add_argument("--decode-chunk-size", type=int, default=2, help="Number of latent frames decoded per CPU VAE chunk.")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT, help="Prompt for image-to-video generation.")
    parser.add_argument("--negative-prompt", default=DEFAULT_NEGATIVE_PROMPT, help="Negative prompt for generation.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    image_extensions = [item.strip() for item in args.image_extensions.split(",") if item.strip()]
    selections = select_source_images(
        args.less_file,
        args.square_hashes,
        args.number_to_filename,
        args.processed_file,
        args.image_root,
        image_extensions=image_extensions,
        num_images=args.num_images,
        seed=args.seed,
    )
    dump_json(selections, args.selection_output)
    lora_configs = load_lora_configs(args)

    generated = generate_videos(selections, args, lora_configs)
    dump_json(generated, args.generated_output)
    if args.update_processed:
        processed_hashes = _load_processed_hashes(args.processed_file)
        processed_hashes.update(str(item["image_hash"]) for item in generated)
        _save_processed_hashes(args.processed_file, processed_hashes)
    print(f"Generated {len(generated)} videos in {args.output_dir}")


if __name__ == "__main__":
    main()

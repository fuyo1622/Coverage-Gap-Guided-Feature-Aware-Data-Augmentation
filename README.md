# Thesis Code Pipelines

This project provides two pipelines for in-cabin driver image data:

- `gen_feature`: extracts driver-related geometric features from images.
- `aug_image`: uses feature-distribution gaps to guide image augmentation.

The method is described in:

`Coverage-Gap-Guided Feature-Aware Data Augmentation for Improving In-Cabin Driver Object Detection Performance.pdf`

## Prerequisites

The pipelines rely on external model checkpoints and, for video generation, a
CUDA-capable machine. Configure local paths through CLI arguments or YAML config
files instead of hard-coding machine-specific paths.

- Feature generation requires MeTRAbs, Depth-Anything-V2, and BiRefNet
  checkpoints.
- Augmentation requires the feature JSON files produced by `gen_feature`.
- CogVideoX video generation is memory intensive; see the `generate_videos.py`
  notes below before running large jobs.

## Repository Layout

- `run_pipeline.py`: root entry point that selects either the feature pipeline or
  the augmentation pipeline.
- `setup_feature_env.ps1`: helper script for creating the feature-generation
  Python environment.
- `gen_feature/`: feature extraction from an image folder.
- `aug_image/`: feature-distribution analysis and augmentation.
- `Coverage-Gap-Guided Feature-Aware Data Augmentation for Improving In-Cabin Driver Object Detection Performance.pdf`:
  thesis document.

## Top-Level Runner

Use the root runner when you want a stable command entry point:

```powershell
python run_pipeline.py feature --config gen_feature\feature_config.yaml
python run_pipeline.py augmentation --feature-mode angle --image-dir data\images --feature-dir data\images_feature --work-dir runs\aug_angle_001
```

Arguments after `feature` or `augmentation` are forwarded to the selected
pipeline. If the selected pipeline needs a specific Python environment, pass the
Python executable before the pipeline name:

```powershell
python run_pipeline.py --python-exe .\.venv_feature\Scripts\python.exe feature --config gen_feature\feature_config.yaml
```

## Part 1: Feature Generation

The feature pipeline turns an image folder into final feature JSON files. The
default stage folders are created beside the image folder:

```text
images
images_pose
images_depth
images_remove
images_plane
images_feature
```

Pipeline stages:

1. `estimate_pose.py`: image -> MeTRAbs 2D pose JSON and 3D world-pose JSON.
2. `estimate_depth.py`: image -> Depth-Anything-V2 relative depth `.npz`.
3. `segment_driver.py`: image -> BiRefNet driver foreground mask `.png`.
4. `estimate_driver_plane.py`: image + pose + depth + mask -> driver plane JSON.
5. `extract_self_features.py`: pose + plane -> final feature JSON.

Final feature schema:

- `distance`: shoulder distance `Sd`.
- `position`: driver centroid `Cd`.
- `depth`: average background distance to the driver plane `B`.
- `angle`: driver-plane elevation and azimuth.
- `pose`: binary pose category, where `1` is common and `0` is rare.

Setup:

```powershell
.\setup_feature_env.ps1
```

Run the full feature pipeline:

```powershell
.\.venv_feature\Scripts\python.exe run_pipeline.py feature `
  --config gen_feature\feature_config.yaml
```

Useful individual stage commands:

```powershell
python gen_feature\estimate_pose.py --image-dir data\images --output-dir data\images_pose --model-dir models\metrabs_eff2l_y4_360
python gen_feature\estimate_depth.py --image-dir data\images --output-dir data\images_depth --checkpoint models\depth_anything_v2_vitl.pth --encoder vitl
python gen_feature\segment_driver.py --image-dir data\images --output-dir data\images_remove --checkpoint models\BiRefNet-HRSOD_DH-epoch_135.pth
python gen_feature\estimate_driver_plane.py --image-dir data\images --pose-dir data\images_pose --depth-dir data\images_depth --remove-dir data\images_remove --output-dir data\images_plane
python gen_feature\extract_self_features.py --image-dir data\images --pose-dir data\images_pose --plane-dir data\images_plane --output-dir data\images_feature --pose-space 3d
```

## Part 2: Augmentation

The augmentation pipeline starts from an image folder and its corresponding
feature folder. It identifies underrepresented feature-space bins, generates new
images from selected source images, recomputes features for those generated
images, and updates the remaining underrepresented bins.

Supported feature spaces:

- `--feature-mode angle`: 2D bins from the `angle` feature.
- `--feature-mode pos`: 3D bins from the `position` feature.

Run one angle augmentation iteration:

```powershell
python run_pipeline.py augmentation `
  --feature-mode angle `
  --image-dir data\images `
  --feature-dir data\images_feature `
  --work-dir runs\aug_angle_001 `
  --generation-mode run `
  --run-gen-feature `
  --gen-feature-config gen_feature\feature_config.yaml `
  --update-processed
```

Run one position augmentation iteration:

```powershell
python run_pipeline.py augmentation `
  --feature-mode pos `
  --image-dir data\images `
  --feature-dir data\images_feature `
  --work-dir runs\aug_pos_001 `
  --bins 13 `
  --generation-mode run `
  --run-gen-feature `
  --gen-feature-config gen_feature\feature_config.yaml `
  --update-processed
```

For second and later iterations, reuse the initial bin boundaries with
`--reference-work-dir`. This prevents the pipeline from recomputing a different
feature-space partition after new samples are added:

```powershell
python run_pipeline.py augmentation `
  --feature-mode angle `
  --image-dir data\images `
  --feature-dir data\images_feature `
  --work-dir runs\aug_angle_002 `
  --reference-work-dir runs\aug_angle_001 `
  --generation-mode run `
  --run-gen-feature `
  --gen-feature-config gen_feature\feature_config.yaml `
  --update-processed
```

If generated features already exist, skip the video generation and frame
extraction stages and update the bins directly:

```powershell
python run_pipeline.py augmentation `
  --feature-mode angle `
  --image-dir data\images `
  --feature-dir data\images_feature `
  --work-dir runs\aug_angle_update_only `
  --reference-work-dir runs\aug_angle_001 `
  --generation-mode skip `
  --generated-feature-dir runs\existing_generated_features
```

Every augmentation run writes `augmentation_summary.json` under `--work-dir`.
For repeated runs, `reference_bins_match` should be `true`.

Important augmentation scripts:

- `run_augmentation_pipeline.py`: orchestrates one augmentation iteration.
- `feature_space.py`: shared angle/position binning, normal-distribution
  comparison, generated-feature filtering, and sample selection.
- `generate_videos.py`: source-image selection and CogVideoX LoRA generation.
- `restore_video_orientation.py`: restores videos generated from rotated inputs.
- `extract_video_frames.py`: extracts video frames for `gen_feature`.
- `build_filename_map.py` and `invert_filename_map.py`: stable feature filename
  hash maps used to track processed images.

### `generate_videos.py` Notes

`generate_videos.py` is the high-memory stage of the augmentation pipeline. It
uses `CogVideoXImageToVideoPipeline` with the default model
`THUDM/CogVideoX1.5-5B-I2V` and loads LoRAs from
`aug_image/lora_config.example.yaml` or `aug_image/pos_lora_config.example.yaml`.
Each selected source image is generated once for each enabled LoRA config:

```text
planned_videos = selected_images * enabled_lora_configs
```

When moving to a new machine, start with a small run by lowering `--num-images`,
`--num-frames`, `--video-height`, and `--video-width`. Increase these only after
confirming GPU memory and runtime are acceptable. The Hugging Face model card
reports BF16 single-GPU inference as memory-heavy even with optimizations and
recommends CUDA 12.4; validate non-A100/H100 GPUs carefully before long runs.

Each LoRA YAML/JSON entry may define:

- `repo` or `path`: Hugging Face repo id or local LoRA folder/file.
- `weight_name`: optional `.safetensors` filename inside the repo.
- `adapter_name`: name used when loading the adapter into Diffusers.
- `scale`: adapter weight passed to `set_adapters`.
- `rotation`: input-image rotation before generation; `restore_video_orientation.py`
  reverses this after video generation.
- `suffix`: output filename suffix for identifying which LoRA produced a video.

When generation fails, check these Hugging Face references:

- [CogVideoX1.5-5B-I2V model card](https://huggingface.co/zai-org/CogVideoX1.5-5B-I2V)
- [Diffusers CogVideoX pipeline docs](https://huggingface.co/docs/diffusers/api/pipelines/cogvideox)
- [Diffusers memory optimization](https://huggingface.co/docs/diffusers/optimization/memory)
- [Diffusers LoRA loader docs](https://huggingface.co/docs/diffusers/api/loaders/lora)

Common checks:

- CUDA/PyTorch mismatch: verify the PyTorch build matches the CUDA runtime.
- Out-of-memory: keep `--cpu-offload`, reduce resolution/frame count, or follow
  the Hugging Face quantization/offloading examples.
- LoRA download or filename errors: open the LoRA repo page and confirm `repo`,
  `weight_name`, and access permissions.
- Very slow generation: CPU offload saves memory but can be slow; reduce the
  number of enabled LoRAs/images for one run or use a larger GPU.

## Project Notes

- Some output filenames use legacy terms such as `theta_squares.json` and
  `pos_cubes.json`; the documentation uses the term `bins` for these structures.
- Runtime outputs are written to the folders passed through `--work-dir`,
  `--feature-dir`, or each script's output arguments.
- Use `--generation-mode skip` only when generated feature JSON files already
  exist and the goal is to update the bin summary without generating videos.

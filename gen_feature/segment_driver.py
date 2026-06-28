"""Segment driver foreground masks with BiRefNet.

The saved mask is a grayscale PNG in the original image size. Bright pixels
represent the driver foreground; dark pixels are treated as background by
`estimate_driver_plane.py`.
"""

import argparse
from pathlib import Path
import sys

from io_utils import ensure_parent, iter_image_files, mirrored_path, parse_extensions


def select_device(requested_device):
    import torch

    if requested_device != "auto":
        return torch.device(requested_device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_birefnet(checkpoint_path, device, use_half):
    import torch

    # BiRefNet is imported from a local checkout because the original experiment
    # used repository code plus an external checkpoint.
    if load_birefnet.repo_dir:
        sys.path.insert(0, str(Path(load_birefnet.repo_dir).resolve()))
    from models.birefnet import BiRefNet
    from utils import check_state_dict

    model = BiRefNet(bb_pretrained=False)
    checkpoint_path = Path(checkpoint_path)
    if checkpoint_path.suffix == ".safetensors":
        from safetensors.torch import load_file

        state_dict = load_file(str(checkpoint_path), device=str(device))
    else:
        state_dict = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(check_state_dict(state_dict))

    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("high")

    model.to(device).eval()
    if use_half:
        model.half()
    return model


def build_transform(image_size, image_mode):
    from torchvision import transforms

    # BiRefNet expects ImageNet-normalized three-channel tensors.
    steps = [transforms.Resize(image_size)]
    if image_mode != "RGB":
        steps.append(transforms.Grayscale(num_output_channels=3))
    steps.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    return transforms.Compose(steps)


def extract_mask(model, image_path, device, image_size, use_half):
    import torch
    from PIL import Image
    from torchvision import transforms

    image = Image.open(image_path)
    input_image = build_transform(image_size, image.mode)(image).unsqueeze(0).to(device)
    if use_half:
        input_image = input_image.half()

    with torch.no_grad():
        prediction = model(input_image)[-1].sigmoid().cpu()

    # Resize the network output back to the original image dimensions so masks
    # align pixel-for-pixel with the depth maps.
    mask = transforms.ToPILImage()(prediction[0].squeeze())
    return mask.resize(image.size)


def run_foreground_removal(args):
    image_dir = Path(args.image_dir).resolve()
    output_dir = Path(args.output_dir or f"{image_dir}_remove").resolve()
    device = select_device(args.device)
    use_half = args.half and device.type == "cuda"
    load_birefnet.repo_dir = args.repo_dir
    model = load_birefnet(args.checkpoint, device, use_half)

    processed_count = 0
    for image_path in iter_image_files(image_dir, args.extensions):
        mask = extract_mask(model, image_path, device, tuple(args.image_size), use_half)
        mask_path = mirrored_path(image_path, image_dir, output_dir, extension=".png")
        ensure_parent(mask_path)
        mask.save(mask_path)

        processed_count += 1
        if args.log_interval and processed_count % args.log_interval == 0:
            print(processed_count)

    print(f"processed={processed_count} device={device} half={use_half}")


def build_arg_parser():
    parser = argparse.ArgumentParser(description="Generate driver foreground masks with BiRefNet.")
    parser.add_argument("--image-dir", required=True, help="Input image folder.")
    parser.add_argument("--output-dir", help="Output mask folder. Defaults to '<image-dir>_remove'.")
    parser.add_argument("--checkpoint", default="checkpoints/BiRefNet-HRSOD_DH-epoch_135.pth", help="BiRefNet checkpoint path.")
    parser.add_argument("--repo-dir", help="Optional BiRefNet repository path.")
    parser.add_argument("--device", default="auto", help="Device: auto, cuda, or cpu.")
    parser.add_argument("--image-size", nargs=2, type=int, default=[1024, 1024], metavar=("WIDTH", "HEIGHT"))
    parser.add_argument("--extensions", nargs="+", default=[".jpg"], type=str, help="Image extensions to process.")
    parser.add_argument("--half", action=argparse.BooleanOptionalAction, default=True, help="Use fp16 on CUDA.")
    parser.add_argument("--log-interval", type=int, default=100, help="Print progress every N images. Use 0 to disable.")
    return parser


def main():
    args = build_arg_parser().parse_args()
    args.extensions = parse_extensions(args.extensions)
    run_foreground_removal(args)


load_birefnet.repo_dir = None


if __name__ == "__main__":
    main()

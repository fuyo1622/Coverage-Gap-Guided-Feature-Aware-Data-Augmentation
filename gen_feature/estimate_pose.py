"""Estimate MeTRAbs body pose JSON files for each input image.

For every image, this stage writes two files with the same relative path:
`<name>.json` for 2D pixel-space joints and `<name>_world.json` for 3D
world-space joints. Later stages rely on the joint names and file naming here.
"""

import argparse
from pathlib import Path

from io_utils import dump_json, iter_image_files, mirrored_path, parse_extensions


JOINT_NAMES = [
    # The order matches the MeTRAbs `smpl_24` skeleton output. Do not reorder
    # without also updating downstream joint indices in extract_self_features.py.
    "pelvis",
    "left_hip",
    "right_hip",
    "spine1",
    "left_knee",
    "right_knee",
    "spine2",
    "left_ankle",
    "right_ankle",
    "spine3",
    "left_foot",
    "right_foot",
    "neck",
    "left_collar",
    "right_collar",
    "head",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hand",
    "right_hand",
]


def tensor_to_numpy(value):
    return value.numpy() if hasattr(value, "numpy") else value


def serialize_pose(pose_array, dimensions):
    if pose_array.shape[0] == 0:
        return []

    # Only the first detected person is serialized because this project focuses
    # on the driver. Multi-person frames are counted in the stage summary.
    pose_data = []
    for index, joint_name in enumerate(JOINT_NAMES):
        joint = {
            "name": joint_name,
            "x": float(pose_array[0, index, 0]),
            "y": float(pose_array[0, index, 1]),
        }
        if dimensions == 3:
            joint["z"] = float(pose_array[0, index, 2])
        pose_data.append(joint)
    return pose_data


def run_pose_detection(args):
    import tensorflow as tf

    image_dir = Path(args.image_dir).resolve()
    output_dir = Path(args.output_dir or f"{image_dir}_pose").resolve()
    # The MeTRAbs SavedModel is loaded once and reused for the whole folder.
    model = tf.saved_model.load(str(Path(args.model_dir)))

    processed_count = 0
    not_detected_count = 0
    multi_detection_count = 0

    for image_path in iter_image_files(image_dir, args.extensions):
        image = tf.io.decode_image(tf.io.read_file(str(image_path)), channels=3, expand_animations=False)
        prediction = model.detect_poses(
            image,
            skeleton=args.skeleton,
            max_detections=args.max_detections,
            detector_threshold=args.detector_threshold,
            default_fov_degrees=args.default_fov_degrees,
        )

        pose_2d = tensor_to_numpy(prediction["poses2d"])
        pose_3d = tensor_to_numpy(prediction["poses3d"])
        detection_count = max(pose_2d.shape[0], pose_3d.shape[0])

        if detection_count == 0:
            not_detected_count += 1
        elif detection_count > 1:
            multi_detection_count += 1

        pose_path = mirrored_path(image_path, image_dir, output_dir, extension=".json")
        pose_world_path = mirrored_path(image_path, image_dir, output_dir, suffix="_world", extension=".json")
        dump_json(pose_path, serialize_pose(pose_2d, dimensions=2))
        dump_json(pose_world_path, serialize_pose(pose_3d, dimensions=3))

        processed_count += 1
        if args.log_interval and processed_count % args.log_interval == 0:
            print(processed_count, not_detected_count, multi_detection_count)

    print(f"processed={processed_count} not_detected={not_detected_count} multi_detection={multi_detection_count}")


def build_arg_parser():
    parser = argparse.ArgumentParser(description="Generate MeTRAbs 2D and 3D pose JSON files for an image folder.")
    parser.add_argument("--image-dir", required=True, help="Input image folder.")
    parser.add_argument("--output-dir", help="Output pose folder. Defaults to '<image-dir>_pose'.")
    parser.add_argument("--model-dir", default="metrabs_eff2l_y4_360", help="MeTRAbs SavedModel directory.")
    parser.add_argument("--extensions", nargs="+", default=[".jpg"], type=str, help="Image extensions to process.")
    parser.add_argument("--skeleton", default="smpl_24", help="MeTRAbs skeleton name.")
    parser.add_argument("--max-detections", type=int, default=1, help="Maximum pose detections per image.")
    parser.add_argument("--detector-threshold", type=float, default=0.1, help="Pose detector threshold.")
    parser.add_argument("--default-fov-degrees", type=float, default=70.0, help="Default camera field of view.")
    parser.add_argument("--log-interval", type=int, default=100, help="Print progress every N images. Use 0 to disable.")
    return parser


def main():
    args = build_arg_parser().parse_args()
    args.extensions = parse_extensions(args.extensions)
    run_pose_detection(args)


if __name__ == "__main__":
    main()

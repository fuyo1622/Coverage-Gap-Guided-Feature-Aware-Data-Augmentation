"""Extract final self-feature JSON records from pose and plane outputs."""

import argparse
from pathlib import Path

import numpy as np

from io_utils import candidate_pose_paths, dump_json, iter_image_files, load_json, mirrored_path, parse_extensions


def get_angle(p1, p2, p3):
    v1 = p1 - p2
    v2 = p3 - p2
    denominator = np.linalg.norm(v1) * np.linalg.norm(v2)
    if denominator <= 1e-8:
        raise ValueError("Cannot calculate angle from zero-length vector")
    cos_angle = np.dot(v1, v2) / denominator
    return float(np.degrees(np.arccos(np.clip(cos_angle, -1.0, 1.0))))


def load_pose_for_image(image_path, image_dir, pose_dir, use_world_pose, fallback_prefix):
    for pose_path in candidate_pose_paths(
        image_path,
        image_dir,
        pose_dir,
        world=use_world_pose,
        fallback_prefix=fallback_prefix,
    ):
        if pose_path.exists():
            pose = load_json(pose_path)
            if pose:
                return pose
    return []


def pose_point(pose, index, use_world_pose):
    if use_world_pose:
        return np.array([pose[index]["x"], pose[index]["y"], pose[index]["z"]], dtype=float)
    return np.array([pose[index]["x"], pose[index]["y"]], dtype=float)


def compute_pose_label(pose, use_world_pose):
    left_shoulder = pose_point(pose, 16, use_world_pose)
    left_elbow = pose_point(pose, 18, use_world_pose)
    left_wrist = pose_point(pose, 20, use_world_pose)
    right_shoulder = pose_point(pose, 17, use_world_pose)
    right_elbow = pose_point(pose, 19, use_world_pose)
    right_wrist = pose_point(pose, 21, use_world_pose)

    angle1 = get_angle(left_shoulder, right_shoulder, right_elbow)
    angle2 = get_angle(right_shoulder, right_elbow, right_wrist)
    angle3 = get_angle(right_shoulder, left_shoulder, left_elbow)
    angle4 = get_angle(left_shoulder, left_elbow, left_wrist)

    # The rare-pose label follows the thesis rule: either arm becomes rare when
    # the shoulder span angle is unusual and the elbow is sharply bent.
    label = 1
    if (angle1 < 60 or angle1 > 120) and angle2 < 90:
        label = 0
    if (angle3 < 60 or angle3 > 120) and angle4 < 90:
        label = 0
    return label


def compute_plane_angles(plane_equation, orient_plane_normal=True):
    normal_vector = np.array(plane_equation[:3], dtype=float)
    norm = np.linalg.norm(normal_vector)
    if norm <= 1e-8:
        raise ValueError("Plane normal vector has zero length")

    normal_vector = normal_vector / norm
    if orient_plane_normal and normal_vector[2] > 0:
        normal_vector = -normal_vector

    elevation = np.arcsin(np.clip(normal_vector[1], -1.0, 1.0))
    cos_elevation = np.cos(elevation)
    if abs(cos_elevation) <= 1e-8:
        azimuth = 0.0
    else:
        azimuth = np.arccos(np.clip(normal_vector[0] / cos_elevation, -1.0, 1.0))
    return [float(np.degrees(elevation)), float(np.degrees(azimuth))]


def compute_feature(pose, plane, use_world_pose, orient_plane_normal=True):
    hip_midpoint = np.array(plane["torso_coordinates"][0], dtype=float)
    left_shoulder = np.array(plane["torso_coordinates"][1], dtype=float)
    right_shoulder = np.array(plane["torso_coordinates"][2], dtype=float)

    # Keep the output schema stable because aug_image consumes these exact keys.
    shoulder_distance = np.linalg.norm(left_shoulder - right_shoulder)
    driver_position = (left_shoulder + right_shoulder + hip_midpoint) / 3
    background_distance = plane["distance_stats"]["mean"]
    angles = compute_plane_angles(plane["plane_equation"], orient_plane_normal)
    pose_label = compute_pose_label(pose, use_world_pose)

    return {
        "distance": float(shoulder_distance),
        "position": driver_position.tolist(),
        "depth": float(background_distance),
        "angle": angles,
        "pose": pose_label,
    }


def process_dataset(args):
    image_dir = Path(args.image_dir).resolve()
    pose_dir = Path(args.pose_dir).resolve()
    plane_dir = Path(args.plane_dir).resolve()
    output_dir = Path(args.output_dir or f"{image_dir}_feature").resolve()
    use_world_pose = args.pose_space == "3d"

    processed_count = 0
    empty_count = 0
    skipped_count = 0

    for image_path in iter_image_files(image_dir, args.extensions):
        output_path = mirrored_path(image_path, image_dir, output_dir, extension=".json")
        pose = load_pose_for_image(image_path, image_dir, pose_dir, use_world_pose, args.pose_name_fallback_prefix)
        plane_path = mirrored_path(image_path, image_dir, plane_dir, extension=".json")

        if not pose or not plane_path.exists():
            dump_json(output_path, {}, indent=2)
            empty_count += 1
            continue

        try:
            plane = load_json(plane_path)
            if not plane:
                dump_json(output_path, {}, indent=2)
                empty_count += 1
                continue

            dump_json(output_path, compute_feature(pose, plane, use_world_pose, args.orient_plane_normal), indent=2)
            processed_count += 1
        except Exception as exc:
            if not args.skip_errors:
                raise
            dump_json(output_path, {}, indent=2)
            skipped_count += 1
            print(f"skip {image_path}: {exc}")

        if args.log_interval and (processed_count + empty_count + skipped_count) % args.log_interval == 0:
            print(processed_count, empty_count, skipped_count)

    print(f"processed={processed_count} empty={empty_count} skipped={skipped_count} pose_space={args.pose_space}")


def build_arg_parser():
    parser = argparse.ArgumentParser(description="Compute image-level self features from pose and driver-plane outputs.")
    parser.add_argument("--image-dir", required=True, help="Original image folder.")
    parser.add_argument("--pose-dir", required=True, help="Pose JSON folder from estimate_pose.py.")
    parser.add_argument("--plane-dir", required=True, help="Plane JSON folder from estimate_driver_plane.py.")
    parser.add_argument("--output-dir", help="Output feature folder. Defaults to '<image-dir>_feature'.")
    parser.add_argument("--pose-space", choices=["2d", "3d"], default="3d", help="Pose coordinates used for arm-angle categorization.")
    parser.add_argument("--orient-plane-normal", action=argparse.BooleanOptionalAction, default=True, help="Flip the plane normal before angle computation when c > 0.")
    parser.add_argument("--pose-name-fallback-prefix", default="WB_", help="Fallback prefix for legacy paired image names. Use '' to disable.")
    parser.add_argument("--extensions", nargs="+", default=[".jpg"], type=str, help="Image extensions to process.")
    parser.add_argument("--skip-errors", action="store_true", help="Write empty JSON files instead of stopping on bad samples.")
    parser.add_argument("--log-interval", type=int, default=100, help="Print progress every N images. Use 0 to disable.")
    return parser


def main():
    args = build_arg_parser().parse_args()
    args.extensions = parse_extensions(args.extensions)
    process_dataset(args)


if __name__ == "__main__":
    main()

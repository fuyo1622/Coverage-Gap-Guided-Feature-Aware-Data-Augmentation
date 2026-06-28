"""Fit the driver plane from pose joints, depth maps, and driver masks."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from io_utils import candidate_pose_pairs, dump_json, iter_image_files, load_json, mirrored_path, parse_extensions


class Human3DAnalyzer:
    def __init__(
        self,
        image_width,
        image_height,
        intrinsics_method="average",
        background_threshold=0,
        orient_plane_normal=True,
    ):
        self.image_width = image_width
        self.image_height = image_height
        self.intrinsics_method = intrinsics_method
        self.background_threshold = background_threshold
        self.orient_plane_normal = orient_plane_normal
        self.camera_matrix = None
        self.keypoints_2d = []
        self.keypoints_3d = []
        self.binary_mask = None
        self.depth_map = None

    def set_keypoints(self, keypoints_2d, keypoints_3d):
        self.keypoints_2d = keypoints_2d
        self.keypoints_3d = keypoints_3d

    def load_mask_and_depth(self, binary_mask, depth_map):
        self.binary_mask = binary_mask
        self.depth_map = depth_map

    def filter_valid_keypoints(self):
        kp_2d_dict = {kp["name"]: (kp["x"], kp["y"]) for kp in self.keypoints_2d}
        kp_3d_dict = {kp["name"]: (kp["x"], kp["y"], kp.get("z", 0)) for kp in self.keypoints_3d}

        valid_2d_points = []
        valid_3d_points = []
        valid_names = []

        for name, point_2d in kp_2d_dict.items():
            if name not in kp_3d_dict:
                continue

            x_2d, y_2d = point_2d
            x_3d, y_3d, z_3d = kp_3d_dict[name]
            if 0 <= x_2d < self.image_width and 0 <= y_2d < self.image_height:
                valid_2d_points.append([x_2d, y_2d])
                valid_3d_points.append([x_3d, y_3d, z_3d])
                valid_names.append(name)

        return (
            np.array(valid_2d_points, dtype=np.float32),
            np.array(valid_3d_points, dtype=np.float32),
            valid_names,
        )

    def calculate_intrinsics_pnp(self, points_2d, points_3d):
        import cv2

        try:
            from scipy.optimize import least_squares
        except ModuleNotFoundError:
            least_squares = None

        if len(points_2d) < 4:
            raise ValueError(f"Need at least 4 point correspondences for PnP, got {len(points_2d)}")

        # Start from a simple pinhole camera estimate, then refine only when enough
        # 2D/3D correspondences are available for a stable least-squares solve.
        fx = fy = max(self.image_width, self.image_height)
        cx = self.image_width / 2.0
        cy = self.image_height / 2.0
        camera_matrix = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float32)
        dist_coeffs = np.zeros((4, 1), dtype=np.float32)

        success, rvec, tvec = cv2.solvePnP(points_3d, points_2d, camera_matrix, dist_coeffs)
        if not success:
            raise RuntimeError("PnP algorithm failed")

        def reprojection_residuals(params):
            fx_opt, fy_opt, cx_opt, cy_opt = params[:4]
            rvec_opt = params[4:7]
            tvec_opt = params[7:10]
            matrix = np.array([[fx_opt, 0, cx_opt], [0, fy_opt, cy_opt], [0, 0, 1]], dtype=np.float32)
            projected_points, _ = cv2.projectPoints(points_3d, rvec_opt, tvec_opt, matrix, None)
            return (points_2d - projected_points.reshape(-1, 2)).flatten()

        initial_params = np.concatenate([[fx, fy, cx, cy], rvec.flatten(), tvec.flatten()])
        if least_squares is not None and len(points_2d) * 2 >= len(initial_params):
            optimized_params = least_squares(reprojection_residuals, initial_params, method="lm").x
        else:
            optimized_params = initial_params

        fx_opt, fy_opt, cx_opt, cy_opt = optimized_params[:4]
        optimized_camera_matrix = np.array([[fx_opt, 0, cx_opt], [0, fy_opt, cy_opt], [0, 0, 1]])
        final_residuals = reprojection_residuals(optimized_params)
        reprojection_error = np.sqrt(np.mean(final_residuals**2))
        return optimized_camera_matrix, reprojection_error

    def calculate_intrinsics_individual(self, points_2d, points_3d, valid_names):
        cx_default = self.image_width / 2.0
        cy_default = self.image_height / 2.0
        fx_values = []
        fy_values = []

        for index, _name in enumerate(valid_names):
            x_2d, y_2d = points_2d[index]
            x_3d, y_3d, z_3d = points_3d[index]

            if abs(z_3d) <= 1e-6:
                continue
            if abs(x_3d) > 1e-6:
                fx_values.append((x_2d - cx_default) * z_3d / x_3d)
            if abs(y_3d) > 1e-6:
                fy_values.append((y_2d - cy_default) * z_3d / y_3d)

        if not fx_values or not fy_values:
            raise ValueError("No valid focal length calculations possible")

        return np.array(
            [
                [np.mean(fx_values), 0, cx_default],
                [0, np.mean(fy_values), cy_default],
                [0, 0, 1],
            ]
        )

    def calculate_camera_intrinsics(self):
        valid_2d, valid_3d, valid_names = self.filter_valid_keypoints()
        camera_matrix_pnp = None
        camera_matrix_avg = None

        # Keep both calibration paths: PnP can be accurate, while the average
        # focal-length estimate is a useful fallback for noisy or sparse poses.
        try:
            camera_matrix_pnp, _reprojection_error = self.calculate_intrinsics_pnp(valid_2d, valid_3d)
        except Exception:
            camera_matrix_pnp = None

        try:
            camera_matrix_avg = self.calculate_intrinsics_individual(valid_2d, valid_3d, valid_names)
        except Exception:
            camera_matrix_avg = None

        if self.intrinsics_method == "pnp":
            self.camera_matrix = camera_matrix_pnp if camera_matrix_pnp is not None else camera_matrix_avg
        else:
            self.camera_matrix = camera_matrix_avg if camera_matrix_avg is not None else camera_matrix_pnp

        if self.camera_matrix is None:
            raise RuntimeError("Both camera calibration methods failed")

        return {
            "pnp_matrix": camera_matrix_pnp,
            "avg_matrix": camera_matrix_avg,
            "valid_correspondences": len(valid_2d),
            "valid_names": valid_names,
        }

    def get_torso_plane(self):
        kp_3d_dict = {
            kp["name"]: np.array([kp["x"], kp["y"], kp.get("z", 0)], dtype=float)
            for kp in self.keypoints_3d
        }
        required_points = ["pelvis", "left_shoulder", "right_shoulder"]

        missing_points = [point_name for point_name in required_points if point_name not in kp_3d_dict]
        if missing_points:
            raise ValueError(f"Missing required 3D keypoints: {missing_points}")

        pelvis, left_shoulder, right_shoulder = [kp_3d_dict[point_name] for point_name in required_points]
        normal = np.cross(left_shoulder - pelvis, right_shoulder - pelvis)
        normal_norm = np.linalg.norm(normal)
        if normal_norm <= 1e-8:
            raise ValueError("Torso keypoints are collinear; cannot define a plane")

        normal = normal / normal_norm
        if self.orient_plane_normal and normal[2] > 0:
            normal = -normal

        d = -np.dot(normal, pelvis)
        return [float(normal[0]), float(normal[1]), float(normal[2]), float(d)], [
            pelvis,
            left_shoulder,
            right_shoulder,
        ]

    def estimate_depth_scale(self):
        kp_2d_dict = {kp["name"]: (int(kp["x"]), int(kp["y"])) for kp in self.keypoints_2d}
        kp_3d_dict = {kp["name"]: kp.get("z", 0) for kp in self.keypoints_3d}
        depth_ratios = []

        # Depth-Anything returns relative depth, so align it to the pose model's
        # z-axis using the median ratio at visible keypoints.
        for name, point_2d in kp_2d_dict.items():
            if name not in kp_3d_dict:
                continue

            x_2d, y_2d = point_2d
            z_3d = kp_3d_dict[name]
            if 0 <= x_2d < self.image_width and 0 <= y_2d < self.image_height and abs(z_3d) > 1e-6:
                depth_value = self.depth_map[y_2d, x_2d]
                if depth_value > 0:
                    depth_ratios.append(z_3d / depth_value)

        if not depth_ratios:
            return 1.0
        return float(np.median(depth_ratios))

    def convert_depth_to_3d_coordinates(self, depth_scale_factor=1.0):
        if self.camera_matrix is None:
            raise ValueError("Camera matrix not calculated. Run calculate_camera_intrinsics() first.")

        fx = self.camera_matrix[0, 0]
        fy = self.camera_matrix[1, 1]
        cx = self.camera_matrix[0, 2]
        cy = self.camera_matrix[1, 2]

        background_mask = self.binary_mask <= self.background_threshold
        bg_y_coords, bg_x_coords = np.where(background_mask)
        if len(bg_x_coords) == 0:
            raise ValueError("No background pixels found in mask")

        # Only background pixels are projected; their distance to the torso plane
        # becomes the background-distance feature used downstream.
        depth_scale = self.estimate_depth_scale() * depth_scale_factor
        bg_depths = self.depth_map[bg_y_coords, bg_x_coords] * depth_scale
        bg_3d_coords = np.zeros((len(bg_x_coords), 3))
        bg_3d_coords[:, 2] = bg_depths
        bg_3d_coords[:, 0] = (bg_x_coords - cx) * bg_depths / fx
        bg_3d_coords[:, 1] = (bg_y_coords - cy) * bg_depths / fy
        return bg_3d_coords, depth_scale

    @staticmethod
    def calculate_distance_to_plane(points_3d, plane_equation):
        a, b, c, d = plane_equation
        numerator = np.abs(a * points_3d[:, 0] + b * points_3d[:, 1] + c * points_3d[:, 2] + d)
        denominator = np.sqrt(a**2 + b**2 + c**2)
        return numerator / denominator

    def analyze_background_distance_to_torso_plane(self):
        intrinsics_result = self.calculate_camera_intrinsics()
        plane_equation, torso_points = self.get_torso_plane()
        bg_3d_coords, depth_scale = self.convert_depth_to_3d_coordinates()
        distances = self.calculate_distance_to_plane(bg_3d_coords, plane_equation)

        return {
            "intrinsics": intrinsics_result,
            "camera_matrix": self.camera_matrix,
            "plane_equation": plane_equation,
            "torso_keypoints": torso_points,
            "depth_scale": depth_scale,
            "distance_stats": {
                "mean": float(np.mean(distances)),
                "median": float(np.median(distances)),
                "std": float(np.std(distances)),
                "min": float(np.min(distances)),
                "max": float(np.max(distances)),
                "num_points": int(len(distances)),
            },
        }


def load_depth_map(path):
    with np.load(path) as data:
        if "depth" in data.files:
            return data["depth"]
        return data[data.files[0]]


def load_pose_pair(image_path, image_dir, pose_dir, fallback_prefix):
    for pose_path, pose_world_path in candidate_pose_pairs(image_path, image_dir, pose_dir, fallback_prefix):
        if pose_path.exists() and pose_world_path.exists():
            pose_2d = load_json(pose_path)
            pose_3d = load_json(pose_world_path)
            if pose_2d and pose_3d:
                return pose_2d, pose_3d
    return [], []


def load_mask(mask_path, expected_shape):
    mask = np.array(Image.open(mask_path).convert("L"))
    if mask.shape != expected_shape:
        mask_image = Image.fromarray(mask).resize((expected_shape[1], expected_shape[0]), Image.Resampling.NEAREST)
        mask = np.array(mask_image)
    return mask


def build_result_payload(results):
    return {
        "torso_coordinates": [point.tolist() for point in results["torso_keypoints"]],
        "plane_equation": results["plane_equation"],
        "camera_matrix": results["camera_matrix"].tolist(),
        "distance_stats": results["distance_stats"],
        "depth_scale": float(results["depth_scale"]),
    }


def process_dataset(args):
    image_dir = Path(args.image_dir).resolve()
    pose_dir = Path(args.pose_dir).resolve()
    depth_dir = Path(args.depth_dir).resolve()
    remove_dir = Path(args.remove_dir).resolve()
    output_dir = Path(args.output_dir or f"{image_dir}_plane").resolve()

    processed_count = 0
    empty_count = 0
    skipped_count = 0

    for image_path in iter_image_files(image_dir, args.extensions):
        output_path = mirrored_path(image_path, image_dir, output_dir, extension=".json")
        pose_2d, pose_3d = load_pose_pair(image_path, image_dir, pose_dir, args.pose_name_fallback_prefix)
        if not pose_2d or not pose_3d:
            dump_json(output_path, {}, indent=2)
            empty_count += 1
            continue

        try:
            depth_path = mirrored_path(image_path, image_dir, depth_dir, extension=".npz")
            mask_path = mirrored_path(image_path, image_dir, remove_dir, extension=".png")
            depth_map = load_depth_map(depth_path)
            binary_mask = load_mask(mask_path, depth_map.shape)

            analyzer = Human3DAnalyzer(
                image_width=depth_map.shape[1],
                image_height=depth_map.shape[0],
                intrinsics_method=args.intrinsics_method,
                background_threshold=args.background_threshold,
                orient_plane_normal=args.orient_plane_normal,
            )
            analyzer.set_keypoints(pose_2d, pose_3d)
            analyzer.load_mask_and_depth(binary_mask, depth_map)
            results = analyzer.analyze_background_distance_to_torso_plane()
            dump_json(output_path, build_result_payload(results), indent=2)
            processed_count += 1
        except Exception as exc:
            if not args.skip_errors:
                raise
            dump_json(output_path, {}, indent=2)
            skipped_count += 1
            print(f"skip {image_path}: {exc}")

        if args.log_interval and (processed_count + empty_count + skipped_count) % args.log_interval == 0:
            print(processed_count, empty_count, skipped_count)

    print(f"processed={processed_count} empty_pose={empty_count} skipped={skipped_count}")


def build_arg_parser():
    parser = argparse.ArgumentParser(description="Compute driver plane and background distance statistics.")
    parser.add_argument("--image-dir", required=True, help="Original image folder.")
    parser.add_argument("--pose-dir", required=True, help="Pose JSON folder from estimate_pose.py.")
    parser.add_argument("--depth-dir", required=True, help="Depth NPZ folder from estimate_depth.py.")
    parser.add_argument("--remove-dir", required=True, help="Foreground mask folder from segment_driver.py.")
    parser.add_argument("--output-dir", help="Output plane folder. Defaults to '<image-dir>_plane'.")
    parser.add_argument("--extensions", nargs="+", default=[".jpg"], type=str, help="Image extensions to process.")
    parser.add_argument("--intrinsics-method", choices=["average", "pnp"], default="average")
    parser.add_argument("--background-threshold", type=int, default=0, help="Mask pixels <= threshold are treated as background.")
    parser.add_argument("--orient-plane-normal", action=argparse.BooleanOptionalAction, default=True, help="Flip the plane normal so c <= 0.")
    parser.add_argument("--pose-name-fallback-prefix", default="WB_", help="Fallback prefix for legacy paired image names. Use '' to disable.")
    parser.add_argument("--skip-errors", action="store_true", help="Write empty JSON files instead of stopping on bad samples.")
    parser.add_argument("--log-interval", type=int, default=100, help="Print progress every N images. Use 0 to disable.")
    return parser


def main():
    args = build_arg_parser().parse_args()
    args.extensions = parse_extensions(args.extensions)
    process_dataset(args)


if __name__ == "__main__":
    main()

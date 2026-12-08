import os
from typing import Optional, Tuple
import cv2
import numpy as np

from calibration import WallCalibrationData
from config import ScannerConfig


def compute_video_background(
    video_path: str,
    target_width: int,
    target_height: int,
    sample_count: int,
    percentile: int,
) -> np.ndarray:
    """
    Оценивает статический фон видео по перцентилю выборки кадров.
    Движущаяся линия лазера исчезает, а неподвижный красный клей и корпус объекта остаются.
    """
    capture = cv2.VideoCapture(video_path)
    if not capture.isOpened():
        raise RuntimeError(f"Не удалось открыть видео '{video_path}'.")

    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    sampled_frames = []

    if total_frames > 0:
        num_samples = min(sample_count, total_frames)
        frame_indices = np.linspace(0, total_frames - 1, num_samples, dtype=np.int32)
        for index in frame_indices:
            capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
            is_ok, frame = capture.read()
            if not is_ok:
                continue
            if frame.shape[:2] != (target_height, target_width):
                frame = cv2.resize(frame, (target_width, target_height))
            sampled_frames.append(frame)
    else:
        all_frames = []
        while True:
            is_ok, frame = capture.read()
            if not is_ok:
                break
            if frame.shape[:2] != (target_height, target_width):
                frame = cv2.resize(frame, (target_width, target_height))
            all_frames.append(frame)
        if len(all_frames) > 0:
            step = max(1, len(all_frames) // sample_count)
            sampled_frames = all_frames[::step]

    capture.release()

    if len(sampled_frames) == 0:
        raise RuntimeError(f"Видео '{video_path}' не содержит читаемых кадров.")

    frame_stack = np.stack(sampled_frames, axis=0)
    k_index = int(round((percentile / 100.0) * (len(sampled_frames) - 1)))
    k_index = max(0, min(len(sampled_frames) - 1, k_index))
    background_uint8 = np.partition(frame_stack, k_index, axis=0)[k_index]
    return background_uint8


def extract_peak_centerline(
    score_map: np.ndarray, roi_mask: np.ndarray, thresh: float, half_window: int
) -> np.ndarray:
    """Находит субпиксельный центр яркости в окне +-half_window вокруг максимума каждого столбца."""
    masked_scores = np.where(roi_mask > 0, score_map, 0.0)
    column_maxima = np.max(masked_scores, axis=0)
    valid_xs = np.where(column_maxima > thresh)[0]
    if len(valid_xs) == 0:
        return np.empty((0, 2), dtype=np.float64)

    peak_ys = np.argmax(masked_scores[:, valid_xs], axis=0)
    frame_height = score_map.shape[0]

    offsets = np.arange(-half_window, half_window + 1)
    raw_ys = peak_ys[None, :] + offsets[:, None]
    in_bounds = (raw_ys >= 0) & (raw_ys < frame_height)
    ys_grid = np.clip(raw_ys, 0, frame_height - 1)
    xs_grid = np.broadcast_to(valid_xs[None, :], ys_grid.shape)

    window_vals = np.where(in_bounds, masked_scores[ys_grid, xs_grid], 0.0)
    base_level = thresh * 0.5
    weights = np.where(window_vals > base_level, window_vals - base_level, 0.0)
    weight_sums = np.sum(weights, axis=0)

    active_pixels = np.sum(window_vals > thresh, axis=0)
    valid_columns = (weight_sums > 0.0) & (active_pixels <= 2 * half_window)
    if not np.any(valid_columns):
        return np.empty((0, 2), dtype=np.float64)

    center_x = valid_xs[valid_columns].astype(np.float64)
    center_y = (
        np.sum(ys_grid[:, valid_columns] * weights[:, valid_columns], axis=0)
        / weight_sums[valid_columns]
    ).astype(np.float64)
    return np.column_stack((center_x, center_y))


def fit_2d_line_ransac(
    uv_points: np.ndarray,
    iterations: int,
    thresh_px: float,
    min_inliers: int,
    min_inlier_ratio: float,
) -> Optional[Tuple[Tuple[float, float, float], np.ndarray, float]]:
    num_points = len(uv_points)
    if num_points < min_inliers:
        return None

    rng = np.random.default_rng(42)
    best_inliers = None
    best_count = -1

    for _ in range(iterations):
        indices = rng.choice(num_points, size=2, replace=False)
        pt1 = uv_points[indices[0]]
        pt2 = uv_points[indices[1]]
        diff = pt2 - pt1
        segment_len = float(np.linalg.norm(diff))
        if segment_len < 15.0:
            continue

        coeff_a = -diff[1] / segment_len
        coeff_b = diff[0] / segment_len
        coeff_c = -(coeff_a * pt1[0] + coeff_b * pt1[1])

        distances = np.abs(uv_points[:, 0] * coeff_a + uv_points[:, 1] * coeff_b + coeff_c)
        inliers = distances < thresh_px
        inlier_count = int(np.count_nonzero(inliers))
        if inlier_count > best_count:
            best_count = inlier_count
            best_inliers = inliers

    if best_inliers is None or best_count < min_inliers:
        return None

    inlier_ratio = float(best_count) / float(num_points)
    if inlier_ratio < min_inlier_ratio:
        return None

    inlier_points = uv_points[best_inliers]
    centroid = np.mean(inlier_points, axis=0)
    _, _, vh = np.linalg.svd(inlier_points - centroid, full_matrices=False)
    line_normal = vh[-1, :]
    line_normal = line_normal / np.linalg.norm(line_normal)

    coeff_a = float(line_normal[0])
    coeff_b = float(line_normal[1])
    coeff_c = -(coeff_a * float(centroid[0]) + coeff_b * float(centroid[1]))
    return (coeff_a, coeff_b, coeff_c), best_inliers, inlier_ratio


def point_to_line_dist_2d(
    uv_points: np.ndarray, line_params: Tuple[float, float, float]
) -> np.ndarray:
    coeff_a, coeff_b, coeff_c = line_params
    return np.abs(uv_points[:, 0] * coeff_a + uv_points[:, 1] * coeff_b + coeff_c)


def pixels_to_rays(
    uv_points: np.ndarray, camera_matrix: np.ndarray, dist_coeffs: np.ndarray
) -> np.ndarray:
    reshaped_pts = uv_points.reshape(-1, 1, 2).astype(np.float64)
    undistorted = cv2.undistortPoints(reshaped_pts, camera_matrix, dist_coeffs).reshape(-1, 2)
    return np.hstack([undistorted, np.ones((len(undistorted), 1), dtype=np.float64)])


def intersect_rays_with_plane(
    uv_points: np.ndarray,
    plane: Tuple[np.ndarray, float],
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    if len(uv_points) == 0:
        return np.empty((0, 3), dtype=np.float64), np.empty((0, 2), dtype=np.float64)

    normal, plane_d = plane
    rays = pixels_to_rays(uv_points, camera_matrix, dist_coeffs)

    denominators = rays @ normal
    valid = np.abs(denominators) > 1e-6
    rays = rays[valid]
    denominators = denominators[valid]
    uv_valid = uv_points[valid]

    ray_scale = -plane_d / denominators
    in_front = ray_scale > 0.0
    points_3d = rays[in_front] * ray_scale[in_front, np.newaxis]
    return points_3d, uv_valid[in_front]


def fit_balanced_laser_plane(
    points_3d_left: np.ndarray,
    points_3d_right: np.ndarray,
    plane_left: Tuple[np.ndarray, float],
    plane_right: Tuple[np.ndarray, float],
    config: ScannerConfig,
) -> Optional[Tuple[np.ndarray, float, float]]:
    num_left = len(points_3d_left)
    num_right = len(points_3d_right)
    if num_left < config.min_wall_inliers or num_right < config.min_wall_inliers:
        return None

    all_points = np.vstack((points_3d_left, points_3d_right))
    weights = np.concatenate(
        [
            np.full(num_left, 0.5 / num_left, dtype=np.float64),
            np.full(num_right, 0.5 / num_right, dtype=np.float64),
        ]
    )

    centroid = np.sum(all_points * weights[:, None], axis=0)
    centered = all_points - centroid
    weighted_centered = centered * np.sqrt(weights)[:, None]

    _, _, vh = np.linalg.svd(weighted_centered, full_matrices=False)
    normal = vh[-1, :]
    normal = normal / np.linalg.norm(normal)

    if normal[1] < 0.0:
        normal = -normal
    plane_d = -float(np.dot(normal, centroid))

    cos_left = abs(float(np.dot(normal, plane_left[0])))
    cos_right = abs(float(np.dot(normal, plane_right[0])))
    if cos_left > config.max_wall_parallel_cos or cos_right > config.max_wall_parallel_cos:
        return None

    residuals_left = np.abs(points_3d_left @ normal + plane_d)
    residuals_right = np.abs(points_3d_right @ normal + plane_d)
    rmse_left = float(np.sqrt(np.mean(residuals_left ** 2)))
    rmse_right = float(np.sqrt(np.mean(residuals_right ** 2)))

    if rmse_left > config.max_wall_rmse_mm or rmse_right > config.max_wall_rmse_mm:
        return None

    return normal, plane_d, max(rmse_left, rmse_right)


def rotate_points_around_axis(
    points_3d: np.ndarray,
    axis_point: np.ndarray,
    axis_direction: np.ndarray,
    angle_deg: float,
) -> np.ndarray:
    """Поворачивает 3D-точки вокруг оси (axis_point, axis_direction) на угол angle_deg."""
    if len(points_3d) == 0 or abs(angle_deg) < 1e-9:
        return points_3d.copy()

    angle_rad = np.deg2rad(float(angle_deg))
    rotation_vec = (axis_direction * angle_rad).reshape(3, 1).astype(np.float64)
    rotation_matrix, _ = cv2.Rodrigues(rotation_vec)

    shifted = points_3d.astype(np.float64) - axis_point.reshape(1, 3)
    rotated = (shifted @ rotation_matrix.T) + axis_point.reshape(1, 3)
    return rotated


def draw_laser_wall_intersections(
    frame: np.ndarray,
    plane_left: Tuple[np.ndarray, float],
    plane_right: Tuple[np.ndarray, float],
    laser_plane: Tuple[np.ndarray, float],
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray,
    line_length_mm: float = 450.0,
) -> None:
    normal_left, d_left = plane_left
    normal_right, d_right = plane_right
    normal_laser, d_laser = laser_plane

    linear_matrix = np.vstack([normal_left, normal_right, normal_laser])
    rhs_vector = -np.array([d_left, d_right, d_laser], dtype=np.float64)
    if abs(float(np.linalg.det(linear_matrix))) < 1e-6:
        return

    corner_3d = np.linalg.solve(linear_matrix, rhs_vector)
    zero_vec = np.zeros((3, 1), dtype=np.float64)

    wall_configs = [
        (normal_left, -1.0, (255, 255, 0)),
        (normal_right, 1.0, (255, 0, 255)),
    ]
    for wall_normal, sign_x, line_color in wall_configs:
        direction = np.cross(wall_normal, normal_laser)
        direction_norm = float(np.linalg.norm(direction))
        if direction_norm < 1e-6:
            continue
        direction = direction / direction_norm
        if direction[0] * sign_x < 0.0:
            direction = -direction

        sample_steps = np.linspace(0.0, line_length_mm, 40)
        line_points_3d = corner_3d.reshape(1, 3) + np.outer(sample_steps, direction)
        projected_2d, _ = cv2.projectPoints(
            line_points_3d.astype(np.float64), zero_vec, zero_vec, camera_matrix, dist_coeffs
        )
        polyline = np.round(projected_2d.reshape(-1, 1, 2)).astype(np.int32)
        cv2.polylines(frame, [polyline], isClosed=False, color=line_color, thickness=1, lineType=cv2.LINE_AA)


def process_single_video(
    video_path: str,
    angle_deg: float,
    calibration: WallCalibrationData,
    wall_left_clean_mask: np.ndarray,
    wall_right_clean_mask: np.ndarray,
    object_mask: np.ndarray,
    config: ScannerConfig,
) -> Tuple[np.ndarray, np.ndarray, bool]:
    """Обрабатывает одно видео скана и возвращает (points_3d, colors_rgb, stop_all_flag)."""
    frame_width = calibration.frame_width
    frame_height = calibration.frame_height
    normal_left, d_left = calibration.plane_left
    normal_right, d_right = calibration.plane_right

    print(f"\n--- Обработка '{video_path}' (угол платформы {angle_deg:.1f}°) ---")
    background_uint8 = compute_video_background(
        video_path=video_path,
        target_width=frame_width,
        target_height=frame_height,
        sample_count=config.background_sample_frames,
        percentile=config.background_percentile,
    )
    background_float = background_uint8.astype(np.float32)
    background_red = background_float[:, :, 2]
    background_green = background_float[:, :, 1]
    background_redness = background_red - background_green

    capture = cv2.VideoCapture(video_path)
    if not capture.isOpened():
        raise RuntimeError(f"Не удалось открыть видео '{video_path}'.")

    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    video_points_list = []
    video_colors_list = []
    accepted_frames = 0
    frame_idx = 0
    stop_all = False

    while True:
        is_ok, frame = capture.read()
        if not is_ok:
            break
        frame_idx += 1

        if frame.shape[:2] != (frame_height, frame_width):
            frame = cv2.resize(frame, (frame_width, frame_height))

        blue_channel = frame[:, :, 0].astype(np.float32)
        green_channel = frame[:, :, 1].astype(np.float32)
        red_channel = frame[:, :, 2].astype(np.float32)

        delta_red = red_channel - background_red
        frame_redness = red_channel - green_channel
        delta_redness = frame_redness - background_redness

        wall_score = np.minimum(frame_redness, delta_redness)
        wall_score[
            (delta_red < config.wall_delta_red_min)
            | (red_channel < 50.0)
            | (red_channel < blue_channel - 10.0)
        ] = 0.0

        raw_object_red = red_channel - np.maximum(green_channel, 0.90 * blue_channel)
        object_score = np.minimum(raw_object_red, delta_redness)
        object_score[(delta_red < config.object_delta_red_min) | (red_channel < 75.0)] = 0.0

        uv_left_raw = extract_peak_centerline(
            wall_score, wall_left_clean_mask, config.wall_laser_thresh, config.peak_half_window_px
        )
        uv_right_raw = extract_peak_centerline(
            wall_score, wall_right_clean_mask, config.wall_laser_thresh, config.peak_half_window_px
        )
        uv_object = extract_peak_centerline(
            object_score, object_mask, config.object_laser_thresh, config.peak_half_window_px
        )

        fit_left = fit_2d_line_ransac(
            uv_left_raw,
            config.ransac_2d_iterations,
            config.ransac_2d_thresh_px,
            config.min_wall_inliers,
            config.min_wall_inlier_ratio,
        )
        fit_right = fit_2d_line_ransac(
            uv_right_raw,
            config.ransac_2d_iterations,
            config.ransac_2d_thresh_px,
            config.min_wall_inliers,
            config.min_wall_inlier_ratio,
        )

        laser_solution = None
        uv_left_clean = np.empty((0, 2), dtype=np.float64)
        uv_right_clean = np.empty((0, 2), dtype=np.float64)
        uv_object_accepted = np.empty((0, 2), dtype=np.float64)
        uv_object_rejected = np.empty((0, 2), dtype=np.float64)

        if fit_left is not None and fit_right is not None:
            line_2d_left, inliers_left, _ = fit_left
            line_2d_right, inliers_right, _ = fit_right
            uv_left_clean = uv_left_raw[inliers_left]
            uv_right_clean = uv_right_raw[inliers_right]

            points_3d_left, _ = intersect_rays_with_plane(
                uv_left_clean, calibration.plane_left, calibration.camera_matrix, calibration.dist_coeffs
            )
            points_3d_right, _ = intersect_rays_with_plane(
                uv_right_clean, calibration.plane_right, calibration.camera_matrix, calibration.dist_coeffs
            )

            laser_solution = fit_balanced_laser_plane(
                points_3d_left,
                points_3d_right,
                calibration.plane_left,
                calibration.plane_right,
                config,
            )

            if laser_solution is not None and len(uv_object) > 0:
                normal_laser, d_laser, _ = laser_solution
                laser_plane = (normal_laser, d_laser)

                dist_2d_left = point_to_line_dist_2d(uv_object, line_2d_left)
                dist_2d_right = point_to_line_dist_2d(uv_object, line_2d_right)
                far_from_lines = np.minimum(dist_2d_left, dist_2d_right) > config.min_2d_wall_dist_px

                uv_far_2d = uv_object[far_from_lines]
                uv_rejected_2d = uv_object[~far_from_lines]

                points_object_3d, uv_object_valid = intersect_rays_with_plane(
                    uv_far_2d, laser_plane, calibration.camera_matrix, calibration.dist_coeffs
                )

                dist_to_wall_left = points_object_3d @ normal_left + d_left
                dist_to_wall_right = points_object_3d @ normal_right + d_right

                is_body_point = (
                    (dist_to_wall_left > config.plane_clearance_mm)
                    & (dist_to_wall_right > config.plane_clearance_mm)
                    & (dist_to_wall_left < config.max_wall_dist_mm)
                    & (dist_to_wall_right < config.max_wall_dist_mm)
                )

                body_points_3d = points_object_3d[is_body_point]
                uv_object_accepted = uv_object_valid[is_body_point]

                rejected_parts = []
                if len(uv_rejected_2d) > 0:
                    rejected_parts.append(uv_rejected_2d)
                if np.any(~is_body_point):
                    rejected_parts.append(uv_object_valid[~is_body_point])
                if len(rejected_parts) > 0:
                    uv_object_rejected = np.vstack(rejected_parts)

                if len(body_points_3d) >= config.min_object_points_per_frame:
                    accepted_frames += 1
                    video_points_list.append(body_points_3d)

                    pixel_x = np.clip(np.round(uv_object_accepted[:, 0]).astype(int), 0, frame_width - 1)
                    pixel_y = np.clip(np.round(uv_object_accepted[:, 1]).astype(int), 0, frame_height - 1)
                    rgb_colors = background_uint8[pixel_y, pixel_x][:, ::-1]
                    video_colors_list.append(rgb_colors)

        if config.show_scan_preview:
            visual = frame.copy()
            for point in uv_left_clean:
                cv2.circle(visual, (int(round(point[0])), int(round(point[1]))), 1, (255, 255, 0), -1)
            for point in uv_right_clean:
                cv2.circle(visual, (int(round(point[0])), int(round(point[1]))), 1, (255, 0, 255), -1)

            if laser_solution is not None:
                draw_laser_wall_intersections(
                    visual,
                    calibration.plane_left,
                    calibration.plane_right,
                    (laser_solution[0], laser_solution[1]),
                    calibration.camera_matrix,
                    calibration.dist_coeffs,
                )
                for point in uv_object_rejected:
                    cv2.circle(visual, (int(round(point[0])), int(round(point[1]))), 2, (0, 140, 255), -1)
                for point in uv_object_accepted:
                    cv2.circle(visual, (int(round(point[0])), int(round(point[1]))), 2, (0, 255, 0), -1)

                status_text = (
                    f"{os.path.basename(video_path)} ({angle_deg:.0f} deg) | "
                    f"Frame {frame_idx}/{total_frames} | RMSE {laser_solution[2]:.2f}mm | "
                    f"Body: {len(uv_object_accepted)} (Q: next, ESC: finish)"
                )
                status_color = (0, 255, 0)
            else:
                status_text = (
                    f"{os.path.basename(video_path)} ({angle_deg:.0f} deg) | "
                    f"Frame {frame_idx}/{total_frames} | SKIPPED (Q: next, ESC: finish)"
                )
                status_color = (0, 140, 255)

            cv2.rectangle(visual, (0, 0), (frame_width, 48), (15, 15, 15), -1)
            cv2.putText(visual, status_text, (15, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.62, status_color, 2)
            cv2.imshow("Scanning Progress", visual)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q")):
                break
            if key == 27:
                stop_all = True
                break

    capture.release()

    if len(video_points_list) == 0:
        print(f"В видео '{video_path}' не найдено валидных точек объекта.")
        return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.uint8), stop_all

    points_out = np.vstack(video_points_list)
    colors_out = np.vstack(video_colors_list)
    print(f"Видео '{video_path}': валидных кадров {accepted_frames}/{frame_idx}, точек {len(points_out)}.")
    return points_out, colors_out, stop_all
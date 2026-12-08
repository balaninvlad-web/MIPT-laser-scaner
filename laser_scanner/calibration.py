from dataclasses import dataclass
from typing import Optional, Tuple
import cv2
import numpy as np


@dataclass
class WallCalibrationData:
    camera_matrix: np.ndarray
    dist_coeffs: np.ndarray
    plane_left: Tuple[np.ndarray, float]
    plane_right: Tuple[np.ndarray, float]
    axis_point: np.ndarray
    axis_direction: np.ndarray
    frame_width: int
    frame_height: int
    calibration_preview: np.ndarray


def capture_empty_frame_from_camera(camera_index: int = 0, use_dshow: bool = True) -> np.ndarray:
    """Открывает поток с камеры и делает снимок пустого угла по нажатию SPACE или ENTER."""
    if use_dshow:
        capture = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
    else:
        capture = cv2.VideoCapture(camera_index)

    if not capture.isOpened():
        capture = cv2.VideoCapture(camera_index)
    if not capture.isOpened():
        raise RuntimeError(f"Не удалось открыть камеру с индексом {camera_index}.")

    window_name = "Camera Init: Capture Empty Corner"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 1280, 760)

    captured_frame = None
    while True:
        is_ok, frame = capture.read()
        if not is_ok:
            capture.release()
            cv2.destroyWindow(window_name)
            raise RuntimeError("Не удалось получить кадр с камеры.")
        frame = cv2.flip(frame, 0)

        display = frame.copy()
        frame_width = display.shape[1]
        # cv2.rectangle(display, (10, 10), (frame_width - 10, 62), (20, 20, 20), -1)
        cv2.putText(
            display,
            "Empty boards preview | SPACE / ENTER: capture | Q / ESC: cancel",
            (20, 44),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (0, 0, 255),
            1,
        )
        cv2.imshow(window_name, display)

        key = cv2.waitKey(20) & 0xFF
        if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
            break
        if key in (13, 32):
            captured_frame = frame.copy()
            break
        if key in (ord("q"), ord("Q"), 27):
            break

    capture.release()
    cv2.destroyWindow(window_name)

    if captured_frame is None:
        raise RuntimeError("Захват снимка с камеры отменён пользователем.")

    return captured_frame


def build_camera_matrix(
    frame_width: int, frame_height: int, focal_length: float
) -> Tuple[np.ndarray, np.ndarray]:
    camera_matrix = np.array(
        [
            [float(focal_length), 0.0, frame_width / 2.0],
            [0.0, float(focal_length), frame_height / 2.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    dist_coeffs = np.zeros((5, 1), dtype=np.float64)
    return camera_matrix, dist_coeffs


def find_board_corners(
    empty_gray: np.ndarray, roi_x_range: Tuple[int, int], square_size_mm: float
) -> Optional[Tuple[np.ndarray, np.ndarray, Tuple[int, int]]]:
    """Ищет углы шахматной доски в заданном диапазоне X и возвращает (corners_global, object_points, size)."""
    x_start, x_end = roi_x_range
    gray_roi = empty_gray[:, x_start:x_end]

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    candidate_sizes = [(6, 9), (9, 6), (7, 6), (6, 7), (8, 6), (6, 8)]

    for board_size in candidate_sizes:
        found, corners = cv2.findChessboardCorners(
            gray_roi,
            board_size,
            flags=cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE,
        )
        if found:
            corners_subpix = cv2.cornerSubPix(gray_roi, corners, (11, 11), (-1, -1), criteria)
            corners_global = corners_subpix.copy().astype(np.float32)
            corners_global[:, 0] += float(x_start)

            cols, rows = board_size
            object_points = np.zeros((cols * rows, 3), dtype=np.float32)
            object_points[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
            object_points *= float(square_size_mm)
            return corners_global, object_points, board_size

    return None


def solve_wall_plane(
    corners_global: np.ndarray,
    object_points: np.ndarray,
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray,
) -> Optional[Tuple[np.ndarray, float, np.ndarray, np.ndarray]]:
    """Вычисляет плоскость доски с единичной нормалью, направленной строго в сторону камеры."""
    is_ok, rvec, tvec = cv2.solvePnP(object_points, corners_global, camera_matrix, dist_coeffs)
    if not is_ok:
        return None

    rotation_matrix, _ = cv2.Rodrigues(rvec)
    normal = rotation_matrix[:, 2].astype(np.float64)
    normal = normal / np.linalg.norm(normal)
    origin_point = tvec.ravel().astype(np.float64)

    # Ориентируем нормаль так, чтобы камера (0, 0, 0) лежала в положительном полупространстве
    if float(np.dot(normal, origin_point)) > 0.0:
        normal = -normal

    plane_d = -float(np.dot(normal, origin_point))
    return normal, plane_d, rvec, tvec


def estimate_focal_from_orthogonal_walls(
    corners_left: np.ndarray,
    object_points_left: np.ndarray,
    corners_right: np.ndarray,
    object_points_right: np.ndarray,
    frame_width: int,
    frame_height: int,
) -> float:
    """Подбирает фокусное расстояние, при котором угол между стенками наиболее близок к 90°."""
    best_focal = float(frame_width)
    best_abs_cos = float("inf")

    for focal_candidate in np.linspace(0.55 * frame_width, 1.45 * frame_width, 91):
        camera_matrix, dist_coeffs = build_camera_matrix(
            frame_width, frame_height, float(focal_candidate)
        )
        result_left = solve_wall_plane(corners_left, object_points_left, camera_matrix, dist_coeffs)
        result_right = solve_wall_plane(corners_right, object_points_right, camera_matrix, dist_coeffs)
        if result_left is None or result_right is None:
            continue
        abs_cos = abs(float(np.dot(result_left[0], result_right[0])))
        if abs_cos < best_abs_cos:
            best_abs_cos = abs_cos
            best_focal = float(focal_candidate)

    focal_min = max(0.50 * frame_width, best_focal - 0.04 * frame_width)
    focal_max = min(1.50 * frame_width, best_focal + 0.04 * frame_width)
    for focal_candidate in np.linspace(focal_min, focal_max, 41):
        camera_matrix, dist_coeffs = build_camera_matrix(
            frame_width, frame_height, float(focal_candidate)
        )
        result_left = solve_wall_plane(corners_left, object_points_left, camera_matrix, dist_coeffs)
        result_right = solve_wall_plane(corners_right, object_points_right, camera_matrix, dist_coeffs)
        if result_left is None or result_right is None:
            continue
        abs_cos = abs(float(np.dot(result_left[0], result_right[0])))
        if abs_cos < best_abs_cos:
            best_abs_cos = abs_cos
            best_focal = float(focal_candidate)

    return best_focal


def build_rotation_axis_from_walls(
    plane_left: Tuple[np.ndarray, float],
    plane_right: Tuple[np.ndarray, float],
    distance_mm: float,
    reference_point: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Строит единственную 3D-ось вращения в квадранте камеры на расстоянии +distance_mm
    перед обеими плоскостями досок.
    """
    if distance_mm < 0.0:
        raise ValueError("Расстояние от плоскостей досок до оси должно быть неотрицательным.")

    normal_left, d_left = plane_left
    normal_right, d_right = plane_right

    if d_left <= 0.0 or d_right <= 0.0:
        raise RuntimeError("Некорректная ориентация плоскостей стенок: камера не в положительном полупространстве.")

    axis_direction = np.cross(normal_left, normal_right)
    direction_norm = float(np.linalg.norm(axis_direction))
    if direction_norm < 1e-6:
        raise RuntimeError("Плоскости досок почти параллельны — невозможно построить ось вращения.")
    axis_direction = axis_direction / direction_norm

    if axis_direction[1] < 0.0:
        axis_direction = -axis_direction

    linear_matrix = np.vstack([normal_left, normal_right, axis_direction])
    rhs_vector = np.array(
        [
            float(distance_mm) - d_left,
            float(distance_mm) - d_right,
            float(np.dot(axis_direction, reference_point)),
        ],
        dtype=np.float64,
    )
    axis_point = np.linalg.solve(linear_matrix, rhs_vector)

    if axis_point[2] <= 0.0:
        raise RuntimeError("Расчётная ось вращения оказалась позади камеры. Проверьте калибровку досок.")

    return axis_point, axis_direction


def draw_board_axes(
    image: np.ndarray,
    corners_global: np.ndarray,
    rvec: np.ndarray,
    tvec: np.ndarray,
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray,
    square_size_mm: float,
) -> None:
    axis_length = float(square_size_mm) * 3.0
    axis_3d = np.array(
        [[axis_length, 0.0, 0.0], [0.0, axis_length, 0.0], [0.0, 0.0, -axis_length]],
        dtype=np.float64,
    )
    projected_pts, _ = cv2.projectPoints(axis_3d, rvec, tvec, camera_matrix, dist_coeffs)
    origin = (int(round(corners_global[0, 0])), int(round(corners_global[0, 1])))
    pt_x = (int(round(projected_pts[0, 0, 0])), int(round(projected_pts[0, 0, 1])))
    pt_y = (int(round(projected_pts[1, 0, 0])), int(round(projected_pts[1, 0, 1])))
    pt_z = (int(round(projected_pts[2, 0, 0])), int(round(projected_pts[2, 0, 1])))

    cv2.line(image, origin, pt_x, (0, 0, 255), 3)
    cv2.line(image, origin, pt_y, (0, 255, 0), 3)
    cv2.line(image, origin, pt_z, (255, 0, 0), 3)


def draw_rotation_axis_on_image(
    image: np.ndarray,
    axis_point: np.ndarray,
    axis_direction: np.ndarray,
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray,
    distance_mm: float,
    half_length_mm: float = 220.0,
) -> None:
    sample_offsets = np.linspace(-half_length_mm, half_length_mm, 60)
    points_3d = axis_point.reshape(1, 3) + np.outer(sample_offsets, axis_direction)
    points_3d = points_3d[points_3d[:, 2] > 10.0]
    if len(points_3d) < 2:
        return

    zero_vec = np.zeros((3, 1), dtype=np.float64)
    projected_2d, _ = cv2.projectPoints(
        points_3d.astype(np.float64), zero_vec, zero_vec, camera_matrix, dist_coeffs
    )
    polyline = np.round(projected_2d.reshape(-1, 1, 2)).astype(np.int32)
    cv2.polylines(image, [polyline], isClosed=False, color=(0, 255, 255), thickness=4, lineType=cv2.LINE_AA)
    cv2.polylines(image, [polyline], isClosed=False, color=(0, 0, 255), thickness=2, lineType=cv2.LINE_AA)

    mid_point = polyline[len(polyline) // 2, 0]
    cv2.putText(
        image,
        f"Axis (d={distance_mm:.1f}mm)",
        (int(mid_point[0]) + 8, int(mid_point[1])),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 0, 255),
        2,
    )


def calibrate_walls_from_empty_frame(
    empty_frame: np.ndarray,
    square_size_mm: float,
    auto_fit_orthogonal_focal: bool,
    platform_axis_distance_mm: float,
) -> WallCalibrationData:
    """Находит обе шахматные доски на пустом снимке, вычисляет плоскости и ось вращения."""
    frame_height, frame_width = empty_frame.shape[:2]
    empty_gray = cv2.cvtColor(empty_frame, cv2.COLOR_BGR2GRAY)
    mid_x = frame_width // 2

    board_left = find_board_corners(empty_gray, (0, mid_x), square_size_mm)
    board_right = find_board_corners(empty_gray, (mid_x, frame_width), square_size_mm)
    if board_left is None or board_right is None:
        raise RuntimeError("Не удалось обнаружить обе шахматные доски на пустом снимке.")

    corners_left, object_points_left, size_left = board_left
    corners_right, object_points_right, size_right = board_right
    print(f"Найдены шахматные доски: левая {size_left}, правая {size_right}.")

    if auto_fit_orthogonal_focal:
        focal_length = estimate_focal_from_orthogonal_walls(
            corners_left,
            object_points_left,
            corners_right,
            object_points_right,
            frame_width,
            frame_height,
        )
    else:
        focal_length = float(frame_width)

    camera_matrix, dist_coeffs = build_camera_matrix(frame_width, frame_height, focal_length)
    wall_left_solution = solve_wall_plane(corners_left, object_points_left, camera_matrix, dist_coeffs)
    wall_right_solution = solve_wall_plane(corners_right, object_points_right, camera_matrix, dist_coeffs)

    if wall_left_solution is None or wall_right_solution is None:
        raise RuntimeError("solvePnP не смог вычислить уравнения плоскостей стенок.")

    normal_left, d_left, rvec_left, tvec_left = wall_left_solution
    normal_right, d_right, rvec_right, tvec_right = wall_right_solution

    plane_left = (normal_left, d_left)
    plane_right = (normal_right, d_right)

    wall_angle_deg = float(
        np.degrees(np.arccos(np.clip(float(np.dot(normal_left, normal_right)), -1.0, 1.0)))
    )
    print(f"Фокусное расстояние: {focal_length:.1f} px | Угол между стенками: {wall_angle_deg:.2f}°")
    print(f"Левая стенка:  {normal_left[0]:.3f}X + {normal_left[1]:.3f}Y + {normal_left[2]:.3f}Z + {d_left:.1f} = 0")
    print(f"Правая стенка: {normal_right[0]:.3f}X + {normal_right[1]:.3f}Y + {normal_right[2]:.3f}Z + {d_right:.1f} = 0")

    reference_point = 0.5 * (
        tvec_left.ravel().astype(np.float64) + tvec_right.ravel().astype(np.float64)
    )
    axis_point, axis_direction = build_rotation_axis_from_walls(
        plane_left, plane_right, platform_axis_distance_mm, reference_point
    )
    print(f"Ось вращения: точка {np.round(axis_point, 1)} мм, вектор {np.round(axis_direction, 4)}")

    preview = empty_frame.copy()
    draw_board_axes(preview, corners_left, rvec_left, tvec_left, camera_matrix, dist_coeffs, square_size_mm)
    draw_board_axes(preview, corners_right, rvec_right, tvec_right, camera_matrix, dist_coeffs, square_size_mm)
    draw_rotation_axis_on_image(
        preview, axis_point, axis_direction, camera_matrix, dist_coeffs, platform_axis_distance_mm
    )

    return WallCalibrationData(
        camera_matrix=camera_matrix,
        dist_coeffs=dist_coeffs,
        plane_left=plane_left,
        plane_right=plane_right,
        axis_point=axis_point,
        axis_direction=axis_direction,
        frame_width=frame_width,
        frame_height=frame_height,
        calibration_preview=preview,
    )
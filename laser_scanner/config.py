from dataclasses import dataclass
from typing import Optional
import numpy as np


@dataclass
class ScannerConfig:
    # Камера и директории
    camera_index: int = 0
    use_dshow_backend: bool = True
    cache_dir: str = "cache"
    recordings_dir: str = "../output"
    recording_fps: float = 30.0

    # Связь с Arduino и параметры цикла сканирования
    serial_port: str = "COM3"
    serial_baudrate: int = 9600
    serial_handshake_timeout_sec: float = 8.0
    laser_sweep_timeout_sec: float = 25.0
    platform_rotate_timeout_sec: float = 10.0
    num_scans: int = 7

    # Геометрия досок и оси вращения
    square_size_mm: float = 25.0
    auto_fit_orthogonal_focal: bool = True
    platform_axis_distance_mm: float = 87
    rotation_angle_step_deg: float = 70
    rotation_sign: int = 1                    

    # Статический фон видео (подавление красного клея и неподвижного шума)
    background_sample_frames: int = 25
    background_percentile: int = 20

    # Пороги детектирования лазера
    wall_laser_thresh: float = 35.0
    wall_delta_red_min: float = 20.0
    object_laser_thresh: float = 35.0
    object_delta_red_min: float = 20.0
    peak_half_window_px: int = 8
    object_mask_margin_px: int = 14

    # Пороги 2D-прямых на досках (RANSAC)
    ransac_2d_iterations: int = 120
    ransac_2d_thresh_px: float = 2.5
    min_wall_inliers: int = 25
    min_wall_inlier_ratio: float = 0.55

    # Пороги качества 3D-плоскости лазера
    max_wall_rmse_mm: float = 1.8
    max_wall_parallel_cos: float = 0.85

    # Отсечение точек фона/клея внутри зоны объекта
    min_2d_wall_dist_px: float = 8.0
    plane_clearance_mm: float = 8.0
    max_wall_dist_mm: float = 400.0
    min_object_points_per_frame: int = 5

    # Постобработка и отображение
    remove_outliers: bool = True
    outlier_neighbors: int = 20
    outlier_std_ratio: float = 2.0
    show_scan_preview: bool = True
    show_3d_result: bool = True


@dataclass
class ScanResult:
    points_3d: np.ndarray
    colors_rgb: np.ndarray
    axis_point: np.ndarray
    axis_direction: np.ndarray
    output_ply_path: Optional[str] = None
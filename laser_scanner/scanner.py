import os
from typing import Optional, Sequence
import cv2
import numpy as np

from calibration import (
    calibrate_walls_from_empty_frame,
    capture_empty_frame_from_camera,
    draw_rotation_axis_on_image,
)
from config import ScannerConfig, ScanResult
from masks import get_or_create_object_mask, get_or_create_wall_masks
from processing import process_single_video, rotate_points_around_axis
from visualization import (
    remove_statistical_outliers,
    save_point_cloud_ply,
    visualize_3d_point_cloud,
)


class LaserScanner:
    """
    Утилита 3D-сканирования:
      - при инициализации делает снимок пустого угла с камеры, калибрует плоскости
        досок и ось вращения, затем запрашивает (или загружает) границы досок;
      - при вызове __call__(video_paths, ...) принимает список видео с постоянным
        углом поворота платформы, запрашивает (или загружает) область объекта на
        первом кадре первого видео, объединяет сканы, показывает 3D-результат и возвращает ScanResult.
    """

    def __init__(
        self,
        config: Optional[ScannerConfig] = None,
        empty_image_path: Optional[str] = None,
    ) -> None:
        if config is None:
            self.config = ScannerConfig()
        else:
            self.config = config

        os.makedirs(self.config.cache_dir, exist_ok=True)
        self.wall_masks_cache_path = os.path.join(self.config.cache_dir, "scan_masks.npz")
        self.object_mask_cache_path = os.path.join(self.config.cache_dir, "object_mask.npz")
        self.empty_snapshot_path = os.path.join(self.config.cache_dir, "empty.jpg")

        # 1. Получаем снимок пустых досок (по умолчанию напрямую с камеры)
        if empty_image_path is not None:
            empty_frame = cv2.imread(empty_image_path)
            if empty_frame is None:
                raise RuntimeError(f"Не удалось открыть изображение '{empty_image_path}'.")
        else:
            empty_frame = capture_empty_frame_from_camera(
                camera_index=self.config.camera_index,
                use_dshow=self.config.use_dshow_backend,
            )
            cv2.imwrite(self.empty_snapshot_path, empty_frame)
            print(f"Снимок пустых досок сохранён в '{self.empty_snapshot_path}'.")

        # 2. Калибровка плоскостей стенок и оси вращения
        self.calibration = calibrate_walls_from_empty_frame(
            empty_frame=empty_frame,
            square_size_mm=self.config.square_size_mm,
            auto_fit_orthogonal_focal=self.config.auto_fit_orthogonal_focal,
            platform_axis_distance_mm=self.config.platform_axis_distance_mm,
        )

        # 3. Запрос границ левой и правой досок (или использование сохранённых)
        self.wall_mask_left, self.wall_mask_right = get_or_create_wall_masks(
            empty_preview=self.calibration.calibration_preview,
            wall_masks_cache_path=self.wall_masks_cache_path,
        )

    def _read_first_frame(self, video_path: str) -> np.ndarray:
        capture = cv2.VideoCapture(video_path)
        if not capture.isOpened():
            raise RuntimeError(f"Не удалось открыть видео '{video_path}'.")
        is_ok, first_frame = capture.read()
        capture.release()

        if not is_ok:
            raise RuntimeError(f"Видео '{video_path}' не содержит кадров.")

        target_size = (self.calibration.frame_width, self.calibration.frame_height)
        if first_frame.shape[:2] != (self.calibration.frame_height, self.calibration.frame_width):
            first_frame = cv2.resize(first_frame, target_size)

        return first_frame

    def __call__(
        self,
        video_paths: Sequence[str],
        output_ply_path: Optional[str] = "merged_object.ply",
        show_result: Optional[bool] = None,
    ) -> ScanResult:
        existing_videos = []
        for path in video_paths:
            if os.path.exists(path):
                existing_videos.append(path)
            else:
                print(f"Предупреждение: файл '{path}' не найден и будет пропущен.")

        if len(existing_videos) == 0:
            raise RuntimeError("Список доступных видеофайлов пуст.")

        # 1. На первом кадре первого видео просим выделить область объекта (или взять сохранённую)
        first_frame_preview = self._read_first_frame(existing_videos[0])
        draw_rotation_axis_on_image(
            first_frame_preview,
            self.calibration.axis_point,
            self.calibration.axis_direction,
            self.calibration.camera_matrix,
            self.calibration.dist_coeffs,
            self.config.platform_axis_distance_mm,
        )

        object_mask = get_or_create_object_mask(
            first_video_frame=first_frame_preview,
            wall_mask_left=self.wall_mask_left,
            wall_mask_right=self.wall_mask_right,
            object_mask_cache_path=self.object_mask_cache_path,
        )

        # Вычитаем расширенную область объекта из масок стенок
        dilate_kernel = np.ones(
            (self.config.object_mask_margin_px, self.config.object_mask_margin_px),
            dtype=np.uint8,
        )
        safe_object_mask = cv2.dilate(object_mask, dilate_kernel)
        wall_left_clean_mask = cv2.bitwise_and(self.wall_mask_left, cv2.bitwise_not(safe_object_mask))
        wall_right_clean_mask = cv2.bitwise_and(self.wall_mask_right, cv2.bitwise_not(safe_object_mask))

        if self.config.show_scan_preview:
            cv2.namedWindow("Scanning Progress", cv2.WINDOW_NORMAL)
            cv2.resizeWindow("Scanning Progress", 1280, 760)

        # 2. Последовательное сканирование с постоянным шагом угла и совмещение облаков
        merged_points_list = []
        merged_colors_list = []
        angle_step_deg = float(self.config.rotation_angle_step_deg)

        for video_index, video_path in enumerate(existing_videos):
            current_angle_deg = float(video_index) * angle_step_deg

            scan_points, scan_colors, stop_all = process_single_video(
                video_path=video_path,
                angle_deg=current_angle_deg,
                calibration=self.calibration,
                wall_left_clean_mask=wall_left_clean_mask,
                wall_right_clean_mask=wall_right_clean_mask,
                object_mask=object_mask,
                config=self.config,
            )

            if len(scan_points) > 0:
                aligned_points = rotate_points_around_axis(
                    points_3d=scan_points,
                    axis_point=self.calibration.axis_point,
                    axis_direction=self.calibration.axis_direction,
                    angle_deg=float(self.config.rotation_sign) * (-current_angle_deg),
                )
                merged_points_list.append(aligned_points)
                merged_colors_list.append(scan_colors)

            if stop_all:
                break

        cv2.destroyAllWindows()

        if len(merged_points_list) == 0:
            empty_pts = np.empty((0, 3), dtype=np.float64)
            empty_cols = np.empty((0, 3), dtype=np.uint8)
            return ScanResult(
                points_3d=empty_pts,
                colors_rgb=empty_cols,
                axis_point=self.calibration.axis_point,
                axis_direction=self.calibration.axis_direction,
                output_ply_path=None,
            )

        final_points = np.vstack(merged_points_list)
        final_colors = np.vstack(merged_colors_list)

        if self.config.remove_outliers:
            final_points, final_colors = remove_statistical_outliers(
                final_points,
                final_colors,
                nb_neighbors=self.config.outlier_neighbors,
                std_ratio=self.config.outlier_std_ratio,
            )

        saved_path = None
        if output_ply_path is not None:
            save_point_cloud_ply(output_ply_path, final_points, final_colors)
            saved_path = output_ply_path

        should_show = self.config.show_3d_result
        if show_result is not None:
            should_show = show_result

        if should_show:
            visualize_3d_point_cloud(
                final_points,
                final_colors,
                self.calibration.axis_point,
                self.calibration.axis_direction,
            )

        return ScanResult(
            points_3d=final_points,
            colors_rgb=final_colors,
            axis_point=self.calibration.axis_point,
            axis_direction=self.calibration.axis_direction,
            output_ply_path=saved_path,
        )
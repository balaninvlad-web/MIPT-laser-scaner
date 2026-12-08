import os
from typing import Tuple
import cv2
import numpy as np


def draw_single_polygon_mask(
    base_image: np.ndarray,
    title: str,
    instruction: str,
    color_bgr: Tuple[int, int, int],
) -> np.ndarray:
    """Интерактивное выделение замкнутого полигона мышью."""
    points = []
    window_name = "Mask Setup"

    def mouse_callback(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            points.append((x, y))
        elif event == cv2.EVENT_RBUTTONDOWN and len(points) > 0:
            points.pop()

    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 1280, 760)
    cv2.setMouseCallback(window_name, mouse_callback)

    while True:
        canvas = base_image.copy()

        if len(points) >= 3:
            overlay = canvas.copy()
            polygon_array = np.array(points, dtype=np.int32)
            cv2.fillPoly(overlay, [polygon_array], color_bgr)
            cv2.addWeighted(overlay, 0.25, canvas, 0.75, 0.0, canvas)
            cv2.polylines(canvas, [polygon_array], isClosed=True, color=color_bgr, thickness=2)
        elif len(points) == 2:
            cv2.line(canvas, points[0], points[1], color_bgr, 2)

        for point in points:
            cv2.circle(canvas, point, 5, color_bgr, -1)
            cv2.circle(canvas, point, 6, (255, 255, 255), 1)

        frame_width = canvas.shape[1]
        # cv2.rectangle(canvas, (10, 10), (frame_width - 10, 85), (20, 20, 20), -1)
        cv2.putText(canvas, title, (20, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.75, color_bgr, 2)
        cv2.putText(
            canvas,
            f"{instruction} | LMB: point | RMB/Z: undo | ENTER/SPACE: confirm | C: clear",
            (20, 68),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (230, 230, 230),
            1,
        )

        cv2.imshow(window_name, canvas)
        key = cv2.waitKey(20) & 0xFF

        if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
            raise RuntimeError("Окно выделения маски закрыто пользователем.")

        if key in (13, 32):
            if len(points) >= 3:
                break
        elif key in (ord("z"), ord("Z")):
            if len(points) > 0:
                points.pop()
        elif key in (ord("c"), ord("C")):
            points.clear()
        elif key in (ord("q"), ord("Q"), 27):
            cv2.destroyWindow(window_name)
            raise RuntimeError("Выбор маски отменён пользователем.")

    cv2.destroyWindow(window_name)

    mask = np.zeros(base_image.shape[:2], dtype=np.uint8)
    cv2.fillPoly(mask, [np.array(points, dtype=np.int32)], 255)
    return mask


def draw_wall_contours(
    image: np.ndarray, wall_mask_left: np.ndarray, wall_mask_right: np.ndarray
) -> np.ndarray:
    visual = image.copy()
    contours_left, _ = cv2.findContours(wall_mask_left, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours_right, _ = cv2.findContours(wall_mask_right, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(visual, contours_left, -1, (255, 255, 0), 2)
    cv2.drawContours(visual, contours_right, -1, (255, 0, 255), 2)
    return visual


def get_or_create_wall_masks(
    empty_preview: np.ndarray, wall_masks_cache_path: str
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Предлагает использовать сохранённые границы досок (ENTER/SPACE)
    или выделить их заново на снимке с камеры (R).
    """
    frame_height, frame_width = empty_preview.shape[:2]

    if os.path.exists(wall_masks_cache_path):
        cached = np.load(wall_masks_cache_path)
        if "mask_left" in cached and "mask_right" in cached:
            saved_left = cached["mask_left"]
            saved_right = cached["mask_right"]
            if saved_left.shape == (frame_height, frame_width) and saved_right.shape == (
                frame_height,
                frame_width,
            ):
                preview = draw_wall_contours(empty_preview, saved_left, saved_right)
                # cv2.rectangle(preview, (10, 10), (frame_width - 10, 62), (20, 20, 20), -1)
                cv2.putText(
                    preview,
                    "Saved board masks found | ENTER/SPACE: use saved | R: redraw boards",
                    (20, frame_height - 44),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.68,
                    (0, 0, 255),
                    2,
                )

                window_name = "Confirm Board Masks"
                cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
                cv2.resizeWindow(window_name, 1280, 760)

                use_saved = False
                while True:
                    cv2.imshow(window_name, preview)
                    key = cv2.waitKey(20) & 0xFF
                    if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                        raise RuntimeError("Окно подтверждения масок досок закрыто пользователем.")
                    if key in (13, 32):
                        use_saved = True
                        break
                    if key in (ord("r"), ord("R")):
                        use_saved = False
                        break
                    if key in (ord("q"), ord("Q"), 27):
                        cv2.destroyWindow(window_name)
                        raise RuntimeError("Инициализация отменена пользователем.")

                cv2.destroyWindow(window_name)
                if use_saved:
                    return saved_left, saved_right

    mask_left = draw_single_polygon_mask(
        empty_preview,
        "STEP 1/2: LEFT BOARD BOUNDARY",
        "Stay strictly inside the left chessboard sheet",
        (255, 255, 0),
    )

    step2_background = empty_preview.copy()
    contours_left, _ = cv2.findContours(mask_left, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(step2_background, contours_left, -1, (255, 255, 0), 2)

    mask_right = draw_single_polygon_mask(
        step2_background,
        "STEP 2/2: RIGHT BOARD BOUNDARY",
        "Stay strictly inside the right chessboard sheet",
        (255, 0, 255),
    )

    cache_dir = os.path.dirname(wall_masks_cache_path)
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
    np.savez(wall_masks_cache_path, mask_left=mask_left, mask_right=mask_right)
    print(f"Границы досок сохранены в '{wall_masks_cache_path}'.")
    return mask_left, mask_right


def get_or_create_object_mask(
    first_video_frame: np.ndarray,
    wall_mask_left: np.ndarray,
    wall_mask_right: np.ndarray,
    object_mask_cache_path: str,
) -> np.ndarray:
    """
    Показывает первый кадр первого видео и позволяет использовать сохранённую
    область объекта (ENTER/SPACE) или выделить её заново (R).
    """
    frame_height, frame_width = first_video_frame.shape[:2]
    frame_with_walls = draw_wall_contours(first_video_frame, wall_mask_left, wall_mask_right)

    if os.path.exists(object_mask_cache_path):
        cached = np.load(object_mask_cache_path)
        if "mask_object" in cached:
            saved_object = cached["mask_object"]
            if saved_object.shape == (frame_height, frame_width):
                preview = frame_with_walls.copy()
                contours_obj, _ = cv2.findContours(
                    saved_object, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                )
                cv2.drawContours(preview, contours_obj, -1, (0, 255, 0), 2)

                # cv2.rectangle(preview, (10, 10), (frame_width - 10, 62), (20, 20, 20), -1)
                cv2.putText(
                    preview,
                    "Saved object mask found | ENTER/SPACE: use saved | R: redraw object area",
                    (20, frame_height - 44),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.68,
                    (0, 0, 255),
                    2,
                )

                window_name = "Confirm Object Mask (First Video Frame)"
                cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
                cv2.resizeWindow(window_name, 1280, 760)

                use_saved = False
                while True:
                    cv2.imshow(window_name, preview)
                    key = cv2.waitKey(20) & 0xFF
                    if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                        raise RuntimeError("Окно подтверждения маски объекта закрыто пользователем.")
                    if key in (13, 32):
                        use_saved = True
                        break
                    if key in (ord("r"), ord("R")):
                        use_saved = False
                        break
                    if key in (ord("q"), ord("Q"), 27):
                        cv2.destroyWindow(window_name)
                        raise RuntimeError("Сканирование отменено пользователем.")

                cv2.destroyWindow(window_name)
                if use_saved:
                    return saved_object

    mask_object = draw_single_polygon_mask(
        frame_with_walls,
        "OBJECT SCANNING AREA (FIRST FRAME)",
        "Outline the region where the scanned object is located",
        (0, 255, 0),
    )

    cache_dir = os.path.dirname(object_mask_cache_path)
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
    np.savez(object_mask_cache_path, mask_object=mask_object)
    print(f"Область объекта сохранена в '{object_mask_cache_path}'.")
    return mask_object
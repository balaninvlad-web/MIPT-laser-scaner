import os
from typing import List
import cv2
import numpy as np

from arduino_controller import ArduinoController
from config import ScannerConfig


def _open_camera(camera_index: int, use_dshow: bool) -> cv2.VideoCapture:
    if use_dshow:
        capture = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
    else:
        capture = cv2.VideoCapture(camera_index)

    if not capture.isOpened():
        capture = cv2.VideoCapture(camera_index)
    if not capture.isOpened():
        raise RuntimeError(f"Не удалось открыть камеру с индексом {camera_index}.")
    return capture


def _wait_for_object_placement(capture: cv2.VideoCapture, window_name: str) -> None:
    """Показывает превью с камеры и ждёт, пока пользователь поставит предмет и нажмёт SPACE/ENTER."""
    print("Поставьте предмет на платформу и нажмите SPACE или ENTER в окне камеры для старта.")
    print("Клавиша 'C' открывает системные настройки камеры, 'Q'/'ESC' отменяет съёмку.")

    while True:
        is_ok, frame = capture.read()
        if not is_ok:
            raise RuntimeError("Потерян видеопоток с камеры во время ожидания предмета.")
        frame = cv2.flip(frame, 0)

        preview = frame.copy()
        frame_height, frame_width = preview.shape[:2]
        # cv2.rectangle(preview, (10, 10), (frame_width - 10, 72), (20, 20, 20), -1)
        cv2.putText(
            preview,
            "Place object on platform | SPACE / ENTER: start scan cycle",
            (20, frame_height - 38),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.68,
            (0, 255, 0),
            2,
        )
        cv2.putText(
            preview,
            "C: camera settings | Q / ESC: cancel",
            (20, frame_height - 62),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (220, 220, 220),
            1,
        )
        cv2.imshow(window_name, preview)

        key = cv2.waitKey(20) & 0xFF
        if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
            raise RuntimeError("Окно предпросмотра закрыто пользователем.")
        if key in (13, 32):
            return
        if key in (ord("c"), ord("C")):
            capture.set(cv2.CAP_PROP_SETTINGS, 1)
        if key in (ord("q"), ord("Q"), 27):
            raise RuntimeError("Запуск сканирования отменён пользователем.")


def record_scan_sequence(
    config: ScannerConfig,
    arduino: ArduinoController,
) -> List[str]:
    """
    Выполняет автоматический цикл съёмки:
      1. Ждёт установки объекта пользователем.
      2. Для каждого шага: начинает запись -> команда SWEEP_LASER -> запись до SWEEP_DONE
         -> сохранение видео -> команда ROTATE_PLATFORM -> ожидание ROTATE_DONE.
    Возвращает список путей к сохранённым видеофайлам.
    """
    os.makedirs(config.recordings_dir, exist_ok=True)
    capture = _open_camera(config.camera_index, config.use_dshow_backend)

    window_name = "Automated 3D Capture"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 1280, 760)

    recorded_video_paths: List[str] = []

    try:
        is_ok, warmup_frame = capture.read()
        if not is_ok:
            raise RuntimeError("Не удалось получить тестовый кадр с камеры.")
        frame_height, frame_width = warmup_frame.shape[:2]

        _wait_for_object_placement(capture, window_name)

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")

        for scan_index in range(config.num_scans):
            video_path = os.path.join(config.recordings_dir, f"scan_{scan_index}.mp4")

            # Сбрасываем пару накопившихся кадров перед стартом записи
            for _ in range(3):
                capture.read()

            writer = cv2.VideoWriter(
                video_path,
                fourcc,
                config.recording_fps,
                (frame_width, frame_height),
            )
            if not writer.isOpened():
                raise RuntimeError(f"Не удалось создать видеофайл '{video_path}'.")

            written_frames = [0]

            def record_step_frame() -> bool:
                frame_ok, frame = capture.read()
                if not frame_ok:
                    raise RuntimeError("Ошибка чтения кадра во время записи видео.")
                frame = cv2.flip(frame, 0)
                writer.write(frame)
                written_frames[0] += 1

                display = frame.copy()
                cv2.rectangle(display, (0, 0), (frame_width, 48), (15, 15, 15), -1)
                cv2.circle(display, (24, 24), 9, (0, 0, 255), -1)
                status_text = (
                    f"RECORDING {scan_index + 1}/{config.num_scans} | "
                    f"Laser sweeping... | Frames: {written_frames[0]} (ESC: abort)"
                )
                cv2.putText(
                    display, status_text, (44, frame_height - 32), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2
                )
                cv2.imshow(window_name, display)

                key = cv2.waitKey(1) & 0xFF
                if key == 27:
                    return False
                return True

            print(f"[{scan_index + 1}/{config.num_scans}] Начинаю запись '{video_path}' и запускаю лазер...")
            try:
                arduino.send_command("SWEEP_LASER")
                arduino.wait_for_message(
                    expected_message="SWEEP_DONE",
                    timeout_sec=config.laser_sweep_timeout_sec,
                    on_idle_callback=record_step_frame,
                )
            finally:
                writer.release()

            recorded_video_paths.append(video_path)
            print(
                f"[{scan_index + 1}/{config.num_scans}] Запись сохранена: "
                f"'{video_path}' ({written_frames[0]} кадров)."
            )

            # После сохранения видео поворачиваем платформу к следующему ракурсу
            if scan_index < config.num_scans - 1:
                print(f"[{scan_index + 1}/{config.num_scans}] Поворачиваю платформу...")

                def rotate_preview_frame() -> bool:
                    frame_ok, frame = capture.read()
                    if not frame_ok:
                        return True
                    frame = cv2.flip(frame, 0)
                    display = frame.copy()
                    cv2.rectangle(display, (0, 0), (frame_width, 48), (15, 15, 15), -1)
                    status_text = (
                        f"ROTATING PLATFORM -> next scan {scan_index + 2}/{config.num_scans} (ESC: abort)"
                    )
                    cv2.putText(
                        display,
                        status_text,
                        (18, frame_height - 32),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.65,
                        (0, 255, 255),
                        2,
                    )
                    cv2.imshow(window_name, display)

                    key = cv2.waitKey(1) & 0xFF
                    if key == 27:
                        return False
                    return True

                arduino.send_command("ROTATE_PLATFORM")
                arduino.wait_for_message(
                    expected_message="ROTATE_DONE",
                    timeout_sec=config.platform_rotate_timeout_sec,
                    on_idle_callback=rotate_preview_frame,
                )

    finally:
        capture.release()
        cv2.destroyWindow(window_name)

    return recorded_video_paths
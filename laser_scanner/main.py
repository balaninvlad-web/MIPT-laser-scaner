from arduino_controller import ArduinoController
from capture_session import record_scan_sequence
from config import ScannerConfig
from scanner import LaserScanner


config = ScannerConfig(
    camera_index=0,
    serial_port="COM3",                 # Укажите актуальный COM-порт вашей Arduino
    serial_baudrate=9600,
    num_scans=8,
    square_size_mm=25.0,
    platform_axis_distance_mm=85,     
    rotation_angle_step_deg=48.3,
    rotation_sign=1,                    
)

# 1. Инициализация сканера: снимок пустого угла с камеры и выделение границ досок
scanner = LaserScanner(config=config, empty_image_path="cache/empty.jpg")

# # 2. Подключение к Arduino, ожидание установки предмета и автоматический цикл записи
with ArduinoController(
    port=config.serial_port,
    baudrate=config.serial_baudrate,
    handshake_timeout_sec=config.serial_handshake_timeout_sec,
) as arduino:
    recorded_video_paths = record_scan_sequence(config=config, arduino=arduino)

# 3. Выделение области объекта на 1-м кадре 1-го видео, совмещение сканов и 3D-визуализация
result = scanner(
    video_paths=recorded_video_paths,
    output_ply_path="../output/merged_object.ply",
)
print(f"Готово. Итоговое 3D-облако содержит {len(result.points_3d)} точек.")
import time
from typing import Callable, Optional
import serial


class ArduinoController:
    """Управляет Arduino по Serial с неблокирующим ожиданием ответов."""

    def __init__(
        self,
        port: str,
        baudrate: int = 9600,
        handshake_timeout_sec: float = 8.0,
    ) -> None:
        self.port = port
        self.baudrate = baudrate
        self.handshake_timeout_sec = handshake_timeout_sec
        self._serial: Optional[serial.Serial] = None
        self._receive_buffer = bytearray()

    def connect(self) -> None:
        self._serial = serial.Serial(
            port=self.port,
            baudrate=self.baudrate,
            timeout=0.0,
            write_timeout=2.0,
        )
        self._receive_buffer.clear()

        # Открытие COM-порта перезагружает Arduino; ждём ARDUINO_READY или ответ на PING
        deadline = time.monotonic() + self.handshake_timeout_sec
        last_ping_time = 0.0

        while time.monotonic() < deadline:
            line = self.poll_line()
            if line == "ARDUINO_READY" or line == "PONG":
                self._serial.reset_input_buffer()
                self._receive_buffer.clear()
                print(f"Arduino подключён на порту {self.port} ({line}).")
                return

            now = time.monotonic()
            if now - last_ping_time >= 0.4:
                self.send_command("PING")
                last_ping_time = now

            time.sleep(0.02)

        self.close()
        raise TimeoutError(
            f"Arduino на порту {self.port} не ответил за {self.handshake_timeout_sec:.1f} с."
        )

    def close(self) -> None:
        if self._serial is not None:
            if self._serial.is_open:
                try:
                    self.send_command("STOP_ALL")
                    time.sleep(0.1)
                except serial.SerialException:
                    pass
                self._serial.close()
            self._serial = None

    def __enter__(self) -> "ArduinoController":
        self.connect()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def send_command(self, command: str) -> None:
        if self._serial is None or not self._serial.is_open:
            raise RuntimeError("Последовательный порт Arduino не открыт.")
        payload = f"{command}\n".encode("ascii")
        self._serial.write(payload)
        self._serial.flush()

    def poll_line(self) -> Optional[str]:
        """Неблокирующее чтение одной завершённой строки из Serial."""
        if self._serial is None or not self._serial.is_open:
            raise RuntimeError("Последовательный порт Arduino не открыт.")

        waiting_bytes = self._serial.in_waiting
        if waiting_bytes > 0:
            chunk = self._serial.read(waiting_bytes)
            self._receive_buffer.extend(chunk)

        newline_index = self._receive_buffer.find(b"\n")
        if newline_index == -1:
            return None

        raw_line = bytes(self._receive_buffer[:newline_index])
        del self._receive_buffer[: newline_index + 1]
        return raw_line.decode("ascii", errors="ignore").strip()

    def wait_for_message(
        self,
        expected_message: str,
        timeout_sec: float,
        on_idle_callback: Optional[Callable[[], bool]] = None,
    ) -> None:
        """
        Ждёт указанный ответ от Arduino.
        Пока ответ не пришёл, на каждой итерации вызывает on_idle_callback()
        (например, для записи кадров видео или обновления окна предпросмотра).
        Если callback возвращает False, ожидание прерывается исключением.
        """
        deadline = time.monotonic() + timeout_sec

        while time.monotonic() < deadline:
            line = self.poll_line()
            while line is not None:
                if line == expected_message:
                    return
                line = self.poll_line()

            if on_idle_callback is not None:
                should_continue = on_idle_callback()
                if not should_continue:
                    raise RuntimeError("Сканирование прервано пользователем.")
            else:
                time.sleep(0.01)

        raise TimeoutError(
            f"Истекло время ожидания ответа '{expected_message}' от Arduino ({timeout_sec:.1f} с)."
        )
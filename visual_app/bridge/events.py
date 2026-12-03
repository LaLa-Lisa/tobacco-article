"""Канал событий между мостом и приложением.

Стандартный вывод процесса моста занят JSONL-событиями для интерфейса,
поэтому вывод библиотек провайдера (Ultralytics, RF-DETR, PyTorch) уводится
в отдельную трубу и разбирается потоком-наблюдателем. Так прогресс обучения
не смешивается с событиями и не забивает канал тысячами строк tqdm.
"""
from __future__ import annotations

import collections
import json
import os
import re
import threading
import time
import traceback

# Строка вида "12/50" встречается и в таблице эпох Ultralytics, и в полосе
# прогресса RF-DETR; знаменатель сверяется с запрошенным числом эпох.
FRACTION = re.compile(r"(?<!\d)(\d{1,5})\s*/\s*(\d{1,5})(?!\d)")


class EventChannel:
    """JSONL в исходный stdout процесса; stdout/stderr библиотек уходят в трубу."""

    def __init__(self) -> None:
        self._original_stdout = os.dup(1)
        read_fd, write_fd = os.pipe()
        os.dup2(write_fd, 1)
        os.dup2(write_fd, 2)
        os.close(write_fd)
        self.read_fd = read_fd
        self._stream = os.fdopen(
            self._original_stdout, "w", encoding="utf-8", buffering=1, newline="\n"
        )
        self._lock = threading.Lock()
        self.started = time.monotonic()

    def emit(self, event: str, **payload) -> None:
        record = {"event": event, **payload}
        with self._lock:
            try:
                self._stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                self._stream.flush()
            except (BrokenPipeError, ValueError):
                # Приложение закрылось раньше задачи: молча прекращаем писать.
                pass

    def close(self) -> None:
        with self._lock:
            try:
                self._stream.flush()
                self._stream.close()
            except (BrokenPipeError, ValueError):
                pass


class LogTap(threading.Thread):
    """Читает уведённый вывод библиотек, хранит хвост и ловит прогресс эпох."""

    def __init__(self, channel: EventChannel, tail_size: int = 240) -> None:
        super().__init__(daemon=True, name="log-tap")
        self.read_fd = channel.read_fd
        self.lines: collections.deque[str] = collections.deque(maxlen=tail_size)
        self.on_line = None

    def run(self) -> None:
        pending = ""
        try:
            while True:
                try:
                    chunk = os.read(self.read_fd, 65536)
                except OSError:
                    return
                if not chunk:
                    return
                pending += chunk.decode("utf-8", "replace")
                parts = re.split(r"[\r\n]", pending)
                pending = parts.pop()
                for line in parts:
                    self._handle(line.rstrip())
                if len(pending) > 65536:
                    self._handle(pending.rstrip())
                    pending = ""
        finally:
            if pending.strip():
                self._handle(pending.rstrip())

    def _handle(self, line: str) -> None:
        if not line:
            return
        self.lines.append(line)
        handler = self.on_line
        if handler is None:
            return
        try:
            handler(line)
        except Exception:
            # Наблюдение не должно ронять саму задачу.
            pass

    def tail(self, count: int = 16) -> list[str]:
        return list(self.lines)[-count:]


class Progress:
    """Монотонный прогресс с ограничением частоты событий."""

    def __init__(self, channel: EventChannel) -> None:
        self.channel = channel
        self.fraction = 0.0
        self.stage = "Starting"
        self.detail = ""
        self.indeterminate = True
        self._last_emit = 0.0

    def update(
        self,
        fraction: float | None = None,
        *,
        stage: str | None = None,
        detail: str | None = None,
        indeterminate: bool | None = None,
        force: bool = False,
    ) -> None:
        if fraction is not None:
            # Прогресс не откатывается назад: поздняя строка лога не должна
            # визуально «раскручивать» полосу обратно.
            self.fraction = max(self.fraction, min(max(fraction, 0.0), 1.0))
        if stage is not None:
            self.stage = stage
        if detail is not None:
            self.detail = detail
        if indeterminate is not None:
            self.indeterminate = indeterminate
        now = time.monotonic()
        if not force and now - self._last_emit < 0.15:
            return
        self._last_emit = now
        self.channel.emit(
            "progress",
            fraction=round(self.fraction, 4),
            stage=self.stage,
            detail=self.detail,
            indeterminate=self.indeterminate,
            elapsed_s=round(now - self.channel.started, 1),
        )


def epoch_parser(progress: Progress, epochs: int, *, start: float = 0.10, span: float = 0.85):
    """Прогресс внутри обучения по строкам "N/epochs" из вывода провайдера."""
    seen = 0

    def handle(line: str) -> None:
        nonlocal seen
        if epochs <= 0:
            return
        for numerator, denominator in FRACTION.findall(line):
            numerator, denominator = int(numerator), int(denominator)
            if denominator != epochs or not 1 <= numerator <= epochs:
                continue
            if numerator <= seen:
                continue
            seen = numerator
            progress.update(
                start + span * numerator / epochs,
                stage="Training",
                detail=f"эпоха {numerator} из {epochs}",
                indeterminate=False,
            )
            return

    return handle


def describe_failure(exc: BaseException, tap: LogTap | None) -> dict:
    return {
        "message": f"{type(exc).__name__}: {exc}",
        "traceback": traceback.format_exc()[-8000:],
        "log": tap.tail(16) if tap is not None else [],
    }

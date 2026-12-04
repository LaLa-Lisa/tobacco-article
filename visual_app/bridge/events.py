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
# tqdm перерисовывает строку через CR и стирает её управляющими кодами.
ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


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
    """Монотонный прогресс с оценкой остатка и ограничением частоты событий.

    Оценка времени строится по приросту доли за скользящее окно: секунды
    остатка = (1 − доля) / скорость. Начальные шаги подготовки (загрузка весов)
    в оценку не входят — порог ``eta_floor`` задаёт задача, когда начинается
    сам прогон. Поэтому короткий старт не даёт «оптимистичных» секунд.
    """

    # Окно оценки: длиннее сглаживает рывки, короче быстрее реагирует на смену
    # темпа (например, на валидацию между эпохами).
    ETA_WINDOW_S = 120.0
    ETA_MIN_SPAN_S = 4.0
    ETA_SAMPLE_LIMIT = 600

    def __init__(self, channel: EventChannel) -> None:
        self.channel = channel
        self.fraction = 0.0
        self.stage = "Starting"
        self.detail = ""
        self.indeterminate = True
        self.eta_s: float | None = None
        # Доля, с которой начинается сам прогон; шаги подготовки её не меняют.
        self.eta_floor = 0.0
        self._samples: collections.deque[tuple[float, float]] = collections.deque(
            maxlen=self.ETA_SAMPLE_LIMIT
        )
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
        self._track(now)
        if not force and now - self._last_emit < 0.15:
            return
        self._last_emit = now
        payload = {
            "fraction": round(self.fraction, 4),
            "stage": self.stage,
            "detail": self.detail,
            "indeterminate": self.indeterminate,
            "elapsed_s": round(now - self.channel.started, 1),
        }
        if self.eta_s is not None:
            payload["eta_s"] = round(self.eta_s, 1)
        self.channel.emit("progress", **payload)

    def _track(self, now: float) -> None:
        self._samples.append((now, self.fraction))
        horizon = now - self.ETA_WINDOW_S
        while len(self._samples) > 1 and self._samples[0][0] < horizon:
            self._samples.popleft()
        self.eta_s = self._estimate_eta()

    def _estimate_eta(self) -> float | None:
        samples = [sample for sample in self._samples if sample[1] >= self.eta_floor]
        if len(samples) < 2:
            return None
        first_t, first_fraction = samples[0]
        last_t, last_fraction = samples[-1]
        span = last_t - first_t
        gained = last_fraction - first_fraction
        if span < self.ETA_MIN_SPAN_S or gained <= 1e-5:
            return None
        if not (0.02 <= last_fraction < 0.999):
            return None
        eta = (1.0 - last_fraction) / (gained / span)
        if not (0.0 < eta < 7 * 24 * 3600):
            return None
        return eta


class TrainingTracker:
    """Комбинированный прогресс обучения: эпохи и проходы по датасету.

    Провайдеры печатают в строке прогресса два счётчика: номер эпохи и номер
    батча. Ultralytics держит их дробями «эпоха/всего» и «батч/всего», RF-DETR
    пишет «Epoch N» в описании и «батч/всего» в полосе. Доля считается как
    (завершённые эпохи + доля текущего прохода) / всего эпох, поэтому полоса
    растёт равномерно внутри эпохи, а не прыгает на её границах.
    """

    EPOCH_IN_DESC = re.compile(r"epoch\s+(\d+)", re.IGNORECASE)

    def __init__(self, progress: Progress, epochs: int, *, start: float = 0.10,
                 span: float = 0.85) -> None:
        if epochs <= 0:
            raise ValueError("epochs must be positive")
        self.progress = progress
        self.epochs = epochs
        self.start = start
        self.span = span
        self.epoch = 0

    def handle(self, line: str) -> None:
        # Валидация и проверка перед стартом идут со своими полосами; их
        # счётчики не описывают проход по обучающей выборке. Признак — только
        # описание полосы в начале строки: слово «val» в метриках рядом
        # (например, val_loss в постфиксе) не делает строку валидацией.
        if self._is_validation(line):
            return
        pairs = [(int(numerator), int(denominator))
                 for numerator, denominator in FRACTION.findall(line)]
        if not pairs:
            return

        epoch_index = None
        match = self.EPOCH_IN_DESC.search(line)
        if match:
            # Lightning (RF-DETR) считает эпохи с нуля в описании полосы.
            epoch = int(match.group(1)) + 1
        else:
            epoch_index = next(
                (index for index, (numerator, denominator) in enumerate(pairs)
                 if denominator == self.epochs and 1 <= numerator <= self.epochs),
                None,
            )
            if epoch_index is None:
                return
            epoch = pairs[epoch_index][0]
        if epoch < self.epoch:
            return

        batch = self._pick_batch(pairs, epoch_index)
        if batch is None:
            # Строка только со счётчиком эпох (таблица Ultralytics перед
            # полосой). Не двигаем ни полосу, ни номер эпохи: настоящий номер
            # есть в каждой строке полосы, а одиночная дробь может оказаться
            # валидацией с тем же размером выборки.
            return

        numerator, denominator = batch
        share = min(numerator / denominator, 1.0)
        completed = (epoch - 1) + share
        self.epoch = epoch
        self.progress.update(
            self.start + self.span * completed / self.epochs,
            stage="Training",
            detail=f"эпоха {epoch} из {self.epochs} · батч {numerator}/{denominator}",
            indeterminate=False,
        )

    @staticmethod
    def _is_validation(line: str) -> bool:
        clean = ANSI.sub("", line).strip().lower()
        # Ultralytics подписывает валидацию не словом val, а шапкой таблицы
        # («Class Images Instances …»), поэтому её начало тоже считается
        # признаком чужой полосы.
        return clean.startswith(("val", "valid", "sanity", "test", "class"))

    def _pick_batch(
        self, pairs: list[tuple[int, int]], epoch_index: int | None
    ) -> tuple[int, int] | None:
        """Батчевый счётчик строки: дробь после номера эпохи или последняя."""
        if epoch_index is None:
            # В описании «Epoch N» номера эпохи дробью нет — батч последний.
            return pairs[-1] if pairs else None
        after = pairs[epoch_index + 1:]
        if after:
            return after[-1]
        others = [pair for index, pair in enumerate(pairs) if index != epoch_index]
        return others[-1] if others else None


def training_parser(progress: Progress, epochs: int, *, start: float = 0.10, span: float = 0.85):
    """Обработчик строк провайдера для комбинированного прогресса обучения."""
    tracker = TrainingTracker(progress, epochs, start=start, span=span)
    return tracker.handle


def describe_failure(exc: BaseException, tap: LogTap | None) -> dict:
    return {
        "message": f"{type(exc).__name__}: {exc}",
        "traceback": traceback.format_exc()[-8000:],
        "log": tap.tail(16) if tap is not None else [],
    }

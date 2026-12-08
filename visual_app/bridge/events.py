"""Канал событий между мостом и приложением.

Стандартный вывод процесса моста занят JSONL-событиями для интерфейса,
поэтому вывод библиотек провайдера (Ultralytics, RF-DETR, PyTorch) уводится
в отдельную трубу и разбирается потоком-наблюдателем. Так прогресс обучения
не смешивается с событиями и не забивает канал тысячами строк tqdm.

Тот же поток-наблюдатель пишет захваченный вывод в файл журнала задачи
(`FileLog`). Файл открывает сам мост, а не интерфейс: строки доходят до диска
даже тогда, когда интерпретатор падает до отправки события об ошибке.
"""
from __future__ import annotations

import collections
import json
import os
import re
import threading
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

# Строка вида "12/50" встречается и в таблице эпох Ultralytics, и в полосе
# прогресса RF-DETR; знаменатель сверяется с запрошенным числом эпох.
FRACTION = re.compile(r"(?<!\d)(\d{1,5})\s*/\s*(\d{1,5})(?!\d)")
# tqdm перерисовывает строку через CR и стирает её управляющими кодами.
ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
# Журналы задач: рядом с `settings.json` приложения, как и `fps_results.json`.
LOG_DIR = Path(__file__).resolve().parent.parent / "logs" / "jobs"
# Предел одного файла: длинное обучение не должно забить диск хвостом tqdm.
LOG_LIMIT = 16 * 1024 * 1024


def utc_stamp() -> str:
    """Время в UTC с миллисекундами: строки моста и приложения сравнимы."""
    now = datetime.now(timezone.utc)
    return now.strftime("%Y-%m-%dT%H:%M:%S.") + f"{now.microsecond // 1000:03d}Z"


def file_stamp() -> str:
    """`20261208-130541` для имён файлов: тот же вид, что у журналов Rust."""
    return utc_stamp().replace("-", "").replace(":", "").replace("T", "-")[:15]


def _slug(raw: str) -> str:
    """Идентификатор модели в имени файла: только безопасные символы."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", raw)
    return cleaned or "model"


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
        # Необязательный приёмник всех строк — журнал задачи на диске.
        self.sink = None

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
        sink = self.sink
        if sink is not None:
            try:
                sink(line)
            except Exception:
                # Запись журнала не должна ронять саму задачу.
                pass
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


def job_log_path(payload: dict) -> Path:
    """Куда писать «сырой» лог: путь из запроса или `logs/jobs` рядом с мостом.

    Приложение передаёт путь в поле `log`, чтобы имя файла совпадало с журналом
    задачи Rust (`<время>-<действие>-<модель>.bridge.log`). При отдельном
    запуске моста путь выводится из самого запроса.
    """
    raw = payload.get("log")
    if raw:
        return Path(str(raw))
    action = str(payload.get("action") or "job")
    model = str(payload.get("model_id") or "model")
    stem = f"{file_stamp()}-{_slug(action)}-{_slug(model)}"
    return LOG_DIR / f"{stem}.bridge.log"


class FileLog:
    """Журнал задачи, который пишет сам мост.

    Интерфейс ведёт свой журнал событий и получает трейсбек в событии `error`.
    Но весь вывод библиотек остаётся в трубе процесса моста, поэтому здесь он
    сразу попадает на диск: при падении интерпретатора (Metal, OOM, segfault)
    последние строки уже записаны.
    """

    def __init__(self, path: Path, limit: int = LOG_LIMIT) -> None:
        self.path = path
        self.limit = limit
        self._lock = threading.Lock()
        self._written = 0
        self._file = None
        path.parent.mkdir(parents=True, exist_ok=True)
        self._file = path.open("a", encoding="utf-8", errors="replace", buffering=1)

    @classmethod
    def open(cls, path: Path, limit: int = LOG_LIMIT) -> "FileLog | None":
        """Открывает журнал; недоступный каталог не должен ломать задачу."""
        try:
            return cls(path, limit)
        except OSError:
            return None

    def _write(self, text: str) -> None:
        if self._file is None:
            return
        with self._lock:
            if self._written >= self.limit:
                return
            data = text if text.endswith("\n") else text + "\n"
            try:
                self._file.write(data)
                # Строки tqdm приходят часто, но сброс на диск после каждой —
                # это как раз то, что делает хвост полезным при падении.
                self._file.flush()
            except (OSError, ValueError):
                self._file = None
                return
            self._written += len(data.encode("utf-8", "replace"))
            if self._written >= self.limit:
                try:
                    self._file.write(f"{utc_stamp()} WARN  журнал обрезан: предел {self.limit} байт\n")
                    self._file.flush()
                except (OSError, ValueError):
                    self._file = None

    def write(self, level: str, message: str) -> None:
        """Строка с уровнем: сообщения моста и итог задачи."""
        self._write(f"{utc_stamp()} {level:<5} {message}")

    def library(self, line: str) -> None:
        """Строка вывода библиотек: без собственной метки уровня."""
        clean = ANSI.sub("", line).rstrip()
        if clean:
            self._write(f"{utc_stamp()} {clean}")

    def note(self, message: str) -> None:
        """Сообщение о стадии прогресса."""
        self.write("INFO", message)

    def block(self, header: str, body: str) -> None:
        """Многострочный блок: трейсбек, запрос или результат."""
        self.write("INFO", f"{header}:")
        for line in body.rstrip().splitlines():
            self._write(f"{utc_stamp()}     | {line}")

    def close(self) -> None:
        with self._lock:
            if self._file is not None:
                try:
                    self._file.close()
                except (OSError, ValueError):
                    pass
                self._file = None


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

    def __init__(self, channel: EventChannel, on_step=None) -> None:
        self.channel = channel
        self.fraction = 0.0
        self.stage = "Starting"
        self.detail = ""
        self.indeterminate = True
        self.eta_s: float | None = None
        # Доля, с которой начинается сам прогон; шаги подготовки её не меняют.
        self.eta_floor = 0.0
        # Необязательный приёмник сообщений о стадиях — журнал задачи на диске.
        self.on_step = on_step
        self._logged = ("", "")
        self._logged_at = 0.0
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
        self._log_step(now)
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

    def _log_step(self, now: float) -> None:
        """Пишет в журнал смену стадии и редкие уточнения описания.

        Полоса прогресса обновляется несколько раз в секунду; в файл попадает
        только то, по чему восстанавливается ход задачи.
        """
        sink = self.on_step
        if sink is None:
            return
        stage_changed = self.stage != self._logged[0]
        unchanged = (self.stage, self.detail) == self._logged
        if not stage_changed and (unchanged or now - self._logged_at < 2.0):
            return
        self._logged = (self.stage, self.detail)
        self._logged_at = now
        try:
            sink(f"{self.stage} · {self.detail}")
        except Exception:
            # Наблюдение не должно ронять саму задачу.
            pass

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


def describe_failure(exc: BaseException, tap: LogTap | None, log_path=None) -> dict:
    """Диагностика для интерфейса и журнала задачи.

    `traceback` и `log` приложение сохраняет только в файл: в карточке ошибки
    остаётся `message`, а полный разбор — в `logs/jobs`.
    """
    return {
        "message": f"{type(exc).__name__}: {exc}",
        "traceback": traceback.format_exc()[-8000:],
        "log": tap.tail(16) if tap is not None else [],
        "log_path": str(log_path) if log_path is not None else "",
    }

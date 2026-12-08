"""Проверки журнала задачи на стороне моста: файл, приёмник строк, отчёт.

Файл журнала пишет сам мост, поэтому здесь проверяется именно он: формат
строк, обрезка по размеру, устойчивость к недоступному каталогу и то, что
сломанный приёмник не мешает прогрессу задачи.
"""
from __future__ import annotations

import collections
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path

BRIDGE = Path(__file__).resolve().parents[1] / "bridge"
if str(BRIDGE) not in sys.path:
    sys.path.insert(0, str(BRIDGE))

import events


class StubChannel:
    started = time.monotonic()

    def __init__(self) -> None:
        self.events = []

    def emit(self, event: str, **payload) -> None:
        self.events.append((event, payload))


class FileLogTests(unittest.TestCase):
    def setUp(self) -> None:
        self._dir = tempfile.TemporaryDirectory()
        self.addCleanup(self._dir.cleanup)
        self.dir = Path(self._dir.name)

    def test_lines_carry_utc_timestamps_and_levels(self) -> None:
        path = self.dir / "job.bridge.log"
        log = events.FileLog(path)
        log.write("INFO", "старт fps:yolov8n")
        log.library("\x1b[K  50% ━━━ 2/4 1.2it/s")
        log.close()

        lines = path.read_text(encoding="utf-8").splitlines()
        self.assertTrue(lines[0].startswith("20"), lines[0])
        self.assertTrue(lines[0].endswith("Z INFO  старт fps:yolov8n"), lines[0])
        # Управляющие коды tqdm не должны попадать в файл.
        self.assertNotIn("\x1b", "\n".join(lines))
        self.assertTrue(lines[1].endswith("  50% ━━━ 2/4 1.2it/s"), lines[1])

    def test_append_keeps_the_previous_run(self) -> None:
        path = self.dir / "job.bridge.log"
        first = events.FileLog(path)
        first.write("INFO", "первый запуск")
        first.close()
        second = events.FileLog(path)
        second.write("INFO", "второй запуск")
        second.close()
        text = path.read_text(encoding="utf-8")
        self.assertIn("первый запуск", text)
        self.assertIn("второй запуск", text)

    def test_block_indents_multiline_text(self) -> None:
        path = self.dir / "job.bridge.log"
        log = events.FileLog(path)
        log.block("трейсбек", "Traceback (most recent call last):\n  File \"jobs.py\", line 3")
        log.close()
        text = path.read_text(encoding="utf-8")
        self.assertIn("трейсбек:", text)
        self.assertIn("| Traceback (most recent call last):", text)
        self.assertIn("|   File \"jobs.py\", line 3", text)

    def test_limit_truncates_the_file_once(self) -> None:
        path = self.dir / "job.bridge.log"
        log = events.FileLog(path, limit=120)
        for index in range(20):
            log.write("INFO", f"строка {index} с запасом длины")
        log.close()
        text = path.read_text(encoding="utf-8")
        self.assertIn("журнал обрезан", text)
        # Последняя запись — маркер, а не бесконечный хвост.
        self.assertLess(len(text.splitlines()), 20)

    def test_unwritable_directory_returns_none(self) -> None:
        blocker = self.dir / "file"
        blocker.write_text("x", encoding="utf-8")
        self.assertIsNone(events.FileLog.open(blocker / "job.log"))

    def test_stamp_matches_the_rust_file_names(self) -> None:
        stamp = events.file_stamp()
        self.assertEqual(len(stamp), 15, stamp)
        self.assertTrue(stamp[8] == "-", stamp)
        self.assertTrue(all(ch.isdigit() or ch == "-" for ch in stamp), stamp)


class LogTapSinkTests(unittest.TestCase):
    def make_tap(self, sink, seen: list[str]):
        return types.SimpleNamespace(
            lines=collections.deque(maxlen=10),
            on_line=seen.append,
            sink=sink,
        )

    def test_sink_receives_every_line(self) -> None:
        sink_lines: list[str] = []
        handled: list[str] = []
        tap = self.make_tap(sink_lines.append, handled)
        events.LogTap._handle(tap, "первая")
        events.LogTap._handle(tap, "вторая")
        self.assertEqual(sink_lines, ["первая", "вторая"])
        self.assertEqual(handled, ["первая", "вторая"])
        self.assertEqual(list(tap.lines), ["первая", "вторая"])

    def test_broken_sink_does_not_stop_progress(self) -> None:
        handled: list[str] = []

        def sink(_line: str) -> None:
            raise OSError("диск переполнен")

        tap = self.make_tap(sink, handled)
        events.LogTap._handle(tap, "строка")
        # Обработчик прогресса обучения должен отработать несмотря на сбой.
        self.assertEqual(handled, ["строка"])


class ProgressStepTests(unittest.TestCase):
    def setUp(self) -> None:
        self.channel = StubChannel()
        self.steps: list[str] = []

    def test_stage_changes_are_written(self) -> None:
        progress = events.Progress(self.channel, on_step=self.steps.append)
        progress.update(0.1, stage="Prepare", detail="датасет", force=True)
        progress.update(0.2, stage="Training", detail="эпоха 1 из 5", force=True)
        self.assertEqual(self.steps, ["Prepare · датасет", "Training · эпоха 1 из 5"])

    def test_detail_within_the_same_stage_is_throttled(self) -> None:
        progress = events.Progress(self.channel, on_step=self.steps.append)
        progress.update(0.1, stage="Measuring", detail="1 с из 20 с", force=True)
        progress.update(0.2, stage="Measuring", detail="2 с из 20 с", force=True)
        self.assertEqual(self.steps, ["Measuring · 1 с из 20 с"])

    def test_progress_without_sink_still_emits_events(self) -> None:
        progress = events.Progress(self.channel)
        progress.update(0.5, stage="Measuring", detail="10 с из 20 с", force=True)
        kinds = [event for event, _ in self.channel.events]
        self.assertEqual(kinds, ["progress"])


class DescribeFailureTests(unittest.TestCase):
    def test_failure_keeps_traceback_tail_and_path(self) -> None:
        tap = types.SimpleNamespace(tail=lambda count: ["Ultralytics 8.3", "MPS out of memory"])
        try:
            raise RuntimeError("MPS backend out of memory")
        except RuntimeError as exc:
            failure = events.describe_failure(exc, tap, log_path=Path("/logs/jobs/x.log"))

        self.assertEqual(failure["message"], "RuntimeError: MPS backend out of memory")
        self.assertIn("Traceback (most recent call last)", failure["traceback"])
        self.assertEqual(failure["log"], ["Ultralytics 8.3", "MPS out of memory"])
        self.assertEqual(failure["log_path"], "/logs/jobs/x.log")

    def test_failure_without_tap_or_path_stays_valid(self) -> None:
        try:
            raise ValueError("нет каталога")
        except ValueError as exc:
            failure = events.describe_failure(exc, None)
        self.assertEqual(failure["log"], [])
        self.assertEqual(failure["log_path"], "")


class JobLogPathTests(unittest.TestCase):
    def test_explicit_path_from_the_request_wins(self) -> None:
        payload = {
            "action": "fps",
            "model_id": "yolov8n",
            "log": "/tmp/jobs/20261208-130541-fps-yolov8n.bridge.log",
        }
        self.assertEqual(
            events.job_log_path(payload),
            Path("/tmp/jobs/20261208-130541-fps-yolov8n.bridge.log"),
        )

    def test_default_path_names_action_and_model(self) -> None:
        path = events.job_log_path({"action": "fps", "model_id": "rf-detr/seg n"})
        self.assertEqual(path.parent, events.LOG_DIR)
        self.assertTrue(path.name.endswith("-fps-rf-detr_seg_n.bridge.log"), path.name)

    def test_missing_request_fields_do_not_break_the_name(self) -> None:
        path = events.job_log_path({})
        self.assertTrue(path.name.endswith("-job-model.bridge.log"), path.name)


if __name__ == "__main__":
    unittest.main()

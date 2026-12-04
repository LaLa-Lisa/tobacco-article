"""Проверки discovery: метрика обучения и сохранённый замер FPS."""
from __future__ import annotations

import json
import os
import shutil
import sys
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest import mock
from uuid import uuid4

BRIDGE = Path(__file__).resolve().parents[1] / "bridge"
if str(BRIDGE) not in sys.path:
    sys.path.insert(0, str(BRIDGE))

import main
import jobs

# Песочница DSH запрещает запись в системный временный каталог, а каталоги от
# tempfile.mkdtemp получают недоступные ей права, поэтому тестовые данные
# создаются обычным mkdir рядом с target/ (он уже в .gitignore).
TEMP_ROOT = Path(__file__).resolve().parents[1] / "target" / "tmp"
TEMP_ROOT.mkdir(parents=True, exist_ok=True)


@contextmanager
def temp_directory():
    path = TEMP_ROOT / f"test-{uuid4().hex}"
    path.mkdir()
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


class MetricPickerTests(unittest.TestCase):
    def test_detection_prefers_map50_95_over_map50(self) -> None:
        metrics = {"metrics/mAP50(B)": 0.288, "metrics/mAP50-95(B)": 0.157}
        self.assertEqual(main._pick_metric(metrics, "detect"), ("mAP50-95", 0.157))

    def test_segmentation_prefers_mask_metric(self) -> None:
        metrics = {"metrics/mAP50-95(B)": 0.2, "metrics/mAP50-95(M)": 0.12}
        self.assertEqual(main._pick_metric(metrics, "segment"), ("mAP50-95(M)", 0.12))

    def test_rfdetr_key_names_are_understood(self) -> None:
        metrics = {"val/ema_mAP_50_95": 0.31, "val/mAP_50_95": 0.3}
        self.assertEqual(main._pick_metric(metrics, "detect"), ("mAP50-95", 0.3))

    def test_mmdetection_key_names_are_understood(self) -> None:
        metrics = {"val/bbox_mAP": 0.4, "val/bbox_mAP_50": 0.6}
        self.assertEqual(main._pick_metric(metrics, "detect"), ("mAP", 0.4))

    def test_missing_or_non_numeric_metrics_are_ignored(self) -> None:
        self.assertIsNone(main._pick_metric(None, "detect"))
        self.assertIsNone(main._pick_metric({"loss": 1.0}, "detect"))
        self.assertIsNone(main._pick_metric({"mAP50": "n/a"}, "detect"))


class TrainingMetricTests(unittest.TestCase):
    def test_latest_complete_run_supplies_the_metric(self) -> None:
        with temp_directory() as directory:
            runs = Path(directory)
            older = runs / "yolov8s-20260101T000000Z-00000000"
            newer = runs / "yolov8s-20260102T000000Z-11111111"
            failed = runs / "yolov8s-20260103T000000Z-22222222"
            for path, status, value, modified in (
                (older, "complete", 0.1, 1_000.0),
                (newer, "complete", 0.2, 2_000.0),
                (failed, "failed", 0.3, 3_000.0),
            ):
                path.mkdir()
                manifest = path / "manifest.json"
                manifest.write_text(
                    json.dumps(
                        {
                            "status": status,
                            "model": {"id": "yolov8s"},
                            "metrics": {"metrics/mAP50-95(B)": value},
                        }
                    ),
                    encoding="utf-8",
                )
                os.utime(manifest, (modified, modified))
            cmn = SimpleNamespace(RUNS_DIR=runs)
            spec = SimpleNamespace(id="yolov8s", task="detect")
            metric = main._training_metric(spec, cmn)
            self.assertEqual(metric["label"], "mAP50-95")
            self.assertAlmostEqual(metric["value"], 0.2)
            self.assertEqual(metric["run"], newer.name)

    def test_foreign_or_failed_runs_do_not_match(self) -> None:
        with temp_directory() as directory:
            runs = Path(directory)
            other = runs / "yolo26n-1"
            other.mkdir()
            (other / "manifest.json").write_text(
                json.dumps(
                    {
                        "status": "complete",
                        "model": {"id": "yolo26n"},
                        "metrics": {"metrics/mAP50-95(B)": 0.5},
                    }
                ),
                encoding="utf-8",
            )
            cmn = SimpleNamespace(RUNS_DIR=runs)
            spec = SimpleNamespace(id="yolov8s", task="detect")
            self.assertIsNone(main._training_metric(spec, cmn))


class FpsEntryTests(unittest.TestCase):
    def test_saved_measurements_are_validated_and_rounded(self) -> None:
        with temp_directory() as directory:
            path = Path(directory) / "fps_results.json"
            path.write_text(
                json.dumps(
                    {
                        "yolo26n": {"fps": 146.13, "device": "cuda:0", "mode": "direct"},
                        "broken": {"fps": None},
                        "negative": {"fps": -1},
                    }
                ),
                encoding="utf-8",
            )
            with mock.patch.object(main, "FPS_RESULTS", path):
                entries = main._fps_entries()
            self.assertEqual(set(entries), {"yolo26n"})
            self.assertEqual(entries["yolo26n"]["fps"], 146.1)
            self.assertEqual(entries["yolo26n"]["device"], "cuda:0")

    def test_missing_store_is_empty(self) -> None:
        with temp_directory() as directory:
            with mock.patch.object(main, "FPS_RESULTS", Path(directory) / "absent.json"):
                self.assertEqual(main._fps_entries(), {})


class FpsStoreTests(unittest.TestCase):
    def test_measurement_is_saved_and_replaces_the_previous_one(self) -> None:
        with temp_directory() as directory:
            store = directory / "fps_results.json"
            with mock.patch.object(jobs, "FPS_RESULTS", store):
                jobs._remember_fps(
                    "yolo26n",
                    {"fps": 146.13, "device": "cuda:0", "mode": "direct",
                     "weights_kind": "trained"},
                )
                jobs._remember_fps("yolo26n", {"fps": 120.0, "device": "cpu"})
                jobs._remember_fps("yolov8s", {"fps": 200.0, "device": "cpu"})
            saved = json.loads(store.read_text(encoding="utf-8"))
            self.assertEqual(set(saved), {"yolo26n", "yolov8s"})
            self.assertEqual(saved["yolo26n"]["fps"], 120.0)
            self.assertEqual(saved["yolo26n"]["device"], "cpu")
            self.assertEqual(saved["yolov8s"]["fps"], 200.0)

    def test_measurement_without_a_number_is_not_saved(self) -> None:
        with temp_directory() as directory:
            store = directory / "fps_results.json"
            with mock.patch.object(jobs, "FPS_RESULTS", store):
                jobs._remember_fps("yolo26n", {"fps": None, "device": "cpu"})
            self.assertFalse(store.exists())


if __name__ == "__main__":
    unittest.main()

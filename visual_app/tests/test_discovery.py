"""Проверки discovery: история обучения, сохранённые замеры FPS и инференс."""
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

    def test_semantic_uses_miou_instead_of_map(self) -> None:
        metrics = {"metrics/mIoU": 0.71, "metrics/pixel_acc": 0.93, "fitness": 0.71}
        self.assertEqual(main._pick_metric(metrics, "semantic"), ("mIoU", 0.71))
        self.assertIsNone(main._pick_metric(metrics, "detect"))

    def test_semantic_metrics_are_displayed(self) -> None:
        metrics = {"metrics/mIoU": 0.71, "metrics/pixel_acc": 0.93, "fitness": 0.71}
        displayed = main._display_metrics(metrics)
        self.assertEqual(displayed["mIoU"], 0.71)
        self.assertEqual(displayed["pixel acc"], 0.93)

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

    def test_history_appends_and_keeps_the_latest_measurement(self) -> None:
        with temp_directory() as directory:
            store = directory / "fps_results.json"
            with mock.patch.object(jobs, "FPS_RESULTS", store):
                jobs._remember_fps(
                    "yolo26n", {"fps": 100.0, "device": "cpu", "median_ms": 9.5}
                )
                jobs._remember_fps("yolo26n", {"fps": 120.0, "device": "cuda:0"})
            saved = json.loads(store.read_text(encoding="utf-8"))
            record = saved["yolo26n"]
            self.assertEqual(record["fps"], 120.0)
            self.assertEqual(
                [point["fps"] for point in record["history"]], [100.0, 120.0]
            )
            self.assertEqual(record["history"][0]["median_ms"], 9.5)
            self.assertTrue(record["history"][1]["measured_at"])

    def test_legacy_entry_migrates_into_history(self) -> None:
        with temp_directory() as directory:
            store = directory / "fps_results.json"
            store.write_text(
                json.dumps({"yolo26n": {"fps": 90.0, "device": "cpu"}}),
                encoding="utf-8",
            )
            with mock.patch.object(jobs, "FPS_RESULTS", store):
                jobs._remember_fps("yolo26n", {"fps": 110.0, "device": "cpu"})
            record = json.loads(store.read_text(encoding="utf-8"))["yolo26n"]
            self.assertEqual(
                [point["fps"] for point in record["history"]], [90.0, 110.0]
            )

    def test_history_is_capped(self) -> None:
        with temp_directory() as directory:
            store = directory / "fps_results.json"
            with mock.patch.object(jobs, "FPS_RESULTS", store):
                for index in range(jobs.FPS_HISTORY_LIMIT + 3):
                    jobs._remember_fps("yolo26n", {"fps": 100.0 + index})
            record = json.loads(store.read_text(encoding="utf-8"))["yolo26n"]
            self.assertEqual(len(record["history"]), jobs.FPS_HISTORY_LIMIT)
            self.assertEqual(record["history"][-1]["fps"], 100.0 + jobs.FPS_HISTORY_LIMIT + 2)


class TrainingRunsTests(unittest.TestCase):
    def test_run_config_history_and_metric_are_collected(self) -> None:
        with temp_directory() as directory:
            runs = Path(directory)
            run = runs / "yolov8s-20260101T000000Z-abcd1234"
            run.mkdir()
            (run / "manifest.json").write_text(
                json.dumps(
                    {
                        "status": "complete",
                        "model": {"id": "yolov8s"},
                        "requested_config": {
                            "epochs": 2,
                            "imgsz": 640,
                            "batch": 1,
                            "device": "cuda:0",
                        },
                        "metrics": {
                            "metrics/mAP50(B)": 0.3,
                            "metrics/mAP50-95(B)": 0.2,
                            "metrics/precision(B)": 0.4,
                        },
                    }
                ),
                encoding="utf-8",
            )
            (run / "results.csv").write_text(
                "epoch,metrics/mAP50-95(B),train/box_loss\n1,0.1,2.0\n2,0.2,1.5\n",
                encoding="utf-8",
            )
            cmn = SimpleNamespace(RUNS_DIR=runs)
            spec = SimpleNamespace(id="yolov8s", task="detect")
            entries = main._training_runs(spec, cmn)
            self.assertEqual(len(entries), 1)
            entry = entries[0]
            self.assertEqual(entry["status"], "complete")
            self.assertEqual(entry["config"]["epochs"], 2)
            self.assertEqual(entry["config"]["image_size"], 640)
            self.assertEqual(entry["config"]["batch"], 1)
            self.assertEqual(entry["config"]["device"], "cuda:0")
            self.assertEqual(entry["epoch_labels"], [1, 2])
            labels = [series["label"] for series in entry["history"]]
            self.assertIn("mAP50-95(B)", labels)
            self.assertIn("train · box loss", labels)
            self.assertEqual(entry["metric"]["label"], "mAP50-95")
            self.assertAlmostEqual(entry["metric"]["value"], 0.2)
            self.assertAlmostEqual(entry["metrics"]["mAP50"], 0.3)
            self.assertAlmostEqual(entry["metrics"]["precision"], 0.4)

    def test_history_fills_gaps_and_skips_non_numeric_columns(self) -> None:
        with temp_directory() as directory:
            run = Path(directory) / "yolov8s-run"
            run.mkdir()
            (run / "results.csv").write_text(
                "epoch,metrics/mAP50-95(B),note\n1,0.1,a\n2,,b\n3,0.3,c\n",
                encoding="utf-8",
            )
            history = main._read_history(run)
            self.assertEqual(history["epochs"], [1, 2, 3])
            self.assertEqual(len(history["series"]), 1)
            self.assertEqual(history["series"][0]["values"], [0.1, 0.1, 0.3])

    def test_runs_are_sorted_newest_first(self) -> None:
        with temp_directory() as directory:
            runs = Path(directory)
            for name, modified, value in (
                ("yolov8s-old", 1_000.0, 0.1),
                ("yolov8s-new", 2_000.0, 0.2),
            ):
                run = runs / name
                run.mkdir()
                manifest = run / "manifest.json"
                manifest.write_text(
                    json.dumps(
                        {
                            "status": "complete",
                            "model": {"id": "yolov8s"},
                            "metrics": {"metrics/mAP50-95(B)": value},
                        }
                    ),
                    encoding="utf-8",
                )
                os.utime(manifest, (modified, modified))
            cmn = SimpleNamespace(RUNS_DIR=runs)
            spec = SimpleNamespace(id="yolov8s", task="detect")
            entries = main._training_runs(spec, cmn)
            self.assertEqual([entry["name"] for entry in entries], ["yolov8s-new", "yolov8s-old"])

    def test_foreign_run_is_not_listed(self) -> None:
        with temp_directory() as directory:
            run = Path(directory) / "yolo26n-1"
            run.mkdir()
            (run / "manifest.json").write_text(
                json.dumps({"status": "complete", "model": {"id": "yolo26n"}}),
                encoding="utf-8",
            )
            cmn = SimpleNamespace(RUNS_DIR=Path(directory))
            spec = SimpleNamespace(id="yolov8s", task="detect")
            self.assertEqual(main._training_runs(spec, cmn), [])


class FpsDiscoveryTests(unittest.TestCase):
    def test_discovery_returns_history_for_old_store(self) -> None:
        with temp_directory() as directory:
            path = Path(directory) / "fps_results.json"
            path.write_text(
                json.dumps({"yolo26n": {"fps": 90.0, "device": "cpu"}}),
                encoding="utf-8",
            )
            with mock.patch.object(main, "FPS_RESULTS", path):
                entries = main._fps_entries()
            self.assertEqual(entries["yolo26n"]["fps"], 90.0)
            self.assertEqual(len(entries["yolo26n"]["history"]), 1)
            self.assertEqual(entries["yolo26n"]["history"][0]["fps"], 90.0)


class PredictionRenderingTests(unittest.TestCase):
    @staticmethod
    def prediction(boxes, scores, classes, masks=None, shape=(30, 40), native=None):
        import numpy as np

        return SimpleNamespace(
            image_shape=shape,
            boxes_xyxy=np.asarray(boxes, dtype=float),
            scores=np.asarray(scores, dtype=float),
            class_ids=None if classes is None else np.asarray(classes),
            names={0: "tobacco", 2: "weed"},
            masks=None if masks is None else np.asarray(masks),
            native=native,
        )

    def test_detections_use_class_names_and_original_coordinates(self) -> None:
        prediction = self.prediction(
            [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]],
            [0.9, 0.5],
            [2, 0],
        )
        detections = jobs._annotation_payload(prediction)
        self.assertEqual([item["label"] for item in detections], ["weed", "tobacco"])
        self.assertEqual(detections[0]["box"], [1.0, 2.0, 3.0, 4.0])
        self.assertEqual(detections[0]["score"], 0.9)
        self.assertEqual(detections[0]["mask"], [])

    def test_detections_are_sorted_by_score_and_capped(self) -> None:
        prediction = self.prediction(
            [[0.0, 0.0, 1.0, 1.0], [1.0, 1.0, 2.0, 2.0], [2.0, 2.0, 3.0, 3.0]],
            [0.2, 0.9, 0.5],
            [0, 0, 0],
        )
        detections = jobs._annotation_payload(prediction, limit=2)
        self.assertEqual([item["score"] for item in detections], [0.9, 0.5])

    def test_mask_contours_come_from_the_provider_polygons(self) -> None:
        import numpy as np

        native = SimpleNamespace(
            masks=SimpleNamespace(
                xy=[np.asarray([[1.0, 2.0], [5.0, 2.0], [5.0, 8.0], [1.0, 8.0]])]
            )
        )
        prediction = self.prediction(
            [[1.0, 2.0, 5.0, 8.0]], [0.8], [1], masks=np.ones((1, 30, 40)), native=native
        )
        detections = jobs._annotation_payload(prediction)
        self.assertEqual(len(detections[0]["mask"]), 4)
        self.assertEqual(detections[0]["mask"][0], [1.0, 2.0])

    def test_masks_stay_attached_after_sorting_by_score(self) -> None:
        import numpy as np

        native = SimpleNamespace(
            masks=SimpleNamespace(
                xy=[
                    np.asarray([[1.0, 1.0], [2.0, 1.0], [2.0, 2.0]]),
                    np.asarray([[7.0, 7.0], [8.0, 7.0], [8.0, 8.0]]),
                ]
            )
        )
        prediction = self.prediction(
            [[1.0, 1.0, 2.0, 2.0], [7.0, 7.0, 8.0, 8.0]],
            [0.2, 0.9],
            [0, 0],
            masks=np.ones((2, 30, 40)),
            native=native,
        )
        detections = jobs._annotation_payload(prediction)
        self.assertEqual([item["score"] for item in detections], [0.9, 0.2])
        self.assertEqual(detections[0]["mask"][0], [7.0, 7.0])
        self.assertEqual(detections[1]["mask"][0], [1.0, 1.0])

    def test_binary_masks_fall_back_to_contours_when_opencv_is_available(self) -> None:
        try:
            import cv2  # noqa: F401
        except ImportError:
            self.skipTest("OpenCV не установлен")
        import numpy as np

        mask = np.zeros((30, 40), dtype=bool)
        mask[5:20, 5:20] = True
        prediction = self.prediction(
            [[5.0, 5.0, 25.0, 20.0]], [0.8], [1], masks=np.asarray([mask])
        )
        detections = jobs._annotation_payload(prediction)
        self.assertGreaterEqual(len(detections[0]["mask"]), 3)

    def test_no_mask_means_no_polygon_work(self) -> None:
        prediction = self.prediction([[1.0, 1.0, 10.0, 10.0]], [0.5], [0])
        self.assertIsNone(jobs._mask_polygons(prediction, 1))
        self.assertEqual(jobs._annotation_payload(prediction)[0]["mask"], [])


class PredictDispatchTests(unittest.TestCase):
    def test_predict_requires_an_image(self) -> None:
        with self.assertRaises(ValueError):
            jobs.run({"action": "predict", "model_id": "yolov8n", "config": {}}, None, None)

    def test_prompt_models_are_rejected_before_loading(self) -> None:
        with self.assertRaises(RuntimeError):
            jobs.run(
                {"action": "predict", "model_id": "sam3", "config": {"image": "frame.jpg"}},
                None,
                None,
            )


class DeviceListingTests(unittest.TestCase):
    """Мост перечисляет CPU, CUDA и Apple MPS, чтобы интерфейс выбрал лучшее."""

    def test_cuda_and_mps_are_listed(self) -> None:
        torch = SimpleNamespace(
            cuda=SimpleNamespace(
                is_available=lambda: True,
                device_count=lambda: 2,
                get_device_name=lambda index: f"GPU {index}",
            ),
            backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: True)),
        )
        with mock.patch.dict(sys.modules, {"torch": torch}):
            catalog = main.devices()
        self.assertEqual(
            [entry["id"] for entry in catalog["devices"]],
            ["cpu", "cuda:0", "cuda:1", "mps"],
        )
        self.assertTrue(catalog["cuda"])
        self.assertIsNone(catalog["error"])

    def test_cpu_is_the_only_device_without_accelerators(self) -> None:
        torch = SimpleNamespace(
            cuda=SimpleNamespace(is_available=lambda: False),
            backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False)),
        )
        with mock.patch.dict(sys.modules, {"torch": torch}):
            catalog = main.devices()
        self.assertEqual([entry["id"] for entry in catalog["devices"]], ["cpu"])
        self.assertFalse(catalog["cuda"])
        self.assertIsNone(catalog["error"])

    def test_old_torch_without_mps_backend_is_supported(self) -> None:
        torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False))
        with mock.patch.dict(sys.modules, {"torch": torch}):
            catalog = main.devices()
        self.assertEqual([entry["id"] for entry in catalog["devices"]], ["cpu"])

    def test_missing_torch_keeps_cpu_and_reports_the_reason(self) -> None:
        with mock.patch.dict(sys.modules, {"torch": None}):
            catalog = main.devices()
        self.assertEqual([entry["id"] for entry in catalog["devices"]], ["cpu"])
        self.assertFalse(catalog["cuda"])
        self.assertIn("torch", catalog["error"] or "")


class MpsMetricsTests(unittest.TestCase):
    def test_mps_metrics_synchronize_through_the_mps_backend(self) -> None:
        calls = []
        torch = SimpleNamespace(mps=SimpleNamespace(synchronize=lambda: calls.append("sync")))
        with mock.patch.dict(sys.modules, {"torch": torch}):
            metrics = jobs._device_metrics("mps")
        self.assertEqual(metrics.device, "mps")
        self.assertFalse(metrics.cuda)
        metrics.synchronize()
        self.assertEqual(calls, ["sync"])
        self.assertEqual(
            metrics.memory(peak=True),
            {"cuda_allocated_bytes": None, "cuda_reserved_bytes": None},
        )


if __name__ == "__main__":
    unittest.main()

"""Проверки доступности провайдеров в интерпретаторе, который запускает мост."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

BRIDGE = Path(__file__).resolve().parents[1] / "bridge"
if str(BRIDGE) not in sys.path:
    sys.path.insert(0, str(BRIDGE))

import jobs
import main
import providers


class ProviderBlockerTests(unittest.TestCase):
    def test_missing_mmdet_explains_the_separate_environment(self) -> None:
        spec = SimpleNamespace(backend="mmdetection")
        with mock.patch.object(providers, "installed", return_value=None):
            reason = providers.blocker(spec)
        self.assertIn("mmdet", reason)
        self.assertIn("Python 3.11", reason)

    def test_pinned_version_is_enforced(self) -> None:
        spec = SimpleNamespace(backend="rfdetr")
        with mock.patch.object(providers, "installed", return_value="1.11.0"):
            self.assertIn("rfdetr==1.12.1", providers.blocker(spec))

    def test_installed_ultralytics_needs_no_version_pin(self) -> None:
        spec = SimpleNamespace(backend="ultralytics")
        with mock.patch.object(providers, "installed", return_value="8.4.81"):
            self.assertIsNone(providers.blocker(spec))

    def test_unknown_backend_is_not_gated(self) -> None:
        self.assertIsNone(providers.blocker(SimpleNamespace(backend=None)))

    def test_new_backend_names_missing_package(self) -> None:
        spec = SimpleNamespace(backend="rtdetrv2")
        with mock.patch.object(
                providers, "installed",
                side_effect=lambda name: None if name == "tensorboard" else "1.0"):
            reason = providers.blocker(spec)
        self.assertIn("tensorboard", reason)

    def test_installed_new_backend_is_allowed(self) -> None:
        with mock.patch.object(providers, "installed", return_value="1.0"):
            self.assertIsNone(providers.blocker(SimpleNamespace(backend="efficientvit")))


class JobAvailabilityTests(unittest.TestCase):
    def test_registry_reason_wins_over_provider(self) -> None:
        spec = SimpleNamespace(backend="mmdetection", unavailable_reason=lambda operation: "registry")
        with mock.patch.object(jobs, "provider_blocker", return_value="provider"):
            self.assertEqual(jobs.unavailable_reason(spec, "fps"), "registry")

    def test_missing_provider_blocks_a_registry_model(self) -> None:
        spec = SimpleNamespace(backend="mmdetection", unavailable_reason=lambda operation: None)
        with mock.patch.object(jobs, "provider_blocker", return_value="provider"):
            self.assertEqual(jobs.unavailable_reason(spec, "train"), "provider")


class ModelEntryAvailabilityTests(unittest.TestCase):
    def test_unavailable_backend_is_not_offered(self) -> None:
        spec = SimpleNamespace(
            id="rtmdet",
            backend="mmdetection",
            task="detect",
            checkpoint=None,
            note="",
            unavailable_reason=lambda operation: None,
        )
        cmn = SimpleNamespace(
            ORIGINAL_WEIGHTS_DIR=Path("/nonexistent"),
            RUNS_DIR=Path("/nonexistent"),
        )
        with mock.patch.object(main, "provider_blocker", return_value="нет mmdet"), \
                mock.patch("scripts.artifacts.trained_artifacts", return_value=None):
            entry = main._model_entry(spec, cmn, {})
        self.assertFalse(entry["trainable"])
        self.assertFalse(entry["predictable"])
        self.assertEqual(entry["train_blocker"], "нет mmdet")
        self.assertEqual(entry["predict_blocker"], "нет mmdet")


if __name__ == "__main__":
    unittest.main()

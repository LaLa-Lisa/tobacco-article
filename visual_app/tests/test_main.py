"""Проверки настроек процесса моста, которые выставляются до импорта SDK."""
from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from unittest import mock

BRIDGE = Path(__file__).resolve().parents[1] / "bridge"
if str(BRIDGE) not in sys.path:
    sys.path.insert(0, str(BRIDGE))

import main

WATERMARK = "PYTORCH_MPS_LOW_WATERMARK_RATIO"


def request(device: str) -> dict:
    return {"action": "train", "model_id": "rf-detr-seg-n", "config": {"device": device}}


class MpsAllocatorTests(unittest.TestCase):
    def setUp(self) -> None:
        environment = mock.patch.dict(os.environ, {}, clear=False)
        environment.start()
        self.addCleanup(environment.stop)
        os.environ.pop(WATERMARK, None)

    def test_mps_job_lowers_the_low_watermark_before_torch_starts(self) -> None:
        applied = main.apply_mps_allocator_tuning(request("mps"))
        self.assertEqual(applied, main.MPS_LOW_WATERMARK_RATIO)
        self.assertEqual(os.environ[WATERMARK], main.MPS_LOW_WATERMARK_RATIO)
        # Значение ниже предела Metal (≈ 1.0 × recommended), поэтому режим
        # давления памяти включается раньше отказа драйвера.
        self.assertLess(float(main.MPS_LOW_WATERMARK_RATIO), 1.0)

    def test_cpu_and_cuda_jobs_keep_the_default(self) -> None:
        for device in ("cpu", "cuda:0", ""):
            self.assertIsNone(main.apply_mps_allocator_tuning(request(device)))
            self.assertNotIn(WATERMARK, os.environ, device)

    def test_explicit_environment_value_wins(self) -> None:
        os.environ[WATERMARK] = "1.2"
        self.assertIsNone(main.apply_mps_allocator_tuning(request("mps")))
        self.assertEqual(os.environ[WATERMARK], "1.2")

    def test_request_without_config_does_not_touch_the_environment(self) -> None:
        self.assertIsNone(main.apply_mps_allocator_tuning({"action": "train", "model_id": "x"}))
        self.assertNotIn(WATERMARK, os.environ)


if __name__ == "__main__":
    unittest.main()

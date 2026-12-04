"""Проверки разбора прогресса без запуска обучения и без SDK провайдеров."""
from __future__ import annotations

import sys
import time
import unittest
from pathlib import Path
from unittest import mock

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


def make_progress() -> tuple[events.Progress, StubChannel]:
    channel = StubChannel()
    return events.Progress(channel), channel


class TrainingTrackerTests(unittest.TestCase):
    def test_ultralytics_line_combines_epoch_and_batch(self) -> None:
        progress, _ = make_progress()
        handle = events.training_parser(progress, 10)
        handle(
            "\x1b[K    2/10      0G      1.2      2.3      1.4         12        640:"
            "  50% ━━━━━─ 12/24 2.5it/s 4.0s<6.0s"
        )
        expected = 0.10 + 0.85 * ((2 - 1) + 12 / 24) / 10
        self.assertAlmostEqual(progress.fraction, expected, places=6)
        self.assertEqual(progress.stage, "Training")
        self.assertFalse(progress.indeterminate)
        self.assertIn("батч 12/24", progress.detail)

    def test_lightning_line_uses_zero_based_epoch(self) -> None:
        progress, _ = make_progress()
        handle = events.training_parser(progress, 10)
        handle("\x1b[KEpoch 1: 40%|####      | 40/100 [00:04<00:06, 10.00it/s]")
        expected = 0.10 + 0.85 * (1 + 0.4) / 10
        self.assertAlmostEqual(progress.fraction, expected, places=6)

    def test_batch_progress_is_monotonic_at_epoch_boundary(self) -> None:
        progress, _ = make_progress()
        handle = events.training_parser(progress, 10)
        handle("1/10 0G 1.2 2.3 1.4 12 640: 100% ━━━ 24/24 2.5it/s")
        end_of_epoch = progress.fraction
        handle("2/10 0G 1.1 2.2 1.3 12 640:   0% ━── 0/24 2.5it/s")
        self.assertAlmostEqual(progress.fraction, end_of_epoch, places=6)
        handle("2/10 0G 1.1 2.2 1.3 12 640:  50% ━━━ 12/24 2.5it/s")
        self.assertGreater(progress.fraction, end_of_epoch)

    def test_epoch_header_does_not_jump_to_the_end_of_the_epoch(self) -> None:
        progress, _ = make_progress()
        handle = events.training_parser(progress, 10)
        handle("1/10 0.5G 1.2 2.3 1.4 12 640")
        self.assertEqual(progress.fraction, 0.0)
        handle("1/10 0.5G 1.2 2.3 1.4 12 640:  10% ━── 3/30 2.5it/s")
        self.assertAlmostEqual(progress.fraction, 0.10 + 0.85 * (3 / 30) / 10, places=6)

    def test_validation_bar_is_ignored_even_when_its_size_matches_epochs(self) -> None:
        progress, _ = make_progress()
        handle = events.training_parser(progress, 25)
        handle("1/25 0.5G 1.2 2.3 1.4 12 640:  80% ━━━ 20/25 2.5it/s")
        before = progress.fraction
        handle("\x1b[Kval:  16% ━─ 4/25 [00:01<00:04, 5.0it/s]")
        self.assertEqual(progress.fraction, before)

    def test_ultralytics_validation_table_header_is_ignored(self) -> None:
        progress, _ = make_progress()
        handle = events.training_parser(progress, 25)
        handle("2/25 0.5G 1.2 2.3 1.4 12 640:  40% ━━━ 10/25 2.5it/s")
        before = progress.fraction
        handle(
            "\x1b[K            Class  Images  Instances      Box(P          R"
            "      mAP50  mAP50-95):  52% ━━━ 13/25 [00:02<00:02, 6.0it/s]"
        )
        self.assertEqual(progress.fraction, before)

    def test_matching_epoch_and_batch_denominators_are_disambiguated(self) -> None:
        progress, _ = make_progress()
        handle = events.training_parser(progress, 25)
        handle("3/25 0G 1.0 2.0 1.0 8 640:  20% ━─ 5/25 2.0it/s")
        expected = 0.10 + 0.85 * (2 + 5 / 25) / 25
        self.assertAlmostEqual(progress.fraction, expected, places=6)

    def test_unknown_epoch_counter_is_ignored(self) -> None:
        progress, _ = make_progress()
        handle = events.training_parser(progress, 10)
        handle("7/10 0G 1.2 2.3 1.4 12 640")
        self.assertEqual(progress.fraction, 0.0)


class EtaTests(unittest.TestCase):
    def test_eta_uses_progress_gain_over_the_window(self) -> None:
        progress, _ = make_progress()
        progress.eta_floor = 0.10
        progress._samples.extend([(0.0, 0.10), (10.0, 0.20)])
        self.assertAlmostEqual(progress._estimate_eta(), 80.0, places=6)

    def test_eta_ignores_the_startup_steps_below_the_floor(self) -> None:
        progress, _ = make_progress()
        progress.eta_floor = 0.10
        progress._samples.extend([(0.0, 0.0), (1.0, 0.05), (2.0, 0.10), (12.0, 0.20)])
        self.assertAlmostEqual(progress._estimate_eta(), 80.0, places=6)

    def test_eta_is_absent_without_gain_or_time(self) -> None:
        progress, _ = make_progress()
        progress.eta_floor = 0.10
        progress._samples.extend([(0.0, 0.10), (10.0, 0.10)])
        self.assertIsNone(progress._estimate_eta())
        progress._samples.clear()
        progress._samples.extend([(0.0, 0.10), (1.0, 0.20)])
        self.assertIsNone(progress._estimate_eta())

    def test_progress_event_carries_eta_when_available(self) -> None:
        progress, channel = make_progress()
        progress.eta_floor = 0.10
        with mock.patch("events.time.monotonic", side_effect=[0.0, 10.0]):
            progress.update(0.10, force=True)
            progress.update(0.20, force=True)
        payload = channel.events[-1][1]
        self.assertAlmostEqual(payload["eta_s"], 80.0, places=1)
        self.assertAlmostEqual(payload["fraction"], 0.20, places=4)


if __name__ == "__main__":
    unittest.main()

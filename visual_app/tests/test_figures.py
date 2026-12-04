"""Проверки рендера публикационных PNG-фигур без интерфейса приложения.

Тесты рисуют фигуры напрямую через ``figures.render`` и один раз проверяют
CLI-путь ``main.py figure``. Matplotlib подключается лениво: если библиотеки
нет, модуль целиком пропускается.
"""
from __future__ import annotations

import json
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
import uuid
from contextlib import contextmanager
from pathlib import Path

BRIDGE = Path(__file__).resolve().parents[1] / "bridge"
if str(BRIDGE) not in sys.path:
    sys.path.insert(0, str(BRIDGE))

import figures

try:
    import matplotlib  # noqa: F401
except ImportError:  # pragma: no cover - зависит от окружения
    HAVE_MATPLOTLIB = False
else:
    HAVE_MATPLOTLIB = True

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"

# Песочница DSH запрещает запись в системный TEMP, а каталоги от tempfile
# получают недоступные ей права. Поэтому системный каталог используется только
# если запись в него реально проходит, иначе — обычный mkdir рядом с target/tmp
# (каталог уже в .gitignore). Та же оговорка описана в test_discovery.py.
TEMP_ROOT = Path(__file__).resolve().parents[1] / "target" / "tmp"
_SYSTEM_TEMP: bool | None = None


def _system_temp_works() -> bool:
    """Один раз проверить, можно ли писать во временный каталог системы."""
    global _SYSTEM_TEMP
    if _SYSTEM_TEMP is not None:
        return _SYSTEM_TEMP
    try:
        with tempfile.TemporaryDirectory(
            prefix="figures-probe-", ignore_cleanup_errors=True
        ) as probe:
            Path(probe, "probe").write_bytes(b"")
        _SYSTEM_TEMP = True
    except OSError:
        _SYSTEM_TEMP = False
    return _SYSTEM_TEMP


@contextmanager
def temp_directory():
    """Временный каталог для фигур, доступный под песочницей DSH."""
    if _system_temp_works():
        with tempfile.TemporaryDirectory(prefix="figures-test-") as path:
            yield Path(path)
        return
    TEMP_ROOT.mkdir(parents=True, exist_ok=True)
    path = TEMP_ROOT / f"figures-test-{uuid.uuid4().hex}"
    path.mkdir()
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


def png_size(data: bytes) -> tuple[int, int]:
    """Ширина и высота из заголовка IHDR без сторонних библиотек."""
    return struct.unpack(">II", data[16:24])


def bar_request(output: Path, *, dpi: int = 150) -> dict:
    return {
        "kind": "bar",
        "title": "Detection quality",
        "x_label": "Model",
        "y_label": "mAP50-95",
        "categories": ["yolov8n", "yolov8m", "yolov8x"],
        "series": [
            {"label": "mAP50-95", "values": [0.88, 0.91, 0.92], "color": "#8B7CF5"}
        ],
        "points": [],
        "y_range": None,
        "width": 3.0,
        "height": 2.0,
        "dpi": dpi,
        "output": str(output),
    }


def scatter_request(output: Path, *, dpi: int = 150) -> dict:
    return {
        "kind": "scatter",
        "title": "Latency vs accuracy",
        "x_label": "Latency, ms",
        "y_label": "mAP50-95",
        "categories": [],
        "series": [{"label": "models", "values": [], "color": "#8B7CF5"}],
        "points": [
            {"x": 1.5, "y": 0.88, "label": "yolov8n"},
            {"x": 2.5, "y": 0.91, "label": "yolov8m"},
            {"x": 4.1, "y": 0.92, "label": "yolov8x"},
        ],
        "y_range": [0.8, 1.0],
        "width": 3.0,
        "height": 2.0,
        "dpi": dpi,
        "output": str(output),
    }


@unittest.skipUnless(HAVE_MATPLOTLIB, "matplotlib не установлен")
class BarChartTests(unittest.TestCase):
    def test_bar_chart_writes_a_valid_png_with_matching_dimensions(self) -> None:
        with temp_directory() as directory:
            # Вложенный путь проверяет создание родительских каталогов.
            target = directory / "nested" / "deeper" / "bar.png"
            request = bar_request(target, dpi=150)
            result = figures.render(request)

            path = Path(result["path"])
            self.assertTrue(path.is_file())
            data = path.read_bytes()
            self.assertGreater(len(data), 0)
            self.assertEqual(data[: len(PNG_MAGIC)], PNG_MAGIC)
            self.assertEqual(result["bytes"], len(data))
            self.assertEqual(result["bytes"], path.stat().st_size)
            self.assertEqual(
                (result["width_px"], result["height_px"]), png_size(data)
            )

    def test_default_size_is_wide_enough_at_300_dpi(self) -> None:
        with temp_directory() as directory:
            request = bar_request(directory / "wide.png")
            request.update({"width": 4.2, "height": 3.0, "dpi": 300})
            result = figures.render(request)
            self.assertGreaterEqual(result["width_px"], 900)

    def test_grouped_bar_with_one_category_and_one_series_does_not_fail(self) -> None:
        with temp_directory() as directory:
            request = bar_request(directory / "grouped.png")
            request.update(
                {
                    "kind": "grouped_bar",
                    "categories": ["only"],
                    "series": [
                        {"label": "mAP", "values": [0.5], "color": "#4C9F70"}
                    ],
                }
            )
            result = figures.render(request)
            self.assertTrue(Path(result["path"]).is_file())

    def test_null_values_are_skipped_instead_of_drawn(self) -> None:
        with temp_directory() as directory:
            request = bar_request(directory / "nulls.png")
            request["series"][0]["values"] = [0.88, None, 0.92]
            result = figures.render(request)
            path = Path(result["path"])
            self.assertTrue(path.is_file())
            self.assertEqual(path.read_bytes()[: len(PNG_MAGIC)], PNG_MAGIC)

    def test_all_values_null_still_produces_a_png(self) -> None:
        with temp_directory() as directory:
            request = bar_request(directory / "empty.png")
            request["series"][0]["values"] = [None, None, None]
            result = figures.render(request)
            self.assertTrue(Path(result["path"]).is_file())


@unittest.skipUnless(HAVE_MATPLOTLIB, "matplotlib не установлен")
class ScatterChartTests(unittest.TestCase):
    def test_scatter_chart_writes_a_valid_png_with_matching_dimensions(self) -> None:
        with temp_directory() as directory:
            target = directory / "scatter.png"
            result = figures.render(scatter_request(target))

            path = Path(result["path"])
            data = path.read_bytes()
            self.assertTrue(path.is_file())
            self.assertEqual(data[: len(PNG_MAGIC)], PNG_MAGIC)
            self.assertEqual(result["bytes"], len(data))
            self.assertEqual(
                (result["width_px"], result["height_px"]), png_size(data)
            )

    def test_null_coordinates_are_skipped(self) -> None:
        with temp_directory() as directory:
            request = scatter_request(directory / "scatter-nulls.png")
            request["points"].append({"x": None, "y": 0.9, "label": "no-x"})
            request["points"].append({"x": 3.0, "y": None, "label": "no-y"})
            result = figures.render(request)
            self.assertTrue(Path(result["path"]).is_file())


@unittest.skipUnless(HAVE_MATPLOTLIB, "matplotlib не установлен")
class ValidationTests(unittest.TestCase):
    def test_bad_kind_is_rejected(self) -> None:
        with temp_directory() as directory:
            request = bar_request(directory / "bad.png")
            request["kind"] = "pie"
            with self.assertRaises(ValueError):
                figures.render(request)

    def test_series_length_mismatch_is_rejected(self) -> None:
        with temp_directory() as directory:
            request = bar_request(directory / "mismatch.png")
            request["series"][0]["values"] = [0.88, 0.91]
            with self.assertRaises(ValueError):
                figures.render(request)

    def test_missing_output_is_rejected(self) -> None:
        with temp_directory() as directory:
            request = bar_request(directory / "missing.png")
            del request["output"]
            with self.assertRaises(ValueError):
                figures.render(request)

    def test_empty_categories_are_rejected_for_bars(self) -> None:
        with temp_directory() as directory:
            request = bar_request(directory / "empty.png")
            request["categories"] = []
            request["series"][0]["values"] = []
            with self.assertRaises(ValueError):
                figures.render(request)

    def test_non_finite_value_is_rejected(self) -> None:
        with temp_directory() as directory:
            request = bar_request(directory / "nan.png")
            request["series"][0]["values"] = [0.88, float("nan"), 0.92]
            with self.assertRaises(ValueError):
                figures.render(request)


@unittest.skipUnless(HAVE_MATPLOTLIB, "matplotlib не установлен")
class CommandLineTests(unittest.TestCase):
    def test_figure_subcommand_renders_png_from_stdin(self) -> None:
        with temp_directory() as directory:
            target = directory / "cli.png"
            request = bar_request(target)
            request.update({"width": 3.0, "height": 2.0, "dpi": 150})
            completed = subprocess.run(
                [sys.executable, str(BRIDGE / "main.py"), "figure"],
                input=json.dumps(request),
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=180,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            result = json.loads(completed.stdout)
            path = Path(result["path"])
            self.assertTrue(path.is_file())
            self.assertEqual(path.read_bytes()[: len(PNG_MAGIC)], PNG_MAGIC)
            self.assertEqual(result["bytes"], path.stat().st_size)

    def test_figure_subcommand_reports_errors_on_stderr(self) -> None:
        completed = subprocess.run(
            [sys.executable, str(BRIDGE / "main.py"), "figure"],
            input=json.dumps({"kind": "pie"}),
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=180,
        )
        self.assertEqual(completed.returncode, 1)
        payload = json.loads(completed.stderr.strip().splitlines()[-1])
        self.assertIn("error", payload)
        self.assertIn("ValueError", payload["error"])


if __name__ == "__main__":
    unittest.main()

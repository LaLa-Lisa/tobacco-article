"""Задачи моста: обучение одной модели и замер FPS.

Логика повторяет ноутбучные сценарии, но запускается по одной модели, чтобы
интерфейс мог показывать прогресс и ошибки отдельно для каждой строки.
"""
from __future__ import annotations

import json
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

from events import Progress, training_parser

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
MAX_IMAGES = 32
# Последний замер FPS по каждой модели: приложение показывает его на вкладке
# «Модели», а замеры из разных запусков переживают перезапуск интерфейса.
FPS_RESULTS = Path(__file__).resolve().parent.parent / "fps_results.json"


def _spec(model_id: str):
    from scripts import common as cmn

    spec = cmn.MODELS_REGESTRY.get(model_id)
    if spec is None:
        raise KeyError(f"Model {model_id!r} is not in MODELS_REGESTRY")
    return spec


def _number(value, digits: int = 4):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number or number in (float("inf"), float("-inf")):
        return None
    return round(number, digits)


def _metrics(values) -> dict:
    if not isinstance(values, dict):
        return {}
    cleaned = {}
    for key, value in values.items():
        if isinstance(value, bool):
            continue
        number = _number(value)
        if number is not None:
            cleaned[str(key)] = number
        if len(cleaned) >= 40:
            break
    return cleaned


def _remember_fps(model_id: str, result: dict) -> None:
    """Сохраняет последний замер, чтобы вкладка «Модели» показывала FPS."""
    fps = result.get("fps")
    if not isinstance(fps, (int, float)) or fps != fps:
        return
    entries: dict = {}
    try:
        raw = json.loads(FPS_RESULTS.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            entries = raw
    except (OSError, ValueError):
        entries = {}
    entries[model_id] = {
        "fps": fps,
        "device": result.get("device") or "",
        "mode": result.get("mode") or "",
        "weights_kind": result.get("weights_kind") or "",
        "measured_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    try:
        FPS_RESULTS.parent.mkdir(parents=True, exist_ok=True)
        temporary = FPS_RESULTS.with_suffix(".json.tmp")
        temporary.write_text(
            json.dumps(entries, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        temporary.replace(FPS_RESULTS)
    except OSError:
        # История замеров не должна превращать успешный замер в ошибку.
        pass


def train(payload: dict, progress: Progress, tap) -> dict:
    from scripts import common as cmn
    from scripts.backends import get_backend
    from scripts.contracts import DatasetSpec, TrainConfig

    config = payload.get("config") or {}
    spec = _spec(payload["model_id"])
    reason = spec.unavailable_reason("train")
    if reason:
        raise RuntimeError(f"{spec.id}: {reason}")

    dataset = Path(str(config.get("dataset") or cmn.DATA_YAML)).expanduser()
    if not dataset.is_file():
        raise FileNotFoundError(f"Dataset YAML not found: {dataset}")
    epochs = int(config.get("epochs") or 5)
    image_size = int(config.get("image_size") or 640)
    batch = int(config.get("batch") or 1)
    device = str(config.get("device") or "cpu")
    seed = int(config.get("seed") or 0)
    if epochs <= 0 or image_size <= 0 or batch <= 0:
        raise ValueError("epochs, image_size and batch must be positive")

    progress.update(0.02, stage="Prepare", detail=f"датасет: {dataset}", indeterminate=True, force=True)
    backend = get_backend(spec)
    progress.update(
        0.05,
        stage="Weights",
        detail=f"предобученные веса: {spec.checkpoint or '—'}",
        indeterminate=True,
        force=True,
    )
    initial = backend.download(spec)

    tap.on_line = training_parser(progress, epochs)
    progress.update(0.10, stage="Training", detail=f"эпоха 0 из {epochs}", indeterminate=True, force=True)
    # Оценка остатка считается от старта самого обучения, а не от подготовки.
    progress.eta_floor = 0.10
    started = time.monotonic()
    # Пока провайдер молчит (валидация между эпохами, сохранение весов), полоса
    # не двигается, но прошедшее время и оценка остатка должны обновляться.
    stop_heartbeat = threading.Event()

    def heartbeat() -> None:
        while not stop_heartbeat.wait(1.0):
            progress.update()

    threading.Thread(target=heartbeat, daemon=True, name="train-heartbeat").start()
    try:
        run = backend.train(
            spec,
            initial,
            DatasetSpec(dataset, spec.task),
            TrainConfig(epochs=epochs, image_size=image_size, batch=batch, device=device, seed=seed),
        )
    finally:
        stop_heartbeat.set()
    progress.update(1.0, stage="Done", detail="обучение завершено", indeterminate=False, force=True)
    return {
        "model_id": spec.id,
        "run_dir": str(run.directory),
        "best": str(run.best_artifacts.checkpoint),
        "last": str(run.last_artifacts.checkpoint),
        "metrics": _metrics(run.metrics),
        "elapsed_s": round(time.monotonic() - started, 1),
        "epochs": epochs,
        "device": device,
    }


def _collect_images(source: str | None) -> list[Path]:
    if not source:
        raise ValueError("Не выбран источник изображений для замера FPS")
    path = Path(source).expanduser()
    if path.is_file() and path.suffix.lower() in {".txt", ".lst"}:
        from scripts.benchmark.core import select_images

        return [Path(p) for p in select_images(path)]
    if path.is_dir():
        files = sorted(p for p in path.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
        if not files:
            raise FileNotFoundError(f"В каталоге нет изображений: {path}")
        return files[:MAX_IMAGES]
    if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
        return [path]
    raise FileNotFoundError(f"Источник изображений не найден или не подходит: {path}")


def _read_images(paths: list[Path]):
    import numpy as np
    from PIL import Image

    arrays = []
    for path in paths:
        with Image.open(path) as image:
            arrays.append(np.asarray(image.convert("RGB"))[..., ::-1].copy())
    return arrays


def _resolve_weights(spec, progress: Progress):
    """Обученные веса приоритетнее предобученных; скачивание — последний вариант."""
    from scripts import common as cmn
    from scripts.artifacts import trained_artifacts
    from scripts.backends import get_backend
    from scripts.contracts import ModelArtifacts
    from scripts.artifacts import resolve_artifacts

    trained = trained_artifacts(spec)
    if trained is not None:
        return resolve_artifacts(spec, trained), "trained"
    if spec.checkpoint:
        candidate = cmn.ORIGINAL_WEIGHTS_DIR / spec.checkpoint
        if candidate.is_file() and candidate.stat().st_size:
            return resolve_artifacts(spec, ModelArtifacts(candidate)), "pretrained"
    progress.update(
        0.05,
        stage="Weights",
        detail=f"скачивание {spec.checkpoint or 'предобученных весов'}",
        indeterminate=True,
        force=True,
    )
    downloaded = get_backend(spec).download(spec)
    return resolve_artifacts(spec, downloaded), "downloaded"


def measure_fps(payload: dict, progress: Progress, tap) -> dict:
    from scripts.benchmark.core import BenchmarkConfig, DeviceMetrics, measure_run
    from scripts.workflows import load_model

    config = payload.get("config") or {}
    spec = _spec(payload["model_id"])
    reason = spec.unavailable_reason("predict")
    if reason:
        raise RuntimeError(f"{spec.id}: {reason}")

    images = _collect_images(config.get("images"))
    duration = float(config.get("duration_s") or 10)
    warmup = int(config.get("warmup_frames") or 10)
    device = str(config.get("device") or "cpu")
    if duration <= 0 or warmup < 1:
        raise ValueError("duration_s must be positive and warmup_frames at least 1")

    progress.update(0.02, stage="Images", detail=f"{len(images)} изображений", indeterminate=True, force=True)
    arrays = _read_images(images)
    artifacts, weights_kind = _resolve_weights(spec, progress)

    progress.update(0.08, stage="Loading", detail=f"устройство {device}", indeterminate=True, force=True)
    metrics = DeviceMetrics(device)
    predictor = load_model(spec.id, artifacts, device=metrics.device)

    progress.update(0.12, stage="Warmup", detail=f"{warmup} кадров прогрева", indeterminate=True, force=True)
    benchmark = BenchmarkConfig(
        warmup_frames=warmup,
        duration_s=duration,
        input_rates=(),
        direct=True,
        stream=False,
    )
    timer = {"stop": None}

    def on_measurement_start() -> None:
        stop = threading.Event()

        def report() -> None:
            began = time.monotonic()
            while not stop.wait(0.5):
                elapsed = time.monotonic() - began
                progress.update(
                    0.14 + 0.84 * min(elapsed / duration, 1.0),
                    stage="Measuring",
                    detail=f"{elapsed:.0f} с из {duration:g} с",
                    indeterminate=False,
                )

        threading.Thread(target=report, daemon=True, name="fps-progress").start()
        timer["stop"] = stop

    try:
        run = measure_run(
            predictor,
            arrays,
            metrics,
            benchmark,
            input_fps=None,
            options={},
            on_measurement_start=on_measurement_start,
        )
    finally:
        if timer["stop"] is not None:
            timer["stop"].set()

    summary = run["summary"]
    progress.update(1.0, stage="Done", detail="замер завершён", indeterminate=False, force=True)
    result = {
        "model_id": spec.id,
        "device": metrics.device,
        "weights": str(artifacts.checkpoint),
        "weights_kind": weights_kind,
        "image_count": len(arrays),
        "fps": _number(summary.get("processing_fps"), 3),
        "frames": summary.get("processed"),
        "elapsed_s": _number(summary.get("elapsed_s"), 2),
        "mean_ms": _number(summary.get("prediction_ms_mean"), 2),
        "median_ms": _number(summary.get("prediction_ms_median"), 2),
        "p95_ms": _number(summary.get("prediction_ms_p95"), 2),
        "p99_ms": _number(summary.get("prediction_ms_p99"), 2),
        "duration_s": duration,
        "mode": run.get("mode"),
    }
    _remember_fps(spec.id, result)
    return result


def run(payload: dict, progress: Progress, tap) -> dict:
    action = payload.get("action")
    if action == "train":
        return train(payload, progress, tap)
    if action == "fps":
        return measure_fps(payload, progress, tap)
    raise ValueError(f"Unknown action: {action!r}")

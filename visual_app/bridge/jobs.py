"""Задачи моста: обучение одной модели, замер FPS и пробный инференс.

Логика повторяет ноутбучные сценарии, но запускается по одной модели, чтобы
интерфейс мог показывать прогресс и ошибки отдельно для каждой строки.
"""
from __future__ import annotations

import json
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

from events import Progress, training_parser
from providers import blocker as provider_blocker

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
MAX_IMAGES = 32
# Последний замер FPS по каждой модели: приложение показывает его на вкладке
# «Модели», а замеры из разных запусков переживают перезапуск интерфейса.
FPS_RESULTS = Path(__file__).resolve().parent.parent / "fps_results.json"
# История замеров: страница просмотра модели рисует по ней график FPS.
FPS_HISTORY_LIMIT = 20
# Инференс считается при минимальном пороге, а интерфейс фильтрует детекции
# ползунком. Так порог меняется без повторного запуска модели.
PREDICT_MIN_CONF = 0.01
DETECTION_LIMIT = 300
# Контуры масок передаются в интерфейс, который сам рисует их поверх кадра;
# файлы предсказаний на диск не пишутся.
MASK_POINT_LIMIT = 240


def _spec(model_id: str):
    from scripts import common as cmn

    spec = cmn.MODELS_REGESTRY.get(model_id)
    if spec is None:
        raise KeyError(f"Model {model_id!r} is not in MODELS_REGESTRY")
    return spec


def unavailable_reason(spec, operation: str) -> str | None:
    """Причина недоступности: ограничение реестра или отсутствующий провайдер."""
    return spec.unavailable_reason(operation) or provider_blocker(spec)


def _number(value, digits: int = 4):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number or number in (float("inf"), float("-inf")):
        return None
    return round(number, digits)


class MpsMetrics:
    """Замена DeviceMetrics для Apple MPS: CUDA-счётчиков там нет.

    Интерфейс совпадает с тем, что ожидает `measure_run`: поля `torch` и
    `device`, методы `synchronize`, `reset` и `memory`.
    """

    def __init__(self) -> None:
        import torch

        self.torch = torch
        self.device = "mps"
        self.cuda = False

    def synchronize(self) -> None:
        self.torch.mps.synchronize()

    def reset(self) -> None:
        self.synchronize()

    def memory(self, peak: bool = False) -> dict:
        return {"cuda_allocated_bytes": None, "cuda_reserved_bytes": None}


def _device_metrics(device: str):
    """Синхронизация выбранного устройства для замера FPS."""
    if str(device).strip().lower() == "mps":
        return MpsMetrics()
    from scripts.benchmark.core import DeviceMetrics

    return DeviceMetrics(device)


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


def _fps_point(result: dict) -> dict | None:
    """Один замер в том виде, в котором он хранится в истории."""
    fps = result.get("fps")
    if not isinstance(fps, (int, float)) or fps != fps or fps <= 0:
        return None
    point = {
        "fps": float(fps),
        "device": result.get("device") or "",
        "mode": result.get("mode") or "",
        "weights_kind": result.get("weights_kind") or "",
        "measured_at": result.get("measured_at")
        or datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    for name in ("median_ms", "p95_ms", "mean_ms", "elapsed_s", "duration_s"):
        value = result.get(name)
        if isinstance(value, (int, float)) and value == value:
            point[name] = float(value)
    for name in ("image_count", "frames"):
        value = result.get(name)
        if isinstance(value, int) and not isinstance(value, bool):
            point[name] = value
    return point


def _remember_fps(model_id: str, result: dict) -> None:
    """Сохраняет замер в историю, чтобы вкладка «Модели» и просмотр показывали FPS."""
    point = _fps_point(result)
    if point is None:
        return
    entries: dict = {}
    try:
        raw = json.loads(FPS_RESULTS.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            entries = raw
    except (OSError, ValueError):
        entries = {}
    record = entries.get(model_id)
    record = record if isinstance(record, dict) else {}
    history = record.get("history")
    history = list(history) if isinstance(history, list) else []
    if not history:
        # Файл старого формата: единственный замер становится первым в истории.
        previous = _fps_point(record) if isinstance(record.get("fps"), (int, float)) else None
        if previous is not None:
            history.append(previous)
    history = [item for item in history if isinstance(item, dict)]
    history.append(point)
    entries[model_id] = {**point, "history": history[-FPS_HISTORY_LIMIT:]}
    try:
        FPS_RESULTS.parent.mkdir(parents=True, exist_ok=True)
        temporary = FPS_RESULTS.with_suffix(".json.tmp")
        temporary.write_text(
            json.dumps(entries, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        temporary.replace(FPS_RESULTS)
    except OSError as error:
        # История замеров не превращает успешный замер в ошибку, но и молчать
        # о потере точки нельзя: stderr уходит в журнал задачи (`FileLog`).
        print(
            f"visual_app: не удалось сохранить {FPS_RESULTS}: {error}",
            file=sys.stderr,
        )


def train(payload: dict, progress: Progress, tap) -> dict:
    from scripts import common as cmn
    from scripts.backends import get_backend
    from scripts.contracts import DatasetSpec, TrainConfig

    config = payload.get("config") or {}
    spec = _spec(payload["model_id"])
    reason = unavailable_reason(spec, "train")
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
    from scripts.artifacts import ready, resolve_artifacts, trained_artifacts
    from scripts.backends import get_backend
    from scripts.contracts import ModelArtifacts

    trained = trained_artifacts(spec)
    if trained is not None:
        return resolve_artifacts(spec, trained), "trained"
    if spec.checkpoint:
        candidate = cmn.ORIGINAL_WEIGHTS_DIR / spec.checkpoint
        if candidate.is_file() and candidate.stat().st_size:
            artifacts = resolve_artifacts(spec, ModelArtifacts(candidate))
            if ready(artifacts):
                return artifacts, "pretrained"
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
    from scripts.benchmark.core import BenchmarkConfig, measure_run
    from scripts.workflows import load_model

    config = payload.get("config") or {}
    spec = _spec(payload["model_id"])
    reason = unavailable_reason(spec, "predict")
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
    metrics = _device_metrics(device)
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


def _simplify_polygon(points, limit: int = MASK_POINT_LIMIT) -> list[list[float]]:
    """Контур маски в координатах исходного кадра, сжатый до `limit` точек."""
    import numpy as np

    array = np.asarray(points, dtype=float).reshape(-1, 2)
    array = array[np.isfinite(array).all(axis=1)]
    if len(array) < 3:
        return []
    if len(array) > limit:
        step = int(np.ceil(len(array) / limit))
        array = array[::step]
    return [[round(float(x), 1), round(float(y), 1)] for x, y in array]


def _mask_polygons(prediction, count: int, indices=None):
    """Внешние контуры масок для выбранных детекций в исходных координатах.

    Ultralytics уже хранит упрощённые контуры (`masks.xy`). Для провайдеров,
    которые отдают только бинарные маски (RF-DETR), контур извлекается через
    OpenCV; без него детекции остаются, но без заливки маски.
    """
    if count == 0:
        return None
    masks = getattr(prediction, "masks", None)
    if masks is None:
        return None
    selected = list(range(count)) if indices is None else list(indices)

    native = getattr(prediction, "native", None)
    native_masks = getattr(native, "masks", None) if native is not None else None
    contours = getattr(native_masks, "xy", None)
    if contours is not None:
        items = list(contours)
        if all(index < len(items) for index in selected):
            return [_simplify_polygon(items[index]) for index in selected]

    try:
        import cv2
        import numpy as np
    except ImportError:
        return None
    array = np.asarray(masks)
    if array.ndim != 3 or any(index >= len(array) for index in selected):
        return None
    polygons = []
    for index in selected:
        mask = array[index].astype(np.uint8) * 255
        found, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not found:
            polygons.append([])
            continue
        contour = max(found, key=cv2.contourArea)
        epsilon = 0.002 * cv2.arcLength(contour, True)
        contour = cv2.approxPolyDP(contour, epsilon, True).reshape(-1, 2)
        polygons.append(_simplify_polygon(contour))
    return polygons


def _annotation_payload(prediction, limit: int = DETECTION_LIMIT) -> list[dict]:
    """Детекции в координатах исходного изображения для интерфейса.

    Возвращаются все детекции до `limit` включительно по убыванию score:
    выбранный в интерфейсе порог только скрывает часть из них, поэтому
    повторный запуск модели при движении ползунка не нужен.
    """
    import numpy as np

    boxes = np.asarray(prediction.boxes_xyxy, dtype=float).reshape(-1, 4)
    scores = np.asarray(prediction.scores, dtype=float).reshape(-1)
    class_ids = prediction.class_ids
    class_ids = None if class_ids is None else np.asarray(class_ids).reshape(-1)
    names = prediction.names or {}
    detections = []
    for index, box in enumerate(boxes):
        score = float(scores[index]) if index < len(scores) else 0.0
        class_id = -1
        label = ""
        if class_ids is not None and index < len(class_ids):
            class_id = int(class_ids[index])
            label = str(names.get(class_id, ""))
        detections.append(
            {
                "order": index,
                "class_id": class_id,
                "label": label or (str(class_id) if class_id >= 0 else "object"),
                "score": round(score, 4),
                "box": [round(float(value), 2) for value in box],
            }
        )

    detections.sort(key=lambda item: item["score"], reverse=True)
    detections = detections[:limit]
    indices = [item.pop("order") for item in detections]
    polygons = _mask_polygons(prediction, len(detections), indices)
    for index, detection in enumerate(detections):
        detection["mask"] = (
            polygons[index] if polygons is not None and index < len(polygons) else []
        )
    return detections


def predict(payload: dict, progress: Progress, tap) -> dict:
    """Инференс на одном кадре: детекции и контуры масок без записи на диск."""
    from scripts.workflows import load_model

    config = payload.get("config") or {}
    spec = _spec(payload["model_id"])
    reason = unavailable_reason(spec, "predict")
    if reason:
        raise RuntimeError(f"{spec.id}: {reason}")
    if spec.task == "prompt_segment":
        raise RuntimeError(
            f"{spec.id}: prompt-based models need points, boxes or text, not a plain image"
        )
    source = str(config.get("image") or "").strip()
    if not source:
        raise ValueError("Не выбрано изображение для инференса")
    image = Path(source).expanduser()
    if not image.is_file() or image.suffix.lower() not in IMAGE_SUFFIXES:
        raise FileNotFoundError(f"Изображение не найдено или не подходит: {image}")
    # Фиксированный минимальный порог: ползунок в интерфейсе только фильтрует
    # уже полученные детекции и не перезапускает модель.
    conf = PREDICT_MIN_CONF
    device = str(config.get("device") or "cpu")

    progress.update(0.05, stage="Image", detail=image.name, indeterminate=True, force=True)
    array = _read_images([image])[0]
    artifacts, weights_kind = _resolve_weights(spec, progress)
    progress.update(
        0.25,
        stage="Loading",
        detail=f"устройство {device}",
        indeterminate=True,
        force=True,
    )
    predictor = load_model(spec.id, artifacts, device=device)
    progress.update(0.45, stage="Predicting", detail=image.name, indeterminate=True, force=True)
    started = time.monotonic()
    predictions = predictor.predict(array, conf=conf)
    elapsed = time.monotonic() - started
    if not predictions:
        raise RuntimeError(f"{spec.id}: провайдер не вернул предсказаний")
    prediction = predictions[0]
    detections = _annotation_payload(prediction)
    height, width = array.shape[:2]

    progress.update(1.0, stage="Done", detail="инференс завершён", indeterminate=False, force=True)
    return {
        "model_id": spec.id,
        "image": str(image),
        "image_width": int(width),
        "image_height": int(height),
        "count": len(detections),
        "detections": detections,
        "conf": conf,
        "min_conf": conf,
        "device": device,
        "weights": str(artifacts.checkpoint),
        "weights_kind": weights_kind,
        "elapsed_s": round(elapsed, 3),
    }


def run(payload: dict, progress: Progress, tap) -> dict:
    action = payload.get("action")
    if action == "train":
        return train(payload, progress, tap)
    if action == "fps":
        return measure_fps(payload, progress, tap)
    if action == "predict":
        return predict(payload, progress, tap)
    raise ValueError(f"Unknown action: {action!r}")

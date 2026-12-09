"""Точка входа моста между приложением visual_app и пайплайном исследования.

Подкоманды:
    discovery  — JSON-описание реестра моделей и окружения (в stdout);
    devices    — доступные устройства вычислений без импорта реестра;
    run        — одна задача (обучение, замер FPS или инференс); запрос
                 читается из stdin, ход выполнения передаётся JSONL-событиями
                 в stdout;
    figure     — публикационная PNG-фигура (matplotlib); запрос читается из
                 stdin или файла, в stdout печатается один JSON-объект.
"""
from __future__ import annotations

import argparse
import csv
import importlib.metadata
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

BRIDGE_DIR = Path(__file__).resolve().parent
APP_DIR = BRIDGE_DIR.parent
ROOT = APP_DIR.parent
NOTEBOOKS_DIR = ROOT / "manual_notebooks"
if str(NOTEBOOKS_DIR) not in sys.path:
    sys.path.insert(0, str(NOTEBOOKS_DIR))
if str(BRIDGE_DIR) not in sys.path:
    sys.path.insert(0, str(BRIDGE_DIR))

from providers import blocker as provider_blocker  # noqa: E402

_VERSION_PACKAGES = ("torch", "ultralytics", "rfdetr", "mmdet", "numpy", "psutil", "Pillow",
                     "tensorboard", "faster-coco-eval", "timm", "omegaconf", "segment-anything")
# Последние замеры FPS, сохранённые bridge/jobs.py, показываются на вкладке «Модели».
FPS_RESULTS = APP_DIR / "fps_results.json"
# См. `apply_mps_allocator_tuning`: 0.8 × recommended меньше предела Metal
# (≈ 1.0 × recommended), поэтому давление памяти включается до отказа драйвера.
MPS_LOW_WATERMARK_RATIO = "0.8"


def _package_versions() -> dict:
    versions = {}
    for name in _VERSION_PACKAGES:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def _exists(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0


def _read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _finite(value) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number or number in (float("inf"), float("-inf")):
        return None
    return number


def _metric_score(key: str, task: str) -> int | None:
    """Приоритет метрик: mAP50-95 важнее mAP50, маски — для сегментации, mIoU — для семантики."""
    low = key.lower()
    if task == "semantic" and "miou" in low:
        # Семантическая модель оценивается по пикселям: mIoU — основная метрика.
        return 50
    if "map" not in low:
        return None
    if "50-95" in low or "50_95" in low or low.rstrip(".) ").endswith("map"):
        # COCO-метрика «mAP» без суффикса уже усреднена по IoU 0.50:0.95.
        score = 40
    elif "map50" in low or "map_50" in low:
        score = 20
    elif "map75" in low or "map_75" in low:
        score = 5
    else:
        score = 10
    mask = "(m)" in low or "segm" in low or "mask" in low
    if task == "segment":
        score += 8 if mask else 0
    elif mask:
        score -= 12
    if "ema" in low:
        # Регулярная метрика важнее сглаженной EMA при прочих равных.
        score -= 1
    return score


def _metric_label(key: str) -> str:
    low = key.lower()
    if "miou" in low:
        return "mIoU"
    mask = "(m)" in low or "segm" in low or "mask" in low
    if "50-95" in low or "50_95" in low:
        base = "mAP50-95"
    elif "map75" in low or "map_75" in low:
        base = "mAP75"
    elif "map50" in low or "map_50" in low:
        base = "mAP50"
    else:
        base = "mAP"
    return f"{base}(M)" if mask else base


def _pick_metric(metrics, task: str) -> tuple[str, float] | None:
    if not isinstance(metrics, dict):
        return None
    scored = []
    for key, value in metrics.items():
        number = _finite(value)
        if number is None:
            continue
        score = _metric_score(str(key), task)
        if score is None:
            continue
        scored.append((score, str(key), number))
    if not scored:
        return None
    scored.sort(key=lambda item: (-item[0], item[1]))
    _, key, number = scored[0]
    return _metric_label(key), number


# Сколько запусков и точек кривых отдавать discovery: страница просмотра
# показывает историю, но описание реестра не должно разрастаться бесконечно.
RUN_LIMIT = 12
HISTORY_POINT_LIMIT = 240
SERIES_LIMIT = 16
FPS_HISTORY_LIMIT = 20


def _series_label(key: str) -> str:
    """Читаемая подпись колонки results.csv без потери раздела train/val."""
    label = str(key).strip()
    if label.startswith("metrics/"):
        label = label[len("metrics/"):]
    else:
        label = label.replace("/", " · ")
    return label.replace("_", " ")


def _read_history(directory: Path) -> dict:
    """Кривые обучения из results.csv (Ultralytics) или metrics.csv (RF-DETR).

    Провайдеры пишут разные наборы колонок, поэтому берётся первый подходящий
    CSV с числовыми колонками. Пропуски заполняются предыдущим значением,
    чтобы точки можно было нарисовать по номеру эпохи без сдвига.
    """
    empty = {"epochs": [], "series": []}
    candidates = [directory / "results.csv", directory / "metrics.csv"]
    candidates.extend(sorted(directory.rglob("metrics.csv")))
    seen = set()
    for path in candidates:
        if path in seen or not path.is_file():
            continue
        seen.add(path)
        try:
            with path.open(newline="", encoding="utf-8") as source:
                rows = list(csv.DictReader(source))
        except (OSError, ValueError, csv.Error):
            continue
        if not rows:
            continue
        columns = [str(name).strip() for name in rows[0] if name]
        if len(columns) < 2:
            continue
        rows = rows[:HISTORY_POINT_LIMIT]
        epoch_key = next(
            (name for name in columns if name.lower() in {"epoch", "step", "iteration"}),
            None,
        )
        epochs = []
        for index, row in enumerate(rows):
            number = _finite(row.get(epoch_key)) if epoch_key else None
            if number is not None and float(number).is_integer():
                epochs.append(int(number))
            else:
                epochs.append(index + 1)
        series = []
        for column in columns:
            if column == epoch_key:
                continue
            values: list[float | None] = []
            last = None
            for row in rows:
                number = _finite(row.get(column))
                if number is not None:
                    last = number
                values.append(last)
            known = [value for value in values if value is not None]
            if len(known) < 2:
                continue
            first = known[0]
            filled = [round(first if value is None else value, 6) for value in values]
            series.append({"label": _series_label(column), "values": filled})
        if not series:
            continue
        return {"epochs": epochs, "series": series[:SERIES_LIMIT]}
    return empty


def _display_metrics(metrics) -> dict:
    """Понятные метрики запуска: mAP с разбивкой на рамки и маски, precision/recall."""
    if not isinstance(metrics, dict):
        return {}
    displayed = {}
    for key, value in metrics.items():
        number = _finite(value)
        if number is None:
            continue
        low = str(key).lower()
        if "map" in low:
            label = _metric_label(str(key))
        elif "miou" in low:
            label = "mIoU"
        elif "pixel_acc" in low:
            label = "pixel acc"
        elif "precision" in low:
            label = "precision"
        elif "recall" in low:
            label = "recall"
        elif "fitness" in low:
            label = "fitness"
        else:
            continue
        displayed.setdefault(label, round(number, 5))
    return displayed


def _run_config(record: dict) -> dict:
    """Запрошенные параметры прогона в общем виде для карточки запуска."""
    requested = record.get("requested_config")
    if not isinstance(requested, dict):
        requested = record.get("requested")
    if not isinstance(requested, dict):
        requested = {}
    effective = record.get("effective_config")
    if not isinstance(effective, dict):
        effective = {}

    def pick(*names):
        for source in (requested, effective):
            for name in names:
                value = source.get(name)
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    continue
                return int(value)
        return None

    device = requested.get("device") or effective.get("device") or ""
    return {
        "epochs": pick("epochs", "max_epochs"),
        "image_size": pick("imgsz", "resolution", "image_size", "input_size"),
        "batch": pick("batch", "batch_size"),
        "device": str(device),
    }


def _manifest_model_id(record: dict) -> str | None:
    model = record.get("model")
    if isinstance(model, dict):
        identifier = model.get("id")
    else:
        identifier = record.get("model_id")
    return str(identifier) if identifier else None


def _run_entry(spec, directory: Path):
    """Описание одного каталога запуска; чужие модели пропускаются.

    Возвращает (время изменения, словарь) — сортировка идёт по манифесту,
    поэтому запуск без манифеста остаётся в конце, но не пропадает.
    """
    manifest = directory / "manifest.json"
    record = _read_json(manifest)
    if not isinstance(record, dict):
        record = {}
    identifier = _manifest_model_id(record)
    if identifier is not None and identifier != spec.id:
        return None
    try:
        modified = manifest.stat().st_mtime
    except OSError:
        try:
            modified = directory.stat().st_mtime
        except OSError:
            return None
    raw_metrics = record.get("metrics")
    picked = _pick_metric(raw_metrics, spec.task)
    history = _read_history(directory)
    entry = {
        "name": directory.name,
        "status": str(record.get("status") or "unknown"),
        "modified": datetime.fromtimestamp(modified, timezone.utc).isoformat(timespec="seconds"),
        "directory": str(directory),
        "metric": (
            {"label": picked[0], "value": round(picked[1], 5), "run": directory.name}
            if picked is not None
            else None
        ),
        "metrics": _display_metrics(raw_metrics),
        "config": _run_config(record),
        "epoch_labels": history["epochs"],
        "history": history["series"],
    }
    return modified, entry


def _training_runs(spec, cmn) -> list[dict]:
    """Последние запуски модели, новые первыми."""
    runs = Path(cmn.RUNS_DIR)
    if not runs.is_dir():
        return []
    entries = []
    for directory in runs.glob(f"{spec.id}-*"):
        if not directory.is_dir():
            continue
        found = _run_entry(spec, directory)
        if found is not None:
            entries.append(found)
    entries.sort(key=lambda item: item[0], reverse=True)
    return [entry for _, entry in entries[:RUN_LIMIT]]


def _training_metric(spec, cmn) -> dict | None:
    """Единственная метрика последнего успешного обучения модели.

    Источник — manifest.json каталога запуска в RUNS_DIR: файл хранит
    провенанс, поэтому метрика не берётся из постороннего прогона.
    """
    for run in _training_runs(spec, cmn):
        if run["status"] == "complete" and run["metric"] is not None:
            return run["metric"]
    return None


def _fps_point(value) -> dict | None:
    if not isinstance(value, dict):
        return None
    fps = _finite(value.get("fps"))
    if fps is None or fps <= 0:
        return None
    point = {
        "fps": round(fps, 1),
        "device": str(value.get("device") or ""),
        "mode": str(value.get("mode") or ""),
        "weights_kind": str(value.get("weights_kind") or ""),
        "measured_at": str(value.get("measured_at") or ""),
    }
    for name in ("median_ms", "p95_ms", "mean_ms"):
        number = _finite(value.get(name))
        if number is not None:
            point[name] = round(number, 2)
    for name in ("image_count", "frames"):
        number = _finite(value.get(name))
        if number is not None:
            point[name] = int(number)
    return point


def _fps_entries() -> dict:
    """Последний замер и история замеров по каждой модели.

    Старый файл без history читается как один замер, поэтому совместимость
    с уже сохранёнными результатами сохраняется.
    """
    raw = _read_json(FPS_RESULTS)
    if not isinstance(raw, dict):
        return {}
    entries = {}
    for model_id, value in raw.items():
        point = _fps_point(value)
        if point is None:
            continue
        history = []
        stored = value.get("history") if isinstance(value, dict) else None
        if isinstance(stored, list):
            for item in stored:
                saved = _fps_point(item)
                if saved is not None:
                    history.append(saved)
        if not history:
            history = [point]
        elif history[-1] != point:
            history.append(point)
        entries[str(model_id)] = {**point, "history": history[-FPS_HISTORY_LIMIT:]}
    return entries


def _model_entry(spec, cmn, fps_entries: dict) -> dict:
    from scripts.artifacts import trained_artifacts

    try:
        trained = trained_artifacts(spec)
    except Exception:
        trained = None
    pretrained = cmn.ORIGINAL_WEIGHTS_DIR / spec.checkpoint if spec.checkpoint else None
    runs = _training_runs(spec, cmn)
    metric = next(
        (
            run["metric"]
            for run in runs
            if run["status"] == "complete" and run["metric"] is not None
        ),
        None,
    )
    # Адаптер может быть недоступен в выбранном интерпретаторе: тогда модель
    # не запускается, даже если реестр заявляет операцию.
    missing = provider_blocker(spec)
    train_blocker = spec.unavailable_reason("train") or missing
    predict_blocker = spec.unavailable_reason("predict") or missing
    return {
        "id": spec.id,
        "backend": spec.backend,
        "task": spec.task,
        "checkpoint": spec.checkpoint,
        "note": spec.note,
        "trainable": train_blocker is None,
        "predictable": predict_blocker is None,
        "trained": trained is not None,
        "trained_path": str(trained.checkpoint) if trained is not None else None,
        "pretrained": bool(pretrained is not None and _exists(pretrained)),
        "train_blocker": train_blocker,
        "predict_blocker": predict_blocker,
        "metric": metric,
        "fps": fps_entries.get(spec.id),
        # Полная история нужна странице просмотра модели; карточка берёт
        # из неё только последние metric и fps.
        "runs": runs,
    }


def discovery() -> dict:
    from scripts import common as cmn

    dataset = Path(cmn.DATA_YAML)
    images_list = Path(cmn.DATASET_PATH) / "val.txt"
    fps_entries = _fps_entries()
    return {
        "root": str(cmn.ROOT),
        "bridge": str(BRIDGE_DIR),
        "python": sys.executable,
        "python_version": sys.version.split()[0],
        "packages": _package_versions(),
        "dataset": str(dataset),
        "dataset_exists": dataset.is_file(),
        "images_list": str(images_list) if images_list.is_file() else None,
        "images_dir": str(Path(cmn.DATASET_PATH) / "valid" / "images"),
        "weights_dir": str(cmn.ORIGINAL_WEIGHTS_DIR),
        "trained_dir": str(cmn.TRAINED_WEIGHTS_DIR),
        "runs_dir": str(cmn.RUNS_DIR),
        "models": [_model_entry(spec, cmn, fps_entries) for spec in cmn.MODELS_REGESTRY.values()],
    }


def devices() -> dict:
    """Список устройств, которые принимают задачи обучения и замера.

    Перечисление CUDA требует torch, поэтому оно вынесено в отдельную
    подкоманду: discovery реестра не должен импортировать SDK провайдеров.
    """
    entries = [{"id": "cpu", "name": "CPU", "kind": "cpu"}]
    error = None
    cuda = False
    try:
        import torch

        if torch.cuda.is_available():
            for index in range(torch.cuda.device_count()):
                try:
                    name = torch.cuda.get_device_name(index)
                except Exception:
                    name = "CUDA"
                entries.append({"id": f"cuda:{index}", "name": str(name), "kind": "cuda"})
            cuda = any(entry["kind"] == "cuda" for entry in entries)
        # Apple MPS: torch.device("mps") принимают обучение и инференс. В список
        # он попадает после CUDA и CPU, а порядок по мощности задаёт интерфейс.
        backends = getattr(torch, "backends", None)
        mps = getattr(backends, "mps", None)
        if mps is not None and getattr(mps, "is_available", lambda: False)():
            entries.append({"id": "mps", "name": "Apple MPS", "kind": "mps"})
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    return {"devices": entries, "cuda": cuda, "error": error}


def apply_mps_allocator_tuning(payload: dict) -> str | None:
    """Понижает low watermark MPS-аллокатора до первого тензора на `mps`.

    PyTorch включает режим давления на память только после low watermark, а на
    Apple Silicon он по умолчанию равен 1.4 × ``recommendedMaxWorkingSetSize``
    (у 8 ГиБ M3 это 7.5 ГиБ при пределе Metal 5.3 ГиБ), поэтому аллокатор
    успевает запросить лишнюю гигабайтную кучу и печатает «Insufficient Memory
    … kIOGPUCommandBufferCallbackErrorOutOfMemory», а весь command buffer
    (шаг обучения) пропускается. Значение 0.8 включает правые кучи и adaptive
    commit до предела Metal.

    Переменная читается при инициализации аллокатора, а не при импорте torch,
    поэтому выставлять её нужно до первого касания устройства. Значение из
    окружения не переопределяется: пользователь мог настроить его сам.
    Возвращает применённое значение или None, если настройка не нужна.
    """
    config = payload.get("config") or {}
    device = str(config.get("device") or "")
    if not device.startswith("mps"):
        return None
    if os.environ.get("PYTORCH_MPS_LOW_WATERMARK_RATIO"):
        return None
    os.environ["PYTORCH_MPS_LOW_WATERMARK_RATIO"] = MPS_LOW_WATERMARK_RATIO
    return MPS_LOW_WATERMARK_RATIO


def _read_request(source: str) -> dict:
    if source == "-":
        raw = sys.stdin.read()
    else:
        raw = Path(source).read_text(encoding="utf-8")
    payload = json.loads(raw)
    if not isinstance(payload, dict) or "action" not in payload or "model_id" not in payload:
        raise ValueError("Запрос должен содержать поля action и model_id")
    return payload


def execute(payload: dict) -> int:
    # До импорта SDK: значение читает MPS-аллокатор при первой аллокации.
    mps_watermark = apply_mps_allocator_tuning(payload)
    import jobs
    from events import (
        EventChannel,
        FileLog,
        LogTap,
        Progress,
        describe_failure,
        job_log_path,
    )

    channel = EventChannel()
    tap = LogTap(channel)
    # Журнал задачи пишет сам мост: хвост вывода библиотек должен дожить до
    # диска, даже если интерпретатор упадёт до отправки события об ошибке.
    job_log = FileLog.open(job_log_path(payload))
    if job_log is not None:
        tap.sink = job_log.library
        job_log.write(
            "INFO",
            f"старт {payload.get('action')}:{payload.get('model_id')}, процесс {os.getpid()}",
        )
        job_log.block("запрос", json.dumps(payload, ensure_ascii=False, indent=2))
        if mps_watermark is not None:
            job_log.write(
                "INFO",
                f"MPS: low watermark {mps_watermark} × recommended — "
                "давление памяти включается до отказа Metal",
            )
    tap.start()
    progress = Progress(channel, on_step=(job_log.note if job_log is not None else None))
    channel.emit("ready", action=payload["action"], model_id=payload["model_id"])
    progress.update(0.0, stage="Starting", detail="подготовка процесса", indeterminate=True, force=True)
    try:
        result = jobs.run(payload, progress, tap)
    except BaseException as exc:  # задача сообщает о любой ошибке, а не падает молча
        # Буферизованный вывод библиотек дописывается в трубу только после сброса;
        # короткая пауза позволяет наблюдателю забрать последние строки в хвост.
        for stream in (sys.stdout, sys.stderr):
            try:
                stream.flush()
            except Exception:
                pass
        time.sleep(0.3)
        failure = describe_failure(
            exc, tap, job_log.path if job_log is not None else None
        )
        if job_log is not None:
            job_log.write("ERROR", failure["message"])
            if failure["traceback"].strip():
                job_log.block("трейсбек", failure["traceback"])
            if failure["log"]:
                job_log.block("хвост вывода", "\n".join(failure["log"]))
            job_log.write("ERROR", "итог: ошибка")
            job_log.close()
        channel.emit("error", **failure)
        channel.close()
        return 1
    if job_log is not None:
        # В результате инференса все рамки и контуры: в журнал только начало.
        job_log.block("результат", json.dumps(result, ensure_ascii=False)[:4000])
        job_log.write("INFO", "итог: успех")
        job_log.close()
    channel.emit("result", ok=True, result=result)
    channel.close()
    return 0


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Мост visual_app")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("discovery", help="описание реестра моделей")
    commands.add_parser("devices", help="доступные устройства вычислений")
    run_parser = commands.add_parser("run", help="выполнить одну задачу")
    run_parser.add_argument("--request", default="-", help="путь к JSON-запросу или - для stdin")
    figure_parser = commands.add_parser("figure", help="нарисовать публикационную фигуру")
    figure_parser.add_argument("--request", default="-", help="путь к JSON-запросу или - для stdin")
    arguments = parser.parse_args(argv)

    if arguments.command == "discovery":
        print(json.dumps(discovery(), ensure_ascii=False, indent=2))
        return 0
    if arguments.command == "devices":
        print(json.dumps(devices(), ensure_ascii=False, indent=2))
        return 0
    if arguments.command == "figure":
        if hasattr(sys.stderr, "reconfigure"):
            # Ошибки фигуры содержат русский текст; stderr по умолчанию
            # кодируется кодовой страницей консоли, а приложение ждёт UTF-8.
            sys.stderr.reconfigure(encoding="utf-8")
        try:
            raw = (
                sys.stdin.read()
                if arguments.request == "-"
                else Path(arguments.request).read_text(encoding="utf-8-sig")
            )
            import figures

            result = figures.render(json.loads(raw))
        except Exception as exc:
            print(
                json.dumps({"error": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False),
                file=sys.stderr,
            )
            return 1
        print(json.dumps(result, ensure_ascii=False))
        return 0
    try:
        payload = _read_request(arguments.request)
    except Exception as exc:
        print(json.dumps({"error": f"{type(exc).__name__}: {exc}"}), file=sys.stderr)
        return 2
    return execute(payload)


if __name__ == "__main__":
    sys.exit(main())

"""Точка входа моста между приложением visual_app и пайплайном исследования.

Подкоманды:
    discovery  — JSON-описание реестра моделей и окружения (в stdout);
    devices    — доступные устройства вычислений без импорта реестра;
    run        — одна задача (обучение или замер FPS); запрос читается из stdin,
                 ход выполнения передаётся JSONL-событиями в stdout.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import sys
import time
from pathlib import Path

BRIDGE_DIR = Path(__file__).resolve().parent
APP_DIR = BRIDGE_DIR.parent
ROOT = APP_DIR.parent
NOTEBOOKS_DIR = ROOT / "manual_notebooks"
if str(NOTEBOOKS_DIR) not in sys.path:
    sys.path.insert(0, str(NOTEBOOKS_DIR))

_VERSION_PACKAGES = ("torch", "ultralytics", "rfdetr", "mmdet", "numpy", "psutil", "Pillow")
# Последние замеры FPS, сохранённые bridge/jobs.py, показываются на вкладке «Модели».
FPS_RESULTS = APP_DIR / "fps_results.json"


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
    """Приоритет метрик: mAP50-95 важнее mAP50, маски — для сегментации."""
    low = key.lower()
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


def _training_metric(spec, cmn) -> dict | None:
    """Единственная метрика последнего успешного обучения модели.

    Источник — manifest.json каталога запуска в RUNS_DIR: файл хранит
    провенанс, поэтому метрика не берётся из постороннего прогона.
    """
    runs = Path(cmn.RUNS_DIR)
    if not runs.is_dir():
        return None
    manifests = []
    for directory in runs.glob(f"{spec.id}-*"):
        manifest = directory / "manifest.json"
        try:
            modified = manifest.stat().st_mtime
        except OSError:
            continue
        manifests.append((modified, manifest))
    manifests.sort(key=lambda item: item[0], reverse=True)
    for _, manifest in manifests:
        record = _read_json(manifest)
        if not isinstance(record, dict) or record.get("status") != "complete":
            continue
        model = record.get("model")
        identifier = model.get("id") if isinstance(model, dict) else record.get("model_id")
        if identifier != spec.id:
            continue
        picked = _pick_metric(record.get("metrics"), spec.task)
        if picked is None:
            continue
        label, value = picked
        return {"label": label, "value": round(value, 5), "run": manifest.parent.name}
    return None


def _fps_entries() -> dict:
    raw = _read_json(FPS_RESULTS)
    if not isinstance(raw, dict):
        return {}
    entries = {}
    for model_id, value in raw.items():
        if not isinstance(value, dict):
            continue
        fps = _finite(value.get("fps"))
        if fps is None or fps <= 0:
            continue
        entries[str(model_id)] = {
            "fps": round(fps, 1),
            "device": str(value.get("device") or ""),
            "mode": str(value.get("mode") or ""),
            "weights_kind": str(value.get("weights_kind") or ""),
            "measured_at": str(value.get("measured_at") or ""),
        }
    return entries


def _model_entry(spec, cmn, fps_entries: dict) -> dict:
    from scripts.artifacts import trained_artifacts

    try:
        trained = trained_artifacts(spec)
    except Exception:
        trained = None
    pretrained = cmn.ORIGINAL_WEIGHTS_DIR / spec.checkpoint if spec.checkpoint else None
    return {
        "id": spec.id,
        "backend": spec.backend,
        "task": spec.task,
        "checkpoint": spec.checkpoint,
        "note": spec.note,
        "trainable": spec.unavailable_reason("train") is None,
        "predictable": spec.unavailable_reason("predict") is None,
        "trained": trained is not None,
        "trained_path": str(trained.checkpoint) if trained is not None else None,
        "pretrained": bool(pretrained is not None and _exists(pretrained)),
        "train_blocker": spec.unavailable_reason("train"),
        "predict_blocker": spec.unavailable_reason("predict"),
        "metric": _training_metric(spec, cmn) if trained is not None else None,
        "fps": fps_entries.get(spec.id),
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
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    return {"devices": entries, "cuda": cuda, "error": error}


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
    import jobs
    from events import EventChannel, LogTap, Progress, describe_failure

    channel = EventChannel()
    tap = LogTap(channel)
    tap.start()
    progress = Progress(channel)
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
        failure = describe_failure(exc, tap)
        channel.emit("error", **failure)
        channel.close()
        return 1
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
    arguments = parser.parse_args(argv)

    if arguments.command == "discovery":
        print(json.dumps(discovery(), ensure_ascii=False, indent=2))
        return 0
    if arguments.command == "devices":
        print(json.dumps(devices(), ensure_ascii=False, indent=2))
        return 0
    try:
        payload = _read_request(arguments.request)
    except Exception as exc:
        print(json.dumps({"error": f"{type(exc).__name__}: {exc}"}), file=sys.stderr)
        return 2
    return execute(payload)


if __name__ == "__main__":
    sys.exit(main())

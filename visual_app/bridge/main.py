"""Точка входа моста между приложением visual_app и пайплайном исследования.

Подкоманды:
    discovery  — JSON-описание реестра моделей и окружения (в stdout);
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


def _model_entry(spec, cmn) -> dict:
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
    }


def discovery() -> dict:
    from scripts import common as cmn

    dataset = Path(cmn.DATA_YAML)
    images_list = Path(cmn.DATASET_PATH) / "val.txt"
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
        "models": [_model_entry(spec, cmn) for spec in cmn.MODELS_REGESTRY.values()],
    }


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
    run_parser = commands.add_parser("run", help="выполнить одну задачу")
    run_parser.add_argument("--request", default="-", help="путь к JSON-запросу или - для stdin")
    arguments = parser.parse_args(argv)

    if arguments.command == "discovery":
        print(json.dumps(discovery(), ensure_ascii=False, indent=2))
        return 0
    try:
        payload = _read_request(arguments.request)
    except Exception as exc:
        print(json.dumps({"error": f"{type(exc).__name__}: {exc}"}), file=sys.stderr)
        return 2
    return execute(payload)


if __name__ == "__main__":
    sys.exit(main())

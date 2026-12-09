"""Адаптер PIDNet-S: официальная модель и трёхклассовая семантика.

Код PIDNet выгружается из зафиксированного коммита; веса — проверенное
HF-зеркало официального Cityscapes-чекпоинта (авторские ссылки недоступны).
Обучение использует общий семантический цикл проекта на масках
«почва/табак/сорняк» и не запускает официальное расписание Cityscapes.
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from urllib.request import urlretrieve

from .. import common as cmn
from ..artifacts import ready, resolve_artifacts
from ..contracts import ModelArtifacts, UnsupportedOperation
from ..yolo_dataset import digest
from . import _vendor

CITYSCAPES_NAMES = (
    "road", "sidewalk", "building", "wall", "fence", "pole", "traffic light",
    "traffic sign", "vegetation", "terrain", "sky", "person", "rider", "car",
    "truck", "bus", "train", "motorcycle", "bicycle",
)


def _provider():
    try:
        _vendor.activate("pidnet")
        from models.pidnet import get_pred_model
    except ImportError as exc:
        raise ImportError(
            "PIDNet needs the pinned repository; install manual_notebooks/"
            "requirements-backends.txt and retry"
        ) from exc
    return SimpleNamespace(get_pred_model=get_pred_model)


def _require(spec, operation):
    if spec.backend != "pidnet":
        raise UnsupportedOperation(f"{spec.id}: only PIDNet models are supported")
    reason = spec.unavailable_reason(operation)
    if reason:
        raise UnsupportedOperation(f"{spec.id}: {reason}")
    if not spec.constructor or not spec.checkpoint or not spec.config:
        raise UnsupportedOperation(f"{spec.id}: constructor, checkpoint and config are required")
    for name in (spec.checkpoint, spec.config):
        if Path(name).name != name:
            raise ValueError("Checkpoint and config must be upstream filenames")


def _read_config(path: Path) -> dict:
    import yaml

    payload = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if not isinstance(payload, dict):
        raise ValueError(f"Ожидался словарь в {path}")
    return payload


def _cityscapes_config(path: Path, input_size: int) -> Path:
    from . import semantic

    return semantic.build_model_config(
        path, backend="pidnet", architecture="pidnet-s",
        names=CITYSCAPES_NAMES, input_size=input_size,
    )


class PIDNetBackend:
    def download(self, spec):
        _require(spec, "download")
        checkpoint = cmn.ORIGINAL_WEIGHTS_DIR / spec.checkpoint
        config = cmn.ORIGINAL_WEIGHTS_DIR / spec.config
        pair = ModelArtifacts(checkpoint, config)
        if ready(pair):
            return pair
        if not spec.url:
            raise UnsupportedOperation(f"{spec.id}: download URL is required")
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        if not config.is_file() or not config.stat().st_size:
            _cityscapes_config(config, 512)
        if not checkpoint.is_file() or not checkpoint.stat().st_size:
            temporary = checkpoint.with_name(checkpoint.name + ".part")
            try:
                urlretrieve(spec.url, temporary)
                actual = digest(temporary)
                if spec.sha256 and actual != spec.sha256:
                    raise ValueError(f"Downloaded checkpoint checksum mismatch: {actual}")
                temporary.replace(checkpoint)
            finally:
                temporary.unlink(missing_ok=True)
        return ModelArtifacts(checkpoint, config)

    def load(self, spec, artifacts, device="cpu"):
        _require(spec, "predict")
        pair = resolve_artifacts(spec, artifacts)
        if not ready(pair):
            raise FileNotFoundError(f"Expected nonempty checkpoint and config: {pair}")
        from . import semantic

        payload = _read_config(pair.config)
        names = payload.get("names") or list(CITYSCAPES_NAMES)
        num_classes = int(payload.get("num_classes") or len(names))
        model = _provider().get_pred_model(spec.constructor, num_classes)
        semantic.load_state(model, pair.checkpoint)
        return semantic.SemanticPredictor(model.to(device).eval(), device, names,
                                          int(payload.get("input_size") or 512))

    def train(self, spec, initial, dataset, config):
        from . import semantic

        _require(spec, "train")
        if config.batch == 1 and config.image_size < 256:
            raise ValueError(
                f"{spec.id}: batch=1 at image_size<256 collapses BatchNorm at the "
                "bottleneck; use batch>1 or image_size>=256")
        options = config.options_for(spec.backend)
        pair, directory = semantic.prepare(spec, initial, dataset, config)
        manifest = directory / "manifest.json"
        config_path = directory / "config.yml"
        metadata = semantic.metadata_base(spec, pair, config, options, spec.constructor)
        try:
            stage = semantic.stage_dataset(spec, dataset, directory)
            names = list(stage.names)
            config_path = semantic.build_model_config(
                config_path, backend="pidnet",
                architecture=spec.constructor, names=names, input_size=config.image_size,
            )
            metadata.update(config=str(config_path), dataset=stage.provenance())
            model = _provider().get_pred_model(spec.constructor, len(names))
            semantic.load_state(model, pair.checkpoint)
            metrics = semantic.train_segmentation(
                spec, pair, stage, config, directory, options,
                model=model, config_path=config_path,
            )
            return semantic.finish(spec, directory, config_path, stage, config,
                                   options, metrics, manifest, metadata)
        except Exception as exc:
            metadata.update(status="failed", error=str(exc))
            if config_path.is_file():
                metadata["config"] = str(config_path)
            manifest.write_text(json.dumps(metadata, indent=2, ensure_ascii=False))
            raise

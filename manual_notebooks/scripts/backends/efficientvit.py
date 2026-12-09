"""Адаптер EfficientViT-B0: официальные веса HF и общий семантический цикл.

Репозиторий MIT Han Lab импортирует необязательные onnx/onnxsim/triton даже
для инференса; на macOS они заменяются заглушками, которые не участвуют в
вычислениях. Голова модели заменяется на три класса, веса загружаются
фильтрацией по форме.
"""
from __future__ import annotations

import importlib.machinery
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import types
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


def _stub(name: str):
    module = types.ModuleType(name)
    module.__spec__ = importlib.machinery.ModuleSpec(name, loader=None)
    module.__path__ = []
    sys.modules[name] = module
    return module


def _optional(name: str) -> bool:
    try:
        __import__(name)
        return True
    except Exception:
        sys.modules.pop(name, None)
        return False


def _shims() -> None:
    """Подготовить импорт репозитория без GPU/экспортных зависимостей."""
    import torch  # noqa: F401
    import torchvision  # noqa: F401

    if not _optional("onnx"):
        _stub("onnx")
    if not _optional("onnxsim"):
        _stub("onnxsim").simplify = lambda *args, **kwargs: None
    if not _optional("triton"):
        triton = _stub("triton")
        triton.jit = lambda fn=None, **kwargs: fn if fn is not None else (lambda f: f)
        language = _stub("triton.language")
        language.constexpr = type("constexpr", (), {})
        language.dtype = type("dtype", (), {})
        triton.language = language


def _provider():
    _shims()
    try:
        _vendor.activate("efficientvit")
        from efficientvit.seg_model_zoo import create_efficientvit_seg_model
    except ImportError as exc:
        raise ImportError(
            "EfficientViT needs timm, omegaconf and segment-anything; install "
            "manual_notebooks/requirements-backends.txt and retry"
        ) from exc
    return SimpleNamespace(create_efficientvit_seg_model=create_efficientvit_seg_model)


def _require(spec, operation):
    if spec.backend != "efficientvit":
        raise UnsupportedOperation(f"{spec.id}: only EfficientViT models are supported")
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


def _replace_head(model, num_classes: int) -> None:
    import torch.nn as nn

    last = model.head.output_ops[0].op_list[-1]
    channels = last.conv.in_channels
    if last.conv.out_channels != num_classes:
        last.conv = nn.Conv2d(channels, num_classes, kernel_size=1, bias=True)


def _build(spec, num_classes: int):
    model = _provider().create_efficientvit_seg_model(spec.constructor, pretrained=False)
    _replace_head(model, num_classes)
    return model


class EfficientViTBackend:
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
            from . import semantic

            semantic.build_model_config(
                config, backend="efficientvit", architecture=spec.constructor,
                names=CITYSCAPES_NAMES, input_size=512,
            )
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
        model = _build(spec, num_classes)
        semantic.load_state(model, pair.checkpoint)
        return semantic.SemanticPredictor(model.to(device).eval(), device, names,
                                          int(payload.get("input_size") or 512))

    def train(self, spec, initial, dataset, config):
        from . import semantic

        _require(spec, "train")
        options = config.options_for(spec.backend)
        pair, directory = semantic.prepare(spec, initial, dataset, config)
        manifest = directory / "manifest.json"
        config_path = directory / "config.yml"
        metadata = semantic.metadata_base(spec, pair, config, options, spec.constructor)
        try:
            stage = semantic.stage_dataset(spec, dataset, directory)
            names = list(stage.names)
            config_path = semantic.build_model_config(
                config_path, backend="efficientvit",
                architecture=spec.constructor, names=names, input_size=config.image_size,
            )
            metadata.update(config=str(config_path), dataset=stage.provenance())
            model = _build(spec, len(names))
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

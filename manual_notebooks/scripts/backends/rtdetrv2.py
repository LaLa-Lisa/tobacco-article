"""Адаптер RT-DETRv2: официальные веса, COCO-обучение и предсказание.

Код провайдера не публикуется в PyPI, поэтому исходники выгружаются из
зафиксированного коммита в ``experiments/.backends``. Обучение — контролируемый
пилотный цикл на export_coco: полное официальное расписание (120 эпох, AMP,
distributed) не запускается, но модель, критерий и формат целей — официальные.
"""
from __future__ import annotations

import json
import shutil
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from types import SimpleNamespace
from urllib.request import urlretrieve
from uuid import uuid4

from .. import common as cmn
from ..artifacts import ready, resolve_artifacts
from ..contracts import ModelArtifacts, Prediction, TrainingRun, UnsupportedOperation
from ..mmdet_dataset import export_coco
from ..yolo_dataset import digest
from . import _vendor

COCO_NAMES = {
    0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 4: "airplane",
    5: "bus", 6: "train", 7: "truck", 8: "boat", 9: "traffic light",
    10: "fire hydrant", 11: "stop sign", 12: "parking meter", 13: "bench",
    14: "bird", 15: "cat", 16: "dog", 17: "horse", 18: "sheep", 19: "cow",
    20: "elephant", 21: "bear", 22: "zebra", 23: "giraffe", 24: "backpack",
    25: "umbrella", 26: "handbag", 27: "tie", 28: "suitcase", 29: "frisbee",
    30: "skis", 31: "snowboard", 32: "sports ball", 33: "kite",
    34: "baseball bat", 35: "baseball glove", 36: "skateboard",
    37: "surfboard", 38: "tennis racket", 39: "bottle", 40: "wine glass",
    41: "cup", 42: "fork", 43: "knife", 44: "spoon", 45: "bowl",
    46: "banana", 47: "apple", 48: "sandwich", 49: "orange", 50: "broccoli",
    51: "carrot", 52: "hot dog", 53: "pizza", 54: "donut", 55: "cake",
    56: "chair", 57: "couch", 58: "potted plant", 59: "bed",
    60: "dining table", 61: "toilet", 62: "tv", 63: "laptop", 64: "mouse",
    65: "remote", 66: "keyboard", 67: "cell phone", 68: "microwave",
    69: "oven", 70: "toaster", 71: "sink", 72: "refrigerator", 73: "book",
    74: "clock", 75: "vase", 76: "scissors", 77: "teddy bear",
    78: "hair drier", 79: "toothbrush",
}
ALLOWED_OPTIONS = {"lr", "weight_decay", "num_workers", "grad_clip"}
RESERVED = {"epochs", "image_size", "batch", "device", "seed", "dataset",
            "output_dir", "run_dir", "config"}


def _provider():
    try:
        _vendor.activate("rtdetr")
        from src.core import YAMLConfig
    except ImportError as exc:
        raise ImportError(
            "RT-DETRv2 needs the pinned repository plus tensorboard and "
            "faster-coco-eval; install manual_notebooks/requirements-backends.txt"
        ) from exc
    return SimpleNamespace(YAMLConfig=YAMLConfig)


def _require(spec, operation):
    if spec.backend != "rtdetrv2":
        raise UnsupportedOperation(f"{spec.id}: only RT-DETRv2 models are supported")
    reason = spec.unavailable_reason(operation)
    if reason:
        raise UnsupportedOperation(f"{spec.id}: {reason}")
    if not spec.constructor or not spec.checkpoint or not spec.config:
        raise UnsupportedOperation(f"{spec.id}: constructor, checkpoint and config are required")
    for name in (spec.checkpoint, spec.config):
        if Path(name).name != name:
            raise ValueError("Checkpoint and config must be upstream filenames")


def _package(name):
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def _official_config(spec) -> Path:
    repo = _vendor.checkout("rtdetr")
    path = repo / "rtdetrv2_pytorch" / "configs" / "rtdetrv2" / f"{spec.constructor}.yml"
    if not path.is_file():
        raise FileNotFoundError(f"Official RT-DETRv2 config not found: {path}")
    return path


def _write_config(path: Path, include: Path, num_classes: int, names=None,
                  image_size: int | None = None) -> Path:
    """Конфиг с абсолютным include: не зависит от каталога запуска."""
    import yaml

    payload = {
        "__include__": [str(include.resolve())],
        "num_classes": int(num_classes),
        "remap_mscoco_category": False,
        "PResNet": {"pretrained": False},
    }
    if image_size:
        payload["eval_spatial_size"] = [int(image_size), int(image_size)]
    if names:
        payload["names"] = list(names)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(payload, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return path


def _pair(spec, artifacts):
    pair = resolve_artifacts(spec, artifacts)
    if not ready(pair):
        raise FileNotFoundError(f"Expected nonempty checkpoint and config: {pair}")
    return pair


def _model_config(spec, artifacts):
    pair = _pair(spec, artifacts)
    config = _provider().YAMLConfig(str(pair.config))
    config.yaml_cfg.setdefault("PResNet", {})["pretrained"] = False
    return config, pair


def _load_initial(model, checkpoint: Path):
    import torch

    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = state.get("ema", state.get("model", state))
    if "module" in state:
        state = state["module"]
    target = model.state_dict()
    usable = {key: value for key, value in state.items()
              if key in target and value.shape == target[key].shape}
    if len(usable) < len(target) // 2:
        raise ValueError(f"Only {len(usable)} of {len(target)} tensors matched the checkpoint")
    model.load_state_dict(usable, strict=False)
    return len(usable)


def _names(config, num_classes: int) -> dict[int, str]:
    raw = config.yaml_cfg.get("names")
    if isinstance(raw, list) and len(raw) == num_classes:
        return dict(enumerate(raw))
    if isinstance(raw, dict) and len(raw) == num_classes:
        return {int(key): str(value) for key, value in raw.items()}
    if num_classes == 80:
        return dict(COCO_NAMES)
    return {index: f"class_{index}" for index in range(num_classes)}


class RTDETRv2Backend:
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
        official = _official_config(spec)
        _write_config(config, official, 80, COCO_NAMES.values(), image_size=640)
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
        config, pair = _model_config(spec, artifacts)
        model = config.model
        _load_initial(model, pair.checkpoint)
        model = model.deploy().to(device).eval()
        names = _names(config, model.decoder.num_classes)
        return RTDETRv2Predictor(model, config.postprocessor.deploy().to(device),
                                 device, names, config)

    def train(self, spec, initial, dataset, config):
        _require(spec, "train")
        if dataset.task != spec.task:
            raise UnsupportedOperation(
                f"{spec.id}: dataset task {dataset.task} does not match {spec.task}")
        if str(config.device).lower() == "mps":
            # Обратный проход deformable attention требует grid_sampler_2d_backward,
            # которого нет в MPS; инференс на MPS при этом работает.
            raise UnsupportedOperation(
                f"{spec.id}: MPS has no grid_sampler_2d_backward for deformable "
                "attention; use cpu or cuda:N for training")
        initial = _pair(spec, initial)
        options = config.options_for(spec.backend)
        if options.keys() & RESERVED:
            raise ValueError(f"Use TrainConfig fields, not options, for {options.keys() & RESERVED}")
        if options.keys() - ALLOWED_OPTIONS:
            raise ValueError(f"RT-DETRv2 supports only {sorted(ALLOWED_OPTIONS)}")
        if min(config.epochs, config.batch, config.image_size) <= 0:
            raise ValueError("epochs, batch and image_size must be positive")
        if config.image_size % 32:
            raise ValueError("image_size must be divisible by 32")
        workers = int(options.get("num_workers", 0))
        if workers < 0:
            raise ValueError("num_workers must be nonnegative")
        _provider()
        directory = (cmn.RUNS_DIR / f"{spec.id}-{uuid4().hex}").resolve()
        directory.mkdir(parents=True)
        manifest = directory / "manifest.json"
        metadata = {
            "model_id": spec.id,
            "backend": spec.backend,
            "architecture": spec.constructor,
            "requested": {
                "epochs": config.epochs, "image_size": config.image_size,
                "batch": config.batch, "device": config.device, "seed": config.seed,
                "options": options,
            },
            "packages": {name: _package(name) for name in
                         ("torch", "torchvision", "tensorboard", "faster-coco-eval")},
            "initial_checkpoint": str(initial.checkpoint),
            "initial_checkpoint_sha256": digest(initial.checkpoint),
            "initial_config_sha256": digest(initial.config),
        }
        try:
            record = export_coco(dataset, directory / "dataset")
            metadata["dataset"] = record
            names = list(record["names"])
            config_path = _write_config(directory / "config.yml",
                                        _official_config(spec), len(names), names,
                                        image_size=config.image_size)
            metadata["config"] = str(config_path)
            metrics = self._fit(directory, config_path, initial, record, config, options, workers)
            metadata.update(status="complete", metrics=metrics,
                            history=metrics.pop("history", []))
            manifest.write_text(json.dumps(metadata, indent=2, ensure_ascii=False))
            best = ModelArtifacts(directory / "best.pth", config_path)
            last = ModelArtifacts(directory / "last.pth", config_path)
            cmn.TRAINED_WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
            pointer = cmn.TRAINED_WEIGHTS_DIR / f"{spec.id}.json"
            pointer.write_text(json.dumps({"checkpoint": str(best.checkpoint),
                                           "config": str(config_path)}))
        except Exception as exc:
            metadata.update(status="failed", error=str(exc))
            manifest.write_text(json.dumps(metadata, indent=2, ensure_ascii=False))
            raise
        return TrainingRun(spec.id, directory, best, last, manifest, metrics)

    def _fit(self, directory, config_path, initial, record, config, options, workers):
        import torch
        from torch.utils.data import DataLoader

        cfg = _provider().YAMLConfig(str(config_path))
        cfg.yaml_cfg.setdefault("PResNet", {})["pretrained"] = False
        cfg.yaml_cfg["eval_spatial_size"] = [config.image_size, config.image_size]
        model = cfg.model
        _load_initial(model, initial.checkpoint)
        criterion = cfg.criterion
        device = torch.device(config.device)
        model.to(device)
        train_set = _CocoDataset(record["splits"]["train"]["ann_file"], config.image_size)
        val_set = _CocoDataset(record["splits"]["val"]["ann_file"], config.image_size)
        train_loader = DataLoader(train_set, batch_size=config.batch, shuffle=True,
                                  num_workers=workers, collate_fn=_collate,
                                  pin_memory=device.type == "cuda")
        val_loader = DataLoader(val_set, batch_size=1, shuffle=False,
                                num_workers=workers, collate_fn=_collate,
                                pin_memory=device.type == "cuda")
        lr = float(options.get("lr", 1e-4))
        weight_decay = float(options.get("weight_decay", 1e-4))
        grad_clip = float(options.get("grad_clip", 0.1))
        if lr <= 0 or weight_decay < 0 or grad_clip < 0:
            raise ValueError("lr must be positive; weight_decay and grad_clip nonnegative")
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        torch.manual_seed(config.seed)
        history = []
        best_loss = float("inf")
        best_path = directory / "best.pth"
        last_path = directory / "last.pth"
        for epoch in range(1, config.epochs + 1):
            print(f"Train {epoch}/{config.epochs} batch 0/{len(train_loader)}", flush=True)
            model.train()
            total, count = 0.0, 0
            for images, targets in train_loader:
                images = images.to(device)
                targets = [{key: value.to(device) for key, value in target.items()}
                           for target in targets]
                losses = criterion(model(images, targets), targets)
                loss = sum(losses.values())
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if grad_clip:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
                total += float(loss.detach())
                count += 1
            model.eval()
            validation, batches = 0.0, 0
            with torch.inference_mode():
                for images, targets in val_loader:
                    images = images.to(device)
                    targets = [{key: value.to(device) for key, value in target.items()}
                               for target in targets]
                    losses = criterion(model(images, targets), targets)
                    validation += float(sum(losses.values()))
                    batches += 1
            print(f"Train {epoch}/{config.epochs} batch {len(train_loader)}/{len(train_loader)}",
                  flush=True)
            train_loss = total / max(count, 1)
            val_loss = validation / max(batches, 1)
            history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
            torch.save(model.state_dict(), last_path)
            if val_loss < best_loss:
                best_loss = val_loss
                shutil.copy2(last_path, best_path)
        return {"train_loss": round(history[-1]["train_loss"], 5),
                "val_loss": round(history[-1]["val_loss"], 5),
                "best_val_loss": round(best_loss, 5), "history": history}


class _CocoDataset:
    """Минимальный COCO-детекционный датасет из export_coco."""

    def __init__(self, ann_file, image_size):
        import json as _json

        data = _json.loads(Path(ann_file).read_text(encoding="utf-8"))
        self.images = data["images"]
        self.image_size = int(image_size)
        grouped = {}
        for annotation in data["annotations"]:
            grouped.setdefault(annotation["image_id"], []).append(annotation)
        self.annotations = grouped

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        import numpy as np
        import torch
        from PIL import Image

        record = self.images[index]
        with Image.open(record["file_name"]) as picture:
            image = picture.convert("RGB").resize((self.image_size, self.image_size),
                                                  Image.Resampling.BILINEAR)
        array = np.asarray(image).astype("float32") / 255.0
        tensor = torch.from_numpy(array).permute(2, 0, 1)
        annotations = self.annotations.get(record["id"], [])
        boxes, labels = [], []
        for annotation in annotations:
            x, y, w, h = annotation["bbox"]
            if w <= 0 or h <= 0:
                continue
            boxes.append([x, y, x + w, y + h])
            labels.append(int(annotation["category_id"]) - 1)
        if boxes:
            boxes = torch.tensor(boxes, dtype=torch.float32)
            boxes[:, 0::2] = boxes[:, 0::2].clamp(0, record["width"] or self.image_size)
            boxes[:, 1::2] = boxes[:, 1::2].clamp(0, record["height"] or self.image_size)
            scale = torch.tensor([self.image_size / record["width"],
                                  self.image_size / record["height"]] )
            boxes[:, 0::2] *= scale[0]
            boxes[:, 1::2] *= scale[1]
            boxes = _xyxy_to_cxcywh(boxes) / self.image_size
        else:
            boxes = torch.zeros((0, 4), dtype=torch.float32)
        target = {"labels": torch.tensor(labels, dtype=torch.long), "boxes": boxes}
        return tensor, target


def _xyxy_to_cxcywh(boxes):
    import torch

    x0, y0, x1, y1 = boxes.unbind(-1)
    return torch.stack([(x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0], dim=-1)


def _collate(batch):
    import torch

    images = torch.stack([item[0] for item in batch])
    return images, [item[1] for item in batch]


class RTDETRv2Predictor:
    def __init__(self, model, postprocessor, device, names, config):
        self.model = model
        self.postprocessor = postprocessor
        self.device = device
        self.names = names
        scale = config.yaml_cfg.get("eval_spatial_size") or [640, 640]
        self.size = int(scale[0])

    def footprint_module(self, *, prompts=None):
        return self.model

    def benchmark_metadata(self):
        return dict(configured_input_size=self.size, actual_tensor_shape=None,
                    precision=None)

    def predict(self, image, *, prompts=None, conf=0.01, imgsz=None, **options):
        import numpy as np
        import torch
        from PIL import Image

        if prompts or options:
            raise UnsupportedOperation("RT-DETRv2 supports conf and imgsz only")
        if imgsz is not None and int(imgsz) != self.size:
            raise ValueError(f"imgsz must match the configured size {self.size}")
        if not 0 <= conf <= 1:
            raise ValueError("conf must be between zero and one")
        if isinstance(image, (str, Path)):
            picture = Image.open(image).convert("RGB")
        elif isinstance(image, Image.Image):
            picture = image.convert("RGB")
        else:
            array = np.asarray(image)
            if not (array.dtype == np.uint8 and array.ndim == 3 and array.shape[2] == 3):
                raise ValueError("Expected an image path, PIL image or uint8 HxWx3 BGR array")
            picture = Image.fromarray(array[..., ::-1])
        width, height = picture.size
        resized = np.asarray(picture.resize((self.size, self.size))).copy()
        tensor = torch.from_numpy(resized).permute(2, 0, 1).float().div(255).unsqueeze(0)
        sizes = torch.tensor([[height, width]])
        with torch.inference_mode():
            labels, boxes, scores = self.postprocessor(self.model(tensor.to(self.device)),
                                                       sizes.to(self.device))
        labels = labels[0].cpu().numpy()
        boxes = boxes[0].cpu().numpy()
        scores = scores[0].cpu().numpy()
        keep = scores >= conf
        return [Prediction((height, width), boxes[keep], scores[keep], labels[keep],
                           dict(self.names), None, (labels, boxes, scores))]

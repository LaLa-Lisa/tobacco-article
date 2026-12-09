"""Общий трёхклассовый семантический цикл для PIDNet и EfficientViT.

Оба провайдера используют официальные модели и предобученные веса, но
обучение — контролируемый пилотный цикл проекта: CE-лосс, честные train/val из
исходного YAML, сохранение best/last и mIoU. Полное официальное расписание
(PIDNet 484 эпохи, Cityscapes-аугментации) не запускается.

Семантическая карта приводится к общему ``Prediction`` через связные
компоненты классов табака и сорняка; почва остаётся в ``native.class_map``.
Это представление для интерфейса и метрик, а не утверждение, что модель
является instance-сегментатором.
"""
from __future__ import annotations

import json
import random
import shutil
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch
import torch.nn.functional as functional
from torch.utils.data import DataLoader, Dataset

from .. import common as cmn
from ..artifacts import ready, resolve_artifacts
from ..contracts import ModelArtifacts, Prediction, TrainingRun, UnsupportedOperation
from ..semantic_control import stage_semantic_control
from ..yolo_dataset import digest

MEAN = torch.tensor([0.485, 0.456, 0.406])[None, :, None, None]
STD = torch.tensor([0.229, 0.224, 0.225])[None, :, None, None]
IGNORE = 255
ALLOWED_OPTIONS = {"lr", "weight_decay", "num_workers", "grad_clip"}
RESERVED = {"epochs", "image_size", "batch", "device", "seed", "dataset",
            "output_dir", "run_dir", "config"}


def _package(name):
    try:
        return version(name)
    except PackageNotFoundError:
        return None


class SemanticDataset(Dataset):
    def __init__(self, members, image_size, augment):
        self.members = members
        self.image_size = int(image_size)
        self.augment = bool(augment)

    def __len__(self):
        return len(self.members)

    def __getitem__(self, index):
        from PIL import Image

        member = self.members[index]
        with Image.open(member["image"]) as picture:
            image = picture.convert("RGB").resize((self.image_size, self.image_size),
                                                  Image.Resampling.BILINEAR)
        with Image.open(member["mask"]) as mask:
            target = mask.convert("L").resize((self.image_size, self.image_size),
                                              Image.Resampling.NEAREST)
        array = np.asarray(image).astype("float32") / 255.0
        tensor = torch.from_numpy(array).permute(2, 0, 1)
        target = torch.from_numpy(np.asarray(target).copy()).long()
        if self.augment and random.random() < 0.5:
            tensor = torch.flip(tensor, dims=[2])
            target = torch.flip(target, dims=[1])
        tensor = (tensor - MEAN[0]) / STD[0]
        return tensor, target


def _confusion(matrix, target, prediction, num_classes):
    valid = target != IGNORE
    target = target[valid]
    prediction = prediction[valid]
    if target.numel() == 0:
        return matrix
    index = target * num_classes + prediction
    counts = torch.bincount(index, minlength=num_classes * num_classes)
    return matrix + counts.reshape(num_classes, num_classes).cpu()


def _metrics(matrix):
    matrix = matrix.to(torch.float64)
    true_positive = torch.diag(matrix)
    union = matrix.sum(dim=0) + matrix.sum(dim=1) - true_positive
    iou = torch.where(union > 0, true_positive / union, torch.zeros_like(union))
    accuracy = true_positive.sum() / matrix.sum().clamp(min=1)
    return {
        "val/mIoU": round(float(iou.mean()), 5),
        "val/pixel_accuracy": round(float(accuracy), 5),
        "val/class_iou": [round(float(value), 5) for value in iou],
    }


def build_model_config(path: Path, *, backend, architecture, names, input_size,
                       extra=None) -> Path:
    import yaml

    payload = {
        "backend": backend,
        "architecture": architecture,
        "num_classes": len(names),
        "names": list(names),
        "input_size": int(input_size),
    }
    if extra:
        payload.update(extra)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(payload, sort_keys=False, allow_unicode=True),
                    encoding="utf-8")
    return path


def load_state(model, checkpoint: Path, *, minimum_fraction=0.8):
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = state.get("state_dict", state.get("model", state))
    state = {key[6:] if key.startswith("model.") else key: value
             for key, value in state.items()}
    target = model.state_dict()
    usable = {key: value for key, value in state.items()
              if key in target and value.shape == target[key].shape}
    if len(usable) < int(len(target) * minimum_fraction):
        raise ValueError(f"Only {len(usable)} of {len(target)} tensors matched the checkpoint")
    model.load_state_dict(usable, strict=False)
    return len(usable)


def train_segmentation(spec, initial, stage, config, directory, options, *,
                       model, config_path):
    """Обучить готовую модель на трёхклассовых масках и сохранить артефакты."""
    if options.keys() & RESERVED:
        raise ValueError(f"Use TrainConfig fields, not options, for {options.keys() & RESERVED}")
    if options.keys() - ALLOWED_OPTIONS:
        raise ValueError(f"Semantic backends support only {sorted(ALLOWED_OPTIONS)}")
    if min(config.epochs, config.batch, config.image_size) <= 0:
        raise ValueError("epochs, batch and image_size must be positive")
    if config.image_size % 32:
        raise ValueError("image_size must be divisible by 32")
    workers = int(options.get("num_workers", 0))
    if workers < 0:
        raise ValueError("num_workers must be nonnegative")
    lr = float(options.get("lr", 1e-4))
    weight_decay = float(options.get("weight_decay", 1e-4))
    grad_clip = float(options.get("grad_clip", 0.1))
    if lr <= 0 or weight_decay < 0 or grad_clip < 0:
        raise ValueError("lr must be positive; weight_decay and grad_clip nonnegative")

    device = torch.device(config.device)
    model.to(device)
    num_classes = len(stage.names)
    train_set = SemanticDataset(stage.splits["train"], config.image_size, augment=True)
    val_set = SemanticDataset(stage.splits["val"], config.image_size, augment=False)
    train_loader = DataLoader(train_set, batch_size=config.batch, shuffle=True,
                              num_workers=workers, pin_memory=device.type == "cuda")
    val_loader = DataLoader(val_set, batch_size=config.batch, shuffle=False,
                            num_workers=workers, pin_memory=device.type == "cuda")
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = torch.nn.CrossEntropyLoss(ignore_index=IGNORE)
    torch.manual_seed(config.seed)
    random.seed(config.seed)
    history = []
    best_miou = -1.0
    best_path = directory / "best.pth"
    last_path = directory / "last.pth"
    for epoch in range(1, config.epochs + 1):
        print(f"Train {epoch}/{config.epochs} batch 0/{len(train_loader)}", flush=True)
        model.train()
        total, count = 0.0, 0
        for images, targets in train_loader:
            images, targets = images.to(device), targets.to(device)
            logits = model(images)
            logits = functional.interpolate(logits, size=targets.shape[-2:],
                                            mode="bilinear", align_corners=False)
            loss = criterion(logits, targets)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if grad_clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            total += float(loss.detach())
            count += 1
        print(f"Train {epoch}/{config.epochs} batch {len(train_loader)}/{len(train_loader)}",
              flush=True)
        model.eval()
        validation, batches = 0.0, 0
        matrix = torch.zeros((num_classes, num_classes), dtype=torch.float64)
        with torch.inference_mode():
            for images, targets in val_loader:
                images, targets = images.to(device), targets.to(device)
                logits = model(images)
                logits = functional.interpolate(logits, size=targets.shape[-2:],
                                                mode="bilinear", align_corners=False)
                validation += float(criterion(logits, targets))
                batches += 1
                prediction = logits.argmax(dim=1)
                matrix = _confusion(matrix, targets, prediction, num_classes)
        metrics = _metrics(matrix)
        metrics.update(train_loss=round(total / max(count, 1), 5),
                       val_loss=round(validation / max(batches, 1), 5))
        history.append({"epoch": epoch, **metrics})
        torch.save(model.state_dict(), last_path)
        if metrics["val/mIoU"] > best_miou:
            best_miou = metrics["val/mIoU"]
            shutil.copy2(last_path, best_path)
    return {**history[-1], "best_val_mIoU": round(best_miou, 5), "history": history}


def region_prediction(class_map, probabilities, names, *, image_shape,
                      min_score=0.0, min_area_fraction=0.005, max_regions=100):
    """Связные компоненты классов табака и сорняка в общий ``Prediction``.

    Почва (класс 0) остаётся в ``native``: интерфейсу нужны области культуры и
    сорняка, а не фон. Для каждого компонента считается средняя вероятность
    класса; слишком мелкие компоненты отбрасываются.
    """
    import cv2

    height, width = image_shape
    minimum = max(1, int(min_area_fraction * height * width))
    # Интерфейс размечает защиту по классу 0 (tobacco) и сорняк по классу 2.
    # Для проектной трёхклассовой модели (soil/tobacco/weed) это означает
    # перенос 1→0 и 2→2; почва (0) остаётся только в native. Чужие наборы
    # классов (например, 19 классов Cityscapes) сохраняют свои идентификаторы.
    project = (len(names) == 3
               and [str(names.get(index, "")) for index in range(3)]
               == ["soil", "tobacco", "weed"])
    pairs = ([(1, 0, "tobacco"), (2, 2, "weed")] if project else
             [(index, index, str(names.get(index, index)))
              for index in range(1, min(len(names), probabilities.shape[0]))])
    display = {output: label for _, output, label in pairs}
    boxes, scores, class_ids, masks = [], [], [], []
    for source, output, _ in pairs:
        binary = (class_map == source).astype(np.uint8)
        amount, labels, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
        for component in range(1, amount):
            area = int(stats[component, cv2.CC_STAT_AREA])
            if area < minimum:
                continue
            x, y, w, h = (int(stats[component, cv2.CC_STAT_LEFT]),
                          int(stats[component, cv2.CC_STAT_TOP]),
                          int(stats[component, cv2.CC_STAT_WIDTH]),
                          int(stats[component, cv2.CC_STAT_HEIGHT]))
            mask = labels == component
            score = float(probabilities[source][mask].mean())
            if score < min_score:
                continue
            boxes.append([x, y, x + w, y + h])
            scores.append(score)
            class_ids.append(output)
            masks.append(mask)
    order = sorted(range(len(scores)), key=lambda index: scores[index], reverse=True)
    order = order[:max_regions]
    boxes = np.asarray([boxes[index] for index in order], dtype=np.float32).reshape(-1, 4)
    scores = np.asarray([scores[index] for index in order], dtype=np.float32)
    class_ids = np.asarray([class_ids[index] for index in order], dtype=np.int64)
    if masks:
        masks = np.stack([masks[index] for index in order]).astype(bool)
    else:
        masks = np.zeros((0, height, width), dtype=bool)
    return Prediction((height, width), boxes, scores, class_ids, display, masks,
                      {"class_map": class_map, "probabilities": probabilities,
                       "names": dict(names)})


def prepare(spec, initial, dataset, config):
    """Проверить входы семантического обучения и создать каталог запуска."""
    if dataset.task != spec.task:
        raise UnsupportedOperation(
            f"{spec.id}: dataset task {dataset.task} does not match {spec.task}")
    pair = resolve_artifacts(spec, initial)
    if not ready(pair):
        raise FileNotFoundError(f"Expected nonempty checkpoint and config: {pair}")
    directory = (cmn.RUNS_DIR / f"{spec.id}-{uuid4().hex}").resolve()
    directory.mkdir(parents=True)
    return pair, directory


def finish(spec, directory, config_path, stage, config, options, metrics, manifest, metadata):
    metadata.update(
        status="complete",
        metrics={key: value for key, value in metrics.items() if key != "history"},
        history=metrics.pop("history", []),
        config=str(config_path),
        dataset=stage.provenance(),
    )
    manifest.write_text(json.dumps(metadata, indent=2, ensure_ascii=False))
    best = ModelArtifacts(directory / "best.pth", config_path)
    last = ModelArtifacts(directory / "last.pth", config_path)
    cmn.TRAINED_WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    pointer = cmn.TRAINED_WEIGHTS_DIR / f"{spec.id}.json"
    pointer.write_text(json.dumps({"checkpoint": str(best.checkpoint),
                                   "config": str(config_path)}))
    return TrainingRun(spec.id, directory, best, last, manifest,
                       {key: value for key, value in metrics.items() if key != "history"})


def metadata_base(spec, initial, config, options, architecture):
    return {
        "model_id": spec.id,
        "backend": spec.backend,
        "architecture": architecture,
        "requested": {
            "epochs": config.epochs, "image_size": config.image_size,
            "batch": config.batch, "device": config.device, "seed": config.seed,
            "options": options,
        },
        "packages": {name: _package(name) for name in
                     ("torch", "torchvision", "timm", "omegaconf")},
        "initial_checkpoint": str(initial.checkpoint),
        "initial_checkpoint_sha256": digest(initial.checkpoint),
    }


def stage_dataset(spec, dataset, directory, masks_dir=None):
    return stage_semantic_control(dataset.yaml, directory / "dataset", masks_dir=masks_dir)


class SemanticPredictor:
    def __init__(self, model, device, names, input_size):
        self.model = model
        self.device = device
        self.names = ({int(key): str(value) for key, value in names.items()}
                      if isinstance(names, dict) else dict(enumerate(names)))
        self.input_size = int(input_size)

    def footprint_module(self, *, prompts=None):
        return self.model

    def benchmark_metadata(self):
        return dict(configured_input_size=self.input_size, actual_tensor_shape=None,
                    precision=None)

    def predict(self, image, *, prompts=None, conf=0.01, imgsz=None, **options):
        import cv2
        from PIL import Image

        if prompts or options:
            raise UnsupportedOperation("Semantic backends support conf and imgsz only")
        if imgsz is not None and int(imgsz) != self.input_size:
            raise ValueError(f"imgsz must match the configured size {self.input_size}")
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
        resized = np.asarray(picture.resize((self.input_size, self.input_size))).copy()
        tensor = torch.from_numpy(resized).permute(2, 0, 1).float().div(255).unsqueeze(0)
        tensor = (tensor - MEAN) / STD
        with torch.inference_mode():
            logits = self.model(tensor.to(self.device))
            logits = functional.interpolate(logits, size=(height, width), mode="bilinear",
                                            align_corners=False)
        probabilities = logits.softmax(dim=1)[0].cpu().numpy()
        class_map = probabilities.argmax(axis=0).astype(np.uint8)
        return [region_prediction(class_map, probabilities, self.names,
                                  image_shape=(height, width), min_score=conf)]

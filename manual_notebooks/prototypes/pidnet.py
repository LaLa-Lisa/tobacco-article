"""Прототип PIDNet-S: семантическая сегментация Cityscapes.

Использует зафиксированный код XuJiacong/PIDNet и HF-зеркало официального
чекпоинта (авторские ссылки Google Drive недоступны с 2025 года). Проверяет
инференс 19 классов и один шаг дообучения головы на 3 класса
(почва / табак / сорняк), то есть ровно тот сценарий, который нужен проекту.
"""
from __future__ import annotations

from pathlib import Path
import sys
import time

from . import common

WEIGHT_KEY = "pidnet_s"
CITYSCAPES_NAMES = {
    0: "road", 1: "sidewalk", 2: "building", 3: "wall", 4: "fence", 5: "pole",
    6: "traffic light", 7: "traffic sign", 8: "vegetation", 9: "terrain",
    10: "sky", 11: "person", 12: "rider", 13: "car", 14: "truck", 15: "bus",
    16: "train", 17: "motorcycle", 18: "bicycle",
}
PROJECT_NAMES = {0: "tobacco", 1: "weed"}  # 255 — ignore / soil


def _model(num_classes: int):
    repo = common.repo("pidnet")
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    from models.pidnet import get_pred_model

    return get_pred_model("pidnet-s", num_classes)


def _load_state(model, path: Path) -> int:
    """Загрузить совместимые веса; вернуть число использованных тензоров."""
    import torch

    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    state = checkpoint.get("state_dict", checkpoint.get("model", checkpoint))
    state = {key[6:] if key.startswith("model.") else key: value
             for key, value in state.items()}
    target = model.state_dict()
    usable = {key: value for key, value in state.items()
              if key in target and value.shape == target[key].shape}
    # Для 19 классов совпадают все тензоры; для 3 классов не совпадают только
    # две головы. Больше двух пропусков — признак битого или чужого чекпоинта.
    if len(usable) < len(target) - 2:
        raise ValueError(f"Only {len(usable)} of {len(target)} tensors matched the checkpoint")
    model.load_state_dict(usable, strict=False)
    return len(usable)


class Predictor:
    def __init__(self, model, device: str, size: tuple[int, int]):
        self.model = model
        self.device = device
        self.size = size

    def predict(self, image, *, size: tuple[int, int] | None = None):
        """Вернуть семантическую карту в координатах исходного изображения."""
        import numpy as np
        import torch
        import torch.nn.functional as functional

        picture = common.rgb_image(image)
        width, height = picture.size
        resize = size or self.size
        array = np.asarray(picture.resize(resize)).astype("float32") / 255.0
        tensor = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0).to(self.device)
        mean = torch.tensor([0.485, 0.456, 0.406], device=self.device)[None, :, None, None]
        std = torch.tensor([0.229, 0.224, 0.225], device=self.device)[None, :, None, None]
        with torch.inference_mode():
            logits = self.model((tensor - mean) / std)
            logits = functional.interpolate(logits, size=(height, width), mode="bilinear",
                                            align_corners=False)
        return common.SemanticPrediction((height, width), logits[0].cpu().numpy(),
                                         logits.argmax(dim=1)[0].cpu().numpy(),
                                         dict(CITYSCAPES_NAMES), logits)


def load(device: str = "cpu", size: tuple[int, int] = (1024, 512)):
    """Загрузить 19-классовый Cityscapes-чекпоинт."""
    model = _model(19)
    _load_state(model, common.download(WEIGHT_KEY))
    model = model.to(device).eval()
    return Predictor(model, device, size)


def train_step(device: str = "cpu"):
    """Дообучение головы на 3 класса из 19-классового чекпоинта."""
    import torch
    import torch.nn.functional as functional

    model = _model(3)
    used = _load_state(model, common.download(WEIGHT_KEY))
    model = model.train().to(device)
    image = torch.randn(2, 3, 128, 256, device=device)
    logits = model(image)
    target = torch.randint(0, 3, (logits.shape[0], *logits.shape[2:]), device=device)
    loss = functional.cross_entropy(logits, target)
    loss.backward()
    gradient = sum(parameter.grad.abs().sum().item()
                   for parameter in model.parameters() if parameter.grad is not None)
    return dict(num_classes=3, reused_tensors=used, loss=round(float(loss), 4),
                grad_sum=round(gradient, 4))


def smoke(image, device: str = "cpu"):
    import numpy as np

    spec = common.WEIGHTS[WEIGHT_KEY]
    start = time.time()
    predictor = load(device)
    load_seconds = round(time.time() - start, 3)
    start = time.time()
    prediction = predictor.predict(image)
    predict_seconds = round(time.time() - start, 3)
    values, counts = np.unique(prediction.class_map, return_counts=True)
    histogram = {CITYSCAPES_NAMES[int(value)]: int(count) for value, count in
                 zip(values, counts)}
    train = train_step(device)
    return dict(
        backend="pidnet",
        model="PIDNet-S (Cityscapes 19-class; fine-tune head to 3 classes)",
        weight=dict(filename=spec.filename, sha256=spec.sha256, url=spec.url,
                    license=spec.license, provenance=spec.provenance),
        source=dict(url=common.REPOS["pidnet"].url, commit=common.REPOS["pidnet"].commit),
        device=device,
        image=common.display_path(image),
        image_shape=list(prediction.image_shape),
        logits_shape=list(prediction.logits.shape),
        histogram=histogram,
        load_seconds=load_seconds,
        predict_seconds=predict_seconds,
        train_step=train,
    )


if __name__ == "__main__":
    import json
    import sys

    picture = sys.argv[1] if len(sys.argv) > 1 else str(
        common.ROOT / "data" / "export-1796395887" / "images" / "image_000001.png")
    print(json.dumps(smoke(picture), indent=2, ensure_ascii=False))

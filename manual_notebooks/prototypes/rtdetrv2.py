"""Прототип RT-DETRv2-S (r18vd, COCO) на официальных весах.

Загружает конфиг и веса из зафиксированного коммита lyuwenyu/RT-DETR,
строит deploy-модель, возвращает общий ``Prediction`` и проверяет autograd
одним шагом назад. Дополнительный ImageNet-чекпоинт backbone не скачивается:
``PResNet.pretrained`` принудительно выключен, потому что полные веса COCO
всё равно перезаписывают backbone.
"""
from __future__ import annotations

import sys

from . import common

CONFIG = "rtdetrv2_pytorch/configs/rtdetrv2/rtdetrv2_r18vd_120e_coco.yml"
WEIGHT_KEY = "rtdetrv2_r18vd"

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


def _configure():
    """Конфиг RT-DETRv2 без загрузки ImageNet-backbone."""
    repo = common.repo("rtdetr")
    if str(repo / "rtdetrv2_pytorch") not in sys.path:
        sys.path.insert(0, str(repo / "rtdetrv2_pytorch"))
    from src.core import YAMLConfig

    config = YAMLConfig(str(repo / CONFIG))
    config.yaml_cfg["PResNet"]["pretrained"] = False
    return config


class Predictor:
    def __init__(self, model, postprocessor, device: str):
        self.model = model
        self.postprocessor = postprocessor
        self.device = device

    def predict(self, image, *, conf: float = 0.3, imgsz: int = 640):
        """Вернуть ``Prediction`` в координатах исходного изображения."""
        import numpy as np
        import torch
        from scripts.contracts import Prediction

        picture = common.rgb_image(image)
        width, height = picture.size
        resized = np.asarray(picture.resize((imgsz, imgsz))).copy()
        tensor = (torch.from_numpy(resized).permute(2, 0, 1).float() / 255.0
                  ).unsqueeze(0).to(self.device)
        sizes = torch.tensor([[height, width]], device=self.device)
        with torch.inference_mode():
            labels, boxes, scores = self.postprocessor(self.model(tensor), sizes)
        labels = labels[0].cpu().numpy()
        boxes = boxes[0].cpu().numpy()
        scores = scores[0].cpu().numpy()
        keep = scores >= conf
        return Prediction((height, width), boxes[keep], scores[keep], labels[keep],
                          dict(COCO_NAMES), None, (labels, boxes, scores))


def load(device: str = "cpu"):
    """Построить модель и загрузить официальные веса COCO."""
    import torch

    config = _configure()
    model = config.model
    checkpoint = torch.load(common.download(WEIGHT_KEY), map_location="cpu",
                            weights_only=False)
    state = checkpoint.get("ema", checkpoint.get("model", checkpoint))
    if "module" in state:
        state = state["module"]
    model.load_state_dict(state)
    model = model.deploy().to(device).eval()
    return Predictor(model, config.postprocessor.deploy().to(device), device)


def train_step(device: str = "cpu"):
    """Один forward/backward с настоящим критерием RT-DETR на синтетике."""
    import torch

    config = _configure()
    model = config.model.train().to(device)
    tensor = torch.rand(1, 3, 320, 320, device=device)
    targets = [{
        "labels": torch.tensor([0], device=device),
        "boxes": torch.tensor([[0.5, 0.5, 0.2, 0.2]], device=device),
    }]
    output = model(tensor, targets)
    losses = config.criterion(output, targets)
    loss = sum(losses.values())
    loss.backward()
    gradient = sum(parameter.grad.abs().sum().item()
                   for parameter in model.parameters() if parameter.grad is not None)
    return dict(loss=round(float(loss.detach()), 4),
                parts={name: round(float(value.detach()), 4)
                       for name, value in losses.items()},
                grad_sum=round(gradient, 4))


def smoke(image, device: str = "cpu", conf: float = 0.3):
    """Полный прогон: загрузка, предсказание, один шаг обучения."""
    import time

    spec = common.WEIGHTS[WEIGHT_KEY]
    start = time.time()
    predictor = load(device)
    load_seconds = round(time.time() - start, 3)
    start = time.time()
    prediction = predictor.predict(image, conf=conf)
    predict_seconds = round(time.time() - start, 3)
    train = train_step(device)
    top = [
        dict(class_id=int(class_id), name=COCO_NAMES.get(int(class_id), str(class_id)),
             score=round(float(score), 4))
        for class_id, score in zip(prediction.class_ids[:3], prediction.scores[:3])
    ]
    return dict(
        backend="rtdetrv2",
        model="RT-DETRv2-S (r18vd, COCO 48.1 AP)",
        weight=dict(filename=spec.filename, sha256=spec.sha256, url=spec.url,
                    license=spec.license, provenance=spec.provenance),
        source=dict(url=common.REPOS["rtdetr"].url, commit=common.REPOS["rtdetr"].commit),
        device=device,
        image=common.display_path(image),
        image_shape=list(prediction.image_shape),
        detections=int(len(prediction.scores)),
        top=top,
        load_seconds=load_seconds,
        predict_seconds=predict_seconds,
        train_step=train,
    )


if __name__ == "__main__":
    import json
    import sys

    image = sys.argv[1] if len(sys.argv) > 1 else str(
        common.ROOT / "data" / "export-1796395887" / "images" / "image_000001.png")
    print(json.dumps(smoke(image), indent=2, ensure_ascii=False))

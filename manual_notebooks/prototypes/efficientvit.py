"""Прототип EfficientViT (B0, Cityscapes) для семантической сегментации.

Официальные веса лежат на Hugging Face. Репозиторий MIT Han Lab импортирует
необязательные зависимости (onnx, onnxsim, triton) даже для инференса, поэтому
прототип ставит минимальные заглушки для экспортных модулей. Это не обход
лицензии: заглушки не участвуют в вычислениях и нужны только на macOS/CPU.
"""
from __future__ import annotations

from pathlib import Path
import importlib.machinery
import sys
import time
import types

from . import common

WEIGHT_KEY = "efficientvit_seg_b0_cityscapes"
MODEL_NAME = "efficientvit-seg-b0-cityscapes"
CITYSCAPES_NAMES = {
    0: "road", 1: "sidewalk", 2: "building", 3: "wall", 4: "fence", 5: "pole",
    6: "traffic light", 7: "traffic sign", 8: "vegetation", 9: "terrain",
    10: "sky", 11: "person", 12: "rider", 13: "car", 14: "truck", 15: "bus",
    16: "train", 17: "motorcycle", 18: "bicycle",
}


def _stub(name: str):
    module = types.ModuleType(name)
    module.__spec__ = importlib.machinery.ModuleSpec(name, loader=None)
    module.__path__ = []
    sys.modules[name] = module
    return module


def _optional(name: str) -> bool:
    """Импортировать необязательную зависимость, не падая на macOS/CPU."""
    try:
        __import__(name)
        return True
    except Exception:
        sys.modules.pop(name, None)
        return False


def _shims() -> None:
    """Подготовить импорт репозитория без GPU-зависимостей и экспорта."""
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


def _create(weight: Path):
    _shims()
    repo = common.repo("efficientvit")
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    from efficientvit.seg_model_zoo import create_efficientvit_seg_model

    return create_efficientvit_seg_model(MODEL_NAME, pretrained=True,
                                         weight_url=str(weight))


def _replace_head(model, num_classes: int) -> None:
    """Заменить 19-классовую голову на ``num_classes`` (fine-tune)."""
    import torch.nn as nn

    last = model.head.output_ops[0].op_list[-1]
    channels = last.conv.in_channels
    last.conv = nn.Conv2d(channels, num_classes, kernel_size=1, bias=True)


class Predictor:
    def __init__(self, model, device: str, size: tuple[int, int]):
        self.model = model
        self.device = device
        self.size = size

    def predict(self, image, *, size: tuple[int, int] | None = None):
        import numpy as np
        import torch
        import torch.nn.functional as functional

        picture = common.rgb_image(image)
        width, height = picture.size
        array = np.asarray(picture.resize(size or self.size)).astype("float32") / 255.0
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
    model = _create(common.download(WEIGHT_KEY))
    return Predictor(model.to(device).eval(), device, size)


def train_step(device: str = "cpu"):
    """Заменить голову на 3 класса и выполнить один backward."""
    import torch
    import torch.nn.functional as functional

    model = _create(common.download(WEIGHT_KEY))
    _replace_head(model, 3)
    model = model.train().to(device)
    image = torch.randn(2, 3, 128, 256, device=device)
    logits = model(image)
    target = torch.randint(0, 3, (logits.shape[0], *logits.shape[2:]), device=device)
    loss = functional.cross_entropy(logits, target)
    loss.backward()
    gradient = sum(parameter.grad.abs().sum().item()
                   for parameter in model.parameters() if parameter.grad is not None)
    return dict(num_classes=3, loss=round(float(loss), 4), grad_sum=round(gradient, 4))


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
        backend="efficientvit",
        model="EfficientViT-B0 (Cityscapes 19-class; head replaced for 3 classes)",
        weight=dict(filename=spec.filename, sha256=spec.sha256, url=spec.url,
                    license=spec.license, provenance=spec.provenance),
        source=dict(url=common.REPOS["efficientvit"].url,
                    commit=common.REPOS["efficientvit"].commit),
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

    picture = sys.argv[1] if len(sys.argv) > 1 else str(
        common.ROOT / "data" / "export-1796395887" / "images" / "image_000001.png")
    print(json.dumps(smoke(picture), indent=2, ensure_ascii=False))

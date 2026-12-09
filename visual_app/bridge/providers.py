"""Доступность пакетов провайдеров в интерпретаторе, который запускает мост.

Модели реестра описывают реализацию, а не окружение: один и тот же адаптер
может быть недоступен, потому что пакета нет в выбранном интерпретаторе или
его версия не совпадает с закреплённой адаптером. Проверка читает метаданные
пакета и не импортирует SDK, поэтому discovery остаётся лёгким.
"""
from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

# Пакеты, без которых адаптер не выполнит ни одной операции. `None` означает,
# что версия не фиксируется и достаточно наличия пакета.
_REQUIREMENTS = {
    "ultralytics": (("ultralytics", None),),
    "rfdetr": (("rfdetr", "1.12.1"),),
    "mmdetection": (("mmdet", "3.3.0"), ("mmcv", None)),
    "rtdetrv2": (("torch", None), ("faster-coco-eval", None), ("tensorboard", None)),
    "pidnet": (("torch", None), ("opencv-python", None)),
    "efficientvit": (("torch", None), ("timm", None), ("omegaconf", None),
                     ("segment-anything", None)),
}
# MMDetection нельзя поставить в то же окружение, что Ultralytics и RF-DETR:
# ему нужны Python 3.11, torch 2.1 и mmcv 2.1 (manual_notebooks/README.md).
_MMDETECTION_HINT = (
    "MMDetection запускается из отдельного окружения Python 3.11 с torch 2.1 "
    "и mmcv 2.1 — см. manual_notebooks/README.md"
)


def installed(name: str) -> str | None:
    """Версия установленного пакета или None, если пакета нет."""
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def blocker(spec) -> str | None:
    """Причина, по которой модель не запустится в этом интерпретаторе."""
    requirements = _REQUIREMENTS.get(spec.backend)
    if not requirements:
        return None
    for package, expected in requirements:
        current = installed(package)
        if current is None:
            reason = f"пакет {package} не установлен в выбранном интерпретаторе"
            if spec.backend == "mmdetection":
                reason = f"{reason}. {_MMDETECTION_HINT}"
            return reason
        if expected is not None and current != expected:
            return f"нужен {package}=={expected}, установлен {current}"
    return None

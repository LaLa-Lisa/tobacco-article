"""Фабрика бэкендов: импорт каталога не загружает пакеты провайдеров."""
from ..contracts import ModelSpec


def get_backend(spec: ModelSpec):
    if spec.backend == "ultralytics":
        from .ultralytics import UltralyticsBackend
        return UltralyticsBackend()
    if spec.backend == "mmdetection" and spec.operations:
        from .mmdetection import MMDetectionBackend
        return MMDetectionBackend()
    if spec.backend == "rfdetr":
        from .rfdetr import RFDETRBackend
        return RFDETRBackend()
    if spec.backend == "rtdetrv2" and spec.operations:
        from .rtdetrv2 import RTDETRv2Backend
        return RTDETRv2Backend()
    if spec.backend == "pidnet" and spec.operations:
        from .pidnet import PIDNetBackend
        return PIDNetBackend()
    if spec.backend == "efficientvit" and spec.operations:
        from .efficientvit import EfficientViTBackend
        return EfficientViTBackend()
    raise NotImplementedError(spec.note or f"Backend {spec.backend!r} is not implemented")

"""Структуры данных, независимые от провайдера. Импорт не загружает библиотеки машинного обучения."""
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol


class UnsupportedOperation(NotImplementedError):
    """Операция недоступна; ошибка определяется до начала обучения."""


@dataclass(frozen=True)
class ModelSpec:
    id: str
    backend: str | None
    task: str
    constructor: str | None = None
    checkpoint: str | None = None
    operations: frozenset[str] = frozenset()
    note: str = ""
    # Провайдеры с парой «конфиг + веса» хранят имя файла конфига в реестре;
    # download публикует его рядом с весами, load читает его вместе с чекпоинтом.
    config: str | None = None
    url: str | None = None
    sha256: str | None = None

    def unavailable_reason(self, operation: str) -> str | None:
        if self.backend not in {"ultralytics", "rfdetr", "mmdetection", "rtdetrv2",
                                "pidnet", "efficientvit"}:
            return self.note or f"Backend {self.backend!r} is not implemented"
        if not self.operations and self.note:
            return self.note
        if not self.checkpoint:
            return "Requires a concrete variant/checkpoint in MODELS_REGESTRY"
        if operation not in self.operations:
            return f"{operation} is not supported by this integration"
        return None


@dataclass(frozen=True)
class ModelArtifacts:
    checkpoint: Path
    config: Path | None = None


@dataclass(frozen=True)
class DatasetSpec:
    yaml: Path
    task: str = "detect"


@dataclass(frozen=True)
class TrainConfig:
    epochs: int = 5
    image_size: int = 640
    batch: int = 1
    device: str = "cpu"
    seed: int = 0
    options: dict[str, Any] = field(default_factory=dict)
    backend_options: dict[str, dict[str, Any]] = field(default_factory=dict)

    def options_for(self, backend: str) -> dict[str, Any]:
        return {**self.options, **self.backend_options.get(backend, {})}


@dataclass(frozen=True)
class TrainingRun:
    model_id: str
    directory: Path
    best_artifacts: ModelArtifacts
    last_artifacts: ModelArtifacts
    manifest: Path
    metrics: dict[str, Any]


@dataclass
class Prediction:
    """Массивы NumPy на CPU: рамки xyxy и булевы маски в координатах исходного изображения.

    Для сегментации по подсказкам без семантических классов class_ids/names равны None.
    native хранит исходный результат провайдера, включая средства визуализации.
    """
    image_shape: tuple[int, int]
    boxes_xyxy: Any
    scores: Any
    class_ids: Any
    names: dict[int, str] | None
    masks: Any
    native: Any


class Predictor(Protocol):
    def footprint_module(self, *, prompts: dict | None = None) -> Any: ...

    def predict(self, image: Any, *, prompts: dict | None = None, **options) -> list[Prediction]: ...


class Backend(Protocol):
    def download(self, spec: ModelSpec) -> ModelArtifacts: ...
    def train(self, spec: ModelSpec, initial: ModelArtifacts,
              dataset: DatasetSpec, config: TrainConfig) -> TrainingRun: ...
    def load(self, spec: ModelSpec, artifacts: ModelArtifacts, device: str) -> Predictor: ...

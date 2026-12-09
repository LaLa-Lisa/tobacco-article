"""Общие утилиты прототипов: загрузка весов, клонирование и метки семантики.

Модуль не импортирует torch/numpy на уровне пакета: проверки реестра и путей
должны оставаться дешёвыми. Файлы весов и клоны репозиториев лежат в
игнорируемых каталогах ``weights/prototypes`` и ``experiments/.prototypes``.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from typing import Any
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[2]
MANUAL = ROOT / "manual_notebooks"
PROTOTYPES_DIR = ROOT / "experiments" / ".prototypes"
WEIGHTS_DIR = ROOT / "weights" / "prototypes"
RESULTS = Path(__file__).resolve().parent / "results.json"

if str(MANUAL) not in sys.path:
    sys.path.insert(0, str(MANUAL))


@dataclass(frozen=True)
class Weight:
    """Проверенный файл весов: URL, SHA-256 и происхождение."""

    key: str
    filename: str
    url: str
    sha256: str
    license: str
    provenance: str


@dataclass(frozen=True)
class Repo:
    """Зафиксированный исходный код провайдера."""

    key: str
    url: str
    commit: str
    sparse: tuple[str, ...]


@dataclass
class SemanticPrediction:
    """Результат семантической модели: карта классов, а не рамки.

    Общий контракт ``Prediction`` рассчитан на детекции; этот тип показывает
    разрыв, который придётся закрыть при интеграции семантических провайдеров.
    """

    image_shape: tuple[int, int]
    logits: Any
    class_map: Any
    names: dict[int, str]
    native: Any


# Официальные веса RT-DETRv2 и EfficientViT; для PIDNet официальные ссылки
# автора недоступны (проверено 2026-12-08), поэтому используется HF-зеркало
# с явным происхождением от коммита 4c158cf. Совпадение выходов с копией
# Qualcomm AI Hub проверено побитово (max abs diff = 0.0).
WEIGHTS: dict[str, Weight] = {
    "rtdetrv2_r18vd": Weight(
        key="rtdetrv2_r18vd",
        filename="rtdetrv2_r18vd_120e_coco_rerun_48.1.pth",
        url="https://github.com/lyuwenyu/storage/releases/download/v0.2/"
            "rtdetrv2_r18vd_120e_coco_rerun_48.1.pth",
        sha256="2ace52184b620204004509b72752ac7bfe64aadaf7fc1d076b18df8ab5a5c77e",
        license="Apache-2.0",
        provenance="Official lyuwenyu/RT-DETR release v0.2; RT-DETRv2-S, COCO 48.1 AP",
    ),
    "pidnet_s": Weight(
        key="pidnet_s",
        filename="LibrePIDNets-sem.pt",
        url="https://huggingface.co/LibreYOLO/LibrePIDNets-sem/resolve/main/"
            "LibrePIDNets-sem.pt",
        sha256="7a59373a7dc1686021fdf1cca051dd24c8b7e84c7fe01db595446568e2a32350",
        license="MIT",
        provenance="HF mirror of XuJiacong/PIDNet commit 4c158cf; all 453 base tensors "
                   "and outputs are identical to the Qualcomm AI Hub copy (SHA-256 b51aa935...)",
    ),
    "efficientvit_seg_b0_cityscapes": Weight(
        key="efficientvit_seg_b0_cityscapes",
        filename="efficientvit_seg_b0_cityscapes.pt",
        url="https://huggingface.co/han-cai/efficientvit-seg/resolve/main/"
            "efficientvit_seg_b0_cityscapes.pt",
        sha256="923d6fdd5e93640cc0c2f3f213764f34e80b477cd98a6b294d870ea6df5acc50",
        license="Apache-2.0",
        provenance="Official han-cai/efficientvit-seg (MIT Han Lab) HF checkpoint; "
                   "EfficientViT-B0 Cityscapes, 75.65 mIoU",
    ),
}

REPOS: dict[str, Repo] = {
    "rtdetr": Repo(
        key="rtdetr",
        url="https://github.com/lyuwenyu/RT-DETR.git",
        commit="0e359ab8821311d31108c3956111bf261a556056",
        sparse=("rtdetrv2_pytorch",),
    ),
    "pidnet": Repo(
        key="pidnet",
        url="https://github.com/XuJiacong/PIDNet.git",
        commit="4c158cf24ce432f0a8cb43364fae38d93cee0dc3",
        sparse=("models", "configs", "datasets", "utils", "tools"),
    ),
    "efficientvit": Repo(
        key="efficientvit",
        url="https://github.com/mit-han-lab/efficientvit.git",
        commit="de7d7733cc0329f391b33f1f459271562ec27bd5",
        sparse=("efficientvit",),
    ),
}


def digest(path: Path | str) -> str:
    """SHA-256 файла."""
    hasher = sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def download(key: str) -> Path:
    """Скачать веса во временный файл и опубликовать после проверки SHA-256."""
    spec = WEIGHTS[key]
    destination = WEIGHTS_DIR / spec.filename
    if destination.is_file() and digest(destination) == spec.sha256:
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".part")
    request = Request(spec.url, headers={"User-Agent": "tobacco-backend-prototype/1.0"})
    try:
        with urlopen(request, timeout=120) as response, temporary.open("wb") as output:
            while chunk := response.read(1 << 20):
                output.write(chunk)
        actual = digest(temporary)
        if actual != spec.sha256:
            raise ValueError(f"{key}: SHA-256 mismatch: expected {spec.sha256}, got {actual}")
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def repo(key: str) -> Path:
    """Клонировать код провайдера на зафиксированном коммите (один раз).

    Используется частичная и разреженная выгрузка, чтобы не копировать
    демонстрационные изображения и веса репозитория.
    """
    spec = REPOS[key]
    destination = PROTOTYPES_DIR / key
    if (destination / ".git").is_dir():
        if all((destination / member).exists() for member in spec.sparse):
            return destination
        import shutil

        shutil.rmtree(destination, ignore_errors=True)
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        subprocess.run(["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse",
                        spec.url, str(destination)], check=True)
        subprocess.run(["git", "-C", str(destination), "sparse-checkout", "set",
                        *spec.sparse], check=True)
        head = subprocess.check_output(["git", "-C", str(destination), "rev-parse", "HEAD"],
                                       text=True).strip()
        if head != spec.commit:
            subprocess.run(["git", "-C", str(destination), "fetch", "--depth", "1", "origin",
                            spec.commit], check=True)
            subprocess.run(["git", "-C", str(destination), "checkout", "--detach",
                            "FETCH_HEAD"], check=True)
    except Exception:
        import shutil

        shutil.rmtree(destination, ignore_errors=True)
        raise
    return destination


def rgb_image(image):
    """Привести путь/PIL/BGR-массив к PIL RGB."""
    import numpy as np
    from PIL import Image

    if isinstance(image, (str, Path)):
        return Image.open(image).convert("RGB")
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    array = np.asarray(image)
    if array.dtype == np.uint8 and array.ndim == 3 and array.shape[2] == 3:
        return Image.fromarray(array[..., ::-1])
    raise ValueError("Expected an image path, PIL image or uint8 HxWx3 BGR array")


def display_path(image) -> str:
    """Путь для отчёта: относительный к корню репозитория, если возможно."""
    if not isinstance(image, (str, Path)):
        return "in-memory"
    path = Path(image).resolve()
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def semantic_label_ids(mask, mapping: dict[int, int] | None = None):
    """Перевести значения масок датасета в trainIds семантического провайдера.

    По умолчанию: почва (0) → 0, табак (1) → 1, сорняк (2) → 2.
    Неизвестное значение — ошибка, а не молчаливый ignore.
    """
    import numpy as np

    mapping = {0: 0, 1: 1, 2: 2} if mapping is None else mapping
    mask = np.asarray(mask)
    unknown = sorted(set(np.unique(mask).tolist()) - set(mapping))
    if unknown:
        raise ValueError(f"Unexpected mask values: {unknown}")
    output = np.full(mask.shape, 255, dtype=np.uint8)
    for source, target in mapping.items():
        output[mask == source] = target
    return output


def record(payload: dict) -> None:
    """Сохранить результат прогона в общий results.json."""
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    current = json.loads(RESULTS.read_text()) if RESULTS.is_file() else {}
    current[payload["backend"]] = payload
    RESULTS.write_text(json.dumps(current, indent=2, sort_keys=True) + "\n")

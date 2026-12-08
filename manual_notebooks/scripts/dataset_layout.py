"""Общий разбор data.yaml, выборок и метаданных локального YOLO-датасета.

Модуль не импортирует провайдеров и не меняет файлы датасета: он только
разрешает пути так же, как это делает загрузчик Ultralytics, чтобы
производные датасеты (`semantic_dataset.py`, `seg_dataset.py`) читали один и
тот же набор изображений и масок.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"})
TOBACCO = "tobacco"
DEFAULT_TOBACCO_VALUE = 1
CATEGORIES_FILE = Path("annotations") / "instances.json"


def resolve_root(yaml_path: Path, raw: dict) -> Path:
    """Корень датасета: `path` из YAML или каталог самого YAML."""
    value = raw.get("path")
    if value:
        root = Path(str(value)).expanduser()
        return root if root.is_absolute() else (yaml_path.parent / root).resolve()
    return yaml_path.parent


def resolve_entry(root: Path, value) -> str | list[str]:
    """Путь выборки в абсолютном виде; список сохраняет структуру исходного YAML."""
    entries = value if isinstance(value, list) else [value]
    resolved = []
    for entry in entries:
        path = Path(str(entry)).expanduser()
        resolved.append(str(path if path.is_absolute() else (root / path).resolve()))
    return resolved if isinstance(value, list) else resolved[0]


def split_images(entry) -> list[Path]:
    """Изображения выборки: каталог, файл списка или список таких путей."""
    entries = entry if isinstance(entry, list) else [entry]
    images: list[Path] = []
    for item in entries:
        path = Path(str(item))
        if path.is_dir():
            images.extend(sorted(p for p in path.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES))
        elif path.is_file():
            # Так же, как загрузчик Ultralytics: строки `./...` относятся к каталогу списка,
            # остальные относительные строки — к текущему каталогу.
            parent = path.parent
            for line in path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                candidate = parent / line[2:] if line.startswith("./") else Path(line)
                images.append(candidate)
        else:
            raise FileNotFoundError(f"Split not found: {path}")
    # Повтор одного кадра в списке не должен удваивать файлы в выборке.
    return list(dict.fromkeys(images))


def sibling_path(image: Path, directory: str, suffix: str) -> Path:
    """Файл рядом с изображением: каталог `images` заменяется на `directory`."""
    text = str(image)
    marker = f"{os.sep}images{os.sep}"
    if marker not in text:
        raise ValueError(
            f"No 'images' directory in the image path: {image}. "
            f"Files are resolved by replacing images -> {directory}."
        )
    replaced = f"{os.sep}{directory}{os.sep}".join(text.rsplit(marker, 1))
    return Path(replaced.rsplit(".", 1)[0] + suffix)


def mask_path(image: Path, masks_dir: str) -> Path:
    """Маска для изображения по тому же правилу, что и загрузчик Ultralytics."""
    return sibling_path(image, masks_dir, ".png")


def class_names(raw: dict) -> list[str]:
    """Имена классов из YAML: словарь индексируется от нуля, иначе список."""
    names = raw.get("names")
    if isinstance(names, dict):
        indexed = {int(key): value for key, value in names.items()}
        if len(indexed) != len(names) or sorted(indexed) != list(range(len(indexed))):
            raise ValueError("Class IDs must be contiguous from zero")
        names = [indexed[key] for key in range(len(indexed))]
    if not isinstance(names, list) or not names or not all(isinstance(name, str) and name for name in names):
        raise ValueError("Dataset names must be a nonempty list of class names")
    return names


def tobacco_index(names: list[str]) -> int:
    """Индекс класса `tobacco` в списке имён."""
    for index, name in enumerate(names):
        if name.strip().lower() == TOBACCO:
            return index
    raise ValueError(f"В names нет класса {TOBACCO!r}: {names}")


def coco_tobacco_value(root: Path) -> tuple[int, str]:
    """Значение маски для табака из метаданных COCO, иначе — соглашение датасета."""
    path = Path(root) / CATEGORIES_FILE
    if path.is_file():
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except ValueError as exc:
            raise ValueError(f"Cannot parse {path}: {exc}") from exc
        categories = record.get("categories") if isinstance(record, dict) else None
        if isinstance(categories, list):
            for category in categories:
                if not isinstance(category, dict):
                    continue
                name = str(category.get("name") or "").strip().lower()
                if name == TOBACCO and "id" in category:
                    return int(category["id"]), CATEGORIES_FILE.as_posix()
            raise ValueError(f"No {TOBACCO!r} category in {path}")
    return DEFAULT_TOBACCO_VALUE, "default mask convention"

"""Подготовка обучения семантической сегментации только по табаку.

Датасет хранит попиксельную разметку отдельными PNG-масками: 0 — фон,
1 — табак, 2 — сорняки. Обучение ограничивается табаком, поэтому значения
остальных классов переводятся в метку 255 (`ignore`): модель не учится
предсказывать сорняки, а пиксели weed не дают ни положительного, ни
отрицательного сигнала.

Модуль не импортирует Ultralytics: он только читает YAML, списки выборок и
маски, затем записывает производный YAML рядом с каталогом запуска.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import yaml

# Каталоги масок в порядке предпочтения: так же ищет предпросмотр visual_app.
MASK_DIRECTORIES = ("semantic_masks", "masks", "gt_masks")
# Попиксельная разметка: 0 — фон, 1 — табак, 2 — сорняки.
BACKGROUND = 0
TARGET = 1
IGNORE = 255
DEFAULT_TOBACCO_VALUE = 1
TOBACCO = "tobacco"
CATEGORIES_FILE = Path("annotations") / "instances.json"
IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"})
SPLIT_KEYS = ("train", "val", "test")


@dataclass(frozen=True)
class SemanticStage:
    """Производный YAML семантического обучения и его происхождение."""

    yaml: Path
    root: Path
    masks_dir: str
    tobacco_value: int
    tobacco_source: str
    ignored_values: tuple[int, ...]
    mapping: dict[int, int]
    mask_count: int
    splits: dict[str, int]
    dropped_splits: tuple[str, ...]

    def provenance(self) -> dict:
        """Описание подготовки для манифеста запуска."""
        return {
            "yaml": str(self.yaml),
            "root": str(self.root),
            "masks_dir": self.masks_dir,
            "class": {"name": TOBACCO, "index": 0, "source_value": self.tobacco_value},
            "tobacco_source": self.tobacco_source,
            "ignored_values": list(self.ignored_values),
            "label_mapping": {str(key): value for key, value in self.mapping.items()},
            "mask_count": self.mask_count,
            "splits": dict(self.splits),
            "dropped_splits": list(self.dropped_splits),
        }


def _resolve_root(yaml_path: Path, raw: dict) -> Path:
    value = raw.get("path")
    if value:
        root = Path(str(value)).expanduser()
        return root if root.is_absolute() else (yaml_path.parent / root).resolve()
    return yaml_path.parent


def _resolve_entry(root: Path, value) -> str | list[str]:
    """Путь выборки в абсолютном виде; список сохраняет структуру исходного YAML."""
    entries = value if isinstance(value, list) else [value]
    resolved = []
    for entry in entries:
        path = Path(str(entry)).expanduser()
        resolved.append(str(path if path.is_absolute() else (root / path).resolve()))
    return resolved if isinstance(value, list) else resolved[0]


def _split_images(entry) -> list[Path]:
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
            raise FileNotFoundError(f"Выборка не найдена: {path}")
    # Повтор одного кадра в списке не должен удваивать маску в выборке.
    return list(dict.fromkeys(images))


def _mask_path(image: Path, masks_dir: str) -> Path:
    """Маска для изображения по тому же правилу, что и загрузчик Ultralytics."""
    text = str(image)
    marker = f"{os.sep}images{os.sep}"
    if marker not in text:
        raise ValueError(
            f"В пути изображения нет каталога images: {image}. "
            f"Маски ищутся заменой images → {masks_dir}."
        )
    replaced = f"{os.sep}{masks_dir}{os.sep}".join(text.rsplit(marker, 1))
    return Path(replaced.rsplit(".", 1)[0] + ".png")


def _masks_directory(root: Path, requested: str | None) -> str:
    if requested:
        name = Path(str(requested)).name
        if (root / name).is_dir():
            return name
        raise FileNotFoundError(f"Каталог масок не найден: {root / name}")
    for name in MASK_DIRECTORIES:
        if (root / name).is_dir():
            return name
    raise FileNotFoundError(
        f"В датасете нет каталога масок ({', '.join(MASK_DIRECTORIES)}): {root}"
    )


def _tobacco_value(root: Path) -> tuple[int, str]:
    """Значение маски для табака из метаданных COCO, иначе — соглашение датасета."""
    path = root / CATEGORIES_FILE
    if path.is_file():
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except ValueError as exc:
            raise ValueError(f"Не удалось разобрать {path}: {exc}") from exc
        categories = record.get("categories") if isinstance(record, dict) else None
        if isinstance(categories, list):
            for category in categories:
                if not isinstance(category, dict):
                    continue
                name = str(category.get("name") or "").strip().lower()
                if name == TOBACCO and "id" in category:
                    return int(category["id"]), CATEGORIES_FILE.as_posix()
            raise ValueError(f"В {path} нет категории {TOBACCO!r}")
    return DEFAULT_TOBACCO_VALUE, "default mask convention"


def _mask_values(paths: list[Path]) -> set[int]:
    """Все значения, встречающиеся в масках; маски весят килобайты, проход дешёвый.

    Чтение через OpenCV повторяет `SemanticDataset.load_mask`, чтобы значения
    в YAML-маппинге совпадали с теми, что увидит загрузчик.
    """
    import cv2
    import numpy as np

    values: set[int] = set()
    for path in paths:
        mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise ValueError(f"Маска не читается: {path}")
        values.update(int(value) for value in np.unique(mask))
    return values


def stage_semantic_dataset(
    yaml_path: Path,
    output_dir: Path,
    *,
    masks_dir: str | None = None,
) -> SemanticStage:
    """Записать YAML семантического обучения, где цель — только табак.

    Исходный YAML и маски не изменяются: производный YAML лежит рядом с
    каталогом запуска и ссылается на исходные выборки по абсолютным путям.
    """
    yaml_path = Path(yaml_path).expanduser()
    if not yaml_path.is_file():
        raise FileNotFoundError(f"Dataset YAML not found: {yaml_path}")
    raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Ожидался словарь в {yaml_path}")
    root = _resolve_root(yaml_path, raw)
    if not root.is_dir():
        raise FileNotFoundError(f"Каталог датасета не найден: {root}")
    if "train" not in raw or "val" not in raw:
        raise ValueError("В data.yaml нужны ключи train и val")
    masks_name = _masks_directory(root, masks_dir)

    split_images: dict[str, list[Path]] = {}
    split_masks: dict[str, list[Path]] = {}
    resolved_entries: dict[str, str | list[str]] = {}
    dropped: list[str] = []
    for key in SPLIT_KEYS:
        if not raw.get(key):
            continue
        resolved = _resolve_entry(root, raw[key])
        images = _split_images(resolved)
        if not images:
            raise ValueError(f"Выборка {key} пуста: {raw[key]}")
        masks = [_mask_path(image, masks_name) for image in images]
        missing = [mask for mask in masks if not mask.is_file()]
        if missing:
            if key == "test":
                # test не участвует в обучении: неполную выборку просто не переносим.
                dropped.append(key)
                continue
            preview = ", ".join(mask.name for mask in missing[:3])
            raise FileNotFoundError(
                f"Нет масок для {len(missing)} изображений выборки {key}: {preview}. "
                f"Маски ожидаются в {root / masks_name}."
            )
        split_images[key] = images
        split_masks[key] = masks
        resolved_entries[key] = resolved

    for required in ("train", "val"):
        if required not in resolved_entries:
            raise ValueError(f"Выборка {required} отсутствует или пуста в {yaml_path}")

    tobacco_value, tobacco_source = _tobacco_value(root)
    if tobacco_value == BACKGROUND:
        raise ValueError("Значение табака в масках не может совпадать с фоном")
    present = _mask_values([mask for masks in split_masks.values() for mask in masks])
    if tobacco_value not in present:
        raise ValueError(
            f"Значение табака {tobacco_value} не встречается в масках "
            f"(найдены значения: {sorted(present)})"
        )
    ignored = tuple(sorted(value for value in present if value not in {BACKGROUND, tobacco_value}))
    mapping = {BACKGROUND: BACKGROUND, tobacco_value: TARGET}
    mapping.update({value: IGNORE for value in ignored})

    payload: dict = {"path": str(root)}
    for key in SPLIT_KEYS:
        if key in resolved_entries:
            payload[key] = resolved_entries[key]
    payload["masks_dir"] = masks_name
    payload["names"] = {0: TOBACCO}
    payload["nc"] = 1
    payload["label_mapping"] = mapping
    header = (
        f"# Семантическая сегментация табака: маска {tobacco_value} → класс 0, "
        f"остальные классы ({', '.join(str(v) for v in ignored) or '—'}) → {IGNORE} (ignore).\n"
        "# Файл создан visual_app; исходный data.yaml и маски не изменены.\n"
    )
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    staged = output_dir / "semantic.yaml"
    staged.write_text(
        header + yaml.safe_dump(payload, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    return SemanticStage(
        yaml=staged,
        root=root,
        masks_dir=masks_name,
        tobacco_value=tobacco_value,
        tobacco_source=tobacco_source,
        ignored_values=ignored,
        mapping=mapping,
        mask_count=sum(len(masks) for masks in split_masks.values()),
        splits={key: len(images) for key, images in split_images.items()},
        dropped_splits=tuple(dropped),
    )

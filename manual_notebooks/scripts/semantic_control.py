"""Трёхклассовая семантическая разметка «почва / табак / сорняк».

Исходный датасет хранит PNG-маски со значениями 0, 1, 2. Для семантического
контроля эти значения уже являются идентификаторами классов, поэтому маппинг
не нужен: soil=0, tobacco=1, weed=2. Разбиения train/val/test сохраняются,
исходные файлы не изменяются. YAML с абсолютными путями и SHA-256 файлов
используется обучением и попадает в манифест запуска.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import yaml

from .dataset_layout import mask_path, resolve_entry, resolve_root, split_images

CLASS_NAMES = ("soil", "tobacco", "weed")
MASK_VALUES = {0: 0, 1: 1, 2: 2}
MASK_DIRECTORIES = ("semantic_masks", "masks", "gt_masks")
SPLIT_KEYS = ("train", "val", "test")


def _digest(path: Path) -> str:
    hasher = sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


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
        f"В датасете нет каталога масок ({', '.join(MASK_DIRECTORIES)}): {root}")


def _mask_values(path: Path) -> set[int]:
    import numpy as np
    from PIL import Image

    with Image.open(path) as mask:
        return {int(value) for value in np.unique(np.asarray(mask))}


@dataclass(frozen=True)
class SemanticControlStage:
    yaml: Path
    root: Path
    masks_dir: str
    names: tuple[str, ...]
    mapping: dict[int, int]
    splits: dict[str, list[dict]]
    mask_count: int
    dropped_splits: tuple[str, ...]

    def provenance(self) -> dict:
        return {
            "yaml": str(self.yaml),
            "root": str(self.root),
            "masks_dir": self.masks_dir,
            "names": list(self.names),
            "label_mapping": {str(key): value for key, value in self.mapping.items()},
            "mask_count": self.mask_count,
            "splits": {key: len(members) for key, members in self.splits.items()},
            "dropped_splits": list(self.dropped_splits),
            "split_members": {key: [dict(member) for member in members]
                              for key, members in self.splits.items()},
        }


def stage_semantic_control(yaml_path: Path, output_dir: Path, *,
                           masks_dir: str | None = None, hash_files: bool = True):
    """Проверить маски и записать YAML трёхклассового обучения."""
    yaml_path = Path(yaml_path).expanduser()
    if not yaml_path.is_file():
        raise FileNotFoundError(f"Dataset YAML not found: {yaml_path}")
    raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Ожидался словарь в {yaml_path}")
    root = resolve_root(yaml_path, raw)
    if not root.is_dir():
        raise FileNotFoundError(f"Каталог датасета не найден: {root}")
    if "train" not in raw or "val" not in raw:
        raise ValueError("В data.yaml нужны ключи train и val")
    masks_name = _masks_directory(root, masks_dir)

    splits: dict[str, list[dict]] = {}
    dropped: list[str] = []
    for key in SPLIT_KEYS:
        if not raw.get(key):
            continue
        entry = resolve_entry(root, raw[key])
        images = split_images(entry)
        if not images:
            raise ValueError(f"Выборка {key} пуста: {raw[key]}")
        members = []
        for image in images:
            mask = mask_path(image, masks_name)
            if not mask.is_file():
                if key == "test":
                    continue
                raise FileNotFoundError(f"Нет маски для {image}: ожидалась {mask}")
            values = _mask_values(mask)
            unknown = sorted(values - set(MASK_VALUES))
            if unknown:
                raise ValueError(
                    f"Маска {mask} содержит значения {unknown}; ожидались 0/1/2")
            members.append({"image": str(image), "mask": str(mask)})
        if key == "test" and len(members) != len(images):
            dropped.append(key)
        if members:
            splits[key] = members

    for required in ("train", "val"):
        if required not in splits:
            raise ValueError(f"Выборка {required} отсутствует или пуста в {yaml_path}")

    if hash_files:
        for members in splits.values():
            for member in members:
                member["image_sha256"] = _digest(Path(member["image"]))
                member["mask_sha256"] = _digest(Path(member["mask"]))

    payload = {
        "path": str(root),
        "masks_dir": masks_name,
        "names": {index: name for index, name in enumerate(CLASS_NAMES)},
        "nc": len(CLASS_NAMES),
        "label_mapping": {str(key): value for key, value in MASK_VALUES.items()},
    }
    for key in SPLIT_KEYS:
        if key in splits:
            payload[key] = [member["image"] for member in splits[key]]
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    staged = output_dir / "semantic.yaml"
    staged.write_text(
        "# Трёхклассовая семантика: 0=soil, 1=tobacco, 2=weed.\n"
        "# Файл создан адаптером; исходный data.yaml и маски не изменены.\n"
        + yaml.safe_dump(payload, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    return SemanticControlStage(
        yaml=staged,
        root=root,
        masks_dir=masks_name,
        names=CLASS_NAMES,
        mapping=MASK_VALUES,
        splits=splits,
        mask_count=sum(len(members) for members in splits.values()),
        dropped_splits=tuple(dropped),
    )

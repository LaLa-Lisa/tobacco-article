"""Подготовка обучения сегментации экземпляров по рамкам и маске табака.

Датасет хранит разметку только рамками (YOLO `detect`), а попиксельные маски —
отдельными PNG класса `tobacco`. Ultralytics и RF-DETR для задачи `segment`
ожидают полигоны, поэтому модуль строит производный YOLO-seg каталог рядом с каталогом
запуска: рамка ∩ маска табака → крупнейшая 8-связная компонента → упрощённый
полигон. Исходные YAML, разметка и маски не изменяются.

Модуль не импортирует Ultralytics: он только читает данные и записывает
`<run>/segment/data.yaml`, символьные ссылки на изображения и полигональные
labels. Происхождение разметки попадает в манифест запуска.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from .dataset_layout import (
    TOBACCO,
    class_names,
    coco_tobacco_value,
    mask_path,
    resolve_entry,
    resolve_root,
    sibling_path,
    split_images,
    tobacco_index,
)

# Производный каталог внутри каталога запуска; исходный датасет не меняется.
STAGED_DIRECTORY = "segment"
# Компонента из одного пикселя — шум маски, а не объект.
MIN_COMPONENT_PIXELS = 2
# Полигон без площади превращается в пустую маску и не даёт сигнала.
MIN_POLYGON_AREA = 1.0
# Доля периметра контура для approxPolyDP: мелкие детали маски не нужны.
APPROXIMATION_EPSILON = 0.004
SPLIT_KEYS = ("train", "val", "test")
# Каталоги масок класса табака в порядке предпочтения.
MASK_DIRECTORIES = ("semantic_masks", "masks")


@dataclass(frozen=True)
class MaskSource:
    """Каталог масок табака и правило чтения значений."""

    directory: Path
    name: str
    mode: str  # "binary" (пиксель > 0) или "values" (пиксель == value)
    value: int | None


@dataclass(frozen=True)
class SegmentStage:
    """Производный YOLO-seg датасет и происхождение его разметки."""

    yaml: Path
    root: Path
    source_yaml: Path
    index: Path | None
    derived: bool
    mask_source: str | None
    mask_mode: str | None
    mask_value: int | None
    class_index: int
    splits: dict[str, dict[str, int]]
    objects: int
    polygons: int
    derived_polygons: int
    copied_polygons: int
    dropped_objects: int
    skipped_objects: int
    empty_labels: int
    component_fraction_mean: float | None
    skipped_splits: tuple[str, ...]

    def provenance(self) -> dict[str, Any]:
        """Описание подготовки для манифеста запуска."""
        return {
            "yaml": str(self.yaml),
            "root": str(self.root),
            "source_yaml": str(self.source_yaml),
            "index": str(self.index) if self.index is not None else None,
            "derived": self.derived,
            "mask_source": self.mask_source,
            "mask_mode": self.mask_mode,
            "mask_value": self.mask_value,
            "class": {"name": TOBACCO, "index": 0, "source_index": self.class_index},
            "policy": self._policy(),
            "approximation_epsilon": APPROXIMATION_EPSILON if self.mask_source else None,
            "min_component_pixels": MIN_COMPONENT_PIXELS if self.mask_source else None,
            "min_polygon_area_px": MIN_POLYGON_AREA if self.mask_source else None,
            "splits": {key: dict(value) for key, value in self.splits.items()},
            "objects": self.objects,
            "polygons": self.polygons,
            "derived_polygons": self.derived_polygons,
            "copied_polygons": self.copied_polygons,
            "dropped_objects": self.dropped_objects,
            "skipped_objects": self.skipped_objects,
            "empty_labels": self.empty_labels,
            "component_fraction_mean": self.component_fraction_mean,
            "skipped_splits": list(self.skipped_splits),
        }

    def _policy(self) -> str:
        if not self.derived:
            return "Source labels already contain single-class polygons; nothing was changed."
        if self.mask_source is None:
            return "Source polygons of the tobacco class were copied; other classes were dropped."
        return (
            "Boxes were converted to polygons with the tobacco mask: largest 8-connected "
            "component inside each box, then approxPolyDP. Source polygons were copied."
        )


def _read_objects(label: Path) -> list[tuple[int, list[float], str]]:
    """Объекты YOLO-разметки: класс, нормализованные координаты и вид строки."""
    if not label.is_file():
        return []
    objects: list[tuple[int, list[float], str]] = []
    for number, line in enumerate(label.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        values = [float(value) for value in line.split()]
        if not all(math.isfinite(value) for value in values):
            raise ValueError(f"Non-finite annotation: {label}:{number}")
        if values[0] != int(values[0]):
            raise ValueError(f"Non-integer class id: {label}:{number}")
        coords = values[1:]
        if len(coords) == 4:
            kind = "box"
        elif len(coords) >= 6 and len(coords) % 2 == 0:
            kind = "polygon"
        else:
            raise ValueError(f"Expected a box or polygon annotation: {label}:{number}")
        if any(value < 0 or value > 1 for value in coords):
            raise ValueError(f"Annotation coordinates outside [0, 1]: {label}:{number}")
        objects.append((int(values[0]), coords, kind))
    return objects


def _mask_values(paths: list[Path]) -> set[int]:
    """Все значения, встречающиеся в масках табака."""
    import cv2
    import numpy as np

    values: set[int] = set()
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Mask not found: {path}")
        raw = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if raw is None:
            raise ValueError(f"Cannot read mask: {path}")
        values.update(int(value) for value in np.unique(raw))
    return values


def _has_masks(directory: Path) -> bool:
    """Каталог считается источником масок, только если в нём есть PNG."""
    return directory.is_dir() and any(directory.rglob("*.png"))


def _mask_source(root: Path, requested: str | None) -> MaskSource:
    """Каталог масок табака: значение класса из COCO или бинарный PNG."""
    if requested:
        name = Path(str(requested)).name
        directory = root / name
        if not directory.is_dir():
            raise FileNotFoundError(f"Mask directory not found: {directory}")
        if _has_masks(directory / TOBACCO):
            return MaskSource(directory / TOBACCO, f"{name}/{TOBACCO}", "binary", None)
        value, _ = coco_tobacco_value(root)
        return MaskSource(directory, name, "values", value)
    for name in MASK_DIRECTORIES:
        directory = root / name
        if _has_masks(directory / TOBACCO):
            return MaskSource(directory / TOBACCO, f"{name}/{TOBACCO}", "binary", None)
        if _has_masks(directory):
            value, _ = coco_tobacco_value(root)
            return MaskSource(directory, name, "values", value)
    raise FileNotFoundError(
        "Instance segmentation needs polygon labels, but the dataset has none "
        "(expected semantic_masks or masks/tobacco for boxes)"
    )


def _component_polygon(component, x0: int, y0: int, width: int, height: int) -> list[float] | None:
    """Полигон крупнейшего контура компоненты в нормализованных координатах."""
    import cv2
    import numpy as np

    # Рамка 1 px не даёт контуру «прилипнуть» к границе области.
    contours, _ = cv2.findContours(np.pad(component, 1), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) < MIN_POLYGON_AREA:
        return None
    epsilon = max(APPROXIMATION_EPSILON * cv2.arcLength(contour, True), 0.5)
    simplified = cv2.approxPolyDP(contour, epsilon, True)
    if len(simplified) < 3:
        simplified = contour
    points = simplified.reshape(-1, 2).astype(np.float64) - 1.0
    points[:, 0] = (points[:, 0] + x0) / width
    points[:, 1] = (points[:, 1] + y0) / height
    unique: list[tuple[float, float]] = []
    for x, y in np.round(points, 6):
        point = (float(min(max(x, 0.0), 1.0)), float(min(max(y, 0.0), 1.0)))
        if not unique or point != unique[-1]:
            unique.append(point)
    if len(unique) > 2 and unique[0] == unique[-1]:
        unique.pop()
    if len(unique) < 3:
        return None
    xs = np.array([point[0] for point in unique]) * width
    ys = np.array([point[1] for point in unique]) * height
    area = abs(np.dot(xs, np.roll(ys, -1)) - np.dot(ys, np.roll(xs, -1))) / 2.0
    if area < MIN_POLYGON_AREA:
        return None
    return [value for point in unique for value in point]


def _box_polygon(coords: list[float], mask, width: int, height: int) -> tuple[list[float] | None, float | None]:
    """Полигон объекта: рамка ∩ маска табака, крупнейшая связная компонента."""
    import cv2
    import numpy as np

    cx, cy, box_width, box_height = coords
    x1 = max(0, min(int(np.floor((cx - box_width / 2) * width)), width - 1))
    x2 = max(x1 + 1, min(int(np.ceil((cx + box_width / 2) * width)), width))
    y1 = max(0, min(int(np.floor((cy - box_height / 2) * height)), height - 1))
    y2 = max(y1 + 1, min(int(np.ceil((cy + box_height / 2) * height)), height))
    region = mask[y1:y2, x1:x2]
    if region.size == 0 or not region.any():
        return None, None
    count, labels, stats, _ = cv2.connectedComponentsWithStats(region.astype(np.uint8), connectivity=8)
    if count <= 1:
        return None, None
    areas = stats[1:, cv2.CC_STAT_AREA]
    total = float(areas.sum())
    if total <= 0:
        return None, None
    if areas.max() < MIN_COMPONENT_PIXELS:
        return None, None
    index = 1 + int(np.argmax(areas))
    fraction = float(areas.max()) / total
    component = (labels == index).astype(np.uint8)
    return _component_polygon(component, x1, y1, width, height), fraction


def _derive_image(
    image: Path,
    objects: list[tuple[int, list[float], str]],
    source: MaskSource | None,
    class_index: int,
) -> tuple[list[str], dict[str, int], list[float], int]:
    """Полигональные строки для одного изображения и счётчики."""
    from PIL import Image

    counters = {"objects": len(objects), "polygons": 0, "derived": 0, "copied": 0,
                "dropped": 0, "skipped": 0}
    lines: list[str] = []
    fractions: list[float] = []
    mask = None
    width = height = 0
    for cls, coords, kind in objects:
        if cls != class_index:
            counters["dropped"] += 1
            continue
        if kind == "polygon":
            lines.append("0 " + " ".join(f"{value:.6f}" for value in coords))
            counters["copied"] += 1
            continue
        if source is None:
            counters["skipped"] += 1
            continue
        if mask is None:
            mask, width, height = _load_mask(image, source)
        points, fraction = _box_polygon(coords, mask, width, height)
        if points is None:
            counters["skipped"] += 1
            continue
        lines.append("0 " + " ".join(f"{value:.6f}" for value in points))
        counters["derived"] += 1
        fractions.append(fraction)
    counters["polygons"] = len(lines)
    return lines, counters, fractions, 0 if lines else 1


def _load_mask(image: Path, source: MaskSource):
    """Маска табака для изображения; проверяется совпадение размеров."""
    import cv2
    from PIL import Image

    with Image.open(image) as picture:
        width, height = picture.size
    path = mask_path(image, source.name)
    if not path.is_file():
        raise FileNotFoundError(f"Mask not found for {image}: {path}")
    raw = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if raw is None:
        raise ValueError(f"Cannot read mask: {path}")
    if raw.shape != (height, width):
        raise ValueError(
            f"Mask {path} is {raw.shape[1]}x{raw.shape[0]}, image is {width}x{height}"
        )
    if source.mode == "binary":
        return raw > 0, width, height
    return raw == source.value, width, height


def stage_segment_dataset(
    yaml_path: Path,
    output_dir: Path,
    *,
    masks_dir: str | None = None,
    splits: tuple[str, ...] = ("train", "val"),
) -> SegmentStage:
    """Построить YOLO-seg разметку из рамок и маски табака.

    Если разметка уже содержит полигоны единственного класса, каталог не
    создаётся и обучение идёт по исходному YAML. Иначе рядом с каталогом
    запуска создаётся `segment/` с символьными ссылками на изображения
    (числовые имена исключают коллизии), полигональными labels и `index.json`
    с соответствием подготовленных и исходных файлов; исходный датасет не
    изменяется.
    """
    yaml_path = Path(yaml_path).expanduser().resolve()
    if not yaml_path.is_file():
        raise FileNotFoundError(f"Dataset YAML not found: {yaml_path}")
    raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Expected a mapping in {yaml_path}")
    root = resolve_root(yaml_path, raw)
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {root}")
    names = class_names(raw)
    class_index = tobacco_index(names)

    images_by_split: dict[str, list[Path]] = {}
    objects_by_image: dict[Path, list[tuple[int, list[float], str]]] = {}
    for key in splits:
        if not raw.get(key):
            raise ValueError(f"Dataset YAML has no {key!r} split: {yaml_path}")
        resolved = resolve_entry(root, raw[key])
        images = split_images(resolved)
        if not images:
            raise ValueError(f"Split {key!r} is empty: {resolved}")
        missing = [image for image in images if not image.is_file()]
        if missing:
            raise FileNotFoundError(f"Image not found: {missing[0]}")
        images_by_split[key] = images
        for image in images:
            objects = _read_objects(sibling_path(image, "labels", ".txt"))
            for cls, _, _ in objects:
                if not 0 <= cls < len(names):
                    raise ValueError(f"Class {cls} exceeds dataset class count {len(names)}: {image}")
            objects_by_image[image] = objects

    total_objects = sum(len(objects) for objects in objects_by_image.values())
    if total_objects == 0:
        raise ValueError(
            f"No annotations in {splits} splits of {yaml_path}; "
            "instance segmentation needs polygons or boxes with tobacco masks"
        )
    kinds = {kind for objects in objects_by_image.values() for _, _, kind in objects}
    skipped_splits = tuple(key for key in SPLIT_KEYS if raw.get(key) and key not in splits)

    if kinds == {"polygon"} and len(names) == 1:
        split_counts = {
            key: {"images": len(images),
                  "objects": sum(len(objects_by_image[image]) for image in images)}
            for key, images in images_by_split.items()
        }
        return SegmentStage(
            yaml=yaml_path, root=root, source_yaml=yaml_path, index=None, derived=False,
            mask_source=None, mask_mode=None, mask_value=None, class_index=class_index,
            splits=split_counts, objects=total_objects, polygons=total_objects,
            derived_polygons=0, copied_polygons=0, dropped_objects=0, skipped_objects=0,
            empty_labels=0, component_fraction_mean=None, skipped_splits=skipped_splits,
        )

    if not any(cls == class_index for objects in objects_by_image.values() for cls, _, _ in objects):
        raise ValueError(
            f"No {TOBACCO!r} annotations in {splits} splits of {yaml_path}; "
            "instance segmentation is limited to the tobacco class"
        )

    needs_mask = any(
        kind == "box" and cls == class_index
        for objects in objects_by_image.values() for cls, _, kind in objects
    )
    source = _mask_source(root, masks_dir) if needs_mask else None
    if source is not None and source.mode == "values":
        present = _mask_values([
            mask_path(image, source.name) for images in images_by_split.values() for image in images
        ])
        if source.value not in present:
            raise ValueError(
                f"Tobacco value {source.value} is absent from {source.name} "
                f"(found values: {sorted(present)})"
            )

    staged_root = Path(output_dir).expanduser().resolve() / STAGED_DIRECTORY
    staged_root.mkdir(parents=True, exist_ok=True)
    counts = {"objects": 0, "polygons": 0, "derived": 0, "copied": 0,
              "dropped": 0, "skipped": 0, "empty": 0}
    fractions: list[float] = []
    split_counts: dict[str, dict[str, int]] = {}
    # Числовые имена исключают коллизии одинаковых исходных имён внутри выборки:
    # labels ищутся заменой images → labels по стеблю и должны быть уникальны.
    index: dict[str, list[dict[str, str]]] = {}
    for key, images in images_by_split.items():
        image_dir = staged_root / "images" / key
        label_dir = staged_root / "labels" / key
        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)
        members: list[dict[str, str]] = []
        objects_written = 0
        for number, image in enumerate(images):
            stem = f"{number:08d}"
            staged_image = image_dir / f"{stem}{image.suffix.lower()}"
            staged_image.symlink_to(image.resolve())
            lines, image_counts, image_fractions, empty = _derive_image(
                image, objects_by_image[image], source, class_index
            )
            for name, value in image_counts.items():
                counts[name] += value
            counts["empty"] += empty
            fractions.extend(image_fractions)
            objects_written += len(lines)
            staged_label = label_dir / f"{stem}.txt"
            staged_label.write_text(
                "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8"
            )
            members.append({
                "image": str(staged_image.relative_to(staged_root)),
                "label": str(staged_label.relative_to(staged_root)),
                "source_image": str(image),
                "source_label": str(sibling_path(image, "labels", ".txt")),
            })
        split_counts[key] = {"images": len(images), "objects": objects_written}
        index[key] = members
    index_file = staged_root / "index.json"
    index_file.write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")

    payload: dict = {"path": str(staged_root)}
    for key in splits:
        payload[key] = f"images/{key}"
    payload["names"] = {0: TOBACCO}
    payload["nc"] = 1
    header = (
        "# Сегментация экземпляров табака: рамки ∩ маска tobacco → полигоны.\n"
        "# Файл создан visual_app; исходный data.yaml, разметка и маски не изменены.\n"
    )
    staged = staged_root / "data.yaml"
    staged.write_text(
        header + yaml.safe_dump(payload, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    return SegmentStage(
        yaml=staged, root=staged_root, source_yaml=yaml_path, index=index_file, derived=True,
        mask_source=source.name if source is not None else None,
        mask_mode=source.mode if source is not None else None,
        mask_value=source.value if source is not None else None,
        class_index=class_index, splits=split_counts, objects=counts["objects"],
        polygons=counts["polygons"], derived_polygons=counts["derived"],
        copied_polygons=counts["copied"], dropped_objects=counts["dropped"],
        skipped_objects=counts["skipped"], empty_labels=counts["empty"],
        component_fraction_mean=(
            round(sum(fractions) / len(fractions), 4) if fractions else None
        ),
        skipped_splits=skipped_splits,
    )

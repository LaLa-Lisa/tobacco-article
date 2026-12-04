"""Экспорт разметки YOLO (рамки или полигоны) в COCO с сохранением выборок."""
import json
from pathlib import Path

from .yolo_dataset import annotations, describe_dataset


def _polygon(coords, width, height):
    """Полигон в абсолютных координатах, его рамка и площадь (формула шнурков)."""
    points = [(x * width, y * height) for x, y in zip(coords[0::2], coords[1::2])]
    xs = [point[0] for point in points]
    ys = [point[1] for point in points]
    bbox = [min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)]
    area = abs(sum(x1 * y2 - x2 * y1
                   for (x1, y1), (x2, y2) in zip(points, points[1:] + points[:1]))) / 2
    return points, bbox, area


def export_coco(dataset, destination):
    from PIL import Image
    if dataset.task not in {'detect', 'segment'}:
        raise ValueError('MMDetection export supports detection and instance segmentation labels')
    record = describe_dataset(dataset)
    destination.mkdir(parents=True)
    categories = [{'id': i + 1, 'name': name} for i, name in enumerate(record['names'])]
    for split, info in record['splits'].items():
        images, objects = [], []
        for image_id, member in enumerate(info['members'], start=1):
            with Image.open(member['image']) as image:
                width, height = image.size
            images.append(dict(id=image_id, file_name=member['image'], width=width, height=height))
            for cls, coords in annotations(Path(member['label']), dataset.task, len(categories)):
                if dataset.task == 'detect':
                    cx, cy, w, h = coords
                    bbox = [(cx - w / 2) * width, (cy - h / 2) * height, w * width, h * height]
                    annotation = dict(id=len(objects) + 1, image_id=image_id, category_id=cls + 1,
                                      bbox=bbox, area=bbox[2] * bbox[3], iscrowd=0)
                else:
                    points, bbox, area = _polygon(coords, width, height)
                    segmentation = [value for point in points for value in point]
                    annotation = dict(id=len(objects) + 1, image_id=image_id, category_id=cls + 1,
                                      bbox=bbox, area=area, iscrowd=0, segmentation=[segmentation])
                objects.append(annotation)
        output = destination / f'{split}.json'
        output.write_text(json.dumps(dict(info={}, images=images, annotations=objects, categories=categories)))
        info['ann_file'] = str(output.resolve())
    return record

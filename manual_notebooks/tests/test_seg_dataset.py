"""Автономные тесты подготовки сегментации экземпляров по маске табака."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import yaml
from PIL import Image

from scripts.seg_dataset import SegmentStage, stage_segment_dataset


class SegmentDatasetTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / "dataset"
        self.images = self.root / "images"
        self.labels = self.root / "labels"
        self.masks = self.root / "semantic_masks"
        for directory in (self.images, self.labels, self.masks):
            directory.mkdir(parents=True)
        self.output = Path(self.temp.name) / "run"

    def write_image(self, stem, boxes=(), polygons=(), mask=None, size=(32, 32), mask_size=None):
        Image.new("RGB", size, (0, 0, 0)).save(self.images / f"{stem}.png")
        lines = [f"{cls} {cx} {cy} {width} {height}" for cls, (cx, cy, width, height) in boxes]
        lines.extend(f"{cls} " + " ".join(str(value) for value in coords) for cls, coords in polygons)
        (self.labels / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        if mask is not None:
            value, rects = mask
            picture = Image.new("L", mask_size or size, 0)
            for rect in rects:
                picture.paste(value, rect)
            picture.save(self.masks / f"{stem}.png")

    def write_split(self, name, stems):
        (self.root / f"{name}.txt").write_text(
            "\n".join(f"./images/{stem}.png" for stem in stems) + "\n", encoding="utf-8"
        )

    def write_yaml(self, names=None, **extra):
        payload = {
            "path": str(self.root),
            "train": "train.txt",
            "val": "val.txt",
            "names": names or {0: "tobacco"},
        }
        payload.update(extra)
        path = self.root / "data.yaml"
        path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
        return path

    def write_categories(self, categories):
        folder = self.root / "annotations"
        folder.mkdir(exist_ok=True)
        (folder / "instances.json").write_text(json.dumps({"categories": categories}), encoding="utf-8")

    def make_dataset(self):
        """Два кадра train и один val; боксы покрывают маску табака."""
        self.write_image("train0", boxes=[(0, (0.5, 0.5, 0.5, 0.5))], mask=(1, [(10, 10, 22, 22)]))
        self.write_image("train1", boxes=[(0, (0.5, 0.5, 0.5, 0.5))],
                         mask=(1, [(10, 10, 20, 20), (21, 10, 23, 13)]))
        self.write_image("val0", boxes=[(0, (0.5, 0.5, 0.5, 0.5))], mask=(1, [(10, 10, 22, 22)]))
        self.write_split("train", ["train0", "train1"])
        self.write_split("val", ["val0"])
        return self.write_yaml()

    def test_boxes_become_polygons_from_masks(self):
        stage = stage_segment_dataset(self.make_dataset(), self.output)
        self.assertIsInstance(stage, SegmentStage)
        self.assertTrue(stage.derived)
        self.assertEqual(stage.mask_source, "semantic_masks")
        self.assertEqual(stage.mask_mode, "values")
        self.assertEqual(stage.mask_value, 1)
        self.assertEqual(stage.splits, {"train": {"images": 2, "objects": 2},
                                        "val": {"images": 1, "objects": 1}})
        self.assertEqual(stage.objects, 3)
        self.assertEqual(stage.polygons, 3)
        self.assertEqual(stage.derived_polygons, 3)
        self.assertEqual(stage.skipped_objects, 0)
        self.assertEqual(stage.empty_labels, 0)
        self.assertLess(stage.component_fraction_mean, 1.0)
        self.assertGreater(stage.component_fraction_mean, 0.9)

        payload = yaml.safe_load(stage.yaml.read_text(encoding="utf-8"))
        self.assertEqual(payload["path"], str(stage.root))
        self.assertEqual(payload["train"], "images/train")
        self.assertEqual(payload["val"], "images/val")
        self.assertEqual(payload["names"], {0: "tobacco"})
        self.assertEqual(payload["nc"], 1)
        self.assertNotIn("test", payload)
        self.assertEqual(stage.skipped_splits, ())

        for label in sorted((stage.root / "labels" / "train").glob("*.txt")):
            for line in label.read_text(encoding="utf-8").splitlines():
                values = [float(value) for value in line.split()]
                self.assertEqual(values[0], 0)
                self.assertEqual(len(values) % 2, 1)
                self.assertGreaterEqual(len(values), 7)
                self.assertTrue(all(0.0 <= value <= 1.0 for value in values[1:]))

        image = stage.root / "images" / "train" / "00000000.png"
        self.assertTrue(image.is_symlink())
        self.assertEqual(image.resolve(), (self.images / "train0.png").resolve())
        self.assertTrue(stage.yaml.is_file())
        index = json.loads(stage.index.read_text(encoding="utf-8"))
        self.assertEqual(index["train"][0]["image"], "images/train/00000000.png")
        self.assertEqual(Path(index["train"][0]["source_image"]).resolve(),
                         (self.images / "train0.png").resolve())
        self.assertEqual(Path(index["val"][0]["source_image"]).resolve(),
                         (self.images / "val0.png").resolve())
        self.assertEqual(stage.provenance()["index"], str(stage.index))
        json.dumps(stage.provenance())

    def test_tobacco_value_comes_from_coco_categories(self):
        self.write_image("train0", boxes=[(0, (0.5, 0.5, 0.5, 0.5))], mask=(3, [(10, 10, 22, 22)]))
        self.write_image("val0", boxes=[(0, (0.5, 0.5, 0.5, 0.5))], mask=(3, [(10, 10, 22, 22)]))
        self.write_split("train", ["train0"])
        self.write_split("val", ["val0"])
        self.write_categories([{"id": 3, "name": "tobacco"}])
        stage = stage_segment_dataset(self.write_yaml(), self.output)
        self.assertEqual(stage.mask_value, 3)
        self.assertEqual(stage.derived_polygons, 2)

    def test_binary_class_masks_are_supported(self):
        for directory in (self.images, self.labels):
            self.assertTrue(directory.is_dir())
        binary = self.root / "masks" / "tobacco"
        binary.mkdir(parents=True)
        for stem in ("train0", "val0"):
            Image.new("RGB", (32, 32), (0, 0, 0)).save(self.images / f"{stem}.png")
            (self.labels / f"{stem}.txt").write_text("0 0.5 0.5 0.5 0.5\n", encoding="utf-8")
            picture = Image.new("L", (32, 32), 0)
            picture.paste(255, (10, 10, 22, 22))
            picture.save(binary / f"{stem}.png")
        self.write_split("train", ["train0"])
        self.write_split("val", ["val0"])
        stage = stage_segment_dataset(self.write_yaml(), self.output)
        self.assertEqual(stage.mask_source, "masks/tobacco")
        self.assertEqual(stage.mask_mode, "binary")
        self.assertIsNone(stage.mask_value)
        self.assertEqual(stage.derived_polygons, 2)

    def test_missing_masks_are_reported(self):
        self.write_image("train0", boxes=[(0, (0.5, 0.5, 0.5, 0.5))])
        self.write_image("val0", boxes=[(0, (0.5, 0.5, 0.5, 0.5))])
        self.write_split("train", ["train0"])
        self.write_split("val", ["val0"])
        with self.assertRaisesRegex(FileNotFoundError, "masks"):
            stage_segment_dataset(self.write_yaml(), self.output)

    def test_polygon_dataset_is_used_as_is(self):
        polygon = (0.1, 0.1, 0.9, 0.1, 0.5, 0.9)
        for stem in ("train0", "val0"):
            Image.new("RGB", (32, 32), (0, 0, 0)).save(self.images / f"{stem}.png")
            (self.labels / f"{stem}.txt").write_text(
                "0 " + " ".join(str(value) for value in polygon) + "\n", encoding="utf-8"
            )
        self.write_split("train", ["train0"])
        self.write_split("val", ["val0"])
        yaml_path = self.write_yaml()
        stage = stage_segment_dataset(yaml_path, self.output)
        self.assertFalse(stage.derived)
        self.assertEqual(stage.yaml.resolve(), yaml_path.resolve())
        self.assertEqual(stage.root.resolve(), self.root.resolve())
        self.assertEqual(stage.polygons, 2)
        self.assertEqual(stage.derived_polygons, 0)
        self.assertIsNone(stage.mask_source)
        self.assertFalse((self.output / "segment").exists())
        self.assertIn("already contain", stage.provenance()["policy"])

    def test_other_classes_are_dropped(self):
        self.write_image("train0", boxes=[(0, (0.5, 0.5, 0.5, 0.5)), (1, (0.5, 0.5, 0.2, 0.2))],
                         mask=(1, [(10, 10, 22, 22)]))
        self.write_image("val0", boxes=[(0, (0.5, 0.5, 0.5, 0.5))], mask=(1, [(10, 10, 22, 22)]))
        self.write_split("train", ["train0"])
        self.write_split("val", ["val0"])
        stage = stage_segment_dataset(self.write_yaml(names={0: "tobacco", 1: "weed"}), self.output)
        self.assertEqual(stage.dropped_objects, 1)
        self.assertEqual(stage.polygons, 2)

    def test_box_without_tobacco_pixels_is_skipped(self):
        self.write_image("train0", boxes=[(0, (0.5, 0.5, 0.5, 0.5)), (0, (0.03, 0.03, 0.05, 0.05))],
                         mask=(1, [(10, 10, 22, 22)]))
        self.write_image("val0", boxes=[(0, (0.5, 0.5, 0.5, 0.5))], mask=(1, [(10, 10, 22, 22)]))
        self.write_split("train", ["train0"])
        self.write_split("val", ["val0"])
        stage = stage_segment_dataset(self.write_yaml(), self.output)
        self.assertEqual(stage.skipped_objects, 1)
        self.assertEqual(stage.polygons, 2)
        self.assertEqual(stage.empty_labels, 0)
        self.assertEqual(len((stage.root / "labels" / "train" / "00000000.txt").read_text().splitlines()), 1)

    def test_empty_label_file_is_written_for_background(self):
        self.write_image("train0", boxes=[(0, (0.03, 0.03, 0.05, 0.05))], mask=(1, [(10, 10, 22, 22)]))
        self.write_image("val0", boxes=[(0, (0.5, 0.5, 0.5, 0.5))], mask=(1, [(10, 10, 22, 22)]))
        self.write_split("train", ["train0"])
        self.write_split("val", ["val0"])
        stage = stage_segment_dataset(self.write_yaml(), self.output)
        self.assertEqual(stage.empty_labels, 1)
        self.assertEqual(stage.skipped_objects, 1)
        self.assertEqual((stage.root / "labels" / "train" / "00000000.txt").read_text(), "")

    def test_mask_size_mismatch_is_reported(self):
        self.write_image("train0", boxes=[(0, (0.5, 0.5, 0.5, 0.5))],
                         mask=(1, [(5, 5, 11, 11)]), mask_size=(16, 16))
        self.write_image("val0", boxes=[(0, (0.5, 0.5, 0.5, 0.5))], mask=(1, [(10, 10, 22, 22)]))
        self.write_split("train", ["train0"])
        self.write_split("val", ["val0"])
        with self.assertRaisesRegex(ValueError, "Mask"):
            stage_segment_dataset(self.write_yaml(), self.output)

    def test_dataset_without_annotations_is_reported(self):
        self.write_image("train0", mask=(1, [(10, 10, 22, 22)]))
        self.write_image("val0", mask=(1, [(10, 10, 22, 22)]))
        self.write_split("train", ["train0"])
        self.write_split("val", ["val0"])
        with self.assertRaisesRegex(ValueError, "No annotations"):
            stage_segment_dataset(self.write_yaml(), self.output)

    def test_missing_val_split_is_reported(self):
        self.write_image("train0", boxes=[(0, (0.5, 0.5, 0.5, 0.5))], mask=(1, [(10, 10, 22, 22)]))
        self.write_split("train", ["train0"])
        with self.assertRaisesRegex(ValueError, "val"):
            stage_segment_dataset(self.write_yaml(val=None), self.output)

    def test_original_yaml_is_untouched(self):
        yaml_path = self.make_dataset()
        before = yaml_path.read_bytes()
        stage_segment_dataset(yaml_path, self.output)
        self.assertEqual(yaml_path.read_bytes(), before)
        self.assertEqual(sorted(path.name for path in self.labels.iterdir()),
                         ["train0.txt", "train1.txt", "val0.txt"])


if __name__ == "__main__":
    unittest.main()

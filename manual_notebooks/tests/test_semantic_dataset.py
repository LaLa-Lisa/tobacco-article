"""Автономные тесты подготовки семантического обучения по маскам табака."""
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import yaml
from PIL import Image

from scripts.semantic_dataset import SemanticStage, stage_semantic_dataset


class SemanticDatasetTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / "dataset"
        self.images = self.root / "images"
        self.masks = self.root / "semantic_masks"
        self.images.mkdir(parents=True)
        self.masks.mkdir(parents=True)
        self.output = Path(self.temp.name) / "run"

    def write_split(self, name, values):
        """Список `./images/...` и маски: по одному значению класса на кадр."""
        lines = []
        for index, value in enumerate(values):
            stem = f"{name}{index}"
            (self.images / f"{stem}.png").write_bytes(b"image")
            mask = Image.new("L", (2, 1))
            mask.putdata([value, 0])
            mask.save(self.masks / f"{stem}.png")
            lines.append(f"./images/{stem}.png")
        (self.root / f"{name}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    def write_yaml(self, **extra):
        payload = {
            "path": str(self.root),
            "train": "train.txt",
            "val": "val.txt",
            "test": "test.txt",
            "names": {0: "tobacco"},
        }
        payload.update(extra)
        path = self.root / "data.yaml"
        path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
        return path

    def write_categories(self, categories):
        folder = self.root / "annotations"
        folder.mkdir()
        (folder / "instances.json").write_text(json.dumps({"categories": categories}), encoding="utf-8")

    def prepare(self):
        self.write_split("train", [1, 2])
        self.write_split("val", [1])
        self.write_split("test", [0])
        return self.write_yaml()

    def test_stage_keeps_tobacco_and_ignores_weed(self):
        stage = stage_semantic_dataset(self.prepare(), self.output)
        self.assertIsInstance(stage, SemanticStage)
        payload = yaml.safe_load(stage.yaml.read_text(encoding="utf-8"))
        self.assertEqual(payload["path"], str(self.root))
        self.assertTrue(Path(payload["train"]).is_absolute())
        self.assertTrue(Path(payload["val"]).is_absolute())
        self.assertTrue(Path(payload["test"]).is_absolute())
        self.assertEqual(payload["masks_dir"], "semantic_masks")
        self.assertEqual(payload["names"], {0: "tobacco"})
        self.assertEqual(payload["nc"], 1)
        self.assertEqual(payload["label_mapping"], {0: 0, 1: 1, 2: 255})
        self.assertEqual(stage.mask_count, 4)
        self.assertEqual(stage.splits, {"train": 2, "val": 1, "test": 1})
        self.assertEqual(stage.ignored_values, (2,))
        self.assertEqual(stage.tobacco_value, 1)
        self.assertEqual(stage.tobacco_source, "default mask convention")
        self.assertEqual(stage.dropped_splits, ())

    def test_provenance_is_json_serializable(self):
        stage = stage_semantic_dataset(self.prepare(), self.output)
        record = stage.provenance()
        self.assertEqual(record["class"], {"name": "tobacco", "index": 0, "source_value": 1})
        self.assertEqual(record["label_mapping"], {"0": 0, "1": 1, "2": 255})
        self.assertEqual(record["ignored_values"], [2])
        json.dumps(record)

    def test_categories_file_defines_tobacco_value(self):
        self.write_categories([{"id": 3, "name": "tobacco"}, {"id": 7, "name": "weed"}])
        self.write_split("train", [3, 7])
        self.write_split("val", [3])
        self.write_split("test", [0])
        stage = stage_semantic_dataset(self.write_yaml(), self.output)
        payload = yaml.safe_load(stage.yaml.read_text(encoding="utf-8"))
        self.assertEqual(stage.tobacco_value, 3)
        self.assertEqual(stage.tobacco_source, "annotations/instances.json")
        self.assertEqual(stage.ignored_values, (7,))
        self.assertEqual(payload["label_mapping"], {0: 0, 3: 1, 7: 255})

    def test_categories_file_without_tobacco_is_rejected(self):
        self.write_categories([{"id": 1, "name": "weed"}])
        with self.assertRaisesRegex(ValueError, "tobacco"):
            stage_semantic_dataset(self.prepare(), self.output)

    def test_missing_masks_directory_is_reported(self):
        path = self.prepare()
        shutil.rmtree(self.masks)
        with self.assertRaisesRegex(FileNotFoundError, "масок"):
            stage_semantic_dataset(path, self.output)

    def test_missing_train_mask_is_reported(self):
        path = self.prepare()
        (self.masks / "train0.png").unlink()
        with self.assertRaisesRegex(FileNotFoundError, "масок"):
            stage_semantic_dataset(path, self.output)

    def test_incomplete_test_split_is_dropped(self):
        path = self.prepare()
        (self.masks / "test0.png").unlink()
        stage = stage_semantic_dataset(path, self.output)
        payload = yaml.safe_load(stage.yaml.read_text(encoding="utf-8"))
        self.assertNotIn("test", payload)
        self.assertEqual(stage.dropped_splits, ("test",))
        self.assertEqual(stage.splits, {"train": 2, "val": 1})

    def test_absent_tobacco_pixels_are_rejected(self):
        self.write_split("train", [2])
        self.write_split("val", [2])
        self.write_split("test", [0])
        with self.assertRaisesRegex(ValueError, "не встречается"):
            stage_semantic_dataset(self.write_yaml(), self.output)

    def test_image_outside_images_directory_is_rejected(self):
        path = self.prepare()
        (self.root / "other").mkdir()
        (self.root / "other" / "train0.png").write_bytes(b"image")
        (self.root / "train.txt").write_text("./other/train0.png\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "images"):
            stage_semantic_dataset(path, self.output)

    def test_explicit_masks_directory(self):
        self.write_split("train", [1, 2])
        self.write_split("val", [1])
        self.write_split("test", [0])
        path = self.write_yaml()
        (self.root / "semantic_masks").rename(self.root / "custom_masks")
        stage = stage_semantic_dataset(path, self.output, masks_dir="custom_masks")
        payload = yaml.safe_load(stage.yaml.read_text(encoding="utf-8"))
        self.assertEqual(stage.masks_dir, "custom_masks")
        self.assertEqual(payload["masks_dir"], "custom_masks")

    def test_empty_train_split_is_rejected(self):
        self.write_split("val", [1])
        self.write_split("test", [0])
        path = self.write_yaml(train="")
        with self.assertRaisesRegex(ValueError, "train"):
            stage_semantic_dataset(path, self.output)

    def test_original_yaml_is_untouched(self):
        path = self.prepare()
        before = path.read_bytes()
        stage = stage_semantic_dataset(path, self.output)
        self.assertEqual(path.read_bytes(), before)
        self.assertNotEqual(stage.yaml, path)
        self.assertEqual(stage.yaml.parent, self.output)


if __name__ == "__main__":
    unittest.main()

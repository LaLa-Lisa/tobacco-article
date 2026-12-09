"""Проверки чистых утилит прототипов: реестр весов и карта семантики."""
import sys
from pathlib import Path
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prototypes import common


class PrototypeHelpersTest(unittest.TestCase):
    def test_semantic_mapping_default(self):
        mask = np.array([[0, 1], [2, 2]], dtype=np.uint8)
        output = common.semantic_label_ids(mask)
        self.assertEqual(output.tolist(), [[0, 1], [2, 2]])
        self.assertEqual(output.dtype, np.uint8)

    def test_semantic_mapping_custom(self):
        mask = np.array([[0, 1], [2, 2]], dtype=np.uint8)
        output = common.semantic_label_ids(mask, {0: 0, 1: 1, 2: 2})
        self.assertEqual(output.tolist(), [[0, 1], [2, 2]])

    def test_unknown_mask_value_rejected(self):
        with self.assertRaises(ValueError):
            common.semantic_label_ids(np.array([[0, 3]], dtype=np.uint8))

    def test_weight_registry(self):
        for key, spec in common.WEIGHTS.items():
            self.assertEqual(spec.key, key)
            self.assertTrue(spec.url.startswith("https://"))
            self.assertEqual(len(spec.sha256), 64)
            int(spec.sha256, 16)
            self.assertTrue(spec.filename)
            self.assertTrue(spec.license)
        filenames = {spec.filename for spec in common.WEIGHTS.values()}
        self.assertEqual(len(filenames), len(common.WEIGHTS))

    def test_repo_registry(self):
        for key, spec in common.REPOS.items():
            self.assertEqual(spec.key, key)
            self.assertEqual(len(spec.commit), 40)
            int(spec.commit, 16)
            self.assertTrue(spec.sparse)
            self.assertTrue(spec.url.startswith("https://"))

    def test_display_path_is_relative_to_repository(self):
        path = common.ROOT / "data" / "example.png"
        self.assertEqual(common.display_path(path), "data/example.png")
        self.assertEqual(common.display_path(object()), "in-memory")


if __name__ == "__main__":
    unittest.main()

"""Автономные проверки новых бэкендов: реестр, загрузка, семантика, артефакты."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import common as cmn
from scripts.artifacts import resolve_artifacts, trained_artifacts
from scripts.backends import get_backend
from scripts.backends import semantic
from scripts.backends.rtdetrv2 import RTDETRv2Backend, RTDETRv2Predictor, _CocoDataset, _names, _write_config
from scripts.contracts import DatasetSpec, ModelArtifacts, TrainConfig, UnsupportedOperation
from scripts.semantic_control import stage_semantic_control


class RegistryIntegrationTest(unittest.TestCase):
    def test_new_backends_have_factory_routes(self):
        self.assertEqual(type(get_backend(cmn.MODELS_REGESTRY['rt-detrv2-s'])).__name__,
                         'RTDETRv2Backend')
        self.assertEqual(type(get_backend(cmn.MODELS_REGESTRY['pidnet-s'])).__name__,
                         'PIDNetBackend')
        self.assertEqual(type(get_backend(cmn.MODELS_REGESTRY['efficientvit'])).__name__,
                         'EfficientViTBackend')

    def test_new_backends_are_trainable_and_predictable(self):
        for name in ('rt-detrv2-s', 'pidnet-s', 'efficientvit'):
            spec = cmn.MODELS_REGESTRY[name]
            self.assertIsNone(spec.unavailable_reason('download'))
            self.assertIsNone(spec.unavailable_reason('train'))
            self.assertIsNone(spec.unavailable_reason('predict'))

    def test_config_and_weights_are_resolved_as_a_pair(self):
        spec = cmn.MODELS_REGESTRY['rt-detrv2-s']
        artifacts = resolve_artifacts(spec, Path('/tmp/model.pth'))
        self.assertEqual(artifacts.config, cmn.ORIGINAL_WEIGHTS_DIR / spec.config)
        self.assertEqual(artifacts.checkpoint, Path('/tmp/model.pth'))

    def test_trained_pointer_is_used_for_config_backends(self):
        spec = cmn.MODELS_REGESTRY['pidnet-s']
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / 'best.pth'
            config = root / 'config.yml'
            checkpoint.write_bytes(b'weights')
            config.write_text('num_classes: 3\n')
            pointer = root / f'{spec.id}.json'
            pointer.write_text(json.dumps({'checkpoint': str(checkpoint), 'config': str(config)}))
            with patch.object(cmn, 'TRAINED_WEIGHTS_DIR', root):
                artifacts = trained_artifacts(spec)
            self.assertEqual(artifacts, ModelArtifacts(checkpoint, config))


class RTDETRv2HelpersTest(unittest.TestCase):
    def test_config_writer_sets_classes_and_spatial_size(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            include = root / 'official.yml'
            include.write_text('task: detection\n')
            path = _write_config(root / 'config.yml', include, 2, ['a', 'b'], image_size=128)
            text = path.read_text()
            self.assertIn('num_classes: 2', text)
            self.assertIn('eval_spatial_size:', text)
            self.assertIn('- 128', text)
            self.assertIn('names:', text)

    def test_names_accept_lists_and_fall_back_for_coco(self):
        self.assertEqual(_names(SimpleNamespace(yaml_cfg={'names': ['a', 'b']}), 2),
                         {0: 'a', 1: 'b'})
        self.assertEqual(_names(SimpleNamespace(yaml_cfg={'names': {'0': 'tobacco'}}), 1),
                         {0: 'tobacco'})
        self.assertEqual(len(_names(SimpleNamespace(yaml_cfg={}), 80)), 80)

    def test_coco_dataset_scales_boxes_to_square_input(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            Image.new('RGB', (40, 20)).save(root / 'image.png')
            payload = {
                'images': [dict(id=1, file_name=str(root / 'image.png'), width=40, height=20)],
                'annotations': [dict(id=1, image_id=1, category_id=1, bbox=[10, 5, 20, 10])],
            }
            path = root / 'ann.json'
            path.write_text(json.dumps(payload))
            dataset = _CocoDataset(path, 64)
            image, target = dataset[0]
            self.assertEqual(tuple(image.shape), (3, 64, 64))
            self.assertEqual(target['labels'].tolist(), [0])
            self.assertEqual(target['boxes'].shape, (1, 4))
            # [10,5,30,15] -> [16,16,48,32] после масштаба; cxcywh / 64.
            self.assertTrue(torch_allclose(target['boxes'][0], [0.5, 0.5, 0.5, 0.5]))

    def test_predictor_returns_list_and_original_coordinates(self):
        import torch

        model = lambda tensor: tensor
        postprocessor = lambda output, sizes: (
            torch.tensor([[0]]), torch.tensor([[[1.0, 2.0, 3.0, 4.0]]]),
            torch.tensor([[0.9]]))
        predictor = RTDETRv2Predictor(model, postprocessor, 'cpu', {0: 'tobacco'},
                                      SimpleNamespace(yaml_cfg={'eval_spatial_size': [64, 64]}))
        predictions = predictor.predict(Image.new('RGB', (32, 48)), conf=0.1)
        self.assertEqual(len(predictions), 1)
        self.assertEqual(predictions[0].image_shape, (48, 32))
        self.assertEqual(predictions[0].boxes_xyxy.shape, (1, 4))
        self.assertAlmostEqual(float(predictions[0].scores[0]), 0.9)
        with self.assertRaises(ValueError):
            predictor.predict(Image.new('RGB', (32, 48)), imgsz=32)
        with self.assertRaises(Exception):
            predictor.predict(Image.new('RGB', (32, 48)), prompts={'point': (1, 1)})


class DownloadTest(unittest.TestCase):
    def test_rtdetrv2_download_verifies_and_reuses(self):
        spec = replace(cmn.MODELS_REGESTRY['rt-detrv2-s'], sha256=None)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            official = root / 'official.yml'
            official.write_text('task: detection\n')
            backend = RTDETRv2Backend()
            with patch.object(cmn, 'ORIGINAL_WEIGHTS_DIR', root), \
                    patch('scripts.backends.rtdetrv2._provider', return_value=SimpleNamespace()), \
                    patch('scripts.backends.rtdetrv2._official_config', return_value=official), \
                    patch('scripts.backends.rtdetrv2.urlretrieve',
                          side_effect=lambda url, path: Path(path).write_bytes(b'weights')):
                pair = backend.download(spec)
                self.assertEqual(pair.checkpoint.read_bytes(), b'weights')
                self.assertTrue(pair.config.is_file())
                self.assertIn('num_classes: 80', pair.config.read_text())
            with patch.object(cmn, 'ORIGINAL_WEIGHTS_DIR', root), \
                    patch('scripts.backends.rtdetrv2._provider',
                          side_effect=AssertionError('provider must stay lazy')):
                self.assertEqual(backend.download(spec), pair)

    def test_checksum_mismatch_leaves_no_checkpoint(self):
        spec = replace(cmn.MODELS_REGESTRY['rt-detrv2-s'], sha256='0' * 64)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            official = root / 'official.yml'
            official.write_text('task: detection\n')
            backend = RTDETRv2Backend()
            with patch.object(cmn, 'ORIGINAL_WEIGHTS_DIR', root), \
                    patch('scripts.backends.rtdetrv2._provider', return_value=SimpleNamespace()), \
                    patch('scripts.backends.rtdetrv2._official_config', return_value=official), \
                    patch('scripts.backends.rtdetrv2.urlretrieve',
                          side_effect=lambda url, path: Path(path).write_bytes(b'weights')), \
                    patch('scripts.backends.rtdetrv2.digest', return_value='f' * 64):
                with self.assertRaisesRegex(ValueError, 'checksum'):
                    backend.download(spec)
            self.assertFalse((root / spec.checkpoint).exists())

    def test_pidnet_and_efficientvit_download_configs(self):
        for name, module in (('pidnet-s', 'scripts.backends.pidnet'),
                             ('efficientvit', 'scripts.backends.efficientvit')):
            spec = replace(cmn.MODELS_REGESTRY[name], sha256=None)
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                backend = get_backend(spec)
                with patch.object(cmn, 'ORIGINAL_WEIGHTS_DIR', root), \
                        patch(f'{module}._provider', return_value=SimpleNamespace()), \
                        patch(f'{module}.urlretrieve',
                              side_effect=lambda url, path: Path(path).write_bytes(b'weights')):
                    pair = backend.download(spec)
                self.assertTrue(pair.checkpoint.is_file(), name)
                self.assertTrue(pair.config.is_file(), name)
                self.assertIn('num_classes: 19', pair.config.read_text(), name)


class SemanticControlTest(unittest.TestCase):
    def dataset(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        for sub in ('images', 'semantic_masks'):
            (root / sub).mkdir()
        for name, value in (('a', 1), ('b', 2)):
            Image.new('RGB', (20, 10)).save(root / 'images' / f'{name}.png')
            mask = np.full((10, 20), value, dtype=np.uint8)
            Image.fromarray(mask).save(root / 'semantic_masks' / f'{name}.png')
        (root / 'train.txt').write_text('./images/a.png\n')
        (root / 'val.txt').write_text('./images/b.png\n')
        (root / 'data.yaml').write_text(
            'path: .\ntrain: train.txt\nval: val.txt\nnames: {0: tobacco}\n')
        return root

    def test_stage_preserves_splits_and_three_classes(self):
        root = self.dataset()
        stage = stage_semantic_control(root / 'data.yaml', root / 'out', hash_files=False)
        self.assertEqual(stage.names, ('soil', 'tobacco', 'weed'))
        self.assertEqual(stage.mapping, {0: 0, 1: 1, 2: 2})
        self.assertEqual(stage.mask_count, 2)
        self.assertEqual({key: len(value) for key, value in stage.splits.items()},
                         {'train': 1, 'val': 1})
        self.assertTrue(stage.yaml.is_file())

    def test_unknown_mask_value_is_rejected(self):
        root = self.dataset()
        Image.fromarray(np.full((10, 20), 7, dtype=np.uint8)).save(
            root / 'semantic_masks' / 'a.png')
        with self.assertRaisesRegex(ValueError, '0/1/2'):
            stage_semantic_control(root / 'data.yaml', root / 'out', hash_files=False)

    def test_missing_mask_is_rejected(self):
        root = self.dataset()
        (root / 'semantic_masks' / 'a.png').unlink()
        with self.assertRaises(FileNotFoundError):
            stage_semantic_control(root / 'data.yaml', root / 'out', hash_files=False)

    def test_dataset_and_region_prediction(self):
        root = self.dataset()
        stage = stage_semantic_control(root / 'data.yaml', root / 'out', hash_files=False)
        dataset = semantic.SemanticDataset(stage.splits['train'], 64, augment=False)
        image, target = dataset[0]
        self.assertEqual(tuple(image.shape), (3, 64, 64))
        self.assertEqual(tuple(target.shape), (64, 64))
        class_map = np.zeros((64, 64), dtype=np.uint8)
        class_map[10:30, 10:30] = 1
        class_map[40:52, 40:52] = 2
        probabilities = np.zeros((3, 64, 64), dtype=np.float32)
        probabilities[1][class_map == 1] = 0.9
        probabilities[2][class_map == 2] = 0.8
        prediction = semantic.region_prediction(
            class_map, probabilities, {0: 'soil', 1: 'tobacco', 2: 'weed'},
            image_shape=(64, 64), min_area_fraction=0.001)
        self.assertEqual(len(prediction.boxes_xyxy), 2)
        self.assertEqual(set(prediction.class_ids.tolist()), {0, 2})
        self.assertEqual(prediction.masks.shape, (2, 64, 64))
        self.assertEqual(prediction.names[0], 'tobacco')
        self.assertEqual(prediction.names[2], 'weed')


class TrainingArtifactsTest(unittest.TestCase):
    def test_rtdetrv2_rejects_mps_training_with_clear_reason(self):
        spec = cmn.MODELS_REGESTRY['rt-detrv2-s']
        backend = RTDETRv2Backend()
        with self.assertRaisesRegex(UnsupportedOperation, 'MPS'):
            backend.train(spec, ModelArtifacts(Path('/nonexistent')),
                          DatasetSpec(Path('/nonexistent'), 'detect'),
                          TrainConfig(device='mps'))

    def test_rtdetrv2_train_writes_manifest_and_pointer(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / 'initial.pth'
            config = root / 'initial.yml'
            checkpoint.write_bytes(b'weights')
            config.write_text('num_classes: 80\n')
            dataset = root / 'data.yaml'
            dataset.write_text('train: train.txt\nval: val.txt\nnames: {0: tobacco}\n')
            backend = RTDETRv2Backend()
            record = {'names': ['tobacco'],
                      'splits': {'train': {'ann_file': str(root / 'train.json')},
                                 'val': {'ann_file': str(root / 'val.json')}}}

            def fake_fit(self, directory, config_path, initial, record, config, options, workers):
                Path(directory, 'best.pth').write_bytes(b'best')
                Path(directory, 'last.pth').write_bytes(b'last')
                return {'train_loss': 1.0, 'val_loss': 0.9, 'history': [{'epoch': 1}]}

            with patch.object(cmn, 'ORIGINAL_WEIGHTS_DIR', root), \
                    patch.object(cmn, 'RUNS_DIR', root / 'runs'), \
                    patch.object(cmn, 'TRAINED_WEIGHTS_DIR', root / 'trained'), \
                    patch('scripts.backends.rtdetrv2._provider', return_value=SimpleNamespace()), \
                    patch('scripts.backends.rtdetrv2._official_config', return_value=config), \
                    patch('scripts.backends.rtdetrv2.export_coco', return_value=record), \
                    patch.object(RTDETRv2Backend, '_fit', fake_fit):
                run = backend.train(replace(cmn.MODELS_REGESTRY['rt-detrv2-s'], sha256=None),
                                    ModelArtifacts(checkpoint, config),
                                    DatasetSpec(dataset, 'detect'),
                                    TrainConfig(epochs=1, image_size=64, batch=1))
            manifest = json.loads(run.manifest.read_text())
            self.assertEqual(manifest['status'], 'complete')
            self.assertEqual(manifest['metrics']['val_loss'], 0.9)
            self.assertTrue(run.best_artifacts.checkpoint.is_file())
            pointer = root / 'trained' / 'rt-detrv2-s.json'
            self.assertTrue(pointer.is_file())


    def test_semantic_train_failure_writes_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / 'initial.pth'
            config = root / 'initial.yml'
            checkpoint.write_bytes(b'weights')
            config.write_text('num_classes: 19\n')
            dataset = root / 'data.yaml'
            dataset.write_text('train: t.txt\nval: v.txt\n')
            spec = cmn.MODELS_REGESTRY['pidnet-s']
            backend = get_backend(spec)
            with patch.object(cmn, 'ORIGINAL_WEIGHTS_DIR', root), \
                    patch.object(cmn, 'RUNS_DIR', root / 'runs'), \
                    patch.object(cmn, 'TRAINED_WEIGHTS_DIR', root / 'trained'), \
                    patch('scripts.backends.semantic.stage_dataset',
                          side_effect=FileNotFoundError('no masks')):
                with self.assertRaises(FileNotFoundError):
                    backend.train(spec, ModelArtifacts(checkpoint, config),
                                  DatasetSpec(dataset, 'semantic'),
                                  TrainConfig(epochs=1, image_size=128, batch=2))
            manifest = next((root / 'runs').glob('*/manifest.json'))
            self.assertEqual(json.loads(manifest.read_text())['status'], 'failed')


def torch_allclose(value, expected, tolerance=1e-5):
    return all(abs(float(a) - float(b)) <= tolerance for a, b in zip(value, expected))


if __name__ == '__main__':
    unittest.main()

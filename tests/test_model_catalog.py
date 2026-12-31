import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from volleymole.model_catalog import (CATALOG, PANNS_BASELINE, PANNS_EXPORT_PREFIX, optional_inventory,
                                      optional_model_path, verify_optional_model)
from volleymole.models import ModelRegistry


class OptionalModelNamesTests(unittest.TestCase):
    def test_local_panns_export_identity_is_content_bound_and_distinct_from_release(self):
        labels = b'["Laughter"]'
        data = b'local TorchScript fixture'
        sha = hashlib.sha256(data).hexdigest()
        label_pin = {'bytes': len(labels), 'sha256': hashlib.sha256(labels).hexdigest()}
        published = CATALOG[PANNS_BASELINE]
        info = dict(published, companions={**published['companions'], '{stem}.labels.json': label_pin})
        local_id = PANNS_EXPORT_PREFIX + sha[:12]
        with tempfile.TemporaryDirectory() as tmp, patch.dict(CATALOG, {PANNS_BASELINE: info}):
            root = Path(tmp)
            path = root/'audio'/(PANNS_BASELINE + '.pt')
            path.parent.mkdir()
            path.write_bytes(data)
            path.with_suffix('.labels.json').write_bytes(labels)
            record = {'model': 'PANNs Cnn14_DecisionLevelMax', 'export_sha256': sha, 'local_training': False,
                      'checkpoint_sha256': info['upstream_checkpoint_sha256'],
                      'architecture_sha256': info['exporter_architecture_sha256'],
                      'labels_json_sha256': label_pin['sha256']}
            path.with_suffix('.manifest.json').write_text(json.dumps(record))
            self.assertEqual(optional_model_path(root, 'crowd-reaction'), path)
            presentation = next(row for row in optional_inventory(root) if row['role'] == 'crowd-reaction')
            self.assertEqual((presentation['id'], presentation['variant']), (local_id, 'local-export'))
            registry = ModelRegistry(root)
            self.assertEqual(registry.verify([local_id])[local_id]['sha256'], sha)
            with self.assertRaises(ValueError):
                registry.verify([PANNS_BASELINE])
            thresholds = path.with_suffix('.thresholds.json')
            thresholds.write_text(json.dumps({'schema_version': 1, 'labels_sha256': label_pin['sha256'],
                'model_sha256': published['sha256'], 'thresholds': {'Laughter': 0.5}}))
            with self.assertRaises(ValueError):
                registry.verify([local_id])
            thresholds.unlink()
            path.write_bytes(data[::-1])
            with self.assertRaises(ValueError):
                registry.verify([local_id])
            self.assertEqual(next(row for row in optional_inventory(root)
                                  if row['role'] == 'crowd-reaction')['variant'], 'custom')

    def test_legacy_named_and_damaged_optional_weights_are_distinguishable(self):
        role = 'crowd-reaction'
        weights = {'baseline': b'original', 'retrained': b'adapted!'}
        labels = b'labels'
        def pin(data):
            return {'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest()}

        entries = {}
        for variant, data in weights.items():
            name = 'test-' + variant
            entries[name] = dict(CATALOG['crowd-reaction-panns-cnn14-context'], **pin(data),
                                 variant=variant, path=f'{name}/{name}.pt',
                                 companions={'{stem}.labels.json': pin(labels)})
        fixture = {k: v for k, v in CATALOG.items() if v['role'] != role}
        with tempfile.TemporaryDirectory() as tmp, patch.dict(CATALOG, fixture | entries, clear=True):
            root = Path(tmp)
            legacy = root / 'audio/panns_cnn14_sed.pt'
            legacy.parent.mkdir()
            legacy.write_bytes(weights['baseline'])
            legacy.with_suffix('.labels.json').write_bytes(labels)
            self.assertEqual(optional_model_path(root, role), legacy)
            self.assertIn('test-baseline', verify_optional_model(root, 'test-baseline'))
            with self.assertRaises(ValueError):
                verify_optional_model(root, 'test-retrained')

            current = root / entries['test-retrained']['path']
            current.parent.mkdir()
            current.write_bytes(weights['retrained'])
            self.assertEqual(optional_model_path(root, role), current)
            with self.assertRaises(FileNotFoundError):
                verify_optional_model(root, 'test-retrained')
            current.with_suffix('.labels.json').write_bytes(labels)
            self.assertIn('test-retrained', verify_optional_model(root, 'test-retrained'))
            current.write_bytes(b'unknown!')
            row = next(r for r in optional_inventory(root) if r['role'] == role)
            self.assertEqual(row['variant'], 'custom')
            self.assertFalse(row['verifiable'])
            with self.assertRaises(ValueError):
                verify_optional_model(root, 'test-retrained')

import copy
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from volleymole.consolidated_models import RETAINED, TASKS, validate_manifest
from volleymole.model_catalog import CATALOG, selected_model_directory
from volleymole.models import ModelRegistry


class ConsolidatedRegistryTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        models = {}
        for slot,tasks in TASKS.items():
            name = RETAINED.get(slot, slot.replace('_','-')+'-student')
            if slot in RETAINED:
                info = CATALOG[name]
                path = Path(info['path'])
                files = {str(path): {k:info[k] for k in ('bytes','sha256')}}
                files.update({str(path.parent/k.format(stem=path.stem)):
                              {field:v[field] for field in ('bytes','sha256')}
                              for k,v in info['companions'].items()})
            else:
                path = Path(name)/(name+'.pt')
                checkpoint = self.root/path
                checkpoint.parent.mkdir()
                checkpoint.write_bytes(slot.encode())
                files = {str(path):{'bytes':len(slot),'sha256':sha256(slot.encode()).hexdigest()}}
            models[slot] = dict(model_id=name,architecture='test',tasks=list(tasks),primary=str(path),files=files)
        self.record = dict(schema_version=1,purpose='candidate_evaluation',models=models)
        (self.root/'manifest.json').write_text(json.dumps(self.record))

    def test_four_roles_group_companions_and_verify_by_model_id(self):
        selected = ModelRegistry(self.root)
        self.assertEqual(len(selected.inventory()), 4)
        slot = 'court_perception'
        name = selected.entries[slot]['model_id']
        self.assertEqual(selected.target(name), selected.target(slot))
        self.assertEqual(selected.verify([name])[slot]['sha256'], sha256(slot.encode()).hexdigest())
        selected.target(name).write_bytes(b'altered')
        with self.assertRaises(ValueError):
            selected.verify([name])

    def test_workspace_selection_yields_to_explicit_directory_or_manifest(self):
        installed = self.root/'models'
        installed.mkdir()
        with patch.dict('os.environ', {'VOLLEYMOLE_MODELS':'', 'VOLLEYMOLE_MODEL_MANIFEST':''}):
            self.assertEqual(selected_model_directory(root=self.root), installed)
            active = installed/'match-analysis-four'
            active.mkdir()
            with self.assertRaises(ValueError):
                selected_model_directory(root=self.root)
            (active/'manifest.json').write_text(json.dumps(self.record))
            self.assertEqual(selected_model_directory(root=self.root), active)
            self.assertFalse((installed / 'current').exists())
            self.assertEqual(selected_model_directory(installed, root=self.root), installed)
            self.assertEqual(selected_model_directory(root=self.root, manifest='legacy.json'), installed)

    def test_organized_workspace_distinguishes_active_original_and_external_models(self):
        installed = self.root / 'models'
        original = installed / 'legacy'
        original.mkdir(parents=True)
        active = installed / 'match-analysis-four'
        other = self.root / 'elsewhere' / 'models'
        (other / 'legacy').mkdir(parents=True)
        with patch.dict('os.environ', {'VOLLEYMOLE_MODELS':'', 'VOLLEYMOLE_MODEL_MANIFEST':''}):
            self.assertEqual(selected_model_directory(root=self.root), original)
            active.mkdir()
            (active / 'manifest.json').write_text(json.dumps(self.record))
            self.assertEqual(selected_model_directory(root=self.root), active)
            self.assertEqual(selected_model_directory(installed, root=self.root), original)
            self.assertEqual(selected_model_directory(original, root=self.root), original)
            self.assertEqual(selected_model_directory(root=self.root, manifest='original.json'), original)
            with patch.dict('os.environ', {'VOLLEYMOLE_MODELS':str(installed)}):
                self.assertEqual(selected_model_directory(root=self.root), original)
                self.assertEqual(selected_model_directory(other, root=self.root), other)
                self.assertEqual(selected_model_directory(installed / 'current', root=self.root), active)
            (installed / 'manifest.json').write_text(json.dumps(self.record))
            self.assertEqual(selected_model_directory(installed, root=self.root), installed)

    def test_changed_decoder_configuration_or_duplicate_role_fails(self):
        changed = copy.deepcopy(self.record)
        asr = changed['models']['narration_asr']
        del asr['files'][str(Path(asr['primary']).parent/'generation_config.json')]
        with self.assertRaises(ValueError):
            validate_manifest(changed)
        self.record['models']['court_perception']['tasks'] = ['rally-state']
        with self.assertRaises(ValueError):
            validate_manifest(self.record)

    def test_primary_cannot_escape_model_directory(self):
        entry = self.record['models']['rally_sequence']
        relative = entry['primary']
        entry['primary'] = '../outside.pt'
        entry['files'] = {entry['primary']:entry['files'][relative]}
        with self.assertRaises(ValueError):
            validate_manifest(self.record)

"""Core integration contracts; neural model execution is a separate real-video gate."""
import ast
from fractions import Fraction
import hashlib
import io
from pathlib import Path
import tempfile
import unittest
import zipfile
from unittest.mock import patch
import numpy as np

from volleymole.common import APP, save_json
from volleymole.model_catalog import CATALOG
from volleymole.models import ModelRegistry
from volleymole.video import FramePacket, chunks
from volleymole.state_model import uniform_indices
from volleymole.tracker import BallTracker, seq9_shape


class RegistryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.data = b'known-model'
        self.spec = self.root/'manifest.json'
        save_json(self.spec, {'models': {'test': {'path':'test.onnx', 'bytes':len(self.data),
            'sha256':hashlib.sha256(self.data).hexdigest()}}, 'downloads':{}})
        self.registry = ModelRegistry(self.root/'models', self.spec)

    def test_hash_verified_before_atomic_replace(self):
        with self.assertRaises(FileNotFoundError):
            self.registry.verify()
        self.registry.install('test', io.BytesIO(self.data))
        self.assertEqual(self.registry.verify()['test']['sha256'], hashlib.sha256(self.data).hexdigest())
        for bad in (b'bad-model!!', b'oversized-model-content'):
            with self.assertRaises(ValueError):
                self.registry.install('test', io.BytesIO(bad))
            self.assertEqual(self.registry.target('test').read_bytes(), self.data)
        self.assertFalse(list(self.registry.directory.glob('*.partial')))

    def test_reject_tampered_and_path_escape(self):
        self.registry.install('test', io.BytesIO(self.data))
        self.registry.target('test').write_bytes(b'x'*len(self.data))
        with self.assertRaises(ValueError):
            self.registry.verify()
        self.registry.entries['test']['path'] = '../escape.onnx'
        with self.assertRaises(ValueError):
            self.registry.target('test')

    def test_local_training_manifest_is_explicit_and_hash_checked(self):
        with patch.dict('os.environ', {'VOLLEYMOLE_MODELS': str(self.registry.directory),
                                      'VOLLEYMOLE_MODEL_MANIFEST': str(self.spec)}):
            registry = ModelRegistry()
            self.assertEqual(registry.entries, self.registry.entries)
            registry.install('test', io.BytesIO(self.data))
            self.assertIn('test', registry.verify())
            registry.target('test').write_bytes(b'x' * len(self.data))
            with self.assertRaises(ValueError):
                registry.verify()
            with self.assertRaisesRegex(ValueError, '本地权重'):
                registry.fetch()
            self.assertIn('vball', ModelRegistry(manifest=APP/'model_manifest.json').entries)

    def test_model_id_and_slot_share_a_verified_file_in_both_layouts(self):
        model_id = 'ball-tracking-vballnetv1-seq9'
        sha = hashlib.sha256(self.data).hexdigest()
        model = {**CATALOG[model_id], 'sha256': sha}
        entry = {'path':'tracker/tracker.onnx','legacy_path':'vball.onnx','bytes':len(self.data),'sha256':sha}
        save_json(self.spec, {'models':{'vball':entry},'downloads':{}})
        with patch.dict(CATALOG, {model_id:model}):
            registry = ModelRegistry(self.root, self.spec)
            legacy = self.root/'vball.onnx'
            legacy.write_bytes(self.data)
            self.assertEqual(registry.target(model_id), legacy)
            self.assertEqual(registry.verify(['vball']), registry.verify([model_id]))
            self.assertEqual(registry.verify()['vball']['model_id'], model_id)
            registry.install(model_id, io.BytesIO(self.data))
            canonical = self.root/'tracker/tracker.onnx'
            self.assertEqual(registry.target('vball'), canonical)
            canonical.write_bytes(b'x'*len(self.data))
            with self.assertRaisesRegex(ValueError, 'hash mismatch'):
                registry.verify([model_id])

    def test_state_id_verifies_all_parts_and_chooses_one_layout(self):
        model_id = 'rally-state-videomae-base'
        files = {'state_processor':'preprocessor_config.json','state_config':'config.json',
                 'state_weights':'model.safetensors'}
        sha = hashlib.sha256(self.data).hexdigest()
        entries = {slot:{'path':f'named/{path}','legacy_path':f'state/{path}','sha256':sha,'bytes':len(self.data)}
                   for slot,path in files.items()}
        save_json(self.spec, {'models':entries,'downloads':{}})
        model = {**CATALOG[model_id], 'sha256':sha,
                 'companions':{path:{'bytes':len(self.data),'sha256':sha}
                               for slot,path in files.items() if slot != 'state_weights'}}
        (self.root/'state').mkdir()
        for name in files.values():
            (self.root/'state'/name).write_bytes(self.data)
        with patch.dict(CATALOG, {model_id:model}):
            registry = ModelRegistry(self.root, self.spec)
            self.assertEqual(set(registry.verify([model_id])), set(files))
            self.assertEqual([r['id'] for r in registry.inventory() if r['managed']], [model_id])
            (self.root/'named').mkdir()
            (self.root/'named/model.safetensors').write_bytes(self.data)
            with self.assertRaisesRegex(FileNotFoundError, 'state_config'):
                registry.verify([model_id])
            for slot in ('state_processor','state_config'):
                registry.install(slot, io.BytesIO(self.data))
            self.assertEqual(set(registry.fetch([model_id])), set(files))
            # A full fetch also repairs an old directory with one missing component.
            missing_root = self.root/'incomplete'
            (missing_root/'state').mkdir(parents=True)
            archive = io.BytesIO()
            with zipfile.ZipFile(archive, 'w') as bundle:
                for slot, filename in files.items():
                    bundle.writestr(filename, self.data)
                    entries[slot].update(download='state-zip', member=filename)
                    if slot != 'state_processor':
                        (missing_root/'state'/filename).write_bytes(self.data)
            save_json(self.spec, {'models':entries, 'downloads':{'state-zip':{
                'url':'https://example.invalid/state.zip','format':'zip','max_bytes':4096}}})
            incomplete = ModelRegistry(missing_root, self.spec)
            with patch('volleymole.models.shutil.which', return_value=None), \
                    patch('volleymole.models.urlopen', return_value=io.BytesIO(archive.getvalue())):
                recovered = incomplete.fetch([model_id])
            self.assertEqual(set(recovered), set(files))
            self.assertEqual({Path(row['path']).parent for row in recovered.values()}, {missing_root/'named'})
            entries['state_config']['sha256'] = '0'*64
            save_json(self.spec, {'models':entries, 'downloads':{}})
            with self.assertRaisesRegex(ValueError, 'state_config'):
                ModelRegistry(self.root, self.spec)

    def test_custom_weight_cannot_claim_registered_identity(self):
        model_id = 'rally-state-videomae-base'
        known = CATALOG[model_id]['sha256']
        entry = {'path':'other.safetensors','bytes':len(self.data),'sha256':hashlib.sha256(self.data).hexdigest()}
        # An old manifest may reuse a known sidecar or specify only the short slot names.
        entries = {'state_weights':entry, 'state_config':{'path':'config.json', 'bytes':3, 'sha256':known}}
        save_json(self.spec, {'models':entries,'downloads':{}})
        registry = ModelRegistry(self.root, self.spec)
        row = next(r for r in registry.inventory() if r['managed'])
        self.assertEqual(row['variant'], 'custom')
        self.assertNotEqual(row['id'], model_id)
        entries['state_config']['model_id'] = model_id
        save_json(self.spec, {'models':entries,'downloads':{}})
        with self.assertRaisesRegex(ValueError, 'SHA-256'):
            ModelRegistry(self.root, self.spec)

    def test_zip_fetch_reads_only_pinned_member_without_extractall(self):
        data = io.BytesIO()
        with zipfile.ZipFile(data,'w') as archive:
            archive.writestr('safe/test.bin',self.data)
            archive.writestr('../escape.bin',b'must not be extracted')
        payload = data.getvalue()
        self.registry.entries['test'].update(download='bundle',member='safe/test.bin')
        self.registry.manifest['downloads']['bundle'] = {
            'url':'https://example.invalid/pinned.zip','format':'zip','max_bytes':4096,
            'sha256':hashlib.sha256(payload).hexdigest()}
        with patch('volleymole.models.shutil.which',return_value=None), \
                patch('volleymole.models.urlopen',return_value=io.BytesIO(payload)):
            self.registry.fetch(['test'])
        self.assertEqual(self.registry.target('test').read_bytes(),self.data)
        self.assertFalse((self.root/'escape.bin').exists())


class PacketTests(unittest.TestCase):
    def test_pinned_onnx_allows_symbolic_batch_not_symbolic_sequence(self):
        self.assertTrue(seq9_shape(['unk__404',9,288,512]))
        self.assertTrue(seq9_shape([1,9,288,512]))
        self.assertFalse(seq9_shape([1,'sequence',288,512]))
        self.assertFalse(seq9_shape([2,9,288,512]))

    def test_pts_is_source_time_minus_container_start(self):
        packet = FramePacket(6, 13500, Fraction(1,90000), .01, np.zeros((2,2,3),np.uint8))
        self.assertAlmostEqual(packet.time_sec,.14)
        self.assertEqual(packet.clock()['time_base'],[1,90000])
        self.assertNotEqual(packet.time_sec, packet.index/30)

    def test_remainders_are_preserved(self):
        self.assertEqual([len(batch) for batch in chunks(range(20),9)],[9,9,2])
        self.assertEqual(uniform_indices(1),[0]*16)
        self.assertEqual(uniform_indices(30),[round(i*29/15) for i in range(16)])
        with self.assertRaises(ValueError):
            uniform_indices(0)

    def test_vball_short_tail_is_right_aligned(self):
        class Session:
            def run(self, outputs, values):
                self.last = values['input']
                return [np.zeros((1,9,288,512),np.float32)]
        tracker = BallTracker.__new__(BallTracker)
        from volleymole.performance import Timings
        tracker.timings = Timings()
        tracker.binding = None
        tracker.session = Session()
        tracker.input_name, tracker.output_name = 'input','output'
        tracker.buffer, tracker.previous_gray = [], None
        tracker.calls = tracker.frames = 0
        tracker.profile_pending = False
        packets = [FramePacket(i,i,Fraction(1,30),0,np.full((20,20,3),i,np.uint8)) for i in range(11)]
        tracker.predict(packets[:9])
        rows = tracker.predict(packets[9:])
        self.assertEqual([r['Frame'] for r in rows],[9,10])
        np.testing.assert_allclose(tracker.session.last[0,:,0,0],np.arange(2,11)/255,atol=1e-7)
        self.assertEqual(tracker.frames,11)


class PackagingTests(unittest.TestCase):
    def test_no_upstream_runtime_imports_or_path_injection(self):
        forbidden = {'ml_manager','make_reels','volleyball_highlights','run_sample','run_batch_video'}
        for path in APP.glob('*.py'):
            tree = ast.parse(path.read_text())
            for node in ast.walk(tree):
                if isinstance(node,ast.ImportFrom):
                    self.assertNotIn((node.module or '').split('.')[0],forbidden,path.name)
                if isinstance(node,ast.Call):
                    self.assertNotIn(ast.unparse(node.func),('sys.path.insert','sys.path.append','os.chdir'),path.name)
        for name in ('licenses/tracking-MIT.txt', 'licenses/volleyball-ml-models-MIT.txt',
                     'model_manifest.json', 'asset_manifest.json'):
            self.assertTrue((APP/name).is_file(),name)
        # Binary artwork is distributed separately; the installed source pins it.
        from volleymole.assets import load_manifest
        files = load_manifest()['files']
        for name in ('branding/volleymole.svg', 'branding/volleymole.png',
                     'fonts/ZCOOLKuaiLe-Regular.ttf'):
            self.assertIn(name, files)


if __name__ == '__main__':
    unittest.main()

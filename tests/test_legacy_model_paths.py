import importlib.util
from pathlib import Path
import tempfile
import unittest


script = Path(__file__).resolve().parents[1] / 'scripts/with_legacy_models.py'
spec = importlib.util.spec_from_file_location('with_legacy_models', script)
compat = importlib.util.module_from_spec(spec)
spec.loader.exec_module(compat)


class LegacyModelPathsTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.models = Path(temp.name) / 'models'
        self.original = self.models / 'legacy'
        (self.original / 'actions').mkdir(parents=True)
        (self.original / 'actions/encoder.pt').write_bytes(b'encoder')
        (self.original / 'ball.pt').write_bytes(b'original')

    def test_context_cleans_independent_copies_on_error_and_keeps_new_files(self):
        with self.assertRaisesRegex(RuntimeError, 'experiment'):
            with compat.legacy_paths(self.models):
                self.assertFalse((self.models / 'actions').samefile(self.original / 'actions'))
                self.assertEqual((self.models / 'actions/encoder.pt').read_bytes(), b'encoder')
                ball = self.models / 'ball.pt'
                self.assertEqual(ball.read_bytes(), b'original')
                self.assertFalse(ball.samefile(self.original / 'ball.pt'))
                ball.unlink()
                ball.write_bytes(b'replacement')
                raise RuntimeError('experiment')
        self.assertFalse((self.models / 'actions').exists())
        self.assertEqual(ball.read_bytes(), b'replacement')
        self.assertEqual((self.original / 'ball.pt').read_bytes(), b'original')

    def test_preexisting_file_survives_and_partial_setup_is_undone(self):
        ball = self.models / 'ball.pt'
        ball.write_bytes(b'mine')
        with self.assertRaises(FileExistsError):
            with compat.legacy_paths(self.models):
                self.fail('Unexpected command execution')
        self.assertFalse((self.models / 'actions').exists())
        self.assertEqual(ball.read_bytes(), b'mine')

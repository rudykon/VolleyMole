"""Venue integration uses only disposable fixtures, never the local production or its keys."""
import hashlib
import http.client
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
import unittest
from unittest.mock import patch
from urllib.parse import quote

from volleymole import venues
from volleymole.web import films
from volleymole.web.server import Server, Workspace


class VenueTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.app = Workspace.__new__(Workspace)
        self.app.root = self.root
        self.base = self.root / venues.DELIVERY
        self.manifest = self.base / 'SHA256SUMS'

    def write(self, name, data=b'test'):
        path = self.base / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path

    def seal(self):
        files = sorted(p for p in self.base.rglob('*') if p.is_file() and p != self.manifest)
        self.manifest.write_text(''.join(f'{films.sha256(p)}  {p.relative_to(self.base)}\n' for p in files))

    def release(self):
        for name in venues.PUBLIC | set(venues.DOCUMENTS.values()):
            self.write(name)
        for title, _, _ in venues.MOVIES:
            self.write(f'{title}_4K.mp4')
            self.write(f'母版/{title}_ProRes422HQ.mov')
            self.write(f'声音/{title}_48kHz_24bit.wav')
        self.seal()

    def test_empty_workspace_does_not_create_files(self):
        self.assertIsNone(venues.catalog(self.app))
        self.assertFalse(self.base.exists())
        with self.assertRaises(FileNotFoundError):
            venues.verify(self.root)

    def test_production_folder_and_film_title_are_independent(self):
        self.release()
        self.assertEqual(venues.PRODUCTION, Path('volleyball-hall'))
        self.assertEqual(venues.catalog(self.app)['title'], '馆内余温')
        self.assertEqual(venues.catalog(self.app)['movies'][0]['title'], '馆内余温')

    def test_full_inventory_and_changed_bytes(self):
        self.release()
        self.assertGreater(len(venues.verify(self.root)), 10)
        path = self.write('自由漫游.html', b'edit')
        with self.assertRaisesRegex(ValueError, '校验失败'):
            venues.public_file(self.root, '自由漫游.html')
        path.write_bytes(b'test')
        extra = self.write('extra/SHA256SUMS')
        with self.assertRaisesRegex(ValueError, '未登记'):
            venues.verify(self.root)
        extra.unlink()
        path.unlink()
        with self.assertRaises(FileNotFoundError):
            venues.verify(self.root)
        self.seal()
        with self.assertRaisesRegex(ValueError, '清单缺少'):
            venues.verify(self.root)

    def test_manifest_cannot_escape_or_repeat_paths(self):
        self.release()
        for name in ['../outside', '/etc/hosts', './file', 'a//b', 'x\\y', 'SHA256SUMS', 'file']:
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.manifest.write_text('a'*64 + '  file\n' + 'b'*64 + '  ' + name + '\n')
                venues.ledger(self.root)

    def test_private_files_and_symlinks_stay_outside_the_workbench(self):
        self.release()
        project = self.root / venues.PRODUCTION
        (project / 'lan').mkdir(parents=True)
        (project / 'lan' / 'film_key').write_text('local-only')
        (project / 'delivery').symlink_to(self.base, target_is_directory=True)
        (self.root / 'alias').symlink_to(project, target_is_directory=True)
        for path in (str(venues.PRODUCTION / 'lan/film_key'), 'alias/lan/film_key',
                     str(venues.PRODUCTION / 'delivery/源文件.zip'), '馆内余温/lan/film_key',
                     str(venues.HISTORY / 'logs'), str(venues.DELIVERY / '馆内余温.blend')):
            with self.subTest(path=path), self.assertRaises(ValueError):
                self.app.argument_path(path, 'output')
        self.assertEqual(self.app.library(), {'outputs': [], 'materials': [], 'sources': []})
        self.assertEqual(self.app.runs(), [])
        self.assertNotIn(venues.PRODUCTION.name, {e['name'] for e in self.app.files()['entries']})
        walk = self.base / '自由漫游.html'
        walk.rename(self.root / 'moved')
        walk.symlink_to(self.root / 'moved')
        with self.assertRaises(FileNotFoundError):
            venues.public_file(self.root, walk.name)

    def test_viewers_use_sandbox_and_do_not_open_an_arbitrary_directory(self):
        self.release()
        self.app.token = 'test'
        with Server(('127.0.0.1', 0), self.app) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()

            def get(path, **headers):
                conn = http.client.HTTPConnection('127.0.0.1', server.server_port, timeout=5)
                try:
                    conn.request('GET', quote(path, safe='/?=&'), headers=headers)
                    response = conn.getresponse()
                    return response.status, dict(response.getheaders()), response.read()
                finally:
                    conn.close()

            try:
                status, _, body = get('/api/venues')
                self.assertEqual(status, 200)
                index = json.loads(body)
                self.assertEqual(len(index['pairs']), 4)
                self.assertTrue(all(movie['path'] is None for movie in index['movies']))
                self.assertNotIn(str(self.root), str(index))
                for name in venues.VIEWS.values():
                    status, headers, body = get(venues.URL + name, Range='bytes=1-2')
                    self.assertEqual((status, body), (206, b'es'))
                    self.assertIn('sandbox allow-scripts', headers['Content-Security-Policy'])
                    self.assertNotIn('allow-same-origin', headers['Content-Security-Policy'])
                self.assertEqual(get(venues.URL + '剧照/预览/N0173.jpg')[0], 200)
                for name in ('', 'SHA256SUMS', '../lan/film_key', '原片对照.html', '源文件.zip', '馆内余温.blend'):
                    self.assertEqual(get(venues.URL + name)[0], 404)
                self.assertEqual(get('/media?path=' + str(venues.DELIVERY / '源文件.zip'))[0], 400)
                self.assertEqual(get(f'/api/files?path={venues.PRODUCTION}/lan')[0], 400)
                self.assertEqual(get('/api/venues', Origin='null')[0], 403)
                self.assertNotIn('unsafe-inline', get('/')[1]['Content-Security-Policy'])
            finally:
                server.shutdown()
                thread.join(timeout=3)

    def test_failed_decode_of_second_film_blocks_collection(self):
        self.release()
        infos = [dict(width=3840, height=2160, audio_codec='aac', duration=t) for _, t, _ in venues.MOVIES]
        with patch.object(films, 'probe', side_effect=infos), patch.object(
                subprocess, 'run', side_effect=[None, subprocess.CalledProcessError(1, 'ffmpeg')]):
            with self.assertRaisesRegex(ValueError, '解码'):
                venues.publish(self.app)
        self.assertFalse((self.root / films.SHELF).exists())
        with self.assertRaisesRegex(ValueError, '校验后发生变化'):
            films.publish_file(self.app, self.base / '馆内余温_4K.mp4', title='test', verified_sha256='a'*64)

    @unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'), 'requires FFmpeg')
    @patch.object(venues, 'MOVIES', (('夜景', .25, 'N0173'), ('日景', .25, 'D0211')))
    def test_real_publish_is_idempotent_and_independent_of_working_files(self):
        self.release()
        for (title, _, _), color in zip(venues.MOVIES, ('black', 'white')):
            path = self.base / f'{title}_4K.mp4'
            subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-y', '-f', 'lavfi', '-i',
                            f'color={color}:size=3840x2160:rate=24', '-f', 'lavfi', '-i',
                            'anullsrc=r=48000:cl=stereo', '-t', '0.25', '-threads', '1',
                            '-c:v', 'libx264', '-preset', 'ultrafast', '-c:a', 'aac', str(path)],
                           check=True, timeout=30, capture_output=True)
        self.seal()
        ids = venues.publish(self.app)
        self.assertEqual(venues.publish(self.app), ids)
        self.assertTrue(all(f['path'] for f in venues.catalog(self.app)['movies']))
        for title, film_id in ids.items():
            digest = hashlib.sha256((self.base / f'{title}_4K.mp4').read_bytes()).hexdigest()
            self.assertEqual(film_id, digest[:24])
            detail = films.detail(self.app, film_id)
            self.assertEqual((detail['collection'], detail['verification'], detail['highlights']),
                             ('venue', 'passed', []))
        self.base.rename(self.root / 'offline')
        self.assertIsNone(venues.catalog(self.app))
        self.assertEqual(len(self.app.library()['outputs']), 2)

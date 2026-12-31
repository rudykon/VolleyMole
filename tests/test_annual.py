"""Annual projects use generated test footage only."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

from volleymole import annual
from volleymole.common import digest, read_json, save_json
from volleymole.web.catalog import build_argv
from volleymole.web.films import publish_job


def ffmpeg(*args):
    subprocess.run(['ffmpeg', '-v', 'error', '-nostdin', *args], check=True)


class AnnualTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.base = Path(cls.temp.name)
        cls.movie = cls.base/'raw.mp4'
        ffmpeg('-f', 'lavfi', '-i', 'testsrc2=s=320x180:d=2:r=25',
               '-f', 'lavfi', '-i', 'anoisesrc=d=2:a=0.1:c=pink:seed=7',
               '-c:v', 'libx264', '-threads', '2', '-c:a', 'aac', cls.movie)

    def setUp(self):
        folder = tempfile.TemporaryDirectory(dir=self.base)
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.story = self.root/'story.json'
        self.source = self.root/'片段 01.mp4'
        self.source.write_bytes(self.movie.read_bytes())
        self.clip = dict(chapter='rally', source=self.source.name, start=.1, end=1.6)

    def write(self, *rows, **kwargs):
        save_json(self.story, dict(version=1, clips=rows, **kwargs))
        return annual.plan(self.story)

    def test_init_sort_and_no_overwrite(self):
        (self.root/'01-入场.mp4').write_bytes(self.movie.read_bytes())
        annual.main(['init', '--input-dir', str(self.root)])
        result = annual.plan(self.story)
        self.assertEqual([c['chapter'] for c in result['clips']], ['opening','rally'])
        with self.assertRaises(FileExistsError):
            annual.initialise(self.root)

    def test_confirmation_is_explicit_and_checked_in_chapter_order(self):
        serve = dict(self.clip, chapter='serve', server='A', successful=True)
        spike = dict(self.clip, chapter='spike')
        for rows in ([dict(serve, successful=False)], [dict(serve, server='')],
                     [serve, self.clip, serve], [spike], [dict(spike, complete_attack=1)]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                self.write(*rows)
        clips = self.write(self.clip, serve, dict(spike, complete_attack=True),
                           dict(serve, server='B'))['clips']
        self.assertEqual([c['first'] for c in clips], [True, False, True, True])
        self.assertEqual([c['offset'] for c in clips], [0,45,90,135])

    def test_reject_malformed_inputs_and_time_ranges(self):
        for changed in (dict(start=True), dict(start=-1), dict(end=2.6), dict(start=1.5),
                        dict(start='3'), dict(peak=.8), dict(effect='freeze'),
                        dict(effect='freeze', peak=1.6), dict(effect='pingpong', peak=.2),
                        dict(effect='jitter'), dict(chapter='unknown'), dict(typo='caption')):
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                self.write(dict(self.clip, **changed))
        for value in (float('nan'), float('inf'), -1, 10**500):
            with self.assertRaises(ValueError):
                annual.number(value, 'sample')
        with self.assertRaises(ValueError):
            self.write(self.clip, titles={'typo':'x'})

    def test_project_paths_must_be_local_and_obey_web_restrictions(self):
        (self.root/'alias.mp4').symlink_to(self.movie)
        for source in ('../raw.mp4', 'alias.mp4', str(self.source), 'https://invalid.test/song.mp4'):
            with self.subTest(source=source), self.assertRaises(ValueError):
                self.write(dict(self.clip, source=source))
        (self.root/'.hidden.mp4').write_bytes(self.movie.read_bytes())
        with patch.dict(os.environ, VOLLEYMOLE_WORKSPACE=str(self.root)):
            with self.assertRaisesRegex(ValueError,'私密'):
                self.write(dict(self.clip, source='.hidden.mp4'))
            self.write(self.clip)

    def test_output_reserved_and_cleanup_on_error(self):
        output = self.root/'export'
        self.write(self.clip)
        self.source.unlink()
        args = ['render','--story',str(self.story),'--output',str(output)]
        with self.assertRaises(ValueError):
            annual.main(args)
        self.assertFalse(output.exists())
        output.mkdir()
        with self.assertRaises(FileExistsError):
            annual.main(args)

    def test_web_form(self):
        argv, _ = build_argv('annual','render',
                             dict(output='output',story='foo.json',quality='2160p'), lambda p,k:p)
        parsed = annual.argument_parser().parse_args(argv[1:])
        self.assertEqual(parsed.story, Path('foo.json'))
        self.assertEqual(parsed.quality, '2160p')

    def test_picks_verify_original_then_extract(self):
        source = dict(path=str(self.source), duration_sec=2, identity={'sha256':digest(self.source)})
        item = dict(rank=1, rally_id='1', title='play', reason='save', confidence=1,
                    clip_start_sec=.1, clip_end_sec=1.6)
        rally = dict(rally_id='1', source_id='a', eligible=True, safe_start_sec=0, start_sec=.4,
                     end_sec=1.2, safe_end_sec=1.8, tracking_json='track.json', preview_frames=['p.jpg']*3)
        (self.root/'track.json').touch()
        (self.root/'p.jpg').touch()
        save_json(self.root/'match_manifest.json',dict(sources={'a':source},rallies=[rally]))
        save_json(self.root/'edit_decision.json',dict(title='Test',selected=[item]))
        output = self.root/'picks'
        annual.main(['picks','--from-run',str(self.root),'--output',str(output)])
        plan = annual.plan(output/'story.json')
        self.assertAlmostEqual(plan['clips'][0]['end'], 1.5, delta=.05)
        self.assertEqual(read_json(output/'origins.json')[0]['sha256'],digest(self.source))
        self.source.write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, '原片已变化'):
            annual.import_picks(self.root, self.root/'changed')

    def test_cast_card_bounds(self):
        Image.new('RGB',(140,200),'red').save(self.root/'portrait.png')
        person = dict(name='A',photo='portrait.png',box=[0,0,130,160])
        card = dict(cover='portrait.png',people=[person])
        save_json(self.story, card)
        output = self.root/'cast'
        annual.main(['card','--roster',str(self.story),'--output',str(output)])
        with Image.open(output/'cast.png') as image:
            self.assertEqual(image.getpixel((0,0)),(255,255,255))
            self.assertEqual(image.getpixel((150,350)),(255,0,0))
        person['box'][2] = 999
        save_json(self.story, card)
        with self.assertRaisesRegex(ValueError, '裁剪框'):
            annual.main(['card','--roster',str(self.story),'--output',str(self.root/'bad')])

    def test_mixed_sources_effects_outro_and_web_publication(self):
        ffmpeg('-i', self.movie, '-an', '-c:v','copy', self.root/'silent.mp4')
        ffmpeg('-f', 'lavfi','-i','anoisesrc=d=0.7:a=0.2:c=brown:seed=5', self.root/'bed.wav')
        before = self.write(dict(self.clip, effect='pingpong', peak=.8, caption='再来'),
                            dict(self.clip, chapter='outro', source='silent.mp4', effect='freeze', peak=1),
                            music='bed.wav')
        self.assertEqual(before['outro_frame'], 69)
        output = self.root/'final'
        with patch.dict(os.environ, VOLLEYMOLE_WORKSPACE=str(self.root)):
            annual.main(['render','--story',str(self.story),'--output',str(output),'--quality','720p'])
        report = read_json(output/'timeline.json')
        self.assertEqual(report['frames'], 129)
        self.assertEqual(report['full_decode'], 'passed')
        self.assertTrue(-18 < report['lufs'] < -10)
        self.assertEqual(report['sha256'], digest(output/'film.mp4'))
        self.assertTrue((output/'review.jpg').is_file())
        # No music should leak through the silent dialogue pocket.
        tail = subprocess.check_output(['ffmpeg','-v','error','-ss','3','-i',output/'film.mp4',
                                        '-vn','-f','s16le','-'])
        self.assertGreater(len(tail), 48000)
        self.assertFalse(any(tail))
        job = dict(command='annual',subcommand='render',values=dict(output=str(output)),status='succeeded')
        self.assertEqual(len(publish_job(self.root, job)), 1)
        save_json(output/'timeline.json', dict(report, sha256='0'*64))
        with self.assertRaises(ValueError):
            publish_job(self.root, job)

    def test_demo_is_portable_across_workspaces(self):
        output = self.root/'example'
        with patch.dict(os.environ, VOLLEYMOLE_WORKSPACE=str(self.root)):
            annual.main(['demo','--output',str(output)])
        result = read_json(output/'timeline.json')
        self.assertEqual(result['frames'], 579)
        self.assertIsNone(result['lufs'])
        moved = self.root/'moved'
        output.rename(moved)
        replay = annual.plan(moved/'story.json')
        self.assertEqual(replay['clips'], result['clips'])
        self.assertEqual([c['chapter'] for c in replay['clips']], list(annual.CHAPTERS))

    def test_silent_short_clip_decodes(self):
        ffmpeg('-i', self.movie, '-an','-c:v','copy',self.root/'silent.mp4')
        self.write(dict(self.clip, source='silent.mp4', end=.65))
        output = self.root/'short'
        annual.main(['render','--story',str(self.story),'--output',str(output),'--quality','720p'])
        report = read_json(output/'timeline.json')
        self.assertIsNone(report['lufs'])
        self.assertEqual(report['frames'], 16)


if __name__ == '__main__':
    unittest.main()

"""Generated black frames and tones only. No match archive or render worker required."""
import array
import http.client
import io
import json
import math
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
import unittest
import wave

from volleymole import broadcast, broadcast_edit
from volleymole.broadcast_type import Ranking
from volleymole.web import films
from volleymole.web.catalog import build_argv
from volleymole.web.server import Workspace, Server


def timeline():
    return {'segments': [
        {'kind': 'teaser', 'timeline_start_frame': 0, 'output_frames': 30},
        {'kind': 'transition', 'timeline_start_frame': 30, 'output_frames': 90, 'next_rank': 1,
         'rank_label': '第一球', 'display_title': '回合\n精选', 'path': '../../unexpected'},
        {'kind': 'rally', 'timeline_start_frame': 120, 'output_frames': 30, 'rank': 1},
        {'kind': 'replay', 'timeline_start_frame': 150, 'output_frames': 30},
    ]}


class BroadcastTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.base = self.root / broadcast.DELIVERY

    def write(self, name, data=b'test'):
        path = self.base / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(data)
        return path

    def seal(self):
        paths = sorted(p for p in self.base.rglob('*') if p.is_file() and p.name != 'SHA256SUMS')
        self.write('SHA256SUMS', ''.join(f'{films.sha256(p)}  {p.relative_to(self.base).as_posix()}\n'
                                        for p in paths).encode())

    def test_optional_and_closed_to_unlisted_assets(self):
        self.assertFalse(broadcast.installed(self.root))
        self.assertFalse(self.base.exists())
        name = 'portrait/flight.mp4'
        path = self.write(name)
        self.write('project/side-out.blend')
        self.write('portrait/other.mp4')
        self.seal()
        self.assertTrue(broadcast.installed(self.root))
        self.assertFalse(broadcast.has_library(self.root))
        self.write('index.html')
        self.assertTrue(broadcast.has_library(self.root))
        self.assertEqual(broadcast.public_file(self.root, name), path)
        for denied in ('portrait/other.mp4', '../after-practice/SHA256SUMS', 'project/side-out.blend',
                       name + '/../flight.mp4', 'SHA256SUMS', 'index.html'):
            with self.assertRaises(FileNotFoundError):
                broadcast.public_file(self.root, denied)
        with self.assertRaises(ValueError):
            broadcast.verify(self.root)
        path.write_bytes(b'different')
        with self.assertRaises(ValueError):
            broadcast.public_file(self.root, name)
        path.rename(self.root / 'moved')
        path.symlink_to(self.root / 'moved')
        with self.assertRaises(FileNotFoundError):
            broadcast.public_file(self.root, name)

    def test_scores_route_to_their_own_files(self):
        self.assertEqual(broadcast.score_prefix('pulse'), '')
        self.assertEqual(broadcast.score_prefix('surge'), 'scores/surge/')
        for bad in ['../pulse', 'rotate', 'silent']:
            with self.assertRaises(ValueError):
                broadcast.score_prefix(bad)
        self.assertEqual([broadcast.score_for_card('decider', 'rotate', i) for i in range(6)],
                         ['decider', 'surge', 'pulse', 'pocket', 'decider', 'surge'])
        self.assertEqual(broadcast.score_for_card('court', 'rotate', 0), 'pulse')
        self.assertEqual(broadcast.score_for_card('court', 'follow', 4), 'court')
        self.assertEqual(broadcast.score_for_card('court', 'surge', 4), 'surge')
        for score in broadcast.SCORES:
            key = broadcast.score_prefix(score)
            for name in ('examples/line-ranked.mp4', 'examples/spin-in-use.mp4', 'portrait/rush.mp4', 'titles/landscape/flight.mov',
                         'preview/landscape/top10.mp4', 'titles/portrait/fun5.mov', 'portrait/fun5.mp4',
                         'preview/showreel.mp4', 'audio/extended/spin-3s.wav', 'editor-kit.zip'):
                self.assertIn(key + name, broadcast.PUBLIC)
            self.assertEqual(key + 'audio/music/flight.wav' in broadcast.PUBLIC, score != 'court')
            if key:
                for name in ('masters/open-gate/line.mov', 'overlays/landscape/dive.mov', 'audio/effects/tape.wav'):
                    self.assertNotIn(key + name, broadcast.PUBLIC)

    def test_fun5_keeps_the_rush_plate_and_uses_four_separate_scores(self):
        self.assertEqual(broadcast.SERIES, {'top10': 'rush', 'fun5': 'rush'})
        self.assertEqual(len(broadcast.PUBLIC | broadcast.DOCUMENTS), 561)
        self.assertEqual(len(broadcast.PUBLIC), 554)
        self.assertEqual(sum(p.endswith('.wav') for p in broadcast.PUBLIC), 134)
        self.assertEqual(sum(p.endswith(('.mp4', '.mov')) for p in broadcast.PUBLIC), 396)
        for score in broadcast.SCORES:
            with self.subTest(score=score):
                prefix = broadcast.score_prefix(score)
                music = score != 'court'
                self.assertEqual(broadcast.audio_bed('fun5', score), 'fun5' if music else 'rush')
                self.assertEqual(broadcast.audio_bed('top10', score), 'rush')
                for clip in broadcast.CLIPS:
                    self.assertEqual(broadcast.audio_bed(clip, score), clip)
                for stem in ('mix', 'music'):
                    path = prefix + f'audio/{stem}/fun5.wav'
                    self.assertEqual(path in broadcast.score_files(score), music)
                    self.assertEqual(path in broadcast.PUBLIC, music)
                self.assertNotIn(prefix + 'audio/effects/fun5.wav', broadcast.PUBLIC)
                self.assertNotIn(prefix + 'audio/mix/top10.wav', broadcast.PUBLIC)
        for bad in [('fun5', 'rotate'), ('../fun5', 'pulse')]:
            with self.assertRaises(ValueError):
                broadcast.audio_bed(*bad)

    def test_auditions_are_shared_across_the_five_score_choices(self):
        for name in ('audition', 'fun5-audition'):
            for prefix in ('', 'preview/'):
                path = f'{prefix}examples/{name}.mp4'
                self.assertIn(path, broadcast.PUBLIC)
                for score in broadcast.SCORES:
                    self.assertNotIn(path, broadcast.score_files(score))
                    self.assertNotIn(f'scores/{score}/' + path, broadcast.PUBLIC)

    def test_fun5_has_musical_cuts_and_cards_in_both_aspects(self):
        for score in broadcast.SCORES:
            prefix = broadcast.score_prefix(score)
            expected = score != 'court'
            files = broadcast.score_files(score)
            for clip in broadcast.STINGERS:
                names = [f'audio/extended/fun5-{clip}-1s.wav', f'audio/extended/fun5-{clip}-3s.wav']
                for fmt in ('portrait', 'landscape'):
                    names.extend([f'fun5/{fmt}/{clip}.mp4', f'preview/fun5/{fmt}/{clip}.mp4',
                                  f'fun5/cards/{fmt}/{clip}.mp4'])
                for name in names:
                    self.assertEqual(prefix + name in files, expected)
                    self.assertEqual(prefix + name in broadcast.PUBLIC, expected)

    def test_only_automatic_fun5_settings_choose_comedy_card_music(self):
        audio = broadcast.card_audio
        self.assertEqual(audio('fun5', 'pocket', 'follow', 3, 'line'),
                         'scores/pocket/audio/extended/fun5-line-3s.wav')
        self.assertEqual(audio('fun5', 'pocket', 'pocket', 3, 'line'),
                         'scores/pocket/audio/extended/line-3s.wav')
        self.assertEqual(audio('fun5', 'court', 'follow', 0, 'tape'),
                         'scores/court/audio/extended/tape-3s.wav')
        self.assertEqual(audio('fun5', 'court', 'rotate', 0, 'dive'), 'audio/extended/fun5-dive-3s.wav')
        order = ['pocket', 'decider', 'surge', 'pulse', 'pocket']
        for i, tune in enumerate(order):
            prefix = broadcast.score_prefix(tune)
            self.assertEqual(audio('fun5', 'pocket', 'rotate', i, 'spin'),
                             prefix + 'audio/extended/fun5-spin-3s.wav')
            for intro in ('rush', 'flight', 'top10', 'none'):
                self.assertEqual(audio(intro, 'pocket', 'rotate', i, 'spin'),
                                 prefix + 'audio/extended/spin-3s.wav')
        for intro in (*broadcast.INTROS, 'none'):
            for score in broadcast.SCORES:
                for setting in broadcast.CARD_SCORES:
                    for i, clip in enumerate(broadcast.STINGERS):
                        path = audio(intro, score, setting, i, clip)
                        self.assertIn(path, broadcast.PUBLIC)
                        if setting in broadcast.SCORES:
                            self.assertEqual(path, broadcast.score_prefix(setting) + f'audio/extended/{clip}-3s.wav')
        for args in [('unknown', 'pulse', 'follow', 0, 'line'), ('fun5', 'pulse', 'follow', 1, '../line'),
                     ('fun5', 'pulse', 'follow', -1, 'spin'), ('fun5', 'pulse', 'rotate', .5, 'tape'),
                     ('fun5', 'court', 'bad', 0, 'dive'), ('fun5', '../score', 'follow', 0, 'line')]:
            with self.assertRaises(ValueError):
                audio(*args)

    def test_fixed_mix_archive_keeps_its_original_inventory(self):
        original = broadcast.ORIGINAL | {'index.html', 'README.md', 'production-notes.html',
                                         'project/side-out.blend', 'project/source.zip'}
        self.assertEqual(len(original), 113)
        for name in original:
            self.write(name)
        self.seal()
        self.assertEqual(set(broadcast.verify(self.root)), original)

    def test_ranking_enter_glint_hold_and_clear(self):
        for w, h in ((360, 640), (640, 360)):
            variants = set()
            for clip in broadcast.STINGERS:
                r = Ranking(w, h, dict(clip=clip, label='十佳球 · 第九球', title='左右调动\n拉开进攻'))
                self.assertIsNone(r.frame(5).getbbox())
                self.assertIsNone(r.frame(86).getbbox())
                variants.add(r.frame(13).tobytes())
                steady = r.frame(55)
                self.assertEqual(steady.tobytes(), r.frame(71).tobytes())
                self.assertNotEqual(steady.tobytes(), r.frame(40).tobytes())
                self.assertEqual(steady.getchannel('A').tobytes(), r.frame(40).getchannel('A').tobytes())
                x1, y1, x2, y2 = steady.getbbox()
                self.assertTrue(x1 > w*.075 and x2 < w*.925 and y1 > 0 and y2 < r.height)
            self.assertEqual(len(variants), 4)
            for title in ['长回合\n来回不松手', 'Side Out · 01', 'Que\u0301bec 9–7', '一传稳住']:
                self.assertIsNotNone(Ranking(w, h, dict(clip='line', label='第九球', title=title)).frame(48).getbbox())
            with self.assertRaises(ValueError):
                Ranking(w, h, dict(clip='line', label='第一球', title='字'*180))

    def test_catalog_and_extras(self):
        for name in broadcast.PUBLIC | broadcast.DOCUMENTS:
            self.write(name)
        self.seal()
        self.assertEqual(set(broadcast.verify(self.root)), broadcast.PUBLIC | broadcast.DOCUMENTS)
        self.write('notes.private')
        with self.assertRaises(ValueError):
            broadcast.verify(self.root)

    def test_timeline_only_changes_complete_rank_cards(self):
        doc = timeline()
        self.assertEqual(broadcast_edit.plan(doc, 180, 'dive'),
                         [{'start': 30, 'rank': 1, 'clip': 'dive', 'title': '回合\n精选', 'label': '第一球'}])
        self.assertEqual(broadcast_edit.plan(None, 180), [])
        self.assertEqual(doc, timeline())
        for key, value in [('timeline_start_frame', 21), ('next_rank', 2), ('output_frames', 91),
                           ('display_title', ' '), ('kind', 'rally')]:
            broken = timeline()
            broken['segments'][1][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                broadcast_edit.plan(broken, 180)
        with self.assertRaises(ValueError):
            broadcast_edit.plan(doc, 181)
        with self.assertRaises(ValueError):
            broadcast_edit.plan(doc, 180, '../clip')

    def test_workbench_uses_the_same_cli_and_a_fixed_workspace(self):
        app = Workspace.__new__(Workspace)
        app.root = self.root
        values = dict(movie='inputs/game.mp4', intro='flight', report='runs/a/render_report_lively.json',
                      transition='tape', score='pocket', card_score='rotate', mix_level='as-mixed',
                      output='runs/b/clip.mp4')
        argv, clean = build_argv('broadcast', 'assemble', values, app.argument_path)
        self.assertEqual(argv[:2], ['broadcast', 'assemble'])
        self.assertEqual(clean['output'], str(self.root / values['output']))
        params = broadcast.argument_parser(include_workspace=True).parse_args(argv[1:])
        self.assertEqual((params.intro, params.transition), ('flight', 'tape'))
        self.assertEqual((params.score, params.card_score), ('pocket', 'rotate'))
        self.assertEqual(params.mix_level, 'as-mixed')
        self.assertEqual(params.output, self.root / 'runs/b/clip.mp4')
        for field, bad in [('workspace', '/tmp'), ('report', '../another/report.json'),
                           ('movie', 'outputs/venues/broadcast/portrait/rush.mp4'),
                           ('output', 'outputs/published/movie.mp4'), ('intro', 'anything'),
                           ('score', 'rotate'), ('score', '../../surge'), ('card_score', 'unknown'),
                           ('mix_level', 'louder')]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                build_argv('broadcast', 'assemble', {**values, field: bad}, app.argument_path)
        self.assertEqual(build_argv('broadcast','verify',{},app.argument_path)[0], ['broadcast','verify'])

    def test_matching_excludes_original_cards_and_cannot_boost(self):
        trim = broadcast_edit._trim_db
        self.assertEqual(trim('match-game', -19.6, -14.1, True), -4.5)
        self.assertEqual(trim('match-game', -19.6, -15.2, False), -4.4)
        self.assertEqual(trim('match-game', -32, -14, True), -6)
        self.assertEqual(trim('match-game', -13, -14, False), 0)
        self.assertEqual(trim('match-game', None, -14, True), 0)
        self.assertEqual(trim('match-game', -22, None, False), 0)
        self.assertEqual(trim('as-mixed', -18, -14, True), 0)
        self.assertEqual(trim('lower-6', None, None, False), -6)
        stride = broadcast_edit.PCM_FRAME
        pcm = io.BytesIO(b'X'*stride*120 + b'A'*stride*30 + b'Y'*stride*90 + b'B'*stride*60)
        kept = broadcast_edit._retained_pcm(pcm, 180, 120, [({'start': 30}, None, None, None)])
        self.assertEqual(b''.join(kept), b'A'*stride*30 + b'B'*stride*60)

    @unittest.skipUnless(shutil.which('ffmpeg'), 'needs FFmpeg')
    def test_matching_adjusts_only_inserts_and_tolerates_silence(self):
        def tone(name, amplitude):
            path = self.root / name
            subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-f', 'lavfi', '-i',
                            'sine=f=440:sample_rate=48000:duration=3', '-ac', '2',
                            '-af', f'volume={amplitude}', '-c:a', 'pcm_s24le', str(path)], check=True)
            return path
        game, cue = tone('game.wav', 1), tone('cue.wav', 1.7)
        stride = broadcast_edit.PCM_FRAME
        def levels(mode, has_audio=True):
            path = self.root / (mode+'.pcm')
            out = broadcast_edit._pcm(path, game, has_audio, 90, cue, 90, [], mode)
            payload = path.read_bytes()
            self.assertEqual(len(payload), stride * 180)
            samples = array.array('f', payload[:stride*80])
            return out, math.sqrt(sum(s*s for s in samples)/len(samples)), payload[stride*90:]
        original, raw, body = levels('as-mixed')
        adjusted, matched, same = levels('match-game')
        fixed, quiet, also_same = levels('lower-6')
        self.assertEqual(body, same)
        self.assertEqual(body, also_same)
        self.assertEqual(original['intro']['gain_db'], 0)
        self.assertEqual(fixed['intro']['gain_db'], -6)
        self.assertAlmostEqual(20*math.log10(quiet/raw), -6, places=4)
        self.assertAlmostEqual(20*math.log10(matched/raw), adjusted['intro']['gain_db'], places=4)
        self.assertAlmostEqual(adjusted['intro']['gain_db'], 1-20*math.log10(1.7), delta=.11)
        silent, retained, tail = levels('match-game', False)
        self.assertIsNone(silent['game_lufs'])
        self.assertEqual(raw, retained)
        self.assertFalse(any(tail))
        self.assertIsNone(broadcast_edit._integrated_lufs([tail]))

    def test_edit_avoids_published_and_sealed_directories(self):
        movie = self.root / 'game.mp4'
        movie.write_bytes(b'file')
        for dst in ('outputs/published/id/other.mp4', 'outputs/venues/after-practice/unused.mp4',
                    'outputs/venues/broadcast/unused.mp4'):
            with self.assertRaises(FileExistsError):
                broadcast_edit.assemble(self.root, movie, self.root / dst)

    def test_web_range_and_separate_workbench_scope(self):
        self.write('overlays/landscape/tape.mov', b'123456789')
        self.write('audio/music/fun5.wav', b'123456789')
        self.write('scores/pocket/audio/mix/fun5.wav', b'123456789')
        self.write('examples/fun5-audition.mp4', b'123456789')
        self.write('preview/examples/fun5-audition.mp4', b'123456789')
        self.write('fun5/portrait/spin.mp4', b'123456789')
        self.write('scores/surge/preview/fun5/landscape/tape.mp4', b'123456789')
        self.write('scores/pocket/fun5/cards/portrait/line.mp4', b'123456789')
        self.write('scores/decider/audio/extended/fun5-dive-3s.wav', b'123456789')
        self.write('project/side-out.blend')
        self.seal()
        app = Workspace.__new__(Workspace)
        app.root = self.root
        with self.assertRaises(ValueError):
            app.path(str(self.base/'overlays/landscape/tape.mov'))
        with Server(('127.0.0.1', 0), app) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                for key, expected in [('overlays/landscape/tape.mov?download=1', 206),
                                      ('audio/music/fun5.wav?download=1', 206),
                                      ('scores/pocket/audio/mix/fun5.wav?download=1', 206),
                                      ('examples/fun5-audition.mp4?download=1', 206),
                                      ('preview/examples/fun5-audition.mp4?download=1', 206),
                                      ('fun5/portrait/spin.mp4?download=1', 206),
                                      ('scores/surge/preview/fun5/landscape/tape.mp4?download=1', 206),
                                      ('scores/pocket/fun5/cards/portrait/line.mp4?download=1', 206),
                                      ('scores/decider/audio/extended/fun5-dive-3s.wav?download=1', 206),
                                      ('scores/court/fun5/portrait/spin.mp4', 404),
                                      ('scores/pocket/examples/fun5-audition.mp4', 404),
                                      ('scores/court/audio/mix/fun5.wav', 404),
                                      ('audio/effects/fun5.wav', 404),
                                      ('project/side-out.blend', 404), ('..%2Fproject/side-out.blend', 404)]:
                    conn = http.client.HTTPConnection('127.0.0.1', server.server_port, timeout=5)
                    try:
                        conn.request('GET', broadcast.URL + key, headers={'Range': 'bytes=3-5'})
                        res = conn.getresponse()
                        self.assertEqual(res.status, expected)
                        data = res.read()
                        if expected == 206:
                            self.assertEqual(data, b'456')
                            self.assertIn('attachment', res.getheader('Content-Disposition'))
                    finally:
                        conn.close()
            finally:
                server.shutdown()
                thread.join(timeout=3)

    def test_audio_join_only_changes_replacement(self):
        import io
        import struct
        sample = struct.Struct('<ff')
        before = sample.pack(.36, -.22) * 6
        after = sample.pack(-.11, .41) * 6
        data = io.BytesIO(before + sample.pack(0, 0) * 800 + after)
        cut = len(before) + 800 * sample.size
        broadcast_edit._ease_audio_edge(data, len(before), entering=True)
        broadcast_edit._ease_audio_edge(data, cut, entering=False)
        result = data.getvalue()
        self.assertEqual(len(result), cut + len(after))
        self.assertEqual(result[:len(before)], before)
        self.assertEqual(result[cut:], after)
        self.assertEqual(result[len(before):len(before)+8], before[-8:])
        self.assertEqual(result[cut-8:cut], after[:8])
        for i in range(144, 800-144):
            self.assertEqual(sample.unpack_from(result, len(before) + 8*i), (0., 0.))

    @unittest.skipUnless(shutil.which('ffmpeg'), 'needs FFmpeg')
    def test_bt709_assembly_accepts_tagged_601_and_full_range(self):
        self.assertEqual(broadcast_edit._color_options({}), [])
        self.assertEqual(broadcast_edit._color_options(dict(color_range='tv', color_space='bt709')), [])
        for full in (False, True):
            fields = dict(color_range='pc' if full else 'tv', color_space='smpte170m')
            filters = ['scale=in_range=tv:out_range=pc'] if full else []
            filters += ['setparams=colorspace=smpte170m:range=' + fields['color_range'],
                        broadcast_edit._color_options(fields)[1],
                        'setparams=colorspace=bt709:range=tv', 'scale=1:1']
            r, g, b = subprocess.check_output([
                *broadcast_edit.FFMPEG, '-f', 'lavfi', '-i', 'color=red:size=144x256:rate=30:duration=1',
                '-vf', ','.join(filters), '-pix_fmt', 'rgb24', '-frames:v', '1', '-f', 'rawvideo', 'pipe:1'])
            self.assertGreater(r, 248)
            self.assertLess(max(g, b), 5)

    @unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'), 'needs FFmpeg')
    def test_real_edit_frame_boundaries_and_no_overwrite(self):
        def video(path, color, seconds, silent=True):
            cmd = ['ffmpeg', '-nostdin', '-v', 'error', '-f', 'lavfi',
                   '-i', f'color={color}:size=144x256:rate=30:duration={seconds}']
            if not silent:
                cmd += ['-f', 'lavfi', '-i', f'sine=440:duration={seconds}:sample_rate=48000']
            # The lavfi color source is BT.601. Make a BT.709 plate like the actual 4K package.
            cmd += ['-vf', 'scale=in_color_matrix=bt601:out_color_matrix=bt709,'
                    'setparams=range=limited:colorspace=bt709:color_primaries=bt709:color_trc=bt709']
            subprocess.run(cmd + ['-threads', '1', '-c:v', 'libx264', '-y', str(path)], check=True)

        def wav(path, seconds):
            with wave.open(str(path), 'wb') as target:
                target.setnchannels(2)
                target.setsampwidth(3)
                target.setframerate(48000)
                target.writeframes(b'\x00' * 48000 * seconds * 6)

        def rgb(path, frame):
            return subprocess.check_output(['ffmpeg', '-nostdin', '-v', 'error', '-threads', '1',
                                            '-ss', str(frame / 30), '-i', str(path), '-frames:v', '1',
                                            '-vf', 'crop=8:8:4:4,scale=1:1', '-pix_fmt', 'rgb24',
                                            '-f', 'rawvideo', 'pipe:1'])

        video(self.write('portrait/rush.mp4'), 'blue', 4)
        video(self.write('portrait/top10.mp4'), 'yellow', 4)
        video(self.write('portrait/fun5.mp4'), 'lime', 4)
        video(self.write('cards/portrait/spin.mp4'), 'red', 3)
        wav(self.write('audio/mix/rush.wav'), 4)
        wav(self.write('audio/extended/spin-3s.wav'), 3)
        def tone(path, duration, pitch):
            subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-f', 'lavfi',
                            '-i', f'sine=f={pitch}:duration={duration}:sample_rate=48000',
                            '-ac', '2', '-c:a', 'pcm_s24le', '-y', str(path)], check=True)
            return films.sha256(path)
        opener_hash = tone(self.write('scores/pocket/audio/mix/rush.wav'), 4, 260)
        card_hash = tone(self.write('scores/surge/audio/extended/spin-3s.wav'), 3, 660)
        comic_hash = tone(self.write('scores/pocket/audio/mix/fun5.wav'), 4, 740)
        comic_card_hash = tone(self.write('scores/pocket/audio/extended/fun5-spin-3s.wav'), 3, 880)
        rotated_hash = tone(self.write('audio/extended/fun5-spin-3s.wav'), 3, 930)
        regular_hash = tone(self.write('scores/pocket/audio/extended/spin-3s.wav'), 3, 580)
        court_hash = tone(self.write('scores/court/audio/mix/rush.wav'), 4, 350)
        self.seal()
        source, edit = self.root / 'game.mp4', self.root / 'new.mp4'
        video(source, 'white', 6, silent=False)
        before = films.sha256(source)
        report = self.root / 'report.json'
        report.write_text(json.dumps(timeline()))
        data = broadcast_edit.assemble(self.root, source, edit, report=report)
        self.assertEqual(data['frames'], 300)
        self.assertEqual((data['score'], data['card_score'], data['cards'][0]['score']),
                         ('pulse', 'follow', 'pulse'))
        alt = self.root / 'picked.mp4'
        picked = broadcast_edit.assemble(self.root, source, alt, report=report, intro='top10',
                                         score='pocket', card_score='surge')
        self.assertEqual(picked['intro'], 'top10')
        self.assertEqual(picked['offset_frames'], 120)
        r, g, b = rgb(alt, 75)
        self.assertGreater(min(r, g), 225)
        self.assertLess(b, 10)
        self.assertEqual(picked['intro_wav_sha256'], opener_hash)
        self.assertEqual(picked['cards'][0]['wav_sha256'], card_hash)
        self.assertEqual(picked['loudness']['mode'], 'match-game')
        self.assertEqual(picked['loudness']['intro']['start_frame'], 0)
        self.assertEqual(picked['loudness']['cards'][0]['start_frame'], 150)
        comic = self.root / 'comic.mp4'
        fun = broadcast_edit.assemble(self.root, source, comic, report=report, intro='fun5', score='pocket')
        self.assertEqual(fun['intro_wav_sha256'], comic_hash)
        self.assertEqual(fun['cards'][0]['wav_sha256'], comic_card_hash)
        self.assertEqual(fun['cards'][0]['score'], 'pocket')
        self.assertGreater(rgb(comic, 75)[1], 225)
        self.assertLess(rgb(comic, 75)[0], 10)
        named = self.root / 'named.mp4'
        manual = broadcast_edit.assemble(self.root, source, named, report=report, intro='fun5',
                                         score='pocket', card_score='pocket')
        self.assertEqual(manual['intro_wav_sha256'], comic_hash)
        self.assertEqual(manual['cards'][0]['wav_sha256'], regular_hash)
        venue = self.root / 'venue.mp4'
        dry = broadcast_edit.assemble(self.root, source, venue, report=report, intro='fun5',
                                      score='court', card_score='rotate')
        self.assertEqual(dry['intro_wav_sha256'], court_hash)
        self.assertEqual(dry['cards'][0]['score'], 'pulse')
        self.assertEqual(dry['cards'][0]['wav_sha256'], rotated_hash)
        for movie, start, pitch in [(alt, 1, 260), (alt, 5.5, 660), (alt, 8.3, 440),
                                    (comic, 1, 740), (comic, 5.5, 880), (comic, 8.3, 440),
                                    (named, 1, 740), (named, 5.5, 580),
                                    (venue, 1, 350), (venue, 5.5, 930)]:
            samples = array.array('h', subprocess.check_output([
                'ffmpeg', '-v', 'error', '-ss', str(start), '-i', str(movie), '-vn', '-t', '0.5',
                '-ac', '1', '-ar', '48000', '-f', 's16le', 'pipe:1']))
            self.assertAlmostEqual(2 * sum(x < 0 <= y for x, y in zip(samples, samples[1:])), pitch, delta=3)
        self.assertEqual(data['cards'][0]['output_start'], 150)
        self.assertEqual(data['complete_decode'], 'passed')
        self.assertEqual(broadcast_edit._probe(edit, delivery=True)[:3], (144, 256, 300))
        self.assertEqual(films.sha256(source), before)
        self.assertEqual(json.loads(edit.with_suffix('.broadcast.json').read_text()), data)
        self.assertLess(rgb(edit, 119)[0], 10)
        for frame in (120, 149, 240, 299):
            self.assertGreater(min(rgb(edit, frame)), 230)
        for frame in (150, 239):
            r, g, b = rgb(edit, frame)
            self.assertGreater(r, 222)
            self.assertLess(max(g, b), 20)
        with self.assertRaises(FileExistsError):
            broadcast_edit.assemble(self.root, source, edit)
        with self.assertRaises(FileExistsError):
            broadcast_edit.assemble(self.root, source, source)
        job = dict(command='broadcast', subcommand='assemble', status='succeeded',
                   values={'movie':str(source), 'output':str(edit)})
        self.assertEqual(films.publish_job(self.root, job), [data['sha256'][:24]])
        src = Workspace.__new__(Workspace)
        src.root = self.root
        film = films.detail(src, data['sha256'][:24])
        self.assertEqual(film['verification'],'passed')
        self.assertEqual(film['highlights'],[dict(rank=1, title='回合\n精选')])
        self.assertEqual(films.publish_job(self.root, {**job,'status':'failed'}), [])
        source.write_bytes(b'replaced')
        self.assertEqual(films.publish_job(self.root,job), [])

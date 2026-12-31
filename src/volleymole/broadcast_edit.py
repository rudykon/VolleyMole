"""Frame-exact delivery pass for the optional Side Out package.

The master film is the only source. The timing report contributes frame counts,
rank labels and titles, never instructions, commands or media paths to open.
"""
from contextlib import contextmanager
from fractions import Fraction
import hashlib
import json
import math
import os
import re
import struct
from pathlib import Path
import subprocess
import tempfile

from . import broadcast
from .web.films import SHELF, sha256

FPS = 30
SAMPLES = 48000 // FPS
PCM_FRAME = SAMPLES * 2 * 4  # f32 stereo bytes per picture
CARD = 90
FFMPEG = ['ffmpeg', '-nostdin', '-v', 'error', '-xerror', '-filter_threads', '2', '-threads', '2']


def _probe(path, *, delivery=False):
    data = json.loads(subprocess.check_output([
        'ffprobe', '-v', 'error', '-protocol_whitelist', 'file', '-show_streams', '-of', 'json', str(path)]))
    videos = [s for s in data['streams'] if s['codec_type'] == 'video']
    audios = [s for s in data['streams'] if s['codec_type'] == 'audio']
    if len(videos) != 1:
        raise ValueError('请选择只包含一条画面的 30 帧 MP4')
    v = videos[0]
    w, h = v['width'], v['height']
    if delivery and (v.get('sample_aspect_ratio') != '1:1' or v.get('color_range') != 'tv'
                     or any(v.get(key) != 'bt709' for key in ('color_space', 'color_transfer', 'color_primaries'))):
        raise ValueError('成片的像素比例或 BT.709 色彩标记不完整')
    if (v.get('avg_frame_rate') != '30/1' or v.get('r_frame_rate') != '30/1'
            or 'nb_frames' not in v or 'duration' not in v
            or abs(float(v['duration']) * FPS - int(v['nb_frames'])) > .1):
        raise ValueError('片头与转场只接入恒定 30 帧/秒的成片')
    if (w % 2 or h % 2 or max(w, h) > 3840 or min(w, h) * 16 != max(w, h) * 9
            or v.get('sample_aspect_ratio') not in (None, '1:1', 'N/A')
            or any(s.get('rotation', 0) for s in v.get('side_data_list', []))):
        raise ValueError('需要实际像素比例为 9∶16 或 16∶9 的成片，最大支持 4K')
    if v.get('color_transfer') in {'smpte2084', 'arib-std-b67'}:
        raise ValueError('场馆素材为 SDR，请先将 HDR 成片转换为 SDR')
    # Average rate alone can still describe a stream with dropped/duplicated timestamps.
    ticks = subprocess.check_output([
        'ffprobe', '-v', 'error', '-protocol_whitelist', 'file', '-select_streams', 'v:0',
        '-show_entries', 'packet=pts', '-of', 'default=noprint_wrappers=1:nokey=1', str(path)])
    pts = sorted(int(s) for s in ticks.splitlines())
    scale = Fraction(v['time_base']) * FPS
    if (not pts or len(pts) != int(v['nb_frames'])
            or any(abs((t-pts[0])*scale.numerator - i*scale.denominator)*20 > scale.denominator
                   for i, t in enumerate(pts))):
        raise ValueError('原片时间戳不连续，请先转为恒定 30 帧/秒')
    if audios and abs(float(audios[0].get('start_time', 0)) - float(v.get('start_time', 0))) > .002:
        raise ValueError('输入音轨与首帧起点不同，请先对齐时间线')
    return w, h, int(v['nb_frames']), audios, v


def _color_options(video):
    """Keep ordinary HD YUV samples intact. Convert explicitly flagged SDR formats to TV-range 709."""
    filters = []
    if video.get('color_range') == 'pc':
        filters.append('scale=in_range=pc:out_range=tv')
    fields = dict(color_primaries='iprimaries', color_transfer='itrc', color_space='ispace')
    if any(video.get(k) not in (None, 'unknown', 'bt709') for k in fields):
        # Let the decoder supply every known color property. Unspecified HD tags default to 709.
        missing = [option + '=bt709' for key, option in fields.items() if video.get(key) in (None, 'unknown')]
        filters.append(':'.join(['colorspace=all=bt709', 'irange=tv', 'range=tv', 'format=yuv420p', *missing]))
    return ['-vf', ','.join(filters)] if filters else []


def plan(report, frames, transition='cycle'):
    """Validate a complete master timeline before generating a single replacement."""
    if transition not in ('cycle', *broadcast.STINGERS):
        raise ValueError('没有这个场馆转场')
    if report is None:
        return []
    if not isinstance(report, dict) or not isinstance(report.get('segments'), list):
        raise ValueError('需要 lively 渲染报告')
    cards, offset = [], 0
    segments = report['segments']
    for i, seg in enumerate(segments):
        if not isinstance(seg, dict) or seg.get('kind') not in ('teaser', 'transition', 'rally', 'replay'):
            raise ValueError('渲染报告包含无法识别的片段')
        n = seg.get('output_frames')
        if (type(n) is not int or n < 1 or type(seg.get('timeline_start_frame')) is not int
                or seg['timeline_start_frame'] != offset):
            raise ValueError('时间线帧号不连续')
        if seg['kind'] == 'transition':
            rank = seg.get('next_rank')
            after = segments[i + 1] if i + 1 < len(segments) else {}
            if (n != CARD or type(rank) is not int or rank < 1 or not isinstance(after, dict)
                    or after.get('kind') != 'rally' or type(after.get('rank')) is not int
                    or after['rank'] != rank):
                raise ValueError('排名卡须为 90 帧并对应紧随其后的完整回合')
            title = seg.get('display_title') or seg.get('original_title')
            label = seg.get('rank_label') or f'第 {rank} 球'
            if any(not isinstance(v, str) or not v.strip() or len(v) > 180 for v in (label, title)):
                raise ValueError('排名或标题为空或过长')
            kind = broadcast.STINGERS[len(cards) % len(broadcast.STINGERS)] if transition == 'cycle' else transition
            cards.append(dict(start=offset, rank=rank, label=label.strip(), title=title.strip(), clip=kind))
        offset += n
    if offset != frames or not cards:
        raise ValueError('渲染报告的时长与成片不一致，或时间线里没有转场')
    return cards


def _label(path, w, h, card):
    """Build a lossless, centered transparent title pass for the selected camera."""
    from .broadcast_type import Ranking
    motion = Ranking(w, h, card)
    cmd = [*FFMPEG, '-f', 'rawvideo', '-pixel_format', 'rgba', '-s', f'{w}x{motion.height}',
           '-r', str(FPS), '-i', 'pipe:0', '-an', '-c:v', 'qtrle', '-g', str(CARD),
           '-pix_fmt', 'argb', str(path)]
    with _process(cmd, writing=True) as dest:
        for frame in range(1, CARD+1):
            dest.write(motion.frame(frame).tobytes())


def _ease_audio_edge(stream, cut, *, entering):
    """Ease the first or last 3 ms of replacement audio to the neighboring, untouched sample."""
    stereo = struct.Struct('<ff')
    size = 144  # samples per channel at 48 kHz
    stream.seek(cut - stereo.size if entering else cut)
    left, right = stereo.unpack(stream.read(stereo.size))
    start = cut if entering else cut - size * stereo.size
    stream.seek(start)
    data = bytearray(stream.read(size * stereo.size))
    for i in range(size):
        distance = i if entering else size - 1 - i
        gain = .5 * (1 + math.cos(math.pi * distance / (size - 1)))
        a, b = stereo.unpack_from(data, i * stereo.size)
        stereo.pack_into(data, i * stereo.size, a + (left - a) * gain, b + (right - b) * gain)
    stream.seek(start)
    stream.write(data)


def _integrated_lufs(blocks):
    """Meter the stereo signal as heard by the encoder, using the EBU R128 gates."""
    cmd = ['ffmpeg', '-nostdin', '-hide_banner', '-nostats', '-xerror', '-filter_threads', '1',
           '-f', 'f32le', '-ar', '48000', '-ac', '2', '-i', 'pipe:0',
           '-af', 'ebur128=framelog=verbose', '-f', 'null', '-']
    with tempfile.TemporaryFile() as log:
        with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=log) as meter:
            with meter.stdin:
                for block in blocks:
                    meter.stdin.write(block)
        log.seek(0)
        result = re.findall(rb'\bI:\s*(-?[0-9]+(?:\.[0-9]+)?)\s+LUFS', log.read())
    if meter.returncode or not result:
        raise ValueError('无法测量节目响度，请检查 FFmpeg 的 ebur128 滤镜，或选择保留原混音')
    value = float(result[-1])
    return value if value > -70 else None


def _retained_pcm(stream, n, intro_frames, cards):
    """Stream the original sound around the old title cards, in bounded chunks."""
    pos = 0
    for stop in [card['start'] for card, *_ in cards] + [n]:
        stream.seek((intro_frames + pos) * PCM_FRAME)
        remaining = (stop - pos) * PCM_FRAME
        while remaining:
            chunk = stream.read(min(remaining, 2**20))
            if not chunk:
                raise ValueError('原声音轨提前结束')
            yield chunk
            remaining -= len(chunk)
        pos = stop + CARD


def _trim_db(mode, game, cue, opening):
    if mode == 'lower-6':
        return -6.0
    if mode == 'as-mixed' or game is None or cue is None:
        return 0.0
    # Leave the opener up to 1 LU above play. Never boost a quiet effect or a loud master.
    return round(max(-6.0, min(0.0, game + int(opening) - cue)), 1)


def _pcm(path, main, has_audio, n, intro_wav, intro_frames, cards, mix_level):
    """Decode once and replace only exact sample ranges. Do not concatenate AAC packets."""
    def insert(target, file, count, opening=False):
        samples = subprocess.check_output([*FFMPEG, '-i', str(file), '-vn', '-ar', '48000', '-ac', '2',
                                           '-f', 'f32le', 'pipe:1'])
        if len(samples) != count * PCM_FRAME:
            raise ValueError(f'音轨长度不符 {file.name}')
        loudness = _integrated_lufs([samples]) if game is not None else None
        gain_db = _trim_db(mix_level, game, loudness, opening)
        if gain_db:
            import numpy as np
            samples = (np.frombuffer(samples, dtype='<f4') * (10 ** (gain_db / 20))).astype('<f4').tobytes()
        target.write(samples)
        return {'start_frame': target.tell() // PCM_FRAME - count, 'cue_lufs': loudness, 'gain_db': gain_db}

    with path.open('w+b') as stream:
        stream.seek(intro_frames * PCM_FRAME)
        if has_audio:
            subprocess.run([*FFMPEG, '-protocol_whitelist', 'file', '-i', str(main), '-map', '0:a:0',
                            '-ar', '48000', '-ac', '2', '-f', 'f32le', 'pipe:1'], stdout=stream, check=True)
        stream.truncate((n + intro_frames) * PCM_FRAME)
        game = None
        if has_audio and mix_level == 'match-game' and n - len(cards) * CARD >= 12:
            game = _integrated_lufs(_retained_pcm(stream, n, intro_frames, cards))
        levels = {'mode': mix_level, 'game_lufs': game, 'intro': None, 'cards': []}
        if intro_wav:
            stream.seek(0)
            levels['intro'] = insert(stream, intro_wav, intro_frames, opening=True)
        if has_audio and intro_frames and (not cards or cards[0][0]['start']):
            _ease_audio_edge(stream, intro_frames * PCM_FRAME, entering=False)
        for card, _, audio, _ in cards:
            start = (intro_frames + card['start']) * PCM_FRAME
            stream.seek(start)
            levels['cards'].append(insert(stream, audio, CARD))
            if has_audio:
                if card['start']:
                    _ease_audio_edge(stream, start, entering=True)
                _ease_audio_edge(stream, start + CARD * PCM_FRAME, entering=False)
        return levels


@contextmanager
def _process(cmd, *, writing=False):
    with subprocess.Popen(cmd, **({'stdin': subprocess.PIPE} if writing else {'stdout': subprocess.PIPE})) as proc:
        try:
            yield proc.stdin if writing else proc.stdout
            if writing:
                proc.stdin.close()
            if proc.wait() != 0:
                raise ValueError('FFmpeg 未能完整处理视频')
        finally:
            if proc.poll() is None:
                proc.kill()


def _copy(source, target, count):
    while count:
        buf = source.read(min(count, 2**21))
        if not buf:
            raise ValueError('视频提前结束，已停止写入')
        if target is not None:
            target.write(buf)
        count -= len(buf)


def _video(movie, dst, audio, w, h, n, opener, extra, cards, source_video):
    """Consume one original stream and at most one short replacement at a time."""
    stride = w * h * 3 // 2
    raw = ['-an', '-pix_fmt', 'yuv420p', '-fps_mode', 'passthrough', '-f', 'rawvideo', 'pipe:1']
    enc = [*FFMPEG, '-f', 'rawvideo', '-pix_fmt', 'yuv420p', '-s', f'{w}x{h}', '-r', '30', '-i', 'pipe:0',
           '-f', 'f32le', '-ar', '48000', '-ac', '2', '-i', str(audio),
           '-map', '0:v:0', '-map', '1:a:0',
           '-vf', 'setsar=1,setparams=range=limited:color_primaries=bt709:color_trc=bt709:colorspace=bt709',
           '-c:v', 'libx264', '-threads', '6', '-crf', '16', '-color_range', 'tv',
           '-preset', 'fast', '-c:a', 'aac', '-b:a', '256k', '-colorspace', 'bt709',
           '-color_primaries', 'bt709', '-color_trc', 'bt709', '-movflags', '+faststart', str(dst)]
    scale = f'scale={w}:{h}:flags=lanczos,setsar=1,format=yuv420p'
    def clip(path, length, overlay=None):
        cmd = [*FFMPEG, '-i', str(path)]
        if overlay:
            graph = (f'[0:v]{scale}[plate];[1:v]format=rgba,'
                     'scale=out_color_matrix=bt709:out_range=tv,format=yuva420p[type];'
                     '[plate][type]overlay=x=0:y=(H-h)/2:shortest=1:format=yuv420[v]')
            cmd += ['-i', str(overlay), '-filter_complex_threads', '2', '-filter_complex', graph, '-map', '[v]']
        else:
            cmd += ['-vf', scale]
        with _process(cmd + raw) as decoded:
            _copy(decoded, output, length * stride)
            if decoded.read(1):
                raise ValueError(f'素材画格数超出规格 {path.name}')
    with _process(enc, writing=True) as output:
        if opener:
            clip(opener, extra)
        original = [*FFMPEG, '-protocol_whitelist', 'file', '-i', str(movie), '-map', '0:v:0',
                    *_color_options(source_video), *raw]
        with _process(original) as body:
            pos = 0
            for card, background, _, label in cards:
                _copy(body, output, (card['start'] - pos) * stride)
                _copy(body, None, CARD * stride)
                clip(background, CARD, label)
                pos = card['start'] + CARD
            _copy(body, output, (n - pos) * stride)
            if body.read(1):
                raise ValueError('实际画格数超出片长')


def assemble(root, movie, out, *, intro='rush', report=None, transition='cycle',
             score=broadcast.DEFAULT_SCORE, card_score='follow', mix_level='match-game'):
    """Publish a separate movie and an audit record. Never modify the original edit."""
    movie = movie.resolve(strict=True)
    out = out.absolute()
    if movie.suffix.lower() != '.mp4' or out.suffix.lower() != '.mp4':
        raise ValueError('输入、输出都需要 MP4 文件')
    if intro not in (*broadcast.INTROS, 'none') or (intro == 'none' and not report):
        raise ValueError('请选择片头或提供排名卡报告')
    if score not in broadcast.SCORES or card_score not in broadcast.CARD_SCORES:
        raise ValueError('请选择有效的场馆配乐和排名卡配乐')
    if mix_level not in broadcast.MIX_LEVELS:
        raise ValueError('请选择有效的片头和排名卡音量')
    record = out.with_suffix('.broadcast.json')
    if (out.resolve().is_relative_to(root / broadcast.DELIVERY.parent)
            or out.resolve().is_relative_to(root / SHELF)
            or any(os.path.lexists(f) for f in (out, record))):
        raise FileExistsError('输出文件已存在或位于交付包内，请指定新位置')
    w, h, frames, sound, source_video = _probe(movie)
    if report and (report.suffix.lower() != '.json' or not report.is_file()):
        raise ValueError('预期的排名卡报告为 JSON 文件')
    content = report.read_bytes() if report else None
    timing = json.loads(content) if report else None
    if report and not isinstance(timing, dict):
        raise ValueError('排名卡报告应为 JSON 对象')
    if timing and timing.get('output') and (not isinstance(timing['output'], str)
                                             or Path(timing['output']).name != movie.name):
        raise ValueError('报告中的成片名称不匹配')
    tasks = plan(timing, frames, transition)
    fmt = 'portrait' if h > w else 'landscape'
    extra = broadcast.INTROS.get(intro, 0)
    def asset(name):
        return broadcast.public_file(root, name)
    opener = asset(f'{fmt}/{intro}.mp4') if extra else None
    music = None
    if extra:
        bed = broadcast.audio_bed(intro, score)
        music = asset(broadcast.score_prefix(score) + f'audio/mix/{bed}.wav')
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix='.broadcast-') as td:
        tmp = Path(td)
        cards = []
        for i, card in enumerate(tasks):
            clip = card['clip']
            bg = asset(f'cards/{fmt}/{clip}.mp4')
            tune = broadcast.score_for_card(score, card_score, i)
            card['score'] = tune
            soundfile = asset(broadcast.card_audio(intro, score, card_score, i, clip))
            label = tmp / f'rank-{i:03}.mov'
            _label(label, w, h, card)
            cards.append((card, bg, soundfile, label))
        raw = tmp / 'stereo.pcm'
        master = tmp / 'cut.mp4'
        source_hash = sha256(movie)
        levels = _pcm(raw, movie, bool(sound), frames, music, extra, cards, mix_level)
        _video(movie, master, raw, w, h, frames, opener, extra, cards, source_video)
        out_w, out_h, count, streams, _ = _probe(master, delivery=True)
        if ((out_w, out_h, count) != (w, h, frames + extra) or len(streams) != 1
                or abs(float(streams[0]['duration']) - count / FPS) > .002):
            raise ValueError('输出画格数或音轨长度不符')
        subprocess.run([*FFMPEG, '-i', str(master), '-map', '0:v:0', '-map', '0:a:0', '-f', 'null', '-'],
                       check=True)
        if sha256(movie) != source_hash:
            raise ValueError('制作过程中源文件发生变化，已停止另存')
        data = {'source': movie.name, 'source_sha256': source_hash, 'output': out.name,
                'complete_decode': 'passed',
                'sha256': sha256(master), 'fps': FPS, 'width': w, 'height': h, 'frames': count,
                'intro': intro, 'offset_frames': extra, 'transition_frames': CARD,
                'score': score, 'card_score': card_score, 'loudness': levels,
                'intro_wav_sha256': sha256(music) if music else None,
                'cards': [dict(item, output_start=item['start'] + extra, wav_sha256=sha256(wav))
                          for item, _, wav, _ in cards]}
        if report:
            data['timing_sha256'] = hashlib.sha256(content).hexdigest()
            if timing.get('collection') in ('highlights', 'bloopers'):
                data['collection'] = timing['collection']
        proof = tmp / 'report.json'
        proof.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        os.link(proof, record)
        try:
            os.link(master, out)
        except OSError:
            record.unlink()
            raise
    return data

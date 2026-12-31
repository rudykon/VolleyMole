"""Side Out edition 2. Resolve approved venue assets on the native edit timeline."""
import os
from pathlib import Path
import subprocess

from . import broadcast as kit
from .common import APP, ROOT, digest

NAME = 'side-out'
LEDGER_SHA256 = '32e8cbe43e5988cce527332aecb1510ce85e4db4518d7834f13883ddb76cdf01'
FPS = 30
COLOR_TAGS = ['-color_range', 'tv', '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709']
RGB_TO_VIDEO = 'scale=out_color_matrix=bt709:out_range=tv:flags=accurate_rnd+full_chroma_int'
# Default value, allowed values, and help. Used by the CLI, template validator and web forms.
FIELDS = {
    'venue_intro': ('auto', ('auto', *kit.INTROS), '按实际入选数量使用十佳球、五大囧或通用片头'),
    'venue_transition': ('cycle', ('cycle', *kit.STINGERS), '每个名次前播放 3 秒场馆运镜与动态标题'),
    'venue_score': ('auto', ('auto', *kit.SCORES), '竞技默认《决胜》，趣味默认《踩空半拍》。场馆声关闭配乐'),
    'venue_card_score': ('rotate', kit.CARD_SCORES, '按出场顺序轮换、跟随片头，或固定曲目。趣味榜使用喜剧编曲'),
    'venue_mix': ('match-game', kit.MIX_LEVELS, '自动匹配比赛响度时只衰减，最多降低 6 dB'),
    'venue_replay': ('none', ('none', 'cycle', *kit.STINGERS), '仅在有慢回放时插入 1 秒短转场，默认直接进入回放'),
}


def add_arguments(parser):
    for key, (_, choices, help_text) in FIELDS.items():
        parser.add_argument('--' + key.replace('_', '-'), choices=choices, help='Side Out · ' + help_text)


def settings(config):
    result = {}
    for key, (default, choices, _) in FIELDS.items():
        value = config.get(key, default)
        if value not in choices:
            raise ValueError(f'Side Out 选项无效 {key}')
        result[key] = value
    return result


def config_from(args):
    if getattr(args, 'design_suite', None) != NAME:
        return {}
    return settings({k: v for k, v in vars(args).items() if k in FIELDS and v is not None})


def media_root():
    """The standalone snapshot sets its own source, without changing the work directory."""
    return Path(os.environ.get('VOLLEYMOLE_SIDE_OUT_ROOT', ROOT)).resolve()


def ledger(root=None):
    from .venues import file_at
    root = root or media_root()
    try:
        path = file_at(root, 'SHA256SUMS', directory=kit.DELIVERY)
    except FileNotFoundError as exc:
        raise ValueError(f'缺少 Side Out 4K 素材，请将 Side Out 剪辑包内的 media/{kit.DELIVERY} 复制到 {kit.DELIVERY}，详见 docs/side-out.md') from exc
    if path.stat().st_size > 1024 * 1024 or digest(path) != LEDGER_SHA256:
        raise ValueError('场馆素材版本不匹配，请恢复 Side Out 第二版的原始素材与校验清单')
    return path


def assets():
    from .broadcast_type import FONT
    return [Path(__file__), APP/'broadcast.py', APP/'broadcast_type.py', APP/'broadcast_edit.py',
            FONT, ledger()]


def checked_sources(segments, root=None):
    """Only play allowlisted, fingerprinted media. Resolve before rendering any rallies."""
    root = root or media_root()
    ledger(root)
    names = {seg[key] for seg in segments if 'venue_clip' in seg for key in ('plate', 'sound')}
    return {name: kit.public_file(root, name) for name in sorted(names)}


def _camera(choice, index):
    return kit.STINGERS[index % len(kit.STINGERS)] if choice == 'cycle' else choice


def compose(body, decision, options):
    """Insert venue media before computing offsets. Never trim a rally or a replay."""
    options = settings(options)
    collection = decision.get('collection', 'highlights')
    count = len(decision['selected'])
    comic = collection == 'bloopers'
    series = {('highlights', 10): 'top10', ('bloopers', 5): 'fun5'}.get((collection, count), 'rush')
    intro = options['venue_intro']
    if intro == 'auto':
        intro = series
    elif intro in kit.SERIES and intro != series:
        raise ValueError('指定片头与实际入选数量或榜单不符，请使用自动片头')
    score = options['venue_score']
    if score == 'auto':
        score = 'pulse' if comic else 'decider'
    bed = kit.audio_bed('fun5' if comic and intro == 'rush' else intro, score)
    frames = kit.INTROS[intro]
    output = [dict(kind='intro', collection=collection, output_frames=frames, duration_sec=frames/FPS,
                   venue_clip=intro, plate=f'portrait/{intro}.mp4', score=score,
                   sound=kit.score_prefix(score) + f'audio/mix/{bed}.wav')]
    position, tune = -1, score
    for segment in body:
        kind = segment['kind']
        if kind == 'transition':
            position += 1
            clip = _camera(options['venue_transition'], position)
            tune = ('court' if score == 'court' else
                    kit.score_for_card(score, options['venue_card_score'], position))
            sound = kit.card_audio('fun5' if comic else intro, tune, 'follow', position, clip)
            segment = dict(segment, venue_clip=clip, plate=f'cards/portrait/{clip}.mp4',
                           score=tune, sound=sound, illustration=clip+'.mp4', title_hold_sec=2.)
        elif kind == 'replay' and options['venue_replay'] != 'none':
            clip = _camera(options['venue_replay'], position+1)
            if comic and tune in kit.MUSIC:
                cue = f'audio/extended/fun5-{clip}-1s.wav'
            else:
                cue = f'audio/mix/{clip}.wav'
            output.append(dict(kind='stinger', collection=collection, output_frames=FPS,
                               duration_sec=1., for_rank=segment['rank'], venue_clip=clip,
                               plate=f'portrait/{clip}.mp4', score=tune, sound=kit.score_prefix(tune)+cue))
        output.append(segment)
    return output


def card_title(text):
    """Balance long titles across lines without breaking attached marks or losing words."""
    if len(text) <= 14 or '\n' in text:
        return text
    from PIL import ImageFont
    from .broadcast_type import FONT
    from .font_support import text_units
    from math import ceil
    units = text_units(text)
    font = ImageFont.truetype(str(FONT), 40)
    widths = [font.getlength(unit) for unit in units]
    count = min(3, len(units), ceil(sum(widths)/560))
    lines = []
    while count > 1:
        target = sum(widths)/count
        width, candidates = 0., []
        for i in range(1, len(units)-count+2):
            width += widths[i-1]
            score = abs(width-target)
            if units[i-1] in ('，','。','！','？',',',' '):
                score -= 65
            if units[i] in ('，','。','！','？',',','.',')','）','、','·'):
                score += 75
            if units[i-1].isascii() and units[i-1].isalnum() and units[i].isascii() and units[i].isalnum():
                score += 100
            candidates.append((score,i))
        cut = min(candidates)[1]
        lines.append(''.join(units[:cut]).strip())
        units, widths = units[cut:], widths[cut:]
        count -= 1
    return '\n'.join([*lines, ''.join(units).strip()])


def title_motion(segment, width, height):
    from .broadcast_type import Ranking
    return Ranking(width, height, {'clip': segment['venue_clip'],
                                   'label': segment['rank_label'], 'title': card_title(segment['display_title'])})


def validate_plan(report, decision):
    """Rebuild the sequence from the decision and the independently checked replay plan."""
    from .presentation import edit_title
    from .broadcast_edit import _trim_db
    options = report.get('venue')
    if (not isinstance(options, dict) or settings(options) != options or
            report.get('venue_ledger_sha256') != LEDGER_SHA256):
        raise ValueError('场馆素材版本或套装设置不完整')
    levels = report.get('venue_mix', {})
    if levels.get('mode') != options['venue_mix']:
        raise ValueError('场馆配乐音量模式与配置不符')
    body = []
    planned = {s['rank'] for s in report['segments'] if s['kind']=='rally' and s.get('replay_expected', True)}
    for item in reversed(decision['selected']):
        rank = item['rank']
        title = edit_title(item, decision.get('collection'), report['title_template'], NAME)
        body.append(dict(kind='transition', next_rank=rank, original_title=item['title'],
                         display_title=title, output_frames=90))
        body.append(dict(kind='rally', rank=rank))
        if rank in planned:
            body.append(dict(kind='replay', rank=rank))
    expected = compose(body, decision, options)
    if (len(expected) != len(report['segments']) or
            report.get('intro_duration_sec') != expected[0]['duration_sec']):
        raise ValueError('场馆片头或转场数量不符')
    for plan, actual in zip(expected, report['segments']):
        if 'venue_clip' in plan:
            cue = levels.get('cues_lufs', {}).get(plan['sound'])
            plan['gain_db'] = _trim_db(levels['mode'], levels.get('rallies_lufs'), cue, plan['kind']=='intro')
        if any(actual.get(k) != v for k, v in plan.items()):
            raise ValueError('场馆转场、榜单、标题或配乐与剪辑方案不符')


def title_frame(frame):
    """Retain the sweep, with a full 60-frame settled title at frames 16 through 75."""
    if frame <= 15:
        return round(1 + (frame-1)*26/14)
    if frame <= 75:
        return min(73, max(28, frame))
    return round(74 + (frame-76)*16/14)


def _loudness(paths):
    from .broadcast_edit import _integrated_lufs, _process, FFMPEG

    def stereo():
        for path in paths:
            cmd = [*FFMPEG, '-i', str(path), '-vn', '-ac', '2', '-ar', '48000', '-f', 'f32le', 'pipe:1']
            with _process(cmd) as stream:
                while block := stream.read(256 * 1024):
                    yield block

    return _integrated_lufs(stereo())


def mix(segments, clips, sources, mode):
    """Use the full-speed match sound as reference, with no gain on live footage."""
    from .broadcast_edit import _trim_db
    game = _loudness(c['path'] for c in clips) if mode == 'match-game' else None
    levels = {}
    for seg in segments:
        if 'venue_clip' not in seg:
            continue
        cue = seg['sound']
        if game is not None and cue not in levels:
            levels[cue] = _loudness([sources[cue]])
        seg['gain_db'] = _trim_db(mode, game, levels.get(cue), seg['kind'] == 'intro')
    return {'mode': mode, 'rallies_lufs': game, 'cues_lufs': levels}


def encode(segment, path, sources, quality):
    """Keep original 4K intro/stinger packets; composite the animated ranks at output size."""
    from .broadcast_edit import _process, FFMPEG
    w, h = quality.width, quality.height
    motion = title_motion(segment, w, h) if segment['kind'] == 'transition' else None
    cmd = [*FFMPEG, '-y', '-i', str(sources[segment['plate']]), '-i', str(sources[segment['sound']])]
    scale = f'scale={w}:{h}:flags=lanczos,setsar=1,format=yuv420p'
    if motion:
        graph = (f'[0:v]{scale}[plate];[2:v]format=rgba,'
                 'scale=out_color_matrix=bt709:out_range=tv,format=yuva420p[type];'
                 '[plate][type]overlay=x=0:y=(H-h)/2:shortest=1:format=yuv420[v]')
        cmd += ['-f', 'rawvideo', '-pixel_format', 'rgba', '-s', f'{w}x{motion.height}',
                '-r', str(FPS), '-i', 'pipe:0', '-filter_complex_threads', '2', '-filter_complex', graph,
                '-map', '[v]']
    else:
        cmd += ['-map', '0:v:0']
    if not motion and w == 2160:
        cmd += ['-c:v', 'copy']
    else:
        if not motion:
            cmd += ['-vf', scale]
        cmd += ['-c:v', 'libx264', '-threads', '4', '-preset', 'fast', '-crf', str(min(quality.crf,17)),
                *COLOR_TAGS]
    duration = segment['duration_sec']
    audio = f"volume={segment['gain_db']}dB,afade=t=in:d=0.003,afade=t=out:st={duration-.003}:d=0.003"
    temp = path.with_suffix('.tmp.mp4')
    cmd += ['-map', '1:a:0', '-af', audio, '-c:a', 'aac', '-ar', '48000', '-ac', '2',
            '-b:a', '256k', '-movflags', '+faststart', str(temp)]
    if motion:
        with _process(cmd, writing=True) as target:
            for frame in range(1, segment['output_frames'] + 1):
                target.write(motion.frame(title_frame(frame)).tobytes())
    else:
        subprocess.run(cmd, check=True)
    temp.replace(path)

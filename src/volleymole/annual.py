"""Portable annual film projects. All cut times refer to the original media."""
import argparse
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile

from .common import digest, read_json, save_json

FPS = 30
CHAPTERS = {
    'opening': '不落', 'serve': '先来一球', 'spike': '借我一点风',
    'block': '此路不通', 'save': '地板有点烫', 'blooper': '刚才不算',
    'rally': '谁也不让', 'celebrate': '这一分，归我们', 'outro': '还打吗？',
}
VIDEO = {'.mp4', '.mov', '.m4v', '.mkv', '.webm', '.avi', '.mts', '.m2ts'}
AUDIO = {'.m4a', '.mp3', '.wav', '.flac', '.ogg', '.aac'}
LOCAL = ['-protocol_whitelist', 'file', '-format_whitelist',
         'mov,matroska,webm,avi,mpegts,wav,mp3,flac,ogg,aac']
QUALITIES = {'720p': 720, '1080p': 1080, '2160p': 2160}
# A half-second hold, or twelve frames backwards followed by twelve forwards.
EXTRA = {'none': 0, 'freeze': 15, 'pingpong': 24}


def fields(obj, allowed, label):
    if not isinstance(obj, dict) or obj.keys() - set(allowed):
        raise ValueError(f'{label} 需要 JSON 对象，仅接受 {", ".join(allowed)}')


def line(value, label, limit=18):
    if (not isinstance(value, str) or not value.strip() or len(value) > limit
            or not value.isprintable()):
        raise ValueError(f'{label} 需要 1 到 {limit} 个可打印字符')
    return value.strip()


def number(value, label):
    if type(value) not in (int, float) or not 0 <= value <= 1e9:
        raise ValueError(f'{label} 需要非负有限数值')
    return float(value)


def media(root, name, suffixes):
    if not isinstance(name, str) or not name.isprintable() or not name:
        raise ValueError('请填写本地素材路径')
    relative = Path(name)
    path = (root / relative).resolve()
    if (relative.is_absolute() or '..' in relative.parts or not path.is_relative_to(root)
            or path.suffix.lower() not in suffixes or not path.is_file()):
        raise ValueError(f'素材必须是工程目录内支持的本地文件：{name}')
    if 'VOLLEYMOLE_WORKSPACE' in os.environ:
        from .web.server import Workspace
        Workspace.checked_path(Path(os.environ['VOLLEYMOLE_WORKSPACE']).resolve(), str(path))
    return path


def probe(path):
    try:
        result = subprocess.run(['ffprobe', '-v', 'error', *LOCAL, '-show_streams',
                                 '-show_format', '-of', 'json', str(path)],
                                capture_output=True, text=True, timeout=60)
    except subprocess.TimeoutExpired:
        raise ValueError(f'读取超时：{path.name}') from None
    if result.returncode:
        raise ValueError(f'无法读取音视频 {path.name}：{result.stderr.strip()}')
    data = json.loads(result.stdout)
    tracks = data.get('streams', [])
    video = next((s for s in tracks if s['codec_type'] == 'video'
                  and not s.get('disposition', {}).get('attached_pic')), {})
    audio = next((s for s in tracks if s['codec_type'] == 'audio'), {})
    try:
        seconds = float((video or audio).get('duration') or data['format']['duration'])
    except (ValueError, TypeError, KeyError):
        raise ValueError(f'无法确定时长：{path.name}') from None
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError(f'无效时长：{path.name}')
    return video, audio, seconds


def initialise(folder):
    folder = folder.resolve()
    story = folder / 'story.json'
    clips = []
    for path in sorted(folder.rglob('*')):
        if path.suffix.lower() not in VIDEO or not path.is_file():
            continue
        name = path.relative_to(folder).as_posix()
        match = re.match(r'^0([1-9])(?=\D|$)', name)
        chapter = list(CHAPTERS)[int(match[1]) - 1] if match else 'rally'
        video, _, duration = probe(media(folder, name, VIDEO))
        if not video:
            raise ValueError(f'没有视频轨道：{name}')
        clip = dict(chapter=chapter, source=name, start=0, end=duration)
        if chapter == 'serve':
            clip.update(server='', successful=False)
        if chapter == 'spike':
            clip.update(complete_attack=False)
        clips.append(clip)
    if not clips:
        raise ValueError('目录中没有可用的预选片段')
    with story.open('x', encoding='utf-8') as output:
        json.dump(dict(version=1, titles=CHAPTERS, answer='打！', clips=clips),
                  output, ensure_ascii=False, indent=2)
        output.write('\n')
    print(f'{story} · {len(clips)} 个片段，请复核时间、发球和进攻标记')


def import_picks(directory, stage):
    """Re-cut selected ranges from verified originals, never the portrait export."""
    from .annual_render import run
    from .schemas import validate_decision
    from .sources import source_for

    root = directory.resolve()
    manifest = read_json(media(root, 'match_manifest.json', {'.json'}))
    decision = read_json(media(root, 'edit_decision.json', {'.json'}))
    if not isinstance(decision, dict) or not isinstance(manifest, dict):
        raise ValueError('需要有效的比赛清单和剪辑单')
    selected = decision.get('selected')
    if not isinstance(selected, list) or not selected:
        raise ValueError('剪辑单中没有入选片段')
    validate_decision(decision, manifest, root, len(selected))
    chapter = 'blooper' if decision.get('collection') == 'bloopers' else 'rally'
    hashes, clips, origins = {}, [], []
    for i, item in enumerate(selected, 1):
        source = source_for(manifest, item['rally_id'])
        path = Path(source['path']).resolve()
        path = media(path.parent, path.name, VIDEO)
        if path not in hashes:
            hashes[path] = digest(path)
        if source['identity']['sha256'] != hashes[path]:
            raise ValueError('原片已变化，请重新选球')
        start, end = item['clip_start_sec'], item['clip_end_sec']
        name = f'pick-{i:03}.mp4'
        print(f'[{i}/{len(selected)}] {name}', flush=True)
        run(['-threads', '2', '-ss', str(start), *LOCAL, '-i', str(path), '-t', str(end-start),
             '-map','0:V:0','-map','0:a:0?', '-map_metadata','-1','-map_chapters','-1',
             '-c:v','libx264','-threads','4','-preset','veryfast','-crf','16','-pix_fmt','yuv420p',
             '-c:a','aac','-ar','48000','-b:a','256k', str(stage/name)])
        clips.append(dict(chapter=chapter, source=name))
        origins.append(dict(source=name, rally_id=item['rally_id'], sha256=hashes[path], start=start, end=end))
    save_json(stage/'origins.json', origins)
    save_json(stage/'story.json', dict(version=1, titles=CHAPTERS, answer='打！', clips=clips))
    plan(stage/'story.json')


def plan(story):
    """Validate before encoding. Preserve the author's order within each chapter."""
    root = story.resolve().parent
    doc = read_json(story)
    fields(doc, ('version', 'titles', 'answer', 'music', 'clips'), '工程')
    if type(doc.get('version')) is not int or doc['version'] != 1:
        raise ValueError('年度工程需要 version 为 1')
    titles = doc.get('titles', {})
    fields(titles, CHAPTERS, 'titles')
    titles = {k: line(titles.get(k, v), k) for k, v in CHAPTERS.items()}
    result = dict(version=1, fps=FPS, title=titles['opening'], titles=titles,
                  answer=line(doc.get('answer', '打！'), 'answer'), clips=[])
    if 'music' in doc:
        if not probe(media(root, doc['music'], AUDIO))[1]:
            raise ValueError('music 需要音频轨道')
        result['music'] = doc['music']
    if not isinstance(doc.get('clips'), list) or not doc['clips']:
        raise ValueError('clips 至少需要一个片段')
    cache, last_server = {}, None
    for index, row in enumerate(doc['clips'], 1):
        label = f'clips[{index}]'
        fields(row, ('chapter', 'source', 'start', 'end', 'server', 'successful',
                     'complete_attack', 'effect', 'peak', 'caption'), label)
        chapter = line(row.get('chapter'), label)
        if chapter not in CHAPTERS:
            raise ValueError(f'{label} 未知章节 {chapter}')
        if chapter == 'serve':
            server = line(row.get('server'), label + ' server', 48)
            if row.get('successful') is not True or server == last_server:
                raise ValueError(f'{label} 仅选成功发球，连续两球须更换发球人')
            last_server = server
        if chapter == 'spike' and row.get('complete_attack') is not True:
            raise ValueError(f'{label} 请确认包括完整进攻并设置 complete_attack')
        path = media(root, row.get('source'), VIDEO)
        if path not in cache:
            cache[path] = probe(path)
        video, audio, duration = cache[path]
        start = number(row.get('start', 0), label + ' start')
        end = number(row.get('end', duration), label + ' end')
        frames = round((end - start) * FPS)
        if not video or frames < 15 or end > duration + .001:
            raise ValueError(f'{label} 需要至少 0.5 秒有效画面，源时长 {duration:.3f} 秒')
        effect = line(row.get('effect', 'none'), label + ' effect')
        if effect not in EXTRA or (effect == 'none' and 'peak' in row):
            raise ValueError(f'{label} 仅 freeze 和 pingpong 可使用 peak')
        item = dict(chapter=chapter, source=row['source'], start=start, end=end,
                    frames=frames + EXTRA[effect], effect=effect, audio=bool(audio))
        if 'caption' in row:
            item['caption'] = line(row['caption'], label + ' caption', 28)
        if effect != 'none':
            peak = round((number(row.get('peak'), label + ' peak') - start) * FPS)
            if not (12 if effect == 'pingpong' else 0) <= peak < frames - 1:
                raise ValueError(f'{label} peak 需在片段内并保留尾帧，往返前需留 0.4 秒')
            item['peak_frame'] = peak
        result['clips'].append(item)
    result['clips'].sort(key=lambda c: list(CHAPTERS).index(c['chapter']))
    cursor, previous = 0, None
    for clip in result['clips']:
        clip['first'] = clip['chapter'] != previous
        previous = clip['chapter']
        clip['offset'] = cursor
        if previous == 'outro' and clip['first']:
            result['outro_frame'] = cursor
        cursor += clip['frames']
    result['frames'] = cursor
    return result


@contextmanager
def destination(path):
    """Only expose a complete export. Reserve a new directory for each run."""
    path.mkdir(parents=True, exist_ok=False)
    try:
        with tempfile.TemporaryDirectory(dir=path, prefix='building-') as temp:
            stage = Path(temp)
            yield stage
            for item in stage.iterdir():
                item.rename(path / item.name)
    except BaseException:
        if not any(path.iterdir()):
            path.rmdir()
        raise


def argument_parser():
    parser = argparse.ArgumentParser(prog='volleymole annual', description='年度横屏混剪 · 不落')
    subs = parser.add_subparsers(dest='action', required=True)
    commands = {
        'demo': '生成可编辑的球场示例并导出成片',
        'init': '扫描预选片段并创建 story.json',
        'picks': '从已有选球任务的原片截取入选回合',
        'check': '检查素材和工程字段，列出时间线',
        'render': '生成横屏影片、时间线和复核图',
        'card': '生成封面人物对应图',
    }
    for action, help_text in commands.items():
        sub = subs.add_parser(action, help=help_text)
        if action == 'picks':
            sub.add_argument('--from-run', type=Path, required=True, help='包含比赛清单和剪辑单的任务目录')
        if action == 'init':
            sub.add_argument('--input-dir', type=Path, required=True, help='预选素材目录，在其中创建 story.json')
        if action in ('render', 'check'):
            sub.add_argument('--story', type=Path, required=True, help='工程文件 story.json')
        if action == 'card':
            sub.add_argument('--roster', type=Path, required=True, help='人物与封面裁剪框 JSON')
        if action in ('demo', 'render', 'card', 'picks'):
            sub.add_argument('--output', type=Path, required=True, help='新建输出目录')
        if action in ('demo', 'render'):
            sub.add_argument('--quality', choices=QUALITIES, default='720p' if action == 'demo' else '1080p')
    return parser


def main(argv=None):
    args = argument_parser().parse_args(argv)
    if args.action == 'init':
        return initialise(args.input_dir)
    if args.action == 'check':
        print(json.dumps(plan(args.story), ensure_ascii=False, indent=2))
        return
    from .annual_art import make_demo, make_card
    from .annual_render import render
    with destination(args.output) as stage:
        if args.action == 'picks':
            import_picks(args.from_run, stage)
        elif args.action == 'card':
            make_card(args.roster, stage / 'cast.png')
        else:
            story = make_demo(stage) if args.action == 'demo' else args.story
            timeline = plan(story)
            render(story.resolve().parent, timeline, stage, QUALITIES[args.quality])
            save_json(stage / 'timeline.json', timeline)
    print(args.output / {'card':'cast.png', 'picks':'story.json'}.get(args.action, 'film.mp4'))

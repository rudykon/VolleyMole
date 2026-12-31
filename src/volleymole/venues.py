"""Local venue production. Only selected views and finished film packages reach the web UI."""
import argparse
import json
from pathlib import Path
import re
import subprocess
from urllib.parse import quote

from .web import films

PRODUCTION = Path('volleyball-hall')
TITLE = '馆内余温'
DELIVERY = Path('outputs/venues/after-practice')
HISTORY = Path('runs/venues/after-practice')
MOVIES = ((TITLE, 60, 'N0173'), ('过廊入场', 22, 'D0211'))
VIEWS = {'walk': '自由漫游.html', 'panorama': '全景勘景.html'}
DOCUMENTS = {
    'Blender 工程': '馆内余温.blend', '制作与迭代记录': '制作与迭代记录.pdf',
    '机位导览': '机位导览.html', '原片对照': '原片对照.html',
    '重建源文件': '源文件.zip', '使用说明': '使用说明.md',
}
# The same camera and frame in both lighting rigs. Keep raw comparisons out of this list.
PAIRS = {'0173': '发球区', '0476': '六周年横幅', '0769': '水壶与凝露', '1272': '两套界线'}
PREVIEWS = {prefix + frame for frame in PAIRS for prefix in 'NS'} | {movie[2] for movie in MOVIES}
PUBLIC = set(VIEWS.values()) | {f'剧照/预览/{key}.jpg' for key in PREVIEWS}
URL = '/venue/after-practice/'


def file_at(root, name, *, directory=DELIVERY):
    path = root / directory / name
    if not path.is_relative_to(root / directory) or path.resolve() != path or not path.is_file() or not path.stat().st_size:
        raise FileNotFoundError(f'缺少场馆文件或路径无效 {name}')
    return path


def ledger(root, *, directory=DELIVERY):
    path = file_at(root, 'SHA256SUMS', directory=directory)
    if path.stat().st_size > 1024 * 1024:
        raise ValueError('场馆清单过大')
    checks = {}
    for line in path.read_text(encoding='utf-8').splitlines():
        digest, _, name = line.partition('  ')
        if (not re.fullmatch('[a-f0-9]{64}', digest) or not name or name in checks
                or name == 'SHA256SUMS' or Path(name).is_absolute()
                or any(part in {'', '.', '..'} for part in name.split('/')) or '\\' in name):
            raise ValueError('场馆清单含有错误或重复的条目')
        checks[name] = digest
    return checks


def checked_file(root, name, checks, *, directory=DELIVERY):
    path = file_at(root, name, directory=directory)
    stat = path.stat()
    stamp = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
    if films.cached_hash(str(path), stamp) != checks.get(name):
        raise ValueError(f'场馆文件校验失败 {name}')
    return path


def public_file(root, name):
    if name not in PUBLIC:
        raise FileNotFoundError()
    return checked_file(root, name, ledger(root))


def verify(root):
    checks = ledger(root)
    required = PUBLIC | set(DOCUMENTS.values())
    for title, _, _ in MOVIES:
        required.update((f'{title}_4K.mp4', f'母版/{title}_ProRes422HQ.mov', f'声音/{title}_48kHz_24bit.wav'))
    if required - checks.keys():
        raise ValueError('场馆清单缺少 ' + ', '.join(sorted(required - checks.keys())))
    base = root / DELIVERY
    for path in base.rglob('*'):
        if path.is_symlink() or (not path.is_dir() and path != base / 'SHA256SUMS'
                                 and path.relative_to(base).as_posix() not in checks):
            raise ValueError(f'交付目录含未登记文件或链接 {path.relative_to(base)}')
    for name in checks:
        checked_file(root, name, checks)
    return checks


def catalog(workspace):
    """Do not load full-resolution files, backstage reports, or keys to build this index."""
    root = workspace.root
    if not (root / DELIVERY / 'SHA256SUMS').exists():
        return None
    checks = ledger(root)

    def available(name):
        try:
            return name in checks and bool(file_at(root, name))
        except FileNotFoundError:
            return False

    def preview(key):
        name = f'剧照/预览/{key}.jpg'
        return URL + quote(name) if available(name) else None

    movies = []
    for title, duration, key in MOVIES:
        film_id = checks.get(f'{title}_4K.mp4', '')[:24]
        try:
            film = films.detail(workspace, film_id)
        except (ValueError, OSError):
            film = None
        movies.append({'title': title, 'duration': duration, 'poster': preview(key),
                       'path': str(films.SHELF / film_id / 'video.mp4') if film else None})

    return {
        'title': TITLE, 'directory': str(DELIVERY), 'movies': movies,
        'views': {key: URL + quote(name) for key, name in VIEWS.items() if available(name)},
        'pairs': [{'label': label, 'night': night, 'day': day} for frame, label in PAIRS.items()
                  if (night := preview('N' + frame)) and (day := preview('S' + frame))],
        'documents': [{'label': key, 'file': name} for key, name in DOCUMENTS.items() if available(name)],
    }


def publish(workspace):
    """Verify the whole release and decode both films before collecting either one."""
    root = workspace.root
    checks = verify(root)
    ready = []
    for title, seconds, _ in MOVIES:
        name = f'{title}_4K.mp4'
        source = file_at(root, name)
        try:
            info = films.probe(source)
            if ((info['width'], info['height']) != (3840, 2160)
                    or abs(info['duration'] - seconds) > .05 or info['audio_codec'] != 'aac'):
                raise ValueError(f'{name} 的分辨率、时长或音轨与定稿不符')
            subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-xerror', '-threads', '4',
                            '-i', str(source), '-map', '0:v:0', '-map', '0:a:0', '-f', 'null', '-'],
                           capture_output=True, check=True, timeout=600)
        except subprocess.SubprocessError as exc:
            raise ValueError(f'{name} 无法完整读取或解码') from exc
        ready.append((source, title, checks[name]))
    return {title: films.publish_file(workspace, source, title=title, inherited={'collection': 'venue'},
                                      verified_sha256=digest) for source, title, digest in ready}


def main():
    parser = argparse.ArgumentParser(description='场馆项目 · 列出交付、核查清单或收录两部 4K 成片')
    parser.add_argument('action', choices=('list', 'verify', 'publish'))
    parser.add_argument('--workspace', type=Path, default=Path.cwd())
    args = parser.parse_args()
    from .web.server import Workspace
    workspace = Workspace.__new__(Workspace)  # A CLI inspection must not restart the job queue.
    workspace.root = args.workspace.expanduser().resolve()
    try:
        if args.action == 'verify':
            result = {'verified_files': len(verify(workspace.root))}
        elif args.action == 'publish':
            result = {'film_ids': publish(workspace)}
        else:
            result = catalog(workspace)
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

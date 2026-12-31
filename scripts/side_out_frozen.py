"""Local entry point for an archived Side Out template. No credentials or footage."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

ROOT = Path(__file__).resolve().parent


def verify():
    manifest = json.loads((ROOT/'manifest.json').read_text(encoding='utf-8'))
    for name, info in manifest['files'].items():
        relative = Path(name)
        path = ROOT/relative
        if relative.is_absolute() or '..' in relative.parts or path.resolve() != path or not path.is_file():
            raise ValueError(f'缺少文件或路径无效 {name}')
        with path.open('rb') as stream:
            checksum = hashlib.file_digest(stream, 'sha256').hexdigest()
        if path.stat().st_size != info['bytes'] or checksum != info['sha256']:
            raise ValueError(f'文件内容已改变 {name}')
    return manifest


def activate():
    src = ROOT/'src'
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(src))
    os.environ.update(PYTHONDONTWRITEBYTECODE='1', PYTHONPATH=str(src),
                      VOLLEYMOLE_SIDE_OUT_ROOT=str(ROOT/'media'),
                      VOLLEYMOLE_ASSETS=str(src/'volleymole/assets'))


def demo(template, output, quality='720p'):
    """A 20 second sample made solely from the template, with sample editorial titles."""
    from volleymole import side_out
    from volleymole.illustrated import rank_label
    from volleymole.media_worker import concatenate_segments
    from volleymole.quality import get_quality
    from volleymole.templates import read_template
    if output.suffix.lower() != '.mp4' or os.path.lexists(output):
        raise ValueError('请为预览指定新的 MP4 文件名')
    settings = read_template(template)['options']
    seq = []
    for collection, count, start, titles in (
            ('highlights', 10, 0, ('底线起跳', '三人接力')),
            ('bloopers', 5, 2, ('这球你来？', '球呢？'))):
        cards = [dict(kind='transition', duration_sec=3., output_frames=90,
                      rank_label=rank_label(count-i, count, 'arena-zh', collection),
                      display_title=titles[(i-start)%2]) for i in range(start+2)]
        plan = side_out.compose(cards, {'collection':collection, 'selected':[None]*count}, settings)
        seq.extend([plan[0], *plan[-2:]])
    sources = side_out.checked_sources(seq)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as td:
        for i, seg in enumerate(seq):
            path = Path(td)/f'{i}.mp4'
            seg['gain_db'] = 0.
            side_out.encode(seg, path, sources, get_quality(quality))
            seg['path'] = str(path)
        master = Path(td)/'demo.mp4'
        concatenate_segments(seq, master, quality)
        with master.open('rb') as source, output.open('xb') as dest:
            shutil.copyfileobj(source, dest)
    print(output)


def main():
    args = sys.argv[1:]
    if not args or args in (['--help'], ['-h']):
        print('Side Out · 场馆 4K\n'
              '  --verify                  核对包内文件\n'
              '  demo OUT.mp4 [--quality 2160p]   用示例标题生成双榜预览\n'
              '  run / match               使用定稿版模板剪辑，参数与项目相同\n'
              '  assemble                  给已有横竖屏成片加片头，支持替换旧版排名卡')
        return
    manifest = verify()
    if args == ['--verify']:
        print(manifest['version'], len(manifest['files']), '个文件校验通过')
        return
    activate()
    template = ROOT/'template.json'
    if args[0] == 'demo':
        parser = argparse.ArgumentParser(description='预览两款栏目片头和四款动态排名转场')
        parser.add_argument('output', type=Path)
        parser.add_argument('--quality', choices=('720p','1080p','1440p','2160p'), default='720p')
        opts = parser.parse_args(args[1:])
        target = opts.output.expanduser().resolve()
        if target.is_relative_to(ROOT):
            raise ValueError('请将预览保存在定稿包外')
        demo(template, target, opts.quality)
    elif args[0] == 'assemble':
        from volleymole import broadcast
        broadcast.main(['--workspace',str(ROOT/'media'),*args])
    elif args[0] in ('run','match'):
        from volleymole.cli import main as cli
        font = ROOT/'src/volleymole/assets/fonts/NotoSansCJKsc-Bold.otf'
        sys.argv = ['volleymole',args[0],'--template',str(template),'--font',str(font),*args[1:]]
        cli()
    else:
        raise ValueError('可选 --verify、demo、run、match 或 assemble')


if __name__ == '__main__':
    try:
        main()
    except (ValueError, OSError, ImportError) as exc:
        print(f'Side Out 定稿包出错，{exc}',file=sys.stderr)
        raise SystemExit(1)

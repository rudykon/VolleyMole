"""Build the local, relocatable Side Out snapshot from the pinned second edition."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
VERSION = 'side-out-v2.1.0'
sys.path.insert(0, str(ROOT/'src'))


def fingerprint(path):
    with path.open('rb') as stream:
        return {'bytes':path.stat().st_size, 'sha256':hashlib.file_digest(stream, 'sha256').hexdigest()}


def media_names(kit):
    """One copy of each clean camera plate. Sound variants come from 48 kHz WAV."""
    files = {f'{aspect}/{key}.mp4' for aspect in kit.ASPECTS for key in (*kit.INTROS, *kit.STINGERS)}
    files |= {f'cards/{aspect}/{key}.mp4' for aspect in kit.ASPECTS for key in kit.STINGERS}
    for score in kit.SCORES:
        prefix = kit.score_prefix(score)
        files.update(prefix+f'audio/mix/{clip}.wav' for clip in kit.CLIPS)
        files.update(prefix+f'audio/extended/{clip}-3s.wav' for clip in kit.STINGERS)
        if score in kit.MUSIC:
            files.add(prefix+'audio/mix/fun5.wav')
            files.update(prefix+f'audio/extended/fun5-{clip}-{n}s.wav' for clip in kit.STINGERS for n in (1,3))
    return sorted(files)


def copy(source, target):
    if source.resolve() != source or not source.is_file():
        raise ValueError(f'拒绝缺失或重定向的文件 {source}')
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)


def populate(stage):
    from volleymole import side_out, broadcast
    from volleymole.templates import read_template
    from volleymole.assets import asset_root
    from volleymole.studio_graphics import regular_font
    from side_out_frozen import demo
    source = ROOT/'src/volleymole'
    template = ROOT/'templates/builtin/side-out.json'
    if read_template(template)['options']['design_suite'] != 'side-out':
        raise ValueError('模板内容不匹配')
    copy(template, stage/'template.json')
    copy(ROOT/'scripts/side_out_frozen.py', stage/'side_out.py')
    copy(ROOT/'docs/side-out.md', stage/'使用说明.md')
    for name in ('LICENSE','THIRD_PARTY.md','pyproject.toml','uv.lock'):
        copy(ROOT/name, stage/name)
    # Application code and its static configuration only. No jobs, model
    # weights, match data, machine settings, non-template artwork or local keys.
    for pattern in ('*.py','*.json','web/*.py','prompts/*.md','licenses/*.txt','licenses/*.json'):
        for path in sorted(source.glob(pattern)):
            copy(path, stage/path.relative_to(ROOT))
    for folder in ('fonts','branding'):
        for path in sorted((asset_root()/folder).iterdir()):
            if path.suffix.lower() in {'.ttf','.ttc','.otf','.png','.svg','.txt','.json'}:
                copy(path, stage/'src/volleymole/assets'/folder/path.name)
    # The rank tabs may resolve the regular Noto faces from the host. Carry
    # those exact faces too, alongside the Noto license notices above.
    for lang in ('zh','en'):
        face = regular_font(lang)
        target = stage/'src/volleymole/assets/fonts'/face.name
        if not target.exists():
            copy(face, target)
    base = stage/'media'/broadcast.DELIVERY
    media = media_names(broadcast)
    original = side_out.media_root()
    copy(side_out.ledger(original), base/'SHA256SUMS')
    for name in media:
        copy(broadcast.public_file(original, name), base/name)
    demo(template, stage/'preview.mp4')
    manifest = {
        'version':VERSION, 'edition_sha256':side_out.LEDGER_SHA256,
        'media':{'cameras':sum(s.endswith('.mp4') for s in media),'mixes':sum(s.endswith('.wav') for s in media)},
        'preview':{'width':720,'height':1280,'fps':30,'frames':600,'audio_hz':48000},
        'python':sys.version.split()[0],
        'dependencies':{p:importlib.metadata.version(p) for p in ('Pillow','fonttools','numpy','opencv-python-headless','scipy')},
        'files':{p.relative_to(stage).as_posix():fingerprint(p) for p in sorted(stage.rglob('*')) if p.is_file()},
    }
    (stage/'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+'\n',encoding='utf-8')
    return manifest


def build(output):
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    dest = output/VERSION
    archive = output/(VERSION+'.zip')
    checksum = output/(VERSION+'.sha256')
    for path in (dest, archive, checksum):
        if path.exists() or path.is_symlink():
            raise FileExistsError(f'请指定新的输出位置，已存在 {path}')
    with tempfile.TemporaryDirectory(dir=output,prefix='.side-out-') as tmpdir:
        tmp = Path(tmpdir)
        stage = tmp/VERSION
        manifest = populate(stage)
        packed = tmp/archive.name
        with zipfile.ZipFile(packed, 'x', compresslevel=5) as bundle:
            for path in sorted(stage.rglob('*')):
                if path.is_file():
                    info = zipfile.ZipInfo(path.relative_to(tmp).as_posix(), (2026,12,17,0,0,0))
                    info.external_attr = 0o100644 << 16
                    info.compress_type = zipfile.ZIP_STORED if path.suffix=='.mp4' else zipfile.ZIP_DEFLATED
                    with path.open('rb') as source,bundle.open(info,'w') as destfile:
                        shutil.copyfileobj(source,destfile,4*1024*1024)
        extracted = tmp/'extracted'
        with zipfile.ZipFile(packed) as bundle:
            bundle.extractall(extracted)
        runner = extracted/VERSION/'side_out.py'
        subprocess.run([sys.executable,'-I',str(runner),'--verify'], cwd=extracted,check=True)
        check = tmp/'test.mp4'
        subprocess.run([sys.executable,'-I',str(runner),'demo',str(check)], cwd=extracted,check=True)
        for path in (stage/'preview.mp4', check):
            streams = json.loads(subprocess.check_output(['ffprobe','-v','error','-show_streams',
                                                          '-of','json',str(path)]))['streams']
            video,audio = streams
            if ((video['width'],video['height'],video['r_frame_rate'],int(video['nb_frames']))!=(720,1280,'30/1',600)
                    or audio['sample_rate']!='48000' or abs(float(audio['duration'])-20)>.002):
                raise ValueError('离线样片的时长、画幅或采样率不匹配')
        if fingerprint(check)!=fingerprint(stage/'preview.mp4'):
            raise ValueError('离线复现与源样片不一致')
        digest = fingerprint(packed)
        stage.rename(dest)
        packed.rename(archive)
        with checksum.open('x') as f:
            f.write(f"{digest['sha256']}  {archive.name}\n")
    print(json.dumps({'archive':str(archive),**digest,**manifest['media'],'files':len(manifest['files']),
                      'reproduced_demo':'byte-identical'},ensure_ascii=False))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'templates/bundles')
    build(parser.parse_args().output)

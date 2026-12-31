"""Fixed camera idents and stingers for the optional local VolleyMole venue package."""
import argparse
import json
from pathlib import Path

from . import venues

DELIVERY = Path('outputs/venues/broadcast')
URL = '/venue/broadcast/'
ASPECTS = ('portrait', 'landscape')
INTROS = {'rush': 120, 'flight': 240, 'top10': 120, 'fun5': 120}
SERIES = {'top10': 'rush', 'fun5': 'rush'}
STINGERS = ('spin', 'tape', 'line', 'dive')
CLIPS = ('rush', 'flight', *STINGERS)
SCORES = ('pulse', 'pocket', 'decider', 'surge', 'court')
DEFAULT_SCORE = SCORES[0]
MUSIC = SCORES[:-1]
CARD_SCORES = ('follow', 'rotate', *SCORES)
MIX_LEVELS = ('match-game', 'as-mixed', 'lower-6')
ORIGINAL = {
    'editor-kit.zip', 'examples/line-ranked.mp4', 'examples/spin-in-use.mp4',
    'showreel.mp4', 'posters/showreel.jpg', 'preview/showreel.mp4',
    'portrait/showreel.mp4', 'posters/portrait/showreel.jpg', 'preview/portrait/showreel.mp4',
    'audio/extended/vertical-16s.wav',
    'audio/extended/instrumental-16s.wav', 'audio/extended/showreel-28s.wav',
    *(f'{aspect}/{name}.mp4' for aspect in ASPECTS for name in CLIPS),
    *(f'preview/{aspect}/{name}.mp4' for aspect in ASPECTS for name in CLIPS),
    *(f'posters/{aspect}/{name}.jpg' for aspect in ASPECTS for name in CLIPS),
    *(f'masters/{aspect}/{name}.mov' for aspect in (*ASPECTS, 'open-gate') for name in CLIPS),
    *(f'overlays/{aspect}/{name}.mov' for aspect in ASPECTS for name in STINGERS),
    *(f'titles/{aspect}/{name}.mov' for aspect in ASPECTS for name in ('rush', 'flight')),
    *(f'cards/{aspect}/{name}.mp4' for aspect in ASPECTS for name in STINGERS),
    *(f'audio/{stem}/{name}.wav' for stem in ('mix', 'music', 'effects') for name in CLIPS),
    *(f'audio/extended/{name}-3s.wav' for name in STINGERS),
}

FUN5_TRACKS = {'audio/mix/fun5.wav', 'audio/music/fun5.wav'}
FUN5_TRANSITIONS = {
    *(f'audio/extended/fun5-{clip}-{n}s.wav' for clip in STINGERS for n in (1, 3)),
    *(f'{folder}/{aspect}/{clip}.mp4' for folder in ('fun5', 'preview/fun5', 'fun5/cards')
      for aspect in ASPECTS for clip in STINGERS),
}
PROGRAMS = {
    *FUN5_TRACKS,
    *FUN5_TRANSITIONS,
    *(f'{aspect}/{key}.mp4' for aspect in ASPECTS for key in SERIES),
    *(f'preview/{aspect}/{key}.mp4' for aspect in ASPECTS for key in SERIES),
    *(f'titles/{aspect}/{key}.mov' for aspect in ASPECTS for key in SERIES),
    *(f'posters/{aspect}/{key}.jpg' for aspect in ASPECTS for key in SERIES),
}


def score_prefix(score):
    """The original locations remain the default, including existing bookmarks."""
    if score not in SCORES:
        raise ValueError('请从场馆配乐列表中选择')
    return '' if score == DEFAULT_SCORE else f'scores/{score}/'


def audio_bed(clip, score):
    """Resolve the mix and music stems separately from the clean picture and effects."""
    if clip not in (*CLIPS, *SERIES) or score not in SCORES:
        raise ValueError('场馆片段或配乐选项无效')
    if clip == 'fun5' and score in MUSIC:
        return 'fun5'
    return SERIES.get(clip, clip)


def score_for_card(score, setting, position):
    """Choose the cue slot for a card, starting with position zero."""
    if score not in SCORES or setting not in CARD_SCORES or type(position) is not int or position < 0:
        raise ValueError('排名卡配乐选项无效')
    if setting == 'rotate':
        start = MUSIC.index(score) if score in MUSIC else 0
        return MUSIC[(start + position) % len(MUSIC)]
    return score if setting == 'follow' else setting


def card_audio(intro, score, setting, position, clip):
    """Return a delivery-relative WAV path. Explicit song choices request the regular arrangement."""
    if intro not in (*INTROS, 'none') or clip not in STINGERS:
        raise ValueError('片头或排名卡转场无效')
    tune = score_for_card(score, setting, position)
    comedy = intro == 'fun5' and setting in ('follow', 'rotate') and tune in MUSIC
    prefix = 'fun5-' if comedy else ''
    return score_prefix(tune) + f'audio/extended/{prefix}{clip}-3s.wav'


def score_files(score):
    """Name all companion assets that vary with the chosen score."""
    def included(path):
        if score == 'court' and (path in FUN5_TRACKS or path in FUN5_TRANSITIONS
                                 or path.startswith('audio/music/') or path.endswith('instrumental-16s.wav')):
            return False
        return (path.endswith('.mp4') or path.startswith(('titles/', 'audio/music/', 'audio/extended/',
                                                        'audio/mix/')) or path == 'editor-kit.zip')
    return {score_prefix(score) + path for path in ORIGINAL | PROGRAMS if included(path)}


PUBLIC = ORIGINAL | PROGRAMS | {path for score in SCORES[1:] for path in score_files(score)} | {
    'audio/album.zip', 'examples/audition.mp4', 'preview/examples/audition.mp4',
    'examples/fun5-audition.mp4', 'preview/examples/fun5-audition.mp4'
}
DOCUMENTS = {'index.html', 'README.md', 'production-notes.html', 'project/side-out.blend',
             'project/lettering.blend', 'project/series.blend', 'project/source.zip'}


def installed(root):
    return (root / DELIVERY / 'SHA256SUMS').is_file()


def has_library(root):
    # The portable editing kit omits the gallery, preview proxies and stems.
    return installed(root) and (root / DELIVERY / 'index.html').is_file()


def public_file(root, name):
    """Expose only individual finished assets, never source, scripts or unlisted paths."""
    if name not in PUBLIC:
        raise FileNotFoundError(name)
    return venues.checked_file(root, name, venues.ledger(root, directory=DELIVERY), directory=DELIVERY)


def verify(root):
    return verify_delivery(root / DELIVERY)


def verify_delivery(base):
    """Apply the same allow-list and file checks to an isolated build before installation."""
    checks = venues.ledger(base, directory=Path('.'))
    required = PUBLIC | DOCUMENTS
    if not any(name.startswith('scores/') for name in checks) and 'project/lettering.blend' not in checks:
        # Previously archived, fixed-mix packages retain their own manifest.
        required = ORIGINAL | (DOCUMENTS - {'project/lettering.blend', 'project/series.blend'})
    missing = required - checks.keys()
    if missing:
        raise ValueError('片头与转场交付不完整，缺少 ' + ', '.join(sorted(missing)))
    for path in base.rglob('*'):
        if path.is_symlink() or (not path.is_dir() and path != base / 'SHA256SUMS'
                                 and path.relative_to(base).as_posix() not in checks):
            raise ValueError(f'片头与转场目录有未登记文件或链接 {path.relative_to(base)}')
    for name in checks:
        venues.checked_file(base, name, checks, directory=Path('.'))
    return checks


def argument_parser(*, include_workspace=False):
    parser = argparse.ArgumentParser(description='使用本地场馆片头和转场，为 30 帧视频生成独立副本。')
    if include_workspace:
        parser.add_argument('--workspace', type=Path, default=Path.cwd(), help='VolleyMole 工作区根目录')
    commands = parser.add_subparsers(dest='action', required=True)
    edit = commands.add_parser(
        'assemble', help='在已有视频前加入片头，可同时替换排名卡',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=('配乐选择          常规曲                  五大囧专属曲\n'
                '  pulse           强攻 · 120 BPM          踩空半拍 · 180 BPM\n'
                '  pocket          跳步 · 90 BPM           反手一滑 · 120 BPM\n'
                '  decider         决胜 · 150 BPM          小题大奏 · 135 BPM\n'
                '  surge           快攻 · 180 BPM          摇滚急刹 · 210 BPM\n'
                '  court           场馆声                  场馆声\n\n'
                '五大囧使用 follow 时，排名卡跟随片头的喜剧配器或场馆声。\n'
                'rotate 在四首配乐间轮换，五大囧使用喜剧版。场馆声片头从 pulse 开始轮换。\n'
                '直接指定 pulse、pocket、decider 或 surge 时，排名卡使用常规曲。'))
    edit.add_argument('--movie', type=Path, required=True, help='每秒 30 帧的横版或竖版 SDR MP4，最高 4K')
    edit.add_argument('--intro', choices=(*INTROS, 'none'), default='rush', help='可选 4 秒夜场、十佳球、五大囧、8 秒追球，或只替换排名卡')
    edit.add_argument('--score', choices=SCORES, default=DEFAULT_SCORE,
                      help='挑选片头音乐或只留场馆声。选择五大囧时可用四首专属喜剧配乐。')
    edit.add_argument('--report', type=Path, help='同一成片的 render_report_lively.json，留空时只加片头')
    edit.add_argument('--transition', choices=('cycle', *STINGERS), default='cycle', help='提供报告后生效，保留名次与标题')
    edit.add_argument('--card-score', choices=CARD_SCORES, default='follow',
                      help='提供报告后生效。五大囧可跟随或轮换专属配乐，也可单选常规曲或场馆声。')
    edit.add_argument('--mix-level', choices=MIX_LEVELS, default='match-game',
                      help='仅调整新片头和排名卡。自动适配比赛响度、保留原混音，或降低 6 dB。')
    edit.add_argument('--out', dest='output', type=Path, required=True, help='另存的 MP4，须为新文件')
    commands.add_parser('verify', help='按 SHA256SUMS 核对交付文件')
    return parser


def main(argv=None):
    args = argument_parser(include_workspace=True).parse_args(argv)
    root = args.workspace.resolve()
    if args.action == 'verify':
        print(f'已核对 {len(verify(root))} 个文件')
    else:
        from .broadcast_edit import assemble
        data = assemble(root, args.movie, args.output, intro=args.intro, report=args.report,
                        transition=args.transition, score=args.score, card_score=args.card_score,
                        mix_level=args.mix_level)
        print(json.dumps(data, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

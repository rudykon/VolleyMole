"""A source-traceable lively edit: teaser, full rallies, slow replays and wipes."""
import math
from pathlib import Path
import subprocess
import time
from .common import read_json, save_json, identity
from . import side_out
from .illustrated import TRANSITION_FRAMES, TRANSITION_RAMP_FRAMES, asset_paths, prepare_brand, rank_label, illustration_for

FPS = 30
REPLAY_SPEED = 2 / 3
ACCENTS = [(255, 198, 70), (85, 231, 199), (255, 115, 142)]
INK = (13, 22, 40)
CREAM = (255, 246, 223)


def lively_title(item,title_template='legacy'):
    if title_template!='legacy':
        from .title_templates import display_title
        return display_title(item,title_template)
    title = item['title']
    if '极低' in title: return '贴地救球！太拼了'
    if '低姿' in title: return '压低重心，这球我来！'
    if '低位' in title: return '低位防守，反应拉满！'
    if '二传' in title or '组织' in title: return '配合到位，节奏拉满！'
    if '长回合' in title: return '这回合，够来劲！'
    if '攻防' in title or '往返' in title: return '来回拉锯，接着打！'
    return '好球时刻，一起看！'


def peak_window(item, rally, length=2.0):
    """Use the candidate keyframe; its peak is a hypothesis, not highlight truth."""
    start, end = item['clip_start_sec'], item['clip_end_sec']
    peak = rally.get('peak_sec', rally['preview_times_sec'][1])
    if not math.isfinite(peak) or not start <= peak <= end:
        peak = (start + end) / 2
    length = min(length, end-start)
    a = min(max(start, peak-length*.6), end-length)
    return {'source_start_sec': a, 'source_end_sec': a+length,
            'peak_sec': peak, 'peak_evidence': rally.get('peak_evidence', 'candidate_preview_peak'),
            'peak_selection_uncertainty':'Observed event timestamp; see event evidence.' if 'peak_sec' in rally else 'Action-detector timestamp or candidate midpoint; not guaranteed the most exciting moment.',
            'rally_id': item['rally_id'], 'rank': item['rank']}


def edit_title(item, collection, title_template, design_suite):
    if collection == 'bloopers' or (design_suite == side_out.NAME and title_template.endswith('-zh')):
        return item['title']
    return lively_title(item, title_template)


def build_timeline(decision, manifest,title_template='legacy',transition_style='fade',*,replays=True,replay_speed=REPLAY_SPEED,venue=None):
    from .transitions import validate_style
    from .replay import replay_window
    from .sources import source_for
    validate_style(transition_style)
    if type(replays) is not bool or type(replay_speed) not in (float,int) or not math.isfinite(replay_speed) or not .5 <= replay_speed <= 1:
        raise ValueError('回放开关须为布尔值，速度须在 0.5–1.0 之间')
    by_id = {r['rally_id']: r for r in manifest['rallies']}
    replay_windows = {item['rally_id']: replay_window(item, by_id[item['rally_id']],
               source_for(manifest,item['rally_id']) if 'replay_review' in by_id[item['rally_id']] else {}) if replays else None
               for item in decision['selected']}
    segments = []
    def add(kind, frames, **data):
        data['collection']=decision.get('collection','highlights')
        data['rank_label']=rank_label(data.get('rank',data.get('next_rank')),len(decision['selected']),title_template,data['collection'])
        segments.append(dict(kind=kind, output_frames=frames, duration_sec=frames/FPS, replay_policy_version=2, **data))
    # Five one-second highlights, followed by readable full-screen title cards.
    teasers = decision['selected'][:5] if venue is None else []
    for item in reversed(teasers):
        action = replay_windows[item['rally_id']]
        rally = by_id[item['rally_id']]
        if action:
            rally = {**rally, 'peak_sec':action['peak_sec'], 'peak_evidence':action['peak_evidence']}
        window = peak_window(item, rally, 1.)
        window['visual_review_used']=bool(action and action['visual_review_used'])
        add('teaser', 30, playback_rate=1., **window)
    for item in reversed(decision['selected']):
        add('transition', TRANSITION_FRAMES, next_rank=item['rank'],top_k=len(decision['selected']),
            original_title=item['title'],display_title=edit_title(item,decision.get('collection'),title_template,side_out.NAME if venue is not None else None),
            illustration=illustration_for(item).name,transition_style=transition_style,
            title_hold_sec=(TRANSITION_FRAMES-2*TRANSITION_RAMP_FRAMES)/FPS)
        frames = math.ceil((item['clip_end_sec']-item['clip_start_sec'])*FPS-1e-6)
        window = replay_windows[item['rally_id']]
        add('rally', frames, rank=item['rank'], rally_id=item['rally_id'], playback_rate=1.,
            source_start_sec=item['clip_start_sec'], source_end_sec=item['clip_end_sec'],
            replay_expected=window is not None,
            replay_skip_reason=None if window else 'Replays disabled by configuration.' if not replays else
                'No complete reviewed or supported attack/defense sequence; midpoint/set replay omitted.')
        if window:
            frames = math.ceil((window['source_end_sec']-window['source_start_sec'])/replay_speed*FPS-1e-6)
            add('replay', frames, playback_rate=replay_speed, rank=item['rank'], rally_id=item['rally_id'], **window)
    if venue is not None:
        segments = side_out.compose(segments, decision, venue)
    offset = 0
    for i, segment in enumerate(segments):
        if 'sources' in manifest and 'rally_id' in segment:
            rally=by_id[segment['rally_id']]
            segment.update(source_id=rally['source_id'],source_set=rally['source_set'],time_basis='source-local seconds')
        segment.update(index=i, timeline_start_frame=offset, timeline_start_sec=offset/FPS)
        offset += segment['output_frames']
        segment['timeline_end_sec'] = offset/FPS
    return segments


def validate_timeline(report, decision):
    segments=report['segments'];offset=0
    from .design_suites import get_suite
    suite=get_suite(report.get('design_suite','custom'))
    if suite:
        language=report.get('design_language','zh')
        if (report.get('art_theme'),report.get('title_template'),report.get('transition_style'))!=(suite.art,suite.template(language),suite.transition):
            raise ValueError('设计套装的插画、标题或转场配置不一致')
        if any(s.get('design_suite')!=suite.name for s in segments):
            raise ValueError('时间线设计套装与报告不一致')
    expected={r['rank']:r for r in decision['selected']}
    if [s['rank'] for s in segments if s['kind']=='rally']!=list(reversed(expected)):
        raise ValueError('完整回合数量或倒计时顺序错误')
    planned = [s['rank'] for s in segments if s['kind']=='rally' and s.get('replay_expected',True)]
    if [s['rank'] for s in segments if s['kind']=='replay']!=planned:
        raise ValueError('回放数量或顺序与动作复核计划不一致')
    is_venue = report.get('design_suite') == side_out.NAME
    if is_venue:
        side_out.validate_plan(report, decision)
    elif any(s['kind'] not in ('teaser','transition','rally','replay') for s in segments):
        raise ValueError('未识别的时间线片段')
    teaser_count = 0 if is_venue else min(5, len(expected))
    if [s['kind'] for s in segments[:teaser_count]]!=['teaser']*teaser_count:
        raise ValueError('片头快切数量与实际入选数不符')
    if sum(s['output_frames'] for s in segments if s['kind']=='teaser')!=30*teaser_count:
        raise ValueError('快切片头时长与实际入选数不符')
    transitions=[s for s in segments if s['kind']=='transition']
    from .transitions import validate_style
    transition_style=validate_style(report.get('transition_style','fade'))
    if any(s.get('transition_style','fade')!=transition_style for s in transitions):
        raise ValueError('转场风格与渲染报告不一致')
    if [s['next_rank'] for s in transitions]!=list(reversed(expected)):
        raise ValueError('每个完整回合前必须有可读的标题转场')
    if any(s['output_frames']!=TRANSITION_FRAMES or s['title_hold_sec']<2 for s in transitions):
        raise ValueError('转场必须为3秒，标题完整展示不少于2秒')
    for index, segment in enumerate(segments):
        if is_venue and (segment['index'] != index or segment['duration_sec'] != segment['output_frames']/FPS):
            raise ValueError('场馆时间线序号或时长不正确')
        number=segment.get('rank',segment.get('next_rank'))
        if segment['kind'] not in ('intro','stinger') and segment.get('rank_label')!=rank_label(number,len(expected),report.get('title_template','legacy'),decision.get('collection','highlights')):
            raise ValueError('回合或转场名次标识与实际排名不一致')
        if segment['timeline_start_frame']!=offset or abs(segment['timeline_start_sec']-offset/FPS)>1e-6:
            raise ValueError('成片时间线不连续')
        offset+=segment['output_frames']
        if abs(segment['timeline_end_sec']-offset/FPS)>1e-6:raise ValueError('成片结束点不连续')
        if segment['kind'] not in ('transition','intro','stinger'):
            item=expected[segment['rank']]
            a,b=segment['source_start_sec'],segment['source_end_sec']
            if not item['clip_start_sec']-1e-6<=a<b<=item['clip_end_sec']+1e-6:
                raise ValueError('预告或回放越出原回合')
            if segment['kind']=='rally' and (a!=item['clip_start_sec'] or b!=item['clip_end_sec']):
                raise ValueError('转场不能裁断完整回合')
            if segment.get('replay_policy_version')==2 and segment['kind']=='replay':
                if not a <= segment['action_start_sec'] <= segment['peak_sec'] <= segment['action_end_sec'] <= b:
                    raise ValueError('回放截断动作准备、触球或后续结果')
                frames=math.ceil((b-a)/segment['playback_rate']*FPS-1e-6)
                if frames!=segment['output_frames']:
                    raise ValueError('回放长度与完整动作区间不一致')
        if not Path(segment['path']).is_file():raise ValueError('缺失时间线片段')
    if abs(report['expected_duration_sec']-offset/FPS)>1e-6:raise ValueError('成片总长与时间线不符')


def validate_replay_evidence(report, decision, manifest):
    """Check against source-bound review data, not only the report's own claims."""
    if report.get('replay_policy_version') != 2:
        return
    venue = report['venue'] if report.get('design_suite') == side_out.NAME else None
    expected=build_timeline(decision,manifest,report.get('title_template','legacy'),report.get('transition_style','fade'),venue=venue,
                            replays=report.get('replays',True),replay_speed=report.get('replay_speed',REPLAY_SPEED))
    fields=('kind','rank','next_rank','rally_id','source_start_sec','source_end_sec','output_frames',
            'peak_sec','action_start_sec','action_end_sec','replay_expected','replay_selection','visual_review_used','playback_rate')
    if venue is not None:
        fields += ('venue_clip','plate','sound','score','for_rank','display_title','original_title')
    if [[row.get(k) for k in fields] for row in expected] != [[row.get(k) for k in fields] for row in report['segments']]:
        raise ValueError('实际回放与原片动作复核记录不一致')


def lively_headers(item, font_path, top_k, art_theme='default',title_template='legacy',design_suite='custom', collection='highlights'):
    from .illustrated import headers
    return headers({**item,'collection':collection},font_path,top_k,edit_title(item,collection,title_template,design_suite),art_theme,title_template,design_suite)


def overlay_asset(path, kind, font_path, index=0, art_theme='default',title_template='legacy',design_suite='custom',*,playback_rate=REPLAY_SPEED,teaser_count=5,collection='highlights'):
    from .illustrated import overlay
    return overlay(path,kind,font_path,index,art_theme,title_template,design_suite,
                   playback_rate=playback_rate,teaser_count=teaser_count,collection=collection)


def effect_clip(source, path, segment, relative_start, overlay,design_suite='custom',quality='720p'):
    from .quality import get_quality
    q=get_quality(quality)
    top=round(110*q.width/720)
    rate = segment['playback_rate']; duration = segment['duration_sec']
    span = segment['source_end_sec']-segment['source_start_sec']
    # Teasers are taken from a rendered rally, whose top area also carries its
    # rank header.  Replace that area with live court pixels before applying
    # the transparent teaser lettering, so no second title shows through.
    clean_teaser = (f'[base]crop={q.width}:{q.height-top}:0:{top}:exact=1,'
                    f'scale=-2:{q.height},crop={q.width}:{q.height}:exact=1,setsar=1[v];'
                    if segment['kind']=='teaser' else '[base]null[v];')
    ui=f'[1:v]scale={q.width}:{q.height}:flags=lanczos,format=rgba'+(',fade=t=in:st=0:d=0.12:alpha=1' if design_suite!='custom' else '')
    tags, crf = [], q.crf
    if design_suite == side_out.NAME:
        ui += ','+side_out.RGB_TO_VIDEO+',format=yuva420p'
        tags, crf = side_out.COLOR_TAGS, min(crf,17)
    ui += '[ui];'
    graph = (f'[0:v]setpts=(PTS-STARTPTS)/{rate},fps=30,tpad=stop_mode=clone:stop_duration=1,'
             f'trim=end_frame={segment["output_frames"]},setsar=1[base];'
             f'{clean_teaser}'
             f'{ui}[v][ui]overlay=0:0:shortest=1,format=yuv420p[outv];'
             f'[0:a]asetpts=PTS-STARTPTS,atempo={rate},apad,atrim=duration={duration},'
             f'afade=t=in:d=0.025,afade=t=out:st={max(0,duration-.04)}:d=0.04[outa]')
    subprocess.run(['ffmpeg','-y','-v','error','-threads','2','-ss',str(relative_start),'-t',str(span),'-i',source,
        '-loop','1','-framerate','30','-i',str(overlay),'-filter_complex_threads','2','-filter_complex',graph,
        '-map','[outv]','-map','[outa]','-t',str(duration),'-r','30','-c:v','libx264','-preset','fast','-crf',str(crf),*tags,
        '-threads','4','-c:a','aac','-ar','48000','-ac','2','-b:a','192k','-movflags','+faststart',str(path)],check=True)


def transition_clip(previous, following, path, segment, font_path, art_theme='default',title_template='legacy',transition_style='fade',design_suite='custom',quality='720p'):
    from .illustrated import encode_transition
    return encode_transition(previous,following,path,segment,font_path,art_theme,title_template,transition_style,design_suite,quality)


def render_lively(directory, font, workers=1, art_theme='default',title_template='legacy',transition_style='fade',design_suite='custom',quality='1080p',*,replays=True,replay_speed=REPLAY_SPEED):
    from .quality import get_quality
    q=get_quality(quality)
    from concurrent.futures import ThreadPoolExecutor
    from .media_worker import render_clip, concatenate_segments
    from .schemas import validate_decision
    started = time.perf_counter()
    from .design_suites import palette,design_manifest,hero_path,resolve_design
    from .title_templates import get_template
    language=get_template(title_template).language
    art_theme,title_template,transition_style=resolve_design(design_suite,language,art_theme,title_template,transition_style)
    theme=palette(art_theme,design_suite)
    prepare_brand()
    for asset in asset_paths(art_theme,title_template,transition_style,design_suite):
        if not asset.is_file():raise ValueError(f'缺失内置风格素材：{asset}')
    from .replay_stage import load_reviewed_manifest
    if replays:
        manifest,replay_review_report = load_reviewed_manifest(directory)
    else:
        manifest,replay_review_report = read_json(directory/'match_manifest.json'),None
    decision = read_json(directory/'edit_decision.json')
    validate_decision(decision,manifest,directory,len(decision['selected']))
    from .font_support import validate_render_fonts
    font_validation=validate_render_fonts(decision,font,'lively',title_template,design_suite)
    venue = None
    if design_suite == side_out.NAME:
        config_path = directory/'run_config.json'
        venue = side_out.settings(read_json(config_path) if config_path.is_file() else {})
    segments = build_timeline(decision,manifest,title_template,transition_style,replays=replays,replay_speed=replay_speed,venue=venue)
    cards = {s['next_rank']: s for s in segments if s['kind']=='transition'}
    if venue:
        sources = side_out.checked_sources(segments)
    for segment in segments:
        segment['design_suite']=design_suite
        if segment['kind']=='transition' and design_suite!='custom' and not venue:
            segment['illustration']=hero_path({'title':segment['original_title']},design_suite).name
    extras = directory/'extras_lively';extras.mkdir(exist_ok=True)
    def render_item(item):
        print(f"活力版 #{item['rank']} {item['rally_id']}",flush=True)
        try: clip=render_clip(directory,item,manifest,font,style='lively',art_theme=art_theme,title_template=title_template,design_suite=design_suite,quality=quality)
        except (ValueError,IndexError) as exc:
            clip=render_clip(directory,item,manifest,font,center_only=True,style='lively',art_theme=art_theme,title_template=title_template,design_suite=design_suite,quality=quality)
            clip['fallback_error']=type(exc).__name__
        clip['display_title']=cards[item['rank']]['display_title']
        clip['rank_label']=rank_label(item['rank'],len(decision['selected']),title_template,decision.get('collection','highlights'))
        clip['illustration']=(cards[item['rank']]['illustration'] if design_suite!='custom' else illustration_for(item,art_theme).name)
        return clip
    with ThreadPoolExecutor(max_workers=workers) as pool:
        clips=list(pool.map(render_item,reversed(decision['selected'])))
    base_elapsed = time.perf_counter()-started
    by_rank={c['rank']:c for c in clips}
    venue_report = {}
    if venue:
        venue_report = {'venue':venue, 'venue_ledger_sha256':side_out.LEDGER_SHA256,
                        'venue_mix':side_out.mix(segments, clips, sources, venue['venue_mix']),
                        'intro_duration_sec':segments[0]['duration_sec']}
    # Resolve rally paths before scheduling effects; transition dependencies
    # refer to the preceding rendered effect, so effects retain their order.
    for segment in segments:
        kind=segment['kind']
        if kind=='rally':
            segment['path']=by_rank[segment['rank']]['path']
            by_rank[segment['rank']]['timeline_start_sec']=segment['timeline_start_sec']
        elif venue and kind in ('intro','transition','stinger'):
            path=extras/f'{kind}_{segment["index"]:02d}.mp4'
            side_out.encode(segment, path, sources, q)
            segment['path']=str(path)
        elif kind in ('teaser','replay'):
            print(f"{kind} #{segment['rank']}",flush=True)
            overlay=extras/f'{kind}_{segment["index"]:02d}.png'
            overlay_asset(overlay,kind,font,segment['index'],art_theme,title_template,design_suite,
                          playback_rate=segment['playback_rate'],
                          teaser_count=min(5,len(decision['selected'])),collection=decision.get('collection','highlights'))
            path=extras/f'{kind}_{segment["index"]:02d}.mp4'
            base=by_rank[segment['rank']]
            effect_clip(base['path'],path,segment,segment['source_start_sec']-base['source_start_sec'],overlay,design_suite,quality)
            segment['path']=str(path)
        else:
            path=extras/f'transition_{segment["index"]:02d}.mp4'
            previous=segments[segment['index']-1]
            transition_clip(previous,by_rank[segment['next_rank']],path,segment,font,art_theme,title_template,transition_style,design_suite,quality)
            segment['path']=str(path)
    effects_elapsed=time.perf_counter()-started-base_elapsed
    output=directory/f'top{len(clips)}_lively.mp4'
    concatenate_segments(segments,output,quality)
    render_elapsed=time.perf_counter()-started
    save_json(directory/'render_report_lively.json',{'output_quality':q.report(),'output':str(output),'style':'lively','design_revision':13,'order':'countdown',
        'view_layout':'single','simultaneous_views':1,
        'replay_policy_version':2,
        'replay_review_report':replay_review_report,
        'design_suite':design_suite,'design_language':language,'design_spec':design_manifest(design_suite,language),
        'transition_style':transition_style,
        'title_template':title_template,
        'art_theme':art_theme,'art_theme_label':theme.label,
        'render_workers':workers,'collection':decision.get('collection','highlights'),
        'font_path':str(font),
        'font_validation':font_validation,
        'header_background':'transparent',
        'teaser_header_background':'transparent',
        'replay_caption_background':'transparent',
        'illustration_assets':[identity(p) for p in asset_paths(art_theme,title_template,transition_style,design_suite)],
        'clips':clips,'segments':segments,'expected_duration_sec':sum(s['output_frames'] for s in segments)/FPS,
        'teaser_duration_sec':sum(s['duration_sec'] for s in segments if s['kind']=='teaser'),
        'replays':replays,'replay_speed':replay_speed,'render_timing_sec':{'rally_render':round(base_elapsed,3),
        'teaser_replay_transition':round(effects_elapsed,3),'assembly':round(render_elapsed-base_elapsed-effects_elapsed,3),
        'total':round(render_elapsed,3)}, **venue_report,
        'audio':('Original match audio, time-stretched replays and Side Out venue cues.' if venue else
                 'Source sound; time-stretched replay audio; quiet synthesized transition whoosh.')})

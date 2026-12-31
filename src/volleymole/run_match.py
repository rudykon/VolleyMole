#!/usr/bin/env python3
"""VolleyMole: complete-rally highlights, with optional event-based collections."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from datetime import datetime, timezone
from .common import APP, ROOT, Stages, digest, functions_digest, identity, probe, read_json, run, save_json
from .font_support import DEFAULT_FONT, font_fingerprint
from .adapters import ingest_analytics, ingest_tracking, ingest_shared, inference_signature
from .models import ModelRegistry
from .model_catalog import installed_model_id, optional_model_path, selected_model_directory
from .rally import build_manifest
from .ranker import rank, shortlist, rule_decision
from .schemas import validate_decision
from .illustrated import asset_paths, prepare_brand
from .art_themes import THEME_IDS
from .title_templates import TEMPLATE_IDS
from .transitions import STYLE_IDS
from .design_suites import SUITE_IDS, resolve_design
from .quality import QUALITY_IDS,DEFAULT_QUALITY,get_quality,report_dimensions
from .templates import TemplateArgumentParser
from . import side_out


def verify(directory, top_k, style='classic', alignment_python=None):
    suffix='_lively' if style=='lively' else ''
    manifest=read_json(directory/'match_manifest.json');decision=read_json(directory/'edit_decision.json')
    validate_decision(decision,manifest,directory,top_k)
    render=read_json(directory/f'render_report{suffix}.json')
    if style=='lively' and render.get('replays',True):
        from .replay_stage import load_reviewed_manifest
        manifest,_=load_reviewed_manifest(directory,render.get('replay_review_report'))
    from .font_support import validate_render_fonts
    font_validation=validate_render_fonts(decision,render.get('font_path',DEFAULT_FONT),style,
                                          render.get('title_template','legacy'),render.get('design_suite','custom'))
    if len(render['clips'])!=top_k or [c['rank'] for c in render['clips']]!=list(range(top_k,0,-1)):
        raise ValueError('成片回合数量或播放顺序错误')
    if style=='lively':
        from .presentation import validate_timeline, validate_replay_evidence
        validate_timeline(render,decision)
        validate_replay_evidence(render,decision,manifest)
    reports=[]
    for item in render.get('segments',render['clips'])+[{'path':render['output'],'duration_sec':render['expected_duration_sec']}]:
        path=Path(item['path'])
        data=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_streams','-show_format','-of','json',str(path)]))
        video=next(s for s in data['streams'] if s['codec_type']=='video')
        audio=next(s for s in data['streams'] if s['codec_type']=='audio')
        if (video['width'],video['height'])!=report_dimensions(render) or video['codec_name']!='h264':
            raise ValueError('输出不是 H.264 9:16 视频')
        expected_frames=round(item['duration_sec']*30)
        if video['r_frame_rate']!='30/1' or int(video['nb_frames'])!=expected_frames:
            raise ValueError(f'输出帧率或帧数不正确：{path.name}')
        av_delta=abs(float(video['duration'])-float(audio['duration']))
        av_start_delta=abs(float(video.get('start_time',0))-float(audio.get('start_time',0)))
        duration_error=abs(float(video['duration'])-item['duration_sec'])
        if av_delta>.12 or duration_error>.12 or av_start_delta>.08:
            raise ValueError(f'音视频时间校验失败：{path.name}')
        log=directory/f'verification{suffix}'/f'{path.stem}.log'
        run(['ffmpeg','-v','error','-xerror','-i',path,'-f','null','-'],log)
        reports.append({'path':str(path),'sha256':digest(path),'duration_sec':float(video['duration']),
                        'av_duration_delta_sec':av_delta,'av_start_delta_sec':av_start_delta,
                        'duration_error_sec':duration_error,'full_decode':'passed','frames':int(video['nb_frames'])})
    report={'status':'passed','top_k':top_k,'videos':reports,'font_validation':font_validation,'source_has_audio':manifest['source']['has_audio'],
            'ranking_mode':decision['ranking_mode'],'note':'完整解码与时间轴校验不等于语义识别准确率。'}
    artifacts=[directory/f'verification{suffix}.json']
    if alignment_python:
        run([alignment_python,'-m','volleymole.check_alignment','--run',directory,'--style',style],directory/f'alignment{suffix}.log')
        artifacts.append(directory/f'alignment_verification{suffix}.json')
    if style=='lively':
        run([alignment_python or sys.executable,'-m','volleymole.check_title_cards','--run',directory],
            directory/'title_card_readability.log')
        artifacts.append(directory/'title_card_readability.json')
    save_json(directory/f'verification{suffix}.json',report)
    return str(directory/f'verification{suffix}.json'),artifacts


def argument_parser():
    parser=TemplateArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument('--template',help='内置/已导入的模板名称，或 JSON 文件；显式命令行参数优先')
    side_out.add_arguments(parser)
    parser.add_argument('--video',type=Path,required=True)
    parser.add_argument('--top-k',type=int,choices=(5,10),default=5)
    parser.add_argument('--collection',choices=('highlights','bloopers','both'),default='highlights')
    parser.add_argument('--analysis-mode',choices=('auto','rallies','events'),default='auto',
                        help='auto：精彩榜使用完整回合排序，趣味/双榜使用事件理解；rallies 恢复旧剪辑流程，events 显式启用事件流程')
    parser.add_argument('--semantic-concurrency',type=int,choices=range(1,17),default=6)
    parser.add_argument('--semantic-max-tokens',type=int,default=4096,
                        help='单次事件理解的最大生成token数（256–16384）；须给视频输入预留上下文空间')
    parser.add_argument('--semantic-frame-width',type=int,
                        help='视频证据帧的最大宽度（64–4096）；不指定则保留粗读512/复核768，不改变FPS或上下文时长')
    parser.add_argument('--semantic-reasoning-effort',choices=('none','minimal','low','medium','high','xhigh','max'),
                        help='事件理解的推理强度；不指定则使用服务默认值，GLM-5.3-Flash 可显式选 low')
    parser.add_argument('--analysis-timeout',type=float,default=1800,
                        help='每个源视频的事件分析预算（秒）；多局分别计时，不含等待本地清单和渲染')
    parser.add_argument('--review-budget-fraction',type=float,default=.4,
                        help='每局至少留给复核的预算比例（0–1，不含端点）；粗读未用时间也转入复核')
    parser.add_argument('--semantic-retries',type=int,choices=range(3),default=1)
    parser.add_argument('--event-chunk-sec',type=float,default=24)
    parser.add_argument('--event-overlap-sec',type=float,default=4)
    parser.add_argument('--coarse-fps',type=float,default=2)
    parser.add_argument('--review-fps',type=float,default=8)
    parser.add_argument('--max-review-sec',type=float,default=90)
    parser.add_argument('--semantic-modality',choices=('frames-audio','frames'),default='frames-audio',
                        help='显式采样的视频帧序列＋同步 WAV；frames 用于不支持音频的服务并记录声音未知')
    parser.add_argument('--sound-model',type=Path,help='场边声音事件检测权重（32 kHz 逐帧 TorchScript，项目模型使用 PANNs CNN14）')
    parser.add_argument('--sound-labels',type=Path,help='声音模型类别顺序 JSON 数组')
    parser.add_argument('--sound-thresholds',type=Path,help='与模型及类别哈希绑定的声音发现阈值 JSON')
    parser.add_argument('--no-sound-model',action='store_true',help='关闭已安装的本地声音事件模型')
    parser.add_argument('--sound-device',default='cpu',choices=('cpu','cuda:0','cuda:1','cuda:2','cuda:3'),
                        help='声音模型设备；默认 CPU，避免挤占现有共享视觉推理设备')
    action_group=parser.add_mutually_exclusive_group()
    action_group.add_argument('--action-evidence',type=Path,help='导入绑定源视频 SHA256 的动作时间候选 JSON（项目模型使用 ResNet18 + BiGRU）')
    action_group.add_argument('--action-evidence-dir',type=Path,help='按源视频 SHA256.json 查找动作候选缓存，支持多局共享')
    parser.add_argument('--event-frame-cache',type=Path,help=argparse.SUPPRESS)
    parser.add_argument('--format',choices=['vertical'],default='vertical')
    parser.add_argument('--output',type=Path)
    parser.add_argument('--config',type=Path)
    parser.add_argument('--analytics-cache',type=Path)
    parser.add_argument('--tracking-cache',type=Path)
    parser.add_argument('--evidence-cache',type=Path,help='显式导入同源已校验的 VolleyMole 运行目录')
    parser.add_argument('--models',type=Path)
    parser.add_argument('--inference-mode',choices=['shared','independent'],default='shared')
    parser.add_argument('--analysis-cache-dir',type=Path,default=ROOT/'runs/.analysis-cache')
    parser.add_argument('--no-analysis-cache',action='store_true',help='强制重新推理，不复用全场分析缓存')
    parser.add_argument('--pipeline-depth',type=int,choices=range(1,5),default=1)
    parser.add_argument('--auxiliary-device',help='辅助球检测设备，须属于 --devices')
    parser.add_argument('--vball-engine',choices=['ort','ort-bound'],default='ort')
    parser.add_argument('--preview-scope',choices=['needed','all'],default='needed')
    parser.add_argument('--preview-workers',type=int,choices=range(1,5),default=2)
    parser.add_argument('--render-workers',type=int,choices=range(1,5),default=1)
    parser.add_argument('--device',choices=['auto','cpu','cuda','cuda:0','cuda:1','cuda:2','cuda:3'],default='auto')
    from .gpu_stages import DEVICES_HELP, parse_devices
    parser.add_argument('--devices',type=parse_devices,
                        help=DEVICES_HELP)
    parser.add_argument('--ranker',choices=['auto','rules'],default='auto')
    parser.add_argument('--api-base',default=os.getenv('VOLLEYMOLE_API_BASE','https://api.openai.com/v1'))
    parser.add_argument('--model',default=os.getenv('VOLLEYMOLE_MODEL'),help='外部语义生成或多模态分析服务的模型 ID')
    parser.add_argument('--vision-model',default=os.getenv('VOLLEYMOLE_VISION_MODEL'),help='显式指定独立视觉评审模型；不自动切换到其他模型')
    parser.add_argument('--api-timeout',type=float,default=240)
    parser.add_argument('--llm-config',type=Path,default=ROOT/'llm_api.json',help='读取 llm 节点；rank 节点为文本 reranker，不用于生成剪辑单')
    parser.add_argument('--font',default=str(DEFAULT_FONT))
    parser.add_argument('--style',choices=['classic','lively'],default='lively',help='lively：生图插画、手写标题、5秒快切、慢回放与3秒标题转场；classic：原版')
    parser.add_argument('--art-theme',choices=THEME_IDS,default='default',help='lively 插画与配色套装；default 保留原版手绘')
    parser.add_argument('--title-template',choices=TEMPLATE_IDS,default='legacy',help='标题设计与文案语言；-zh 中文，-en 英文；legacy 保留原版')
    parser.add_argument('--transition-style',choices=STYLE_IDS,default='fade',help='动画转场材质与运动风格；fade 保留原版')
    parser.add_argument('--design-suite',choices=SUITE_IDS,default='custom',help='完整设计套装；优先于插画/标题/转场单项，custom 保留自由搭配')
    parser.add_argument('--design-language',choices=('zh','en'),default='zh',help='完整套装的文字语言，默认中文')
    parser.add_argument('--quality',choices=QUALITY_IDS,default=DEFAULT_QUALITY,help='成片画质，默认 1080p；720p 更快，1440p / 2160p 更精细')
    from .replay_stage import add_arguments
    add_arguments(parser)
    parser.add_argument('--stop-after',choices=['manifest','rank','replay','render'],default='render')
    parser.add_argument('--rerun-from',choices=['inference','analytics','tracking','rallies','previews','rank','render','verify'])
    return parser


def resolved_analysis_mode(args):
    mode=getattr(args,'analysis_mode','auto')
    return ('rallies' if args.collection=='highlights' else 'events') if mode=='auto' else mode


def validate_event_arguments(args, parser):
    if (getattr(args,'design_suite',None)==side_out.NAME and args.stop_after=='render'
            and not getattr(args,'list',False)):
        try:
            side_out.ledger()
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
        if ((args.venue_intro=='top10' and (args.collection!='highlights' or args.top_k!=10))
                or (args.venue_intro=='fun5' and args.collection!='bloopers')):
            parser.error('指定的场馆片头与榜单不匹配，双榜或其他数量请使用 --venue-intro auto')
    import math
    from .replay_stage import validate_arguments
    try:validate_arguments(args)
    except ValueError as exc:parser.error(str(exc))
    args.analysis_mode=resolved_analysis_mode(args)
    if args.analysis_mode=='rallies' and args.collection!='highlights':
        parser.error('完整回合流程仅支持精彩榜；趣味/双榜请使用 --analysis-mode events --ranker auto')
    if args.ranker=='rules' and args.analysis_mode=='events' and args.stop_after!='manifest':
        parser.error('事件理解需要 --ranker auto；本地规则剪辑请使用 --analysis-mode rallies --collection highlights')
    if not 0 < args.review_budget_fraction < 1:
        parser.error('review_budget_fraction 必须在 0 与 1 之间（不含端点）')
    if not 256<=getattr(args,'semantic_max_tokens',4096)<=16384:
        parser.error('semantic_max_tokens 必须在 256–16384 之间')
    frame_width=getattr(args,'semantic_frame_width',None)
    if frame_width is not None and not 64<=frame_width<=4096:
        parser.error('semantic_frame_width 必须在 64–4096 之间')
    for key in ('analysis_timeout','api_timeout','event_chunk_sec','coarse_fps','review_fps','max_review_sec'):
        if not math.isfinite(getattr(args,key)) or getattr(args,key)<=0: parser.error(f'{key} 必须是正有限数')
    if not 0<=args.event_overlap_sec<args.event_chunk_sec: parser.error('事件重叠必须小于块长且非负')
    if args.review_fps<args.coarse_fps: parser.error('复核采样率不能低于粗读')
    if args.no_sound_model and (args.sound_model or args.sound_labels or args.sound_thresholds):
        parser.error('--no-sound-model 不能与显式声音模型同时使用')
    if bool(args.sound_model)!=bool(args.sound_labels): parser.error('声音模型与类别文件须一起指定')
    if not args.no_sound_model and not args.sound_model and args.analysis_mode=='events' and args.ranker!='rules':
        model_root=selected_model_directory(args.models, root=ROOT)
        model=optional_model_path(model_root,'crowd-reaction')
        labels=model.with_suffix('.labels.json')
        if model.is_file() and labels.is_file():
            args.sound_model,args.sound_labels=model,labels
    if args.sound_model and (not args.sound_model.is_file() or not args.sound_labels.is_file()): parser.error('声音模型或类别文件不存在')
    if args.sound_thresholds and not args.sound_model:
        parser.error('--sound-thresholds 需要已配置的声音模型与类别文件')
    if args.sound_model and not args.sound_thresholds:
        thresholds=args.sound_model.with_suffix('.thresholds.json')
        if thresholds.is_file(): args.sound_thresholds=thresholds
    if args.sound_thresholds:
        from .audio_events import load_sound_thresholds
        try: load_sound_thresholds(args.sound_thresholds,args.sound_model,args.sound_labels)
        except (OSError,ValueError) as exc: parser.error(str(exc))
    if args.action_evidence and not args.action_evidence.is_file():parser.error('动作候选文件不存在')
    if args.action_evidence_dir and not args.action_evidence_dir.is_dir():parser.error('动作候选缓存目录不存在')
    if args.ranker=='rules' and args.collection!='highlights': parser.error('趣味集锦需要事件理解，请使用 --ranker auto')


def main(argv=None):
    invocation_begin=time.perf_counter()
    started_at=datetime.now(timezone.utc).isoformat()
    parser=argument_parser()
    args=parser.parse_args(argv)
    validate_event_arguments(args, parser)
    if args.style!='lively' and args.design_suite!='custom':
        parser.error('--design-suite 仅用于 --style lively')
    args.art_theme,args.title_template,args.transition_style=resolve_design(args.design_suite,args.design_language,args.art_theme,args.title_template,args.transition_style)
    if args.style!='lively' and args.art_theme!='default':
        parser.error('--art-theme 仅用于 --style lively')
    if args.style!='lively' and args.title_template!='legacy':
        parser.error('--title-template 仅用于 --style lively')
    if args.style!='lively' and args.transition_style!='fade':
        parser.error('--transition-style 仅用于 --style lively')
    if args.auxiliary_device and (not args.devices or args.auxiliary_device not in args.devices):
        parser.error('--auxiliary-device 必须属于 --devices')
    performance={'pipeline_depth':args.pipeline_depth,'auxiliary_device':args.auxiliary_device,'vball_engine':args.vball_engine}
    if (args.inference_mode!='shared' or args.evidence_cache or args.analytics_cache or args.tracking_cache) and (
            args.pipeline_depth!=1 or args.auxiliary_device or args.vball_engine!='ort'):
        parser.error('推理优化选项仅适用于共享新鲜推理/共享缓存')
    if args.devices and (args.device!='auto' or args.inference_mode!='shared' or
                         args.evidence_cache or args.analytics_cache or args.tracking_cache):
        parser.error('--devices 仅适用于共享推理，不能与 --device、independent 或显式证据导入同时使用')
    args.analytics_python=args.tracking_python=sys.executable
    registry=ModelRegistry(args.models)
    consolidated = bool(getattr(registry, 'consolidated', None))
    if (consolidated and args.analysis_mode == 'events' and args.ranker != 'rules'
            and args.stop_after != 'manifest' and not args.no_sound_model):
        sound_path = registry.target('crowd_reaction')
        if args.sound_model is None or args.sound_model.resolve() == sound_path:
            registry.verify(['crowd_reaction'])
            args.sound_model = sound_path
            args.sound_labels = args.sound_labels or sound_path.with_suffix('.labels.json')
            args.sound_thresholds = args.sound_thresholds or sound_path.with_suffix('.thresholds.json')
    if consolidated and not (args.evidence_cache or (args.analytics_cache and args.tracking_cache)):
        from .consolidated_inference import check_shared_options
        try:
            check_shared_options(args.inference_mode,args.devices,args.pipeline_depth,args.auxiliary_device,args.vball_engine)
        except ValueError as exc:
            parser.error(str(exc))
    os.environ['VOLLEYMOLE_MODELS']=str(registry.directory)
    suffix='_lively' if args.style=='lively' else ''
    render_stage='render'+suffix;verify_stage='verify'+suffix
    if args.llm_config.is_file():
        llm=read_json(args.llm_config).get('llm',{})
        if llm.get('provider') not in (None,'openai_compatible'):
            parser.error('当前只支持 openai_compatible 格式接口')
        args.api_base=llm.get('base_url',args.api_base)
        args.model=args.model or llm.get('model')
        args.vision_model=args.vision_model or llm.get('vision_model')
        if llm.get('api_key'):
            os.environ['VOLLEYMOLE_API_KEY']=llm['api_key']
    video=args.video.resolve()
    if not video.is_file():parser.error(f'找不到素材：{video}')
    directory=(args.output or ROOT/'runs'/f'{video.stem}-top{args.top_k}').resolve()
    directory.mkdir(parents=True,exist_ok=True)
    lock=(directory/'.lock').open('a')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:raise RuntimeError('该比赛目录已由另一个进程使用')
    config=read_json(APP/'defaults.json')
    if args.config:
        override=read_json(args.config)
        unknown=set(override)-set(config)
        if unknown:parser.error(f'未知配置项：{sorted(unknown)}')
        config['weights'].update(override.pop('weights',{}));config.update(override)
    for k in ('bin_sec','bridge_gap_sec','min_rally_sec','max_rally_sec','preview_limit','rally_duration_full_sec'):
        if not isinstance(config[k],(int,float)) or config[k]<=0:parser.error(f'{k} 必须为正数')
    from .events import DIMENSIONS, WEIGHTS, score_event, number
    if not number(config['rally_duration_full_sec'], .001, 3600):parser.error('rally_duration_full_sec 必须为有限正数')
    if not number(config['event_score_threshold'],0,100):parser.error('event_score_threshold 必须在 0–100')
    if not isinstance(config['event_weights'],dict) or set(config['event_weights'])!=set(WEIGHTS):parser.error('event_weights 必须包含双榜')
    if not isinstance(config['event_preferences'],dict) or set(config['event_preferences'])-set(WEIGHTS):parser.error('event_preferences 只能包含精彩榜和趣味榜')
    for collection in WEIGHTS:
        try:
            score_event({'dimensions':{k:{'value':None} for k in DIMENSIONS}},collection,
                config['event_weights'][collection],config['event_preferences'].get(collection))
        except ValueError as exc:parser.error(str(exc))
    meta=probe(video);meta['identity']=identity(video)
    code={str(p.relative_to(APP)):digest(p) for p in APP.glob('*.py')}
    stages=Stages(directory)
    def finish_timing(output=None):
        total=time.perf_counter()-invocation_begin
        reused=[r['stage'] for r in stages.current_run if r['status']=='reused']
        data={'started_at_utc':started_at,'finished_at_utc':datetime.now(timezone.utc).isoformat(),
              'style':args.style,'art_theme':args.art_theme,'title_template':args.title_template,'transition_style':args.transition_style,'design_suite':args.design_suite,'design_language':args.design_language,'source_duration_sec':meta['duration_sec'],'total_elapsed_sec':round(total,3),
              'quality':args.quality,'analysis_mode':args.analysis_mode,'output_quality':get_quality(args.quality).report(),
              'stages':stages.current_run,'reused_stages':reused,
              'preparation_and_bookkeeping_sec':round(max(0,total-sum(r['elapsed_sec'] for r in stages.current_run)),3),
              'output':str(output) if output else None,
              'scope_note':'本次命令墙钟耗时，包含输入检查、缓存校验、实际执行阶段及成片校验；不包含开发调试。复用的历史推理/API耗时不计入本次。',
              'upstream_modes':{name:read_json(directory/name/'provenance.json').get('mode','optional') for name in ('analytics','tracking') if (directory/name/'provenance.json').exists()}}
        if args.analysis_mode=='rallies' and any(r['stage']=='rank' for r in stages.current_run):
            decision=read_json(directory/'edit_decision.json')
            data.update(ranking_mode=decision.get('ranking_mode'),fallback=decision.get('fallback'))
        if (directory/'inference_cache.json').is_file() and any(r['stage']=='inference' for r in stages.current_run):
            cache=read_json(directory/'inference_cache.json')
            fresh='inference' not in reused and cache['cache_status']!='reused'
            data['analysis_cache']={'fresh_inference_this_command':fresh,'fingerprint':cache['fingerprint'],
                'historical_inference_sec':cache['historical_inference_telemetry']['wall_sec'],
                'note':'Historical inference time is informational and excluded from this command when reused.'}
        if output:
            rendered=read_json(directory/f'render_report{suffix}.json')
            data['output_duration_sec']=rendered['expected_duration_sec']
            if render_stage not in reused:data['render_breakdown_sec']=rendered.get('render_timing_sec')
        if discovery is not None and (directory/'event_timeline.json').is_file():
            event_report=read_json(directory/'event_timeline.json')
            data['event_analysis']={k:event_report[k] for k in ('coarse_status','coarse_chunks','coarse_completed','review_completed','budget_sec','elapsed_sec','deadline_reached',
                'analysis_status','budget_scope','phase_timing')}
            if (directory/'collections_report.json').is_file():
                data['collections']=read_json(directory/'collections_report.json')['collections']
        tag=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        save_json(directory/'timings'/f'{tag}-{args.style}.json',data)
        save_json(directory/'timing_latest.json',data)
        if output and render_stage not in reused:save_json(directory/f'timing{suffix}.json',data)
        print(f'本次命令耗时：{total:.2f} 秒；复用阶段：{", ".join(reused) or "无"}',flush=True)
        lock.close()
    if args.rerun_from:
        order=['inference','analytics','tracking','rallies','previews','rank',render_stage,verify_stage]
        target={'render':render_stage,'verify':verify_stage}.get(args.rerun_from,args.rerun_from)
        if target in ('analytics','tracking') and args.inference_mode=='shared':
            target='inference'
        for name in order[order.index(target):]:
            stages.data['stages'].pop(name,None)
        save_json(stages.path,stages.data)
    cached={k:args.evidence_cache.resolve()/k for k in ('analytics','tracking')} if args.evidence_cache else {}
    analytics_cache=args.analytics_cache or cached.get('analytics')
    tracking_cache=args.tracking_cache or cached.get('tracking')
    generated_actions = (consolidated and not analytics_cache and
                         not args.action_evidence and not args.action_evidence_dir)
    if generated_actions:
        args.action_evidence = directory/'action-evidence.json'
    elif consolidated and analytics_cache and not args.action_evidence and not args.action_evidence_dir:
        from .adapters import cached_action_evidence
        origin = Path(analytics_cache).resolve()
        args.action_evidence = cached_action_evidence(origin, meta)
        if not args.action_evidence and (origin.name == 'analytics' or
                (tracking_cache and origin.parent == Path(tracking_cache).resolve().parent)):
            args.action_evidence = cached_action_evidence(origin.parent, meta)
    from .replay_stage import config_from as replay_config
    save_json(directory/'run_config.json',{'video':str(video),'top_k':args.top_k,
              'style':args.style,'template':args.template_snapshot,
              **side_out.config_from(args),
              **replay_config(args),
              'quality':args.quality,'collection':args.collection,'analysis_mode':args.analysis_mode,
              'analysis_timeout':args.analysis_timeout,'review_budget_fraction':args.review_budget_fraction,
              'budget_scope':'per_source','vision_model':args.vision_model,'model':args.model,
              'semantic_modality':args.semantic_modality,
              'semantic_reasoning_effort':args.semantic_reasoning_effort,
              'semantic_max_tokens':args.semantic_max_tokens,'semantic_frame_width':args.semantic_frame_width,
              'sound_model':str(args.sound_model) if args.sound_model else None,
              'sound_model_id':installed_model_id('crowd-reaction',args.sound_model,digest(args.sound_model)) if args.sound_model else None,
              'sound_labels':str(args.sound_labels) if args.sound_labels else None,'sound_device':args.sound_device,
              'sound_thresholds':str(args.sound_thresholds) if args.sound_thresholds else None,
              'action_evidence':str(args.action_evidence) if args.action_evidence else None,
              'action_evidence_dir':str(args.action_evidence_dir) if args.action_evidence_dir else None,
              'analytics_cache':str(analytics_cache) if analytics_cache else None,'tracking_cache':str(tracking_cache) if tracking_cache else None,
              'device':args.device,'devices':args.devices,'config':config,'code':code,'inference_mode':args.inference_mode,
              'models':str(registry.directory),'analysis_cache_dir':str(args.analysis_cache_dir),
              'performance':performance,'preview_scope':args.preview_scope,
              'preview_workers':args.preview_workers,'render_workers':args.render_workers,'art_theme':args.art_theme,'title_template':args.title_template,'transition_style':args.transition_style,'design_suite':args.design_suite,'design_language':args.design_language})
    def cache_sig(path, files):
        return [identity(Path(path)/f) for f in files] if path else None
    discovery = None
    frame_cache = args.event_frame_cache
    needs_discovery = args.analysis_mode == 'events' and args.ranker != 'rules' and args.stop_after != 'manifest'
    if needs_discovery:
        from .event_pipeline import Discovery
        if args.inference_mode=='shared' and not analytics_cache and not tracking_cache and (args.model or args.vision_model) and (os.getenv('VOLLEYMOLE_API_KEY') or os.getenv('OPENAI_API_KEY')):
            frame_cache = directory/'event_frames'
            save_json(frame_cache/'status.json', {'status':'pending'})
        if not generated_actions:
            discovery = Discovery(meta, directory, args, frame_cache=frame_cache)
            print('[events] 全场分块粗读与本地推理并行启动', flush=True)
    try:
        if args.inference_mode=='shared' and not analytics_cache and not tracking_cache:
            signature=inference_signature(meta['identity'],registry,args.device,args.devices,performance)
            force=args.no_analysis_cache or args.rerun_from in ('inference','analytics','tracking')
            if force:stages.data['stages'].pop('inference',None)
            try:
                result=stages.execute('inference',signature,lambda:ingest_shared(video,directory,registry,signature,args.analysis_cache_dir,force,frame_cache,args.review_fps))
            finally:
                if frame_cache:
                    status_path = frame_cache/'status.json'
                    if not status_path.is_file() or read_json(status_path)['status'] != 'complete':
                        save_json(status_path, {'status':'unavailable'})
            analytics,tracking=(result[k] for k in ('analytics','tracking'))
        else:
            analytics=stages.execute('analytics',{'source':meta['identity'],'cache':cache_sig(analytics_cache,['summary.json','detections.jsonl']),
                                'worker':code,'models':registry.entries,'adapter':code['adapters.py'],'python':args.analytics_python,'device':args.device},
                                lambda:ingest_analytics(video,directory,analytics_cache,args.analytics_python,args.device))
            tracking=stages.execute('tracking',{'source':meta['identity'],'cache':cache_sig(tracking_cache,['ball.csv','source_pts.csv','provenance.json']),
                               'adapter':code,'models':registry.entries,'python':args.tracking_python,'device':args.device},
                               lambda:ingest_tracking(video,directory,tracking_cache,args.tracking_python,args.device))
        def make_manifest():
            data,files=build_manifest(meta,analytics,tracking,directory/'tracking/source_pts.csv',directory,config,
                                     {k:read_json(directory/k/'provenance.json') for k in ('analytics','tracking')},
                                     selection_mode=args.analysis_mode)
            return str(directory/'match_manifest.json'),files
        manifest_path=stages.execute('rallies',{'analytics':digest(analytics),'tracking':digest(tracking),'pts':digest(directory/'tracking/source_pts.csv'),
                                    'config':config,'code':code['rally.py'],'selection_mode':args.analysis_mode,
                                    'evidence_code':code['rally_evidence.py'],'source':meta},make_manifest)
        if args.stop_after=='manifest':finish_timing();return
        manifest=read_json(manifest_path)
        if needs_discovery and generated_actions:
            discovery = Discovery(meta, directory, args, frame_cache=frame_cache)
    except BaseException:
        if discovery is not None: discovery.close()
        lock.close()
        raise
    if discovery is not None:
        from .event_pipeline import complete_collections
        timeline = discovery.finish(manifest)
        complete_collections(args, manifest, timeline, directory)
        finish_timing()
        return
    preview_ids=[r['rally_id'] for r in manifest['rallies']]
    if args.preview_scope=='needed':
        candidates=shortlist(manifest,args.top_k)
        if args.ranker=='rules':
            # Pure deterministic selection, before strict file validation in rank().
            preview_ids=[r['rally_id'] for r in rule_decision(candidates,args.top_k)['selected']]
        else:
            preview_ids=[r['rally_id'] for r in candidates]
    def make_previews():
        run([args.tracking_python,'-m','volleymole.media_worker','previews','--run',directory,
             '--workers',args.preview_workers,'--rally-ids',*preview_ids],directory/'previews.log')
        index=read_json(directory/'previews/index.json')
        return str(directory/'previews/index.json'),[directory/'previews/index.json']+[directory/p for p in index['files']]
    preview_signature={'source':meta['identity'],'samples':[(r['preview_times_sec'],r['preview_frames']) for r in manifest['rallies'] if r['rally_id'] in preview_ids],
                       'code':functions_digest(APP/'media_worker.py',{'previews','frame_at'})}
    stages.execute('previews',preview_signature,make_previews)
    decision=stages.execute('rank',{'manifest':digest(manifest_path),'k':args.top_k,'ranker':args.ranker,
                            'analysis_mode':args.analysis_mode,
                            'model':args.model,'endpoint':args.api_base,'has_key':bool(os.getenv('VOLLEYMOLE_API_KEY') or os.getenv('OPENAI_API_KEY')),
                            'code':code['ranker.py'],'schema':code['schemas.py'],'semantic':code['semantic.py'],'vision_model':args.vision_model,
                            'prompt':digest(APP/'prompts/rank_top_plays.md'),'vision_prompt':digest(APP/'prompts/review_frames.md')},
                            lambda:rank(manifest,directory,args.top_k,args.ranker,args.api_base,args.model,args.api_timeout,args.vision_model))
    if args.stop_after=='rank':finish_timing();return
    from .replay_stage import run_review
    replay_report=run_review(directory,args)
    if args.stop_after=='replay':finish_timing();return
    def make_video():
        run([args.tracking_python,'-m','volleymole.media_worker','render','--run',directory,'--font',args.font,'--style',args.style,
             '--workers',args.render_workers,'--art-theme',args.art_theme,'--title-template',args.title_template,'--transition-style',args.transition_style,
             '--design-suite',args.design_suite,'--design-language',args.design_language,'--quality',args.quality],directory/f'render{suffix}.log')
        report=read_json(directory/f'render_report{suffix}.json')
        return report['output'],[report['output'],directory/f'render_report{suffix}.json']+[c['path'] for c in report.get('segments',report['clips'])]
    if args.style=='lively':prepare_brand()
    output=stages.execute(render_stage,{'decision':digest(decision),'manifest':digest(manifest_path),'code':code['media_worker.py'],
                          **side_out.config_from(args),
                          'replay_review':digest(directory/'replay_reviews.json'),
                          'render_workers':args.render_workers,'art_theme':args.art_theme,'title_template':args.title_template,'transition_style':args.transition_style,
                          'design_suite':args.design_suite,'design_language':args.design_language,
                          'quality':args.quality,'quality_code':digest(APP/'quality.py'),
                          'replays':args.replays,'replay_speed':args.replay_speed,
                          'sources_code':digest(APP/'sources.py'),
                          'presentation':code['presentation.py'],'replay':code['replay.py'],'camera':code['camera.py'],'style':args.style,
                          'illustrated':code['illustrated.py'],
                          'assets':[identity(p) for p in asset_paths(args.art_theme,args.title_template,args.transition_style,args.design_suite)] if args.style=='lively' else [],
                          'schema':code['schemas.py'],'fonts':font_fingerprint(args.font)},make_video)
    stages.execute(verify_stage,{'output':digest(output),'decision':digest(decision),'report':digest(directory/f'render_report{suffix}.json'),
                             'replay_review':digest(directory/'replay_reviews.json'),
                             'code':code['run_match.py'],'alignment':code['check_alignment.py'],
                             'manifest':digest(manifest_path),'replay':code['replay.py'],'presentation':code['presentation.py'],
                             'sources_code':digest(APP/'sources.py'),
                             'fonts':font_fingerprint(args.font),
                             'title_cards':digest(APP/'check_title_cards.py') if args.style=='lively' else None},
                   lambda:verify(directory,args.top_k,args.style,args.tracking_python))
    from .narration import prepare_if_enabled
    prepare_if_enabled(directory)
    finish_timing(output)
    print(f'VolleyMole 成片：{output}',flush=True)


def verify_argument_parser():
    parser=argparse.ArgumentParser(description='Verify rendered output against source picture/audio')
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--style',choices=['classic','lively'],default='lively')
    return parser


def verify_cli(argv=None):
    parser=verify_argument_parser()
    args=parser.parse_args(argv)
    directory=args.run.resolve()
    k=len(read_json(directory/'edit_decision.json')['selected'])
    verify(directory,k,args.style,sys.executable)
    print('All output checks passed')


if __name__=='__main__':
    try:main()
    except (ValueError,RuntimeError,OSError,KeyError) as exc:
        print(f'VolleyMole: {exc}',file=sys.stderr);sys.exit(1)

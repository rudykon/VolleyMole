"""Evidence-bound scripts, expressive local TTS and complete-sentence mixing.

Preparing a script uses local reports only. It never invents play descriptions or
calls a service. Synthesis runs in an explicitly selected optional TTS runtime.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys

from .common import APP, digest, read_json, save_json
from .editorial_profiles import PHASES, narration_settings, performance_direction


def key(value):
    return hashlib.sha256(json.dumps(value,ensure_ascii=False,sort_keys=True,allow_nan=False).encode()).hexdigest()


def local_path(value, directory):
    path=Path(value).expanduser()
    return (path if path.is_absolute() else directory/path).resolve()


def evidence(item):
    return {k:item.get(k,'') for k in ('rally_id','title','reason')}


def context(directory):
    directory=Path(directory).resolve()
    report_path=directory/'render_report_lively.json'
    report=read_json(report_path)
    decision_path=directory/'edit_decision.json'
    decision=read_json(decision_path)
    video=local_path(report['output'],directory)
    duration=float(report['expected_duration_sec'])
    if not video.is_file() or not math.isfinite(duration) or duration<=0 or not report.get('segments'):
        raise ValueError('需要已经导出的 lively 成片、剪辑单与完整时间轴')
    return directory,report_path,report,decision_path,decision,video,duration


def prepare(directory, template=None, output=None):
    from .templates import load_template
    directory,report_path,report,decision_path,decision,video,duration=context(directory)
    config=read_json(directory/'run_config.json') if (directory/'run_config.json').is_file() else {}
    document=load_template(template) if template else config.get('template') or {}
    settings=narration_settings(document.get('narration'))
    if not settings['enabled']:
        raise ValueError('此模板关闭了解说；请使用启用 narration 的模板')
    collection=decision.get('collection','highlights')
    if collection not in ('highlights','bloopers'):
        raise ValueError('解说计划须对应一个精彩榜或趣味榜')
    binding={'source_video':str(video),'source_sha256':digest(video),
             'report_path':str(report_path),'report_sha256':digest(report_path),
             'decision_path':str(decision_path),'decision_sha256':digest(decision_path)}
    folder=Path(output).resolve() if output else directory/'narration'/key({**binding,'settings':settings})[:12]
    target=folder/'narration_plan.json'
    if target.exists():
        previous=read_json(target)
        if any(previous.get(k)!=v for k,v in binding.items()) or previous.get('settings')!=settings:
            raise ValueError('已有文案对应不同成片或配置；请指定新的 --output 目录')
        save_json(directory/'narration/latest.json',{'plan':str(target),'status':previous.get('status','draft')})
        return target  # Never replace edited or reviewed sentences on a rerun.
    items={i['rank']:i for i in decision['selected']}
    clips={i['rank']:i for i in report['clips']}
    cues=[]
    def add(phase,segments,start,end,rank=None,preferred=None):
        if end-start<.5:return
        item=items.get(rank)
        cues.append({'id':f'{collection}-{rank or 0:02d}-{phase}', 'phase':phase,'rank':rank,
            'segment_indexes':[s['index'] for s in segments],
            'window_start_sec':round(start,6),'window_end_sec':round(end,6),
            'preferred_start_sec':round(start if preferred is None else max(start,min(preferred,end-.3)),6),
            'evidence':evidence(item) if item else {}, 'text':'','direction':'','reviewed':False})
    teasers=[s for s in report['segments'] if s['kind'] in ('teaser','intro')]
    if teasers:
        add('intro',teasers,teasers[0]['timeline_start_sec']+.15,teasers[-1]['timeline_end_sec']-.2)
    for s in report['segments']:
        a,b=s['timeline_start_sec']+.15,s['timeline_end_sec']-.2
        rank=s.get('rank',s.get('next_rank'))
        if s['kind']=='transition':add('title',[s],a,b,rank)
        elif s['kind']=='replay':add('replay',[s],a,b,rank)
        elif s['kind']=='rally':
            clip=clips[rank]
            replay=next((r for r in report['segments'] if r['kind']=='replay' and r.get('rank')==rank),{})
            peak=replay.get('peak_sec',clip.get('peak_sec'))
            action=(s['timeline_start_sec']+float(peak)-s['source_start_sec']-1.2
                    if peak is not None else a+(b-a)*.55)
            action=max(a,min(action,b-1))
            if action-a>7:
                split=min(a+4,action-.3)
                add('setup',[s],a,split,rank)
                a=split+settings['gap_sec']
            add('action',[s],a,b,rank,action)
    plan={'version':1,'status':'draft','collection':collection,'settings':settings,
          **binding,'duration_sec':duration,'cues':cues}
    save_json(target,plan)
    brief=(APP/'prompts/narration.md').read_text()
    (folder/'文案与配音要求.md').write_text(brief+'\n\n当前模板参数：\n```json\n'
        +json.dumps(settings,ensure_ascii=False,indent=2)+'\n```\n',encoding='utf-8')
    save_json(directory/'narration/latest.json',{'plan':str(target),'status':'draft'})
    return target


def prepare_if_enabled(directory):
    path=Path(directory)/'run_config.json'
    config=read_json(path) if path.is_file() else {}
    settings=(config.get('template') or {}).get('narration',{})
    if settings.get('enabled') and config.get('style','lively')=='lively':
        path=prepare(directory)
        print(f'解说文案待填写与逐句核对：{path}',flush=True)
        return path
    return None


def finite(value,name):
    if type(value) not in (int,float) or not math.isfinite(value):
        raise ValueError(f'{name} 必须是有限数')
    return float(value)


def validate_plan(path):
    path=Path(path).resolve();plan=read_json(path)
    if type(plan.get('version')) is not int or plan['version']!=1:
        raise ValueError('不支持的解说计划版本')
    saved=plan.get('settings')
    settings=narration_settings(saved)
    # Plans saved before selectable delivery must still match their original WAVs.
    if 'delivery' not in (saved or {}):
        settings['delivery']='standard'
        settings['speaker']=(saved or {}).get('speaker','Dylan')
    if not settings['enabled']:raise ValueError('解说已关闭')
    for name in ('source','report','decision'):
        field='source_video' if name=='source' else name+'_path'
        file=local_path(plan[field],path.parent)
        if not file.is_file() or digest(file)!=plan[name+'_sha256']:
            raise ValueError(f'{name} 已变化；请针对当前成片重新生成或核对计划')
        plan[field]=str(file)
    report=read_json(plan['report_path']);decision=read_json(plan['decision_path'])
    if local_path(report['output'],Path(plan['report_path']).parent)!=Path(plan['source_video']):
        raise ValueError('计划中的视频与渲染报告不一致')
    duration=finite(plan.get('duration_sec'),'duration_sec')
    if abs(duration-float(report['expected_duration_sec']))>1e-5:raise ValueError('成片时长不一致')
    collection=plan.get('collection')
    if collection not in ('highlights','bloopers') or collection!=decision.get('collection','highlights'):
        raise ValueError('解说榜单与剪辑单不一致')
    segments={s['index']:s for s in report['segments']}
    items={i['rank']:i for i in decision['selected']}
    cues=plan.get('cues')
    if not isinstance(cues,list) or not 1<=len(cues)<=200:raise ValueError('解说须有 1–200 个完整短句')
    ids=set()
    for cue in cues:
        cid=cue.get('id')
        if not isinstance(cid,str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,100}',cid) or cid in ids:
            raise ValueError('解说 id 须唯一且仅含字母、数字、连字符、下划线')
        ids.add(cid)
        if cue.get('reviewed') is not True:raise ValueError(f'{cid} 尚未逐句核对')
        if not isinstance(cue.get('text'),str) or not 1<=len(cue['text'].strip())<=160:
            raise ValueError(f'{cid} 需要 1–160 字的朗读正文')
        if not isinstance(cue.get('direction',''),str) or len(cue.get('direction',''))>500:
            raise ValueError(f'{cid} 表演提示过长或类型错误')
        phase=cue.get('phase')
        if phase not in PHASES:raise ValueError(f'{cid} 环节无效')
        refs=cue.get('segment_indexes')
        if not isinstance(refs,list) or not refs or any(type(i) is not int or i not in segments for i in refs):
            raise ValueError(f'{cid} 缺少有效的片段对应关系')
        if len(set(refs))!=len(refs) or refs!=list(range(min(refs),max(refs)+1)):
            raise ValueError(f'{cid} 对应片段须连续且不重复')
        expected={'intro':'teaser','title':'transition','setup':'rally','action':'rally','replay':'replay'}[phase]
        if phase=='intro' and len(refs)==1 and segments[refs[0]]['kind']=='intro':
            expected='intro'
        if any(segments[i]['kind']!=expected for i in refs) or (phase!='intro' and len(refs)!=1):
            raise ValueError(f'{cid} 不能跨回合或使用错误的片段类型')
        rank=cue.get('rank')
        if phase=='intro':
            if rank is not None or cue.get('evidence')!={}:raise ValueError('开场不能伪造逐球依据')
        elif (type(rank) is not int or rank not in items
              or cue.get('evidence')!=evidence(items[rank])
              or any(segments[i].get('rank',segments[i].get('next_rank'))!=rank for i in refs)):
            raise ValueError(f'{cid} 的名次、事实依据或片段不一致')
        a=finite(cue.get('window_start_sec'),cid+' start');b=finite(cue.get('window_end_sec'),cid+' end')
        preferred=finite(cue.get('preferred_start_sec',a),cid+' preferred')
        if not (0<=a<b<=duration and a<=preferred<b
                and a>=segments[refs[0]]['timeline_start_sec']-1e-6
                and b<=segments[refs[-1]]['timeline_end_sec']+1e-6):
            raise ValueError(f'{cid} 超出对应片段，可能提前泄露结果或截断尾句')
    cues.sort(key=lambda c:c['window_start_sec'])
    for left,right in zip(cues,cues[1:]):
        if left['window_end_sec']+settings['gap_sec']>right['window_start_sec']+1e-6:
            raise ValueError(f'{left["id"]} 与 {right["id"]} 的窗口重叠或停顿不足')
    return {**plan,'settings':settings,'cues':cues}


def speech_input(plan,cue):
    settings=plan['settings']
    return {'text':cue['text'],'speaker':settings['speaker'],'language':settings['language'],
            'instruct':performance_direction(plan['collection'],cue['phase'],cue.get('direction',''),
                                             delivery=settings.get('delivery','standard'))}


def synthesize(plan_path,model_path,tts_python=None,device='cuda:0',seed=17):
    validate_plan(plan_path)  # Fail before loading a model or launching a runtime.
    model_path=Path(model_path).expanduser().resolve()
    if not model_path.is_dir():raise ValueError('需要已安装的本地 Qwen3-TTS CustomVoice 模型目录')
    env={**os.environ,'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1',
         'PYTHONPATH':str(APP.parent)+os.pathsep+os.environ.get('PYTHONPATH','')}
    try:
        subprocess.run([str(tts_python or sys.executable),'-m','volleymole.narration_tts',
            '--plan',str(Path(plan_path).resolve()),'--model-path',str(model_path),
            '--device',device,'--seed',str(seed)],env=env,check=True)
    except subprocess.CalledProcessError as exc:
        raise RuntimeError('本地语音合成失败，请查看上方原因；已完成的句子可在重试时复用') from exc


def argument_parser():
    parser=argparse.ArgumentParser(description='激情且幽默的逐句解说：文案计划、本地情绪合成、保留原声混音')
    commands=parser.add_subparsers(dest='command',required=True)
    prep=commands.add_parser('prepare',help='从已导出的成片时间轴生成文案草稿和写作要求')
    prep.add_argument('--run',type=Path,required=True,help='含渲染报告与剪辑单的运行目录')
    prep.add_argument('--template',help='默认读取运行模板；可指定 sumi 等模板')
    prep.add_argument('--output',type=Path,help='文案工作目录；默认运行目录下按成片版本保存')
    for name in ('validate','synthesize','render','run'):
        command=commands.add_parser(name,help={'validate':'核对脚本、事实引用与时间窗',
            'synthesize':'在本地合成完整语音','render':'用已合成语音混音并导出字幕',
            'run':'本地合成、完整句适配与混音'}[name])
        command.add_argument('--plan',type=Path,required=True,help='已填写并核对的 narration_plan.json')
        if name in ('synthesize','run'):
            command.add_argument('--model-path',type=Path,required=True,help='本地 Qwen3-TTS CustomVoice 模型目录')
            command.add_argument('--tts-python',type=Path,help='安装了 qwen-tts 的 Python；默认当前解释器')
            command.add_argument('--device',default='cuda:0',help='本地语音计算设备，如 cuda:1 或 cpu')
            command.add_argument('--seed',type=int,default=17,help='逐句采样种子')
        if name in ('render','run'):
            command.add_argument('--output',type=Path,required=True,help='项目输出目录中的新 MP4 文件')
    return parser


def main(argv=None):
    args=argument_parser().parse_args(argv)
    if args.command=='prepare':print(prepare(args.run,args.template,args.output));return
    plan=validate_plan(args.plan)
    if args.command=='validate':print(f'文案与时间窗校验通过：{len(plan["cues"])} 句；仍需试听合成音频');return
    if args.command in ('render','run'):
        if args.output.suffix.lower()!='.mp4':raise ValueError('解说成片使用 .mp4 输出')
        if args.output.exists():raise FileExistsError(f'输出已存在，未覆盖：{args.output}')
    if args.command in ('synthesize','run'):
        synthesize(args.plan,args.model_path,args.tts_python,args.device,args.seed)
    if args.command in ('render','run'):
        from .narration_audio import render
        print(render(args.plan,args.output))


if __name__=='__main__':main()

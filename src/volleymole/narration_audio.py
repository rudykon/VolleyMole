"""Fit complete emotional narration and mix it without re-encoding pictures."""
import math
from pathlib import Path
import re
import subprocess
import tempfile
import wave

import numpy as np

from .common import digest, read_json, save_json
from .editorial_profiles import COURTSIDE_TEMPO
from .meme_audio import RATE, decode_audio, media_info, mix_cue, video_signature
from .narration import key, speech_input, validate_plan


def decode(path):
    raw=subprocess.check_output(['ffmpeg','-v','error','-nostdin','-i',str(path),
        '-map','0:a:0','-ar',str(RATE),'-ac','2','-f','f32le','-'])
    sound=np.frombuffer(raw,dtype='<f4').reshape(-1,2).copy()
    if not len(sound) or not np.isfinite(sound).all():raise ValueError('语音波形为空或非有限数')
    return sound


def write_wav(path,sound):
    if not np.isfinite(sound).all() or np.max(np.abs(sound))>=1:
        raise ValueError('语音波形发生削波')
    with wave.open(str(path),'wb') as stream:
        stream.setparams((2,2,RATE,0,'NONE','not compressed'))
        stream.writeframes((sound*32767).round().astype('<i2').tobytes())


def shorten_pauses(sound,keep_sec):
    """Join only the quiet middle of internal pauses, away from consonants."""
    block=RATE//100
    frames=sound[:len(sound)//block*block].reshape(-1,block,2)
    quiet=np.max(np.abs(frames),axis=(1,2)) < np.max(np.abs(sound))*.004
    edges=np.flatnonzero(np.diff(np.r_[False,quiet,False])).reshape(-1,2)
    keep=round(keep_sec*RATE)
    fade=round(.005*RATE)
    ramp=np.linspace(0,1,fade,dtype=sound.dtype)[:,None]
    chunks=[]
    cursor=0
    for first,last in edges:
        if first==0 or last==len(frames) or (last-first)*block<=keep+fade:
            continue
        left=first*block+keep//2
        right=last*block-(keep-keep//2)
        chunks.append(sound[cursor:left])
        chunks.append(sound[left:left+fade]*(1-ramp)+sound[right:right+fade]*ramp)
        cursor=right+fade
    return np.concatenate([*chunks,sound[cursor:]]) if chunks else sound


def fit_sentence(sound,window,max_tempo,*,preferred_tempo=1.,pause_sec=None):
    """Remove boundary silence, retain breathing room and reject clipped speech."""
    peak=float(np.max(np.abs(sound)))
    active=np.flatnonzero(np.max(np.abs(sound),axis=1)>max(1e-5,peak*.001))
    if len(active)<RATE*.1:raise ValueError('语音为空或近乎静音')
    start=max(0,int(active[0])-round(.05*RATE))
    end=min(len(sound),int(active[-1])+round(.12*RATE))
    sound=sound[start:end].copy();before=len(sound)/RATE
    if pause_sec is not None:
        sound=shorten_pauses(sound,pause_sec)
    duration=len(sound)/RATE
    tempo=max(1.,min(preferred_tempo,max_tempo),duration/max(.001,window-.04))
    if tempo>max_tempo+1e-8:
        raise ValueError(f'整句需加速至 {tempo:.2f} 倍才能放入 {window:.2f} 秒，请缩短文案；未裁断语音')
    # TTS can overshoot full scale. Preserve the sentence, with modest headroom.
    sound*=min(1.,10**(-3/20)/max(float(np.max(np.abs(sound))),1e-12))
    if tempo>1:
        data=subprocess.check_output(['ffmpeg','-v','error','-nostdin','-f','f32le',
            '-ar',str(RATE),'-ac','2','-i','pipe:0','-af',f'atempo={tempo:.9f}',
            '-f','f32le','-'],input=sound.astype('<f4').tobytes())
        sound=np.frombuffer(data,dtype='<f4').reshape(-1,2).copy()
    if len(sound)/RATE>window:raise ValueError('整句仍超出窗口，请缩短文案；未裁断语音')
    ramp=min(round(.008*RATE),len(sound)//3)
    sound[:ramp]*=np.linspace(0,1,ramp)[:,None]
    sound[-ramp:]*=np.linspace(1,0,ramp)[:,None]
    return sound,{'original_duration_sec':before,'tempo_factor':tempo,'trim_start_sec':start/RATE,
                  'pause_reduction_sec':round(before-duration,6)}


def timed_cues(plan,folder):
    fitted=folder/'fitted';fitted.mkdir(exist_ok=True)
    result=[]
    settings=plan['settings']
    tempos=COURTSIDE_TEMPO[plan['collection']] if settings.get('delivery')=='courtside' else {}
    action_pause=.14 if plan['collection']=='highlights' else .26
    for cue in plan['cues']:
        raw=folder/'raw'/(cue['id']+'.wav')
        if not raw.is_file() or not raw.with_suffix('.json').is_file():
            raise ValueError(f'缺少 {cue["id"]} 的合成语音，请先运行 narrate synthesize')
        meta=read_json(raw.with_suffix('.json'))
        if meta.get('input_key')!=key(speech_input(plan,cue)) or meta.get('audio_sha256')!=digest(raw):
            raise ValueError(f'{cue["id"]} 文案、表演要求或音频已变化，请重新合成')
        try:
            sound,stats=fit_sentence(decode(raw),cue['window_end_sec']-cue['window_start_sec'],
                                     settings['max_tempo'],preferred_tempo=tempos.get(cue['phase'],1.),
                                     pause_sec=action_pause if tempos and cue['phase']=='action' else None)
        except ValueError as exc:raise ValueError(f'{cue["id"]}: {exc}') from exc
        path=fitted/(cue['id']+'.wav');write_wav(path,sound)
        length=len(sound)/RATE
        at=max(cue['window_start_sec'],min(cue.get('preferred_start_sec',cue['window_start_sec']),cue['window_end_sec']-length))
        result.append({**cue,**stats,'asset':str(path),'asset_sha256':digest(path),
            'at_sec':at,'end_sec':at+length,'duration_sec':length,
            'rms_db':settings['action_rms_db'] if cue['phase']=='action' else settings['rms_db'],
            'duck_db':settings['duck_db'],'synthesis':meta})
    for a,b in zip(result,result[1:]):
        if a['end_sec']+settings['gap_sec']>b['at_sec']+1e-6:raise ValueError('语句重叠或缺少停顿')
    return result


def timestamp(seconds,separator=','):
    ms=round(seconds*1000);h,ms=divmod(ms,3600000);m,ms=divmod(ms,60000);s,ms=divmod(ms,1000)
    return f'{h:02d}:{m:02d}:{s:02d}{separator}{ms:03d}'


def render(plan_path,output):
    plan_path=Path(plan_path).resolve();output=Path(output).resolve()
    if output.suffix.lower()!='.mp4':raise ValueError('解说成片使用 .mp4 输出')
    if output.exists():raise FileExistsError(f'输出已存在，未覆盖：{output}')
    plan=validate_plan(plan_path);source=Path(plan['source_video'])
    cues=timed_cues(plan,plan_path.parent)
    signature=video_signature(source)
    samples=round(plan['duration_sec']*RATE)
    output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.narration-',dir=output.parent) as tmp:
        tmp=Path(tmp);pcm=tmp/'mix.f32'
        decode_audio(source,pcm,samples=samples)
        if pcm.stat().st_size!=samples*2*4:raise ValueError('原声解码长度不正确')
        bed=np.memmap(pcm,mode='r+',dtype='<f4',shape=(samples,2))
        original_peak=float(np.max(np.abs(bed)))
        gain=min(1.,10**(-2/20)/max(original_peak,1e-12));bed*=gain
        for cue in cues:
            sound=decode(cue['asset']);a=round(cue['at_sec']*RATE);b=a+len(sound)
            if not 0<=a<b<=samples:raise ValueError(f'{cue["id"]} 超出成片')
            mixed,stats=mix_cue(bed[a:b].copy(),sound,cue['rms_db'],cue['duck_db'])
            bed[a:b]=mixed;cue['mix']=stats
        peak=float(np.max(np.abs(bed)))
        if not np.isfinite(bed).all() or peak>=1:raise ValueError('混音削波或存在无效采样')
        bed.flush();del bed
        candidate=tmp/'narrated.mp4'
        subprocess.run(['ffmpeg','-v','error','-nostdin','-y','-i',str(source),
            '-f','f32le','-ar',str(RATE),'-ac','2','-i',str(pcm),'-map','0:v:0','-map','1:a:0',
            '-map_metadata','0','-c:v','copy','-c:a','aac','-b:a','192k',
            '-metadata:s:a:0','language=zho','-movflags','+faststart',str(candidate)],check=True)
        if video_signature(candidate)!=signature:raise ValueError('混音改变了画面或视频时间戳')
        streams=media_info(candidate)['streams']
        v=next(s for s in streams if s['codec_type']=='video');a=next(s for s in streams if s['codec_type']=='audio')
        delta=abs(float(v['duration'])-float(a['duration']))
        if delta>.04:raise ValueError('音画结尾未对齐')
        subprocess.run(['ffmpeg','-v','error','-xerror','-threads','2','-i',str(candidate),
            '-map','0:v:0','-map','0:a:0','-f','null','-'],check=True)
        loudness=subprocess.run(['ffmpeg','-hide_banner','-nostats','-i',str(candidate),
            '-vn','-af','ebur128=peak=true','-f','null','-'],capture_output=True,text=True,check=True)
        values=re.findall(r'Peak:\s*(-?\d+(?:\.\d+)?)\s*dBFS',loudness.stderr)
        if not values or float(values[-1])>=0:raise ValueError('AAC 真峰值检查失败，请降低配音音量')
        report={'status':'passed','source_video':str(source),'source_sha256':plan['source_sha256'],
            'output':str(output),'output_sha256':digest(candidate),'plan':str(plan_path),
            'plan_sha256':digest(plan_path),'settings':plan['settings'],'video_signature':signature,
            'video_and_timestamps_unchanged':True,'full_decode':'passed','sentence_truncation':False,
            'true_peak_dbfs':float(values[-1]),'audio_video_end_delta_sec':delta,
            'source_gain_db':20*math.log10(gain),'cue_count':len(cues),'cues':cues,
            'listening_review':'pending; technical checks do not verify pronunciation or delivery'}
        candidate.replace(output)
    save_json(plan_path.parent/'timed_plan.json',{**plan,'cues':cues})
    save_json(output.with_suffix('.narration.json'),report)
    for extension,separator in (('.srt',','),('.vtt','.')):
        text='WEBVTT\n\n' if extension=='.vtt' else ''
        text+='\n\n'.join(f'{i}\n{timestamp(c["at_sec"],separator)} --> {timestamp(c["end_sec"],separator)}\n{c["text"]}'
                           for i,c in enumerate(cues,1))+'\n'
        output.with_suffix(extension).write_text(text,encoding='utf-8')
    output.with_suffix('.loudness.log').write_text(loudness.stderr,encoding='utf-8')
    return output

"""Optional Qwen3-TTS worker. No model downloads or credentials are used."""
import argparse
from pathlib import Path
import time

from .common import digest, read_json, save_json
from .narration import key, speech_input, validate_plan


def model_identity(directory):
    files=[p for p in sorted(Path(directory).rglob('*'))
           if p.is_file() and p.suffix in ('.json','.safetensors','.bin','.model')
           and '.cache' not in p.relative_to(directory).parts]
    if not any(p.suffix in ('.safetensors','.bin') for p in files):
        raise ValueError('本地目录缺少模型权重')
    return key({str(p.relative_to(directory)):digest(p) for p in files})


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True)
    parser.add_argument('--model-path',type=Path,required=True)
    parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--seed',type=int,default=17)
    args=parser.parse_args(argv)
    plan=validate_plan(args.plan)
    identity=model_identity(args.model_path)
    raw=args.plan.resolve().parent/'raw';raw.mkdir(exist_ok=True)
    pending=[]
    for cue in plan['cues']:
        request=speech_input(plan,cue)
        seed=(args.seed+int(key(cue['id'])[:8],16))%(2**31)
        stamp={'input_key':key(request),'model_identity':identity,'seed':seed,
               'worker_sha256':digest(__file__)}
        path=raw/(cue['id']+'.wav');meta=path.with_suffix('.json')
        previous=read_json(meta) if meta.exists() else {}
        if path.exists() and all(previous.get(k)==v for k,v in stamp.items()) and previous.get('audio_sha256')==digest(path):
            print('已复用语音',cue['id'],flush=True)
        else:pending.append((cue,request,stamp,path))
    if not pending:return
    try:
        import numpy as np
        import soundfile as sf
        import torch
        from qwen_tts import Qwen3TTSModel
    except ImportError as exc:
        raise RuntimeError('请通过 --tts-python 指定安装了 qwen-tts 的可用环境；主剪辑环境无需安装语音依赖') from exc
    torch.set_num_threads(4)
    if args.device.startswith('cuda') and not torch.cuda.is_available():
        raise ValueError('所选 CUDA 设备不可用，请指定可用设备或 --device cpu')
    dtype=torch.bfloat16 if args.device.startswith('cuda') else torch.float32
    model=Qwen3TTSModel.from_pretrained(str(args.model_path.resolve()),device_map=args.device,
        dtype=dtype,attn_implementation='sdpa',local_files_only=True)
    supported={name.lower() for name in model.get_supported_speakers()}
    for cue,request,stamp,path in pending:
        if request['speaker'].lower() not in supported:
            raise ValueError(f'模型不支持音色：{request["speaker"]}')
        torch.manual_seed(stamp['seed']);started=time.monotonic()
        with torch.inference_mode():
            wavs,rate=model.generate_custom_voice(**request,do_sample=True,temperature=.85,
                top_p=.95,top_k=50,repetition_penalty=1.05,max_new_tokens=512)
        sound=np.asarray(wavs[0],dtype=np.float32)
        if sound.ndim!=1 or not np.isfinite(sound).all() or not .1<len(sound)/rate<=30:
            raise ValueError(f'{cue["id"]} 合成波形异常或过长，请缩短句子后重试')
        temporary=path.with_name(path.stem+'.tmp.wav')
        sf.write(temporary,sound,rate,subtype='FLOAT');temporary.replace(path)
        save_json(path.with_suffix('.json'),{**stamp,**request,'audio_sha256':digest(path),
            'backend':'qwen3_local','model_path':str(args.model_path.resolve()),
            'duration_sec':len(sound)/rate,'sample_rate':rate,'execution':'local',
            'external_tts_requests':0,'elapsed_sec':round(time.monotonic()-started,3)})
        print('已合成',cue['id'],round(len(sound)/rate,2),'秒',flush=True)


if __name__=='__main__':main()

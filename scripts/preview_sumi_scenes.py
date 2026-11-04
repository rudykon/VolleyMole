"""Render eight sumi storyboards, individual motion studies and a review film."""
import argparse
from html import escape
import json
from pathlib import Path
import shutil
import subprocess

import cv2
import numpy as np
from PIL import Image

from volleymole.common import digest, identity, probe, read_json, save_json
from volleymole.sumi_scenes import SCENES, SumiScene, INK, MUTED, PAPER, ART, CHARACTER_ASSETS, art_image, scene_assets
from volleymole.title_templates import text_layer
from volleymole.studio_graphics import regular_font


def prepare_reference(directory, output, rate):
    """Use an existing decision and its original source, without re-analysis."""
    from volleymole.schemas import validate_decision
    from volleymole.sources import source_for
    from volleymole.presentation import peak_window
    import av
    manifest=read_json(directory/'match_manifest.json')
    decision=read_json(directory/'edit_decision.json')
    validate_decision(decision,manifest,directory,len(decision['selected']))
    item=decision['selected'][0]
    rally=next(r for r in manifest['rallies'] if r['rally_id']==item['rally_id'])
    source=source_for(manifest,item['rally_id'])
    path=Path(source['path'])
    if not path.is_file():raise ValueError(f'找不到原片：{path}')
    actual=identity(path)
    expected=source['identity']
    if (actual['bytes'],actual['sha256'])!=(expected['bytes'],expected['sha256']):
        raise ValueError('参考原片与已保存的证据不一致')
    window=peak_window(item,rally,5*rate)
    start=window['source_start_sec'];span=window['source_end_sec']-start
    clip=output/'reference.mp4'
    subprocess.run(['ffmpeg','-y','-v','error','-threads','2','-ss',str(start),'-t',str(span),
        '-i',str(path),'-an','-vf','fps=30,scale=960:-2','-c:v','libx264','-crf','18',
        '-preset','fast','-threads','2',str(clip)],check=True)
    with av.open(str(clip)) as media:
        frames=[frame.to_image() for frame in media.decode(video=0)]
    if not frames:raise ValueError('参考原片没有可解码画面')
    audio=None
    if source.get('has_audio'):
        audio=output/'reference.wav'
        subprocess.run(['ffmpeg','-y','-v','error','-ss',str(start),'-t',str(span),'-i',str(path),
            '-vn','-af',f'atempo={rate},apad,atrim=duration=5,afade=t=in:d=0.18,afade=t=out:st=4.7:d=0.3',
            '-ar','48000','-ac','2',str(audio)],check=True)
    return frames,audio,{'source':actual,'rally_id':item['rally_id'],
        'source_start_sec':start,'source_end_sec':start+span,'playback_rate':rate,
        'note':'Existing candidate key moment, shown only to review scene composition.'}


def sample_image(scene, index, total, reference):
    frame=None
    if scene.name=='replay' and reference:
        frame=reference[min(len(reference)-1,round(index*scene.playback_rate))]
    return scene.image(index,total=total,video_frame=frame)


def encode_scene(scene, path, reference=(), audio=None):
    count=round(scene.spec.seconds*30)
    command=['ffmpeg','-y','-v','error','-f','rawvideo','-pix_fmt','rgb24',
             '-s','720x1280','-r','30','-i','pipe:0']
    if scene.name=='replay' and audio:
        command+=['-i',str(audio)]
    else:
        sound=(f'anoisesrc=d=0.32:c=brown:r=48000:a=0.012:seed=608,'
               f'highpass=f=300,lowpass=f=1500,afade=t=in:d=0.06,afade=t=out:st=0.10:d=0.22,'
               f'apad,atrim=duration={scene.spec.seconds}')
        command+=['-f','lavfi','-i',sound]
    command+=['-vf','scale=1080:1920:flags=lanczos','-c:v','libx264','-crf','19',
              '-preset','fast','-threads','4','-pix_fmt','yuv420p','-c:a','aac',
              '-ar','48000','-ac','2','-b:a','192k','-t',str(scene.spec.seconds),
              '-frames:v',str(count),'-movflags','+faststart',str(path)]
    process=subprocess.Popen(command,stdin=subprocess.PIPE)
    try:
        for index in range(count):
            process.stdin.write(sample_image(scene,index,count,reference).tobytes())
        process.stdin.close()
        if process.wait():raise RuntimeError(f'水墨场景编码失败：{scene.name}')
    finally:
        if process.poll() is None:process.terminate();process.wait()


def check_movie(path, duration):
    meta=probe(path)
    if (meta['width'],meta['height'])!=(1080,1920):raise AssertionError('样片分辨率错误')
    if abs(meta['duration_sec']-duration)>.08:raise AssertionError('样片时长错误')
    subprocess.run(['ffmpeg','-v','error','-xerror','-threads','2','-i',str(path),'-f','null','-'],check=True)
    return meta


def contact_sheet(cards, output):
    """A single designed canvas, with captions outside the actual scene art."""
    canvas=Image.new('RGB',(1680,1800),(232,230,224))
    def put(text,size,pos,color=INK,font=None):
        layer=text_layer(text,size,color,1500,'sumi-zh',font_path=font)
        canvas.paste(layer,pos,layer)
    put('墨间回合',54,(43,31))
    put('八幕场景 · 题字、留白与动作的八种关系',21,(48,103),MUTED,regular_font('zh'))
    put('SUMI / SCENE STUDIES',14,(1302,62),MUTED,regular_font('en'))
    for index,(spec,card) in enumerate(cards):
        x=48+(index%4)*408;y=175+(index//4)*797
        canvas.paste(card.resize((360,640),Image.Resampling.LANCZOS),(x,y))
        put(f'{index+1:02d}  {spec.label}',24,(x-6,y+654))
        put(spec.heading,18,(x-5,y+696),MUTED,regular_font('zh'))
    canvas.save(output/'overview.png')
    canvas.save(output/'overview.pdf',resolution=160.)
    pages=[card.resize((1080,1920),Image.Resampling.LANCZOS) for _,card in cards]
    pages[0].save(output/'storyboards.pdf',save_all=True,append_images=pages[1:],resolution=160.)


def character_sheet(output):
    """Show the new silhouettes at readable scale and keep their raw alpha assets."""
    canvas=Image.new('RGB',(1680,1580),PAPER)
    def put(text,size,pos,color=INK):
        layer=text_layer(text,size,color,1500,'sumi-zh')
        canvas.paste(layer,pos,layer)
    put('场上的人，各有姿态。',56,(49,36))
    put('墨间回合 · 新增五组水墨人物',25,(55,120),MUTED)
    entries=(
        ('volley_serve_male_v3','跃起发球','短发男球员',(285,490),(405,584),(82,818)),
        ('volley_jump_set_v3','腾空二传','短发女二传',(840,490),(405,584),(622,818)),
        ('volley_block_male_v3','双手拦网','高个男球员',(1395,490),(405,584),(1162,818)),
        ('volley_defend_v3','低位垫球','发髻女球员',(430,1215),(650,416),(82,1465)),
        ('volley_highfive_v3','队友击掌','男女双人',(1250,1215),(650,416),(902,1465)),
    )
    for asset,title,note,center,box,label in entries:
        art=art_image(asset,box)
        canvas.paste(art,(round(center[0]-art.width/2),round(center[1]-art.height/2)),art)
        put(title,34,label)
        put(note,22,(label[0]+210,label[1]+11),MUTED)
    canvas.save(output/'characters.png')
    canvas.save(output/'characters.pdf',resolution=160.)
    from zipfile import ZipFile,ZIP_DEFLATED
    with ZipFile(output/'character-assets.zip','w',compression=ZIP_DEFLATED) as archive:
        for name in CHARACTER_ASSETS:
            archive.write(ART/f'{name}.png',f'{name}.png')
        archive.write(ART/'characters-v3.json','prompts.json')


def gallery(stills_only):
    panels=[]
    for index,spec in enumerate(SCENES):
        visual=(f'<img src="{spec.name}.png" alt="{escape(spec.label)}场景">' if stills_only else
                f'<video controls playsinline preload="metadata" poster="{spec.name}.png" src="{spec.name}.mp4" aria-label="{escape(spec.label)}场景动画"></video>')
        panels.append(f'<article id="{spec.name}"><div class="art">{visual}</div><span class="ordinal">{index+1:02d} / {spec.chapter}</span><h2>{spec.label}<small>{spec.heading}</small></h2><p>{spec.description}</p><a href="{spec.name}.png">查看完整分镜 ↗</a></article>')
    hero=('' if stills_only else '<div class="film"><div><span class="eyebrow">MOTION STUDY / 29 SEC</span><h2>把一场球，<br>读成八幕。</h2><p>从起卷到落款，先看完整的停顿与衔接。<br>每一幕也可以在下方单独播放。</p><a class="pill" href="sumi-scenes.mp4">打开完整样片 ↗</a></div><video controls playsinline preload="metadata" poster="opening.png" src="sumi-scenes.mp4" aria-label="八幕完整样片"></video></div>')
    return '''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><link rel="icon" href="data:,"><title>墨间回合 · 八幕场景</title><style>
*{box-sizing:border-box}:root{color-scheme:light;--paper:#f5f3ed;--ink:#26342e;--muted:#82877e;--red:#9e3e2d;--line:#deded4}html{scroll-behavior:smooth}body{margin:0;background:var(--paper);color:var(--ink);font-family:"Noto Sans CJK SC",system-ui,sans-serif;-webkit-font-smoothing:antialiased}a{color:inherit;text-decoration:none}a:hover{color:var(--red)}main{max-width:1380px;margin:auto;padding:0 48px}header{display:flex;align-items:center;justify-content:space-between;border-bottom:1px solid var(--line);height:90px;font-size:12px;letter-spacing:2px}.brand{font-family:"AR PL UKai CN","KaiTi",serif;font-size:22px;letter-spacing:4px}.eyebrow,.ordinal{font-size:10px;letter-spacing:2px;color:var(--muted)}.intro{padding:66px 0 50px}.intro h1{font-family:"AR PL UKai CN","KaiTi","Noto Serif CJK SC",serif;font-weight:400;font-size:64px;letter-spacing:6px;margin:20px 0}.intro p{font-size:15px;color:var(--muted);line-height:2;max-width:660px}.links{display:flex;gap:24px;flex-wrap:wrap;font-size:12px;margin-top:24px}.links a{border-bottom:1px solid #aeb3a7;padding-bottom:6px}.film{display:grid;grid-template-columns:1fr 300px;gap:60px;align-items:center;padding:40px 66px 58px;border:1px solid var(--line);border-radius:3px;margin-bottom:68px;background:#efeee7}.film h2{font-family:"AR PL UKai CN","KaiTi",serif;font-size:43px;line-height:1.6;font-weight:400;letter-spacing:4px;margin:18px 0}.film p{font-size:13px;line-height:2.1;color:var(--muted)}.pill{font-size:12px;display:inline-block;margin-top:16px;border-bottom:1px solid #899385;padding-bottom:8px}video{width:100%;display:block;background:#e9e7df}.film video{box-shadow:0 20px 38px #26342e14}.grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:58px 28px}.art{box-shadow:0 9px 26px #26342e0a;border:1px solid #e5e3dc}.art img{width:100%;display:block}.ordinal{display:block;margin:24px 0 10px}article h2{font-family:"AR PL UKai CN","KaiTi",serif;font-size:28px;font-weight:400;margin:10px 0}article h2 small{font-family:system-ui,sans-serif;display:block;font-size:12px;color:var(--muted);letter-spacing:1px;margin-top:9px}article p{font-size:12px;line-height:1.9;color:var(--muted);min-height:48px}article>a{font-size:11px;color:var(--red)}footer{margin-top:72px;border-top:1px solid var(--line);padding:26px 0 42px;font-size:11px;line-height:2;color:var(--muted)}a:focus-visible,video:focus-visible{outline:2px solid var(--red);outline-offset:5px}@media(max-width:1050px){main{padding:0 30px}.grid{grid-template-columns:repeat(2,minmax(0,1fr));gap:40px}.film{padding:35px;gap:35px;grid-template-columns:1fr 260px}}@media(max-width:600px){main{padding:0 22px}header{height:72px;font-size:9px}.brand{font-size:18px}.intro{padding:38px 0}.intro h1{font-size:45px;letter-spacing:2px}.intro p{font-size:13px}.film{grid-template-columns:1fr;padding:24px;gap:25px}.film h2{font-size:33px}.film video{max-width:300px;margin:auto}.grid{gap:38px 16px}article h2{font-size:25px}article p{min-height:70px;font-size:11px}.ordinal{letter-spacing:1px}.links{gap:16px}}@media(prefers-reduced-motion:reduce){html{scroll-behavior:auto}}
</style></head><body><main><header><a class="brand" href="#">墨间回合</a><span>SUMI / SCENE STUDIES</span></header><div class="intro"><span class="eyebrow">一球一幕 · 八种停顿</span><h1>墨有浓淡，<br>球有起落。</h1><p>五组新人物，加入跳发、腾空二传、拦网、低位防守和队友击掌。短句改为小楷题记，人物与题字在纸白中各得其所。</p><div class="links"><a href="overview.png">八幕总览 PNG ↗</a><a href="overview.pdf">总览 PDF ↗</a><a href="storyboards.pdf">逐页分镜 PDF ↗</a><a href="characters.png">人物动作总览 ↗</a><a href="character-assets.zip">透明人物素材与提示词 ↗</a></div></div>''' + hero + '<div class="grid">'+''.join(panels)+'''</div><footer>八幕为水墨模板的场景设计示例。回放窗口可接入真实源画面，人物插画与笔迹用于构图。视频为 1080 × 1920 / 30 fps，分镜图可独立下载。</footer></main><script>document.querySelectorAll('video').forEach(video=>video.addEventListener('play',()=>document.querySelectorAll('video').forEach(other=>{if(other!==video)other.pause()})));</script></body></html>'''


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path('outputs/sumi-scenes-preview'))
    parser.add_argument('--reference-run',type=Path)
    parser.add_argument('--stills-only',action='store_true')
    parser.add_argument('--replay-speed',type=float,default=2/3)
    args=parser.parse_args(argv)
    # Validate before creating any outputs or starting codecs.
    SumiScene('replay',playback_rate=args.replay_speed)
    if (not args.stills_only or args.reference_run) and not (shutil.which('ffmpeg') and shutil.which('ffprobe')):
        parser.error('视频预览需要 FFmpeg / FFprobe；可用 --stills-only 先导出分镜')
    args.output.mkdir(parents=True,exist_ok=False)
    references=[];audio=reference_report=None
    if args.reference_run:
        references,audio,reference_report=prepare_reference(args.reference_run,args.output,args.replay_speed)
    cards=[];rows=[]
    report={'status':'in_progress','canvas':[1080,1920],'fps':30,'reference':reference_report,
            'assets':[identity(path) for path in scene_assets()],'scenes':rows,
            'scope':'Scene design studies. No new match inference, ranking, or full-film evaluation.'}
    save_json(args.output/'validation.json',report)
    for spec in SCENES:
        scene=SumiScene(spec.name,playback_rate=args.replay_speed)
        count=round(spec.seconds*30);middle=count//2
        card=sample_image(scene,middle,count,references)
        card.resize((1080,1920),Image.Resampling.LANCZOS).save(args.output/f'{spec.name}.png')
        cards.append((spec,card))
        row={'scene':spec.name,'label':spec.label,'duration_sec':spec.seconds,'static':'passed'}
        if not args.stills_only:
            path=args.output/f'{spec.name}.mp4'
            encode_scene(scene,path,references,audio)
            meta=check_movie(path,spec.seconds)
            from volleymole.check_title_cards import frame_at
            decoded=frame_at(path,middle/30,720)
            expected=cv2.cvtColor(np.asarray(card),cv2.COLOR_RGB2BGR)
            mae=float(np.mean(np.abs(decoded.astype(float)-expected.astype(float))))
            if mae>=5:raise AssertionError((spec.name,'编码后场景与设计不符',mae))
            timeline=Image.new('RGB',(960,512),PAPER)
            for i,index in enumerate((0,6,12,24,middle,count-1)):
                still=sample_image(scene,index,count,references).resize((160,284),Image.Resampling.LANCZOS)
                timeline.paste(still,(i*160,0))
                label=text_layer(f'{index/30:.2f}s',16,MUTED,150,'sumi-zh',font_path=regular_font('en'))
                timeline.paste(label,(i*160+42,300),label)
            timeline.crop((0,0,960,350)).save(args.output/f'{spec.name}-timeline.png')
            row.update(full_decode='passed',encoded_frame_mae=mae,frame_size=[meta['width'],meta['height']])
        rows.append(row)
        save_json(args.output/'validation.json',report)
        print(f'{spec.name}: ready',flush=True)
    contact_sheet(cards,args.output)
    character_sheet(args.output)
    if not args.stills_only:
        from volleymole.media_worker import concatenate_segments
        parts=[{'path':str(args.output/f'{spec.name}.mp4'),'duration_sec':spec.seconds} for spec in SCENES]
        concatenate_segments(parts,args.output/'sumi-scenes.mp4','1080p')
        check_movie(args.output/'sumi-scenes.mp4',sum(spec.seconds for spec in SCENES))
        report['compiled_full_decode']='passed'
        offset=0.;errors=[]
        for spec,card in cards:
            actual=frame_at(args.output/'sumi-scenes.mp4',offset+spec.seconds/2,720)
            expected=cv2.cvtColor(np.asarray(card),cv2.COLOR_RGB2BGR)
            error=float(np.mean(np.abs(actual.astype(float)-expected.astype(float))))
            if error>=5:raise AssertionError((spec.name,'合成样片与分镜不符',error))
            errors.append({'scene':spec.name,'mae':error})
            offset+=spec.seconds
        report['compiled_scene_frame_mae']=errors
    (args.output/'index.html').write_text(gallery(args.stills_only),encoding='utf-8')
    report['status']='passed';save_json(args.output/'validation.json',report)
    print(args.output/'index.html',flush=True)


if __name__=='__main__':main()

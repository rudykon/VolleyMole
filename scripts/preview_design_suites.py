"""Seven animated identities, bilingual galleries and real presentation samples."""
import argparse
from html import escape
from pathlib import Path
import shutil
import subprocess
import time
import cv2
import numpy as np
from volleymole.common import DEFAULT_FONT, digest, read_json, save_json, probe
from volleymole.design_suites import SUITES, SuiteCard, design_manifest, suite_headers, suite_overlay
from volleymole.illustrated import encode_transition
from volleymole.presentation import effect_clip, lively_title
from volleymole.media_worker import render_clip, concatenate_segments
from volleymole.check_title_cards import frame_at, normalized_header
from volleymole.quality import QUALITY_IDS,DEFAULT_QUALITY,get_quality
from preview_transitions import encode_frames, decode
from design_gallery import gallery_html, SUITE_NOTES


def select_gallery_language(page,language):
    """A single-language gallery must never hide its only set of videos."""
    if language=='both':return page
    toolbar='<div class="toolbar"><button class="active" data-lang="zh">中文</button><button data-lang="en">English</button></div>'
    label='English' if language=='en' else '中文'
    page=page.replace(toolbar,f'<div class="toolbar"><button class="active" data-lang="{language}">{label}</button></div>')
    page=page.replace(f'<article data-language="{language}" hidden>',f'<article data-language="{language}">')
    if language=='en':
        page=page.replace('让好球，<br>被好好看见。','Every rally.<br>Worth another look.')
        page=page.replace('每套包含中文和英文版本。','本页展示全部英文版本，含英文标题、名次、角标与回放提示。')
        for suite in SUITES:page=page.replace(f'<h2>{escape(suite.label)}</h2>',f'<h2>{escape(suite.collection)}</h2>')
    return page


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path('outputs/design-suites'))
    parser.add_argument('--language',choices=('both','zh','en'),default='both',help='预览语言：双语、仅中文或仅英文')
    parser.add_argument('--quality',choices=QUALITY_IDS,default=DEFAULT_QUALITY,help='样片画质，默认 1080p')
    parser.add_argument('--reference-run',type=Path,help='可选：已有完整运行目录，复用其证据制作九秒样片')
    parser.add_argument('--source',type=Path,help='原片移动后的路径；必须与记录 SHA-256 一致')
    parser.add_argument('--suites',nargs='+',choices=[s.name for s in SUITES],help='可选：只渲染指定的设计套装，默认全部渲染')
    parser.add_argument('--refresh-web-previews',action='store_true',help='同时更新应用内的风格预览')
    args=parser.parse_args(argv)
    selected_suites=[s for s in SUITES if not args.suites or s.name in args.suites]
    q=get_quality(args.quality)
    languages=('zh','en') if args.language=='both' else (args.language,)
    if args.source and not args.reference_run:parser.error('--source 需要 --reference-run')
    args.output.mkdir(parents=True,exist_ok=False)
    manifest=decision=item=rally=None
    if args.reference_run:
        manifest=read_json(args.reference_run/'match_manifest.json')
        decision=read_json(args.reference_run/'edit_decision.json')
        from volleymole.schemas import validate_decision
        validate_decision(decision,manifest,args.reference_run,len(decision['selected']))
        item=dict(decision['selected'][0])
        rally=next(r for r in manifest['rallies'] if r['rally_id']==item['rally_id'])
        if args.source:
            from volleymole.sources import source_for
            source=source_for(manifest,item['rally_id'])
            recorded=source['identity']
            if args.source.stat().st_size!=recorded['bytes'] or digest(args.source)!=recorded['sha256']:
                raise ValueError('原片与参考证据不一致')
            source['path']=str(args.source.resolve())
        # Use the recorded key moment within the selected source interval.
        peak=rally.get('peak_sec',rally.get('preview_times_sec',[0,item['clip_start_sec']+1])[1])
        start=max(item['clip_start_sec'],min(peak-1,item['clip_end_sec']-2))
        item['clip_start_sec']=start
        item['clip_end_sec']=min(item['clip_end_sec'],start+2)
        if item['clip_end_sec']-item['clip_start_sec']<1:raise ValueError('预览至少需要一秒源素材')
    rows=[];sections=[]
    for s in selected_suites:
        cards=[]
        for language in languages:
            started=time.perf_counter()
            name=f'{s.name}-{language}';out=args.output/name;out.mkdir()
            template=s.template(language)
            display_item={**(item or {'rank':1,'title':'长回合起跳对抗与防守站位'}),
                          'collection':decision.get('collection','highlights') if decision else 'highlights'}
            title=display_item['title'] if display_item['collection']=='bloopers' else lively_title(display_item,template)
            scene=SuiteCard(display_item,title,5 if not decision else len(decision['selected']),s.name,language)
            scene.image().save(out/'card.png')
            alternate={'rank':3,'title':'极低姿态接球防守'}
            SuiteCard(alternate,lively_title(alternate,template),5,s.name,language).image().save(out/'alternate.png')
            for kind in ('teaser','replay'):suite_overlay(out/f'{kind}.png',kind,0,s.name,language,
                teaser_count=1,collection=decision.get('collection','highlights') if decision else 'highlights')
            header=suite_headers(display_item,5 if not decision else len(decision['selected']),title,s.name,language)[-1]
            cv2.imwrite(str(out/'header.png'),header)
            if manifest:
                save_json(out/'edit_decision.json',decision)
                track=out/rally['tracking_json'];track.parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(args.reference_run/rally['tracking_json'],track)
                clip=render_clip(out,display_item,manifest,DEFAULT_FONT,style='lively',art_theme=s.art,title_template=template,design_suite=s.name,quality=q.name)
                seconds=clip['duration_sec']
                teaser={'kind':'teaser','playback_rate':1.,'duration_sec':1.,'source_start_sec':item['clip_start_sec'],
                        'source_end_sec':item['clip_start_sec']+1,'output_frames':30,'path':str(out/'teaser.mp4')}
                replay={'kind':'replay','playback_rate':2/3,'duration_sec':seconds*1.5,'source_start_sec':item['clip_start_sec'],
                        'source_end_sec':item['clip_end_sec'],'output_frames':round(seconds*45),'path':str(out/'replay.mp4')}
                for segment in (teaser,replay):
                    effect_clip(clip['path'],Path(segment['path']),segment,0,out/f'{segment["kind"]}.png',s.name,q.name)
                before,after=teaser,clip
            else:
                boundaries=[]
                for rank,part in ((2,'before'),(1,'after')):
                    boundary_item=dict(display_item,rank=rank)
                    frame=SuiteCard(boundary_item,lively_title(boundary_item,template),5,s.name,language).frame()
                    path=out/f'{part}.mp4';encode_frames(path,(frame for _ in range(30)),30,quality=q.name)
                    boundaries.append({'path':str(path),'duration_sec':1.,'output_frames':30})
                before,after=boundaries
            transition={'duration_sec':3.,'output_frames':90,'next_rank':display_item['rank'],'original_title':display_item['title'],
                        'collection':display_item['collection'],
                        'display_title':title,'top_k':5 if not decision else len(decision['selected']),'path':str(out/'transition.mp4')}
            encode_transition(before,after,out/'transition.mp4',transition,DEFAULT_FONT,s.art,template,s.transition,s.name,q.name)
            segments=[before,transition,after]+([replay] if manifest else [])
            concatenate_segments(segments,out/'sample.mp4',q.name)
            subprocess.run(['ffmpeg','-v','error','-xerror','-i',str(out/'sample.mp4'),'-f','null','-'],check=True)
            actual=decode(out/'transition.mp4',normalize=True)
            if len(actual)!=90:raise AssertionError('转场不是 90 帧')
            maes=[];compiled_maes=[]
            for index in (15,45,75):
                expected=scene.frame(index)
                maes.append(float(np.abs(actual[index].astype(float)-expected.astype(float)).mean()))
                compiled=frame_at(out/'sample.mp4',before['duration_sec']+index/30,720)
                compiled_maes.append(float(np.abs(compiled.astype(float)-expected.astype(float)).mean()))
            if max(maes+compiled_maes)>=5:raise AssertionError((name,maes,compiled_maes))
            frames=[cv2.resize(actual[i],(180,320),interpolation=cv2.INTER_AREA) for i in (0,3,6,9,15,45,75,78,81,84,87,89)]
            cv2.imwrite(str(out/'timeline.jpg'),np.vstack((np.hstack(frames[:6]),np.hstack(frames[6:]))))
            header_errors=[]
            if manifest:
                header=normalized_header(header,q.width)
                opaque=cv2.erode((header[:,:,3]>=250).astype(np.uint8),np.ones((3,3),np.uint8)).astype(bool)
                header_times=(4+min(.75,seconds/2),4+seconds+min(.75,replay['duration_sec']/2))
                for when in header_times:
                    pixels=frame_at(out/'sample.mp4',when,720)[:110]
                    luma=np.abs(cv2.cvtColor(pixels,cv2.COLOR_BGR2GRAY).astype(float)-cv2.cvtColor(header,cv2.COLOR_BGRA2GRAY).astype(float))
                    header_errors.append(float(luma[opaque].mean()))
                if max(header_errors)>=4:raise AssertionError((name,header_errors))
                cv2.imwrite(str(out/'live.jpg'),frame_at(out/'sample.mp4',header_times[0],720))
                cv2.imwrite(str(out/'replay.jpg'),frame_at(out/'sample.mp4',header_times[1],720))
            meta=probe(out/'sample.mp4');duration=meta['duration_sec']
            if (meta['width'],meta['height'])!=(q.width,q.height):raise AssertionError('样片分辨率错误')
            if abs(duration-sum(p['duration_sec'] for p in segments))>.12:raise AssertionError('样片时长错误')
            row={'suite':s.name,'language':language,'output_quality':q.report(),'design':design_manifest(s.name,language),'duration_sec':duration,
                 'animated_card_mae':maes,'compiled_animated_card_mae':compiled_maes,'live_and_replay_header_luma_mae':header_errors,
                 'full_decode':'passed','elapsed_sec':round(time.perf_counter()-started,3)}
            rows.append(row)
            save_json(args.output/'validation.json',{'status':'in_progress','scope':'Presentation snippets, not full-match inference or ranking validation.','samples':rows})
            cards.append(f'<article data-language="{language}"'+(' hidden' if language=='en' else '')+f'><video controls loop playsinline preload="metadata" poster="{name}/card.png" src="{name}/sample.mp4"></video><nav><a href="{name}/sample.mp4">下载样片</a><a href="{name}/card.png">标题卡</a><a href="{name}/alternate.png">另一动作版式</a><a href="{name}/timeline.jpg">动画时间线</a></nav><img class="header" src="{name}/header.png" alt="实际比赛角标"></article>')
            print(row,flush=True)
        swatches=''.join(f'<i style="background:rgb{color}"></i>' for color in (s.ink,s.paper,s.accent,s.secondary))
        notes=SUITE_NOTES[s.name]
        sections.append(f'<section id="{s.name}"><div class="info"><span class="index">{len(sections)+1:02d} / {escape(s.collection)}</span><h2>{escape(s.label)}</h2><p class="lead">{notes[0]}</p><div class="swatches">{swatches}</div><p>{notes[1]}</p><div class="tags"><span>{notes[2]}</span><span>中 / EN</span><span>{q.width} × {q.height}</span></div><code>--design-suite {s.name}</code></div><div class="visual">'+''.join(cards)+'</div></section>')
    # Contact sheet and application thumbnails come from the actual renderer.
    from PIL import Image
    cols=min(5,len(selected_suites))
    rows_count=(len(selected_suites)+cols-1)//cols
    overview=Image.new('RGB',(cols*300,rows_count*548),(235,235,237))
    for index,s in enumerate(selected_suites):
        r_idx,c_idx=divmod(index,cols)
        with Image.open(args.output/f'{s.name}-{languages[0]}/card.png') as card:
            overview.paste(card.resize((288,512),Image.Resampling.LANCZOS),(c_idx*300+6,r_idx*548+18))
        if args.refresh_web_previews:
            preview_item={'rank':1,'title':'长回合起跳对抗与防守站位'}
            image=SuiteCard(preview_item,lively_title(preview_item,s.template()),5,s.name).image()
            target=Path(__file__).resolve().parents[1]/'src/volleymole/web/static/previews'/f'{s.name}.png'
            image.save(target)
    overview.save(args.output/'overview.png')
    html=gallery_html(''.join(sections),bool(manifest))
    html=select_gallery_language(html,args.language)
    (args.output/'index.html').write_text(html,encoding='utf-8')
    save_json(args.output/'validation.json',{'status':'passed','scope':'Presentation snippets, not full-match inference or ranking validation.','samples':rows})
    print(args.output/'index.html',flush=True)


if __name__=='__main__':main()

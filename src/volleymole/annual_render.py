"""CPU-only timeline renderer for annual projects."""
import json
import math
from pathlib import Path
import subprocess
import tempfile

from .annual import AUDIO, VIDEO, EXTRA, FPS, LOCAL, media, probe
from .annual_art import contact_sheet, overlay
from .common import digest

RATE = 48000
SAMPLES = RATE // FPS
MASTER = 'loudnorm=I=-13.5:TP=-1.8:LRA=11'
FFMPEG = ['ffmpeg', '-hide_banner', '-nostdin', '-xerror', '-filter_complex_threads', '2']


def run(args, verbose=False):
    result = subprocess.run([*FFMPEG, '-v', 'info' if verbose else 'error', *args],
                            capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(f'FFmpeg 处理失败：{result.stderr[-1200:]}')
    return result.stderr


def accent(clip):
    """Insert a short visual accent and matching silence. Never reverse voices."""
    peak = clip['peak_frame']
    cut = peak + 1
    if clip['effect'] == 'freeze':
        repeat = (f'trim=start_frame={peak}:end_frame={cut},hue=s=0,'
                  f'tpad=stop_mode=clone:stop={EXTRA["freeze"] - 1},setpts=N/({FPS}*TB)')
    else:
        repeat = (f'trim=start_frame={peak-12}:end_frame={peak},reverse,setpts=N/({FPS}*TB)[back];'
                  f'[vf]trim=start_frame={peak-11}:end_frame={cut},setpts=N/({FPS}*TB)[forth];'
                  '[back][forth]concat=n=2:v=1:a=0')
    split = 'split=4[pre][mid][post][vf]' if clip['effect'] == 'pingpong' else 'split=3[pre][mid][post]'
    return [
        f'[v]{split}',
        f'[pre]trim=end_frame={cut},setpts=PTS-STARTPTS[head]',
        f'[mid]{repeat}[extra]',
        f'[post]trim=start_frame={cut},setpts=PTS-STARTPTS[tail]',
        f'[head][extra][tail]concat=n=3:v=1:a=0,settb=1/{FPS},setpts=N[accent]',
        '[a]asplit[left][right]',
        f'[left]atrim=end_sample={cut*SAMPLES},apad=pad_len={EXTRA[clip["effect"]]*SAMPLES}[lead]',
        f'[right]atrim=start_sample={cut*SAMPLES},asetpts=PTS-STARTPTS[rest]',
        '[lead][rest]concat=n=2:v=0:a=1[sound]',
    ]


def piece(root, plan, clip, height, target):
    width = height * 16 // 9
    frames = clip['frames'] - EXTRA[clip['effect']]
    args = ['-threads', '2', '-ss', str(clip['start']), '-t', str(clip['end'] - clip['start']),
            *LOCAL, '-i', str(media(root, clip['source'], VIDEO))]
    filters = [
        f'[0:V:0]fps={FPS},scale={width}:{height}:force_original_aspect_ratio=decrease:'
        f'force_divisible_by=2,pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,setsar=1,'
        f'format=yuv420p,tpad=stop_mode=clone:stop={frames},trim=end_frame={frames},setpts=PTS-STARTPTS[v]',
        ('[0:a:0]aresample=48000:async=1:first_pts=0,' if clip['audio'] else 'anullsrc=r=48000:cl=stereo,')
        + f'aformat=sample_fmts=fltp:channel_layouts=stereo,apad,atrim=end_sample={frames*SAMPLES},'
          'asetpts=PTS-STARTPTS[a]',
    ]
    video, audio = 'v', 'a'
    if clip['effect'] != 'none':
        filters.extend(accent(clip))
        video, audio = 'accent', 'sound'
    duration = clip['frames'] / FPS
    layers = []
    if clip['first']:
        is_end = clip['chapter'] == 'outro'
        until = duration / 2 if is_end else min(2.2, duration)
        layers.append((plan['titles'][clip['chapter']], 0, until, 'title'))
        if is_end:
            layers.append((plan['answer'], until, duration, 'title'))
    if clip.get('caption'):
        start = max(0, clip.get('peak_frame', 0) / FPS - .25)
        layers.append((clip['caption'], start, min(start + 2, duration), 'caption'))
    for idx, (text, start, end, kind) in enumerate(layers, 1):
        png = target.with_suffix(f'.{idx}.png')
        overlay(text, kind, width, height).save(png)
        args += ['-i', str(png)]
        # Hold only as long as needed. Animate opacity on the 30 fps film clock.
        count = max(2, round((end - start) * FPS))
        fade = max(1, min(5, count // 3))
        filters.append(f'[{idx}:v]format=rgba,tpad=stop_mode=clone:stop={count-1},'
                       f'settb=1/{FPS},setpts=N,fade=t=in:s=0:n={fade}:alpha=1,'
                       f'fade=t=out:s={count-fade}:n={fade}:alpha=1,'
                       f'setpts=PTS+{round(start*FPS)}[layer{idx}]')
        filters.append(f'[{video}][layer{idx}]overlay=eof_action=pass:repeatlast=0[text{idx}]')
        video = f'text{idx}'
    run([*args, '-filter_complex', ';'.join(filters), '-map', f'[{video}]', '-map', f'[{audio}]',
         '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '17', '-threads', '4', '-pix_fmt', 'yuv420p',
         '-r', str(FPS), '-video_track_timescale', '90000', '-c:a', 'pcm_s16le', '-ar', str(RATE),
         '-map_metadata', '-1', str(target)])


def mix(root, plan, playlist):
    total = plan['frames']
    stop = plan.get('outro_frame', total)
    args = ['-f', 'concat', '-safe', '1', '-i', str(playlist)]
    bed = f'[0:a]aresample=48000:async=1:first_pts=0,apad,atrim=end_sample={total*SAMPLES}'
    if 'music' not in plan or not stop:
        return args, bed
    args += ['-stream_loop', '-1', *LOCAL, '-i', str(media(root, plan['music'], AUDIO))]
    fade = min(1.2, stop / FPS)
    # At most half of the bed is attenuated. The last chapter has court audio only.
    graph = (bed + ',asplit[court][key];'
             '[1:a:0]aresample=48000,aformat=channel_layouts=stereo,'
             f'atrim=end_sample={stop*SAMPLES},asetpts=N/SR/TB,volume=0.32,'
             f'afade=t=out:st={stop/FPS-fade}:d={fade}[bed];'
             '[bed][key]sidechaincompress=threshold=0.03:ratio=8:attack=12:release=280:mix=0.5[duck];'
             '[court][duck]amix=inputs=2:duration=first:normalize=0')
    return args, graph


def measure(args, graph, decode=False):
    maps = ['-map', '0:v:0'] if decode else []
    log = run([*args, '-filter_complex', graph + ',' + MASTER + ':print_format=json[m]',
               *maps, '-map', '[m]', '-f', 'null', '-'], verbose=True)
    stats = json.loads(log[log.rindex('{'):log.rindex('}') + 1])
    return {key: float(value) if math.isfinite(float(value)) else None
            for key, value in stats.items() if key.startswith('input_') or key == 'target_offset'}


def render(root, plan, output, height):
    movie = output / 'film.mp4'
    with tempfile.TemporaryDirectory(dir=output) as temp:
        work = Path(temp)
        files = []
        for i, clip in enumerate(plan['clips'], 1):
            print(f"[{i}/{len(plan['clips'])}] {clip['chapter']} · {clip['effect']}", flush=True)
            target = work / f'{i:05}.mov'
            piece(root, plan, clip, height, target)
            files.append(f"file '{target.name}'\n")
        playlist = work / 'parts.txt'
        playlist.write_text(''.join(files), encoding='ascii')
        args, graph = mix(root, plan, playlist)
        stats = measure(args, graph)
        if all(value is not None for value in stats.values()):
            graph += (f",{MASTER}:measured_I={stats['input_i']}"
                      f":measured_TP={stats['input_tp']}:measured_LRA={stats['input_lra']}"
                      f":measured_thresh={stats['input_thresh']}:offset={stats['target_offset']}:linear=true")
        run([*args, '-filter_complex', graph + ',aresample=48000[out]', '-map', '0:v:0', '-map', '[out]',
             '-c:v', 'copy', '-c:a', 'aac', '-b:a', '256k', '-ar', str(RATE), '-ac', '2',
             '-map_metadata', '-1', '-movflags', '+faststart', str(movie)])
    video, audio, duration = probe(movie)
    if (video.get('height') != height or video.get('width') != height*16//9
            or video.get('codec_name') != 'h264' or audio.get('codec_name') != 'aac'
            or video.get('pix_fmt') != 'yuv420p' or int(video.get('nb_frames', -1)) != plan['frames']
            or abs(duration - plan['frames'] / FPS) > .04 or int(audio['sample_rate']) != RATE
            or abs(float(audio['duration']) - duration) > .05):
        raise RuntimeError('成片时长、帧数或音频格式与时间线不符')
    final = measure(['-threads', '4', '-i', str(movie)], '[0:a]anull', decode=True)
    if final['input_tp'] is not None and final['input_tp'] > -1.15:
        print(f"警告：成片真峰值 {final['input_tp']} dBTP 超过 -1.15 dBTP，请复核音量")
    plan.update(width=video['width'], height=height, full_decode='passed', sha256=digest(movie),
                lufs=final['input_i'], true_peak_dbtp=final['input_tp'])
    contact_sheet(movie, plan, output / 'review.jpg')

"""A silent, redistributable motion study. No match, model or network required."""
import math
import random
import subprocess

import numpy as np
from PIL import Image, ImageDraw

from .annual import CHAPTERS, FPS


def court(index):
    rng = random.Random(81)
    # A seaside court from late afternoon to blue hour.
    progress = index / (len(CHAPTERS)-1)
    sky = np.array([[42,137,171], [255,195,119], [247,130,86]]) * (1-progress)
    sky += np.array([[24,38,85], [170,99,145], [251,130,87]]) * progress
    y, x = np.mgrid[:720, :1280]
    base = np.stack([np.interp(y, [0,375,535], channel) for channel in sky.T], axis=-1)
    sx, sy = 955, int(310+progress*169)
    glow = np.exp(-((x-sx)**2 + (y-sy)**2) / 81000)
    base += glow[...,None] * [86,54,19]
    base += np.random.default_rng(8).normal(0, 2, (720,1280,1))
    image = Image.fromarray(base.clip(0,255).astype('uint8'))
    draw = ImageDraw.Draw(image, 'RGBA')
    draw.ellipse((sx-79,sy-79,sx+79,sy+79), fill='#fff4c0')
    for _ in range(34):
        cx, cy = rng.randrange(1280), rng.randrange(155,455)
        draw.polygon([(cx,cy), (cx+150,cy-2), (cx+30,cy-4)], fill=(255,242,210,88))
    for layer, color in enumerate(('#c17670','#705979','#3c4966')):
        ridge = [(x, int(437+layer*29+40*math.sin(x*.009+layer)
                         -rng.random()*17)) for x in range(0,1310,30)]
        draw.polygon(ridge + [(1310,540),(0,540)], fill=color)
    draw.rectangle((0,502,1280,545), fill='#38617a')
    for _ in range(85):
        x, y = rng.randint(0,1280), rng.randint(505,540)
        draw.line((x,y,x+rng.randint(6,89),y), fill=(251,187,123,135))
    draw.rectangle((0,541,1280,720), fill='#258285')
    draw.polygon([(356,554),(961,554),(1450,720),(-175,720)], fill='#dd7048')
    for x in (356, 961):
        draw.line((x,554,640+(x-640)*2.8,720), fill='#ffedc9', width=5)
    for y in (554,581,669):
        draw.line((640-304-(y-554)*3,y,640+321+(y-554)*3,y), fill='#ffedc9', width=3)
    for x in (156,1124):
        draw.line((x,328,x,588), fill='#162c47', width=11)
        draw.rectangle((x-12,450,x+12,588),fill='#1d4355')
        for y in (449,466,483):
            draw.line((x-12,y,x+12,y+6), fill='#eeba70', width=7)
    for x in range(156,1125,16):
        draw.line((x,345,x,438), fill=(25,37,54,167))
    for y in range(345,439,15):
        draw.line((156,y,1124,y), fill=(25,37,54,198))
    draw.rectangle((151,338,1129,346),fill='#fff4ce')
    draw.line((156,438,1124,438),fill='#fff4ce',width=3)
    for x, y in ((654,152),(686,138),(712,157),(1130,103),(1162,112)):
        draw.line((x-9,y-3,x,y,x+9,y-4),fill='#343955',width=2)
    return image


def ball(angle, radius):
    # Map curved panels onto a spinning, shaded sphere.
    y, x = np.mgrid[-1:1:160j, -1:1:160j]
    r = np.hypot(x, y)
    phase = (np.arctan2(y, x) + angle + r*.91) * 3 / math.tau % 1
    colors = np.array([[255,192,41], [255,250,226], [31,73,143]])
    rgb = colors[(phase * 3).astype(int)]
    light = .78 + .32 * np.sqrt(np.maximum(0, 1-r*r)) - .28*y + .09*x
    pixels = np.dstack(((rgb*light[...,None]).clip(0,255), (r<1)*255))
    return Image.fromarray(pixels.astype('uint8')).resize((2*radius,2*radius), Image.Resampling.LANCZOS)


def animate(target):
    cmd = ['ffmpeg','-v','error','-nostdin','-f','rawvideo','-s','1280x720','-pix_fmt','rgb24',
           '-framerate',str(FPS),'-i','pipe:0','-c:v','libx264','-crf','17','-preset','veryfast',
           '-threads','4','-pix_fmt','yuv420p',str(target)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        try:
            for i in range(len(CHAPTERS)):
                background = court(i)
                for j in range(FPS*2):
                    t = j / (FPS*2)
                    frame = background.copy()
                    radius = round(31+27*(1-t if i % 2 else t))
                    x = round(628 + 558 * (1-t if i % 2 else t))
                    y = round(589 - (447-18*(i%4))*4*t*(1-t))
                    d = ImageDraw.Draw(frame, 'RGBA')
                    d.ellipse((x-radius-8,627,x+radius+8,639), fill=(16,29,56,42+int(80*t**4)))
                    sprite = ball((t+i)*4, radius)
                    frame.paste(sprite,(x-radius,y-radius),sprite)
                    proc.stdin.write(frame.tobytes())
        finally:
            proc.stdin.close()
    if proc.returncode:
        raise RuntimeError('示例球场生成失败')

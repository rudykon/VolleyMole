"""Annual title plates, inspection sheets and local cast comparisons."""
from io import BytesIO
import math
import subprocess

from PIL import Image, ImageDraw, ImageOps

from .annual import CHAPTERS, FPS, fields, line, media, number
from .common import read_json, save_json
from .font_support import DEFAULT_FONT, FONTS, load_font

BRUSH = FONTS / 'MaShanZheng-Regular.ttf'
SERIF = FONTS / 'NotoSerifCJKsc-Regular.otf'
PHOTOS = {'.jpg', '.jpeg', '.png', '.webp'}


def fitted(text, face, size, limit):
    font = load_font(text, face, size)
    if font.getlength(text) > limit:
        font = load_font(text, face, int(size * limit / font.getlength(text)))
    return font


def overlay(text, kind, w, h):
    layer = Image.new('RGBA', (w, h))
    draw = ImageDraw.Draw(layer)
    unit = h / 720
    if kind == 'caption':
        font = fitted(text, DEFAULT_FONT, int(52 * unit), .78 * w)
        for border, color in ((9, 'white'), (6, '#161b26')):
            draw.text((w/2, .84*h), text, anchor='mm', font=font, fill='#ffdc58',
                      stroke_width=int(border * unit), stroke_fill=color)
        return layer
    face = BRUSH if BRUSH.is_file() else SERIF
    title = fitted(text, face, int((164 if len(text) <= 3 else 112) * unit), .76 * w)
    # Feather the edge so the footage remains visible behind the brush lettering.
    for x in range(w):
        alpha = int(155 * max(0, 1 - x/w*1.25)**1.5)
        draw.line((x, 0, x, h), fill=(8, 19, 32, alpha))
    left = int(.068*w)
    y = int(.31*h)
    draw.text((left, y), text, font=title, anchor='lm', fill='#fffbed',
              stroke_width=max(1, int(unit*2)), stroke_fill=(13, 23, 30, 135))
    tag = 'VOLLEY  /  YEARBOOK'
    y += int(title.size * .73)
    draw.rectangle((left, y, left+unit*48, y+unit*6), fill='#fb5538')
    draw.text((left+unit*62, y+unit*2), tag, font=load_font(tag, DEFAULT_FONT, int(16*unit)),
              fill='#fffbed', anchor='lm')
    return layer


def contact_sheet(movie, plan, target):
    rows = [c for c in plan['clips'] if c['first'] or c['effect'] != 'none' or 'caption' in c]
    sheet = Image.new('RGB', (1080, 232 * math.ceil(len(rows)/3)), '#111923')
    draw = ImageDraw.Draw(sheet)
    for i, clip in enumerate(rows):
        local = min(clip['frames'] // 3, 24)
        if 'peak_frame' in clip:
            local = clip['peak_frame'] + 4
        sec = (clip['offset'] + local) / FPS
        result = subprocess.run(['ffmpeg', '-v', 'error', '-nostdin', '-threads', '2',
                                 '-ss', str(sec), '-i', str(movie), '-frames:v', '1',
                                 '-vf', 'scale=352:198', '-threads', '1', '-c:v', 'png',
                                 '-f', 'image2pipe', '-'], capture_output=True)
        if result.returncode or not result.stdout:
            raise RuntimeError(f'无法抽取复核画面 {sec:.2f}s')
        x, y = i % 3 * 360 + 4, i // 3 * 232 + 4
        sheet.paste(Image.open(BytesIO(result.stdout)), (x, y))
        text = f"{sec:06.2f}s   /   {clip['chapter']}   /   {clip['effect']}"
        draw.text((x+4, y+201), text, fill='white', font=load_font(text, DEFAULT_FONT, 14))
    sheet.save(target, quality=92)


def make_card(roster, target):
    root = roster.resolve().parent
    doc = read_json(roster)
    fields(doc, ('cover', 'title', 'people', 'font'), '人物对应图')
    with Image.open(media(root, doc.get('cover'), PHOTOS)) as im:
        cover = ImageOps.exif_transpose(im).convert('RGB')
    face = media(root, doc['font'], {'.ttf', '.ttc', '.otf'}) if 'font' in doc else SERIF
    title = line(doc.get('title', '封面人物对应图'), 'title')
    people = doc.get('people')
    if not isinstance(people, list) or not 1 <= len(people) <= 40:
        raise ValueError('people 需要 1 到 40 组照片')
    columns = min(3, len(people))
    canvas = Image.new('RGB', (columns * 780, 156 + math.ceil(len(people)/columns) * 505), 'white')
    draw = ImageDraw.Draw(canvas)
    draw.text((canvas.width/2, 70), title, fill='black', anchor='mm',
              font=fitted(title, face, 62, canvas.width - 60))
    for index, person in enumerate(people):
        fields(person, ('name', 'photo', 'box'), 'people')
        name = line(person.get('name'), 'name')
        box = person.get('box')
        if not isinstance(box, list) or len(box) != 4:
            raise ValueError('box 需要四个像素坐标')
        l, t, r, b = [int(number(v, 'box')) for v in box]
        if not (l < r <= cover.width and t < b <= cover.height):
            raise ValueError('裁剪框超出封面范围')
        with Image.open(media(root, person.get('photo'), PHOTOS)) as im:
            photo = ImageOps.exif_transpose(im).convert('RGB')
        for j, (source, label) in enumerate(((photo, name), (cover.crop((l,t,r,b)), '封面形象'))):
            x = index % columns * 780 + 30 + j * 370
            y = index // columns * 505 + 156
            tile = ImageOps.contain(source, (350, 396))
            canvas.paste(tile, (x+(350-tile.width)//2, y+(396-tile.height)//2))
            draw.text((x+175, y+434), label, fill='black', anchor='mm',
                      font=fitted(label, face, 32, 340))
    canvas.save(target)


def make_demo(stage):
    from .annual_demo import animate
    animate(stage / 'court.mp4')
    clips = []
    for i, chapter in enumerate(CHAPTERS):
        clip = dict(chapter=chapter, source='court.mp4', start=i*2, end=i*2+2)
        if chapter == 'serve':
            clip.update(server='A', successful=True)
        elif chapter == 'spike':
            clip.update(complete_attack=True, effect='freeze', peak=i*2+1, caption='定格在这一秒')
        elif chapter == 'blooper':
            clip.update(effect='pingpong', peak=i*2+1, caption='倒回去看看')
        clips.append(clip)
    story = stage / 'story.json'
    save_json(story, dict(version=1, titles=CHAPTERS, answer='打！', clips=clips))
    return story

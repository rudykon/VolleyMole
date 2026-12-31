"""Frame-accurate ranking text for the three-second stadium plates.

The source caption and rank stay editable strings. A small RGBA animation is
computed per card; only the type pass is unique to an individual match.
"""
from dataclasses import dataclass
from math import exp, sin
from pathlib import Path
from unicodedata import combining

import numpy as np
from PIL import Image, ImageDraw

from .font_support import load_font

FONT = Path(__file__).with_name('assets') / 'fonts/NotoSansCJKsc-Bold.otf'
if not FONT.is_file():
    # Wheels resolve the released typeface from the installed visual assets.
    from .assets import asset_root
    FONT = asset_root() / 'fonts/NotoSansCJKsc-Bold.otf'
    if not FONT.is_file():
        from .common import DEFAULT_FONT
        FONT = DEFAULT_FONT
INK = (7, 19, 38)
FPS = 30
FRAMES = 3 * FPS


def _smooth(t):
    v = max(0., min(1., t))
    return v * v * (3. - 2. * v)


def _measure(content, maximum, minimum, width, height):
    draw = ImageDraw.Draw(Image.new('L', (1, 1)))
    if content.count('\n') > 6 or not content.strip():
        raise ValueError('请将排名卡标题整理到安全区域内')
    size = max(10, round(maximum))
    while size >= max(5, minimum):
        font = load_font(content, FONT, size)
        box = draw.multiline_textbbox((0, 0), content, font=font, spacing=round(.21 * size), align='center')
        if box[2] - box[0] <= width and box[3] - box[1] <= height:
            return font, box
        size -= max(1, size // 18)
    raise ValueError(f'标题超过安全区域，请在报告副本中调整换行 {content}')


def _plate(text, font, bbox):
    s = font.size
    dx, dy = round(s * .79), round(s * .368)
    w = bbox[2] - bbox[0] + 2 * dx
    h = bbox[3] - bbox[1] + 2 * dy
    d = max(1, round(.26 * s))
    im = Image.new('RGBA', (w, h + max(2, s // 11)))
    draw = ImageDraw.Draw(im)
    draw.polygon([(d, 0), (w - 1, 0), (w - d - 1, im.height - 1), (0, im.height - 1)], fill='#9c570d')
    draw.polygon([(d, 0), (w - 1, 0), (w - d - 1, h), (0, h)], fill='#ffc334')
    draw.line([(d, 0), (w - 1, 0)], fill='#fff7bb', width=max(1, s // 26))
    draw.multiline_text((dx - bbox[0], dy - bbox[1]), text, font=font, fill=INK,
                        align='center', spacing=round(.21 * s))
    return im


def _typeset(ch, font):
    x0, y0, x1, y1 = font.getbbox(ch)
    edge = max(1, round(font.size * .019))
    pad = edge * 4
    w, h = x1 - x0 + pad * 2, y1 - y0 + pad * 2
    face = Image.new('L', (w, h))
    image = Image.new('RGBA', (w, h))
    origin = (pad - x0, pad - y0)
    ImageDraw.Draw(face).text(origin, ch, fill=255, font=font)
    d = ImageDraw.Draw(image)
    for dy, color, sw in [(edge * 3, '#010915b8', edge), (edge, '#1d3553', edge), (0, '#132849', 0)]:
        d.text((origin[0], origin[1] + dy), ch, font=font, fill=color, stroke_width=sw)
    vertical = Image.linear_gradient('L').resize((w, h))
    enamel = Image.composite(Image.new('RGBA', (w, h), '#dceaff'),
                             Image.new('RGBA', (w, h), '#fffdf4'), vertical)
    image.paste(enamel, mask=face)
    return image, x0 - pad, y0 - pad


@dataclass
class Letter:
    image: Image.Image
    x: float
    y: float
    phase: float
    row: int


class Ranking:
    """Entering type follows each camera's movement, then holds for clean reading."""
    def __init__(self, w, h, card):
        tall, s = h > w, min(w, h)
        self.w, self.h = w, h
        self.key = card['clip']
        self.inset = round(h * (.202 if tall else .067) / 2) * 2
        self.height = h - 2 * self.inset
        label, title = card['label'], card['title']
        lf, lb = _measure(label, .058 * s, .024 * s, w * .677, h * .095)
        self.badge = _plate(label, lf, lb)
        self.badge_x = (w - self.badge.width) // 2
        self.badge_y = round(h * (.353 if tall else .235) - self.badge.height * .5) - self.inset
        font, box = _measure(title, s * (.117 if tall else .127), .025 * s, w * .788, h * (.273 if tall else .337))
        self.size = font.size
        self.letters = []
        top = h * .527 - (box[1] + box[3]) / 2 - self.inset
        line_height = font.getbbox('A')[3] + round(.21 * font.size)
        lines = title.split('\n')
        for row, line in enumerate(lines):
            left = w * .5 - font.getlength(line) * .5
            clusters = []
            for ch in line:
                if clusters and (combining(ch) or ch in ('\ufe0f', '\u200d')):
                    clusters[-1] += ch
                else:
                    clusters.append(ch)
            run = ''
            for j, ch in enumerate(clusters):
                run += ch
                if ch.isspace():
                    continue
                image, dx, dy = _typeset(ch, font)
                x = left + font.getlength(run) - font.getlength(ch) + dx
                y = top + row * line_height + dy
                phase = (j + row * 1.9) / max(1., len(clusters) - 1 + 1.9 * (len(lines) - 1))
                if self.key == 'dive':
                    phase = 1. - phase
                if self.key == 'spin':
                    phase = abs(phase * 2 - 1)
                self.letters.append(Letter(image, x, y, phase, row))
        self._held = None

    def _build(self, f):
        out = Image.new('RGBA', (self.w, self.height))
        if f < 6 or f >= 86:
            return out
        u = _smooth((f - 5.) / 8.)
        gone = _smooth((f - 76.) / 9.)
        sign = 1 if self.key in ('dive', 'line') else -1
        if u > 0 and gone < 1:
            dx = self.size * sign * (.895 * (1. - u) - .632 * gone)
            badge = self.badge
            if u < 1. or gone:
                badge = badge.copy()
                badge.putalpha(badge.getchannel('A').point(lambda a: a * u * (1. - gone)))
            out.alpha_composite(badge, (self.badge_x + round(dx), self.badge_y))
        for letter in self.letters:
            age = f - 8. - letter.phase * 5.2
            if age <= 0.:
                continue
            out_at = 74. + 3.6 * (1. - letter.phase)
            leave = _smooth((f - out_at) / 7.2)
            if leave >= 1.:
                continue
            entry = _smooth(age / 8.15)
            v = 1. - entry
            beat = exp(-((age - 7.6) / 2.36)**2) * sin(.64 * (age - 6.8)) if age < 14 else 0.
            dx, dy, angle = 0., .651 * v - .061 * beat - .356 * leave, 0.
            if self.key == 'spin':
                angle = 12. * v * (1 - 2 * letter.phase)
                dx = (.5 - letter.phase) * v * .38
            elif self.key == 'line':
                dx = -.704 * v + .736 * leave
                dy *= .25
            elif self.key == 'tape':
                angle = -5.2 * v
                dx = v * (-.239 if letter.row % 2 == 0 else .239)
            elif self.key == 'dive':
                angle = 8.5 * v
                dy *= -1.
            image = letter.image
            if abs(angle) > .1:
                image = image.rotate(angle, resample=Image.Resampling.BICUBIC, expand=True)
            visibility = _smooth(age / 5.25) * (1. - leave)
            if visibility < .999:
                image = image.copy()
                image.putalpha(image.getchannel('A').point(lambda a: a * visibility))
            x = round(letter.x + dx * self.size - (image.width - letter.image.width) / 2)
            y = round(letter.y + dy * self.size - (image.height - letter.image.height) / 2)
            out.alpha_composite(image, (x, y))
        return out

    def frame(self, f):
        """One-based 30 fps. The central glint is deliberately restricted to opaque type."""
        if not 1 <= f <= FRAMES:
            raise IndexError(f)
        if 28 <= f <= 73:
            if self._held is None:
                self._held = self._build(46)
            if not 30 <= f <= 51:
                return self._held
            out = self._held.copy()
            vx = -.12 + 1.25 * (f - 30) / 21.
            # Limit this calculation to the moving strip. This keeps the temporary
            # arrays small when a card is rendered at full 4K.
            left = max(0, int((vx - .27) * self.w))
            right = min(self.w, int((vx + .27) * self.w) + 1)
            x = (np.arange(left, right, dtype='f') + .5) / self.w
            y = (np.arange(self.height, dtype='f')[:, None] + .5) / self.height
            band = np.exp(-((x + .165 * (y - .5) - vx) / .057)**2)
            value = np.asarray(out.crop((left, 0, right, self.height))).copy()
            amount = (.491 * band * (value[:,:,3].astype('f') / 255.))[:,:,None]
            value[:,:,:3] = np.clip(value[:,:,:3] + (np.array([255.,214.,91.], 'f') - value[:,:,:3]) * amount, 0, 255)
            out.paste(Image.fromarray(value), (left, 0))
            return out
        return self._build(f)

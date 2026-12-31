"""Code-native identity, studio objects and restrained chapter transitions.

All geometry is decorative. It is never an inferred ball path or match statistic.
No additional downloads, random state, or generated bitmap dependencies.
"""
from functools import lru_cache
from pathlib import Path
import math

from .title_templates import FONTS, get_template, text_layer


def regular_font(language='zh', *, template=None):
    """Respect the sumi typeface for every label, including Latin metadata."""
    if template is not None and get_template(template).style == 'sumi':
        return get_template(template).font
    candidates = ((FONTS/'NotoSansCJKsc-Regular.otf',
                   FONTS/'NotoSansCJK-Regular.ttc',
                   Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'),
                   FONTS/'NotoSansCJKsc-Bold.otf') if language == 'zh' else
                  (FONTS/'NotoSans-Regular.ttf',
                   Path('/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf'),
                   FONTS/'NotoSans-Bold.ttf'))
    return next((path for path in candidates if path.is_file()), candidates[-1])


def mix(a, b, amount):
    return tuple(round(x*(1-amount)+y*amount) for x, y in zip(a, b))


def smooth(value):
    value = max(0., min(1., value))
    return value*value*(3-2*value)


def wordmark(canvas, position, color, template):
    """A small court/ball symbol and quiet wordmark, drawn at double resolution."""
    from PIL import Image, ImageDraw
    mark = Image.new('RGBA', (64, 64))
    draw = ImageDraw.Draw(mark)
    draw.ellipse((7, 7, 57, 57), outline=color, width=3)
    draw.arc((4, 5, 51, 53), 280, 95, fill=color, width=3)
    draw.arc((12, 13, 62, 60), 95, 270, fill=color, width=3)
    draw.line((14, 17, 48, 47), fill=color, width=3)
    x, y = position
    canvas.alpha_composite(mark.resize((30, 30), Image.Resampling.LANCZOS), (x, y))
    label = text_layer('VolleyMole', 19, color, 185, template,
                       font_path=(regular_font(template=template) if get_template(template).style == 'sumi'
                                  else FONTS/'NotoSans-Bold.ttf'))
    canvas.alpha_composite(label, (x+35, y-2))


@lru_cache(maxsize=8)
def studio_ball(size, base, accent, dark=False):
    """An original eighteen-panel sphere with broad studio light and fine seams.

    Cube-face coordinates partition the sphere into six groups of three panels.
    The lighting is analytical and deterministic, so previews and exports agree.
    """
    import numpy as np
    from PIL import Image
    size = int(size)
    y, x = np.mgrid[0:size, 0:size].astype(np.float32)
    x = (x-(size-1)/2)/(size*.475)
    y = (y-(size-1)/2)/(size*.475)
    radius = x*x+y*y
    z = np.sqrt(np.maximum(0, 1-radius))
    normals = np.stack((x, -y, z), axis=-1)
    yaw, tilt = .62, -.44
    ry = np.array([[math.cos(yaw), 0, math.sin(yaw)], [0, 1, 0],
                   [-math.sin(yaw), 0, math.cos(yaw)]], dtype=np.float32)
    rz = np.array([[math.cos(tilt), -math.sin(tilt), 0],
                   [math.sin(tilt), math.cos(tilt), 0], [0, 0, 1]], dtype=np.float32)
    coords = normals @ (ry @ rz)
    absolute = np.abs(coords)
    face = np.argmax(absolute, axis=-1)
    major = np.maximum(np.max(absolute, axis=-1), 1e-5)
    u = np.choose(face, (coords[..., 1], coords[..., 2], coords[..., 0]))/major
    v = np.choose(face, (coords[..., 2], coords[..., 0], coords[..., 1]))/major
    lane = np.clip(((u+1)*1.5).astype(int), 0, 2)
    colored = ((face+lane) % 3 == 0)
    material = np.where(colored[..., None], np.array(accent), np.array(base)).astype(np.float32)
    boundary = np.minimum(1-np.abs(u), 1-np.abs(v))
    seam_distance = np.minimum(boundary, np.minimum(np.abs(u-1/3), np.abs(u+1/3)))
    groove = np.exp(-np.square(seam_distance/.010))
    lip = np.exp(-np.square((seam_distance-.016)/.006))
    light = np.array([-.42, .58, .70], dtype=np.float32)
    light /= np.linalg.norm(light)
    diffuse = np.maximum(0, normals @ light)
    half = light + np.array([0, 0, 1], dtype=np.float32)
    half /= np.linalg.norm(half)
    specular = np.maximum(0, normals @ half)**(26 if dark else 48)
    rim = (1-z)**3
    # Fine deterministic leather texture is subordinate to silhouette and light.
    grain = np.sin(x*431+y*127)*np.sin(y*359-x*67)
    pixels = material*(.29+.71*diffuse[..., None])
    pixels *= 1-.48*groove[..., None]
    pixels += (specular*(68 if dark else 27)+rim*17+lip*9+grain*.6)[..., None]
    alpha = np.clip((1-radius)*size*.45, 0, 1)*255
    rgba = np.dstack((np.clip(pixels, 0, 255), alpha)).astype('uint8')
    return Image.fromarray(rgba)


def orbit(canvas, box, color, phase=0., width=1):
    """A restrained editorial orbit, with a single travelling registration dot."""
    from PIL import ImageDraw
    draw = ImageDraw.Draw(canvas)
    draw.arc(box, 192, 349, fill=color, width=width)
    draw.arc(box, 12, 150, fill=color, width=width)
    x0, y0, x1, y1 = box
    angle = math.radians(325+phase*8)
    x = (x0+x1)/2+(x1-x0)/2*math.cos(angle)
    y = (y0+y1)/2+(y1-y0)/2*math.sin(angle)
    draw.ellipse((x-3, y-3, x+3, y+3), fill=color)


class SuiteTransitionRenderer:
    """Two 400 ms gestures; exact endpoints and an uninterrupted 2.2 s hold.

    Only opacity and a soft reveal edge change on match footage. No crop, zoom,
    chromatic aberration or simulated camera motion is applied to the match.
    """
    def __init__(self, suite, before, card, after, total=90, ramp=12):
        import numpy as np
        if ramp < 2 or total < ramp*2:
            raise ValueError('转场帧数不足')
        if before.shape != card.shape or after.shape != card.shape or card.ndim != 3 or card.shape[2] != 3:
            raise ValueError('转场输入必须为同尺寸 BGR 三通道帧')
        self.before, self.card, self.after = before, card, after
        self.total, self.ramp, self.suite = total, ramp, suite
        h, w = card.shape[:2]
        y, x = np.mgrid[0:h, 0:w].astype(np.float32)
        x /= max(1, w-1)
        y /= max(1, h-1)
        fields = {
            'matchday': .82*x+.18*y,
            'atelier': x,
            'sumi': .15*x+.85*y,
            'aurora': np.hypot(x-.5, (y-.58)*.6),
            'archive': .3*x+.7*y,
            'sunlit': .65*x+.35*y+.08*np.sin((.7*x-.5*y)*6*math.pi),
            'kinetic': np.hypot(x-.5, (y-.62)*1.35),
        }
        field = fields[suite.name]
        self.field = ((field-field.min())/max(float(np.ptp(field)), 1e-6))[..., None]

    def _gesture(self, old, new, progress, reverse=False):
        import numpy as np
        if progress <= 0:
            return old.copy()
        if progress >= 1:
            return new.copy()
        p = smooth(progress)
        field = 1-self.field if reverse else self.field
        spread = {
            'matchday': .45, 'atelier': .75, 'sumi': .95,
            'aurora': .85, 'archive': 1.35,
            'sunlit': .55, 'kinetic': .22,
        }[self.suite.name]
        mask = np.clip((p*(1+spread)-field)/spread, 0, 1)
        mask = mask*mask*(3-2*mask)
        pixels = old.astype(np.float32)*(1-mask)+new.astype(np.float32)*mask
        # Sleek luminous leading-edge accent highlight for Studio 3D suites;
        # vanishes identically at progress==0 and progress==1, no geometric distortion.
        edge_gain = {'sunlit': .24, 'kinetic': .22}.get(self.suite.name, 0.0)
        if edge_gain:
            # Concentrated frontier gleam peaking strictly along the moving reveal boundary
            frontier = np.power(4.0 * mask * (1.0 - mask), 2.2) * (1.0 - abs(2.0 * p - 1.0) ** 3)
            accent_bgr = np.array(self.suite.accent[::-1], dtype=np.float32)[None, None, :]
            if self.suite.dark:
                pixels = pixels + frontier * accent_bgr * edge_gain
            else:
                pixels = pixels * (1.0 - frontier * edge_gain * .35) + accent_bgr * (frontier * edge_gain * .55)
        return np.clip(np.rint(pixels), 0, 255).astype('uint8')

    def frame(self, index):
        if not 0 <= index < self.total:
            raise ValueError('转场帧索引越界')
        if index < self.ramp:
            return self._gesture(self.before, self.card, index/(self.ramp-1))
        if index >= self.total-self.ramp:
            return self._gesture(self.card, self.after,
                                 (index-(self.total-self.ramp))/(self.ramp-1), True)
        return self.card.copy()

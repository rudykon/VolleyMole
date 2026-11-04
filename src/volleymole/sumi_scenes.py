"""Eight art-directed sumi scenes, composable independently of match analysis.

This is a scene library, not an action classifier. Choosing a pose or a chapter
does not assert that an event occurred. Match footage is supplied explicitly.
"""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import math

from .assets import asset_root
from .font_support import normalize_text
from .studio_graphics import mix, smooth
from .title_templates import get_template, text_layer

SIZE = (720, 1280)
PAPER = (246, 244, 237)
INK = (36, 47, 43)
MUTED = (117, 123, 113)
RED = (158, 62, 45)
ART = asset_root()/'illustrated/themes/ink'
TEMPLATE = 'sumi-zh'


@dataclass(frozen=True)
class SceneSpec:
    name: str
    label: str
    chapter: str
    heading: str
    note: str
    seconds: float
    description: str


SCENES = (
    SceneSpec('opening','起卷','序','墨间回合','以球会友，以墨留影。',4.,
              '错列竖题与小楷双行落款；先留白，再落墨。'),
    SceneSpec('serve','发球','起','起势','从这一球开始。',3.,
              '短发男球员跃起发球，竖题与手臂共同向上。'),
    SceneSpec('set','二传','承','承接','衔接之间，自有默契。',3.,
              '短发女二传腾空托球，侧身手势把视线送向留白。'),
    SceneSpec('attack','进攻','凌','凌空','起跳之后，只看这一瞬。',3.,
              '纵向题字压住左侧，起跳人物展开右侧动势。'),
    SceneSpec('save','救球','守','不落','贴近地面，留住这一瞬。',3.,
              '横题与低位横构图；一笔掠过，人物贴地展开。'),
    SceneSpec('rally','长回合','续','来回之间','一拍，再一拍。',4.,
              '低位防守与高位拦网错层呼应，展现不同球员的身形和动作。'),
    SceneSpec('replay','回放','观','再看这一瞬','触球前后，慢一点看。',5.,
              '题字与实拍窗口分层，慢放信息单独呈现。'),
    SceneSpec('outro','收尾','终','下次，球场见。','致每一次认真起跳。',4.,
              '两位队友轻轻击掌，把比赛的收尾留给场上的人。'),
)
SCENE_IDS = tuple(scene.name for scene in SCENES)
CHARACTER_ASSETS = ('volley_serve_male_v3', 'volley_jump_set_v3',
                    'volley_block_male_v3', 'volley_defend_v3', 'volley_highfive_v3')


def scene_spec(name):
    for scene in SCENES:
        if scene.name == name:
            return scene
    raise ValueError(f'未知水墨场景：{name}')


def scene_assets():
    """Reproducible dependencies for any caller that caches rendered scenes."""
    from .font_support import font_assets
    return list(dict.fromkeys([Path(__file__), Path(__file__).with_name('studio_graphics.py'),
        Path(__file__).with_name('title_templates.py'),
        *font_assets(get_template(TEMPLATE).font,get_template(TEMPLATE).display_font),
        *[ART/f'{name}.png' for name in ('volley_ball','volley_spike','volley_dive',*CHARACTER_ASSETS)]]))


@lru_cache(maxsize=1)
def paper():
    """Quiet stationary fibres, with no temporal noise or distracting vignette."""
    import numpy as np
    from PIL import Image, ImageFilter
    rng = np.random.default_rng(608)
    fibre = rng.normal(0, .7, (1280, 720, 1))
    y, x = np.mgrid[0:1280,0:720].astype(np.float32)
    light = 1.1*np.exp(-(((x-260)/600)**2+((y-460)/950)**2))
    base = np.clip(np.array(PAPER)+fibre+light[:,:,None],0,255).astype('uint8')
    return Image.fromarray(base).convert('RGBA')


@lru_cache(maxsize=24)
def art_image(name, box):
    from PIL import Image
    with Image.open(ART/f'{name}.png') as raw:
        art = raw.convert('RGBA')
    alpha = art.getchannel('A')
    if alpha.getextrema()[0] != 0 or alpha.getbbox() is None:
        raise ValueError('水墨形象需要非空透明图层')
    # Near-transparent export specks otherwise make a tall figure fit as a
    # square. Measure the visible paint, leaving padding for its fine edges.
    bounds = alpha.point(lambda value:255 if value>8 else 0).getbbox()
    if bounds is None:raise ValueError('水墨形象没有可见笔迹')
    x0,y0,x1,y1=bounds
    art = art.crop((max(0,x0-12),max(0,y0-12),min(art.width,x1+12),min(art.height,y1+12)))
    art.thumbnail(box, Image.Resampling.LANCZOS)
    return art


def _fade(layer, opacity):
    if opacity >= 1:
        return layer
    result = layer.copy()
    result.putalpha(result.getchannel('A').point(lambda v:round(v*max(0.,opacity))))
    return result


def brush(points, width=15, opacity=34, seed=1):
    """Draw an original tapered brush gesture, using translucent dry bristles.

    It is a decorative mark; it never depicts a tracked ball trajectory.
    """
    import numpy as np
    from PIL import Image, ImageDraw, ImageFilter
    rng = np.random.default_rng(seed)
    layer = Image.new('RGBA', SIZE)
    draw = ImageDraw.Draw(layer)
    p = np.asarray(points,dtype=float)
    t = np.linspace(0,1,150)
    curve = ((1-t)**3)[:,None]*p[0]+(3*(1-t)**2*t)[:,None]*p[1]+(3*(1-t)*t*t)[:,None]*p[2]+(t**3)[:,None]*p[3]
    tangent = np.gradient(curve,axis=0)
    normal = np.column_stack((-tangent[:,1],tangent[:,0]))
    normal /= np.maximum(1e-4,np.linalg.norm(normal,axis=1))[:,None]
    taper = np.sin(np.pi*t)**.65*(.88+.12*np.cos(t*12))
    outer = width*taper
    outline = np.vstack((curve+normal*outer[:,None],(curve-normal*outer[:,None])[::-1]))
    draw.polygon([tuple(point) for point in outline],fill=INK+(max(1,opacity//3),))
    # Bristles follow the same gesture but deposit subtly uneven amounts of ink.
    for i in range(24):
        offset = rng.uniform(-.8,.8)*width
        noise = rng.normal(0,.25,len(t))
        stroke = curve+normal*(offset*taper+noise)[:,None]
        start = int(rng.integers(0,12));end=int(rng.integers(134,150))
        draw.line([tuple(point) for point in stroke[start:end]],
                  fill=INK+(int(rng.uniform(.35,1.)*opacity),),width=1)
    return layer.filter(ImageFilter.GaussianBlur(.22))


class SumiScene:
    """A deterministic layered 9:16 scene with glyph-measured composition.

    `image()` returns a settled poster; `frame(index, total)` adds restrained
    ink/figure reveals. Optional footage is always supplied by the caller.
    """
    def __init__(self, name, *, rank=None, top_k=10, playback_rate=2/3):
        from PIL import Image, ImageDraw
        self.spec = scene_spec(name)
        self.name = name
        if type(playback_rate) not in (float,int) or not math.isfinite(playback_rate) or not .5 <= playback_rate <= 1:
            raise ValueError('回放速度须在 0.5–1.0 之间')
        self.playback_rate = playback_rate
        self.background = paper().copy()
        self.ink = Image.new('RGBA',SIZE)
        self.foreground = Image.new('RGBA',SIZE)
        self.figures = []
        self.text_bounds = []
        self.video_box = (58,540,662,980) if name=='replay' else None
        self._text('墨间回合',18,(63,72),color=MUTED,tracking=3)
        self._text(self.spec.chapter,18,(640,72),color=RED,align='right')
        # One quiet marker, with no repeating logo bar or ornamental footer grid.
        self._text('VOLLEYMOLE',10,(64,1204),color=MUTED,tracking=2,latin=True)
        self._text('墨间 · '+self.spec.label,13,(650,1201),color=MUTED,align='right',tracking=1)
        if rank is not None:
            from .illustrated import rank_label
            self._text(rank_label(rank,top_k,TEMPLATE),18,(64,150),color=RED,tracking=1)

        if name=='opening':
            self._vertical('墨间',114,(480,246),gap=18)
            self._vertical('回合',114,(351,383),gap=18)
            self._figure('volley_ball',(254,254),(229,819),motion=(1.1,-1.4))
            self.ink=brush(((88,957),(60,715),(185,569),(342,563)),18,25,4)
            self._text('以球会友',32,(70,1050),tracking=5,calligraphy=True)
            self._text('以墨留影',32,(108,1100),tracking=5,calligraphy=True)
            self._seal((568,813),'起卷')
        elif name=='serve':
            self._vertical('起势',136,(105,245),gap=22)
            self._figure('volley_serve_male_v3',(390,605),(438,759),motion=(.7,-2.7))
            self.ink=brush(((278,1044),(491,982),(603,730),(603,458)),17,34,8)
            self._vertical('发球',19,(617,354),gap=8,color=MUTED)
            self._text(self.spec.note,29,(65,1094),tracking=2,calligraphy=True)
            self._seal((106,703),'起势')
        elif name=='set':
            self._text('承接',116,(63,233),tracking=12)
            self._text('二传 · 衔接之间',20,(68,384),color=MUTED,tracking=2)
            self._figure('volley_jump_set_v3',(390,596),(435,764),motion=(.6,-1.7))
            self.ink=brush(((121,646),(104,925),(315,1071),(612,1016)),16,33,12)
            self._vertical('下一拍',20,(114,604),gap=12,color=MUTED)
            self._text(self.spec.note,28,(65,1091),tracking=2,calligraphy=True)
            self._seal((603,407),'承接')
        elif name=='attack':
            self._vertical('凌空',136,(105,245),gap=20)
            self._figure('volley_spike',(481,593),(425,773),motion=(1.9,-2.1))
            self.ink=brush(((164,1033),(187,806),(502,658),(613,475)),19,39,15)
            self._text('进攻',20,(601,260),color=MUTED,align='right',tracking=3)
            self._text(self.spec.note,28,(65,1094),tracking=2,calligraphy=True)
            self._seal((107,691),'凌空')
        elif name=='save':
            self._text('不落',156,(65,235),tracking=19)
            self._text('救球 · 贴地而行',20,(72,427),color=MUTED,tracking=2)
            self._figure('volley_dive',(594,400),(358,793),motion=(2.4,.3))
            self.ink=brush(((65,984),(242,1011),(492,1002),(652,942)),12,57,23)
            self._text(self.spec.note,28,(65,1095),tracking=2,calligraphy=True)
            self._seal((592,403),'不落')
        elif name=='rally':
            self._text('来回之间',91,(360,231),align='center',tracking=6)
            self._text(self.spec.note,29,(360,373),align='center',color=MUTED,tracking=3,calligraphy=True)
            self._figure('volley_block_male_v3',(244,462),(487,686),motion=(.2,-1.8))
            self._figure('volley_defend_v3',(357,323),(250,925),delay=.08,motion=(1.1,.4))
            self.ink=brush(((93,1035),(371,1081),(607,806),(608,528)),14,31,34)
            self._text('长回合',19,(69,1125),color=MUTED,tracking=3)
            self._seal((590,446),'接续')
        elif name=='replay':
            self._text('再看',92,(66,227),tracking=7)
            self._text('这一瞬',92,(66,344),tracking=7)
            self._text('慢放',18,(62,494),color=RED,tracking=2)
            speed=f'{playback_rate:.2f}'.rstrip('0').rstrip('.')+'×'
            self._text(speed,19,(656,494),color=INK,align='right',latin=True)
            self._figure('volley_defend_v3',(520,350),(359,761),motion=(.6,-.8))
            self.ink=brush(((72,945),(189,1027),(477,1057),(634,938)),10,28,39)
            self._text(self.spec.note,28,(65,1095),tracking=2,calligraphy=True)
            self._seal((607,352),'回看')
            draw=ImageDraw.Draw(self.foreground)
            for x,y,sx,sy in ((58,540,1,1),(662,540,-1,1),(58,980,1,-1),(662,980,-1,-1)):
                draw.line((x,y,x+sx*14,y),fill=mix(PAPER,INK,.35),width=1)
                draw.line((x,y,x,y+sy*14),fill=mix(PAPER,INK,.35),width=1)
        else:
            self._text('下次，',76,(360,258),align='center',tracking=4)
            self._text('球场见。',76,(360,365),align='center',tracking=4)
            self._text(self.spec.note,27,(360,505),align='center',color=MUTED,tracking=2,calligraphy=True)
            self._figure('volley_highfive_v3',(462,471),(360,836),motion=(.4,-.4))
            self.ink=brush(((180,1063),(276,1103),(435,1103),(541,1060)),5,25,41)
            self._seal((341,1114),'未完')

    def _text(self, text, size, pos, *, color=INK, align='left', tracking=0, latin=False, calligraphy=False):
        text=normalize_text(text)
        template=get_template(TEMPLATE)
        path=template.display_font if size>=40 else template.font
        x,y=pos
        max_width=min(600, round(656-x+8)) if align=='left' else 600
        layer=text_layer(text,size,color,max_width,TEMPLATE,tracking=tracking,font_path=path)
        x=round(x-layer.width/2) if align=='center' else round(x-layer.width) if align=='right' else round(x)
        self.foreground.alpha_composite(layer,(x,round(y)))
        bounds=layer.getchannel('A').getbbox()
        self.text_bounds.append((text,(x+bounds[0],y+bounds[1],x+bounds[2],y+bounds[3])))

    def _vertical(self,text,size,pos,*,gap=12,color=INK):
        from PIL import Image
        x,y=pos
        for character in text:
            template=get_template(TEMPLATE)
            layer=text_layer(character,size,color,size+30,TEMPLATE,
                             font_path=template.display_font if size>=40 else template.font)
            bounds=layer.getchannel('A').getbbox()
            glyph=layer.crop(bounds)
            gx=round(x+(size-glyph.width)/2)
            self.foreground.alpha_composite(glyph,(gx,round(y)))
            self.text_bounds.append((character,(gx,y,gx+glyph.width,y+glyph.height)))
            y += size+gap

    def _seal(self,pos,label):
        from PIL import Image, ImageDraw
        x,y=pos
        stamp=Image.new('RGBA',(78,88))
        draw=ImageDraw.Draw(stamp)
        draw.rounded_rectangle((2,2,74,84),radius=3,fill=RED)
        draw.rectangle((8,8,68,78),outline=PAPER+(190,),width=1)
        # Two small, measured Kai characters, with a fine inner paper keyline.
        for index,char in enumerate(label[:2]):
            glyph=text_layer(char,24,PAPER,60,TEMPLATE)
            stamp.alpha_composite(glyph,((78-glyph.width)//2,8+index*31))
        self.foreground.alpha_composite(stamp.resize((39,44),Image.Resampling.LANCZOS),(x,y))

    def _figure(self,name,box,center,*,delay=0.,motion=(0.,0.)):
        self.figures.append((art_image(name,box),center,delay,motion))

    def image(self,index=45,*,total=90,video_frame=None):
        from PIL import Image,ImageDraw
        if type(index) is not int or type(total) is not int or total<48 or not 0<=index<total:
            raise ValueError('场景动画帧索引或总帧数无效')
        p=index/max(1,total-1)
        canvas=self.background.copy()
        # Reveal a gesture from left to right, with a broad, soft advancing edge.
        progress=smooth(min(1.,index/20))
        if progress < 1:
            import numpy as np
            alpha=np.asarray(self.ink.getchannel('A'),dtype=float)
            x=np.arange(720)
            mask=np.clip((progress*900-x)/180,0,1)
            ink=self.ink.copy()
            ink.putalpha(Image.fromarray(np.rint(alpha*mask).astype('uint8')))
            canvas.alpha_composite(ink)
        else:canvas.alpha_composite(self.ink)

        if video_frame is not None and self.video_box:
            if not isinstance(video_frame,Image.Image):
                raise TypeError('实拍画面须为 Pillow 图像')
            view=video_frame.convert('RGBA')
            x0,y0,x1,y1=self.video_box
            view.thumbnail((x1-x0-12,y1-y0-12),Image.Resampling.LANCZOS)
            vx=x0+(x1-x0-view.width)//2;vy=y0+(y1-y0-view.height)//2
            canvas.alpha_composite(_fade(view,smooth(index/16)),(vx,vy))
        else:
            for art,center,delay,motion in self.figures:
                alpha=smooth((index-delay*total)/17)
                settle=(1-alpha)*9
                t=(p-.5)*2
                dx=motion[0]*math.sin(t*1.1)
                dy=motion[1]*math.sin(t*1.1)+settle
                canvas.alpha_composite(_fade(art,alpha),
                    (round(center[0]+dx-art.width/2),round(center[1]+dy-art.height/2)))
        alpha=smooth(index/13)
        canvas.alpha_composite(_fade(self.foreground,alpha))
        # A short paper dissolve at the end makes scene-to-scene cuts quiet.
        if index>total-10:
            canvas=Image.blend(canvas,self.background,smooth((index-(total-10))/9))
        return canvas.convert('RGB')

    def frame(self,index=45,*,total=90,video_frame=None):
        import cv2
        import numpy as np
        return cv2.cvtColor(np.asarray(self.image(index,total=total,video_frame=video_frame)),cv2.COLOR_RGB2BGR)

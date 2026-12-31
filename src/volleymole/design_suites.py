"""Ten art-directed identities: typography, illustration, 3D PBR stages and motion.

Selection is immutable and explicit. Legacy mix-and-match designs are retained.
"""
from dataclasses import dataclass, asdict
from pathlib import Path
import math
from .common import APP
from .assets import asset_root
from .art_themes import ArtTheme, get_theme
from .title_templates import FONTS, get_template, text_layer, words, format_title
from .studio_graphics import mix, orbit, regular_font, smooth, studio_ball, wordmark
from .studio_3d import SUITE_3D_NAMES, prepare_backdrop_hdr, render_3d_stage, select_3d_episode, studio_3d_asset_paths


@dataclass(frozen=True)
class DesignSuite:
    name: str
    label: str
    collection: str
    art: str
    typography: str
    transition: str
    ink: tuple
    paper: tuple
    accent: tuple
    secondary: tuple
    dark: bool = False

    def template(self, language='zh'):
        if language not in ('zh','en'): raise ValueError('套装语言必须为 zh 或 en')
        return f'{self.typography}-{language}'

    @property
    def theme(self):
        return ArtTheme(self.art,self.label,self.ink,self.paper,(self.accent,self.secondary,self.accent))


SUITES = (
    DesignSuite('matchday','赤线竞技','MATCHDAY','manga','arena','velocity',
                (19,20,23),(246,246,248),(242,91,69),(151,154,162),True),
    DesignSuite('atelier','纸上球场','COURT ATELIER','papercut','editorial','paper',
                (42,45,43),(247,246,242),(174,92,62),(131,143,126)),
    DesignSuite('sumi','墨间回合','INK & MOTION','ink','sumi','ink',
                (39,45,42),(247,246,240),(160,65,50),(139,153,141)),
    DesignSuite('aurora','极光棱镜','PRISM COURT','clay','minimal','prism',
                (13,17,26),(242,245,251),(152,198,238),(174,168,221),True),
    DesignSuite('archive','胶片纪事','COURT ARCHIVE','retro','cinema','film',
                (53,45,39),(243,238,229),(150,98,61),(161,145,121)),
    DesignSuite('sunlit','晴空木场','SUNLIT COURT','papercut','editorial','paper',
                (26,44,72),(249,244,232),(230,158,34),(58,128,196)),
    DesignSuite('kinetic','潮玩波普','POP RALLY','clay','pop','prism',
                (44,30,58),(254,249,241),(246,108,86),(94,198,174)),
)
# The filmed venue has its own moving plates and title renderer. Keep it out
# of the illustrated SuiteCard gallery, but share the live graphics system.
SIDE_OUT = DesignSuite('side-out','场馆 4K','SIDE OUT','manga','arena','fade',
                       (7,19,38),(250,249,242),(255,198,39),(117,193,228),True)
ALL_SUITES = (*SUITES, SIDE_OUT)
SUITE_IDS = ('custom',)+tuple(s.name for s in ALL_SUITES)
EXTRA_ART = asset_root()/'design_suites/aurora-ball.png'


def get_suite(name='custom'):
    if name=='custom': return None
    for suite in ALL_SUITES:
        if suite.name==name: return suite
    raise ValueError(f'未知设计套装：{name}')


def resolve_design(name='custom', language='zh', art='default', title='legacy', transition='fade'):
    """A named suite owns its three component selections; custom stays unchanged."""
    suite=get_suite(name)
    if language not in ('zh','en'): raise ValueError('套装语言必须为 zh 或 en')
    if suite: return suite.art,suite.template(language),suite.transition
    return art,title,transition


def palette(art='default', name='custom'):
    suite=get_suite(name)
    return suite.theme if suite else get_theme(art)


def suite_assets(name='custom'):
    suite=get_suite(name)
    return list(dict.fromkeys([Path(__file__), APP/'studio_graphics.py',
                              regular_font('zh'), regular_font('en')]
                             +([APP/'studio_3d.py', APP/'studio_3d_repertoire.py', APP/'studio_3d_uniforms.py', *studio_3d_asset_paths(suite.name)] if suite and suite.name in SUITE_3D_NAMES else [])
                             +([get_template(suite.template(language)).font for language in ('zh','en')] if suite else [])
                             +([EXTRA_ART] if suite and suite.name=='aurora' else [])))


def design_manifest(name,language='zh'):
    suite=get_suite(name)
    if suite is SIDE_OUT:
        return {**asdict(suite), 'language':language, 'title_template':suite.template(language),
                'identity':'side-out-v2', 'motion_revision':2, 'title_hold_sec':2,
                'hero_motion':'Blender Cycles venue camera, animated type and glint',
                'transition_motion':'90-frame venue plate, full rally retained'}
    is_3d=name in SUITE_3D_NAMES
    return {} if suite is None else {**asdict(suite),'language':language,'title_template':suite.template(language),
        'motion_revision':9 if is_3d else 2,'title_static_hold_sec':2.2,
        'identity':'studio-3d-v9' if is_3d else 'studio-editorial-v2', 'safe_margin_px':56,
        'type_roles':({'headline':'brush_calligraphy','supporting':'kai','metadata':'kai','wordmark':'kai'}
                      if name=='sumi' else {'headline':'display','supporting':'regular','metadata':'regular'}),
        'typography_revision':3 if name=='sumi' else 1,
        'hero_motion':('12-episode tactical multi-athlete living 3D Pixar diorama repertoire (12 unique arenas, 1-5 role- & phase-calibrated C2-smooth FK skeletal teammates/opponents per scene & 12 technical volleyball actions with real foreground net depth occlusion) with interactive PBR ball, live reflections & depth lighting; decorative, not tracking evidence'
                       if is_3d else 'bounded studio drift; decorative geometry, not tracking evidence'),
        'transition_motion':'soft directional reveal; no transform on match footage'}


def hero_path(item,name):
    from .illustrated import illustration_for
    suite=get_suite(name)
    if not suite: raise ValueError('需选择设计套装')
    if name in SUITE_3D_NAMES:return APP/'studio_3d.py'
    if name in ('matchday','atelier'):return APP/'studio_graphics.py'
    return EXTRA_ART if name=='aurora' else illustration_for(item,suite.art)


def _fit_art(path,box):
    from PIL import Image
    with Image.open(path) as source:
        image=source.convert('RGBA')
    if image.getchannel('A').getextrema()[0]!=0: raise ValueError('装饰插图必须有真实透明通道')
    bounds=image.getchannel('A').getbbox()
    if bounds is None: raise ValueError('空白装饰插图')
    # Runtime layout only: fit the painted bounds; preserve every source PNG.
    image=image.crop(bounds)
    image.thumbnail(box,Image.Resampling.LANCZOS)
    return image


class SuiteCard:
    """A quiet title hierarchy, a single hero, and a stable reading interval.

    Work in a 720 × 1280 design space. The moving stage is clipped to 480–1060;
    the headline and footer remain pixel-stable from frame 11 onward.
    """
    def __init__(self,item,title,top_k,name,language='zh'):
        from PIL import Image, ImageDraw, ImageFilter
        from .illustrated import rank_label
        import numpy as np
        self.suite=s=get_suite(name)
        if s is None:raise ValueError('套装标题卡不能使用 custom')
        self.template=s.template(language)
        title=format_title(title,self.template)
        self.name=name
        self.language=language
        bg=s.ink if s.dark else s.paper
        fg=s.paper if s.dark else s.ink
        self.bg_srgb=bg
        self.is_3d=name in SUITE_3D_NAMES
        muted=mix(bg,fg,.57)
        hairline=mix(bg,fg,.16)
        self.background=Image.new('RGBA',(720,1280),bg+(255,))
        # Broad, almost imperceptible light gives the object room to breathe.
        y,x=np.mgrid[0:1280,0:720].astype(np.float32)
        light=np.exp(-(((x-390)/330)**2+((y-775)/320)**2))
        pixels=np.asarray(self.background).copy()
        tint=(12,17,26) if name=='aurora' else ((8,8,10) if s.dark else (-3,-3,-4))
        pixels[:,:,:3]=np.clip(pixels[:,:,:3].astype(float)+light[:,:,None]*np.array(tint),0,255).astype('uint8')
        self.background=Image.fromarray(pixels)
        draw=ImageDraw.Draw(self.background)
        if name in ('sumi','archive'):
            # Sub-pixel paper grain, seeded locally for reproducible verification.
            grain=np.random.default_rng(37).normal(0,.55,(1280,720,1))
            pixels=np.asarray(self.background).copy()
            pixels[:,:,:3]=np.clip(pixels[:,:,:3].astype(float)+grain,0,255).astype('uint8')
            self.background=Image.fromarray(pixels)
            draw=ImageDraw.Draw(self.background)
        self.foreground=Image.new('RGBA',(720,1280))
        front=ImageDraw.Draw(self.foreground)
        wordmark(self.foreground,(56,64),fg,self.template)
        self._text(self.foreground,s.collection,12,muted,664,68,align='right',tracking=1.8,latin=True)
        front.line((56,126,664,126),fill=hairline,width=1)
        centered=name in ('sumi','aurora','kinetic')
        align='center' if centered else 'left'
        anchor=360 if centered else 48
        label=rank_label(item['rank'],top_k,self.template,item.get('collection','highlights'))
        self._text(self.foreground,label,21,s.accent,anchor,174,align=align)
        lines=title.splitlines()
        if not 1<=len(lines)<=2:raise ValueError('套装标题须为一到两行')
        # Long event titles shrink inside their own measured block, never bleed
        # into the object stage. Sumi pairs brush headlines with quiet Kai details.
        size=(84 if language=='zh' else 68)
        if name in ('sumi','archive'):size=76 if language=='zh' else 64
        if name=='sumi' and language=='zh':size=84
        primary=get_template(self.template).display_font
        if name=='matchday' and language=='en':primary=FONTS/'NotoSans-Bold.ttf'
        self._text(self.foreground,lines[0],size,fg,anchor,229,align=align,
                   font=primary,tracking=3 if name=='sumi' and language=='zh' else 0)
        if len(lines)==2:
            self._text(self.foreground,lines[1],28 if language=='zh' else 24,muted,
                       anchor,349,align=align,tracking=2 if name=='sumi' else .3)
        if centered:
            front.line((345,421,375,421),fill=s.accent,width=2)
        else:
            front.line((56,423,90,423),fill=s.accent,width=2)

        # The huge number is quiet enough to read as composition, not a headline.
        if name in ('matchday','atelier','archive','sunlit'):
            self._text(self.background,f'{item["rank"]:02d}',268,
                       mix(bg,fg,.085 if s.dark else .065),40,484,latin=True)
        if name=='atelier':
            draw.rounded_rectangle((85,522,635,1010),radius=22,outline=hairline,width=1)
            draw.line((113,552,148,552),fill=s.accent,width=2)
            draw.line((113,552,113,587),fill=s.accent,width=2)
        elif name=='sumi':
            draw.arc((150,558,570,978),200,525,fill=mix(bg,s.secondary,.28),width=1)
            front.rounded_rectangle((607,969,638,1006),radius=2,fill=s.accent)
            self._text(self.foreground,'一球' if language=='zh' else 'VM',10,s.paper,
                       622,979,align='center')
        elif name=='archive':
            draw.rounded_rectangle((89,526,631,1010),radius=4,outline=mix(bg,s.ink,.27),width=1)
            for px in range(110,620,25):
                draw.rounded_rectangle((px,536,px+9,540),radius=1,fill=hairline)
                draw.rounded_rectangle((px,996,px+9,1000),radius=1,fill=hairline)
        elif name=='aurora':
            draw.ellipse((104,534,616,1046),outline=mix(bg,s.accent,.14),width=1)

        if self.is_3d:
            # Pre-invert the exact 720x580 card backdrop slice so 3D lighting & numerals composite seamlessly
            crop_rgb=np.asarray(self.background.crop((0,480,720,1060)).convert('RGB'))
            self.backdrop_hdr=prepare_backdrop_hdr(name,crop_rgb)
            self.episode=select_3d_episode(name,item)
            self.hero=None
        elif name in ('matchday','atelier'):
            base=(54,57,62) if s.dark else (234,231,219)
            accent=(198,65,47) if s.dark else (142,155,137)
            self.hero=studio_ball(486,base,accent,s.dark).copy()
        else:
            self.hero=_fit_art(hero_path(item,name),{'sumi':(430,456),'aurora':(444,444),'archive':(416,424)}[name])
        self.center=(390 if name in ('matchday','atelier') else 360,782)
        if not self.is_3d:
            shadow=Image.new('RGBA',(720,580))
            sd=ImageDraw.Draw(shadow)
            opacity=65 if s.dark else 20
            sd.ellipse((207,488,557,511),fill=(0,0,0,opacity))
            shadow=shadow.filter(ImageFilter.GaussianBlur(19))
            self.background.alpha_composite(shadow,(0,480))
        self._text(self.foreground,'回合精选' if language=='zh' else 'SELECTED RALLIES',
                   15,muted,48,1085,tracking=.8)
        self._text(self.foreground,f'{item["rank"]:02d} / {top_k:02d}',20,fg,664,1080,
                   align='right',latin=True)
        # Fixed chapter ticks show countdown position, never fabricated metrics.
        gap=7
        tick=(608-gap*(top_k-1))/top_k
        for i in range(top_k):
            x0=56+i*(tick+gap)
            front.rounded_rectangle((x0,1138,x0+tick,1140),radius=1,
                                    fill=s.accent if i==top_k-item['rank'] else hairline)
        self._text(self.foreground,words(self.template,'footer'),16,muted,48,1183)
        self._text(self.foreground,s.label if language=='zh' else 'VOLLEYBALL FILMS',
                   11,muted,664,1227,align='right',tracking=1)

    def _text(self,canvas,text,size,color,x,y,align='left',tracking=0,latin=False,font=None):
        layer=text_layer(text,size,color,624,self.template,tracking=tracking,
                         font_path=font or regular_font('en' if latin else self.language,template=self.template))
        x=round(x-layer.width/2) if align=='center' else x-layer.width if align=='right' else x
        canvas.alpha_composite(layer,(int(x),int(y)))
        return layer

    def image(self,index=45):
        from PIL import Image
        if not 0<=index<90:raise ValueError('标题动画帧索引越界')
        settle=(1-min(1.,index/11))**3
        canvas=self.background.copy()
        if self.is_3d:
            stage_3d=render_3d_stage(self.name,index,self.bg_srgb,backdrop_hdr=self.backdrop_hdr,episode=self.episode)
            canvas.alpha_composite(stage_3d,(0,480))
        else:
            t=(index-45)/30
            amplitude={'matchday':2.5,'atelier':2.,'sumi':1.7,'aurora':4.,'archive':1.4}[self.name]
            dy=16*settle+amplitude*math.sin(t*.85)
            dx=(-12 if self.name=='matchday' else 5)*settle
            scale=1+.006*math.sin(t*.7)
            size=tuple(max(1,round(value*scale)) for value in self.hero.size)
            art=self.hero if size==self.hero.size else self.hero.resize(size,Image.Resampling.LANCZOS)
            stage=Image.new('RGBA',(720,1280))
            if self.name in ('matchday','atelier','aurora'):
                s=self.suite
                bg=s.ink if s.dark else s.paper
                orbit(stage,(73,649,648,968),mix(bg,s.accent,.36),t)
            stage.alpha_composite(art,(round(self.center[0]+dx-art.width/2),
                                      round(self.center[1]+dy-art.height/2)))
            canvas.alpha_composite(stage.crop((0,480,720,1060)),(0,480))
        # Entrance is complete before the readable hold begins.
        if index<11:
            foreground=self.foreground.copy()
            foreground.putalpha(foreground.getchannel('A').point(lambda value:round(value*smooth(index/10))))
            canvas.alpha_composite(foreground,(0,round(10*settle)))
        else:canvas.alpha_composite(self.foreground)
        return canvas.convert('RGB')

    def frame(self,index=45):
        import cv2
        import numpy as np
        return cv2.cvtColor(np.asarray(self.image(index)),cv2.COLOR_RGB2BGR)


def suite_headers(item,top_k,title,name,language='zh'):
    """A compact rank tab and a single line, with generous visible court area."""
    from PIL import Image,ImageDraw
    import cv2
    import numpy as np
    from .illustrated import rank_label
    s=get_suite(name);template=s.template(language)
    canvas=Image.new('RGBA',(720,110))
    draw=ImageDraw.Draw(canvas)
    bg=s.paper if name=='sumi' else s.ink
    fg=s.ink if name=='sumi' else s.paper
    label=text_layer(rank_label(item['rank'],top_k,template,item.get('collection','highlights')),
                     21,fg,253,template,font_path=regular_font(language,template=template))
    right=34+max(212,label.width)
    draw.rounded_rectangle((22,27,right,81),radius=12,fill=bg)
    draw.rounded_rectangle((22,41,25,67),radius=1,fill=s.accent)
    canvas.alpha_composite(label,(28+(right-28-label.width)//2,54-label.height//2))
    heading=text_layer(title.splitlines()[0],26,(250,250,252),684-right-18,template,
                       outline=(16,18,23),outline_width=1)
    canvas.alpha_composite(heading,(right+12,54-heading.height//2))
    def _place(dst, src, dx, dy):
        sx, sy = max(0, -dx), max(0, -dy)
        tx, ty = max(0, dx), max(0, dy)
        if sx < src.width and sy < src.height and tx < dst.width and ty < dst.height:
            dst.alpha_composite(src, (tx, ty), (sx, sy))

    frames=[]
    for i in range(16):
        # Expressive per-suite kinetic arrival; frames[-1] settles identically for audit.
        t_raw=min(1.,i/12)
        progress=1-(1-t_raw)**3
        frame=Image.new('RGBA',canvas.size)
        if name=='sunlit':
            dy=round(14*(1-progress))
            moving=canvas.copy()
            moving.putalpha(moving.getchannel('A').point(lambda value:round(value*progress)))
            _place(frame,moving,0,dy)
        elif name=='kinetic':
            # Joyful elastic overshoot settle before frame 15
            inv=1-t_raw
            bounce=(inv**2.4)*math.cos(t_raw*math.pi*1.5)
            dy=round(18*bounce)
            moving=canvas.copy()
            moving.putalpha(moving.getchannel('A').point(lambda value:round(value*min(1.,i/7))))
            _place(frame,moving,0,dy)
        else:
            p_legacy=1-(1-min(1.,i/10))**3
            moving=canvas.copy()
            moving.putalpha(moving.getchannel('A').point(lambda value:round(value*p_legacy)))
            _place(frame,moving,0,round(-5*(1-p_legacy)))
        frames.append(cv2.cvtColor(np.asarray(frame),cv2.COLOR_RGBA2BGRA))
    return frames


def suite_overlay(path,kind,index,name,language='zh',*,playback_rate=2/3,teaser_count=5,collection='highlights'):
    from PIL import Image,ImageDraw
    s=get_suite(name);template=s.template(language)
    canvas=Image.new('RGBA',(720,1280));draw=ImageDraw.Draw(canvas)
    if kind=='teaser':
        title=('场边趣事' if language=='zh' else 'COURTSIDE MOMENTS') if collection=='bloopers' else words(template,'teaser')
        layer=text_layer(title,32,(250,250,252),620,template,outline=(16,18,23),outline_width=1)
        canvas.alpha_composite(layer,(35,22))
        sub=text_layer(words(template,'teaser_sub'),16,(242,244,248),620,template,
                       font_path=regular_font(language,template=template),outline=(16,18,23),outline_width=1)
        canvas.alpha_composite(sub,(37,70))
        count=max(1,min(5,int(teaser_count)))
        for i in range(count):
            x=45+i*29
            draw.rounded_rectangle((x,110,x+20,112),radius=1,
                                   fill=s.accent if i==index%count else (235,238,244,120))
    else:
        title=text_layer(words(template,'replay'),23,(250,250,252),195,template,
                         font_path=regular_font(language,template=template),outline=(16,18,23),outline_width=1)
        canvas.alpha_composite(title,(29,128))
        speed_text=f'{playback_rate:.2f}'.rstrip('0').rstrip('.')+'×'
        speed=text_layer(speed_text,18,(250,250,252),112,template,
                         font_path=regular_font('en',template=template),outline=(16,18,23),outline_width=1)
        canvas.alpha_composite(speed,(41+title.width,132))
        draw.ellipse((24,143,27,146),fill=s.accent)
    canvas.save(path)


def transition_sound(name):
    """Quiet, paired editorial gestures; never replace or remix match audio."""
    get_suite(name)
    noise,level,low,high={
        'matchday':('pink',.030,900,4100),
        'atelier':('pink',.018,600,2700),
        'sumi':('brown',.014,250,1600),
        'aurora':('pink',.020,1400,4800),
        'archive':('brown',.016,350,2300),
        'sunlit':('pink',.018,450,2400),
        'kinetic':('pink',.020,700,3200),
    }[name]
    return (f'anoisesrc=d=0.4:c={noise}:r=48000:a={level}:seed=42,'
            f'highpass=f={low},lowpass=f={high},afade=t=in:d=0.08,afade=t=out:st=0.14:d=0.26,'
            'asplit=2[a][b];[b]adelay=2600[b2];[a][b2]amix=inputs=2:normalize=0,apad,atrim=duration=3')

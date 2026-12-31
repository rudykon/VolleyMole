"""Presentation-only review page for the seven renderable studio identities."""

SUITE_NOTES = {
    'matchday': ('把力量，收在一瞬。', '石墨黑与一笔暖红。十八片球面在柔光中显形，大号名次退到背景，动作标题留在视线的第一层。', '石墨 / 竞技'),
    'atelier': ('给每一次配合，留白。', '暖白底、鼠尾草绿与陶土色。规则网格和细线球场托起一颗哑光排球，像翻开一本关于运动的刊物。', '暖白 / 编辑'),
    'sumi': ('动静之间，恰好一球。', '楷体题签、墨色动作与克制的朱砂印记。柔和纸感和大面积留白，让运动中的停顿也成为画面。', '宣纸 / 水墨'),
    'aurora': ('让光，跟着球走。', '冷白文字落在深蓝空间。玻璃球、微弱光晕与缓慢浮动构成一个焦点，边缘的轨道只留下细细一笔。', '冷光 / 玻璃'),
    'archive': ('把日常，留成一帧。', '温暖的胶片纸色、衬线标题和细齿孔取景框。人物像被收藏的比赛剪影，低饱和琥珀色贯穿片头与回放。', '胶片 / 纪事'),
    'sunlit': ('木场飞跃，攻防尽显。', '12 套独立 3D Pixar 排球专项动作剧集轮换（四号位强攻、双人高墙拦网、凌空跳传、底线大力跳发、鱼跃救球、三号位短平快攻、后三进攻、网前轻吊、一传垫球、二号位背飞、二传背传、防反起球），按战术需求自然编排 1–5 名职责与时序明确的队友与对手（先手传扣、掩护牵制、延迟起跳与双人封网），全套 C² 连续原生 30fps 骨骼动画与前景球网真实遮挡。', '3D 12剧集 / 战术攻防 30fps'),
    'kinetic': ('好球和笑点，一起弹起来。', '12 套独立 3D 潮玩微缩排球专项动作剧集轮换（鱼跃救球、四号位暴扣、凌空跳传、单/双人拦网、大力跳发、短平快攻、网前轻吊、一传垫球、后三进攻、二传背传、防反起球），按每幕战术自然编排 1–5 名分工明确的队友与对手手办同场对抗（含同队双人拦网与背传假动作），真实球网前后遮挡，十佳球全程零重复切换。', '3D 12剧集 / 潮玩攻防 30fps'),
}


def gallery_html(sections, live):
    scope = ('样片复用已有剪辑记录中的同一段比赛，包含预告、标题、原速片段与慢回放。'
             if live else '样片展示真实渲染的标题与转场；当前没有接入比赛录像。')
    return '''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>VolleyMole · Studio collection</title><link rel="icon" href="data:,"><style>
:root{color-scheme:light;--ink:#202124;--muted:#787a80;--line:#dedee2;--paper:#f5f5f7}
*{box-sizing:border-box}html{scroll-behavior:smooth;scroll-padding-top:100px}body{margin:0;background:var(--paper);color:var(--ink);font-family:Inter,-apple-system,BlinkMacSystemFont,"Noto Sans",system-ui,sans-serif;-webkit-font-smoothing:antialiased}
a{color:inherit;text-decoration:none}button{font:inherit}main{max-width:1200px;margin:auto;padding:0 40px}
.masthead{display:flex;align-items:center;justify-content:space-between;height:88px;border-bottom:1px solid var(--line);font-size:13px}.brand{font-size:19px;font-weight:650;letter-spacing:-.6px}.edition,.eyebrow,.index{font-size:11px;letter-spacing:2px;color:var(--muted)}
header{padding:84px 0 50px}h1{font-size:clamp(48px,6.5vw,82px);line-height:1.14;letter-spacing:-3px;font-weight:600;margin:24px 0 28px}header p{font-size:17px;color:var(--muted);line-height:1.9;max-width:640px}.overview{width:100%;height:auto;display:block;border-radius:12px;margin:12px 0 20px}
.jump{display:flex;gap:26px;justify-content:center;flex-wrap:wrap;padding:14px 0 42px;font-size:13px;color:#61636a}.jump a:hover{color:#151619}
.toolbar{display:flex;gap:6px;position:sticky;top:0;z-index:3;padding:17px 0;background:#f5f5f7ed;backdrop-filter:blur(18px);border-bottom:1px solid var(--line)}button{border:0;border-radius:20px;background:transparent;color:var(--muted);padding:10px 21px;cursor:pointer;font-size:13px}button.active{background:var(--ink);color:white}button:focus-visible,a:focus-visible{outline:2px solid #2475d1;outline-offset:5px}
section{display:grid;grid-template-columns:1fr 360px;gap:104px;padding:80px 40px;border-bottom:1px solid var(--line)}.info{padding-top:45px}h2{font-size:42px;letter-spacing:-1.6px;font-weight:550;margin:24px 0 18px}.lead{font-size:23px;line-height:1.6;letter-spacing:-.4px}.info p:not(.lead){color:var(--muted);font-size:15px;line-height:1.95;max-width:350px}.swatches{display:flex;gap:9px;margin:29px 0}.swatches i{width:24px;height:24px;border-radius:50%;box-shadow:inset 0 0 0 1px #0000000c}.tags{display:flex;flex-wrap:wrap;gap:8px;margin:28px 0}.tags span{border:1px solid var(--line);padding:6px 11px;border-radius:7px;font-size:11px;color:#65676d}code{font-size:11px;color:#93959b}
video{width:100%;display:block;border-radius:15px;box-shadow:0 16px 48px #16182015;background:#111318}nav{display:flex;gap:16px;flex-wrap:wrap;margin:19px 0;font-size:11px;color:#62666e}nav a:hover{text-decoration:underline}.header{width:100%;background:#81868b;border-radius:8px;border:1px solid #ffffff30}
.method{display:grid;grid-template-columns:repeat(3,1fr);gap:34px;padding:62px 0}.method h3{font-size:15px;font-weight:600;margin:14px 0}.method p{font-size:13px;color:var(--muted);line-height:1.9}.step{font-size:11px;color:#9a9ba1;font-variant-numeric:tabular-nums}footer{padding:30px 0 44px;border-top:1px solid var(--line);font-size:11px;line-height:1.9;color:var(--muted)}[hidden]{display:none!important}
@media(max-width:860px){main{padding:0 24px}section{gap:40px;padding:55px 0;grid-template-columns:1fr 310px}.info{padding-top:20px}h2{font-size:32px}.lead{font-size:19px}}
@media(max-width:640px){header{padding:52px 0 24px}h1{letter-spacing:-2px}.edition{font-size:9px;letter-spacing:1px}section{grid-template-columns:1fr;gap:24px}.info{padding-top:0}.visual{max-width:360px;width:100%;margin:auto}.info p:not(.lead){max-width:none}.swatches{margin:20px 0}.tags{margin:20px 0}.jump{gap:16px;font-size:11px}.method{grid-template-columns:1fr;gap:12px}.overview{border-radius:5px}}
@media(prefers-reduced-motion:reduce){html{scroll-behavior:auto}}
</style></head><body><main>
<div class="masthead"><a class="brand" href="#">◉ VolleyMole</a><span class="edition">STUDIO COLLECTION / 09</span></div>
<header><div class="eyebrow">THE ART OF THE EVERYDAY GAME</div><h1>让好球，<br>被好好看见。</h1><p>七种气质，同一种专注；含两套 3D Pixar 排球专项多剧集骨骼动画系列（共 24 个独立 3D 球场场景 × 24 套无描边 3D 排球骨骼角色，按每幕战术自然编排 1–5 名定位与时序分明、同队同色队服的队友与对手，全 24 幕真实前景球网前后遮挡、零抖动原生 30fps C² 动画，按排球动作语义与名次自动切换，十佳球全程零重复）。每套包含中文和英文版本。</p></header>
<img class="overview" src="overview.png" alt="全部模板的真实渲染画面对比">
<div class="jump"><a href="#matchday">01 赤线竞技</a><a href="#atelier">02 纸上球场</a><a href="#sumi">03 墨间回合</a><a href="#aurora">04 极光棱镜</a><a href="#archive">05 胶片纪事</a><a href="#sunlit">06 晴空木场</a><a href="#kinetic">07 潮玩波普</a></div>
<div class="toolbar"><button class="active" data-lang="zh">中文</button><button data-lang="en">English</button></div>
''' + sections + '''
<div class="method"><div><span class="step">01 / TYPE</span><h3>一眼读懂，再停留。</h3><p>标题、辅助文案与元信息使用独立字级。中文与英文分别适配，长标题按实际字形测量。</p></div><div><span class="step">02 / MOTION</span><h3>入场有节奏，阅读有时间。</h3><p>0.4 秒柔和揭幕，2.2 秒稳定阅读。形象轻微浮动，名次与标题保持清晰。</p></div><div><span class="step">03 / THE GAME</span><h3>画面的中心，交给比赛。</h3><p>紧凑角标、透明回放提示与实际倍速。原速保留现场声，转场声音只做轻微点缀。</p></div></div>
<footer>''' + scope + '''<br>此页用于检视呈现效果，不代表重新完成了整场分析或动作复核。球体、轨道与插画为设计元素。定稿包继续使用其封存版本。</footer>
</main><script>
document.querySelectorAll('[data-lang]').forEach(button=>button.onclick=()=>{
 document.querySelectorAll('video').forEach(video=>video.pause());
 document.querySelectorAll('[data-language]').forEach(article=>article.hidden=article.dataset.language!==button.dataset.lang);
 document.querySelectorAll('[data-lang]').forEach(b=>{const active=b===button;b.classList.toggle('active',active);b.setAttribute('aria-pressed',String(active))});
});
document.querySelectorAll('[data-lang]').forEach(b=>b.setAttribute('aria-pressed',String(b.classList.contains('active'))));
document.querySelectorAll('video').forEach(video=>video.addEventListener('play',()=>document.querySelectorAll('video').forEach(other=>{if(other!==video)other.pause()})));
</script></body></html>'''

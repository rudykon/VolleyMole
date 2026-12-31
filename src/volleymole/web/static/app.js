'use strict';
// getRandomValues also works on LAN HTTP, where randomUUID is unavailable.
const randomId = () => [...crypto.getRandomValues(new Uint8Array(16))].map(n=>n.toString(16).padStart(2,'0')).join('');
const $ = (q, root=document) => root.querySelector(q);
const $$ = (q, root=document) => [...root.querySelectorAll(q)];
const esc = v => String(v ?? '').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const names = {home:'总览',create:'创建剪辑',jobs:'任务中心',library:'媒体库',venues:'场馆漫游',templates:'成片模板',tools:'专业工具',resources:'模型与资源',settings:'工作区设置'};
const PREVIEW_SUITES = ['matchday','atelier','sumi','aurora','archive','sunlit','kinetic','side-out'];
const labels = {annual:'年度混剪',demo:'运行示例',init:'新建工程',picks:'导入选球',check:'检查时间线',card:'人物对应图',Eric:'Eric · 明亮微沙男声（带川音）',Dylan:'Dylan · 清亮京腔男声',Vivian:'Vivian · 明快女声',Serena:'Serena · 温柔女声',Uncle_Fu:'Uncle Fu · 低沉男声',courtside:'激情快节奏',standard:'原版适中',highlights:'竞技高光',bloopers:'趣味回合',both:'竞技 + 趣味双榜',auto:'自动',rules:'本地规则（离线）',rallies:'完整回合',events:'事件理解',zh:'中文',en:'English',lively:'设计成片',classic:'经典简洁',custom:'自由搭配',required:'必须通过复核',off:'关闭',shared:'共享推理',independent:'独立推理',manifest:'回合清单',rank:'选球排名',replay:'慢回放',render:'成片渲染',verify:'完整性验证',fetch:'下载并校验','import-file':'导入本地文件',prepare:'准备计划（离线）',validate:'校验计划',synthesize:'本地语音合成','fetch-sumi-font':'安装毛笔字体',run:'执行',list:'列出模板',show:'查看模板',import:'导入模板',export:'导出模板',analytics:'动作分析',tracking:'球轨迹',player:'球员识别','frames-audio':'画面与同步音频',frames:'仅画面',needed:'按需',all:'全部',matchday:'赤线竞技',atelier:'纸上球场',sumi:'墨间回合',aurora:'极光棱镜',archive:'胶片纪事',sunlit:'晴空木场',kinetic:'潮玩波普'};
Object.assign(labels, {
  'side-out':'Side Out · 场馆 4K',
  'match-game':'适配比赛响度','as-mixed':'保留原混音','lower-6':'降低 6 dB',
  assemble:'应用到成片',rush:'一镜穿场 · 4 秒',flight:'追球过网 · 8 秒',
  top10:'十佳球 · 4 秒',fun5:'五大囧 · 4 秒',
  pulse:'强攻 · 120 BPM',pocket:'跳步 · 90 BPM',decider:'决胜 · 150 BPM',surge:'快攻 · 180 BPM',
  court:'场馆声 · 无配乐',follow:'跟随基础配乐',rotate:'四首轮换',cycle:'四款轮换',spin:'迎面来球',tape:'沿网飞掠',line:'贴线冲刺',dive:'高空俯冲'
});
const statusLabels = {queued:'排队中',running:'运行中',cancelling:'正在取消',cancelled:'已取消',succeeded:'已完成',failed:'失败',interrupted:'已中断'};
const S={data:null,jobs:[],media:{outputs:[],sources:[],materials:[]},libraryKind:'outputs',librarySearch:'',libraryPage:0,libraryView:'cards',sources:{run:[],match:[]},sourceChoices:[],route:'home',createMode:'run',createValues:{run:{ranker:'rules',template:'matchday'},match:{ranker:'rules',template:'matchday'}},tool:'infer',sub:'',toolValues:{},selectedJob:null,jobFilter:'all',picker:null,upload:null,template:null,templateValues:{},algorithm:null,cues:[],audioVideo:'',epoch:0};
const bytes=n=>n>=1024**3?(n/1024**3).toFixed(1)+' GB':n>=1024**2?(n/1024**2).toFixed(1)+' MB':n>=1024?(n/1024).toFixed(1)+' KB':n+' B';
const date=t=>new Date(t*1000).toLocaleString('zh-CN',{month:'2-digit',day:'2-digit',hour:'2-digit',minute:'2-digit'});
const active=j=>['queued','running','cancelling'].includes(j.status);
const clipJobs=()=>S.jobs.filter(j=>(j.command==='broadcast'&&j.subcommand==='assemble')||['run','match','render','meme-audio','narrate'].includes(j.command));
const visibleJobs=()=>location.hash==='#jobs/clips'?clipJobs():S.jobs;
const cmd=id=>S.data.commands.find(c=>c.id===id);
const btn=(text,action,attrs='',kind='')=>`<button type="button" class="button ${kind}" data-action="${action}" ${attrs}>${text}</button>`;
const iconPaths={
  venue:'<path d="M3 20V7l9-4 9 4v13H3Zm0-9h18M7 11v9m10-9v9M3 7h18"/>',
  grid:'<rect x="3" y="3" width="7" height="7" rx="2"/><rect x="14" y="3" width="7" height="11" rx="2"/><rect x="3" y="14" width="7" height="7" rx="2"/><rect x="14" y="18" width="7" height="3" rx="1.5"/>',
  plus:'<path d="M12 5v14M5 12h14"/>',
  clock:'<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/>',
  check:'<circle cx="12" cy="12" r="9"/><path d="m8 12 3 3 5-6"/>',
  folder:'<path d="M3 8V6a2 2 0 0 1 2-2h5l2 3h7a2 2 0 0 1 2 2v9a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2Z"/>',
  template:'<rect x="4" y="3" width="16" height="18" rx="3"/><path d="M4 9h16M10 9v12"/>',
  sliders:'<path d="M5 3v7m0 4v7M12 3v3m0 4v11M19 3v11m0 4v3M2 10h6m1-4h6m1 8h6"/>',
  layers:'<path d="m12 3 9 5-9 5-9-5Zm-9 9 9 5 9-5m-18 5 9 5 9-5"/>',
  settings:'<path d="M4 7h16M4 17h16"/><circle cx="9" cy="7" r="3"/><circle cx="15" cy="17" r="3"/>',
  arrow:'<path d="M5 19 19 5M5 5h14v14"/>',
  play:'<rect x="3" y="4" width="18" height="16" rx="3"/><path d="m10 8 6 4-6 4Z"/>',
  audio:'<path d="M9 18V5l11-2v13M9 9l11-2"/><ellipse cx="6" cy="18" rx="3" ry="3"/><ellipse cx="17" cy="16" rx="3" ry="3"/>',
  upload:'<path d="M12 16V3m-5 5 5-5 5 5M4 15v4a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-4"/>'
};
const icon=name=>`<svg class="ui-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${iconPaths[name]||iconPaths.grid}</svg>`;
function toast(text){$('#toast').textContent=text;$('#toast').classList.add('visible');clearTimeout(toast.timer);toast.timer=setTimeout(()=>$('#toast').classList.remove('visible'),5000)}
async function api(url,body){const res=await fetch(url,{method:body===undefined?'GET':'POST',headers:body===undefined?{}:{'Content-Type':'application/json','X-VolleyMole-Token':S.data.token},body:body===undefined?undefined:JSON.stringify(body),signal:AbortSignal.timeout(30000)});let data;try{data=await res.json()}catch{throw Error('服务响应异常，请检查网页服务日志')}if(!res.ok)throw Error(data.error||`请求失败 (${res.status})`);return data}
function heading(title,subtitle,actions=''){return `<div class="page-heading"><div><h1>${title}</h1><div class="subtitle">${subtitle}</div></div><div class="actions">${actions}</div></div>`}
function errorBox(message){return `<div class="error" role="alert">${esc(message)}</div>`}
function empty(text,action=''){return `<div class="empty"><span class="empty-symbol">◫</span>${text}${action?'<br>'+action:''}</div>`}
function badge(j){return `<span class="badge ${esc(j.status)}">${statusLabels[j.status]||esc(j.status)}</span>`}
function stageLabel(k){return labels[k]||({inference_shared:'共享推理',rallies:'回合分析',previews:'回合预览',render_lively:'成片渲染',verify_lively:'成片验证',events:'事件理解',ranking:'选球排名',replay_reviews:'慢回放复核'})[k]||k}
function templateCards(selected,action='select-template',list=S.data.templates){return `<div class="template-grid bento-grid">${list.map(t=>{const suite=t.options.design_suite;return `<button type="button" class="template-card ${selected===t.name?'selected':''}" data-action="${action}" data-name="${esc(t.name)}" aria-pressed="${selected===t.name}">${suitePreview(suite,t.description||t.name,true)}<div class="template-info"><span class="template-arrow">${icon('arrow')}</span><strong>${esc(labels[t.name]||t.name)}</strong><small>${esc(t.name)} · ${t.builtin?'内置':'自定义'}</small></div></button>`}).join('')}</div>`}
function taskRows(jobs,compact=false){return jobs.length?jobs.map(j=>`<div class="task-row"><div class="task-icon">${j.command==='match'?'▤':'▷'}</div><div class="task-text"><strong>${esc(j.title)}</strong><small>${esc(cmd(j.command)?.title||j.command)} · ${date(j.created_at)}</small></div>${badge(j)}<div class="actions">${btn('查看','job-detail',`data-id="${j.id}"`,'small')}${!compact&&active(j)?btn('取消','cancel-job',`data-id="${j.id}"`,'small danger'):''}</div></div>`).join(''):empty('还没有剪辑任务。选一段录像，开始制作第一支高光。',btn('创建剪辑','go-create','','small'))}
async function home(){
  const jobs=clipJobs();S.media=await api('/api/library');
  const returning=jobs.length>0||S.media.outputs.length>0;
  const pending=jobs.filter(active);
  return heading('剪辑工作台',returning?'继续你的比赛剪辑，或查看最近成片。':'')+`
  <div class="bento-grid home-grid ${returning?'returning-home':'first-home'}">
    <section class="bento-card hero"><div class="hero-content"><h2>把整场录像，<br>剪成五佳球或十佳球。</h2><p>自动提取精彩回合，保留现场原声。</p>${btn('导入比赛录像','go-create','','primary')}</div><div class="hero-art" aria-hidden="true"><img src="/static/court-illustration.svg" alt="" width="760" height="400"></div></section>
    <section class="panel home-active"><div class="panel-heading"><h2 id="home-task-title">${pending.length?'正在处理':'最近任务'}</h2><a href="#jobs/clips" class="text-button">任务中心 →</a></div><div id="home-jobs">${jobs.length?taskRows((pending.length?pending:jobs).slice(0,2),true):'<p class="muted">还没有剪辑任务，导入一段比赛录像即可开始。</p>'}</div></section>
    <a class="bento-card collection-entry films-entry" href="#library/outputs"><div class="widget-top"><span class="widget-icon">${icon('play')}</span><span class="widget-link">${icon('arrow')}</span></div><div><h2>我的成片</h2><p>播放与下载</p></div></a>
    <a class="bento-card collection-entry materials-entry" href="#library/materials"><div class="widget-top"><span class="widget-icon">${icon('folder')}</span><span class="widget-link">${icon('arrow')}</span></div><div><h2>我的素材</h2><p>配音、音效与短片</p></div></a>
    ${returning?`<section class="home-films"><div class="panel-heading"><h2>最近成片</h2><a class="text-button" href="#library/outputs">查看全部 →</a></div>${S.media.outputs.length?`<div class="media-grid home-media-grid">${S.media.outputs.slice(0,3).map(r=>mediaCard(r,'outputs')).join('')}</div>`:empty('成片生成后会出现在这里。')}</section>`:''}
  </div>`
}
function field(f,values,scope){const value=values[f.key];const present=value!==undefined&&value!==null&&value!=='';const id=`${scope}-${f.key}`;const data=`data-field="${f.key}" data-scope="${scope}"`;const def=f.default;let input;const hint=def===null||def===undefined?'使用默认值':`默认 · ${labels[def]||String(def)}`;
 if(f.type==='boolean'||f.choices){const choices=f.type==='boolean'?[true,false]:f.choices;input=`<select id="${id}" ${data} ${f.required?'required':''}><option value="">${f.required?'请选择':esc(hint)}</option>${choices.map(v=>`<option value="${esc(String(v))}" ${present&&String(value)===String(v)?'selected':''}>${f.type==='boolean'?(v?'开启':'关闭'):esc(f.key.startsWith('venue_')?venueChoice(f.key,v):f.key==='intro'&&v==='none'?'不加片头':labels[v]||v)}</option>`).join('')}</select>`}
 else{input=`<input id="${id}" ${data} type="${['integer','number'].includes(f.type)?'number':'text'}" ${f.type==='number'?'step="any"':''} ${f.required?'required':''} value="${esc(present?(Array.isArray(value)?value.join(' '):value):'')}" placeholder="${esc(f.type==='path'?'选择文件 / 输入工作区路径':hint)}" autocomplete="off">`;if(f.type==='path'||f.key==='template'){input=`<div class="field-row">${input}${btn('浏览','browse-field',`data-target="${id}" data-directory="${f.directory?'1':'0'}"`,'small')}${!f.directory&&f.key!=='output'&&f.key!=='render_output'?btn('上传','upload-field',`data-target="${id}"`,'small'):''}</div>`}}
 return `<div class="field"><label for="${id}">${esc(f.label)} ${f.required?'<span class="required">*</span>':''}</label>${input}<small>${esc(f.help||('参数：'+f.key.replaceAll('_','-')))}</small></div>`}
function fieldsFor(command,sub){const c=cmd(command);return [...c.fields,...(c.subcommands.find(s=>s.id===sub)?.fields||[])].map(f=>command==='annual'&&f.key==='from_run'?{...f,label:'选球任务目录'}:command==='annual'&&f.key==='input_dir'?{...f,label:'预选片段目录'}:command==='broadcast'&&f.key==='output'?{...f,required:false,label:'另存为（留空自动生成）',help:'在 runs/broadcast 下另存新文件，或指定新的 MP4 路径'}:f.key==='output'&&(['run','match','infer','annual'].includes(command)||(command==='narrate'&&sub==='prepare'))?{...f,directory:true,required:false,label:'输出目录（留空自动创建）'}:f)}
function forms(command,sub,values,scope,{exclude=[],primary=[]}={}){const fs=fieldsFor(command,sub).filter(f=>!exclude.includes(f.key));const groups={};for(const f of fs){const group=f.required||primary.includes(f.key)?'基础设置':f.group;(groups[group]||=[]).push(f)}return Object.entries(groups).sort(([a],[b])=>a==='基础设置'?-1:b==='基础设置'?1:0).map(([g,list])=>g==='基础设置'?`<div class="form-grid">${list.map(f=>field(f,values,scope)).join('')}</div>`:`<details class="form-section"><summary>${esc(g)} <span class="muted">${list.length} 项</span></summary><div class="form-grid">${list.map(f=>field(f,values,scope)).join('')}</div></details>`).join('')}
function effectiveCreate(){
  const values=S.createValues[S.createMode];
  const defaults=Object.fromEntries(fieldsFor(S.createMode,'').map(f=>[f.key,f.default]));
  const template=S.data.templates.find(t=>t.name===values.template);
  return {...defaults,...template?.options,...values};
}
function selectedSources(){
  const v=S.createValues[S.createMode];
  if(S.createMode==='run')return v.video?[{name:v.video.split('/').pop(),path:v.video}]:[];
  return S.sources.match.filter(r=>r.path.startsWith((v.input_dir||'')+'/')&&(!v.date||sourceDate(r.name)===v.date));
}
function sourceDate(name){const m=name.match(/^(\d{4})\.(\d{1,2})\.(\d{1,2})\.\d+\.[^.]+$/);return m?`${m[1]}-${m[2].padStart(2,'0')}-${m[3].padStart(2,'0')}`:''}
function sourceSummary(){
  const rows=selectedSources();const v=S.createValues[S.createMode];
  return rows.length?`<div class="selected-sources"><strong>已选择 ${rows.length} 段录像</strong><ul>${rows.map(r=>`<li>${esc(r.name)}</li>`).join('')}</ul></div>`:v.input_dir&&S.createMode==='match'?'<p class="notice">已指定比赛来源，请扫描并选择比赛日期。</p>':'<p class="muted">尚未选择比赛录像</p>';
}
function goalName(n,collection){
  if(collection==='bloopers')return '五大囧';
  if(collection==='both')return (n===10?'十佳球':'五佳球')+' + 五大囧';
  return n===5?'五佳球':'十佳球';
}
function createSummary(){
  const v=effectiveCreate();const rows=selectedSources();const template=S.data.templates.find(t=>t.name===v.template);
  const dimensions={'720p':'720 × 1280','1080p':'1080 × 1920','1440p':'1440 × 2560','2160p':'2160 × 3840'};
  const local=v.ranker==='rules'&&!['bloopers','both'].includes(v.collection)&&v.analysis_mode!=='events'&&v.replay_review!=='required';
  return `<p class="summary-lead">${rows.length?'已选择 '+rows.length+' 段录像':v.input_dir&&S.createMode==='match'?'已选择比赛来源':'请先选择录像'} · ${goalName(v.top_k,v.collection)}</p><dl class="choice-summary"><div><dt>剪辑目标</dt><dd>${labels[v.collection]||esc(v.collection)}</dd></div><div><dt>成片风格</dt><dd>${esc(labels[template?.name]||template?.name||'自由配置')}</dd></div><div><dt>画面尺寸</dt><dd>${dimensions[v.quality]||esc(v.quality)}</dd></div><div><dt>处理模式</dt><dd>${local?'本地规则模式':'语义分析 / API 模式'}</dd></div></dl>`;
}
function updateCreateSummary(){
  if($('#selection-summary'))$('#selection-summary').innerHTML=createSummary();
  if($('#selected-source'))$('#selected-source').innerHTML=sourceSummary();
  if($('#privacy-note'))$('#privacy-note').textContent=privacyText(S.createMode,effectiveCreate());
}
function suitePreview(suite, title, card=false){
  const klass=card?'template-image':'';
  if(suite==='side-out' && S.data.has_broadcast){
    return `<div class="${klass} venue-posters" role="img" aria-label="${esc(title)}">${['top10','rush','fun5'].map(k=>`<img alt="" loading="lazy" src="/venue/broadcast/posters/portrait/${k}.jpg">`).join('')}</div>`;
  }
  if(PREVIEW_SUITES.includes(suite)){
    return `<img class="${klass}" loading="lazy" src="/static/previews/${suite}.png" alt="${esc(title)}">`;
  }
  return `<span class="${card?'template':'preset'}-placeholder">${icon('template')}</span>`;
}
function venueChoice(key,value){
  if(key==='venue_replay' && value==='none')return '直接进入慢放';
  if(['venue_score','venue_card_score'].includes(key) && comedyTracks[value]){
    return labels[value].split(' · ')[0]+' / '+comedyTracks[value].split(' · ')[0];
  }
  return labels[value]||value;
}
function venuePreview(values){
  if(!S.data.has_side_out)return '<p class="notice warn">使用前请<a href="https://github.com/rudykon/VolleyMole/releases/tag/side-out-v2.1.0" target="_blank" rel="noopener">安装 Side Out 剪辑包</a>，将包中的 media/outputs/venues/broadcast 放到工作区的 outputs/venues/ 下。</p>';
  if(!S.data.has_broadcast)return '<p class="muted">已检测到 Side Out 剪辑包。片头试听和独立分轨需要完整场馆素材库。</p>';
  const comic=values.collection==='bloopers';
  const auto=comic?'fun5':values.top_k===10?'top10':'rush';
  const intro=broadcastIntros.includes(values.venue_intro)?values.venue_intro:auto;
  const score=broadcastScores.includes(values.venue_score)?values.venue_score:(comic?'pulse':'decider');
  const numbered=['fun5','top10'].includes(intro);
  const both=values.collection==='both';
  const comicScore=broadcastScores.includes(values.venue_score)?values.venue_score:'pulse';
  const preview=comic && intro==='rush'?'fun5':intro;
  return `<img src="/venue/broadcast/posters/portrait/${intro}.jpg" alt="${esc(labels[intro])}">
    <small>${esc(labels[intro])}<br>${esc(broadcastTrack(preview,score))}</small>
    ${btn(preview===intro?'试听片头':'试听喜剧配乐','preview-venue',`data-clip="${preview}" data-score="${score}"`,'small')}
    ${both && (!values.venue_intro || values.venue_intro==='auto')?btn('试听五大囧','preview-venue',`data-clip="fun5" data-score="${comicScore}"`,'small'):''}
    ${numbered && (both||intro!==auto)?'<small class="notice warn">指定片头与剪辑目标不同，建议选择自动片头。</small>':''}
    <a target="_blank" rel="noopener" class="text-button" href="/static/broadcast.html#portrait/${preview}/${score}">片头与转场库 ↗</a>`;
}
function venueControls(scope, values){
  const creating=scope==='create';
  const config=creating?effectiveCreate():values;
  const fields=cmd('run').fields.filter(f=>f.key.startsWith('venue_'));
  const defaults=creating?S.data.templates.find(t=>t.name===config.template)?.options:{};
  const buttons=S.data.has_broadcast && !creating?
    `<div class="actions">${btn('预览十佳球','preview-venue','data-clip="top10" data-score="decider"','small')}
      ${btn('预览五大囧','preview-venue','data-clip="fun5" data-score="pulse"','small')}
      <a class="button small" target="_blank" rel="noopener" href="/static/broadcast.html#portrait/rush/pulse">查看全部转场 ↗</a></div>`:'';
  return `<details id="venue-${scope}" class="form-section venue-options" ${config.design_suite==='side-out'?'':'hidden'} ${creating?'':'open'}>
    <summary>Side Out · 场馆 4K</summary>
    <p class="muted">自动片头根据实际入选数匹配十佳球、五大囧或通用版。排名转场每段 3 秒，曲名按竞技 / 喜剧排列。比赛保留现场原声。</p>
    ${buttons}
    <div class="form-grid">${fields.map(f=>field({...f,default:defaults?.[f.key]??null},values,scope)).join('')}</div>
  </details>`;
}
function presetSelector(){
  const values=S.createValues[S.createMode];const selected=S.data.templates.find(t=>t.name===values.template);
  const preview=effectiveCreate().design_suite;
  const cards=list=>list.map(t=>{const suite=t.options.design_suite;return `<button type="button" class="preset-card ${t.name===values.template?'selected':''}" data-action="select-template" data-name="${esc(t.name)}" aria-pressed="${t.name===values.template}">${suitePreview(suite,(labels[t.name]||t.name)+'风格预览')}<strong>${esc(labels[t.name]||t.name)}</strong><span>${t.name===values.template?'✓ 已选择':t.builtin?'内置风格':'个人模板'}</span></button>`}).join('');
  const personal=S.data.templates.filter(t=>!t.builtin);
  return `<div class="preset-layout"><div><div class="preset-grid">${cards(S.data.templates.filter(t=>t.builtin))}</div>${personal.length?`<details class="personal-presets form-section" ${selected&&!selected.builtin?'open':''}><summary>个人模板 (${personal.length})</summary><div class="preset-grid">${cards(personal)}</div></details>`:''}</div><aside class="preset-preview" aria-label="当前风格预览">${preview==='side-out'?venuePreview(effectiveCreate()):preview&&PREVIEW_SUITES.includes(preview)?`<img src="/static/previews/${preview}.png" alt="${esc(labels[preview]||preview)}大图预览">${btn('放大预览','preview-preset',`data-suite="${preview}"`,'small')}`:'<p class="muted">选择风格后查看预览</p>'}</aside></div>`
}
function selectPreset(name){
  const values=S.createValues[S.createMode];
  if(name && name===values.template && !values.design_suite)return;
  for(const key of Object.keys(values))if(key.startsWith('venue_'))delete values[key];
  if(name){
    values.template=name;
    delete values.design_suite;
  }else delete values.template;
}
function create(){
  const mode=S.createMode,values=S.createValues[mode],effective=effectiveCreate();
  const fs=fieldsFor(mode,'').filter(f=>!f.key.startsWith('venue_')&&!['template','top_k','collection'].includes(f.key)&&!(mode==='match'&&['video','analytics_cache','tracking_cache','evidence_cache'].includes(f.key)));
  const groups={};for(const f of fs)(groups[f.group==='基础设置'?'来源与排名细节':f.group]||=[]).push({...f,required:false});
  return heading('创建剪辑','选录像、选目标、选风格。')+`
  <div class="segmented"><button data-action="create-mode" data-mode="run" aria-pressed="${mode==='run'}" class="${mode==='run'?'active':''}">单段录像</button><button data-action="create-mode" data-mode="match" aria-pressed="${mode==='match'}" class="${mode==='match'?'active':''}">整场多局</button></div>
  <form id="create-form" class="bento-grid create-flow">
    <section class="panel import-step"><div class="panel-heading"><h2>1. 导入比赛</h2></div><div class="drop-zone" id="video-drop"><span class="upload-icon">${icon('upload')}</span><div><strong>${mode==='match'?'拖入多段比赛录像':'拖入比赛录像'}</strong><p>${mode==='match'?'多局文件命名为 年.月.日.局号，例如 2026.9.8.1.mp4。':'支持 MP4、MOV、MKV 等视频格式。'}</p></div><div class="actions">${btn('上传录像','upload-video','','primary')}${btn('从已有源片选择','choose-source')}</div></div><div id="upload-status"></div><div id="selected-source">${sourceSummary()}</div>${mode==='match'?`<div class="actions">${btn('选择比赛日期','scan-matches','','small')}</div><div id="match-groups"></div>`:''}</section>
    <section class="panel goal-step"><div class="panel-heading"><h2>2. 选择剪辑目标</h2></div><div class="goal-options"><fieldset><legend>入选数量</legend><div class="choice-buttons">${(effective.collection==='bloopers'?[5]:[5,10]).map(n=>`<button type="button" class="button ${effective.collection==='bloopers'||effective.top_k===n?'active':''}" data-action="create-choice" data-key="top_k" data-value="${n}" aria-pressed="${effective.collection==='bloopers'||effective.top_k===n}">${goalName(n,effective.collection)}</button>`).join('')}</div></fieldset><fieldset><legend>内容方向</legend><div class="choice-buttons">${['highlights','bloopers','both'].map(v=>`<button type="button" class="button ${effective.collection===v?'active':''}" data-action="create-choice" data-key="collection" data-value="${v}" aria-pressed="${effective.collection===v}">${v==='both'?'双榜':labels[v]}</button>`).join('')}</div></fieldset></div></section>
    <section class="style-step"><div class="panel-heading"><h2>3. 选择成片风格</h2>${btn('自由配置','clear-template','','small')}</div>${presetSelector()}${venueControls('create',values)}</section>
    <section class="panel confirm-step"><h2>确认并创建</h2><div id="selection-summary" aria-live="polite">${createSummary()}</div><div class="field"><label for="job-title">作品名称（可选）</label><input id="job-title" placeholder="例如：周末联赛 · 十佳球" value="${esc(S.createTitle||'')}"></div><div class="notice" id="privacy-note">${privacyText(mode,effective)}</div>${!S.data.resources.ffmpeg||!S.data.resources.ffprobe?'<p class="notice warn">当前环境缺少视频处理工具，请先安装 FFmpeg / FFprobe。</p>':''}<div id="form-error" role="alert"></div><button class="button primary" type="submit">开始生成成片 →</button><p class="muted">关闭页面后会继续处理。</p></section>
    <details class="panel advanced-step"><summary>高级设置 <span>排名、设备、缓存与 API 参数</span></summary><div class="advanced-sections">${Object.entries(groups).map(([g,list])=>`<details class="form-section"><summary>${esc(g)}</summary><div class="form-grid">${list.map(f=>field(f,values,'create')).join('')}</div></details>`).join('')}</div><details class="form-section"><summary>排错信息：本次参数</summary><pre class="json-view" id="argument-preview">${esc(JSON.stringify(values,null,2))}</pre></details></details>
  </form>`
}
async function chooseSource(){
  const media=await api('/api/library');const videos=media.sources;S.sourceChoices=[];
  if(S.createMode==='run')S.sourceChoices=videos.map(r=>({label:r.name,rows:[r]}));
  else {const groups=new Map();for(const r of videos){const day=sourceDate(r.name);if(!day)continue;const directory=r.path.slice(0,r.path.lastIndexOf('/'));const key=directory+'|'+day;if(!groups.has(key))groups.set(key,{label:day,directory,day,rows:[]});groups.get(key).rows.push(r)}S.sourceChoices=[...groups.values()]}
  openPreview('从已有源片选择',`<input id="source-search" type="search" placeholder="搜索录像名称或比赛日期" aria-label="搜索比赛源片"><div id="source-options">${sourceOptions()}</div>`);
}
function sourceOptions(){const query=$('#source-search')?.value.trim().toLowerCase()||'';return S.sourceChoices.map((r,i)=>({...r,i})).filter(r=>(r.label+' '+r.rows.map(x=>x.name).join(' ')).toLowerCase().includes(query)).map(r=>`<div class="source-option"><div><strong>${esc(r.label)}</strong>${S.createMode==='match'?`<p class="muted">${r.rows.length} 段 · ${r.rows.map(x=>esc(x.name)).join('、')}</p>`:`<p class="muted">${bytes(r.rows[0].size)}</p>`}</div>${btn('选择','select-source',`data-index="${r.i}"`,'small')}</div>`).join('')||empty(S.createMode==='match'?'暂无符合多局命名的比赛录像，可上传新的比赛。':'没有找到比赛录像，可上传新的素材。')}

function privacyText(command,v){const local=v.ranker==='rules'&&!['bloopers','both'].includes(v.collection)&&v.analysis_mode!=='events'&&v.replay_review!=='required';return local?'本地规则模式：使用本地模型分析与排名。慢回放采用本地证据，不发送语义请求。':'语义分析与必需复核会向已配置的 API 发送抽样画面；事件模式按设置发送同步音频。规则排名可离线使用。'}
const broadcastIntros=['rush','flight','top10','fun5'];
const broadcastCuts=['spin','tape','line','dive'];
const broadcastScores=['pulse','pocket','decider','surge','court'];
const broadcastScore=value=>broadcastScores.includes(value)?value:'pulse';
const broadcastDir=score=>score==='pulse'?'':'scores/'+score+'/';
const comedyTracks={
  pulse:'踩空半拍 · 180 BPM',pocket:'反手一滑 · 120 BPM',
  decider:'小题大奏 · 135 BPM',surge:'摇滚急刹 · 210 BPM'
};
const broadcastTrack=(clip,score)=>clip==='fun5'&&comedyTracks[score]?comedyTracks[score]:labels[score];
function selectBroadcast(){
  const [,,key,tune,series]=location.hash.split('/');
  const score=broadcastScore(tune);
  if(!S.data.has_broadcast||![...broadcastIntros,...broadcastCuts].includes(key))return;
  S.tool='broadcast';
  S.sub='assemble';
  const intro=series==='fun5'&&broadcastScores.includes(tune)?'fun5':'none';
  S.toolValues['broadcast:assemble']=broadcastIntros.includes(key)?
    {intro:key,score,card_score:'follow'}:{intro,transition:key,score,card_score:'follow'};
  history.replaceState(null,'','#tools');
}
function broadcastHint(){
  if(S.sub==='verify')return '校验全部场馆片头、转场与工程文件，检查是否有缺失或改动。';
  return '只加片头时选择 30 帧/秒的成片即可。要替换排名卡，请选择原导出且未改名的 MP4 和同次的 render_report_lively.json。《五大囧》可跟随或轮换喜剧配乐，也可单选常规曲或场馆声。完成后另存到“我的成片”。';
}
function broadcastPreview(values){
  const intro=values.intro||'rush';
  const fixed=broadcastCuts.includes(values.transition);
  const clip=fixed?values.transition:broadcastCuts[0];
  const score=broadcastScore(values.score);
  const rotate=values.card_score==='rotate';
  const explicit=broadcastScores.includes(values.card_score);
  const cardScore=rotate&&score==='court'?'pulse':
    explicit?values.card_score:score;
  const series=intro==='fun5'&&(!explicit||cardScore==='court');
  const comedy=series&&cardScore!=='court';
  const cardName=broadcastTrack(comedy?'fun5':'',cardScore).split(' · ')[0];
  const show=(name,choice,comic=false)=>{
    const reel=name==='showreel';
    const file=(reel?'':'landscape/')+name;
    const dir=broadcastDir(choice)+'preview/'+(comic?'fun5/':'');
    const label=reel?'合辑 · 28 秒':labels[name];
    const cue=comic?'喜剧版 · 《'+cardName+'》配器':broadcastTrack(name,choice);
    return `<div class="motion-choice">${esc(label)} · ${esc(cue)}</div>
      <video class="motion-preview" controls playsinline preload="metadata" aria-label="${esc(label)}"
        poster="/venue/broadcast/posters/${file}.jpg" src="/venue/broadcast/${dir}${file}.mp4"></video>`;
  };
  const short=fixed||series;
  const sample=broadcastIntros.includes(intro)&&S.sub==='assemble'?show(intro,score):'';
  const key=short?clip:(sample?intro:'showreel');
  const tune=short||!sample?cardScore:score;
  const view=series?'portrait/'+clip+'/'+cardScore+'/fun5':'landscape/'+key+(tune==='pulse'?'':'/'+tune);
  const example='/venue/broadcast/'+broadcastDir(cardScore)+(series?
    (comedy?'fun5/':'')+'cards/portrait/'+clip+'.mp4':'examples/line-ranked.mp4');
  const exampleTitle=series?'看三秒竖屏卡底 · '+(comedy?'喜剧版 · ':'')+cardName:'看贴线排名卡 · '+cardName;
  const tip=short?(fixed?'转场预览为一秒，排名卡延展到三秒。':'这里预览轮换中的第一条转场。'):
    '接入时自动匹配成片的横竖画幅。';
  const cardTip=rotate?(comedy?'喜剧配乐':'排名卡配乐')+'从「'+esc(cardName)+'」开始四首轮换。':
    comedy?'提供报告后，三秒排名卡沿用《'+esc(cardName)+'》的配器。':
    intro==='fun5'?'替换排名卡时使用「'+esc(labels[cardScore])+'」。':'';
  const loudness=values.mix_level==='lower-6'?'片头和排名卡降低 6 dB，保留比赛音量。':
    values.mix_level==='as-mixed'?'保留比赛、片头与排名卡各自的音量。':
    '预览使用原混音。导出时按比赛响度调整新片段，最多降低 6 dB。';
  return `<section class="panel tool-aside" id="broadcast-preview">
    <div class="panel-heading"><h2>场馆素材预览</h2></div>
    ${sample}${short?show(clip,cardScore,comedy):sample?'':show('showreel',cardScore)}
    <p class="muted">${tip}${cardTip}</p>
    <p class="muted">${loudness}</p>
    <p class="small"><a class="rank-example" target="_blank" rel="noopener" href="${example}">${esc(exampleTitle)} ↗</a></p>
    ${short&&sample?`<p class="small"><a class="intro-link" target="_blank" rel="noopener" href="/static/broadcast.html#landscape/${intro}${score==='pulse'?'':'/'+score}">看片头 4K 与独立音轨 ↗</a></p>`:''}
    <a class="button" target="_blank" rel="noopener" href="/static/broadcast.html#${view}">${short?'查看转场与独立音轨':'查看 4K 与独立音轨'} ↗</a>
  </section>`;
}
function refreshBroadcastForm(values,changed=true){
  if(!$('#broadcast-preview')||S.sub!=='assemble')return;
  if(changed)$('#broadcast-preview').outerHTML=broadcastPreview(values);
  // Automatic card settings follow the series. Named choices always pick the regular cue.
  const comic=values.intro==='fun5';
  $('label[for="tool-score"]').textContent=comic?'五大囧专属配乐':
    values.intro==='none'?'排名卡基础配乐':'片头配乐';
  for(const opt of $('#tool-score').options){
    opt.textContent=(opt.value?'':'默认 · ')+broadcastTrack(values.intro,broadcastScore(opt.value));
  }
  const score=broadcastScore(values.score);
  const follow=comic?(score==='court'?'跟随 · 场馆声':'跟随喜剧版 · '+comedyTracks[score].split(' · ')[0]):labels.follow;
  for(const opt of $('#tool-card_score').options){
    if(!opt.value||opt.value==='follow')opt.textContent=(opt.value?'':'默认 · ')+follow;
    else if(opt.value==='rotate')opt.textContent=comic?'喜剧版 · 四首轮换':labels.rotate;
    else opt.textContent=(comic&&opt.value!=='court'?'常规 · ':'')+labels[opt.value];
  }
  const previews=$$('.motion-preview');
  for(const player of previews){
    if(values.mix_level==='lower-6')player.volume=10**(-6/20);
    player.onplay=()=>previews.forEach(other=>{if(other!==player)other.pause()});
  }
  const needsReport=values.intro==='none';
  $('#tool-report').required=needsReport;
  $('label[for="tool-report"]').innerHTML=needsReport?'排名卡报告 <span class="required">*</span>':'排名卡报告';
}
function annualHint(){
  return {demo:'留空直接运行。约 19 秒的无声示例会收录到「我的成片」，输出目录还包含可编辑的 story.json 和原片。',
    init:'在素材目录创建 story.json。用 01 至 09 作为文件或子目录前缀来分章，未编号的片段归入拉锯。',
    picks:'选取已完成选球的任务目录。核对原片后，按剪辑单截取横屏片段并生成年度工程。',
    check:'检查素材、发球人、完整进攻标记和特效时间点，在任务日志查看按章节排列的时间线。',
    render:'使用本地素材和已编辑的 story.json。建议先导出 720p 预览，再选 2160p 输出 4K 版本。',
    card:'用对应表指定封面、个人照片和裁剪框，生成白底对照图 cast.png。'}[S.sub]
}
function annualGuide(){
  return `<section class="panel tool-aside"><div class="panel-heading"><h2>制作一部年度短片</h2></div>
  <p>上场 → 发球 → 重扣 → 拦网 → 救球 → 趣味 → 拉锯 → 欢呼 → 收尾</p>
  <p class="muted">先用预选片段新建工程，在本地编辑 story.json，确认发球、完整进攻和特效位置。可省略空章节。</p>
  <p>成片保留现场声。配乐由你提供，片尾留给球场上的对话。</p>
  <a class="text-button" href="https://github.com/rudykon/VolleyMole/blob/main/docs/annual.md" target="_blank" rel="noopener">查看工程示例与字段说明 →</a></section>`
}
function toolsPage(){
 if(location.hash.startsWith('#tools/broadcast/'))selectBroadcast();
 const c=cmd(S.tool);if(c.subcommands.length&&!c.subcommands.some(x=>x.id===S.sub))S.sub=c.subcommands[0].id;if(!c.subcommands.length)S.sub='';const values=S.toolValues[S.tool+':'+S.sub]||={};return heading('专业工具','独立推理、复核、配音和维护，全部使用现有处理流程。')+`<div class="filter-tabs">${S.data.commands.filter(c=>!['run','match'].includes(c.id)&&(c.id!=='broadcast'||S.data.has_broadcast)).map(c=>btn(c.title,'tool-select',`data-command="${c.id}" aria-pressed="${S.tool===c.id}"`,S.tool===c.id?'active':'')).join('')}</div><div class="bento-grid workspace-grid"><section class="panel tool-main"><div class="panel-heading"><h2>${c.title}</h2></div>${c.subcommands.length?`<div class="segmented">${c.subcommands.map(s=>`<button data-action="tool-sub" data-sub="${s.id}" aria-pressed="${S.sub===s.id}" class="${S.sub===s.id?'active':''}">${labels[s.id]||s.id}</button>`).join('')}</div>`:''}<form id="tool-form">${forms(S.tool,S.sub,values,'tool')}<div class="notice">${S.tool==='annual'?annualHint():S.tool==='broadcast'?broadcastHint():['models','assets'].includes(S.tool)?'下载功能需要网络；导入本地文件会使用项目已有的大小与 SHA-256 校验。':S.tool==='meme-director'?'先离线准备请求，再执行有次数上限的 API 选梗。执行会发送抽样画面。':S.tool==='review-replays'?'对已有剪辑单复核回放边界；不会改变选球排名。必需复核会调用已配置 API。':'任务会加入队列，执行过程与结果在任务中心查看。'}</div><div id="form-error" role="alert"></div><div class="form-footer"><span class="muted">所有公开命令行参数均有对应表单。</span><button type="submit" class="button primary">运行${esc(c.title)} →</button></div></form></section>${S.tool==='annual'?annualGuide():S.tool==='broadcast'?broadcastPreview(values):`<section class="panel tool-aside"><div class="panel-heading"><h2>可视化配置编辑器</h2></div><div class="actions">${btn('编辑配音时间点','audio-editor')}${btn('调整回合算法与评分权重','algorithm-editor')}</div><p class="muted">保存后可直接用于剪辑或本地配音，不需要编辑 JSON。</p></section>`}</div>`}
function jobsPage(){const jobs=visibleJobs();const scope=location.hash==='#jobs/clips'?'clips':'all';return heading('任务中心','后台执行、过程可见。关闭浏览器不会终止任务。',(scope==='clips'?'<a class="button" href="#jobs">全部任务</a>':'')+btn('刷新','refresh-jobs'))+`<div class="filter-tabs">${[['all','全部'],['active','进行中'],['succeeded','已完成'],['failed','失败 / 中断']].map(([key,label])=>btn(label,'filter-jobs',`data-filter="${key}" aria-pressed="${S.jobFilter===key}"`,S.jobFilter===key?'active':'')).join('')}</div><div class="bento-grid jobs-grid"><section class="panel" id="job-list">${filteredJobs()}</section><aside class="panel queue-panel"><div class="panel-heading"><h2>任务队列</h2><span class="widget-icon">${icon('clock')}</span></div><div class="queue-metric"><strong data-job-scope="${scope}" data-job-count="active">${jobs.filter(active).length}</strong><span>处理中与等待中</span></div><div class="queue-metric"><strong data-job-scope="${scope}" data-job-count="succeeded">${jobs.filter(j=>j.status==='succeeded').length}</strong><span>已完成</span></div><p class="muted">任务按提交顺序运行。可以随时查看日志，或从历史任务复制配置。</p></aside><div id="job-detail"></div></div>`}
function filteredJobs(){return taskRows(visibleJobs().filter(j=>S.jobFilter==='all'||(S.jobFilter==='active'?active(j):S.jobFilter==='failed'?['failed','interrupted'].includes(j.status):j.status===S.jobFilter)))}
async function showJob(id){
  S.selectedJob=id;const j=await api('/api/jobs/'+id);if(S.route!=='jobs'||S.selectedJob!==id)return;
  const same=S.renderedJob===id,oldLog=$('#job-log'),scroll=oldLog?.scrollTop||0;
  const follow=!oldLog||oldLog.scrollHeight-oldLog.clientHeight-scroll<30;
  const expanded=same?$$('#job-detail details[open]').map(el=>el.id):[];
  const signature=JSON.stringify([id,j.status,j.log,j.error,j.returncode,j.progress]);
  if(S.jobSignature===signature&&oldLog)return;S.jobSignature=signature;S.renderedJob=id;
  const progress=j.progress||{stages:[],outputs:[],verification:'unknown',message:'等待处理记录。'};
  const stateNames={complete:'已完成',running:'正在处理',partial:'已有完成记录',failed:'未完成',interrupted:'已停止',unknown:'等待阶段记录'};
  const quality={passed:'成片检查通过',failed:'成片检查未通过',unknown:'尚无成片检查通过记录'};
  $('#job-detail').innerHTML=`<section class="panel"><div class="panel-heading"><div><h2>${esc(j.title)}</h2><p class="muted">${date(j.created_at)} · 任务执行：${badge(j)}</p></div><div class="actions">${progress.outputs.length?btn('播放成片','preview-file',`data-path="${esc(progress.outputs[0].path)}"`,'primary'):''}${active(j)?btn('取消任务','cancel-job',`data-id="${id}"`,'small danger'):btn('复制配置并重试','retry-job',`data-id="${id}"`,'small')}</div></div>${j.error?errorBox(j.error):''}
  <ol class="progress-stages">${progress.stages.map(stage=>`<li class="progress-stage ${stage.status}" ${stage.status==='running'?'aria-current="step"':''}><span class="stage-symbol">${stage.status==='complete'?'✓':stage.status==='running'?'◷':stage.status==='failed'?'!':'—'}</span><strong>${stage.label}</strong><small>${stateNames[stage.status]||'等待阶段记录'}</small></li>`).join('')}</ol>
  ${!progress.has_stages?'<p class="muted">暂未读取到本次阶段记录。此任务可能仍在准备，或属于独立工具任务。</p>':''}<p class="verification-note ${progress.verification==='failed'?'inline-error':''}">${quality[progress.verification]}</p><p class="muted">任务执行结果与成片检查分别记录；检查通过不等于识别准确率已获人工确认。</p>
  ${progress.outputs.length?`<div class="media-grid task-media-grid">${progress.outputs.map(r=>mediaCard(r,'outputs')).join('')}</div>`:`<p class="notice">${esc(progress.message)}</p>`}
  <details class="form-section" id="job-log-details"><summary>处理日志 <span class="muted">排错时查看</span></summary><div class="actions">${btn('下载日志','download-log',`data-id="${id}"`,'small')}<span class="muted">${j.returncode!==null?'退出码 '+j.returncode:'任务尚未退出'}</span></div><pre class="log" id="job-log">${esc(j.log||'正在排队，尚无日志。')}</pre></details>
  <details class="form-section" id="job-parameters"><summary>任务参数与分析报告</summary><div class="actions">${btn('查看分析报告','job-output',`data-id="${id}"`,'small')}</div><pre class="json-view">${esc(JSON.stringify(j.values,null,2))}</pre></details></section>`;
  for(const name of expanded){const detail=document.getElementById(name);if(detail)detail.open=true}
  const log=$('#job-log');log.scrollTop=follow?log.scrollHeight:scroll;hydrateMedia();
}
async function refreshJobs(){const previous=new Map(S.jobs.map(j=>[j.id,j.status]));S.jobs=await api('/api/jobs');$('#queue-count').textContent=S.jobs.filter(active).length||'';$$('[data-job-count]').forEach(el=>el.textContent=(el.dataset.jobScope==='clips'?clipJobs():S.jobs).filter(j=>el.dataset.jobCount==='active'?active(j):j.status===el.dataset.jobCount).length);if(S.route==='jobs'){$('#job-list').innerHTML=filteredJobs();if(S.selectedJob)await showJob(S.selectedJob)}else if(S.route==='home'&&$('#home-jobs')){const jobs=clipJobs(),pending=jobs.filter(active);$('#home-task-title').textContent=pending.length?'正在处理':'最近任务';$('#home-jobs').innerHTML=jobs.length?taskRows((pending.length?pending:jobs).slice(0,2),true):'<p class="muted">还没有剪辑任务，导入一段比赛录像即可开始。</p>'}if(S.route==='home'&&clipJobs().some(j=>j.status==='succeeded'&&previous.get(j.id)!=='succeeded'))await render(true)}
const libraryLabels={outputs:'我的成片',sources:'比赛源片',materials:'我的素材'};
const libraryUnits={outputs:'成片',sources:'源片',materials:'素材'};
async function libraryPage(){
  const requested=location.hash.split('/')[1];const kind=Object.hasOwn(libraryLabels,requested)?requested:'outputs';
  if(kind!==S.libraryKind){S.librarySearch='';S.libraryPage=0}
  S.libraryKind=kind;S.media=await api('/api/library');
  const descriptions={outputs:'已收录的成片，可直接播放与下载。',sources:'完整比赛录像，用于创建新的剪辑。',materials:'配音、音效及单独导入的剪辑短片。'};
  const upload=kind==='outputs'?btn('导入比赛录像','go-create','','primary'):btn(kind==='sources'?'上传比赛录像':'上传剪辑素材','library-upload',`data-kind="${kind}"`,'primary');
  const venue=(S.data.has_venue||S.data.has_broadcast)&&kind==='outputs'?'<a class="button" href="#venues">场馆漫游</a>':'';
  return heading('媒体库',descriptions[kind],venue+upload)+`
    <div class="filter-tabs" aria-label="媒体分类">${Object.entries(libraryLabels).map(([key,label])=>`<a class="button ${kind===key?'active':''}" href="#library/${key}" ${kind===key?'aria-current="page"':''}>${label}</a>`).join('')}</div>
    <section class="media-library"><div class="panel-heading"><h2>${libraryLabels[kind]}</h2><div class="actions"><input id="media-search" type="search" value="${esc(S.librarySearch)}" placeholder="搜索名称" aria-label="搜索${libraryUnits[kind]}">${btn(S.libraryView==='cards'?'列表视图':'封面视图','media-view','','small')}${btn('刷新','refresh-library','','small')}</div></div><div id="media-list">${mediaList()}</div></section>`
}
const durationText=n=>{if(!n)return '时长待读取';const sec=Math.round(n);return `${Math.floor(sec/60)}:${String(sec%60).padStart(2,'0')}`};
function mediaCard(r,kind='outputs'){
  return `<article class="media-card" data-media-path="${esc(r.path)}"><button type="button" class="media-cover ${r.kind==='audio'?'audio-cover':''}" data-action="preview-file" data-path="${esc(r.path)}" aria-label="播放 ${esc(r.name)}"><span class="cover-fallback">${icon(r.kind==='audio'?'audio':'play')}<span>${r.kind==='audio'?'音频素材':'封面读取中'}</span></span><img alt="${esc(r.name)}的视频封面" hidden><span class="play-label">${icon('play')} 播放</span></button><div class="media-card-info"><h3>${esc(r.title||r.name.replace(/\.[^.]+$/,''))}</h3><p class="media-facts muted">读取视频信息…</p><p class="muted">${date(r.modified)} · ${bytes(r.size)}</p><div class="actions">${kind==='sources'&&r.kind==='video'?btn('用于剪辑','use-material',`data-path="${esc(r.path)}"`,'small'):''}<a class="button small" href="/media?path=${encodeURIComponent(r.path)}${r.collection==='venue'?'':'&download=1'}" download="${r.collection==='venue'?esc(r.title)+'_4K.mp4':''}">下载</a>${r.film_id?btn(r.collection==='venue'?'影片详情':'剪辑详情','film-details',`data-id="${esc(r.film_id)}"`,'small'):''}</div></div></article>`;
}
function mediaList(){
  const rows=S.media[S.libraryKind].filter(r=>(r.name+' '+(r.title||'')).toLowerCase().includes(S.librarySearch.trim().toLowerCase()));
  const pageSize=12;S.libraryPage=Math.min(S.libraryPage,Math.max(0,Math.ceil(rows.length/pageSize)-1));const offset=S.libraryPage*pageSize;
  if(!rows.length){const messages={outputs:'还没有成片，开始制作第一支高光吧。',sources:'还没有比赛源片，上传一段完整比赛录像吧。',materials:'还没有剪辑素材，可上传配音、音效或短片。'};return empty(S.librarySearch?'没有找到匹配的文件。':messages[S.libraryKind],S.librarySearch?'':S.libraryKind==='outputs'?btn('导入比赛录像','go-create','','small'):btn(S.libraryKind==='sources'?'上传比赛录像':'上传剪辑素材','library-upload',`data-kind="${S.libraryKind}"`,'small'))}
  return `<div class="media-grid ${S.libraryView==='list'?'media-list-view':''}">${rows.slice(offset,offset+pageSize).map(r=>mediaCard(r,S.libraryKind)).join('')}</div><div class="media-pagination"><span class="muted">共 ${rows.length} 个${libraryUnits[S.libraryKind]}</span>${rows.length>pageSize?`<div class="actions">${btn('上一页','media-page',`data-page="${S.libraryPage-1}" ${S.libraryPage===0?'disabled':''}`,'small')}<span class="muted">${S.libraryPage+1} / ${Math.ceil(rows.length/pageSize)}</span>${btn('下一页','media-page',`data-page="${S.libraryPage+1}" ${offset+pageSize>=rows.length?'disabled':''}`,'small')}</div>`:''}</div>`;
}
let mediaObserver;
function hydrateMedia(){
  mediaObserver?.disconnect();
  const queue=[];let running=0;
  const drain=()=>{while(running<2&&queue.length){const card=queue.shift();if(!card.isConnected)continue;running++;load(card).finally(()=>{running--;drain()})}};
  const load=async card=>{try{const path=card.dataset.mediaPath;const info=await api('/api/media-info?path='+encodeURIComponent(path));if(!card.isConnected)return;const facts=$('.media-facts',card),cover=$('.media-cover',card),fallback=$('.cover-fallback',card);facts.textContent=[durationText(info.duration),info.width&&info.height?`${info.width} × ${info.height}`:info.status==='ready'?'音频':'信息暂不可用'].join(' · ');if(info.width&&info.height){cover.style.aspectRatio=`${info.width} / ${info.height}`;card.classList.toggle('portrait',info.height>info.width)}if(info.poster){const img=$('img',cover);img.onload=()=>{img.hidden=false;fallback.hidden=true};img.onerror=()=>{$('span:last-child',fallback).textContent='封面暂不可用'};img.src=info.poster}else if(!cover.classList.contains('audio-cover'))$('span:last-child',fallback).textContent='封面暂不可用'}catch{if(card.isConnected){$('.media-facts',card).textContent='信息暂不可用，仍可播放或下载';$('.cover-fallback span:last-child',card).textContent='封面暂不可用'}}};
  mediaObserver=new IntersectionObserver(entries=>{for(const entry of entries)if(entry.isIntersecting){mediaObserver.unobserve(entry.target);queue.push(entry.target)}drain()},{rootMargin:'200px'});
  $$('[data-media-path]').forEach(card=>mediaObserver.observe(card));
}
function venueMovie(movie,index){
  const caption=index?'日光长镜头':'夜场正片';
  const summary=`<span class="venue-caption"><small>${caption} · ${durationText(movie.duration)}</small><strong>${esc(movie.title)}</strong></span>`;
  const art=movie.poster?`<img src="${esc(movie.poster)}" alt="">`:'';
  if(!movie.path)return `<div class="venue-cover">${art}${summary}<span class="venue-status">待收录</span></div>`;
  return `<button type="button" class="venue-cover" data-action="venue-play" data-path="${esc(movie.path)}" data-title="${esc(movie.title)}" aria-label="播放 ${esc(movie.title)} 4K">
    ${art}${summary}<span class="venue-play" aria-hidden="true"><svg viewBox="0 0 24 24"><path d="M7 4v16l13-8Z"/></svg></span></button>`;
}

function venuePair(pairs){
  if(!pairs.length)return '';
  const first=pairs[0];
  return `<section class="panel venue-pairs" aria-label="日夜对照">
    <div class="panel-heading"><div><h2>同一机位，午后与夜场</h2><p class="muted">拖动分界线，或用左右方向键比较光影。</p></div>
      <div class="filter-tabs" role="group" aria-label="选择机位">${pairs.map((pair,i)=>`<button type="button" class="${i?'':'active'}" aria-pressed="${i===0}" data-action="venue-shot" data-day="${esc(pair.day)}" data-night="${esc(pair.night)}">${esc(pair.label)}</button>`).join('')}</div>
    </div>
    <div class="venue-wipe">
      <img class="night" src="${esc(first.night)}" alt="${esc(first.label)} · 夜场">
      <img class="day" src="${esc(first.day)}" alt="${esc(first.label)} · 午后">
      <span class="venue-day">午后</span><span class="venue-night">夜场</span>
      <input type="range" min="0" max="100" value="50" aria-label="午后画面所占百分比">
    </div></section>`;
}

async function venuesPage(){
  const venue=await api('/api/venues');
  const motion=S.data.has_broadcast?
    '<a class="venue-view broadcast-link" href="/static/broadcast.html">'+
    '<img src="/venue/broadcast/posters/showreel.jpg" alt="">'+
    '<div><h2>片头与转场</h2><p>四款 4K 片头、四条透明转场与动态排名卡。可选四首常规曲或场馆声，《五大囧》另有四首专属配乐。</p></div>'+icon('arrow')+'</a>':'';
  if(!venue&&motion)return heading('场馆素材','VolleyMole · 30 帧/秒')+motion;
  if(!venue)return heading('场馆漫游','本地场馆项目')+empty('当前工作区还没有场馆交付包。将完整目录放在 outputs/venues/after-practice/ 后刷新。');
  const directory=S.data.workspace.replace(/\/$/,'')+'/'+venue.directory;
  const view=(key,title,tip)=>venue.views[key]?`<a class="venue-view" href="${esc(venue.views[key])}" target="_blank" rel="noopener noreferrer">
    <div><h2>${title}</h2><p>${tip}</p></div>${icon('arrow')}</a>`:'';
  return heading(esc(venue.title),'排球馆重建 · Blender 4.5 · 3840 × 2160 · 24 帧/秒','<a class="button" href="#library/outputs">我的成片</a>')+`
    <div class="venue-grid">${venue.movies.map(venueMovie).join('')}</div>
    ${venue.movies.some(movie=>!movie.path)?'<p class="muted">在工作区运行 <code>python -m volleymole.venues publish</code> 校验并收录影片。</p>':''}
    <div class="venue-grid">
      ${view('walk','自由漫游','从过廊走到网前，或升高俯瞰两套界线。实时模型简化了材质和光影，需要 WebGL 2。')}
      ${view('panorama','六站全景','从六幅 360° 全景查看地板反光、网绳与场边物件。拖动环视，在端线切换日夜。')}
    </div>
    ${motion}
    ${venuePair(venue.pairs)}
    <section class="panel venue-files"><div class="panel-heading"><div><h2>制作档案</h2>
      <p class="muted">在工作台所在的电脑上打开此目录，可查看工程、母版和研究记录。</p></div></div>
      <div class="venue-file"><strong>交付目录</strong><code>${esc(directory)}</code>
        ${btn('复制目录','venue-copy','aria-label="复制交付目录"','small')}</div>
      ${venue.documents.map(doc=>{
        const path=directory+'/'+doc.file;
        return `<div class="venue-file"><strong>${esc(doc.label)}</strong><code data-path="${esc(path)}">${esc(doc.file)}</code>
          ${btn('复制路径','venue-copy',`aria-label="复制${esc(doc.label)}路径"`,'small')}</div>`;
      }).join('')}</section>`;
}

function venueShot(button){
  for(const choice of $$('[data-action="venue-shot"]')){
    choice.classList.toggle('active',choice===button);
    choice.setAttribute('aria-pressed',String(choice===button));
  }
  for(const light of ['day','night']){
    const image=$('.venue-wipe .'+light);
    image.alt=button.textContent+' · '+(light==='day'?'午后':'夜场');
    image.src=button.dataset[light];
  }
}

async function copyVenuePath(button){
  const code=$('code',button.parentElement);
  const path=code.dataset.path||code.textContent;
  try{
    await navigator.clipboard.writeText(path);
    toast('已复制完整路径');
  }catch{
    code.textContent=path;
    const range=document.createRange();range.selectNodeContents(code);
    const selection=getSelection();selection.removeAllRanges();selection.addRange(range);
    toast('已选中路径，请使用系统复制功能');
  }
}

function playVenueFilm({path,title}){
  const url='/media?path='+encodeURIComponent(path);
  openPreview(title,`<video class="video-preview" controls playsinline autoplay src="${url}"></video>
    <div class="toolbar"><a class="button" href="${url}" download="${esc(title)}_4K.mp4">下载 4K 影片</a></div>`);
}

async function filmDetails(id){const film=await api('/api/film?id='+encodeURIComponent(id));
  if(film.collection==='venue'){
    const status={passed:'成片检查通过',failed:'成片检查未通过',unknown:'暂无成片检查记录'};
    openPreview(film.title,`<p>场馆影片 · ${film.video.width} × ${film.video.height} · ${durationText(film.video.duration)}</p>
      <p>${status[film.verification]}</p>${S.data.has_venue?btn('进入场馆漫游','go-venue','','primary'):''}`);
    return;
  }
  const checks={passed:'成片检查通过（不代表语义识别准确率）',failed:'成片检查未通过',unknown:'暂无成片检查通过记录'};openPreview(film.title,`<p>入选回合：${film.highlights.length}</p><p>成片风格：${esc(labels[film.design_suite]||film.design_suite||'未标注')}</p><p>画面：${film.video.width} × ${film.video.height} · ${durationText(film.video.duration)}</p><p>${checks[film.verification]}</p>${S.data.has_broadcast?btn('加入场馆片头','add-opener','data-id="'+esc(film.id)+'"','small'):''}${film.highlights.length?`<ol class="film-rallies">${film.highlights.map(r=>`<li>${esc(r.title)}</li>`).join('')}</ol>`:''}`)}

async function viewRun(path){const data=await api('/api/run?path='+encodeURIComponent(path));const reports=data.reports;const stages=reports['state.json']?.stages||{};const d=reports['edit_decision.json'];const html=`<div class="panel-heading"><div><h2>${esc(path.split('/').pop())}</h2><p class="path">${esc(path)}</p></div><div class="actions">${btn('收录成片','publish-run',`data-path="${esc(path)}"`,'small')}${btn('重新渲染','rerender',`data-path="${esc(path)}"`,'small')}${btn('验证成片','verify-run',`data-path="${esc(path)}"`,'small')}${btn('复核慢回放','review-run',`data-path="${esc(path)}"`,'small')}</div></div><div class="stage-list">${Object.entries(stages).map(([key,v])=>`<span class="stage ${esc(v.status)}">${esc(stageLabel(key))} · ${esc(v.status==='complete'?'已完成':v.status==='running'?'进行中':v.status==='failed'?'失败':v.status)}</span>`).join('')}</div>${d?.selected?`<h3 class="section-heading">入选回合 · ${d.selected.length} 个</h3><div class="table-wrap"><table><thead><tr><th>排名</th><th>回合</th><th>标题 / 理由</th><th>区间（秒）</th></tr></thead><tbody>${d.selected.map(x=>`<tr><td>${esc(x.rank)}</td><td>${esc(x.rally_id)}</td><td>${esc(x.title||x.reason||x.reasoning||'')}</td><td>${esc(x.clip_start_sec)} — ${esc(x.clip_end_sec)}</td></tr>`).join('')}</tbody></table></div>`:''}<h3 class="section-heading">产物与视频</h3>${fileTable(data.artifacts,false)}${data.limited?'<p class="muted">仅列出前 500 项；更多文件请使用目录浏览。</p>':''}<details class="form-section"><summary>分析与验证报告（${Object.keys(reports).length}）</summary>${Object.entries(reports).map(([name,value])=>`<details class="form-section"><summary>${esc(name)}</summary><pre class="json-view">${esc(JSON.stringify(value,null,2))}</pre></details>`).join('')}</details>`;if(S.route==='library'&&$('#run-view')){$('#run-view').innerHTML=`<section class="panel">${html}</section>`;$('#run-view').scrollIntoView({behavior:matchMedia('(prefers-reduced-motion: reduce)').matches?'instant':'smooth',block:'start'})}else openPreview('运行详情',html)}
function templatesPage(){return heading('成片模板','选择完整视觉套装，或者保存自己的常用配置。',btn('导入 JSON','import-template')+btn('＋ 新建模板','new-template','','primary'))+templateCards(null,'edit-template')+'<div id="template-editor"></div>'+`<p class="muted">内置模板保留原样。自定义配置以新名称保存，支持导出与跨工作区导入。</p>`}
function renderTemplateEditor(doc){S.template=structuredClone(doc);S.templateValues={...doc.options};const builtin=S.data.templates.find(t=>t.name===doc.name)?.builtin;const valid=['top_k','collection','analysis_mode','ranker','style','art_theme','title_template','transition_style','design_suite','design_language','quality','replays','replay_speed','replay_review','replay_review_timeout','replay_review_concurrency','replay_scan_fps','replay_review_fps','replay_review_width','replay_max_expansions'];$('#template-editor').innerHTML=`<section class="panel template-edit-panel"><div class="panel-heading"><h2>编辑模板</h2>${doc.name==='side-out'&&builtin?btn('用此模板创建剪辑','start-template','data-name="side-out"','primary'):''}${btn('导出当前模板','export-template','','small')}</div><form id="template-form"><div class="form-grid"><div class="field"><label for="template-name">模板名称 *</label><input id="template-name" required value="${esc(builtin?doc.name+'-my':doc.name)}" placeholder="my-team"><small>同名文件不覆盖，修改已有模板请换一个名称保存。</small></div><div class="field"><label for="template-description">描述</label><input id="template-description" value="${esc(doc.description||'')}"></div></div>${venueControls('template',S.templateValues)}<details class="form-section" open><summary>剪辑与视觉配置</summary><div class="form-grid">${cmd('run').fields.filter(f=>valid.includes(f.key)).map(f=>field({...f,required:false},S.templateValues,'template')).join('')}</div></details><details class="form-section" open><summary>短梗音效设置</summary><div class="form-grid">${[{key:'enabled',label:'启用短梗音效',type:'boolean'},{key:'max_cues',label:'最多短梗次数',type:'integer'},{key:'rms_db',label:'配音音量（dB）',type:'number'},{key:'duck_db',label:'原声降低（dB）',type:'number'}].map(f=>field(f,doc.audio||{},'template-audio')).join('')}</div></details>${doc.typography?'<div class="notice">水墨字体：大标题用毛笔字，副题、编号、日期和回放提示用楷体。</div>':''}<details class="form-section" open><summary>激情幽默解说</summary><p class="muted">快节奏解说在追球时提速，关键动作扬调，慢放时收住。五大囧给笑点留半拍。填写并核对文案后，用“激情幽默解说”工具配音。</p><div class="form-grid">${[{key:'enabled',label:'生成解说文案计划',type:'boolean'},{key:'speaker',label:'解说音色',type:'text',choices:['Vivian','Eric','Dylan','Serena','Uncle_Fu'],default:'Vivian'},{key:'delivery',label:'解说节奏与语调',type:'text',choices:['courtside','standard'],default:'courtside'},{key:'rms_db',label:'解说音量（dB）',type:'number'},{key:'action_rms_db',label:'动作段音量（dB）',type:'number'},{key:'duck_db',label:'说话时原声降低（dB）',type:'number'}].map(f=>field(f,doc.narration||{enabled:false},'template-narration')).join('')}</div></details><div id="template-error"></div><div class="form-footer"><span class="muted">模板不包含录像路径、设备或 API 密钥。</span><button class="button primary" type="submit">保存为新模板</button></div></form></section>`;$('#template-editor').scrollIntoView({behavior:matchMedia('(prefers-reduced-motion: reduce)').matches?'instant':'smooth'})}
function templateDocument(){const doc={version:1,name:$('#template-name').value.trim(),description:$('#template-description').value,options:S.templateValues,audio:S.template.audio||{}};if(S.template.typography&&(doc.options.design_suite==='sumi'||((doc.options.design_suite||'custom')==='custom'&&(doc.options.title_template||'').startsWith('sumi-'))))doc.typography=structuredClone(S.template.typography);if(S.template.narration)doc.narration=structuredClone(S.template.narration);return doc}
function modelResourceCard(model) {
 const present = model.files.filter(file => file.present).length;
 const available = present === model.files.length && model.files.every(file => file.size_matches);
 const status = available ? '文件齐全' : present ? '文件不全或大小不符' : '本目录未安装';
 const version = {baseline:'原版', retrained:'本地重训版', consolidated:'多任务合并版', 'local-export':'本机导出', custom:'自定义'}[model.variant] || '自定义';
 const id = esc(model.id);
 const buttons = [];
 if (model.verifiable || model.managed) buttons.push(btn('校验','model-job',`data-name="${id}" data-sub="verify"`,'small'));
 if (model.downloadable) buttons.push(btn('下载','model-job',`data-name="${id}" data-sub="fetch"`,'small'));
 return `<div class="resource-card"><strong>${esc(model.title)}</strong><code class="model-id">${id}</code>
  <small>${esc(model.backbone)} · ${version}</small><p>${esc(model.method)}</p>
  <span class="badge ${available?'succeeded':''}">${status}</span>
  <div class="actions resource-actions">${buttons.join('')}</div></div>`;
}
async function resourcesPage(){S.data.resources=await api('/api/resources');const r=S.data.resources;return heading('模型与资源','检查本地资源，下载或导入固定版本文件。',btn('刷新状态','refresh-resources'))+`<div class="bento-grid workspace-grid"><section class="panel resource-environment"><div class="panel-heading"><h2>运行环境</h2></div><div class="resource-grid"><div class="resource-card"><strong>Python ${esc(r.python)}</strong><small>当前网页与任务使用同一 Python 环境</small></div><div class="resource-card"><strong>FFmpeg / FFprobe</strong><span class="badge ${r.ffmpeg&&r.ffprobe?'succeeded':'failed'}">${r.ffmpeg&&r.ffprobe?'可用':'未完整安装'}</span></div><div class="resource-card"><strong>磁盘可用空间</strong><small>${bytes(r.disk_free)}</small></div></div></section><section class="panel resource-models"><div class="panel-heading"><div><h2>推理模型</h2><p class="path">${esc(r.model_directory)}</p></div><div class="actions">${btn('校验核心模型','resource-job','data-command="models" data-sub="verify"','small')}${r.model_inventory.some(m=>m.downloadable)?btn('下载核心模型','resource-job','data-command="models" data-sub="fetch"','small'):''}${btn('导入模型','open-tool','data-command="models" data-sub="import-file"','small')}</div></div><div class="resource-grid">${r.model_inventory.map(modelResourceCard).join('')}</div><p class="muted">点“校验”可核对登记文件的 SHA-256。</p></section><section class="panel resource-assets"><div class="panel-heading"><h2>插画、字体与转场</h2><span class="badge">${esc(r.assets.version)}</span></div><p>已找到 ${r.assets.present} / ${r.assets.total} 个资源文件</p><p class="path">${esc(r.assets.directory)}</p><div class="actions">${btn('校验素材','resource-job','data-command="assets" data-sub="verify"')}${btn('下载素材','resource-job','data-command="assets" data-sub="fetch"')}${btn('导入素材 ZIP','open-tool','data-command="assets" data-sub="import-file"')}</div><p class="muted">网页按版本保存到 data/visual-assets/，新任务自动使用当前版本。自定义路径可在专业工具中指定。</p></section></div>`}
async function settingsPage(){const settings=await api('/api/settings');return heading('工作区设置','配置语义分析服务与本地工作环境。')+`<div class="bento-grid workspace-grid"><section class="panel settings-main"><div class="panel-heading"><h2>语义模型 API</h2><span class="badge">${settings.has_key?'密钥已配置':'尚未配置密钥'}</span></div><form id="settings-form"><div class="form-grid"><div class="field wide"><label for="api-base-url">API 地址 *</label><input id="api-base-url" type="url" value="${esc(settings.base_url)}" placeholder="https://your-provider.example/v1" required></div><div class="field"><label for="api-model">模型名称 *</label><input id="api-model" value="${esc(settings.model)}" required></div><div class="field"><label for="api-vision-model">独立视觉复核模型（可选）</label><input id="api-vision-model" value="${esc(settings.vision_model)}"></div><div class="field wide"><label for="api-key">API 密钥</label><input id="api-key" type="password" autocomplete="new-password" placeholder="${settings.has_key?'已配置，留空保留原密钥':'填写服务商提供的密钥'}"><small>密钥保存在本机 llm_api.json，不会显示在网页响应与日志中。</small></div></div><p><label class="muted"><input type="checkbox" id="clear-api-key"> 删除已保存的密钥</label></p><div class="notice">使用语义功能会发送抽样画面，部分事件模式还会发送同步音频。本地规则排名不需要 API。</div><div id="settings-error"></div><button class="button primary" type="submit">保存 API 设置</button></form></section><section class="panel settings-aside"><h2>当前工作区</h2><p class="path">${esc(S.data.workspace)}</p><p class="muted">素材、成片、个人模板与网页任务记录均留在此工作区。服务默认只监听本机；使用 --host 指定服务器局域网 IP 可启用局域网访问；可重复指定 --host 保留本机访问，也支持 SSH 端口转发。</p><div class="actions">${btn('调整算法与评分权重','algorithm-editor')}</div></section></div>`}
async function render(preserveScroll=false){const scroll=preserveScroll?window.scrollY:0;const epoch=++S.epoch;S.route=location.hash.slice(1).split('/')[0]||'home';if(!names[S.route])S.route='home';$$('[data-nav]').forEach(a=>{const selected=a.dataset.nav===S.route;a.classList.toggle('active',selected);if(selected)a.setAttribute('aria-current','page');else a.removeAttribute('aria-current')});$('#breadcrumb').textContent='工作台 / '+names[S.route];setMenu(false);let html;try{html=await ({home,create,jobs:jobsPage,library:libraryPage,venues:venuesPage,templates:templatesPage,tools:toolsPage,resources:resourcesPage,settings:settingsPage}[S.route])();if(epoch!==S.epoch)return;$('#app').dataset.page=S.route;$('#app').innerHTML=html;if(S.route==='tools'&&S.tool==='broadcast')refreshBroadcastForm(S.toolValues['broadcast:assemble']||{},false);hydrateMedia();if(S.route==='jobs'&&S.selectedJob)await showJob(S.selectedJob)}catch(e){if(epoch===S.epoch)$('#app').innerHTML=errorBox(e.message)}window.scrollTo(0,scroll);
  if(location.hash==='#templates/side-out' && $('#template-editor')){
    const doc=S.data.templates.find(t=>t.name==='side-out');
    if(doc)renderTemplateEditor(doc);
  }
}
function go(page){if(location.hash==='#'+page)render();else location.hash=page}
function getScope(scope){if(scope==='create')return S.createValues[S.createMode];if(scope==='tool')return S.toolValues[S.tool+':'+S.sub]||={};if(scope==='template')return S.templateValues;if(scope==='template-audio')return S.template.audio||={};if(scope==='template-narration')return S.template.narration||={};return {}}
function fieldSpec(key,scope){if(scope==='create')return fieldsFor(S.createMode,'').find(f=>f.key===key);if(scope==='tool')return fieldsFor(S.tool,S.sub).find(f=>f.key===key);if(scope==='template')return cmd('run').fields.find(f=>f.key===key);if(scope==='template-narration')return {type:key==='enabled'?'boolean':['speaker','delivery'].includes(key)?'text':'number'};return {type:key==='enabled'?'boolean':key==='max_cues'?'integer':'number'}}
function changeField(el){const {field:key,scope}=el.dataset;if(!key)return;const spec=fieldSpec(key,scope);let value=el.value;const values=getScope(scope);if(value===''){delete values[key]}else{if(spec.type==='boolean')value=value==='true';else if(['integer','number'].includes(spec.type))value=Number(value);else if(spec.multiple)value=value.trim().split(/\s+/);values[key]=value}if(['template','create'].includes(scope)&&key==='design_suite'){
  const suite=scope==='create'?effectiveCreate().design_suite:values.design_suite;
  document.getElementById('venue-'+scope).hidden=suite!=='side-out';
  if(suite!=='side-out')for(const field of Object.keys(values))if(field.startsWith('venue_'))delete values[field];
  document.getElementById('venue-'+scope).outerHTML=venueControls(scope,values);
}
if(scope==='create'&&(key.startsWith('venue_')||key==='design_suite')){
  $('.preset-layout').outerHTML=presetSelector();
}
if(scope==='tool'&&S.tool==='broadcast'&&['intro','transition','score','card_score','mix_level'].includes(key))refreshBroadcastForm(values);if(scope==='create'&&key==='collection'&&['bloopers','both'].includes(value)){values.ranker='auto';values.analysis_mode='events';const rank=$('#create-ranker');if(rank)rank.value='auto';const analysis=$('#create-analysis_mode');if(analysis)analysis.value='events'}if(scope==='create'){$('#argument-preview').textContent=JSON.stringify(values,null,2);updateCreateSummary()}}
function setField(id,value){const el=document.getElementById(id);if(!el)return;el.value=value;if(el.dataset.field)changeField(el);else el.dispatchEvent(new Event('change',{bubbles:true}))}
const presentableFile=path=>!/\.(mp4|mov|mkv|avi|webm|m4v|mts|m2ts|wav|mp3|m4a|aac|flac|ogg)$/i.test(path)||path.startsWith('data/')||path.startsWith('outputs/published/');
function fileTable(entries,browse=true){return entries.length?`<div class="table-wrap"><table><thead><tr><th>名称</th><th>大小</th><th>操作</th></tr></thead><tbody>${entries.map(e=>`<tr><td>${e.directory?'▤':'▧'} ${e.directory&&browse?`<button class="text-button" data-action="picker-dir" data-path="${esc(e.path)}">${esc(e.name)}</button>`:esc(e.name)}</td><td>${e.directory?'—':bytes(e.size)}</td><td><div class="actions">${e.directory?'':presentableFile(e.path)?btn('预览','preview-file',`data-path="${esc(e.path)}"`,'small'):'<span class="muted">后台产物，收录后可播放</span>'}${browse&&S.picker?.target&&e.directory===S.picker.directory?btn('选择','picker-select',`data-path="${esc(e.path)}"`,'small'):''}${!e.directory&&presentableFile(e.path)?`<a class="button small" href="/media?path=${encodeURIComponent(e.path)}&download=1" download>下载</a>`:''}</div></td></tr>`).join('')}</tbody></table></div>`:empty('目录中暂无可显示的文件。')}
async function openPicker(path='.',options={}){S.picker={...options,path};$('#picker').innerHTML='<div class="loading">正在读取目录…</div>';if(!$('#picker').open)$('#picker').showModal();await pickerDir(path)}
async function pickerDir(path,offset=0){try{const d=await api('/api/files?path='+encodeURIComponent(path)+'&offset='+offset);S.picker.path=d.path;$('#picker').innerHTML=`<div class="panel-heading"><h2 id="picker-title">${S.picker.target?(S.picker.directory?'选择目录':'选择文件'):'工作区文件'}</h2>${btn('关闭','close-picker','','small')}</div><div class="browse-location"><input id="picker-path" value="${esc(d.path)}" aria-label="目录路径">${btn('前往','picker-go','','small')}</div><div class="toolbar">${d.parent!==null?btn('↑ 上一级','picker-dir',`data-path="${esc(d.parent)}"`,'small'):''}${['data','runs','outputs','models','templates'].map(p=>btn(p,'picker-dir',`data-path="${p}"`,'small')).join('')}</div><div class="dialog-body">${fileTable(d.entries)}</div><div class="dialog-footer"><span class="muted">${d.total} 项</span>${offset?btn('上一页','picker-page',`data-offset="${Math.max(0,offset-200)}"`,'small'):''}${offset+200<d.total?btn('下一页','picker-page',`data-offset="${offset+200}"`,'small'):''}${S.picker.target&&S.picker.directory?btn('使用此目录','picker-select',`data-path="${esc(d.path)}"`,'primary'):''}</div>`}catch(e){$('#picker').innerHTML=`<div class="panel-heading"><h2 id="picker-title">选择文件</h2>${btn('关闭','close-picker','','small')}</div>${errorBox(e.message)}${btn('返回工作区','picker-dir','data-path="."')}`}}
function openPreview(title,html){$('#preview').innerHTML=`<div class="panel-heading"><h2 id="preview-title">${esc(title)}</h2>${btn('关闭','close-preview','','small')}</div><div class="dialog-body">${html}</div>`;if(!$('#preview').open)$('#preview').showModal()}
async function previewFile(path){const ext=path.split('.').pop().toLowerCase();const url='/media?path='+encodeURIComponent(path);let html;if(['mp4','mov','mkv','webm','m4v','avi'].includes(ext))html=`<video class="video-preview" controls preload="metadata" src="${url}"></video><p class="muted">浏览器播放能力取决于源视频编码；无法播放时可以下载，或使用生成的 H.264 成片。</p>`;else if(['wav','mp3','m4a','aac','flac','ogg'].includes(ext))html=`<audio controls src="${url}"></audio>`;else if(['png','jpg','jpeg','webp'].includes(ext))html=`<img class="video-preview" src="${url}" alt="${esc(path)}">`;else if(ext==='json'){const data=await api('/api/json?path='+encodeURIComponent(path));html=`<pre class="json-view">${esc(JSON.stringify(data,null,2))}</pre>`}else html='<p class="muted">此格式请下载后查看。</p>';openPreview(path.split('/').pop(),html+`<div class="toolbar"><a class="button" href="${url}&download=1" download>下载文件</a></div>`)}
function startUpload(options={}){S.upload=options;const el=$('#upload-input');el.accept=options.library&&options.collection!=='sources'?'video/*,audio/*,.mkv,.mts,.m2ts':options.video||options.collection==='sources'?'video/*,.mkv,.mts,.m2ts':'.mp4,.mov,.mkv,.avi,.webm,.wav,.mp3,.m4a,.aac,.flac,.ogg,.json,.zip,.pt,.pth,.onnx,.ttf,.otf';el.multiple=options.multiple!==false;el.value='';el.click()}
async function uploadFiles(files,options){if(!files.length)return;const batch=randomId();const purpose=options.video?'sources':options.collection||'';const results=[];const status=$('#upload-status');if(status)status.innerHTML='<div class="upload-progress"><span id="upload-message"></span><progress id="upload-progress" value="0" max="100"></progress></div>';try{for(const file of files){const result=await new Promise((resolve,reject)=>{const xhr=new XMLHttpRequest();xhr.open('POST','/api/upload?name='+encodeURIComponent(file.name)+'&batch='+batch+'&purpose='+encodeURIComponent(purpose));xhr.setRequestHeader('X-VolleyMole-Token',S.data.token);xhr.upload.onprogress=e=>{const message=`正在上传 ${file.name} · ${bytes(e.loaded)} / ${bytes(file.size)}`;if($('#upload-message')){$('#upload-message').textContent=message;$('#upload-progress').value=e.lengthComputable?e.loaded/e.total*100:0}else toast(message)};xhr.onload=()=>{try{const d=JSON.parse(xhr.responseText);xhr.status<300?resolve(d):reject(Error(d.error))}catch{reject(Error('上传响应异常'))}};xhr.onerror=()=>reject(Error('上传连接中断，请检查服务后重新上传'));xhr.onabort=()=>reject(Error('上传已取消'));xhr.send(file)});results.push(result)}if(options.target)setField(options.target,options.directory?results[0].directory:results[0].path);if(options.video){const mode=options.mode||S.createMode;S.createValues[mode][mode==='match'?'input_dir':'video']=mode==='match'?results[0].directory:results[0].path;S.sources[mode]=results.map(r=>({name:r.path.split('/').pop(),path:r.path}));if(mode==='match'){delete S.createValues.match.date;const days=[...new Set(S.sources.match.map(r=>sourceDate(r.name)).filter(Boolean))];if(days.length===1)S.createValues.match.date=days[0]}if(S.route==='create')await render()}toast(`已上传 ${results.length} 个文件`);if(options.library){S.librarySearch='';S.libraryPage=0;go('library/'+(options.collection||'materials'))}}catch(e){if(status?.isConnected)status.innerHTML=errorBox(e.message);toast(e.message)}}
async function submitJob(command,subcommand,values,title){const j=await api('/api/jobs',{command,subcommand:subcommand||null,values,title:title||cmd(command).title});S.selectedJob=j.id;await refreshJobs();go('jobs');toast('任务已加入队列');return j}
function download(name,text,type='application/json'){const url=URL.createObjectURL(new Blob([text],{type}));const a=document.createElement('a');a.href=url;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000)}
async function algorithmEditor(){S.algorithm=await api('/api/defaults');function fields(d,prefix=''){return Object.entries(d).map(([k,v])=>typeof v==='object'?`<h3 class="wide">${esc(k)}</h3>${fields(v,prefix+k+'.')}`:`<div class="field"><label for="alg-${prefix+k}">${esc(prefix+k)}</label><input id="alg-${prefix+k}" data-alg="${prefix+k}" type="${typeof v==='number'?'number':'text'}" step="any" value="${esc(v)}"></div>`).join('')}openPreview('回合算法与评分权重',`<form id="algorithm-form"><p class="muted">从项目默认配置开始，保存为独立文件，不修改原始默认值。</p><div class="form-grid">${fields(S.algorithm)}</div><div id="algorithm-error"></div><div class="dialog-footer"><button class="button primary" type="submit">保存并用于新剪辑</button></div></form>`)}
function audioEditor(){openPreview('配音时间点编辑器',`<form id="audio-form"><div class="field"><label for="audio-video">需要配音的成片 *</label><div class="field-row"><input id="audio-video" value="${esc(S.audioVideo)}" required placeholder="选择已渲染的 MP4">${btn('浏览','browse-field','data-target="audio-video" data-directory="0"','small')}${btn('预览','audio-video-preview','','small')}</div></div><div id="audio-inline-preview"></div><p class="muted">每处配音使用完整短句（0.1–5 秒）。时间以成片开头为零点；原声只在配音期间降低。</p><div id="cues">${S.cues.map(cueRow).join('')}</div><div class="toolbar">${btn('＋ 添加配音点','add-cue','','small')}</div><div id="audio-error"></div><div class="dialog-footer"><button class="button primary" type="submit">保存计划并打开混音工具</button></div></form>`)}
function cueRow(c,i){return `<div class="cue"><div class="panel-heading"><h3>配音 ${i+1}</h3>${btn('移除','remove-cue',`data-index="${i}"`,'small danger')}</div><div class="form-grid"><div class="field wide"><label for="cue-${i}-asset">本地声音素材 *</label><div class="field-row"><input id="cue-${i}-asset" data-cue="${i}" data-key="asset" required value="${esc(c.asset||'')}">${btn('浏览','browse-field',`data-target="cue-${i}-asset" data-directory="0"`,'small')}${btn('上传','upload-field',`data-target="cue-${i}-asset"`,'small')}</div></div>${[['at_sec','插入时间（秒）',0,86400],['source_start_sec','素材起点（秒）',0,86400],['source_end_sec','素材终点（秒）',.1,86400],['rms_db','配音音量（dB）',-36,-14],['duck_db','原声降低（dB）',-12,0]].map(([k,label,min,max])=>`<div class="field"><label for="cue-${i}-${k}">${label}</label><input id="cue-${i}-${k}" type="number" step="any" min="${min}" max="${max}" data-cue="${i}" data-key="${k}" value="${c[k]}" required></div>`).join('')}</div></div>`}
document.addEventListener('input',e=>{
  if(e.target.matches('.venue-wipe input'))e.target.parentElement.style.setProperty('--wipe',e.target.value+'%');
});
document.addEventListener('input',e=>{if(e.target.dataset.field)changeField(e.target);if(e.target.id==='job-title')S.createTitle=e.target.value;if(e.target.id==='media-search'){S.librarySearch=e.target.value;S.libraryPage=0;$('#media-list').innerHTML=mediaList();hydrateMedia()}if(e.target.id==='source-search')$('#source-options').innerHTML=sourceOptions();if(e.target.id==='audio-video')S.audioVideo=e.target.value;if(e.target.dataset.cue!==undefined){const {cue,key}=e.target.dataset;S.cues[Number(cue)][key]=key==='asset'?e.target.value:Number(e.target.value)}});
document.addEventListener('change',e=>{if(e.target.dataset.field)changeField(e.target);if(e.target.id==='audio-video')S.audioVideo=e.target.value;if(e.target.dataset.cue!==undefined){const {cue,key}=e.target.dataset;S.cues[Number(cue)][key]=key==='asset'?e.target.value:Number(e.target.value)}});
document.addEventListener('click',async e=>{const b=e.target.closest('[data-action]');if(!b)return;const d=b.dataset;try{switch(d.action){
case 'go-create':go('create');break;
case 'choose-source':await chooseSource();break;
case 'select-source':{const choice=S.sourceChoices[Number(d.index)];if(S.createMode==='run'){S.createValues.run.video=choice.rows[0].path;S.sources.run=choice.rows}else{const groups=await api('/api/matches?path='+encodeURIComponent(choice.directory));if(!groups.some(g=>g.date===choice.day))throw Error('未找到此比赛日期');S.createValues.match.input_dir=choice.directory;S.createValues.match.date=choice.day;S.sources.match=choice.rows}$('#preview').close();await render();break}
case 'create-choice':{const v=S.createValues[S.createMode];v[d.key]=d.key==='top_k'?Number(d.value):d.value;if(d.key==='collection'&&['bloopers','both'].includes(d.value)){v.ranker='auto';v.analysis_mode='events'}await render(true);$(`[data-key="${d.key}"][aria-pressed="true"]`)?.focus({preventScroll:true});break}
case 'preview-preset':openPreview('风格预览',`<img class="preset-enlarged" src="/static/previews/${d.suite}.png" alt="成片风格大图">`);break;
case 'film-details':await filmDetails(d.id);break;
case 'add-opener':
  S.tool='broadcast';S.sub='assemble';
  S.toolValues['broadcast:assemble']={movie:'outputs/published/'+d.id+'/video.mp4',intro:'rush'};
  $('#preview').close();go('tools');break;
case 'go-venue':$('#preview').close();go('venues');break;
case 'venue-play':playVenueFilm(d);break;
case 'venue-shot':venueShot(b);break;
case 'venue-copy':await copyVenuePath(b);break;
case 'publish-run':await api('/api/publish',{run:d.path});toast('成片已收录');go('library/outputs');break;
case 'media-view':S.libraryView=S.libraryView==='cards'?'list':'cards';await render();break;
case 'create-mode':S.createMode=d.mode;await render();break;
case 'select-template':selectPreset(d.name);await render(true);$('.preset-card.selected')?.focus({preventScroll:true});break;
case 'clear-template':selectPreset(null);await render(true);break;
case 'start-template':selectPreset(d.name);go('create');break;
case 'preview-venue':{
  if(!broadcastIntros.includes(d.clip)||!broadcastScores.includes(d.score))break;
  const file=`portrait/${d.clip}`;
  openPreview(labels[d.clip]+' · '+broadcastTrack(d.clip,d.score),`<video class="preset-enlarged" controls playsinline autoplay poster="/venue/broadcast/posters/${file}.jpg" src="/venue/broadcast/${broadcastDir(d.score)}preview/${file}.mp4"></video>`);break;
}
case 'upload-video':startUpload({video:true,mode:S.createMode,multiple:S.createMode==='match'});break;
case 'upload-field':startUpload({target:d.target,multiple:false,collection:/^cue-\d+-asset$/.test(d.target)?'materials':d.target==='create-video'?'sources':undefined});break;
case 'library-upload':startUpload({library:true,collection:d.kind});break;
case 'refresh-library':await render();toast('文件列表已更新');break;
case 'media-page':S.libraryPage=Number(d.page);$('#media-list').innerHTML=mediaList();hydrateMedia();$('#media-search').focus();break;
case 'use-material':S.createMode='run';S.createValues.run.video=d.path;go('create');break;
case 'open-jobs':S.selectedJob=null;S.jobFilter=d.filter;go('jobs/clips');break;
case 'browse-field':{const el=document.getElementById(d.target);const value=el?.value||'';let path=value.includes('/')?value.slice(0,value.lastIndexOf('/')):'.';if(d.directory==='1'&&value)path=value;await openPicker(path||'.',{target:d.target,directory:d.directory==='1'});break}
case 'library-browse':await openPicker(d.path);break;
case 'picker-dir':await pickerDir(d.path);break;
case 'picker-go':await pickerDir($('#picker-path').value);break;
case 'picker-page':await pickerDir(S.picker.path,Number(d.offset));break;
case 'picker-select':setField(S.picker.target,d.path);$('#picker').close();break;
case 'close-picker':$('#picker').close();break;
case 'close-preview':$('#preview').close();$('#preview').innerHTML='';break;
case 'preview-file':$('#picker').close();await previewFile(d.path);break;
case 'scan-matches':{const path=S.createValues.match.input_dir;if(!path)throw Error('请先上传多局录像，或从已有源片选择比赛。');const groups=await api('/api/matches?path='+encodeURIComponent(path));S.sources.match=groups.flatMap(g=>g.sets.map(r=>({path:r.path,name:r.path.split('/').pop()})));updateCreateSummary();$('#match-groups').innerHTML=groups.map(g=>`<div class="notice"><strong>${esc(g.date)}</strong> · ${g.sets.map(s=>'第 '+s.number+' 局').join('、')} ${btn('使用此日期','use-date',`data-date="${g.date}"`,'small')}</div>`).join('')||empty('未找到符合命名规则的比赛录像');break}
case 'use-date':setField('create-date',d.date);toast('已选择比赛日期');break;
case 'tool-select':S.tool=d.command;S.sub='';await render();break;
case 'tool-sub':S.sub=d.sub;await render();break;
case 'open-tool':S.tool=d.command;S.sub=d.sub||'';go('tools');break;
case 'refresh-jobs':await refreshJobs();toast('任务列表已更新');break;
case 'job-detail':S.selectedJob=d.id;if(S.route!=='jobs')go('jobs');else{await showJob(d.id);$('#job-detail').scrollIntoView({behavior:matchMedia('(prefers-reduced-motion: reduce)').matches?'instant':'smooth'})}break;
case 'filter-jobs':S.jobFilter=d.filter;await render();break;
case 'cancel-job':await api('/api/cancel/'+d.id,{});await refreshJobs();toast('已请求取消任务');break;
case 'retry-job':{const j=S.jobs.find(x=>x.id===d.id);if(['run','match'].includes(j.command)){S.createMode=j.command;S.createValues[j.command]={...j.values};S.createTitle=j.title+' · 重试';go('create')}else{S.tool=j.command;S.sub=j.subcommand||'';S.toolValues[S.tool+':'+S.sub]={...j.values};go('tools')}break}
case 'download-log':{const j=await api('/api/jobs/'+d.id);download('volleymole-'+d.id+'.log',j.log,'text/plain');break}
case 'job-output':{const j=S.jobs.find(x=>x.id===d.id);const path=j.values.output||j.values.render_output||j.values.run||j.values.directory;if(!path)throw Error('此任务没有输出目录，结果请查看日志');if(/\.(mp4|json)$/i.test(path))await previewFile(path);else await viewRun(path);break}
case 'view-run':await viewRun(d.path);break;
case 'verify-run':S.tool='verify';S.sub='';S.toolValues['verify:']={run:d.path};$('#preview').close();go('tools');break;
case 'review-run':S.tool='review-replays';S.sub='';S.toolValues['review-replays:']={run:d.path};$('#preview').close();go('tools');break;
case 'rerender':{const data=await api('/api/resume',{path:d.path});S.createMode=data.command;S.createValues[data.command]=data.values;$('#preview').close();go('create');break}
case 'import-template':$('#template-import').value='';$('#template-import').click();break;
case 'new-template':renderTemplateEditor({version:1,name:'my-team',description:'我的比赛模板',options:{style:'lively',design_suite:'matchday',quality:'1080p',design_language:'zh',replays:true},audio:{enabled:true,max_cues:2,rms_db:-20,duck_db:-3}});break;
case 'edit-template':renderTemplateEditor(S.data.templates.find(t=>t.name===d.name));break;
case 'export-template':{const doc=templateDocument();download(doc.name+'.json',JSON.stringify(doc,null,2));break}
case 'refresh-resources':S.data.resources=await api('/api/resources');await render();toast('资源状态已更新');break;
case 'resource-job':await submitJob(d.command,d.sub,{},cmd(d.command).title+' · '+labels[d.sub]);break;
case 'model-job':await submitJob('models',d.sub,{names:[d.name]},labels[d.sub]+' · '+d.name);break;
case 'algorithm-editor':await algorithmEditor();break;
case 'audio-editor':audioEditor();break;
case 'add-cue':if(S.cues.length>=20)throw Error('单次计划最多 20 处配音');S.cues.push({id:'cue-'+randomId().slice(0,8),asset:'',at_sec:0,source_start_sec:0,source_end_sec:1,rms_db:-20,duck_db:-3});$('#cues').innerHTML=S.cues.map(cueRow).join('');break;
case 'remove-cue':S.cues.splice(Number(d.index),1);$('#cues').innerHTML=S.cues.map(cueRow).join('');break;
case 'audio-video-preview':if(!S.audioVideo)throw Error('请先选择成片');$('#audio-inline-preview').innerHTML=`<video class="video-preview" controls preload="metadata" src="/media?path=${encodeURIComponent(S.audioVideo)}"></video>`;break;
}}catch(error){toast(error.message)}});
document.addEventListener('submit',async e=>{const form=e.target;if(!['create-form','tool-form','template-form','settings-form','algorithm-form','audio-form'].includes(form.id))return;e.preventDefault();const submit=$('[type="submit"]',form);submit.disabled=true;const errorSelector={'create-form':'#form-error','tool-form':'#form-error','template-form':'#template-error','settings-form':'#settings-error','algorithm-form':'#algorithm-error','audio-form':'#audio-error'}[form.id];if($(errorSelector))$(errorSelector).innerHTML='';try{switch(form.id){
case 'create-form':if(effectiveCreate().design_suite==='side-out'&&!S.data.has_side_out)throw Error('请先恢复工作区内的 Side Out 4K 素材。');if(!S.createValues[S.createMode][S.createMode==='match'?'input_dir':'video'])throw Error('请先上传录像，或从已有源片选择。');await submitJob(S.createMode,'',S.createValues[S.createMode],$('#job-title').value);break;
case 'tool-form':await submitJob(S.tool,S.sub,S.toolValues[S.tool+':'+S.sub]||{});break;
case 'template-form':await api('/api/templates',templateDocument());S.data.templates=await api('/api/templates');await render();toast('模板已保存');break;
case 'settings-form':await api('/api/settings',{base_url:$('#api-base-url').value,model:$('#api-model').value,vision_model:$('#api-vision-model').value,api_key:$('#api-key').value,clear_key:$('#clear-api-key').checked});$('#api-key').value='';await render();toast('API 设置已保存');break;
case 'algorithm-form':{$$('[data-alg]',form).forEach(el=>{const parts=el.dataset.alg.split('.');let d=S.algorithm;for(const k of parts.slice(0,-1))d=d[k];d[parts.at(-1)]=el.type==='number'?Number(el.value):el.value});const d=await api('/api/document',{kind:'algorithm',document:S.algorithm});S.createValues[S.createMode].config=d.path;$('#preview').close();go('create');toast('已保存算法配置并应用到新剪辑');break}
case 'audio-form':{const plan={version:1,max_cues:Math.max(2,S.cues.length),selection_mode:'explicit_editorial_times',cues:S.cues};const d=await api('/api/document',{kind:'audio-plan',video:S.audioVideo,document:plan});S.tool='meme-audio';S.sub='';S.toolValues['meme-audio:']={video:S.audioVideo,plan:d.path,output:'runs/audio/with-memes-'+Date.now()+'.mp4'};$('#preview').close();go('tools');toast('配音计划已保存，可开始混音');break}
}}catch(error){if($(errorSelector))$(errorSelector).innerHTML=errorBox(error.message);else toast(error.message)}finally{submit.disabled=false}});
$('#upload-input').addEventListener('change',e=>uploadFiles([...e.target.files],S.upload||{}));
$('#template-import').addEventListener('change',async e=>{try{const file=e.target.files[0];if(!file)return;if(file.size>65536)throw Error('模板文件不能超过 64 KiB');const doc=JSON.parse(await file.text());renderTemplateEditor(doc);toast('模板已载入，检查后保存')}catch(error){toast(error.message)}});
function setMenu(open){
  $('.sidebar').classList.toggle('open',open);
  $('.menu-shade').classList.toggle('open',open);
  $('#menu-toggle').setAttribute('aria-expanded',String(open));
  $('#menu-toggle').setAttribute('aria-label',open?'收起导航':'展开导航');
  $('#app').inert=open;
  $('footer').inert=open;
  if(!open&&matchMedia('(max-width: 767px)').matches&&$('.sidebar').contains(document.activeElement))$('#menu-toggle').focus();
}
$('#menu-toggle').addEventListener('click',()=>{const open=!$('.sidebar').classList.contains('open');setMenu(open);if(open)($('[data-nav].active:not([hidden])')||$('.brand')).focus()});
$('.menu-shade').addEventListener('click',()=>{setMenu(false);$('#menu-toggle').focus()});
$('.skip-link').addEventListener('click',e=>{e.preventDefault();$('#app').focus()});
document.addEventListener('keydown',e=>{
  if(!$('.sidebar').classList.contains('open'))return;
  if(e.key==='Escape'){e.preventDefault();setMenu(false);$('#menu-toggle').focus()}
  if(e.key==='Tab'){
    const links=[$('.brand'),...$$('[data-nav]:not([hidden])'),$('#menu-toggle')];
    const next=(links.indexOf(document.activeElement)+(e.shiftKey?-1:1)+links.length)%links.length;
    e.preventDefault();links[next].focus();
  }
});
matchMedia('(min-width: 768px)').addEventListener('change',()=>setMenu(false));
$('#preview').addEventListener('close',({currentTarget:dialog})=>{
  // A queued close event can arrive after another film has opened in this dialog.
  if(!dialog.open)$$('video,audio',dialog).forEach(el=>el.pause());
});
document.addEventListener('dragover',e=>{const zone=e.target.closest('#video-drop');if(zone){e.preventDefault();zone.classList.add('dragging')}});
document.addEventListener('dragleave',e=>{const zone=e.target.closest('#video-drop');if(zone)zone.classList.remove('dragging')});
document.addEventListener('drop',e=>{const zone=e.target.closest('#video-drop');if(zone){e.preventDefault();zone.classList.remove('dragging');const files=[...e.dataTransfer.files];if(S.createMode==='run'&&files.length>1){toast('单视频模式请只选择一个录像；多局请选择整场合辑');return}uploadFiles(files,{video:true,mode:S.createMode})}});
window.addEventListener('hashchange',()=>{if(S.data)render()});
async function init(){try{$$('[data-nav]').forEach(a=>$('span',a).innerHTML=icon(({home:'grid',create:'plus',jobs:'clock',library:'folder',venues:'venue',templates:'template',tools:'sliders',resources:'layers',settings:'settings'})[a.dataset.nav]));S.data=await api('/api/bootstrap');$('[data-nav="venues"]').hidden=!(S.data.has_venue||S.data.has_broadcast);$('#workspace-label').textContent='已连接';S.jobs=await api('/api/jobs');$('#queue-count').textContent=S.jobs.filter(active).length||'';await render();const poll=async()=>{try{if(!document.hidden)await refreshJobs()}catch{/* Keep the current UI when the service temporarily disconnects. */}finally{setTimeout(poll,3000)}};setTimeout(poll,3000)}catch(error){$('#app').innerHTML=errorBox('无法连接工作台：'+error.message)+'<p>请确认 volleymole web 已启动，再刷新页面。</p>'}}
init();

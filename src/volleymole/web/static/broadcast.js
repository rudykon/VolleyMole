'use strict';
(() => {
  const byId = id => document.getElementById(id);
  const offline = location.protocol === 'file:' || document.documentElement.hasAttribute('data-local');
  const draft = document.documentElement.hasAttribute('data-draft');
  const base = offline ? './' : '/venue/broadcast/';
  const extras = document.documentElement.dataset.extras;
  const available = file => extras === undefined || extras.split(' ').includes(file);
  const player = byId('player');
  const demos = {
    showreel: ['横屏合辑', 'SHOWREEL', 840, '前八秒是跟球片头。四条转场分别在第 10、14、18、22 秒切换镜头，最后四秒是一镜穿场。'],
    rush: ['一镜穿场', 'RUSH', 120, '沿底线掠过排球，绕过网柱后转身回望。适合每期固定开场。'],
    flight: ['追球过网', 'FLIGHT', 240, '从球皮特写跟到落地回弹。第 166 帧接触木地板，第 181 帧切到升空机位。'],
    spin: ['迎面来球', 'SPIN', 30, '球皮铺满画面时切到反向机位。适合把击球动作接到下一次发球。'],
    tape: ['沿网飞掠', 'TAPE', 30, '镜头从网孔爬升到白带，沿网移动。适合拦网与网前回合。'],
    line: ['贴线冲刺', 'LINE', 30, '沿红色边线贴地冲向网柱。适合接防守、救球或脚步特写。'],
    dive: ['高空俯冲', 'DIVE', 30, '从天花板下方盘旋俯冲至进攻线。适合从全场总览切进局部动作。'],
    top10: ['十佳球', 'TOP 10', 120, '金色的“十”先落定，“佳”和“球”依次跟上。可在同一帧切到“五大囧”或“一镜穿场”比较片名。'],
    fun5: ['五大囧', 'FUN 5', 120, '“五”“大”落下后，金色的“囧”晃一下再回弹。试试用《反手一滑》配这段停顿。']
  };
  const bedFor = name => ['top10','fun5'].includes(name) ? 'rush' : name;
  const scores = new Map([
    ['pulse', ['强攻', '120 BPM', '电子铜管与重拍']],
    ['pocket', ['跳步', '90 BPM', '电钢琴与切分贝斯']],
    ['decider', ['决胜', '150 BPM', '弦乐、圆号和大鼓']],
    ['surge', ['快攻', '180 BPM', '电吉他与架子鼓']],
    ['court', ['场馆声', '无配乐', '触球、脚步、合成风声与场馆回响']]
  ]);
  const comedy = new Map([
    ['pulse', ['踩空半拍', '180 BPM', '木琴、弹拨弦和滑哨']],
    ['pocket', ['反手一滑', '120 BPM', '拍弦贝司、哇音吉他和击弦键盘']],
    ['decider', ['小题大奏', '135 BPM', '三拍子短弓弦乐、短笛和低音铜管']],
    ['surge', ['摇滚急刹', '210 BPM', '切分电吉他、架子鼓和摇把滑音']],
    ['court', scores.get('court')]
  ]);
  const scoreButtons = new Map();
  const keys = [...scores.keys()];
  const songRoot = id => id === 'pulse' ? '' : 'scores/' + id + '/';
  // A comparison contains five consecutive copies of the same four-second shot.
  const auditions = new Map([['audition', 'rush'], ['fun5-audition', 'fun5']]);
  const solo = clip => auditions.get(clip) || clip;
  let comicCut = false;
  const hasComedy = clip => !draft && demos[clip]?.[2] === 30 && available('fun5/landscape/' + clip + '.mp4');
  const funny = clip => solo(clip) === 'fun5' || (comicCut && hasComedy(clip));
  const auditionFor = clip => funny(clip) ? 'fun5-audition' : 'audition';
  const songsFor = clip => funny(clip) ? comedy : scores;
  const audioFor = (clip, id) => clip === 'fun5' && id !== 'court' ? 'fun5' : bedFor(clip);
  const cueFrames = demos.rush[2];
  const cueAt = frame => keys[Math.floor((frame - 1) / cueFrames)];
  const currentScore = () => auditions.has(selected) ? cueAt(current()) : score;
  let selected = '', aspect = 'landscape', count = 840, full = false, score = 'pulse';
  let heldFrame = 1, pending = false, playing = false, activeName = '';
  let activeScores = null;
  const controls = new Map();
  byId('back').hidden = offline;
  byId('quality').hidden = draft;

  function tag(parent, name, text, cls) {
    const x = document.createElement(name);
    if (cls) x.className = cls;
    if (text) x.textContent = text;
    parent.append(x);
    return x;
  }
  function download(parent, text, file) {
    const a = tag(parent, 'a', text);
    // Keep the score, stem and aspect in the file name for same-origin downloads.
    a.href = base + file;
    a.download = 'volleymole-' + file.replaceAll('/','-');
    return a;
  }
  if (offline) {
    const nav = tag(document.querySelector('footer'), 'nav');
    if (available('production-notes.html')) {
      tag(nav, 'a', draft ? '机位与试剪笔记' : '制作与迭代记录').href = './production-notes.html';
    }
    if (!draft && available('project/side-out.blend')) {
      const blender = tag(nav, 'a', '球馆工程');
      blender.href = './project/side-out.blend';
      blender.download = 'side-out.blend';
    }
    if (!draft && available('project/lettering.blend')) {
      const link = tag(nav, 'a', '立体字工程');
      link.href = './project/lettering.blend';
      link.download = 'lettering.blend';
    }
    if (!draft && available('project/series.blend')) {
      const link = tag(nav, 'a', '栏目片名工程');
      link.href = './project/series.blend';
      link.download = 'series.blend';
    }
    if (!draft && available('project/source.zip')) {
      const source = tag(nav, 'a', '制作源文件');
      source.href = './project/source.zip';
      source.download = 'source.zip';
    }
  }
  function sound(text, file) {
    const row = tag(byId('tracks'), 'div', '', 'track');
    tag(row, 'span', text);
    const a = tag(row, 'audio');
    a.controls = true;
    a.preload = 'metadata';
    a.src = base + file;
    a.setAttribute('aria-label', text);
    download(row, '下载', file);
  }
  function hash(fmt, clip, original, tune, useComic = comicCut) {
    const mode = useComic && hasComedy(clip);
    return '#' + fmt + '/' + clip + (original ? '/4k' : '') +
      (tune === 'pulse' && !mode ? '' : '/' + tune) + (mode ? '/fun5' : '');
  }
  function choose(fmt, clip, original = full, tune = score, play = false, mode = comicCut) {
    location.hash = hash(fmt, clip, original, tune, mode);
    update(play);
  }
  byId('regular').onclick = () => choose(aspect, selected, full, score, false, false);
  byId('comic').onclick = () => choose(aspect, selected, full, score, false, true);
  function markScore(id, list = scores) {
    if (id === activeName && list === activeScores) return;
    if (list !== activeScores) {
      byId('mix-title').textContent = list === comedy ? '五大囧专属配乐' : '配乐';
      byId('scores').classList.toggle('comedy', list === comedy);
      for (const [key, button] of scoreButtons) {
        const [label, tempo, detail] = list.get(key);
        button.querySelector('span').textContent = label;
        button.querySelector('small').textContent = tempo;
        button.title = detail;
      }
      activeScores = list;
    }
    activeName = id;
    for (const [key, button] of scoreButtons) button.setAttribute('aria-pressed', String(id === key));
    byId('song').textContent = list.get(id)[2];
  }
  for (const [index, key] of keys.entries()) {
    const b = tag(byId('scores'), 'button', '', 'score');
    b.type = 'button';
    b.dataset.score = key;
    b.setAttribute('aria-keyshortcuts', String(index + 1));
    tag(b, 'span');
    tag(b, 'small');
    b.onclick = () => choose(aspect, solo(selected), full, key);
    scoreButtons.set(key, b);
  }
  byId('audition').onclick = () => {
    if (auditions.has(selected)) choose('portrait', solo(selected), full, currentScore());
    else choose('portrait', auditionFor(selected), full, score, true);
  };
  for (const [key, [label, en, frames]] of Object.entries(demos)) {
    if (key === 'rush') tag(byId('clips'), 'h3', '片头');
    if (key === 'spin') tag(byId('clips'), 'h3', '转场');
    if (key === 'top10') tag(byId('clips'), 'h3', '栏目片头');
    const b = tag(byId('clips'), 'button', '', 'clip');
    b.type = 'button';
    b.onclick = () => {
      choose(aspect, key, full, currentScore());
      if (matchMedia('(max-width: 949px)').matches) {
        player.parentElement.scrollIntoView({block: 'start'});
      }
    };
    const img = tag(b, 'img');
    img.alt = '';
    img.src = base + 'posters/' + (key === 'showreel' ? '' : 'landscape/') + key + '.jpg';
    const title = tag(b, 'span');
    tag(title, 'strong', label);
    tag(title, 'small', en);
    tag(b, 'time', frames / 30 + ' 秒');
    controls.set(key, b);
  }
  function display(frame) {
    if (auditions.has(selected)) markScore(cueAt(frame), songsFor(selected));
    byId('frame').textContent = frame + ' / ' + count;
    byId('scrub').value = frame;
  }
  const current = () => pending ? heldFrame : Math.min(count, Math.floor(player.currentTime * 30 + .001) + 1);
  function seek(to) {
    const at = Math.max(1, Math.min(count, Number(to)));
    player.pause();
    if (pending) {
      heldFrame = at;
      playing = false;
    } else {
      player.currentTime = (at - .5) / 30;
    }
    display(at);
  }
  function update(start = false) {
    let [fmt, key, ...options] = location.hash.slice(1).split('/');
    const tune = options.find(name => scores.has(name)) || 'pulse';
    const listen = auditions.has(key) && !draft && available('examples/' + key + '.mp4');
    if (!listen && !controls.has(key)) key = 'showreel';
    const mode = hasComedy(key) && options.includes('fun5');
    if (listen) fmt = 'portrait';
    if (fmt !== 'portrait') fmt = 'landscape';
    const original = !draft && options.includes('4k');
    if (fmt === aspect && key === selected && full === original && score === tune && comicCut === mode) return;
    comicCut = mode;
    const comparison = 'examples/' + auditionFor(key) + '.mp4';
    const musicCut = mode && tune !== 'court';
    const cutPath = musicCut ? 'fun5/' : '';
    const cuePrefix = musicCut ? 'fun5-' : '';
    byId('cue-style').hidden = !hasComedy(key);
    byId('regular').setAttribute('aria-pressed', String(!mode));
    byId('comic').setAttribute('aria-pressed', String(mode));
    const same = bedFor(selected) === bedFor(key) && (key !== 'showreel' || fmt === aspect);
    const leaving = auditions.has(selected) && bedFor(key) === 'rush';
    const last = current();
    const previous = leaving ? ((last - 1) % cueFrames) + 1 : same && !player.ended ? last : 1;
    playing = start === true || ((same || leaving) && (pending ? playing : !player.paused));
    heldFrame = previous;
    pending = true;
    score = tune;
    const prefix = songRoot(score);
    const list = songsFor(key);
    if (!listen) markScore(score, list);
    byId('audition').hidden = draft || !available(comparison);
    byId('audition').textContent = listen ? '单听当前版本' :
      list === comedy ? '喜剧片头连听 · 20 秒' : '连听五版 · 20 秒';
    byId('audition').setAttribute('aria-pressed', String(listen));
    aspect = fmt;
    selected = key;
    full = original;
    byId('quality').value = full ? '4k' : 'preview';
    const reel = key === 'showreel', vertical = fmt === 'portrait';
    const mobile = reel && vertical;
    const [label,, frames, note] = listen
      ? [list === comedy ? '五大囧 · 五版连听' : '五版连听', 'AUDITION', cueFrames * keys.length,
         '同一条四秒片头，依次播放' + keys.map(id => list.get(id)[0]).join('、') +
         '。按左右键逐帧查看，按 1 至 5 或点选配乐，保留当前动作并单听这一版。']
      : mobile
      ? ['竖屏合辑', 'VERTICAL', 480, '连续 16 秒、480 帧。镜头从夜场起飞，接高空俯冲、贴线、掠网和来球，最后随排球越网落地。']
      : demos[key];
    const short = frames === 30;
    const bed = bedFor(key);
    const soundtrack = audioFor(key, score);
    const file = (reel && !vertical ? '' : fmt + '/') + key;
    const first = controls.get('showreel');
    first.querySelector('img').src = base + 'posters/' + (vertical ? 'portrait/' : '') + 'showreel.jpg';
    first.querySelector('strong').textContent = vertical ? '竖屏合辑' : '横屏合辑';
    first.querySelector('time').textContent = vertical ? '16 秒' : '28 秒';
    const movie = listen ? comparison : prefix + cutPath + file + '.mp4';
    const resolution = draft ? (vertical ? '432 × 768' : '768 × 432') : (vertical ? '2160 × 3840' : '3840 × 2160');
    count = frames;
    byId('scrub').max = count;
    display(previous);
    for (const [id,b] of controls) b.setAttribute('aria-pressed', String(id === key));
    for (const id of ['portrait','landscape']) byId(id).setAttribute('aria-pressed', String(id === fmt));
    byId('current').textContent = label + (mode ? ' · 五大囧' : '');
    const stream = draft ? resolution + '  ·  试剪' : full ? resolution + '  ·  原片' : '720p 预览';
    byId('spec').textContent = stream + '  ·  30 fps  ·  ' + frames / 30 + ' 秒' +
      (listen ? '' : '  ·  ' + list.get(score)[0]);
    byId('note').textContent = note;
    byId('error').hidden = true;
    byId('download').href = base + movie;
    byId('download').download = 'volleymole-' + movie.slice(0, -4).replaceAll('/','-') + (draft ? '-draft.mp4':'-4k.mp4');
    byId('download').textContent = draft ? '下载试剪' : '下载 4K';
    player.parentElement.classList.toggle('vertical', vertical);
    document.querySelectorAll('audio').forEach(audio => audio.pause());
    player.pause();
    const source = base + (listen ? (full ? '' : 'preview/') + comparison :
      prefix + (draft || full ? '' : 'preview/') + cutPath + file + '.mp4');
    player.onloadedmetadata = () => {
      if (!pending || player.currentSrc !== new URL(source, location.href).href) return;
      pending = false;
      if (heldFrame > 1 || leaving || same) player.currentTime = (heldFrame - .5) / 30;
      if (playing) player.play().catch(() => {});
    };
    player.poster = base + 'posters/' + (listen ? 'portrait/' + solo(key) : file) + '.jpg';
    player.src = source;
    player.load();
    const links = byId('links');
    links.replaceChildren();
    byId('tracks').replaceChildren();
    if (listen) {
      const program = solo(key);
      for (const [id, [name]] of list) {
        sound(name, songRoot(id) + 'audio/mix/' + audioFor(program, id) + '.wav');
        const link = tag(links, 'a', name + ' · ' + demos[program][0]);
        link.href = hash('portrait', program, full, id);
      }
      if (available('audio/album.zip')) download(links, '全部 WAV · 134 条', 'audio/album.zip');
      byId('use').textContent = '连听版的曲名仅用于比较，单条成片和母版不带曲名。';
      return;
    }
    if (!offline) {
      const edit = reel ? (vertical ? 'rush' : 'flight') : key;
      const text = reel ? (vertical ? '用四秒《一镜穿场》开场' : '用八秒《追球过网》开场')
        : short ? '用这款排名卡制作成片' : '将片头用于成片';
      const action = tag(links, 'a', text, 'edit-link');
      action.href = '/#tools/broadcast/' + edit + (score === 'pulse' && !mode ? '' : '/' + score) + (mode ? '/fun5' : '');
    }
    if (reel) {
      if (!draft && available(prefix + 'editor-kit.zip')) {
        const label = scores.get(score)[0] + '剪辑包 · ' + (score === 'court' ? '24 条 MP4 和 18 条 WAV' : '40 条 MP4 和 35 条 WAV');
        download(links, label, prefix + 'editor-kit.zip');
      }
      if (!draft && available('audio/album.zip')) download(links, '全部 WAV · 134 条', 'audio/album.zip');
      for (const name of ['rush', 'flight', 'top10', 'fun5']) {
        const link = tag(links, 'a', demos[name][0] + (vertical ? ' · 竖屏' : ' · 横屏'));
        link.href = hash(fmt, name, full, score);
      }
      if (!draft) {
        for (const [label, example] of [['透明转场实剪 · 4 秒', 'spin-in-use'], ['排名卡示例 · 3 秒', 'line-ranked']]) {
          const exampleFile = prefix + 'examples/' + example + '.mp4';
          if (!available(exampleFile)) continue;
          const link = tag(links, 'a', label, 'example');
          link.href = base + exampleFile;
          link.target = '_blank';
          link.rel = 'noopener';
        }
      }
      byId('use').textContent = (draft ? '' : '播放器可以在 720p 和 4K 之间切换。下载始终使用 4K 原片。') +
        '选择单条片头或转场，即可切换横竖画幅并下载相应的剪辑文件。';
      sound('合辑混音', prefix + (mobile ? 'audio/extended/vertical-16s.wav' : 'audio/extended/showreel-28s.wav'));
      if (score !== 'court') sound('纯音乐 · 16 秒', prefix + 'audio/extended/instrumental-16s.wav');
    } else {
      if (short) {
        download(links, '透明转场 · ProRes 4444', 'overlays/' + file + '.mov');
        download(links, '三秒排名卡底片 · MP4', prefix + cutPath + 'cards/' + file + '.mp4');
        const spin = prefix + 'examples/spin-in-use.mp4';
        if (!mode && key === 'spin' && !draft && available(spin)) {
          const link = tag(links, 'a', '看透明转场实剪 · ' + scores.get(score)[0], 'example');
          link.href = base + spin;
          link.target = '_blank';
          link.rel = 'noopener';
        }
        const ranked = prefix + 'examples/line-ranked.mp4';
        if (!mode && !draft && available(ranked)) {
          const link = tag(links, 'a', '看逐字排名卡 · 贴线示例', 'example');
          link.href = base + ranked;
          link.target = '_blank';
          link.rel = 'noopener';
        }
      } else {
        download(links, '透明片名 · ProRes 4444', prefix + 'titles/' + file + '.mov');
      }
      download(links, '无字幕画面 · ProRes 422 HQ', 'masters/' + fmt + '/' + bed + '.mov');
      if (!draft) download(links, '方幅母版 · 3840 × 3840', 'masters/open-gate/' + bed + '.mov');
      byId('use').textContent = short
        ? '透明 MOV 放在上层轨道，让第 15 和 16 帧之间对准下层切点。排名卡在第 13 至 78 帧预留标题区。MOV 只含音效。'
        : 'MP4 可直接接入正片。把透明片名与无字幕画面对齐首帧，' +
          (score === 'court' ? '上轨静音，下轨保留独立动效。如需 MP4 中的场馆回响，请改用场馆声混音。' :
          '上轨带所选配乐，下轨保留独立动效。') +
          '球面保留 MIKASA 原印字。带 VolleyMole 标识的片名也可叠在自己的比赛画面上。';
      if (key === 'fun5' && hasComedy('line')) {
        const link = tag(links, 'a', '听五大囧转场和排名卡', 'example');
        link.href = hash(fmt, 'line', full, score, true);
        if (score !== 'court') byId('use').textContent += '排名卡跟随时沿用《' + list.get(score)[0] + '》的配器。';
      }
      if (mode) {
        byId('use').textContent += musicCut
          ? '五大囧的转场和排名卡各有独立乐句。使用混音 WAV 时请将透明 MOV 静音，以免动效重复。'
          : '场馆声在两个版本里相同。选任一首配乐即可听喜剧版。';
      }
      if (musicCut) sound('转场混音 · 1 秒', prefix + 'audio/extended/fun5-' + key + '-1s.wav');
      else sound(score === 'court' ? '场馆声混音' : '完整混音', prefix + 'audio/mix/' + soundtrack + '.wav');
      if (score !== 'court' && !musicCut) sound('纯音乐', prefix + 'audio/music/' + soundtrack + '.wav');
      sound('独立动效', 'audio/effects/' + bed + '.wav');
      if (short) sound('排名卡混音 · 3 秒', prefix + 'audio/extended/' + cuePrefix + key + '-3s.wav');
    }
  }
  byId('quality').onchange = e => choose(aspect, selected, e.target.value === '4k');
  for (const side of ['portrait','landscape']) {
    byId(side).onclick = () => choose(side, solo(selected), full, currentScore());
  }
  byId('prev').onclick = () => seek(current() - 1);
  byId('next').onclick = () => seek(current() + 1);
  byId('scrub').oninput = e => seek(e.target.value);
  document.addEventListener('keydown', e => {
    if (e.defaultPrevented || e.altKey || e.ctrlKey || e.metaKey || e.shiftKey || e.isComposing ||
        e.target.closest?.('video,audio,input:not([type="range"]),select,textarea,[contenteditable]')) return;
    if (/^[1-5]$/.test(e.key)) {
      e.preventDefault();
      if (!e.repeat) scoreButtons.get(keys[Number(e.key) - 1]).click();
    } else if ((e.key === 'ArrowLeft' || e.key === 'ArrowRight') && e.target !== byId('scrub')) {
      e.preventDefault();
      seek(current() + (e.key === 'ArrowLeft' ? -1 : 1));
    }
  });
  byId('repeat').onclick = () => {
    player.loop = !player.loop;
    byId('repeat').setAttribute('aria-pressed', String(player.loop));
  };
  document.addEventListener('play', e => {
    document.querySelectorAll('audio,video').forEach(m => { if (m !== e.target) m.pause(); });
  }, true);
  player.addEventListener('error', () => { byId('error').hidden = false; });
  player.addEventListener('seeked', () => display(current()));
  player.addEventListener('ended', () => display(count));
  let tickId = 0;
  player.addEventListener('play', function tick() {
    cancelAnimationFrame(tickId);
    if (!player.paused) {
      display(current());
      tickId = requestAnimationFrame(tick);
    }
  });
  window.addEventListener('hashchange', () => update());
  update();
})();

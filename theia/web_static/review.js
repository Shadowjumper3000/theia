// Analysis view: the video with a live overlay (ball, player at each touch, rally status) next to the
// list of every action, grouped by rally with the score before it; click an action to jump to it.
// Needs common.js ($, api, esc, fmt) and index.html's `matches`, `T`, `show`.
const REV_TEAM = {A: '56,189,248', B: '244,114,106'}, ACT = {reception: 'pass', attack: 'spike', 'free-ball': 'free ball'};
let rev = null;

async function revOpen(mid, sid) {
  show('rev');
  const body = $('#revbody');
  body.innerHTML = skel(8, 'Loading analysis');
  const m = matches.find(x => x.id == mid);
  const [rs, ov] = await Promise.all([api(`/matches/${mid}/rallies`), api(`/sets/${sid}/overlay`).catch(() => ({ball: [], touches: [], rallies: [], teams: {}, w: 1920, h: 1080, fps: 30}))]);
  const R = rs.filter(r => r.set == sid && !r.ignore);
  const v = m.videos.find(x => x.id == sid);
  let before = {A: 0, B: 0}, nAct = 0;
  const groups = R.map(r => {
    const g = {r, before: {...before}, acts: r.touch_list.filter(t => !t.removed)};
    before = {A: r.score_A, B: r.score_B};
    const last = g.acts[g.acts.length - 1];
    g.acts.forEach(t => {  // # = ended the rally with the point, = ended it with the loss
      t.grade = t === last && r.winner ? (t.team == r.winner ? '#' : '=') : '';
      nAct++;
    });
    return g;
  });
  rev = {mid, sid, m, groups, ov, fps: ov.fps, ball: new Map(ov.ball.map(b => [b[0], b])), touches: ov.touches, active: -1};
  body.innerHTML = `<div class="rvhead"><button onclick="revClose()">&larr; Matches</button>
    <h1><span class="grad">${esc(T(m, 'A'))} vs ${esc(T(m, 'B'))}</span> <span class="mut">${esc(m.videos.length > 1 && v ? v.label.split(' - ').pop() : m.date || '')}</span></h1></div>
    <div class="rv"><div class="rvvid"><div class="stage"><video id="rvv" controls playsinline src="/api/sets/${sid}/video"></video><canvas id="rvc"></canvas></div>
    <p class="mut rvnote">${ov.touches.some(t => t.box) ? '' : 'Players are not marked: shirt numbers have not been read for this video. '}Click any action to jump to it.</p></div>
    <aside class="rvlist" id="rvl" aria-label="Actions">${groups.length ? groups.map((g, i) => `
      <button class="rvpill" data-g="${i}" onclick="revSeek(${g.r.start_s - 1.5})">SCORE: ${g.before.A}-${g.before.B}</button>
      ${g.acts.map(t => `<button class="rvrow" data-f="${t.frame}" data-t="${t.time_s}" onclick="revSeek(${t.time_s - 0.6})">
        <span class="a">${esc(ACT[t.action] || t.action)}</span><span class="n">${t.number ?? ''}</span><span class="tm">${esc(T(m, t.team) || '')}</span>
        <span class="g ${t.grade == '#' ? 'pt' : t.grade == '=' ? 'er' : ''}">${t.grade}</span></button>`).join('')}`).join('') : '<p class="mut" style="padding:12px">No rallies analysed yet.</p>'}
      <div class="rvfoot">${groups.length} rallies &middot; ${nAct} actions</div></aside></div>`;
  const vid = $('#rvv');
  vid.addEventListener('loadedmetadata', revFit);
  vid.addEventListener('timeupdate', revTick);
  ['play', 'seeked', 'pause'].forEach(e => vid.addEventListener(e, revDraw));
  addEventListener('resize', revFit);
  revFit();
  (function loop() { if (rev && rev.sid == sid && !$('#rev').classList.contains('hidden')) { if (!vid.paused) revDraw(); requestAnimationFrame(loop); } })();
}
function revClose() { show('lib'); }
function revSeek(t) { const v = $('#rvv'); v.currentTime = Math.max(0, t); v.play(); }
function revFit() {  // the list is as tall as the video on wide screens
  const v = $('#rvv'), c = $('#rvc'), l = $('#rvl');
  if (!v) return;
  c.width = v.clientWidth; c.height = v.clientHeight; c.style.width = c.width + 'px'; c.style.height = c.height + 'px';
  if (l) l.style.maxHeight = matchMedia('(min-width:900px)').matches ? Math.max(360, v.clientHeight) + 'px' : '60vh';
  revDraw();
}
function revTick() {
  const v = $('#rvv'), t = v.currentTime, rows = [...document.querySelectorAll('#rvl .rvrow')];
  let k = -1;
  rows.forEach((r, i) => { if (+r.dataset.t <= t + 0.15) k = i; });
  if (k != rev.active) {
    rev.active = k;
    rows.forEach((r, i) => r.classList.toggle('on', i == k));
    const r = rows[k], l = $('#rvl');
    if (r && l) { const y = r.offsetTop - l.offsetTop; if (y < l.scrollTop || y > l.scrollTop + l.clientHeight - 60) l.scrollTo({top: y - 80, behavior: matchMedia('(prefers-reduced-motion:reduce)').matches ? 'auto' : 'smooth'}); }
  }
}
function revDraw() {
  const v = $('#rvv'), c = $('#rvc');
  if (!v || !c || !rev) return;
  const g = c.getContext('2d'), t = v.currentTime, ov = rev.ov, fps = rev.fps;
  g.clearRect(0, 0, c.width, c.height);
  // where the picture sits inside the element (letterboxed when the shapes differ)
  const ar = ov.w / ov.h, W = c.width, H = c.height - (v.controls ? 0 : 0);
  let dw = W, dh = W / ar; if (dh > H) { dh = H; dw = H * ar; }
  const ox = (W - dw) / 2, oy = (H - dh) / 2, s = dw / ov.w, f0 = t * fps;
  const px = x => ox + x * s, py = y => oy + y * s;
  // the same state as the burned-in overlay (render.py: overlay_state / draw_overlay)
  const teams = ov.teams, score = (sc, auto) => `${teams.A} ${sc.A}-${sc.B} ${teams.B}${auto ? '  auto' : ''}`;
  const q = ov.rallies.find(r => t >= r.start_s - 0.5 && t <= r.end_s + 1.2), over = q && t > q.end_s;
  const cw = Math.min(190, Math.max(140, dw * 0.3)), cx = ox + 12, cy = oy + 12;
  g.fillStyle = 'rgba(12,15,30,.78)'; g.beginPath(); g.roundRect(cx, cy, cw, 56, 12); g.fill();
  g.fillStyle = 'rgba(255,255,255,.65)'; g.font = '600 10px Manrope,system-ui,sans-serif'; g.fillText('THEIA ANALYSIS', cx + 12, cy + 17);
  g.fillStyle = q && !over ? '#4cd6a0' : '#7c86a3'; g.beginPath(); g.arc(cx + 17, cy + 34, 4.5, 0, 7); g.fill();
  g.fillStyle = '#fff'; g.font = `800 ${q ? 15 : 12}px Manrope,system-ui,sans-serif`; g.fillText(q ? (over ? 'POINT' : 'RALLY LIVE') : 'BETWEEN RALLIES', cx + 28, cy + 39);
  if (q) {
    const p = Math.min(1, Math.max(0, (t - q.start_s) / Math.max(1, q.end_s - q.start_s)));
    g.fillStyle = 'rgba(255,255,255,.18)'; g.fillRect(cx + 12, cy + 47, cw - 24, 3);
    g.fillStyle = '#4cd6a0'; g.fillRect(cx + 12, cy + 47, (cw - 24) * p, 3);
  }
  // ball: a glowing dot with a short trail that stops at the first frame without a detection
  const now = Math.round(f0), trail = [];
  for (let k = 0; k <= 16 && rev.ball.has(now - k); k++) trail.push(rev.ball.get(now - k));
  for (let k = trail.length - 1; k >= 0; k--) {
    if (k % 2) continue;
    const b = trail[k];
    g.globalAlpha = k ? 0.5 * (1 - k / 18) : 1;
    g.fillStyle = '#ffd43b'; g.shadowColor = '#ffd43b'; g.shadowBlur = k ? 0 : 14;
    g.beginPath(); g.arc(px(b[1]), py(b[2]), k ? 3 : 7, 0, 7); g.fill();
  }
  g.globalAlpha = 1; g.shadowBlur = 0;
  // the latest touch: a ring on the floor under the player (if one is at the ball), number, action, team
  const tc = ov.touches.filter(x => x.f <= now).pop();
  if (tc && now - tc.f <= 1.2 * fps) {
    const col = REV_TEAM[tc.team] || '220,220,220';
    let cxp = ox + dw / 2, top = oy + 110;
    if (tc.box) {
      const [x1, y1, x2, y2] = tc.box, rw = Math.max(18, (x2 - x1) * s * 0.75);
      cxp = px((x1 + x2) / 2); top = py(y1) - 6;
      if (now - tc.f <= 0.5 * fps) {
        g.fillStyle = `rgba(${col},.28)`; g.strokeStyle = `rgba(${col},.95)`; g.lineWidth = 2;
        g.beginPath(); g.ellipse(cxp, py(y2), rw, rw * 0.3, 0, 0, 7); g.fill(); g.stroke();
      }
    }
    const label = [tc.number != null ? '#' + tc.number : '', tc.label].filter(Boolean).join(' ') + (tc.team ? ' | ' + teams[tc.team] : '');
    g.font = '800 12px Manrope,system-ui,sans-serif';
    const w = g.measureText(label).width + 14, lx = cxp - w / 2;
    g.fillStyle = `rgb(${col})`; g.beginPath(); g.roundRect(lx, top - 20, w, 20, 10); g.fill();
    g.fillStyle = '#071018'; g.fillText(label, lx + 7, top - 5.5);
  }
  // bottom-left pill: score and where we are in the rally
  let txt = '';
  if (q) {
    const seq = over ? '' : ov.touches.filter(x => x.f >= (q.start_s - 0.5) * fps && x.f <= now).map(x => x.label).slice(-4).join(' > ');
    txt = `Rally ${q.n}  ·  ${score(over ? q.after : q.before, q.auto)}` + (over ? `  ·  point ${q.winner ? teams[q.winner] : '?'}` : seq ? '  ·  ' + seq : '');
  } else if (ov.rallies.length) {
    const last = ov.rallies.filter(r => r.end_s < t).pop(), r = last || ov.rallies[0];
    txt = score(last ? r.after : r.before, r.auto);
  }
  if (txt && dw > 500) {
    g.font = '600 12px Manrope,system-ui,sans-serif';
    const w = g.measureText(txt).width + 24, bx = ox + 12, by = oy + dh - 92;
    g.fillStyle = 'rgba(12,15,30,.78)'; g.beginPath(); g.roundRect(bx, by, w, 26, 13); g.fill();
    g.fillStyle = '#fff'; g.fillText(txt, bx + 12, by + 17);
  }
}

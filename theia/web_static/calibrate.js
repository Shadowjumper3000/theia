// Court calibration in the browser: pick a frame, tap a point on the court diagram, tap it in the frame.
// Needs common.js ($, api, postj, esc, fmt, fail, toast).
let cal = null;

function calibOpen(sid, label) {
  let d = $('#cal');
  if (!d) {
    d = document.createElement('dialog'); d.id = 'cal'; d.setAttribute('aria-label', 'Court calibration');
    document.body.appendChild(d);
  }
  d.innerHTML = `<div class="row"><h2 style="margin:0;flex:1">Court: ${esc(label)}</h2><button onclick="$('#cal').close()">Close</button></div>
    <p class="mut" style="margin:4px 0">Pick a point on the diagram, then click it in the frame (on a phone: drag to aim, lift to place). End 1 is team A's end; keep it the same for the whole match. The camera may stand anywhere, but must not move.</p>
    <div class="row"><label class="f grow">Frame <input id="cal_t" type="range" min="0" step="1" value="0"></label><span id="cal_tl" class="mut"></span></div>
    <div id="cal_dia"></div><p id="cal_cur" style="margin:4px 0;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;font-weight:700"></p>
    <div style="position:relative"><canvas id="cal_cv" aria-label="Video frame" style="width:100%;display:block;touch-action:none;cursor:crosshair"></canvas>
     <canvas id="cal_zoom" width="160" height="160" hidden style="position:absolute;top:8px;border:2px solid #fff;pointer-events:none"></canvas></div>
    <p id="cal_hint" role="status" style="margin:4px 0;min-height:9em"></p>
    <div class="row"><button onclick="calClear()">Remove this point</button><button onclick="calReset()">Start over</button><span style="flex:1"></span><button class="go" id="cal_save" onclick="calSave()" disabled>Save</button></div>`;
  d.style.cssText = 'margin:8px auto auto;width:min(1100px,calc(100% - 16px));max-height:calc(100% - 16px);background:var(--surf);color:var(--fg);border:1px solid var(--line);border-radius:8px';
  d.showModal();
  calLoad(sid).catch(e => { $('#cal_hint').textContent = String(e.message || e); });
}

async function calLoad(sid) {
  const info = await api(`/calib/${sid}`), s = info.saved;
  cal = {sid, info, pts: {}, cur: 0, fit: s, img: new Image(), seq: 0, down: false};
  (s ? s.points : []).forEach(p => {
    const i = info.keypoints.findIndex(k => k.court[0] == p.court[0] && k.court[1] == p.court[1]);
    if (i >= 0) cal.pts[i] = p.image;
  });
  const t = $('#cal_t'), cv = $('#cal_cv');
  t.max = Math.floor(info.duration); t.value = Math.min(60, t.max);
  t.oninput = () => $('#cal_tl').textContent = fmt(+t.value);
  t.onchange = calFrame;
  cv.width = info.width; cv.height = info.height;
  cv.onpointerdown = e => { cal.down = true; cv.setPointerCapture(e.pointerId); calAim(e); };
  cv.onpointermove = e => { if (cal.down) calAim(e); };
  cv.onpointerup = e => { if (!cal.down) return; cal.down = false; $('#cal_zoom').hidden = true; calPlace(calXY(e)); };
  cv.onpointercancel = () => { cal.down = false; $('#cal_zoom').hidden = true; };
  t.oninput(); calFrame(); calDraw();
}

function calFrame() {
  const img = new Image();
  $('#cal_hint').textContent = 'Loading frame...';
  img.onload = () => { cal.img = img; calDraw(); };
  img.onerror = () => { $('#cal_hint').textContent = 'No frame at that time.'; };
  img.src = `/api/calib/${cal.sid}/frame?t=${$('#cal_t').value}`;
}

function calXY(e) {
  const cv = $('#cal_cv'), r = cv.getBoundingClientRect(), clamp = (v, max) => Math.round(Math.min(max, Math.max(0, v)) * 10) / 10;
  return [clamp((e.clientX - r.left) * cv.width / r.width, cv.width), clamp((e.clientY - r.top) * cv.height / r.height, cv.height)];
}

function calAim(e) {  // 4x magnifier in the corner away from the finger
  const [x, y] = calXY(e), z = $('#cal_zoom'), g = z.getContext('2d'), cv = $('#cal_cv');
  const n = 40 * cv.width / cv.clientWidth / 2;  // half of 40 css px, so it enlarges 4x on any screen
  z.hidden = false; z.style.left = x > cv.width / 2 ? '8px' : ''; z.style.right = x > cv.width / 2 ? '' : '8px';
  g.imageSmoothingEnabled = false; g.fillStyle = '#000'; g.fillRect(0, 0, 160, 160);
  g.drawImage(cal.img, x - n, y - n, 2 * n, 2 * n, 0, 0, 160, 160);
  g.fillStyle = '#f33'; g.fillRect(79.5, 50, 1, 60); g.fillRect(50, 79.5, 60, 1);
}

function calPlace(xy) {
  cal.pts[cal.cur] = xy;
  const n = cal.info.keypoints.length;
  for (let k = 1; k < n; k++) if (!(((cal.cur + k) % n) in cal.pts)) { cal.cur = (cal.cur + k) % n; break; }
  calFit();
}

function calClear() { delete cal.pts[cal.cur]; calFit(); }
function calReset() { cal.pts = {}; cal.cur = 0; calFit(); }
function calPick(i) { cal.cur = i; calDraw(); }
const calBody = save => ({save, points: Object.entries(cal.pts).map(([i, p]) => ({court: cal.info.keypoints[i].court, image: p}))});

const calCount = () => Object.keys(cal.pts).filter(i => cal.info.keypoints[i].court[1] !== null).length;  // full points

async function calFit() {
  const seq = ++cal.seq;
  cal.fit = null; cal.why = '';
  calDraw();
  if (calCount() < 4) return;
  try { const r = await postj(`/calib/${cal.sid}`, calBody(false)); if (seq != cal.seq) return; cal.fit = r; }
  catch (e) { if (seq != cal.seq) return; cal.why = String(e.message || e); }
  calDraw();
}

async function calSave() {
  try { const r = await postj(`/calib/${cal.sid}`, calBody(true)); toast(`Court saved, fit error ${r.error_m.toFixed(2)} m`); $('#cal').close(); }
  catch (e) { fail(e); }
}

function calDraw() {
  const cv = $('#cal_cv'), g = cv.getContext('2d'), k = cv.width / Math.max(1, cv.clientWidth), f = cal.fit;
  g.clearRect(0, 0, cv.width, cv.height);
  if (cal.img.width) g.drawImage(cal.img, 0, 0, cv.width, cv.height);
  g.strokeStyle = '#0ff'; g.lineWidth = 2 * k;
  (f ? f.lines : []).forEach(l => { g.beginPath(); l.forEach(([x, y], i) => i ? g.lineTo(x, y) : g.moveTo(x, y)); g.stroke(); });
  g.font = `bold ${13 * k}px sans-serif`;
  Object.entries(cal.pts).forEach(([i, [x, y]]) => {
    g.strokeStyle = g.fillStyle = +i == cal.cur ? '#ff0' : '#f33';
    g.beginPath(); g.moveTo(x - 8 * k, y); g.lineTo(x + 8 * k, y); g.moveTo(x, y - 8 * k); g.lineTo(x, y + 8 * k); g.stroke();
    g.fillText(+i + 1, x + 6 * k, y - 6 * k);
  });
  // court from above: end 1 left, sideline 1 top; 10 units per metre
  const line = (x1, y1, x2, y2, w = 1) => `<line x1="${x1 * 10}" y1="${y1 * 10}" x2="${x2 * 10}" y2="${y2 * 10}" stroke="currentColor" stroke-width="${w}"/>`;
  const at = p => [p.court[0] * 10, (p.court[1] ?? 4.5) * 10];  // "anywhere on the endline" sits in its middle
  const text = (x, y, s) => `<text x="${x}" y="${y}" fill="currentColor" font-size="9" text-anchor="middle">${s}</text>`;
  $('#cal_dia').innerHTML = `<svg viewBox="-24 -22 228 134" style="width:100%;max-width:520px;display:block;margin:auto" aria-label="Court diagram">
    ${[0, 6, 9, 12, 18].map(x => line(x, 0, x, 9, x == 9 ? 3 : 1)).join('')}${line(0, 0, 18, 0)}${line(0, 9, 18, 9)}
    ${text(90, -12, 'sideline 1')}${text(90, 108, 'sideline 2')}${text(30, 48, 'end 1')}${text(150, 48, 'end 2')}
    ${cal.info.keypoints.map((p, i) => `<g role="button" tabindex="0" aria-label="${esc(p.label)}" aria-pressed="${i == cal.cur}" onclick="calPick(${i})" onkeydown="if(event.key=='Enter')calPick(${i})" style="cursor:pointer">
      <circle cx="${at(p)[0]}" cy="${at(p)[1]}" r="12" fill="transparent"/>
      <circle cx="${at(p)[0]}" cy="${at(p)[1]}" r="${i == cal.cur ? 8 : 6}" fill="${i == cal.cur ? '#eab308' : i in cal.pts ? '#16a34a' : '#334155'}"/>
      <text x="${at(p)[0]}" y="${at(p)[1] + 3}" fill="#fff" font-size="8" text-anchor="middle">${i + 1}</text></g>`).join('')}</svg>`;
  const cur = cal.info.keypoints[cal.cur], n = calCount();
  const bad = f && (f.mirrored ? 'Sideline 1 and 2 are swapped.' : f.error_m > f.max_error_m ? 'Too large: redo the worst click.' : '');
  const state = f ? `Fit error ${f.error_m.toFixed(2)} m. ${bad || (n < 5 ? '4 points always fit: add a 5th to check, 6+ also corrects lens bending.' : 'The cyan lines must sit on the real lines. If the near endline does not, add its middle point.')}`
    : cal.why || (n < 4 ? `${n} placed, need 4 (2 on each sideline).` : '');
  // what changes height after a fit sits below the frame, so the frame never moves under the finger
  $('#cal_cur').textContent = `${cal.cur + 1}. ${cur.label}`;
  $('#cal_hint').innerHTML = `<span class="mut">${esc(cur.hint)}</span><br><span class="${bad || cal.why ? 'bad' : ''}">${esc(state)}</span>`;
  $('#cal_save').disabled = !f || !!bad;
}

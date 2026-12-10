/* Ovid app: reading aids. Rich answers (poems, Latin and English side by side), click-a-Latin-word, the scansion lab,
   the timeline and map card, and the microphone.  Loaded after app.js. */
'use strict';

Object.assign(ICONS, {
  brain: '<path d="M9.500 4A3.500 3.500 0 0 0 6 7.500a3.500 3.500 0 0 0-2 5.800A3.500 3.500 0 0 0 7.500 19 2.500 2.500 0 0 0 12 17.500V6A2.500 2.500 0 0 0 9.500 4z"/><path d="M14.500 4A3.500 3.500 0 0 1 18 7.500a3.500 3.500 0 0 1 2 5.800A3.500 3.500 0 0 1 16.500 19 2.500 2.500 0 0 1 12 17.500"/>',
  chev: '<path d="m6 9 6 6 6-6"/>',
  mic: '<rect x="9" y="3" width="6" height="12" rx="3"/><path d="M5 11a7 7 0 0 0 14 0M12 18v3"/>',
  map: '<path d="M9 4 3 6v14l6-2 6 2 6-2V4l-6 2z"/><path d="M9 4v14M15 6v14"/>',
  cal: '<rect x="3" y="5" width="18" height="16" rx="2.5"/><path d="M3 10h18M8 3v4M16 3v4"/>',
  heart: '<path d="M12 21s-7.5-4.6-9.4-9.3C1.2 8.4 3 5 6.3 5c2 0 3.3 1 4.2 2.4h3C14.4 6 15.700 5 17.700 5 21 5 22.800 8.400 21.400 11.700 19.500 16.400 12 21 12 21z" transform="translate(0 -1)"/>',
  wave: '<path d="M3 12h2l2-6 3 12 3-9 2 5 2-2h4"/>',
  flag: '<path d="M5 21V4M5 4h11l-2 4 2 4H5"/>',
  folderplus: '<path d="M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/><path d="M12 11v5M9.500 13.500h5"/>',
  route: '<circle cx="6" cy="19" r="2"/><circle cx="18" cy="5" r="2"/><path d="M8 19h6a3 3 0 0 0 0-6H10a3 3 0 0 1 0-6h6"/>',
});
const SVGNS = 'http://www.w3.org/2000/svg';
function sv(tag, attrs, ...kids) {
  const el = document.createElementNS(SVGNS, tag);
  for (const [k, v] of Object.entries(attrs || {})) if (v != null && v !== false) el.setAttribute(k, v);
  for (const kid of kids.flat(9)) { if (kid == null || kid === false) continue; el.append(kid.nodeType ? kid : document.createTextNode(String(kid))); }
  return el;
}

// ======================================================================== rich answers
const LATIN_ON = () => S.settings.latin_click !== false;
function inline(text) {                      // **bold**, *italic* / _italic_, `code`
  const frag = document.createDocumentFragment(), re = /(\*\*[^*\n]+\*\*|`[^`\n]+`|\*[^*\s][^*\n]*?\*|(?<![\w])_[^_\n]+_(?![\w]))/g;
  let last = 0, m;
  while ((m = re.exec(text))) {
    if (m.index > last) frag.append(text.slice(last, m.index));
    const t = m[0];
    frag.append(t.startsWith('**') ? h('strong', {}, t.slice(2, -2)) : t.startsWith('`') ? h('code', {}, t.slice(1, -1)) : h('em', {}, t.slice(1, -1)));
    last = m.index + t.length;
  }
  if (last < text.length) frag.append(text.slice(last));
  return frag;
}
function latinWords(text) {                 // a run of Latin: every word is a button for its dictionary entry
  const box = h('span', { class: 'lat' });
  for (const part of text.split(/([A-Za-zÀ-ÿĀ-ſ]+)/)) {
    if (!part) continue;
    if (/^[A-Za-zÀ-ÿĀ-ſ]+$/.test(part)) box.append(h('span', { class: 'lw', role: 'button', tabindex: 0, onclick: e => showLatin(e.currentTarget, part), onkeydown: e => { if (e.key === 'Enter') showLatin(e.currentTarget, part); } }, part));
    else box.append(part);
  }
  return box;
}
function withLatin(text, runs, fn) {        // split `text` around Latin runs the quote checker found
  const frag = document.createDocumentFragment(); let rest = text;
  const spans = [];
  for (const r of runs || []) { const i = text.indexOf(r); if (i >= 0 && !spans.some(s => i < s[1] && i + r.length > s[0])) spans.push([i, i + r.length]); }
  spans.sort((a, b) => a[0] - b[0]); let pos = 0;
  for (const [a, b] of spans) { if (a > pos) frag.append(fn(text.slice(pos, a))); frag.append(latinWords(text.slice(a, b))); pos = b; }
  if (pos < text.length) frag.append(fn(text.slice(pos)));
  return frag;
}
function bilingual(lat, eng, note) {
  const col = (title, body, isLat) => h('div', { class: 'bi-col ' + (isLat ? 'is-lat' : 'is-eng') }, h('div', { class: 'bi-h' }, title),
    ...body.split('\n').filter(l => l.trim()).map(l => h('div', { class: 'bi-l' }, isLat && LATIN_ON() ? latinWords(l) : l)));
  return h('div', { class: 'bilingual' }, col('Latin', lat, true), col('English', eng, false));
}
function richInto(el, text, o = {}) {
  el.replaceChildren(); el.classList.add('rich');
  const runs = (o.checks || []).map(c => c.text).filter(Boolean);
  const blocks = String(text || '').replace(/\r/g, '').split(/\n{2,}/);
  for (const raw of blocks) {
    const block = raw.replace(/^\n+|\n+$/g, ''); if (!block.trim()) continue;
    const lines = block.split('\n');
    const iL = lines.findIndex(l => /^\s*latin\s*:?\s*$/i.test(l)), iE = lines.findIndex(l => /^\s*english\s*:?\s*$/i.test(l));
    if (iL >= 0 && iE > iL) {                                  // "Latin: ... English: ..." -> two columns
      if (iL > 0) el.append(h('p', { class: 'cite-line' }, inline(lines.slice(0, iL).join(' '))));
      el.append(bilingual(lines.slice(iL + 1, iE).join('\n'), lines.slice(iE + 1).join('\n')));
      continue;
    }
    if (lines.every(l => /^\s*>/.test(l))) { el.append(h('blockquote', {}, inline(lines.map(l => l.replace(/^\s*>\s?/, '')).join(' ')))); continue; }
    if (lines.every(l => /^\s*([-*•]|\d+[.)])\s+/.test(l))) {
      const ord = /^\s*\d/.test(lines[0]); el.append(h(ord ? 'ol' : 'ul', {}, lines.map(l => h('li', {}, inline(l.replace(/^\s*([-*•]|\d+[.)])\s+/, ''))))));
      continue;
    }
    let head = null, body = lines;
    if (lines.length >= 3 && /(\blines?\s+\d|\bbook\s+\d|\d+\.\d+)/i.test(lines[0]) && lines[0].length < 70) { head = lines[0]; body = lines.slice(1); }
    const isPoem = body.length >= 2 && body.every(l => l.length <= 92) && body.reduce((n, l) => n + l.length, 0) / body.length < 78;
    if (head) el.append(h('p', { class: 'cite-line' }, inline(head)));
    if (isPoem) { const p = h('div', { class: 'poem' }); body.forEach((l, i) => p.append(h('div', { class: 'pl', style: `--i:${i}` }, withLatin(l, runs, inline)))); el.append(p); }
    else el.append(h('p', {}, withLatin(body.join('\n'), runs, inline)));
  }
}

// ======================================================================== click a Latin word
async function showLatin(anchor, word) {
  const body = h('div', { class: 'lw-pop' }, h('div', { class: 'lw-head' }, h('b', {}, word), h('span', { class: 'spin' })));
  popover(anchor, body);
  const r = await api('latin_word', word); $('.spin', body)?.remove();
  if (!r || r.error) { body.append(h('div', { class: 'lw-none' }, r && r.error || 'Lookup failed')); return; }
  if (r.note && !r.found) body.append(h('div', { class: 'lw-none' }, r.note));
  else if (!r.found) body.append(h('div', { class: 'lw-none' }, 'Not in my dictionary. It may be a name, an unusual form, or a poetic spelling.'));
  if (r.found && r.note) body.append(h('div', { class: 'lw-note' }, r.note));
  for (const e of r.entries || []) body.append(h('div', { class: 'lw-entry' }, h('div', { class: 'lw-l' }, h('b', {}, e.lemma), h('span', { class: 'lw-pos' }, e.pos)), h('div', { class: 'lw-m' }, e.meaning)));
  if (r.found) body.append(h('div', { class: 'lw-foot' }, 'Whitaker’s Words. A best guess: forms can fit several words.'));
}

// ======================================================================== scansion lab
const SC = { text: '', meter: 'auto', timer: null, start_odd: true };
function openScanLab(text = '', opt = {}) {
  SC.text = text || SC.text; SC.meter = opt.meter || SC.meter; SC.start_odd = opt.startOdd !== false;
  const out = h('div', { class: 'scan-out' });
  const ta = h('textarea', { class: 'inp scan-in', rows: 4, placeholder: 'Paste or type a line of Latin verse, e.g.\nIn nova fert animus mutatas dicere formas', spellcheck: 'false' }); ta.value = SC.text;
  const run = async () => {
    SC.text = ta.value; const t = ta.value.trim(); if (!t) { out.replaceChildren(h('div', { class: 'empty-state' }, 'Type a line above. I’ll mark the long (–) and short (∪) syllables, the feet, and the caesura.')); return; }
    const rs = await api('scan', t, SC.meter, SC.start_odd);
    out.replaceChildren(); if (!Array.isArray(rs)) { out.append(h('div', { class: 'notice' }, (rs && rs.error) || 'Could not scan that.')); return; }
    rs.forEach((r, i) => out.append(scanLine(r, i)));
    out.append(h('div', { class: 'scan-legend' }, h('span', {}, h('i', { class: 'lg L forced' }, '–'), ' long, fixed by spelling'), h('span', {}, h('i', { class: 'lg L' }, '–'), ' long, by the metre'),
      h('span', {}, h('i', { class: 'lg S' }, '∪'), ' short'), h('span', {}, h('i', { class: 'lg' }, '×'), ' last syllable (either)'), h('span', {}, h('i', { class: 'lg' }, '|'), ' foot'), h('span', {}, h('i', { class: 'lg' }, '‖'), ' caesura'),
      h('span', {}, h('s', {}, 'ab'), ' elided')));
  };
  ta.addEventListener('input', () => { clearTimeout(SC.timer); SC.timer = setTimeout(run, 260); });
  const close = () => $('#modal-root').replaceChildren();
  const sg = seg([['auto', 'Auto'], ['hexameter', 'Hexameter'], ['elegiac', 'Elegiac couplets'], ['pentameter', 'Pentameter']], SC.meter, v => { SC.meter = v; run(); });
  $('#modal-root').replaceChildren(h('div', { class: 'scrim', onmousedown: e => { if (e.target.classList.contains('scrim')) close(); } }, h('div', { class: 'modal wide scan-modal' },
    h('div', { class: 'modal-head' }, h('h2', {}, icon('wave'), ' Scansion lab'), h('button', { class: 'icon-btn', onclick: close }, icon('x'))),
    h('div', { class: 'modal-body scan-body' }, h('p', { class: 'sub' }, 'Latin vowel length is mostly not written down. I mark what spelling makes certain (bold), then choose the metre pattern that fits. For elegiac couplets, line 1 is a hexameter and line 2 a pentameter.'),
      ta, sg, out))));
  run(); setTimeout(() => ta.focus(), 40);
}
function scanLine(r, idx) {
  const box = h('div', { class: 'scan-line', style: `--i:${idx}` });
  const name = r.meter ? r.meter[0].toUpperCase() + r.meter.slice(1) : 'No fit';
  box.append(h('div', { class: 'scan-meta' }, h('b', {}, name), r.pattern ? h('span', { class: 'pat' }, r.pattern) : null, r.ok ? (r.sure ? h('span', { class: 'badge accent' }, 'confident') : h('span', { class: 'badge' }, 'best fit')) : h('span', { class: 'badge bad' }, 'check this line')));
  const row = h('div', { class: 'scan-row' }); const starts = new Set((r.feet || []).slice(1).map(f => f[0]));
  (r.syllables || []).forEach((s, i) => {
    if (starts.has(i)) row.append(h('span', { class: 'foot-sep' }, '|'));
    const q = s.elided ? 'E' : s.q;
    row.append(h('span', { class: 'syl q' + q + (s.forced ? ' forced' : ''), style: `--k:${i}`, title: s.elided ? 'elided: not pronounced' : s.q === 'L' ? (s.forced ? 'long: fixed by the spelling' : 'long: required by the metre') : s.q === 'S' ? 'short' : 'last syllable: either' },
      h('span', { class: 'mk' }, s.elided ? '' : s.q === 'L' ? '–' : s.q === 'S' ? '∪' : s.q === 'x' ? '×' : '?'), h('span', { class: 'tx' }, s.t)));
    if (r.caesura === i) row.append(h('span', { class: 'caes', title: 'caesura: a pause in the middle of a foot' }, '‖'));
    if (s.word_end && i < r.syllables.length - 1) row.append(h('span', { class: 'gap' }));
  });
  box.append(row);
  if (r.note) box.append(h('div', { class: 'scan-note' }, r.note));
  return box;
}

// ======================================================================== timeline and map
const atlasCache = new Map();
function getAtlas(text) { if (!atlasCache.has(text)) atlasCache.set(text, api('atlas', text)); return atlasCache.get(text); }
async function fillAtlas(slot, text) {
  if (S.settings.atlas === false || !text || text.length < 8) return;
  const a = await getAtlas(text); if (!a || !a.has || !slot.isConnected) return;
  slot.replaceChildren(atlasCard(a)); slot.classList.add('on');
}
function atlasCard(a) {
  const nD = a.dates.length, nP = a.places.length;
  const card = h('div', { class: 'atlas open' });
  const head = h('button', { class: 'atlas-head', onclick: () => { card.classList.toggle('open'); } }, icon('map'), h('b', {}, 'Timeline and map'),
    h('span', { class: 'atlas-sum' }, [nD ? `${nD} date${nD > 1 ? 's' : ''}` : '', nP ? `${nP} place${nP > 1 ? 's' : ''}` : ''].filter(Boolean).join(' · ')), h('span', { class: 'chev' }, icon('chevron')));
  const mentioned = h('div', { class: 'atlas-ment' });
  for (const d of a.dates) mentioned.append(h('div', { class: 'am date', onmouseenter: () => lit(d.event ? 'e:' + d.event : 'e:y' + d.year, true), onmouseleave: () => lit(null) }, icon('cal'), h('div', {}, h('b', {}, d.label), h('span', {}, d.caption))));
  for (const p of a.places) mentioned.append(h('div', { class: 'am place', onmouseenter: () => lit('p:' + p.id, true), onmouseleave: () => lit(null) }, icon('flag'), h('div', {}, h('b', {}, p.name), h('span', {}, p.caption))));
  // ---- map
  const focus = a.places.length ? a.places : [];
  const W = a.map.w, H = a.map.h; let vb = [0, 0, W, H];
  if (focus.length) {
    const xs = focus.map(p => p.x), ys = focus.map(p => p.y); const pad = 120;
    let x0 = Math.min(...xs) - pad, x1 = Math.max(...xs) + pad, y0 = Math.min(...ys) - pad * .8, y1 = Math.max(...ys) + pad * .8;
    let w = Math.max(x1 - x0, 300), hh = w * H / W; if (y1 - y0 > hh) { hh = y1 - y0; w = hh * W / H; }
    const cx = (x0 + x1) / 2, cy = (y0 + y1) / 2; x0 = clamp(cx - w / 2, 0, W - w); y0 = clamp(cy - hh / 2, 0, H - hh); vb = [x0, y0, Math.min(w, W), Math.min(hh, H)];
  }
  const svg = sv('svg', { class: 'atlas-map', viewBox: vb.join(' '), role: 'img', 'aria-label': 'Map of the Mediterranean with the places mentioned' },
    sv('rect', { x: 0, y: 0, width: W, height: H, class: 'sea' }), ...a.map.land.map(d => sv('path', { d, class: 'land' })));
  const byId = Object.fromEntries(a.all_places.map(p => [p.id, p]));
  if (a.places.some(p => p.id === 'tomis') || a.events.some(e => e.mentioned && e.id === 'exile')) {
    const route = ['rome', 'brundisium', 'corinth', 'samothrace', 'tomis'].map(i => byId[i]).filter(Boolean);
    svg.append(sv('polyline', { class: 'route', points: route.map(p => `${p.x},${p.y}`).join(' ') }));
  }
  const tip = h('div', { class: 'atlas-tip' });
  const mapWrap = h('div', { class: 'atlas-mapwrap' }, svg, tip);
  const scale = vb[2] / 880;
  for (const p of a.all_places) {
    const on = p.mentioned, g = sv('g', { class: 'pin' + (on ? ' on' : ''), 'data-k': 'p:' + p.id, tabindex: 0 },
      sv('circle', { class: 'halo', cx: p.x, cy: p.y, r: 11 * scale }), sv('circle', { class: 'dot', cx: p.x, cy: p.y, r: (on ? 5.5 : 3.4) * scale }),
      (on || vb[2] < 500) ? sv('text', { class: 'lbl', x: p.x + 9 * scale, y: p.y + 4 * scale, 'font-size': 12.5 * scale }, p.name) : null);
    const show = () => { tip.innerHTML = ''; tip.append(h('b', {}, p.name), h('span', {}, p.caption)); tip.classList.add('on'); const r = svg.getBoundingClientRect(), k = r.width / vb[2];
      tip.style.left = clamp((p.x - vb[0]) * k, 70, r.width - 70) + 'px'; tip.style.top = ((p.y - vb[1]) * k - 14) + 'px'; };
    g.addEventListener('mouseenter', () => { show(); lit('p:' + p.id); }); g.addEventListener('mouseleave', () => { tip.classList.remove('on'); lit(null); }); g.addEventListener('focus', show); g.addEventListener('blur', () => tip.classList.remove('on'));
    svg.append(g);
  }
  const whole = h('button', { class: 'btn tiny', onclick: () => { const full = vb.join(' ') === `0 0 ${W} ${H}`; svg.setAttribute('viewBox', full ? vb0 : `0 0 ${W} ${H}`); whole.textContent = full ? 'Show whole map' : 'Zoom to places'; } }, 'Show whole map');
  const vb0 = vb.join(' '); mapWrap.append(whole); if (!focus.length) whole.remove();
  // ---- timeline
  const tl = h('div', { class: 'atlas-tl' });
  for (const e of a.events) {
    const it = h('div', { class: 'tl-item ' + e.kind + (e.mentioned ? ' on' : ''), 'data-k': 'e:' + e.id, onmouseenter: () => lit('e:' + e.id, true, e.place), onmouseleave: () => lit(null), onclick: () => it.classList.toggle('open') },
      h('span', { class: 'tl-dot' }), h('div', { class: 'tl-body' }, h('div', { class: 'tl-top' }, h('span', { class: 'tl-year' }, e.label), h('b', {}, e.title), e.mentioned ? h('span', { class: 'badge accent' }, 'in this answer') : null), h('div', { class: 'tl-cap' }, e.caption)));
    tl.append(it);
  }
  function lit(key, on, place) {
    $$('.lit', card).forEach(x => x.classList.remove('lit'));
    if (!key) return;
    $$(`[data-k="${key}"]`, card).forEach(x => x.classList.add('lit'));
    if (place) $$(`[data-k="p:${place}"]`, card).forEach(x => x.classList.add('lit'));
    if (key.startsWith('e:')) { const ev = a.events.find(e => 'e:' + e.id === key); if (ev && ev.place) $$(`[data-k="p:${ev.place}"]`, card).forEach(x => x.classList.add('lit')); }
  }
  card.append(head, h('div', { class: 'atlas-body' }, mentioned.children.length ? h('div', { class: 'atlas-sec' }, h('div', { class: 'atlas-h' }, 'Mentioned in this answer'), mentioned) : null,
    h('div', { class: 'atlas-grid' }, h('div', { class: 'atlas-col' }, h('div', { class: 'atlas-h' }, icon('map'), 'Ovid’s world'), mapWrap),
      h('div', { class: 'atlas-col' }, h('div', { class: 'atlas-h' }, icon('cal'), 'His life and times', h('span', { class: 'tl-legend' }, h('i', { class: 'k life' }), 'life', h('i', { class: 'k work' }), 'works', h('i', { class: 'k world' }), 'world')), tl))));
  setTimeout(() => { const first = $('.tl-item.on', tl); if (first) tl.scrollTop = Math.max(0, first.offsetTop - 60); }, 60);
  return card;
}

// ======================================================================== microphone
const SRC = window.SpeechRecognition || window.webkitSpeechRecognition;
const MIC = { state: 'idle', rec: null, stream: null, chunks: [], base: '', tries: 0, timer: null };
function micPaint() {
  const b = $('#btn-mic'); if (!b) return; b.classList.toggle('live', MIC.state === 'listening'); b.classList.toggle('busy', MIC.state === 'busy');
  b.title = MIC.state === 'listening' ? 'Stop listening' : MIC.state === 'busy' ? 'Transcribing…' : 'Dictate a message';
  $('#composer').classList.toggle('listening', MIC.state === 'listening');
  $('#input').placeholder = MIC.state === 'listening' ? 'Listening… speak now' : MIC.state === 'busy' ? 'Transcribing…' : (S.imageMode ? 'Describe an image…' : 'Ask Ovid anything…');
}
function micFill(text, append = true) { const i = $('#input'); i.value = (MIC.base ? MIC.base + ' ' : '') + text; autoGrow(); i.focus(); }
async function toggleMic() {
  if (MIC.state === 'listening') { stopMic(); return; }
  if (MIC.state === 'busy' || S.busy) return;
  MIC.base = $('#input').value.trim();
  if (SRC && MIC.tries < 1) return startBrowserSR();
  return startRecorder();
}
function startBrowserSR() {
  const r = new SRC(); MIC.rec = r; r.lang = navigator.language || 'en-US'; r.interimResults = true; r.continuous = false; let got = false;
  r.onresult = e => { got = true; micFill([...e.results].map(x => x[0].transcript).join(' ').trim()); };
  r.onerror = e => { if (e.error === 'not-allowed' || e.error === 'service-not-allowed') { toast('The microphone is blocked. Allow it in your system settings.', 'bad'); MIC.state = 'idle'; micPaint(); }
    else if (e.error === 'network' || e.error === 'audio-capture' || e.error === 'language-not-supported') { MIC.tries++; MIC.state = 'idle'; r.onend = null; startRecorder(); }
    else if (e.error !== 'no-speech' && e.error !== 'aborted') toast('Speech error: ' + e.error, 'bad'); };
  r.onend = () => { if (MIC.state === 'listening') { MIC.state = 'idle'; micPaint(); if (!got) toast('I did not hear anything.'); } };
  try { r.start(); MIC.state = 'listening'; micPaint(); } catch (e) { MIC.tries++; startRecorder(); }
}
async function startRecorder() {
  if (!navigator.mediaDevices || !window.MediaRecorder) { toast('This window has no microphone access. Try: python -m ovid ui --browser', 'bad'); return; }
  try {
    MIC.stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    const mime = ['audio/webm;codecs=opus', 'audio/webm', 'audio/mp4', 'audio/ogg'].find(m => MediaRecorder.isTypeSupported(m)) || '';
    const rec = new MediaRecorder(MIC.stream, mime ? { mimeType: mime } : {}); MIC.rec = rec; MIC.chunks = [];
    rec.ondataavailable = e => { if (e.data.size) MIC.chunks.push(e.data); };
    rec.onstop = async () => {
      MIC.stream.getTracks().forEach(t => t.stop()); clearTimeout(MIC.timer);
      const blob = new Blob(MIC.chunks, { type: rec.mimeType || 'audio/webm' }); MIC.state = 'busy'; micPaint();
      const b64 = await new Promise(res => { const fr = new FileReader(); fr.onload = () => res(String(fr.result).split(',')[1]); fr.readAsDataURL(blob); });
      const r = await api('transcribe', b64, blob.type); MIC.state = 'idle'; micPaint();
      if (r.error) toast(r.error, 'bad'); else micFill(r.text);
    };
    rec.start(); MIC.state = 'listening'; micPaint(); MIC.timer = setTimeout(stopMic, 60000);
  } catch (e) { MIC.state = 'idle'; micPaint(); toast(e && e.name === 'NotAllowedError' ? 'The microphone is blocked. Allow it in your system settings.' : 'Could not open the microphone.', 'bad'); }
}
function stopMic() {
  try { if (MIC.rec && MIC.rec.state && MIC.rec.state !== 'inactive') MIC.rec.stop(); else if (MIC.rec && MIC.rec.stop) MIC.rec.stop(); } catch (e) { /* ignore */ }
  if (MIC.state === 'listening' && !(MIC.rec && MIC.rec.mimeType !== undefined)) { MIC.state = 'idle'; micPaint(); }
}
function addMicButton() {
  if ($('#btn-mic')) return;
  const b = h('button', { class: 'mic', id: 'btn-mic', title: 'Dictate a message', onclick: toggleMic, 'aria-label': 'Dictate a message' }, icon('mic'));
  $('#btn-send').before(b);
}

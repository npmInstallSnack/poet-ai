/* Ovid app: reading aids. Rich answers (poems, Latin and English side by side), click-a-Latin-word, the scansion lab,
   the timeline and map card, and the microphone.  Loaded after app.js. */
'use strict';

Object.assign(ICONS, {
  target: '<circle cx="12" cy="12" r="7"/><circle cx="12" cy="12" r="2"/><path d="M12 2v3M12 19v3M2 12h3M19 12h3"/>',
  globe: '<circle cx="12" cy="12" r="9"/><path d="M3 12h18M12 3c3 3 3 15 0 18M12 3c-3 3-3 15 0 18"/>',
  quote: '<path d="M7 7h4v5c0 3-1.500 4.500-4 5M15 7h4v5c0 3-1.500 4.500-4 5"/>',
  close: '<path d="M6 6l12 12M18 6 6 18"/>',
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
  const frag = document.createDocumentFragment(), re = /(\[[^\]\n]+\]\(https?:\/\/[^\s)]+\)|\*\*[^*\n]+\*\*|`[^`\n]+`|\*[^*\s][^*\n]*?\*|(?<![\w])_[^_\n]+_(?![\w]))/g;
  let last = 0, m;
  while ((m = re.exec(text))) {
    if (m.index > last) frag.append(text.slice(last, m.index));
    const t = m[0];
    const lk = /^\[([^\]]+)\]\((https?:\/\/[^)]+)\)$/.exec(t);
    if (lk) frag.append(h('a', { href: lk[2], target: '_blank', rel: 'noopener noreferrer' }, lk[1])); else frag.append(t.startsWith('**') ? h('strong', {}, t.slice(2, -2)) : t.startsWith('`') ? h('code', {}, t.slice(1, -1)) : h('em', {}, t.slice(1, -1)));
    last = m.index + t.length;
  }
  if (last < text.length) frag.append(text.slice(last));
  return frag;
}
function latinWords(text) {                 // a run of Latin: every word is a button for its dictionary entry
  const box = h('span', { class: 'lat' });
  for (const part of text.split(/([A-Za-zÀ-ÿĀ-ſ]+)/)) {
    if (!part) continue;
    if (/^[A-Za-zÀ-ÿĀ-ſ]+$/.test(part)) box.append(h('span', { class: 'lw', role: 'button', tabindex: 0, onclick: e => { if (String(window.getSelection()).trim()) return; showLatin(e.currentTarget, part); }, onkeydown: e => { if (e.key === 'Enter') showLatin(e.currentTarget, part); } }, part));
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
function codeBlock(lang, code) {
  const pre = h('pre', {}, h('code', { class: lang ? 'lang-' + lang : '' }, code));
  const btn = h('button', { class: 'code-copy', title: 'Copy the code', 'aria-label': 'Copy the code', onclick: async () => { await copyText(code); btn.textContent = 'Copied'; setTimeout(() => { btn.textContent = 'Copy'; }, 1200); } }, 'Copy');
  return h('div', { class: 'codeblock' }, h('div', { class: 'code-top' }, h('span', { class: 'code-lang' }, lang || 'code'), btn), pre);
}
function tableFrom(lines) {                                      // | a | b |  /  |---|---|  /  rows
  const cells = l => l.trim().replace(/^\||\|$/g, '').split('|').map(c => c.trim());
  const head = cells(lines[0]), rows = lines.slice(2).map(cells);
  return h('div', { class: 'tbl-wrap' }, h('table', {}, h('thead', {}, h('tr', {}, head.map(c => h('th', {}, inline(c))))), h('tbody', {}, rows.map(r => h('tr', {}, head.map((_, i) => h('td', {}, inline(r[i] || ''))))))));
}
function richInto(el, text, o = {}) {
  el.replaceChildren(); el.classList.add('rich');
  const runs = (o.checks || []).map(c => c.text).filter(Boolean);
  // fenced code blocks first (they may hold blank lines); an unclosed fence runs to the end
  const src = String(text || '').replace(/\r/g, ''), fence = /(^|\n)```[ \t]*([\w+#.-]*)[ \t]*\n([\s\S]*?)(?:\n```[ \t]*(?=\n|$)|$)/g;
  let last = 0, m;
  while ((m = fence.exec(src))) {
    richText(el, src.slice(last, m.index + (m[1] ? 0 : 0)), runs);
    el.append(codeBlock(m[2], m[3].replace(/\n$/, '')));
    last = m.index + m[0].length;
  }
  richText(el, src.slice(last), runs);
}
function richText(el, text, runs) {
  const blocks = String(text || '').split(/\n{2,}/);
  for (const raw of blocks) {
    const block = raw.replace(/^\n+|\n+$/g, ''); if (!block.trim()) continue;
    let lines = block.split('\n');
    while (lines.length && /^#{1,6}\s+\S/.test(lines[0])) {      // # Heading
      const hm = /^(#{1,6})\s+(.*?)\s*#*\s*$/.exec(lines[0]); el.append(h('h' + Math.min(6, hm[1].length + 2), { class: 'md-h' }, inline(hm[2]))); lines = lines.slice(1);
    }
    if (!lines.length) continue;
    if (lines.length === 1 && /^\s*([-*_])(\s*\1){2,}\s*$/.test(lines[0])) { el.append(h('hr', {})); continue; }
    if (lines.length >= 3 && lines.every(l => l.includes('|')) && /^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$/.test(lines[1])) { el.append(tableFrom(lines)); continue; }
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
function getAtlas(text, q = '') { const k = q + '\u0001' + text; if (!atlasCache.has(k)) atlasCache.set(k, api('atlas', text, q)); return atlasCache.get(k); }
async function fillAtlas(slot, text, q = '') {
  if (S.settings.atlas === false || !text || text.length < 8) return;
  const a = await getAtlas(text, q); if (!a || !a.has || !slot.isConnected) return;
  slot.replaceChildren(atlasCard(a)); slot.classList.add('on');
}
let ATLAS_N = 0;
const KIND_NAME = { life: 'Life', work: 'Works', world: 'World', mentioned: 'Date', place: 'Place' };
function smoothPath(pts) {                           // a gentle curve through the route's stops (Catmull-Rom as cubic Beziers)
  if (pts.length < 2) return '';
  let d = `M${pts[0].x},${pts[0].y}`;
  for (let i = 0; i < pts.length - 1; i++) {
    const p0 = pts[i - 1] || pts[i], p1 = pts[i], p2 = pts[i + 1], p3 = pts[i + 2] || p2;
    d += `C${p1.x + (p2.x - p0.x) / 6},${p1.y + (p2.y - p0.y) / 6} ${p2.x - (p3.x - p1.x) / 6},${p2.y - (p3.y - p1.y) / 6} ${p2.x},${p2.y}`;
  }
  return d;
}
function tlPositions(evs) {                          // chronological and roughly to scale, but never closer than a fingertip
  const n = evs.length; if (n < 2) return evs.map(() => 0.5);
  const y0 = evs[0].year, y1 = evs[n - 1].year, span = Math.max(y1 - y0, 1);
  const gap = Math.min(0.045, 0.94 / (n - 1)); const pos = evs.map(e => (e.year - y0) / span);
  for (let i = 1; i < n; i++) pos[i] = Math.max(pos[i], pos[i - 1] + gap);
  const lo = pos[0], hi = pos[n - 1]; return pos.map(p => 0.03 + 0.94 * (p - lo) / Math.max(hi - lo, 1e-6));
}
function atlasCard(a) {
  const uid = ++ATLAS_N, W = a.map.w, H = a.map.h, evs = a.events, byP = Object.fromEntries(a.all_places.map(p => [p.id, p]));
  const card = h('div', { class: 'atlas' });                // a dropdown: closed until you open it
  const nD = a.dates.length, nP = a.places.length;
  const head = h('button', { class: 'atlas-head', onclick: () => card.classList.toggle('open') }, icon('map'), h('b', {}, 'Timeline and map'),
    h('span', { class: 'atlas-sum' }, [nD ? `${nD} date${nD > 1 ? 's' : ''}` : '', nP ? `${nP} place${nP > 1 ? 's' : ''}` : ''].filter(Boolean).join(' · ')), h('span', { class: 'chev' }, icon('chevron')));

  // ---------------------------------------------------------------- the map
  const defs = sv('defs', {},
    sv('linearGradient', { id: `sea${uid}`, x1: 0, y1: 0, x2: 0, y2: 1 }, sv('stop', { offset: '0%', class: 'sea-a' }), sv('stop', { offset: '100%', class: 'sea-b' })),
    sv('pattern', { id: `tex${uid}`, width: 6, height: 6, patternUnits: 'userSpaceOnUse', patternTransform: 'rotate(35)' }, sv('rect', { width: 6, height: 6, class: 'tex-bg' }), sv('line', { x1: 0, y1: 0, x2: 0, y2: 6, class: 'tex-ln' })),
    sv('filter', { id: `sh${uid}`, x: '-5%', y: '-5%', width: '110%', height: '115%' }, sv('feDropShadow', { dx: 0, dy: 2.2, stdDeviation: 3, 'flood-opacity': 0.22 })),
    sv('marker', { id: `ar${uid}`, viewBox: '0 0 10 10', refX: 6.5, refY: 5, markerWidth: 5, markerHeight: 5, orient: 'auto-start-reverse' }, sv('path', { d: 'M1,1 L9,5 L1,9 z', class: 'arrow' })));
  const scaled = [];                                // things drawn at screen size: {el, x, y, rot}
  const place = (el, x, y, rot = 0) => { scaled.push({ el, x, y, rot }); return el; };
  const svg = sv('svg', { class: 'at-svg', viewBox: `0 0 ${W} ${H}`, preserveAspectRatio: 'xMidYMid meet', role: 'img', 'aria-label': 'Map of the Mediterranean with the places mentioned' }, defs,
    sv('rect', { x: -400, y: -400, width: W + 800, height: H + 800, fill: `url(#sea${uid})` }),
    sv('g', { class: 'grid' }, ...a.map.grid.map(g => sv('path', { d: g.d, class: 'gl' }))),
    sv('g', { class: 'shore' }, ...a.map.land.map(d => sv('path', { d }))),
    sv('g', { class: 'landg', filter: `url(#sh${uid})` }, ...a.map.land.map(d => sv('path', { d, class: 'land' })), ...a.map.land.map(d => sv('path', { d, fill: `url(#tex${uid})`, class: 'landtex' }))),
    sv('g', { class: 'rivers' }, ...a.map.rivers.map(d => sv('path', { d, class: 'river' }))));
  const ridgeG = sv('g', { class: 'ridges' }); for (const [x, y] of a.map.ridges) ridgeG.append(place(sv('path', { d: 'M-5,3.5 L0,-4.5 L5,3.5 M-1.6,-0.6 L1.8,3.5', class: 'ridge' }), x, y)); svg.append(ridgeG);
  const lblG = sv('g', { class: 'regions' }); for (const l of a.map.labels) lblG.append(place(sv('text', { class: 'rl ' + l.kind, 'font-size': l.size, 'text-anchor': 'middle' }, l.text), l.x, l.y, l.rot)); svg.append(lblG);
  const routeStops = ['rome', 'brundisium', 'corinth', 'samothrace', 'tomis'].map(i => byP[i]).filter(Boolean);
  const route = sv('path', { class: 'route', d: smoothPath(routeStops), 'marker-end': `url(#ar${uid})` }); svg.append(route);
  const pins = {};
  for (const p of [...a.all_places].sort((x, y) => x.mentioned - y.mentioned)) {         // the places the answer talks about are drawn on top
    const g = sv('g', { class: 'pin' + (p.mentioned ? ' on' : ''), tabindex: 0, role: 'button', 'aria-label': p.name },
      sv('circle', { class: 'halo', r: 15 }), sv('circle', { class: 'hit', r: p.mentioned ? 11 : 8 }), sv('circle', { class: 'dot', r: p.mentioned ? 6.5 : 4.2 }), sv('text', { class: 'lbl', x: 10, y: 4.2 }, p.name));
    g.addEventListener('click', () => select({ t: 'p', id: p.id })); g.addEventListener('keydown', e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); select({ t: 'p', id: p.id }); } });
    const crowd = a.all_places.some(o => o !== p && o.mentioned && p.mentioned && o.x > p.x && o.x - p.x < 70 && Math.abs(o.y - p.y) < 16);
    if (crowd) { const t = g.querySelector('.lbl'); t.setAttribute('x', -10); t.setAttribute('text-anchor', 'end'); }
    pins[p.id] = g; svg.append(place(g, p.x, p.y));
  }
  const tip = h('div', { class: 'atlas-tip' });
  const mapBox = h('div', { class: 'at-map' }, svg, tip,
    h('div', { class: 'at-zoom' }, h('button', { title: 'Zoom in', 'aria-label': 'Zoom in', onclick: () => zoomBy(0.62) }, '+'), h('button', { title: 'Zoom out', 'aria-label': 'Zoom out', onclick: () => zoomBy(1.6) }, '−'),
      h('button', { title: 'Fit the places in this answer', 'aria-label': 'Fit the places', onclick: () => fit(focusSet(), true) }, icon('target')), h('button', { title: 'Whole map', 'aria-label': 'Whole map', onclick: () => animateVB([0, 0, W, H]) }, icon('globe'))),
    h('div', { class: 'at-legend' }, h('span', {}, h('i', { class: 'lg on' }), 'in this answer'), h('span', {}, h('i', { class: 'lg' }), 'other places'), h('span', {}, h('i', { class: 'lg rt' }), 'road to exile')),
    h('div', { class: 'at-compass', 'aria-hidden': 'true' }, sv('svg', { viewBox: '-20 -20 40 40' }, sv('circle', { r: 17, class: 'cc' }), sv('path', { d: 'M0,-15 L4,0 L0,15 L-4,0 Z', class: 'cn' }), sv('path', { d: 'M0,-15 L4,0 L-4,0 Z', class: 'cn2' }), sv('text', { y: -21, 'text-anchor': 'middle', 'font-size': 9, class: 'cl' }, 'N'))));
  let vb = [0, 0, W, H], raf = 0;
  const pxk = () => vb[2] / Math.max(svg.clientWidth || 560, 200);
  function applyScale() { const k = pxk(); for (const s of scaled) s.el.setAttribute('transform', `translate(${s.x} ${s.y})${s.rot ? ` rotate(${s.rot})` : ''} scale(${k})`); route.style.strokeWidth = (2.4 * k).toFixed(2); route.style.strokeDasharray = `${(7 * k).toFixed(1)} ${(6 * k).toFixed(1)}`; svg.style.setProperty('--k', k.toFixed(3)); }
  function setVB(v) { vb = v; svg.setAttribute('viewBox', v.map(n => +n.toFixed(2)).join(' ')); applyScale(); }
  function animateVB(to, ms = 480) {
    cancelAnimationFrame(raf); const from = vb.slice(); if (reduced()) return setVB(to); const t0 = performance.now();
    const step = t => { const u = Math.min((t - t0) / ms, 1), e = 1 - Math.pow(1 - u, 3); setVB(from.map((f, i) => f + (to[i] - f) * e)); if (u < 1) raf = requestAnimationFrame(step); }; raf = requestAnimationFrame(step);
  }
  function boxFor(points, pad = 95) {
    if (!points.length) return [0, 0, W, H];
    const xs = points.map(p => p.x), ys = points.map(p => p.y);
    let x0 = Math.min(...xs) - pad, x1 = Math.max(...xs) + pad, y0 = Math.min(...ys) - pad * 0.7, y1 = Math.max(...ys) + pad * 0.7;
    let w = Math.max(x1 - x0, W / 3.2), hh = w * H / W; if (y1 - y0 > hh) { hh = y1 - y0; w = hh * W / H; }
    w = Math.min(w, W); hh = w * H / W; const cx = (x0 + x1) / 2, cy = (y0 + y1) / 2;
    return [clamp(cx - w / 2, 0, W - w), clamp(cy - hh / 2, 0, H - hh), w, hh];
  }
  const fit = (points, animate) => animate ? animateVB(boxFor(points)) : setVB(boxFor(points));
  function zoomBy(f) { const w = clamp(vb[2] * f, W / 6, W), hh = w * H / W, cx = vb[0] + vb[2] / 2, cy = vb[1] + vb[3] / 2; animateVB([clamp(cx - w / 2, 0, W - w), clamp(cy - hh / 2, 0, H - hh), w, hh], 320); }
  const focusSet = () => { const ids = new Set(a.places.map(p => p.id)); a.events.filter(e => e.mentioned && e.place).forEach(e => ids.add(e.place)); return [...ids].map(i => byP[i]).filter(Boolean); };
  const inView = p => p.x > vb[0] + 30 && p.x < vb[0] + vb[2] - 30 && p.y > vb[1] + 20 && p.y < vb[1] + vb[3] - 20;
  for (const [id, g] of Object.entries(pins)) {
    const p = byP[id];
    const show = () => { tip.replaceChildren(h('b', {}, p.name), h('span', {}, p.caption)); tip.classList.add('on'); const r = svg.getBoundingClientRect(), k = r.width / vb[2], rr = svg.parentElement.getBoundingClientRect();
      tip.style.left = clamp((p.x - vb[0]) * k + (r.left - rr.left), 80, rr.width - 80) + 'px'; tip.style.top = ((p.y - vb[1]) * k + (r.top - rr.top) - 16) + 'px'; };
    g.addEventListener('mouseenter', show); g.addEventListener('mouseleave', () => tip.classList.remove('on')); g.addEventListener('focus', show); g.addEventListener('blur', () => tip.classList.remove('on'));
  }

  // ---------------------------------------------------------------- the timeline: one line, points you click
  const pos = tlPositions(evs), idxOf = id => evs.findIndex(e => e.id === id);
  const lbls = new Set(); const kept = [];
  const order = [...evs.keys()].sort((i, j) => (evs[j].mentioned - evs[i].mentioned) || (i - j));
  for (const i of [0, evs.length - 1, ...order]) if (!kept.some(k => Math.abs(pos[k] - pos[i]) < 0.075)) { kept.push(i); lbls.add(i); }
  const firstAD = evs.findIndex(e => e.year > 0), era = firstAD > 0 ? (pos[firstAD - 1] + pos[firstAD]) / 2 : null;
  const line = h('div', { class: 'tl-line' }, h('i', { class: 'tl-fill' }));
  const pts = evs.map((e, i) => {
    const b = h('button', { class: `tl-pt ${e.kind}${e.mentioned ? ' on' : ''}${pos[i] < 0.14 ? ' el' : pos[i] > 0.86 ? ' er' : ''}`, style: `left:${(pos[i] * 100).toFixed(2)}%`, 'data-tip': `${e.label}: ${e.title}`, 'aria-label': `${e.label}: ${e.title}`, onclick: () => select({ t: 'e', id: e.id }) }, h('i'));
    return b;
  });
  const yrs = evs.map((e, i) => lbls.has(i) ? h('span', { class: 'tl-yr' + (e.mentioned ? ' on' : ''), style: `left:${(pos[i] * 100).toFixed(2)}%`, 'data-i': i }, e.label.replace('c. ', '')) : null);
  const track = h('div', { class: 'tl-track', role: 'group', 'aria-label': 'Timeline of Ovid’s life and times', tabindex: -1 }, line, era != null ? h('div', { class: 'tl-era', style: `left:${(era * 100).toFixed(2)}%` }, h('span', {}, 'BC'), h('span', {}, 'AD')) : null, ...pts, ...yrs);
  track.addEventListener('keydown', e => { if (e.key === 'ArrowRight') { e.preventDefault(); step(1); } if (e.key === 'ArrowLeft') { e.preventDefault(); step(-1); } });
  const prev = h('button', { class: 'tl-nav', title: 'Earlier (←)', 'aria-label': 'Earlier event', onclick: () => step(-1) }, icon('chevron')), next = h('button', { class: 'tl-nav r', title: 'Later (→)', 'aria-label': 'Later event', onclick: () => step(1) }, icon('chevron'));
  const timeBox = h('div', { class: 'at-time' }, prev, track, next);
  const legend = h('div', { class: 'tl-legend' }, h('span', {}, h('i', { class: 'k life' }), 'life'), h('span', {}, h('i', { class: 'k work' }), 'works'), h('span', {}, h('i', { class: 'k world' }), 'world'), h('span', {}, h('i', { class: 'k mentioned' }), 'date in answer'));

  // ---------------------------------------------------------------- what is mentioned, and the one thing shown at a time
  const chips = h('div', { class: 'at-chips' });
  const chipEls = [];
  for (const d of a.dates) { const key = d.event || 'y' + d.year; const c = h('button', { class: 'at-chip date', onclick: () => select({ t: 'e', id: key }) }, icon('cal'), d.label); c.dataset.k = 'e:' + key; chipEls.push(c); chips.append(c); }
  for (const p of a.places) { const c = h('button', { class: 'at-chip place', onclick: () => select({ t: 'p', id: p.id }) }, icon('flag'), p.name); c.dataset.k = 'p:' + p.id; chipEls.push(c); chips.append(c); }
  const detail = h('div', { class: 'at-detail', 'aria-live': 'polite' });
  let sel = null;
  function step(d) {
    let i = sel && sel.t === 'e' ? idxOf(sel.id) : (sel && sel.t === 'p' ? (d > 0 ? -1 : evs.length) : -1);
    i = clamp(i + d, 0, evs.length - 1); select({ t: 'e', id: evs[i].id }); const b = pts[i]; if (b && document.activeElement && track.contains(document.activeElement)) b.focus();
  }
  function select(s) {
    sel = s; const ev = s.t === 'e' ? evs[idxOf(s.id)] : null, pl = s.t === 'p' ? byP[s.id] : (ev && ev.place ? byP[ev.place] : null); if (s.t === 'e' && !ev) return;
    pts.forEach((b, i) => b.classList.toggle('sel', !!ev && evs[i].id === ev.id)); const si = ev ? idxOf(ev.id) : -1;
    line.firstChild.style.width = si >= 0 ? (pos[si] * 100) + '%' : '0%'; $$('.tl-yr', track).forEach(y => y.classList.toggle('sel', +y.dataset.i === si));
    for (const [id, g] of Object.entries(pins)) g.classList.toggle('sel', !!pl && pl.id === id);
    chipEls.forEach(c => c.classList.toggle('on', c.dataset.k === (s.t === 'e' ? 'e:' + s.id : 'p:' + s.id)));
    prev.disabled = !!ev && si <= 0; next.disabled = !!ev && si >= evs.length - 1;
    const wantRoute = pl && (pl.id === 'tomis') || a.places.some(p => p.id === 'tomis') || a.events.some(e => e.mentioned && e.id === 'exile'); route.classList.toggle('show', !!wantRoute);
    if (pl && !inView(pl)) animateVB(boxFor([...focusSet(), pl]), 520);
    if (pl) svg.append(pins[pl.id]);                                             // bring the selected pin to the front
    paintDetail(ev, pl);
  }
  function paintDetail(ev, pl) {
    const kids = [];
    if (ev) {
      kids.push(h('div', { class: 'ad-top' }, h('span', { class: 'ad-kind ' + ev.kind }, KIND_NAME[ev.kind] || 'Event'), ev.mentioned ? h('span', { class: 'badge accent' }, 'in this answer') : null),
        h('div', { class: 'ad-year' }, ev.label), h('div', { class: 'ad-title' }, ev.title), h('p', { class: 'ad-cap' }, ev.caption));
      if (pl) kids.push(h('div', { class: 'ad-links' }, h('button', { class: 'at-chip place', onclick: () => select({ t: 'p', id: pl.id }) }, icon('flag'), pl.name)));
    } else if (pl) {
      const here = evs.filter(e => e.place === pl.id);
      kids.push(h('div', { class: 'ad-top' }, h('span', { class: 'ad-kind place' }, 'Place'), pl.mentioned ? h('span', { class: 'badge accent' }, 'in this answer') : null),
        h('div', { class: 'ad-title big' }, pl.name), h('p', { class: 'ad-cap' }, pl.caption), ...(pl.via ? [h('p', { class: 'ad-cap' }, h('i', {}, `Linked through the story of ${pl.via}; the answer does not name ${pl.name} itself.`))] : []));
      if (here.length) kids.push(h('div', { class: 'ad-links' }, h('span', { class: 'ad-lab' }, 'Happened here'), ...here.map(e => h('button', { class: 'at-chip date', onclick: () => select({ t: 'e', id: e.id }) }, icon('cal'), `${e.label}: ${e.title}`))));
    }
    detail.replaceChildren(...kids); detail.classList.remove('swap'); void detail.offsetWidth; detail.classList.add('swap');
  }

  const tlHead = h('div', { class: 'at-tl-head' }, h('div', { class: 'at-lab' }, icon('cal'), 'His life and times'), legend);
  const inner = h('div', { class: 'atlas-inner' },
    chips.children.length ? h('div', { class: 'at-sec' }, h('div', { class: 'at-lab' }, 'In this answer'), chips) : null,
    mapBox, tlHead, timeBox, detail);
  if (!nD) { tlHead.style.display = 'none'; timeBox.style.display = 'none'; }                  // no dates in the answer: do not show Ovid's life story
  if (!nP && !a.events.some(e => e.mentioned && e.place)) mapBox.style.display = 'none';
  card.append(head, h('div', { class: 'atlas-body' }, inner));
  // start on the first date the answer mentions (else the first place), with the map framed around what it talks about
  const firstE = evs.find(e => e.mentioned), start = firstE ? { t: 'e', id: firstE.id } : a.places.length ? { t: 'p', id: a.places[0].id } : { t: 'e', id: evs[0].id };
  requestAnimationFrame(() => { setVB(boxFor(focusSet().length ? focusSet() : [])); select(start); });
  if (window.ResizeObserver) new ResizeObserver(() => applyScale()).observe(svg);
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

// ======================================================================== quote a passage into your next message
// Select text in one of Ovid's answers, press Quote, and the next thing you send starts (for the model only) with
// You said "...".  You see it as a small quote card above the box and on your message; it is not typed into your text.
function selectedQuote() {
  const sel = window.getSelection(); if (!sel || sel.isCollapsed || !sel.rangeCount) return null;
  const range = sel.getRangeAt(0); const root = range.commonAncestorContainer; const el = root.nodeType === 1 ? root : root.parentElement;
  const bubble = el && el.closest('.msg.ovid .bubble'); if (!bubble) return null;
  const text = sel.toString().replace(/\s+/g, ' ').trim(); if (text.length < 3) return null;
  return { text, rect: range.getBoundingClientRect() };
}
function hideQuotePop() { const p = $('#quote-pop'); if (p) p.classList.remove('on'); }
function updateQuotePop() {
  const q = selectedQuote(); let p = $('#quote-pop');
  if (!q) return hideQuotePop();
  if (!p) { p = h('button', { id: 'quote-pop', class: 'quote-pop', title: 'Quote this in your next message', onmousedown: e => e.preventDefault(), onclick: () => { const s = selectedQuote(); if (s) setQuote(s.text); window.getSelection().removeAllRanges(); hideQuotePop(); } }, icon('quote'), 'Quote'); document.body.append(p); }
  const r = q.rect, w = 86, left = clamp(r.left + r.width / 2 - w / 2, 8, innerWidth - w - 8); const above = r.top > 56;
  p.style.left = left + 'px'; p.style.top = (above ? r.top - 42 : r.bottom + 8) + 'px'; p.classList.add('on');
}
function setQuote(text) {
  S.quote = text.length > 600 ? text.slice(0, 600).replace(/\s+\S*$/, '') + '…' : text; paintQuote(); const i = $('#input'); if (i) i.focus();
}
function clearQuote() { S.quote = ''; paintQuote(); }
function paintQuote() {
  const box = $('#quote-chip'); if (!box) return; box.replaceChildren();
  box.classList.toggle('hidden', !S.quote); if (!S.quote) return;
  box.append(icon('quote'), h('div', { class: 'qc-t' }, h('b', {}, 'Quoting Ovid'), h('span', {}, S.quote)), h('button', { class: 'icon-btn sm', title: 'Remove the quote', onclick: () => { clearQuote(); $('#input').focus(); } }, icon('close')));
}
document.addEventListener('mouseup', () => setTimeout(updateQuotePop, 10));
document.addEventListener('keyup', e => { if (e.key.startsWith('Arrow') || e.key === 'Shift') setTimeout(updateQuotePop, 10); });
document.addEventListener('scroll', hideQuotePop, true);
document.addEventListener('mousedown', e => { if (!e.target.closest('#quote-pop')) hideQuotePop(); });

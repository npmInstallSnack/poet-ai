/* Ovid app: the help bot (Settings, Helper).  The bot writes [id:value] tags; this file finds them, asks Python to do
   them, and shows each one as a small clickable chip.  Nothing here is saved: the chat lives until you reload. */
'use strict';

const HB = { turns: [], msgs: [], busy: false, catalog: null, info: { engine: 'offline' }, gid: 0 };
const TAG_RE = /\[([a-z_]+)(?::([^\[\]\n]{0,200}))?\]/g;
const SUGGEST_HELP = ['Remember that I love Minecraft', 'How do I add a note to the library?', 'Make it dark mode', 'The text is too small', 'Call me Sam', 'Turn off automatic chat titles', 'What is the scansion lab?', 'How do I add my PDFs?'];

function hbSpec(id) { return (HB.catalog || []).find(c => c.id === id); }
function hbSplit(text, final) {                       // -> [{t:'text', s} | {t:'tag', id, value, raw}]
  const parts = []; let last = 0, m; TAG_RE.lastIndex = 0;
  while ((m = TAG_RE.exec(text))) {
    if (!hbSpec(m[1])) continue;
    if (m.index > last) parts.push({ t: 'text', s: text.slice(last, m.index) });
    parts.push({ t: 'tag', id: m[1], value: (m[2] || '').trim(), raw: m[0] }); last = m.index + m[0].length;
  }
  let rest = text.slice(last);
  if (!final) rest = rest.replace(/\[[a-z_:][^\]]*$/i, '');   // a tag still being typed: hide it until it is complete
  if (rest) parts.push({ t: 'text', s: rest });
  return parts;
}

// ---- applying a settings change coming from a chip
function adoptSettings(r) {
  if (r && r.settings) { S.settings = r.settings; applyTheme(); applyPrefs(); paintTop(); updateComposer(); if (!S.chat && S.view === 'chat' && (r.key === 'user_name')) renderThread(); }
}
function runNav(nav) {
  if (!nav) return;
  if (nav.view) { $('#modal-root').replaceChildren(); showView(nav.view); }
  else if (nav.settings) { openSettings(nav.settings); }
  else if (nav.sidebar) { $('#app').classList.toggle('collapsed', nav.sidebar === 'hide'); }
  else if (nav.new_chat) { $('#modal-root').replaceChildren(); newChat(); }
  else if (nav.shortcuts) { openShortcuts(); }
  else if (nav.scan) { openScanLab(); }
  else if (nav.library) { $('#modal-root').replaceChildren(); LB.shelf = nav.library; LB.q = ''; showView('library'); }
  else if (nav.new_note) { $('#modal-root').replaceChildren(); showView('library'); setTimeout(() => noteEditor(null), 350); }
}
function flashRow(row) {
  const el = $$('.row-set, .stack-set').find(r => { const b = $('b', r); return b && b.textContent.trim() === row; });
  if (!el) return; el.scrollIntoView({ block: 'center', behavior: reduced() ? 'auto' : 'smooth' }); el.classList.add('flash');
  const inp = $('input:not([type=range]), textarea, select, button.switch', el); if (inp) setTimeout(() => inp.focus({ preventScroll: true }), 250);
  setTimeout(() => el.classList.remove('flash'), 2200);
}
async function jumpToSetting(spec) { await openSettings(spec.tab); setTimeout(() => flashRow(spec.row), 120); }

// ---- one chip
function actionChip(spec, r) {
  const chip = h('span', { class: 'achip' + (r.ok ? '' : ' bad') + ' t-' + spec.type, tabindex: 0, role: 'button' });
  const paint = (res) => {
    chip.replaceChildren(h('span', { class: 'ai' }, icon(res.ok ? spec.icon : 'info')), h('span', { class: 'al' }, res.ok ? res.display : res.error));
    if (!res.ok) return;
    if (spec.type === 'toggle') chip.append(h('span', { class: 'mini-sw' + (res.value ? ' on' : '') }, h('i')));
    else if (spec.type === 'slider') chip.append(h('span', { class: 'mini-bar' }, h('i', { style: `width:${Math.round((res.value - spec.min) / (spec.max - spec.min) * 100)}%` })));
    else if (spec.type === 'choice') chip.append(h('span', { class: 'ch' }, icon('chevron')));
    else if (spec.type === 'text' || spec.type === 'memory') chip.append(h('span', { class: 'ch go' }, icon('chevron')));
    chip.title = { toggle: 'Click to switch it', slider: 'Click to adjust', choice: 'Click to choose another', text: 'Click to open this setting', memory: 'Click to see your memory notes', nav: 'Click to go there again', action: 'Click to do it again' }[spec.type] || '';
  };
  let cur = r; paint(cur);
  const set = async v => { const res = await api('helper_do', spec.id, v); if (res.ok) { cur = res; adoptSettings(res); } paint(cur); chip.classList.remove('pop'); void chip.offsetWidth; chip.classList.add('pop'); return res; };
  const act = e => {
    if (!cur.ok) return;
    if (spec.type === 'toggle') set(cur.value ? 'off' : 'on');
    else if (spec.type === 'text' || spec.type === 'memory') jumpToSetting(spec);
    else if (spec.type === 'nav' || spec.type === 'action') runNav(cur.nav);
    else if (spec.type === 'choice') {
      popover(chip, h('div', { class: 'chip-menu' }, spec.choices.map(([v, l]) => h('button', { class: 'menu-item' + (v === cur.value ? ' sel' : ''), onclick: async () => { closePopovers(); await set(String(v)); } }, h('span', { class: 'dot' + (v === cur.value ? ' on' : '') }), h('span', { class: 'grow name' }, l)))));
    } else if (spec.type === 'slider') {
      const out = h('output', {}, ''); const fmt = v => spec.fmt === 'percent' ? Math.round(v * 100) + '%' : spec.fmt === 'int' ? String(Math.round(v)) : (+v).toFixed(2).replace(/\.?0+$/, '');
      const rg = h('input', { type: 'range', min: spec.min, max: spec.max, step: spec.step, value: cur.value }); rg.value = cur.value; out.textContent = fmt(+cur.value); let t = null;
      rg.addEventListener('input', () => { out.textContent = fmt(+rg.value); clearTimeout(t); t = setTimeout(() => set(String(rg.value)), 90); });
      popover(chip, h('div', { class: 'chip-slider' }, h('div', { class: 'cs-h' }, h('b', {}, spec.label), out), rg, h('div', { class: 'cs-r' }, h('small', {}, fmt(spec.min)), h('small', {}, fmt(spec.max)))));
    }
  };
  chip.addEventListener('click', act); chip.addEventListener('keydown', e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); act(e); } });
  return chip;
}
function pendingChip(spec) { return h('span', { class: 'achip pending' }, h('span', { class: 'ai' }, icon(spec.icon)), h('span', { class: 'al' }, spec.label + '…')); }

// ---- messages
function hbBubble(m) {
  const body = h('div', { class: 'hb-text' });
  const parts = hbSplit(m.text, m.done); m.run = m.run || {};
  parts.forEach((p, i) => {
    if (p.t === 'text') { const s = p.s.replace(/^\s+/, i ? ' ' : '').replace(/\s+$/, ' '); if (s.trim() || (i && i < parts.length - 1)) body.append(inline(s)); return; }
    const key = i + ':' + p.raw, spec = hbSpec(p.id);
    if (!m.run[key]) {                              // first time this tag is complete: do it
      m.run[key] = { state: 'run' };
      api('helper_do', p.id, p.value).then(res => { m.run[key] = { state: 'done', res }; if (res.ok) { adoptSettings(res); if (res.nav) runNav(res.nav); if (res.memories && $('#mem-box')) renderMemory(); } const slot = $(`[data-key="${CSS.escape(key)}"]`, body.isConnected ? document : body); if (slot) slot.replaceWith(actionChip(spec, res)); });
    }
    const st = m.run[key];
    const el = st.state === 'done' ? actionChip(spec, st.res) : pendingChip(spec); el.dataset.key = key; body.append(' ', el, ' ');
  });
  return body;
}
function hbPaint() {
  const box = $('#hb-msgs'); if (!box) return; const stick = box.scrollHeight - box.scrollTop - box.clientHeight < 80;
  box.replaceChildren();
  if (!HB.msgs.length) box.append(hbWelcome());
  HB.msgs.forEach((m, i) => {
    if (m.role === 'user') box.append(h('div', { class: 'hb-msg user' }, h('div', { class: 'hb-b' }, m.text)));
    else box.append(h('div', { class: 'hb-msg bot' }, h('div', { class: 'hb-av' }, icon('wand')), h('div', { class: 'hb-b' }, m.text || m.error ? (m.error ? h('span', { class: 'hb-err' }, m.error) : hbBubble(m)) : h('span', { class: 'thinking' }, h('i'), h('i'), h('i')))));
  });
  if (stick || HB.busy) box.scrollTop = box.scrollHeight;
}
function hbWelcome() {
  const q = HB.info.engine === 'qwen';
  return h('div', { class: 'hb-welcome' }, h('div', { class: 'hb-logo' }, icon('wand')), h('h3', {}, 'Ask me anything about the app'),
    h('p', {}, 'I can explain features and change settings for you. Try one:'),
    h('div', { class: 'hb-sugg' }, SUGGEST_HELP.map(s => h('button', { onclick: () => hbSend(s) }, s))),
    h('p', { class: 'hb-eng' }, q ? `Powered by ${modelName(HB.info.model)} on your computer.` : 'I’m the built-in helper: I understand common requests. Load a Qwen model from the model menu and I’ll use it for free-form help.'));
}
async function hbSend(text) {
  text = (text ?? $('#hb-in')?.value ?? '').trim(); if (!text || HB.busy) return;
  const inp = $('#hb-in'); if (inp) { inp.value = ''; inp.style.height = 'auto'; }
  HB.msgs.push({ role: 'user', text }); const bot = { role: 'bot', text: '', done: false, run: {} }; HB.msgs.push(bot); HB.busy = true; hbPaint(); hbButtons();
  const r = await api('helper_send', HB.turns, text);
  if (r.error) { bot.error = r.error; bot.done = true; HB.busy = false; hbPaint(); hbButtons(); return; }
  HB.info.engine = r.engine;
  while (true) {
    const g = await api('helper_poll');
    if (g && g.gid === r.gid) { bot.text = g.text; if (g.error) bot.error = g.error; if (g.done) { bot.done = true; break; } hbPaint(); }
    await sleep(60);
  }
  HB.busy = false; HB.turns.push([text, bot.text]); hbPaint(); hbButtons();
}
function hbButtons() { const b = $('#hb-send'); if (b) { b.disabled = HB.busy; b.replaceChildren(icon(HB.busy ? 'stop' : 'send')); } const e = $('#hb-eng'); if (e) e.textContent = HB.info.engine === 'qwen' ? 'Qwen' : 'Built-in'; }
function helperTrainBox() {
  const i = HB.info, box = h('details', { class: 'hb-train' });
  const start = async () => {
    const r = await api('helper_train', 150, i.base); if (r.error) return toast(r.error, 'bad');
    toast('Training the helper: watch it in the Train tab'); $('#modal-root').replaceChildren(); showView('train');
  };
  box.append(h('summary', {}, icon('bolt'), i.has_trained ? 'Trained helper' : 'Train the helper', h('small', {}, i.has_trained ? (i.use_trained ? 'in use' : 'off') : 'optional')),
    h('div', { class: 'hb-train-body' },
      h('p', {}, i.has_trained ? 'A small Qwen taught to run this app: it knows the settings, the Library tab and your memory notes, answers with a short prompt, and works even when no chat model is loaded.'
        : 'Teach a small Qwen (0.5B) to be this helper. It takes a few minutes, needs the 0.5B model downloaded once (Train tab, Qwen), and makes the helper faster and better at free-form questions. The built-in rules keep working either way.'),
      h('div', { class: 'hb-train-row' },
        i.has_trained ? h('label', { class: 'hb-use' }, toggle(!!i.use_trained, async v => { await setSetting({ helper_trained: v }); HB.info = await api('helper_info'); }), 'Use it') : null,
        h('button', { class: 'btn' + (i.has_trained ? '' : ' primary'), onclick: start }, icon('bolt'), i.has_trained ? 'Train again' : 'Train the helper (about 150 steps)'))));
  return box;
}
async function helperPane() {
  HB.catalog = HB.catalog || await api('helper_catalog'); HB.info = await api('helper_info');
  const ta = h('textarea', { id: 'hb-in', rows: 1, placeholder: 'Ask how something works, or say what to change…', spellcheck: 'true' });
  ta.addEventListener('keydown', e => { if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) { e.preventDefault(); hbSend(); } e.stopPropagation(); });
  ta.addEventListener('input', () => { ta.style.height = 'auto'; ta.style.height = Math.min(120, ta.scrollHeight) + 'px'; });
  const pane = h('div', { class: 'helper' },
    h('div', { class: 'hb-top' }, h('div', { class: 'hb-title' }, icon('wand'), h('b', {}, 'Helper'), h('span', { class: 'badge accent', id: 'hb-eng' }, HB.info.engine === 'trained' ? 'Trained helper' : HB.info.engine === 'qwen' ? 'Qwen' : 'Built-in')),
      h('button', { class: 'btn tiny', onclick: () => { HB.msgs = []; HB.turns = []; hbPaint(); } }, icon('refresh'), 'Clear')),
    helperTrainBox(),
    h('div', { class: 'hb-msgs', id: 'hb-msgs' }),
    h('div', { class: 'hb-compose' }, ta, h('button', { class: 'send', id: 'hb-send', onclick: () => hbSend(), title: 'Send' }, icon('send'))),
    h('div', { class: 'hb-foot' }, 'This chat is not saved. I only change things you ask me to.'));
  setTimeout(() => { hbPaint(); ta.focus(); }, 0);
  return pane;
}

'use strict';
/* Ovid-GPT app: plain JavaScript, no framework, no network.  Part 1: core, chat, menus, settings. */

// ---------------------------------------------------------------- helpers
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
function h(tag, props, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(props || {})) {
    if (v === false || v == null) continue;
    if (k === 'class') el.className = v;
    else if (k.startsWith('on')) el.addEventListener(k.slice(2), v);
    else if (k === 'value') el.value = v;
    else if (v === true) el.setAttribute(k, '');
    else el.setAttribute(k, v);
  }
  for (const kid of kids.flat(9)) { if (kid == null || kid === false) continue; el.append(kid.nodeType ? kid : document.createTextNode(String(kid))); }
  return el;
}
const sleep = ms => new Promise(r => setTimeout(r, ms));
const clamp = (v, a, b) => Math.min(b, Math.max(a, v));

const ICONS = {
  plus: '<path d="M12 5v14M5 12h14"/>', send: '<path d="M12 19V5M5 12l7-7 7 7"/>',
  stop: '<rect x="6" y="6" width="12" height="12" rx="2.5" fill="currentColor" stroke="none"/>',
  copy: '<rect x="9" y="9" width="11" height="11" rx="2.5"/><path d="M5 15V6a2 2 0 0 1 2-2h9"/>', check: '<path d="M5 12.5l4.5 4.5L19 7.5"/>',
  speaker: '<path d="M11 5 6 9H3v6h3l5 4V5z"/><path d="M15.5 8.5a5 5 0 0 1 0 7M18.5 5.5a9 9 0 0 1 0 13"/>',
  pencil: '<path d="M12 20h9"/><path d="M16.5 3.5a2.1 2.1 0 0 1 3 3L7 19l-4 1 1-4z"/>',
  refresh: '<path d="M3 12a9 9 0 0 1 15-6.7L21 8"/><path d="M21 3v5h-5"/><path d="M21 12a9 9 0 0 1-15 6.7L3 16"/><path d="M3 21v-5h5"/>',
  trash: '<path d="M3 6h18M8 6V4h8v2M6 6l1 14h10l1-14M10 11v6M14 11v6"/>',
  sun: '<circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/>',
  moon: '<path d="M21 12.8A9 9 0 1 1 11.2 3a7 7 0 0 0 9.8 9.8z"/>',
  system: '<rect x="3" y="4" width="18" height="12" rx="2"/><path d="M8 20h8M12 16v4"/>',
  sliders: '<path d="M4 21v-7M4 10V3M12 21v-9M12 8V3M20 21v-5M20 12V3M1 14h6M9 8h6M17 16h6"/>',
  chat: '<path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/>',
  cpu: '<rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6"/><path d="M9 1v3M15 1v3M9 20v3M15 20v3M20 9h3M20 14h3M1 9h3M1 14h3"/>',
  book: '<path d="M4 19.5A2.5 2.5 0 0 1 6.5 17H20"/><path d="M6.5 2H20v20H6.5A2.5 2.5 0 0 1 4 19.5v-15A2.5 2.5 0 0 1 6.5 2z"/>',
  download: '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4M7 10l5 5 5-5M12 15V3"/>',
  chevron: '<path d="M6 9l6 6 6-6"/>', down: '<path d="M12 5v14M5 12l7 7 7-7"/>', x: '<path d="M18 6 6 18M6 6l12 12"/>',
  search: '<circle cx="11" cy="11" r="7"/><path d="m21 21-4.3-4.3"/>', sidebar: '<rect x="3" y="3" width="18" height="18" rx="2.5"/><path d="M9 3v18"/>',
  leaf: '<path d="M12 3c4.5 2.6 6.5 6.6 5.5 11-.7 3-2.8 5.2-5.5 7-2.7-1.8-4.8-4-5.5-7C5.5 9.6 7.5 5.6 12 3z"/><path d="M12 21V9"/>',
  chart: '<path d="M3 3v18h18"/><path d="m7 15 4-4 3 3 5-6"/>', play: '<path d="M7 4l13 8-13 8V4z" fill="currentColor"/>',
  info: '<circle cx="12" cy="12" r="9"/><path d="M12 16v-4M12 8h.01"/>', folder: '<path d="M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/>',
  image: '<rect x="3" y="3" width="18" height="18" rx="2"/><circle cx="9" cy="9" r="2"/><path d="m21 15-5-5L5 21"/>',
  bolt: '<path d="M13 2 4 14h7l-1 8 9-12h-7z"/>', db: '<ellipse cx="12" cy="5" rx="8" ry="3"/><path d="M4 5v14c0 1.7 3.6 3 8 3s8-1.3 8-3V5M4 12c0 1.7 3.6 3 8 3s8-1.3 8-3"/>',
  pin: '<path d="M9 3h6l-1 6 3 3v2H7v-2l3-3z"/><path d="M12 14v7"/>', kbd: '<rect x="2" y="6" width="20" height="12" rx="2.5"/><path d="M6 10h.01M10 10h.01M14 10h.01M18 10h.01M7 14h10"/>',
  user: '<circle cx="12" cy="8" r="4"/><path d="M4 21c1-4 4-6 8-6s7 2 8 6"/>', grid: '<rect x="3" y="3" width="7" height="7" rx="1.5"/><rect x="14" y="3" width="7" height="7" rx="1.5"/><rect x="3" y="14" width="7" height="7" rx="1.5"/><rect x="14" y="14" width="7" height="7" rx="1.5"/>',
  type: '<path d="M4 7V5h16v2M9 19h6M12 5v14"/>', wand: '<path d="m15 4 5 5L8 21l-5-5z"/><path d="M18 2v3M21 5h-3M5 3v2M6 4H4"/>',
  note: '<path d="M14 3H6a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V9z"/><path d="M14 3v6h6M8 13h8M8 17h5"/>',
};
function icon(name, cls = '') {
  const s = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
  s.setAttribute('viewBox', '0 0 24 24'); s.setAttribute('aria-hidden', 'true'); if (cls) s.setAttribute('class', cls);
  s.innerHTML = ICONS[name] || ''; return s;
}
function paintIcons(root = document) { $$('[data-icon]', root).forEach(el => { el.replaceWith(icon(el.dataset.icon)); }); }

// ---------------------------------------------------------------- talking to Python
const TOKEN = (document.querySelector('meta[name=ovid-token]') || {}).content || '';
const IN_BROWSER = TOKEN && !TOKEN.startsWith('__');
async function bridgeReady() {
  if (IN_BROWSER || (window.pywebview && window.pywebview.api)) return;
  await new Promise(res => window.addEventListener('pywebviewready', res, { once: true }));
}
async function api(name, ...args) {
  try {
    if (!IN_BROWSER) return await window.pywebview.api[name](...args);
    const r = await fetch('/api/' + name, { method: 'POST', headers: { 'Content-Type': 'application/json', 'X-Ovid-Token': TOKEN }, body: JSON.stringify(args) });
    return await r.json();
  } catch (e) { console.error(name, e); return { error: String(e) }; }
}

// ---------------------------------------------------------------- state
const S = {
  settings: {}, models: [], chats: [], chat: null, loaded: '', stage: '', device: '', view: 'chat',
  busy: false, imageMode: false, gen: null, speaking: null, nativeTTS: false, demo: false, data: {}, voices: [], search: '', pendingIdx: null,
};

const isChat = () => S.stage === 'sft' || S.stage === 'qwen';
const modelName = f => { const m = S.models.find(x => x.file === f); return m ? (m.alias || m.label || m.file.replace('.pt', '')) : String(f || '').replace('base:', '').replace('.pt', ''); };
function toast(msg, kind = '', action = null, ms = 0) {
  const t = h('div', { class: 'toast ' + kind }, h('span', {}, msg)); $('#toasts').append(t);
  const kill = () => { t.style.opacity = 0; t.style.transform = 'translateY(6px)'; setTimeout(() => t.remove(), 300); };
  if (action) t.append(h('button', { class: 'toast-act', onclick: () => { clearTimeout(timer); kill(); action.fn(); } }, action.label));
  const timer = setTimeout(() => { kill(); if (action && action.expire) action.expire(); }, ms || (action ? 6500 : 2600));
  return kill;
}
async function copyText(text) {
  try { await navigator.clipboard.writeText(text); } catch (e) { if (!(await api('copy', text))) { toast('Copy is not available here', 'bad'); return; } }
  toast('Copied');
}

// ---------------------------------------------------------------- look and feel (text size, font, motion)
const motionQuery = matchMedia('(prefers-reduced-motion: reduce)');
const reduced = () => { const m = S.settings.motion || 'system'; return m === 'reduced' || (m === 'system' && motionQuery.matches); };
function applyPrefs() {
  const r = document.documentElement, s = S.settings;
  r.style.setProperty('--ts', String(s.text_size || 1)); r.dataset.font = s.reading_font || 'serif'; r.dataset.motion = s.motion || 'system';
  r.dataset.reduced = reduced() ? '1' : '0';
  r.style.zoom = String(clamp(+s.zoom || 1, 0.8, 1.5));
}
motionQuery.addEventListener('change', applyPrefs);
function typeText(el, text, speed = 26) {            // typewriter; instant when motion is reduced
  clearInterval(el._ty); el.classList.remove('typing');
  if (reduced() || !text || text.length < 2) { el.textContent = text; return; }
  let i = 0; el.classList.add('typing'); el.textContent = '';
  el._ty = setInterval(() => { i += 1; el.textContent = text.slice(0, i); if (i >= text.length) { clearInterval(el._ty); el.classList.remove('typing'); } }, speed);
}

// ---------------------------------------------------------------- theme
function applyTheme() {
  const t = S.settings.theme || 'system';
  document.documentElement.dataset.theme = t;
  const dark = t === 'dark' || (t === 'system' && matchMedia('(prefers-color-scheme: dark)').matches);
  $('#btn-theme').replaceChildren(icon(t === 'system' ? 'system' : (dark ? 'moon' : 'sun')));
  $('#btn-theme').title = 'Theme: ' + t + ' (click to change)';
  try { document.querySelector('meta[name=color-scheme]').content = t === 'system' ? 'light dark' : t; } catch (e) { /* ignore */ }
}
matchMedia('(prefers-color-scheme: dark)').addEventListener('change', applyTheme);
async function setSetting(patch) { S.settings = await api('settings', patch); applyTheme(); applyPrefs(); paintTop(); }
function cycleTheme() { const order = ['system', 'light', 'dark']; setSetting({ theme: order[(order.indexOf(S.settings.theme) + 1) % 3] }); }

// ---------------------------------------------------------------- sidebar
function groupLabel(ts) {
  const d = new Date(ts * 1000), now = new Date(), day = 864e5;
  const start = new Date(now.getFullYear(), now.getMonth(), now.getDate()).getTime();
  if (d >= start) return 'Today'; if (d >= start - day) return 'Yesterday'; if (d >= start - 7 * day) return 'Previous 7 days'; return 'Older';
}
function renderChatList(force = false) {
  if (S.editingTitle) return;                         // don't yank the box out from under someone who is typing a new name
  const q = S.search.toLowerCase(), box = $('#chat-list');
  const list = S.chats.filter(c => !(S.hidden || new Set()).has(c.id) && (!q || (c.title + ' ' + c.preview).toLowerCase().includes(q)));
  const ordered = [...list.filter(c => c.pinned), ...list.filter(c => !c.pinned)];
  // Only touch the DOM when something the sidebar shows has really changed (the refresh timers fire often).
  const sig = JSON.stringify([q, S.chat ? S.chat.id : '', ordered.map(c => [c.id, c.title, c.pinned ? 1 : 0, c.pinned ? '' : groupLabel(c.updated), c.images || 0])]);
  if (!force && sig === S._chatSig) return; S._chatSig = sig;
  const scrollTop = box.scrollTop; S.knownChats = S.knownChats || null;
  const frag = document.createDocumentFragment();
  if (!list.length) frag.append(h('div', { class: 'empty-list' }, q ? 'No chats match.' : 'Your conversations will appear here.'));
  let last = '';
  for (const c of ordered) {
    const g = c.pinned ? 'Pinned' : groupLabel(c.updated); if (g !== last) { frag.append(h('div', { class: 'group-label' }, g)); last = g; }
    const t = h('span', { class: 't', title: 'Double-click to rename' }, c.title);
    if (S.typeTitle && S.typeTitle.has(c.id)) { S.typeTitle.delete(c.id); typeText(t, c.title); }
    t.addEventListener('dblclick', e => { e.stopPropagation(); renameChatInline(c, t); });
    const pin = h('button', { class: 'icon-btn sm x' + (c.pinned ? ' on' : ''), title: c.pinned ? 'Unpin' : 'Pin to top', onclick: async e => { e.stopPropagation(); await api('pin_chat', c.id, !c.pinned); await refreshChats(); } }, icon('pin'));
    const ren = h('button', { class: 'icon-btn sm x', title: 'Rename', onclick: e => { e.stopPropagation(); renameChatInline(c, t); } }, icon('pencil'));
    const del = h('button', { class: 'icon-btn sm x', title: 'Delete chat', onclick: e => { e.stopPropagation(); deleteChatUndo(c); } }, icon('trash'));
    const isNew = S.knownChats && !S.knownChats.has(c.id);       // only a chat that has just appeared slides in
    frag.append(h('div', { class: 'chat-item' + (isNew ? ' fresh' : '') + (S.chat && S.chat.id === c.id ? ' active' : '') + (c.pinned ? ' pinned' : ''), onclick: e => { if (e.detail < 2) openChat(c.id); } }, t, pin, ren, del));
  }
  box.replaceChildren(frag); box.scrollTop = scrollTop;
  S.knownChats = new Set(S.chats.map(c => c.id));
}
function renameChatInline(c, span) {
  const inp = h('input', { class: 'inp rename', value: c.title, maxlength: 80 });
  let done = false; S.editingTitle = true;
  const finish = async save => {
    if (done) return; done = true; S.editingTitle = false; const v = inp.value.trim();
    if (save && v && v !== c.title) { await api('rename_chat', c.id, v); if (S.chat && S.chat.id === c.id) S.chat.title = v; await refreshChats(); paintTop(); } else renderChatList(true);
  };
  inp.addEventListener('keydown', e => { e.stopPropagation(); if (e.key === 'Enter') finish(true); if (e.key === 'Escape') finish(false); });
  inp.addEventListener('blur', () => finish(true)); inp.addEventListener('click', e => e.stopPropagation());
  span.replaceWith(inp); inp.focus(); inp.select();
}
function deleteChatUndo(c) {                           // hide now, really delete after the Undo toast times out
  S.hidden = S.hidden || new Set(); S.hidden.add(c.id);
  if (S.chat && S.chat.id === c.id) { S.chat = null; renderThread(); paintTop(); }
  renderChatList();
  const really = async () => { await api('delete_chat', c.id); S.hidden.delete(c.id); await refreshChats(); };
  toast('Chat deleted', '', { label: 'Undo', fn: () => { S.hidden.delete(c.id); renderChatList(); }, expire: really }, 6500);
}
async function refreshChats() {
  const before = S.titles || null; S.chats = await api('chats'); S.typeTitle = S.typeTitle || new Set();
  if (before) for (const c of S.chats) if (before[c.id] !== c.title && !(S.renaming === c.id)) S.typeTitle.add(c.id);
  S.titles = Object.fromEntries(S.chats.map(c => [c.id, c.title]));
  if (S.chat && !S.busy) { const me = S.chats.find(c => c.id === S.chat.id); if (me && me.title !== S.chat.title) { S.chat.title = me.title; paintTop(true); } }
  renderChatList();
}
async function openChat(id) {
  if (S.view !== 'chat') showView('chat');
  S.chat = await api('chat', id); S.pendingIdx = null; renderThread(true); renderChatList(); paintTop(); if (!S.editingTitle) $('#input').focus();
}
function newChat() { if (S.busy) return; S.chat = null; showView('chat'); renderThread(); renderChatList(); paintTop(); $('#input').focus(); }

// ---------------------------------------------------------------- chat thread
const SUGGEST = [
  ['About him', 'Were you exiled?'], ['Verses', 'Do you have lines about a storm at sea?'],
  ['Myth', 'Who was Hector?'], ['Latin', 'How do I say hello in Latin?'],
  ['Numbers', 'How much of your poetry was written in exile?'], ['Image', '/image Daedalus and Icarus at sunrise'],
];
function renderThread(jump = false) {
  const th = $('#thread'); th.replaceChildren();
  const msgs = S.chat ? S.chat.messages : [];
  if (!msgs.length) { th.append(emptyState()); updateComposer(); return; }
  const same = S.seen && S.chat && S.seen.id === S.chat.id;
  const from = jump ? msgs.length : (same ? S.seen.n : 0);
  msgs.forEach((m, i) => { const el = renderMessage(m, i, i === msgs.length - 1); if (i < from) el.classList.add('old'); th.append(el); });
  S.seen = S.chat ? { id: S.chat.id, n: msgs.length } : null;
  updateComposer();
  if (jump) scrollDown(true); else if (stuck()) scrollDown();
}
function thinking(m) {
  const img = m && /^\/(image|imagine|draw|img)\b/i.test((S.chat && S.chat.messages[(m.i != null ? m.i : S.pendingIdx) - 1] || {}).text || '');
  return h('span', { class: 'thinking', role: 'status' }, h('i'), h('i'), h('i'), h('em', {}, img ? 'Mixing pigments…' : S.stage === 'qwen' ? 'Thinking it over…' : 'Finding the words…'));
}
function fmtDur(sec) { sec = Math.max(1, Math.round(sec)); const m = Math.floor(sec / 60), r = sec % 60; return m ? `${m}m ${r}s` : `${r}s`; }
function thinkPanel(t, live) {                         // the collapsible "thought process" above a deep-think answer
  const rounds = (t && t.rounds) || [], n = rounds.length;
  const det = h('details', { class: 'think' + (live ? ' live' : '') });
  const sum = h('summary', {}, icon('brain'), h('span', { class: 'tt' }), icon('chev'));
  const body = h('div', { class: 'think-body' }); det.append(sum, body);
  paintThink(det, t, live); return det;
}
function paintThink(det, t, live) {
  const rounds = (t && t.rounds) || [], n = rounds.length, active = live && t && t.active;
  det.classList.toggle('live', !!active);
  det.title = t && t.via ? 'Thinking with ' + t.via : ''; det.querySelector('.tt').textContent = active ? `Thinking for ${fmtDur(t.secs || 0)}` : `Thought for ${fmtDur(t && t.secs ? t.secs : n * 8)}`;
  const body = det.querySelector('.think-body'); const keep = body.scrollTop, atEnd = body.scrollHeight - body.scrollTop - body.clientHeight < 30;
  const sig = JSON.stringify(rounds);
  if (det._sig === sig) return; det._sig = sig;
  body.replaceChildren(...rounds.map((r, k) => h('div', { class: 'think-round' },
    h('div', { class: 'tr-h' }, h('b', {}, `Round ${k + 1}`), r.verdict ? h('span', { class: 'tr-v ' + r.verdict }, r.verdict === 'ready' ? 'Outline ready' : r.verdict === 'skipped' ? 'Unclear, skipped' : 'Digging deeper') : h('span', { class: 'tr-v' }, 'thinking…')),
    h('div', { class: 'tr-t' }, r.text || '…'))));
  if (active || atEnd) body.scrollTop = body.scrollHeight; else body.scrollTop = keep;
}
function streamInto(el, text) {                       // append new words with a soft fade instead of replacing everything
  if (reduced()) { el.textContent = text; el._n = text.length; return; }
  if (el._n == null || !text.startsWith(el.textContent) || el.querySelector('.thinking')) { el.textContent = ''; el._n = 0; }
  const fresh = text.slice(el._n); if (!fresh) return; el._n = text.length;
  const parts = fresh.split(/(\s+)/); let k = 0;
  const frag = document.createDocumentFragment();
  for (const p of parts) { if (!p) continue; if (/^\s+$/.test(p)) { frag.append(p); continue; } const sp = h('span', { class: 'w' }, p); sp.style.animationDelay = Math.min(k++ * 22, 260) + 'ms'; frag.append(sp); }
  el.append(frag);
}
function greeting() {
  const n = (S.settings.user_name || '').trim(), hr = new Date().getHours();
  const late = hr < 5, full = n ? `Salve, ${n}. ${late ? 'Burning the midnight oil?' : 'What shall we talk about?'}` : (late ? 'Salve, night owl. Ask Ovid anything.' : 'Salve. Ask Ovid anything.');
  setTimeout(() => { const el = $('#greet'); if (el && !el._done) { el._done = true; typeText(el, full, 24); } }, 30);
  return full;
}
function emptyState() {
  const noModel = !S.loaded;
  const raw = S.loaded && !isChat();
  return h('div', { class: 'empty' },
    h('div', { class: 'big-logo' }, icon('leaf')),
    h('h1', { id: 'greet' }, greeting()),
    h('p', {}, raw ? 'This is a base model: it continues what you write instead of answering.' : 'A small GPT, trained from scratch on his poems, running on this computer.'),
    noModel ? h('div', { class: 'notice' }, h('b', {}, 'No model loaded yet. '), S.models.length ? 'Pick one from the menu at the top.' : 'There are no checkpoints in the checkpoints/ folder. Open the Train tab to train one (Download, Prepare, then Pretrain + chat).',
      h('div', { style: 'margin-top:10px' }, h('button', { class: 'btn primary', onclick: () => showView('train') }, icon('cpu'), 'Open Train'))) :
      h('div', { class: 'suggest' }, SUGGEST.map(([k, q], n) => h('button', { style: `--d:${120 + n * 70}ms`, onclick: () => send(q) }, h('small', {}, k), q))));
}
function actionBtn(name, title, fn, cls = '') {
  const b = h('button', { class: 'icon-btn sm ' + cls, title, onclick: e => { fn(e); if (name === 'copy') { b.replaceChildren(icon('check')); b.classList.add('ok'); setTimeout(() => { b.replaceChildren(icon('copy')); b.classList.remove('ok'); }, 1400); } } }, icon(name));
  return b;
}
function renderMessage(m, i, last) {
  if (m.role === 'user') {
    const col = h('div', { class: 'bubble-col' }, m.quote ? h('div', { class: 'sent-quote', title: m.quote }, icon('quote'), h('span', {}, m.quote)) : null, h('div', { class: 'bubble' }, m.text),
      h('div', { class: 'actions' }, actionBtn('copy', 'Copy', () => copyText(m.text)), actionBtn('pencil', 'Edit and resend', () => editMessage(i, m))));
    return h('div', { class: 'msg user', 'data-i': i }, col);
  }
  const pending = !!m.pending;
  const bubble = h('div', { class: 'bubble' + (m.error ? ' error' : '') + (pending ? ' cursor' : '') }, m.error && !m.text ? m.error : m.text);
  if (pending && !m.text) bubble.replaceChildren(thinking(m));
  if (!pending && m.text && !m.error) richInto(bubble, m.text, { checks: m.checks });
  const col = h('div', { class: 'bubble-col' }, h('div', { class: 'who' }, 'Ovid'));
  if (m.thinking && m.thinking.rounds && m.thinking.rounds.length) col.append(thinkPanel(m.thinking, false));
  col.append(bubble);
  if (m.note) col.append(citeCard(m.note));
  if (m.images && m.images.length) col.append(imageGrid(m));
  if (m.checks && m.checks.length) col.append(checkChips(m.checks));
  if (!pending && m.text && !m.error && S.settings.atlas !== false) { const slot = h('div', { class: 'atlas-slot' }); col.append(slot); fillAtlas(slot, m.text); }
  if (!pending) {
    const sp = actionBtn('speaker', 'Read aloud', () => toggleSpeak(i, m.text), 'speak'); sp.dataset.i = i;
    const acts = h('div', { class: 'actions' }, actionBtn('copy', 'Copy', () => copyText(m.text)), sp);
    if (last) acts.append(actionBtn('refresh', 'Regenerate', regenerate));
    if (m.stats) acts.append(h('span', { class: 'stats', title: m.stats.model }, m.images && m.images.length ? `${m.stats.secs}s · ${m.stats.backend}` : `${m.stats.tokens} tok · ${m.stats.tps}/s${m.stopped ? ' · stopped' : ''}`));
    col.append(acts);
  }
  return h('div', { class: 'msg ovid' + (last ? ' last' : ''), 'data-i': i }, h('div', { class: 'avatar' }, icon('leaf')), col);
}
const imgCache = new Map();
function loadImg(id) { if (!imgCache.has(id)) imgCache.set(id, api('image', id)); return imgCache.get(id); }
function imageGrid(m) {
  const box = h('div', { class: 'imgs' });
  for (const id of m.images) {
    const im = h('img', { class: 'gen-img', alt: m.prompt || 'generated image', title: 'Click to enlarge' });
    const wrap = h('div', { class: 'imgcard' }, im, h('div', { class: 'imgbar' },
      h('button', { class: 'btn', onclick: async () => { const r = await api('image_save', id); toast(r.error || 'Saved to ' + r.path); } }, icon('download'), 'Save'),
      h('button', { class: 'btn', onclick: () => copyText(m.prompt || '') }, icon('copy'), 'Copy prompt')));
    loadImg(id).then(u => { if (u) im.src = u; else wrap.classList.add('gone'); });
    im.onclick = () => lightbox(id, m.prompt); box.append(wrap);
  }
  return box;
}
function paintImgProgress(g) {
  const col = $(`.msg[data-i="${g.i}"] .bubble-col`); if (!col) return; let ph = $('.imgph', col);
  if (!ph) { ph = h('div', { class: 'imgph' }, h('div', { class: 'shimmer' }), h('small', {}), h('div', { class: 'progress run' }, h('i'))); col.querySelector('.bubble').after(ph); }
  $('small', ph).textContent = g.status || 'Painting…'; const bar = $('.progress i', ph); bar.style.width = g.progress != null ? Math.round(g.progress * 100) + '%' : '35%';
}
function checkChips(checks) {
  const box = h('div', { class: 'qchips' });
  for (const c of checks) {
    const label = c.status === 'verified' ? `Verified in the poems: ${c.source}` : c.status === 'partial' ? `Partly matches ${c.source}: check it` : 'Not found in Ovid’s Latin: may be invented';
    box.append(h('div', { class: 'qchip ' + c.status, title: `${Math.round(c.coverage * 100)}% of this line's word groups appear in the poems I searched` }, icon(c.status === 'verified' ? 'check' : 'info'), h('b', {}, label), h('span', { class: 'q' }, '“' + c.text + '”')));
  }
  return box;
}
function citeCard(n) {
  const card = h('div', { class: 'cite' });
  const label = { poem_lat: 'Ovid, Latin', poem_eng: 'Ovid, English', poem_pair: 'Ovid, Latin and English', myth: 'Myth dictionary', stat: 'Computed', note: 'My notes', fact: 'My notes', opinion: 'Opinion', essay: 'Essay' }[n.kind] || n.kind;
  const body = (n.body || '').split('\n').slice(1).join('\n');
  let view;
  const mp = body.match(/^\s*Latin:?\s*\n([\s\S]*?)\n\s*English:?\s*\n([\s\S]*)$/i);
  const latin = n.kind === 'poem_lat' ? body : mp ? mp[1] : '';
  view = mp ? bilingual(mp[1], mp[2]) : n.kind === 'poem_lat' ? bilingual(body, '(English translation not in this note)') : h('pre', {}, body);
  const bar = h('div', { class: 'cite-bar' }, h('span', {}, `${n.source || 'library'} · match ${n.score} · coverage ${n.coverage} · words: ${(n.matched || []).join(', ')}`));
  if (latin) {
    const m = /lines?\s+(\d+)/i.exec(n.head || ''), isMet = /metamorph/i.test(n.head || '');
    bar.append(h('button', { class: 'btn tiny', onclick: () => openScanLab(latin.trim(), { meter: isMet ? 'hexameter' : m ? 'elegiac' : 'auto', startOdd: !m || (+m[1]) % 2 === 1 }) }, icon('wave'), 'Scan the Latin'));
  }
  card.append(h('button', { class: 'cite-head', onclick: () => card.classList.toggle('open') }, icon('book'), n.head, h('span', { class: 'meta' }, label)), h('div', { class: 'cite-body' }, bar, view));
  return card;
}
function stuck() { const s = $('#scroller'); return s.scrollHeight - s.scrollTop - s.clientHeight < 140; }
function scrollDown(instant = false) { const s = $('#scroller'); s.style.scrollBehavior = instant ? 'auto' : 'smooth'; s.scrollTop = s.scrollHeight; }

// ---------------------------------------------------------------- composer
function updateComposer() {
  const btn = $('#btn-send'); btn.replaceChildren(icon(S.busy ? 'stop' : 'send')); btn.classList.toggle('stop', S.busy);
  btn.disabled = !S.busy && !$('#input').value.trim(); btn.title = S.busy ? 'Stop (Esc)' : 'Send (Enter)';
  $('#input').placeholder = S.imageMode ? 'Describe an image…' : S.loaded && !isChat() ? 'Type the start of a poem…' : 'Ask Ovid anything…';
  const ci = $('#chip-image'); if (ci) ci.classList.toggle('on', S.imageMode);
  const lib = S.settings.library && isChat();
  $('#hint').textContent = S.loaded ? `${modelName(S.loaded)} · library ${lib ? 'on' : 'off'} · Enter to send, Shift+Enter for a new line` : 'No model loaded';
  const cd = $('#chip-deep'); if (cd) { cd.classList.toggle('on', !!S.settings.deep_think); cd.classList.toggle('na', S.stage !== 'qwen'); cd.style.display = !S.loaded || S.stage === 'qwen' || S.settings.deep_think ? '' : 'none'; }
  const chip = $('#chip-library'); chip.classList.toggle('on', !!S.settings.library); chip.style.display = isChat() || !S.loaded ? '' : 'none';
}
function autoGrow() { const t = $('#input'); t.style.height = 'auto'; t.style.height = Math.min(200, t.scrollHeight) + 'px'; updateComposer(); }
async function send(text) {
  text = (text ?? $('#input').value).trim(); if (!text || S.busy) return;
  if (/^\/scan\b/i.test(text)) { $('#input').value = ''; autoGrow(); openScanLab(text.replace(/^\/scan\s*/i, '')); return; }
  if (S.imageMode && !text.startsWith('/')) text = '/image ' + text;
  if (!S.loaded && !/^\s*\/(image|imagine|draw|img)\b/i.test(text)) { toast('Pick a model first', 'bad'); openModelMenu(); return; }
  const quote = S.quote || ''; $('#input').value = ''; autoGrow(); clearQuote();
  const r = await api('send', S.chat ? S.chat.id : '', text, quote);
  if (r.error) { toast(r.error, 'bad'); return; }
  S.chat = r.chat; beginGen(); await refreshChats(); paintTop();
}
async function regenerate() { if (S.busy || !S.chat) return; const r = await api('regenerate', S.chat.id); if (r.error) return toast(r.error, 'bad'); S.chat = r.chat; beginGen(); }
function beginGen() { S.busy = true; S.pendingIdx = S.chat.messages.length - 1; renderThread(); scrollDown(); genLoop(); }
async function genLoop() {
  while (S.busy) {
    const r = await api('poll'); const g = r && r.gen;
    if (g && S.chat && g.chat === S.chat.id && g.i === S.pendingIdx) {
      const el = $(`.msg[data-i="${g.i}"] .bubble`);
      if (el) { if (g.text) { el.classList.remove('error'); streamInto(el, g.text); el.classList.add('cursor'); } if (stuck()) scrollDown(true); }
      if (g.thinking && !g.done) {
        const colEl = $(`.msg[data-i="${g.i}"] .bubble-col`); let det = colEl && colEl.querySelector('.think');
        if (colEl && !det) { det = thinkPanel(g.thinking, true); det.open = true; colEl.querySelector('.who').after(det); }
        else if (det) { paintThink(det, g.thinking, true); if (g.text && det.dataset.closed !== '1') { det.dataset.closed = '1'; det.open = false; } }
      }
      if (g.kind === 'image' && !g.done) paintImgProgress(g);
      if (g.note && !$(`.msg[data-i="${g.i}"] .cite`)) $(`.msg[data-i="${g.i}"] .bubble-col .bubble`).after(citeCard(g.note));
    }
    if (g && g.done) { S.busy = false; if (S.chat && g.chat === S.chat.id) S.chat = await api('chat', g.chat); renderThread(); if (g.error) toast(g.error, 'bad'); await refreshChats(); paintTop(); [2500, 7000].forEach(ms => setTimeout(refreshChats, ms)); break; }
    await sleep(70);
  }
  updateComposer();
}
async function stopGen() { await api('stop'); }
function editMessage(i, m) {
  if (S.busy) return toast('Wait for Ovid to finish, or press stop.', 'bad');
  const el = $(`.msg[data-i="${i}"]`); const ta = h('textarea', { rows: 2 }); ta.value = m.text;
  const done = async () => { const v = ta.value.trim(); if (!v) return; const r = await api('edit', S.chat.id, i, v); if (r.error) return toast(r.error, 'bad'); S.chat = r.chat; beginGen(); };
  ta.addEventListener('keydown', e => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); done(); } if (e.key === 'Escape') renderThread(); });
  ta.addEventListener('input', () => { ta.style.height = 'auto'; ta.style.height = ta.scrollHeight + 'px'; });
  el.replaceChildren(h('div', { class: 'edit-box' }, ta, h('div', { class: 'row' }, h('button', { class: 'btn', onclick: () => renderThread() }, 'Cancel'), h('button', { class: 'btn primary', onclick: done }, 'Save and resend'))));
  ta.focus(); ta.dispatchEvent(new Event('input'));
}

// ---------------------------------------------------------------- speak aloud
let utter = null;
function paintSpeak() { $$('button.speak').forEach(b => { const on = S.speaking === +b.dataset.i; b.classList.toggle('on', on); b.replaceChildren(icon(on ? 'stop' : 'speaker')); b.title = on ? 'Stop reading' : 'Read aloud'; }); }
async function toggleSpeak(i, text) {
  if (S.speaking === i) { stopSpeak(); return; }
  stopSpeak(); S.speaking = i; paintSpeak();
  const r = await api('speak', text);
  if (r.engine === 'browser' && 'speechSynthesis' in window) {
    utter = new SpeechSynthesisUtterance(r.text); utter.rate = (S.settings.rate || 175) / 175;
    utter.onend = utter.onerror = () => { S.speaking = null; paintSpeak(); }; speechSynthesis.speak(utter);
  } else if (r.engine === 'system') {
    (async () => { while (S.speaking === i) { await sleep(350); const p = await api('poll'); if (!p.speaking) break; } if (S.speaking === i) { S.speaking = null; paintSpeak(); } })();
  } else { S.speaking = null; paintSpeak(); toast('Nothing to read', 'bad'); }
}
function stopSpeak() { S.speaking = null; api('stop_speaking'); if ('speechSynthesis' in window) speechSynthesis.cancel(); paintSpeak(); }

// ---------------------------------------------------------------- top bar, popovers, dialogs
function paintTop(typed = false) {
  const m = S.models.find(x => x.file === S.loaded);
  $('#model-label').textContent = m ? `${m.alias ? m.alias + ' · ' : ''}${m.preset} · ${m.kind.replace(' model', '').toLowerCase()}${m.params_m ? ' · ' + (m.params_m >= 1000 ? (m.params_m / 1000).toFixed(1) + 'B' : m.params_m + 'M') : ''}` : (S.models.length ? 'Choose a model' : 'No model');
  $('#model-dot').className = 'dot' + (S.loaded ? ' on' : '');
  { const tt = S.view === 'chat' ? (S.chat ? S.chat.title : 'New chat') : ''; if (typed) typeText($('#top-title'), tt); else if ($('#top-title').textContent !== tt) { clearInterval($('#top-title')._ty); $('#top-title').textContent = tt; } }
  $('#top-title').style.visibility = S.view === 'chat' ? 'visible' : 'hidden';
  $('#top-actions').style.display = S.view === 'chat' ? '' : 'none';
  $('#btn-autospeak').classList.toggle('on', !!S.settings.auto_speak);
  $('#foot-device').textContent = S.device;
  updateComposer();
}
function closePopovers() { $('#popover-root').replaceChildren(); }
function popover(anchor, content, align = 'left') {
  closePopovers(); const r = anchor.getBoundingClientRect(); const p = h('div', { class: 'popover' }, content); $('#popover-root').append(p);
  p.style.top = (r.bottom + 8) + 'px'; if (align === 'left') p.style.left = Math.max(10, r.left) + 'px'; else p.style.right = Math.max(10, innerWidth - r.right) + 'px';
  setTimeout(() => document.addEventListener('mousedown', function f(e) { if (!p.contains(e.target)) { closePopovers(); document.removeEventListener('mousedown', f); } }), 0);
  return p;
}
function openModelMenu() {
  const rows = [];
  const groups = [['Chat models (from scratch)', m => m.stage === 'sft' && m.kind === 'Chat model'], ['Qwen (pretrained, fine-tuned into Ovid)', m => m.stage === 'qwen'], ['Base models (continue your text)', m => m.stage === 'pretrain'], ['Other', m => !(m.stage === 'sft' && m.kind === 'Chat model') && m.stage !== 'pretrain' && m.stage !== 'qwen']];
  for (const [label, f] of groups) {
    const ms = S.models.filter(f); if (!ms.length) continue; rows.push(h('div', { class: 'menu-label' }, label));
    for (const m of ms) rows.push(h('button', { class: 'menu-item' + (m.file === S.loaded ? ' sel' : ''), onclick: () => chooseModel(m.file) },
      h('span', { class: 'dot' + (m.file === S.loaded ? ' on' : '') }),
      h('span', { class: 'grow' }, h('div', { class: 'name' }, m.alias || m.label || m.file.replace('.pt', '')),
        h('div', { class: 'sub' }, m.error ? 'unreadable file' : [m.params_m ? (m.params_m >= 1000 ? (m.params_m / 1000).toFixed(1) + 'B' : m.params_m + 'M') + ' params' : '', m.step != null ? 'step ' + m.step : '', m.val != null ? 'val ' + (+m.val).toFixed(2) : '', m.size_mb + ' MB'].filter(Boolean).join(' · '))),
      h('span', { class: 'badge ' + (m.stage === 'sft' || m.stage === 'qwen' ? 'accent' : '') }, m.stage === 'sft' ? 'chat' : m.stage === 'qwen' ? 'qwen' : m.stage === 'pretrain' ? 'base' : 'file'),
      h('span', { class: 'icon-btn sm rn', role: 'button', title: 'Rename this model (just a nickname, the file stays the same)', onclick: e => { e.stopPropagation(); renameModel(m); } }, icon('pencil'))));
  }
  if (!rows.length) rows.push(h('div', { class: 'empty-state' }, 'No checkpoints yet.'));
  rows.push(h('div', { class: 'menu-sep' }), h('button', { class: 'menu-item', onclick: () => { closePopovers(); showView('train'); } }, icon('cpu'), h('span', { class: 'grow name' }, 'Train a new model…')),
    h('button', { class: 'menu-item', onclick: () => { closePopovers(); api('reveal', 'checkpoints'); } }, icon('folder'), h('span', { class: 'grow name' }, 'Show checkpoints folder')));
  popover($('#btn-model'), rows);
}
async function renameModel(m) {
  closePopovers(); const v = await promptDialog('Rename model', m.alias || m.label || m.file.replace('.pt', ''), 'Just a nickname. Leave it empty to go back to the original name.');
  if (v == null) return; await api('rename_model', m.file, v.trim()); await refreshState(); toast(v.trim() ? 'Renamed to ' + v.trim() : 'Name reset');
}
async function chooseModel(file) {
  closePopovers(); if (S.busy) return toast('Wait for Ovid to finish first', 'bad');
  $('#model-dot').className = 'dot busy'; $('#model-label').textContent = 'Loading ' + modelName(file) + '…'; $('#loadbar').classList.add('on'); $('#btn-model').classList.add('loading');
  const r = await api('load_model', file);
  if (r.error) { toast(r.error, 'bad'); } else { toast(`Loaded ${modelName(file)} on ${r.device}`); }
  $('#loadbar').classList.remove('on'); $('#btn-model').classList.remove('loading'); await refreshState(); renderThread();
}
function confirmDialog(title, text, ok = 'OK') {
  return new Promise(res => { const close = v => { $('#modal-root').replaceChildren(); res(v); };
    $('#modal-root').replaceChildren(h('div', { class: 'scrim', onmousedown: e => { if (e.target.classList.contains('scrim')) close(false); } },
      h('div', { class: 'modal', style: 'width:min(420px,90vw)' }, h('div', { class: 'modal-head' }, h('h2', {}, title)),
        h('div', { class: 'modal-body' }, h('p', { style: 'margin:0 0 12px;color:var(--text-2)' }, text), h('div', { style: 'display:flex;gap:8px;justify-content:flex-end' }, h('button', { class: 'btn', onclick: () => close(false) }, 'Cancel'), h('button', { class: 'btn primary', onclick: () => close(true) }, ok)))))); }); }
function promptDialog(title, value, hint = '') {
  return new Promise(res => { const close = v => { $('#modal-root').replaceChildren(); res(v); }; const inp = h('input', { class: 'inp', value }); inp.addEventListener('keydown', e => { if (e.key === 'Enter') close(inp.value); if (e.key === 'Escape') close(null); });
    $('#modal-root').replaceChildren(h('div', { class: 'scrim', onmousedown: e => { if (e.target.classList.contains('scrim')) close(null); } }, h('div', { class: 'modal', style: 'width:min(420px,90vw)' }, h('div', { class: 'modal-head' }, h('h2', {}, title)),
      h('div', { class: 'modal-body' }, hint ? h('small', { style: 'color:var(--text-3)' }, hint) : null, inp, h('div', { style: 'display:flex;gap:8px;justify-content:flex-end;margin-top:10px' }, h('button', { class: 'btn', onclick: () => close(null) }, 'Cancel'), h('button', { class: 'btn primary', onclick: () => close(inp.value) }, 'Save')))))); setTimeout(() => { inp.focus(); inp.select(); }, 30); }); }

// ---------------------------------------------------------------- reusable form controls
function toggle(on, onchange) { const b = h('button', { class: 'switch' + (on ? ' on' : ''), role: 'switch', 'aria-checked': on, onclick: () => { b.classList.toggle('on'); b.setAttribute('aria-checked', b.classList.contains('on')); onchange(b.classList.contains('on')); } }); return b; }
function slider(min, max, step, value, onchange, fmt = v => v) {
  const out = h('output', {}, fmt(value)); const r = h('input', { type: 'range', min, max, step, value }); r.value = value;
  r.addEventListener('input', () => { out.textContent = fmt(+r.value); }); r.addEventListener('change', () => onchange(+r.value)); return h('div', { class: 'range' }, r, out);
}
function seg(options, value, onchange) {
  const box = h('div', { class: 'seg' }); options.forEach(([v, label, ic]) => { const b = h('button', { class: v === value ? 'on' : '', onclick: () => { $$('button', box).forEach(x => x.classList.remove('on')); b.classList.add('on'); onchange(v); } }, ic ? icon(ic) : null, label); box.append(b); }); return box;
}
function setRow(label, hint, control) { return h('div', { class: 'row-set' }, h('div', { class: 'l' }, h('b', {}, label), hint ? h('small', {}, hint) : null), control); }
function selectEl(options, value, onchange, cls = 'inp') { const s = h('select', { class: cls }); options.forEach(([v, l]) => { const o = h('option', { value: v }, l); if (v === value) o.selected = true; s.append(o); }); s.addEventListener('change', () => onchange(s.value)); return s; }

// ---------------------------------------------------------------- views
function showView(v) {
  S.view = v; $$('.view').forEach(el => el.classList.toggle('hidden', el.id !== 'view-' + v));
  $$('#nav button').forEach(b => b.classList.toggle('active', b.dataset.view === v));
  if (v === 'train') renderTrain(); if (v === 'library') renderLibrary(); if (v === 'gallery') renderGallery(); paintTop();
}

async function refreshState() {
  const st = await api('state'); S.settings = st.settings; S.models = st.models; S.chats = st.chats; S.loaded = st.loaded; S.stage = st.stage;
  S.device = st.device; S.nativeTTS = st.native_tts; S.demo = st.demo; S.data = st.data; S.titles = Object.fromEntries(S.chats.map(c => [c.id, c.title])); applyTheme(); applyPrefs(); paintTop(); renderChatList(); return st;
}

// ---------------------------------------------------------------- start up
async function boot() {
  paintIcons(); await bridgeReady();
  $('#logo').append(icon('leaf')); $('#btn-collapse').append(icon('sidebar')); $('#btn-expand').append(icon('sidebar')); $('#btn-settings').append(icon('sliders'));
  $('#btn-autospeak').append(icon('speaker')); $('#btn-export').append(icon('download')); $('#btn-gen').append(icon('sliders')); $('#to-bottom').append(icon('down'));
  $('#btn-settings').replaceChildren(icon('info')); $('#btn-settings').title = 'Settings';
  await refreshState(); renderThread(); endSplash();
  $('#btn-new').onclick = newChat; $('#btn-theme').onclick = cycleTheme; $('#btn-settings').onclick = () => openSettings();
  $('#btn-gen').onclick = () => openSettings('chat'); $('#btn-model').onclick = e => { e.stopPropagation(); openModelMenu(); };
  $('#btn-collapse').onclick = () => $('#app').classList.add('collapsed'); $('#btn-expand').onclick = () => $('#app').classList.remove('collapsed');
  $('#chip-deep').onclick = () => { if (S.stage !== 'qwen' && !S.settings.deep_think) return toast('Deep think needs a Qwen model. Pick one from the model menu.', 'bad'); setSetting({ deep_think: !S.settings.deep_think }).then(updateComposer); toast(S.settings.deep_think ? 'Deep think off' : 'Deep think on: Ovid will plan, then write a long answer'); };
  $('#chip-library').onclick = () => setSetting({ library: !S.settings.library });
  $('#btn-autospeak').onclick = () => { setSetting({ auto_speak: !S.settings.auto_speak }); toast(S.settings.auto_speak ? 'Answers will be read aloud' : 'Auto-read off'); };
  $('#btn-export').onclick = async () => { if (!S.chat) return toast('Nothing to export yet', 'bad'); const r = await api('export_chat', S.chat.id); toast(r.error || 'Saved to ' + r.path); };
  $('#btn-send').onclick = () => (S.busy ? stopGen() : send()); $('#chat-search').addEventListener('input', e => { S.search = e.target.value; renderChatList(); });
  $('#to-bottom').onclick = () => scrollDown();
  $('#scroller').addEventListener('scroll', () => $('#to-bottom').classList.toggle('hidden', stuck()));
  $('#top-title').onclick = async () => { if (!S.chat) return; const t = await promptDialog('Rename chat', S.chat.title); if (t != null) { await api('rename_chat', S.chat.id, t); S.chat = await api('chat', S.chat.id); await refreshChats(); paintTop(); } };
  $$('#nav button').forEach(b => b.onclick = () => showView(b.dataset.view));
  const input = $('#input'); input.addEventListener('input', autoGrow);
  input.addEventListener('keydown', e => { if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) { e.preventDefault(); S.busy ? null : send(); } });
  document.addEventListener('keydown', e => {
    const mod = e.metaKey || e.ctrlKey;
    if (e.key === 'Escape') { if (S.busy) stopGen(); closePopovers(); if ($('#modal-root').children.length) $('#modal-root').replaceChildren(); }
    if (mod && e.key.toLowerCase() === 'k') { e.preventDefault(); newChat(); }
    if (mod && (e.key === '=' || e.key === '+')) { e.preventDefault(); setSetting({ zoom: clamp(Math.round(((+S.settings.zoom || 1) + 0.1) * 100) / 100, 0.8, 1.5) }); }
    if (mod && e.key === '-') { e.preventDefault(); setSetting({ zoom: clamp(Math.round(((+S.settings.zoom || 1) - 0.1) * 100) / 100, 0.8, 1.5) }); }
    if (mod && e.key === '0') { e.preventDefault(); setSetting({ zoom: 1 }); }
    if (mod && e.key.toLowerCase() === 'b') { e.preventDefault(); $('#app').classList.toggle('collapsed'); }
    if (mod && e.key === ',') { e.preventDefault(); openSettings(); }
    if (mod && /^[1-4]$/.test(e.key)) { e.preventDefault(); showView(['chat', 'gallery', 'train', 'library'][+e.key - 1]); }
    if ((e.key === '?' || (mod && e.key === '/')) && !/INPUT|TEXTAREA|SELECT/.test((document.activeElement || {}).tagName || '')) { e.preventDefault(); openShortcuts(); }
    if (e.key === '/' && document.activeElement === document.body && S.view === 'chat') { e.preventDefault(); input.focus(); }
  });
  const ci = h('button', { class: 'chip', id: 'chip-image', title: 'Make an image instead of a text answer', onclick: () => { S.imageMode = !S.imageMode; updateComposer(); $('#input').focus(); } }, icon('image'), 'Image');
  $('#btn-send').before(ci);
  addMicButton(); autoGrow(); input.focus();
}
window.addEventListener('DOMContentLoaded', boot);

/* ======================================================================== Part 2: Train + Library */

// ---------------------------------------------------------------- training view
const TP_DEFAULT = { mode: 'chat', preset: 'medium', pretrain_steps: 6000, sft_steps: 2500, lr: 0.001, batch_size: 32, grad_accum: 1, warmup: 0.03,
  device: 'auto', precision: 'auto', block_size: 0, eval_every: 500, eval_every_chat: 250, log_every: 50, seed: 1337, max_minutes: 0, replicas: 1, sync_every: 50,
  avg_params_only: false, resume: false, from_sft: false, skip_prepare: false, library: true, library_holdout: 0.1, sft_holdout: 0 };
const QP_DEFAULT = { base: 'Qwen/Qwen2.5-1.5B-Instruct', name: '', steps: 400, lr: 0.0002, warmup: 0.05, batch_size: 2, grad_accum: 8, max_len: 640, rank: 16, alpha: 32, dropout: 0.05,
  targets: 'all', eval_every: 100, log_every: 10, val_frac: 0.05, seed: 1337, max_minutes: 0, device: 'auto', precision: 'auto', grad_checkpoint: false, library: true,
  library_holdout: 0.1, dialogue: false, rebuild_data: false, from_adapter: '', max_repeats: 4 };
const T = { opts: null, family: localStorage.getItem('ovid.family') || 'scratch', qp: Object.assign({}, QP_DEFAULT, JSON.parse(localStorage.getItem('ovid.qp') || '{}')), tp: Object.assign({}, TP_DEFAULT, JSON.parse(localStorage.getItem('ovid.tp') || '{}')), job: null, pts: [], evs: [], lines: 0, runs: [], viewRun: null, timer: null, previewTimer: null };

const PS = () => (T.family === 'qwen' ? T.qp : T.tp), PD = () => (T.family === 'qwen' ? QP_DEFAULT : TP_DEFAULT);
function tnum(key, label, hint, o = {}) {
  const inp = h('input', { class: 'inp num', type: 'number', step: o.step || 'any', min: o.min, max: o.max, value: PS()[key], style: 'width:100%;text-align:left' });
  inp.addEventListener('change', () => { const v = parseFloat(inp.value); PS()[key] = Number.isFinite(v) ? v : PD()[key]; inp.value = PS()[key]; saveTP(); });
  return h('div', { class: 'field' }, h('label', {}, label), inp, hint ? h('small', {}, hint) : null);
}
function tcheck(key, label, hint) { return h('div', { class: 'check' }, h('div', { class: 'l' }, h('b', {}, label), h('small', {}, hint)), toggle(!!PS()[key], v => { PS()[key] = v; saveTP(); })); }
function trainParams(extra) { return T.family === 'qwen' ? Object.assign({}, T.qp, { mode: 'qwen_train' }, extra) : Object.assign({}, T.tp, extra); }
function saveTP() { localStorage.setItem('ovid.tp', JSON.stringify(T.tp)); localStorage.setItem('ovid.qp', JSON.stringify(T.qp)); localStorage.setItem('ovid.family', T.family); clearTimeout(T.previewTimer); T.previewTimer = setTimeout(paintPreview, 120); }
async function paintPreview() {
  const box = $('#cmd-preview'); if (!box) return; const r = await api('train_preview', trainParams({}));
  box.textContent = r.error ? '⚠ ' + r.error : r.commands.join('\n'); box.style.color = r.error ? 'var(--bad)' : '';
}
const fmtMin = m => m == null ? '–' : m < 1 ? '<1 min' : m < 90 ? Math.round(m) + ' min' : (m / 60).toFixed(1) + ' h';
const fmtDate = ts => new Date(ts * 1000).toLocaleString([], { month: 'short', day: 'numeric', hour: 'numeric', minute: '2-digit' });

async function renderTrain() {
  const root = $('#train-root');
  if (!T.opts) { T.opts = await api('train_options'); }
  if (!T.runs.length) T.runs = await api('train_runs');
  T.opts.data = (await api('train_options')).data;
  const o = T.opts, tp = T.tp, d = o.data, busy = T.job && T.job.status === 'running', mode = tp.mode;
  const wantPre = mode === 'pretrain' || mode === 'both', wantChat = mode === 'chat' || mode === 'both';
  const stepCard = (ok, title, sub, btn) => h('div', { class: 'step' }, h('span', { class: 'dot' + (ok ? ' on' : '') }), h('div', { class: 'grow' }, h('div', { class: 's' }, title), h('small', {}, sub)), btn);
  const jobBtn = (m, label) => h('button', { class: 'btn', disabled: busy, onclick: () => startJob({ mode: m }) }, label);

  const familyCard = h('div', { class: 'card' }, h('h3', {}, icon('cpu'), 'What do you want to train?'),
    seg([['scratch', 'Ovid-GPT, from scratch'], ['qwen', 'Qwen, fine-tuned']], T.family, v => { T.family = v; saveTP(); renderTrain(); }),
    h('p', { class: 'sub', style: 'margin-top:10px' }, T.family === 'qwen' ? 'Start from Qwen, a pretrained model that already writes fluently, and teach it to be Ovid with LoRA. Far better answers; the language skill is Qwen’s, the Ovid is yours.' : 'Your own GPT, every weight learned from your data. Small, quirky, fully yours.'));
  const left = T.family === 'qwen' ? qwenLeft(o, busy, familyCard) : h('div', {}, familyCard,
    h('div', { class: 'card' }, h('h3', {}, icon('db'), 'Data'), h('p', { class: 'sub' }, 'Everything is built once from public-domain texts, then reused by every model.'),
      h('div', { class: 'status-row' },
        stepCard(d.downloaded, '1 · Download', d.downloaded ? 'Texts on disk' : 'Ovid, translations, dictionaries', jobBtn('download', d.downloaded ? 'Redo' : 'Download')),
        stepCard(d.prepared, '2 · Prepare', d.prepared ? 'Tokenizer and shards ready' : 'Tokenizes everything', jobBtn('prepare', d.prepared ? 'Redo' : 'Prepare')),
        stepCard(d.library, '3 · Library', d.library ? 'Search index built' : 'Optional, for lookups', jobBtn('library', d.library ? 'Rebuild' : 'Build')))),

    h('div', { class: 'card' }, h('h3', {}, icon('cpu'), 'Model'), h('p', { class: 'sub' }, 'Size decides quality and training time. The tokenizer is shared by all sizes.'),
      h('div', { class: 'presets' }, o.presets.map(p => h('button', { class: 'preset' + (tp.preset === p.name ? ' on' : ''), onclick: () => { tp.preset = p.name; saveTP(); renderTrain(); } },
        h('b', {}, p.name), h('div', { class: 'p' }, p.params_m, h('small', {}, ' M')), h('small', {}, `${p.layers} layers · ${p.heads} heads`), h('br'), h('small', {}, `width ${p.width} · context ${p.context}`))))),

    h('div', { class: 'card' }, h('h3', {}, icon('bolt'), 'What to train'),
      seg([['chat', 'Chat fine-tune'], ['pretrain', 'Pretrain'], ['both', 'Pretrain + chat']], mode, v => { tp.mode = v; saveTP(); renderTrain(); }),
      h('p', { class: 'sub', style: 'margin-top:10px' }, { chat: 'Teaches an existing pre-trained model to converse (stage 2). Quick, and the one to repeat.', pretrain: 'Learns the language from scratch on all the texts (stage 1). The long one.', both: 'Both stages back to back.' }[mode]),
      h('div', { class: 'fields' },
        wantPre ? tnum('pretrain_steps', 'Pretrain steps', 'Each step is one batch of text.', { min: 1, step: 100 }) : null,
        wantPre ? tnum('eval_every', 'Check progress every', 'steps (measures validation loss)', { min: 1 }) : null,
        wantChat ? tnum('sft_steps', 'Chat steps', 'Fine-tuning steps.', { min: 1, step: 50 }) : null,
        wantChat ? tnum('eval_every_chat', 'Check progress every', 'steps in chat stage', { min: 1 }) : null),
      wantChat ? h('div', { style: 'margin-top:6px' }, tcheck('library', 'Teach it to use the library', 'Adds examples that quote retrieved poems and your notes.'),
        tcheck('from_sft', 'Continue from the current chat model', 'Instead of restarting from the pre-trained weights.'),
        tcheck('skip_prepare', 'Skip rebuilding the chat data', 'Faster if nothing changed since last time.')) : null,
      wantPre ? tcheck('resume', 'Resume the last pre-training run', 'Continue where a stopped run left off.') : null),

    h('div', { class: 'card' }, h('h3', {}, icon('sliders'), 'Parameters'), h('p', { class: 'sub' }, 'Defaults are tuned already. Change these if you know why.'),
      h('div', { class: 'fields' },
        tnum('lr', 'Learning rate', 'Peak. Lower for fine-tuning (about 0.0003).', { min: 0, step: 0.0001 }),
        tnum('warmup', 'Warmup', 'Fraction of steps spent ramping up.', { min: 0, max: 0.5, step: 0.01 }),
        tnum('batch_size', 'Batch size', 'Sequences per step. Lower it if memory runs out.', { min: 1, step: 1 }),
        tnum('grad_accum', 'Gradient accumulation', 'Mini-batches added up per step.', { min: 1, step: 1 }),
        tnum('block_size', 'Context length', '0 = the preset’s default.', { min: 0, step: 32 }),
        tnum('seed', 'Seed', 'Same seed, same run.', { min: 0, step: 1 }),
        tnum('max_minutes', 'Time limit (minutes)', '0 = no limit. Saves when time is up.', { min: 0, step: 1 }),
        tnum('log_every', 'Log every', 'steps.', { min: 1 }),
        h('div', { class: 'field' }, h('label', {}, 'Device'), selectEl(o.devices.map(x => [x, x === 'auto' ? `Auto (${o.current_device})` : x]), tp.device, v => { tp.device = v; saveTP(); }), h('small', {}, 'mps is the Apple GPU.')),
        h('div', { class: 'field' }, h('label', {}, 'Precision'), selectEl([['auto', 'Auto'], ['fp32', 'fp32 (exact)'], ['bf16', 'bf16'], ['fp16', 'fp16']], tp.precision, v => { tp.precision = v; saveTP(); }), h('small', {}, 'Auto picks what your device handles best.')),
        wantChat ? tnum('library_holdout', 'Library holdout', 'Share of library entries kept unseen for evaluation.', { min: 0, max: 0.5, step: 0.05 }) : null,
        wantChat ? tnum('sft_holdout', 'Chat validation split', 'Share of chat examples kept for validation.', { min: 0, max: 0.5, step: 0.05 }) : null,
        tnum('replicas', 'Replicas', 'Averaged copies for extra parallelism (advanced).', { min: 1, max: 8, step: 1 }),
        tp.replicas > 1 ? tnum('sync_every', 'Sync every', 'steps between averaging.', { min: 1 }) : null,
        tp.replicas > 1 ? h('div', { class: 'full' }, tcheck('avg_params_only', 'Average parameters only', 'Skip optimizer state when syncing.')) : null),
      h('button', { class: 'btn ghost', style: 'margin-top:10px', onclick: () => { T.tp = Object.assign({}, TP_DEFAULT, { mode: tp.mode, preset: tp.preset }); saveTP(); renderTrain(); } }, 'Reset to defaults')),

    h('div', { class: 'card' }, h('h3', {}, icon('play'), 'Ready'), h('p', { class: 'sub' }, 'This is exactly what will run:'), h('pre', { class: 'cmd', id: 'cmd-preview' }, '…'),
      h('div', { class: 'runbar' }, busy ? h('button', { class: 'btn danger big', onclick: stopJob }, icon('stop'), 'Stop training') : h('button', { class: 'btn primary big', onclick: () => startJob({}) }, icon('play'), mode === 'both' ? 'Start pretraining + chat' : mode === 'pretrain' ? 'Start pretraining' : 'Start chat training'),
        h('span', { class: 'grow' }), o.demo ? h('span', { class: 'badge accent', style: 'align-self:center' }, 'demo mode') : null)));

  const right = h('div', {}, h('div', { class: 'card', id: 'live-card' }), h('div', { class: 'card' }, h('h3', {}, icon('chart'), 'Past runs'), h('div', { id: 'runs-list' })));
  root.replaceChildren(h('div', { class: 'page' }, h('div', { class: 'page-head' }, h('div', {}, h('h1', {}, 'Train'), h('p', {}, 'Train a new Ovid or fine-tune an existing one. Runs here, on this computer; it is safe to leave this tab.')),
    h('button', { class: 'btn', onclick: () => api('reveal', 'checkpoints') }, icon('folder'), 'Checkpoints')), h('div', { class: 'grid2' }, left, right)));
  paintPreview(); paintRuns(); paintLive();
  if (!T.job) { const s = await api('train_poll'); if (s) { T.job = s; T.pts = s.points; T.evs = s.evals; T.lines = s.n_lines; T.logbuf = s.lines; paintLive(); if (s.status === 'running') trainLoop(); } }
}

async function startJob(extra) {
  const p = trainParams(extra);
  const r = await api('train_start', p); if (r.error) return toast(r.error, 'bad');
  T.job = null; T.pts = []; T.evs = []; T.lines = 0; T.logbuf = []; T.viewRun = null; toast('Training started'); trainLoop(); await sleep(150); renderTrain();
}
async function stopJob() { await api('train_stop'); toast('Stopping…'); }
function trainLoop() {
  if (T.timer) return;
  T.timer = setInterval(async () => {
    let s = await api('train_poll', T.job ? T.job.id : '', T.pts.length, T.evs.length, T.lines);
    if (!s) return;
    if (!T.job || T.job.id !== s.id) { T.pts = []; T.evs = []; T.lines = 0; T.logbuf = []; s = await api('train_poll', s.id, 0, 0, 0); }
    T.pts = T.pts.concat(s.points); T.evs = T.evs.concat(s.evals);
    T.job = s; T.lines = s.n_lines; T.logbuf = (T.logbuf || []).concat(s.lines).slice(-400);
    if (S.view === 'train') paintLive();
    if (s.status !== 'running') {
      clearInterval(T.timer); T.timer = null; T.runs = await api('train_runs'); await refreshState();
      if (S.view === 'train') { renderTrain(); }
      toast(s.status === 'done' ? 'Training finished 🎉' : s.status === 'stopped' ? 'Training stopped' : 'Training failed — see the log', s.status === 'failed' ? 'bad' : '');
    }
  }, 700);
}

function qwenLeft(o, busy, familyCard) {
  const q = o.qwen, qp = T.qp; const base = q.bases.find(b => b.id === qp.base);
  const dl = () => startJob({ mode: 'qwen_download', base: qp.base });
  const cached = base ? base.cached : true;
  const baseCards = q.bases.map(b => h('button', { class: 'preset' + (qp.base === b.id ? ' on' : ''), onclick: () => { qp.base = b.id; saveTP(); renderTrain(); } },
    h('b', {}, b.label), h('div', { class: 'p' }, b.billions, h('small', {}, ' B')), h('small', {}, b.license), h('br'),
    h('small', { style: b.cached ? 'color:var(--good)' : '' }, b.cached ? '✓ downloaded' : `${b.gb} GB to download`)));
  const custom = h('input', { class: 'inp', style: 'width:100%', placeholder: 'or any Hugging Face model id / local folder', value: base ? '' : qp.base });
  custom.addEventListener('change', () => { if (custom.value.trim()) { qp.base = custom.value.trim(); saveTP(); renderTrain(); } });
  const adapters = [['', 'Start fresh from the base model'], ...q.adapters.filter(a => !a.endsWith('_prev')).map(a => [a, 'Keep training ' + a])];
  return h('div', {}, familyCard,
    !q.installed ? h('div', { class: 'card' }, h('div', { class: 'notice' }, h('b', {}, 'One install first. '), 'Run this in your terminal, then reopen this tab:', h('pre', { class: 'cmd' }, 'pip install transformers peft'))) : null,
    h('div', { class: 'card' }, h('h3', {}, icon('cpu'), 'Base model'), h('p', { class: 'sub' }, 'Bigger answers better but needs more memory. 0.5B fits an 8 GB Mac, 1.5B is comfortable on 16 GB+, 3B wants 32 GB+. It is downloaded once from Hugging Face, then everything runs offline.'),
      h('div', { class: 'presets', style: 'grid-template-columns:repeat(3,1fr)' }, baseCards), h('div', { style: 'margin-top:10px' }, custom),
      !cached ? h('div', { class: 'runbar' }, h('button', { class: 'btn primary', disabled: busy || !q.installed, onclick: dl }, icon('download'), `Download ${base ? base.label : 'model'}${base ? ` (${base.gb} GB)` : ''}`)) : null),
    h('div', { class: 'card' }, h('h3', {}, icon('bolt'), 'What it learns'), h('p', { class: 'sub' }, 'The same Ovid conversations, myths and Latin as the from-scratch model, in Qwen’s chat format.'),
      tcheck('library', 'Answer from the library', 'Teaches it to use a retrieved poem, myth or your own note, and to ignore an irrelevant one.'),
      tcheck('dialogue', 'Include short novel dialogue', 'Off is better: those lines are what made the small model answer in one sentence.'),
      h('div', { class: 'fields', style: 'margin-top:8px' },
        h('div', { class: 'field' }, h('label', {}, 'Start from'), selectEl(adapters, qp.from_adapter, v => { qp.from_adapter = v; saveTP(); })),
        h('div', { class: 'field' }, h('label', {}, 'Save as'), (() => { const i = h('input', { class: 'inp', style: 'width:100%', placeholder: 'default: ' + (base ? base.id.split('/')[1].toLowerCase() : 'qwen') + '-ovid', value: qp.name }); i.addEventListener('change', () => { qp.name = i.value.trim(); saveTP(); }); return i; })(), h('small', {}, 'The previous version is kept as _prev.')))),
    h('div', { class: 'card' }, h('h3', {}, icon('sliders'), 'Parameters'), h('p', { class: 'sub' }, 'LoRA trains small add-on matrices and leaves Qwen untouched, so it is fast and safe.'),
      h('div', { class: 'fields' },
        tnum('steps', 'Steps', 'Each step sees batch × accumulation examples. 300–600 is a good start.', { min: 1, step: 50 }),
        tnum('lr', 'Learning rate', 'LoRA likes higher rates than full training.', { min: 0, step: 0.0001 }),
        tnum('rank', 'LoRA rank', 'Capacity of the add-on. 8–32 typical.', { min: 1, step: 1 }),
        tnum('alpha', 'LoRA alpha', 'Strength. Usually 2 × rank.', { min: 1 }),
        tnum('dropout', 'LoRA dropout', 'Regularisation.', { min: 0, max: 0.5, step: 0.01 }),
        h('div', { class: 'field' }, h('label', {}, 'Layers to adapt'), selectEl([['all', 'Everything (best)'], ['attention', 'Attention only (smaller)']], qp.targets, v => { qp.targets = v; saveTP(); }), h('small', {}, 'Attention-only is lighter on memory.')),
        tnum('batch_size', 'Batch size', 'Lower it if memory runs out.', { min: 1, step: 1 }),
        tnum('grad_accum', 'Gradient accumulation', 'Examples per step = batch × this.', { min: 1, step: 1 }),
        tnum('max_len', 'Longest example (tokens)', 'Longer ones are skipped.', { min: 64, step: 64 }),
        tnum('warmup', 'Warmup', 'Fraction of steps ramping up.', { min: 0, max: 0.5, step: 0.01 }),
        tnum('eval_every', 'Check progress every', 'steps. The newest version is saved each time.', { min: 1 }),
        tnum('val_frac', 'Validation split', 'Share of conversations held out.', { min: 0.01, max: 0.4, step: 0.01 }),
        tnum('max_minutes', 'Time limit (minutes)', '0 = no limit.', { min: 0 }),
        tnum('seed', 'Seed', '', { min: 0 }),
        tnum('max_repeats', 'Max repeats per answer', 'Shows no answer more than this many times on average, so canned lines are not memorised. 0 = off.', { min: 0, step: 1 }),
        h('div', { class: 'field' }, h('label', {}, 'Device'), selectEl(o.devices.map(x => [x, x === 'auto' ? `Auto (${o.current_device})` : x]), qp.device, v => { qp.device = v; saveTP(); }), h('small', {}, 'mps is the Apple GPU.')),
        h('div', { class: 'field' }, h('label', {}, 'Precision'), selectEl([['auto', 'Auto'], ['bf16', 'bf16 (small, fast)'], ['fp32', 'fp32 (exact, 2× memory)']], qp.precision, v => { qp.precision = v; saveTP(); }), h('small', {}, 'Auto: bf16 on a GPU, fp32 on CPU.'))),
      tcheck('grad_checkpoint', 'Save memory (gradient checkpointing)', 'Slower by about a third, uses far less memory. Turn on if you run out.'),
      tcheck('rebuild_data', 'Rebuild the training conversations', 'Normally cached. Turn on after editing your library notes.'),
      h('button', { class: 'btn ghost', style: 'margin-top:10px', onclick: () => { T.qp = Object.assign({}, QP_DEFAULT, { base: qp.base }); saveTP(); renderTrain(); } }, 'Reset to defaults')),
    h('div', { class: 'card' }, h('h3', {}, icon('play'), 'Ready'), h('p', { class: 'sub' }, 'This is exactly what will run:'), h('pre', { class: 'cmd', id: 'cmd-preview' }, '…'),
      h('div', { class: 'runbar' }, busy ? h('button', { class: 'btn danger big', onclick: stopJob }, icon('stop'), 'Stop (saves progress)') : h('button', { class: 'btn primary big', disabled: !q.installed || (!cached && !o.demo), onclick: () => startJob({}) }, icon('play'), 'Start fine-tuning'),
        h('span', { class: 'grow' }), o.demo ? h('span', { class: 'badge accent', style: 'align-self:center' }, 'demo mode') : null)));
}

function paintLive() {
  const card = $('#live-card'); if (!card) return;
  const run = T.viewRun, j = run || T.job;
  if (!j) { card.replaceChildren(h('h3', {}, icon('chart'), 'Live training'), h('div', { class: 'empty-state' }, 'Nothing is running.', h('br'), 'Pick a size, press Start, and watch the loss fall.')); return; }
  const pts = run ? run.points : T.pts, evs = run ? run.evals : T.evs, status = j.status;
  const last = pts[pts.length - 1] || {}; const step = run ? (last.step || 0) : j.step, total = run ? (last.total || 0) : j.total;
  const pct = total ? clamp(step / total * 100, 0, 100) : 0;
  const lines = run ? run.log : (T.logbuf || []);
  const finalv = j.final || {};
  const badge = { running: ['accent', 'running'], done: ['', 'finished'], failed: ['bad', 'failed'], stopped: ['', 'stopped'] }[status] || ['', status];
  const kp = (l, v) => h('div', { class: 'kpi' }, h('small', {}, l), h('b', {}, v));
  card.replaceChildren(
    h('h3', {}, icon('chart'), run ? run.title : (j.title || 'Training'), h('span', { class: 'badge ' + badge[0], style: 'margin-left:auto' }, badge[1])),
    h('p', { class: 'sub' }, run ? `${fmtDate(run.started)} · ${run.preset || ''}` : (j.info ? `${j.stage || ''} · ${j.info}` : 'Starting…') + (j.n_cmds > 1 ? ` · part ${j.cmd_index + 1} of ${j.n_cmds}` : '')),
    h('div', { class: 'progress' + (status === 'running' ? ' run' : '') }, h('i', { style: `width:${pct}%` })),
    h('div', { class: 'sub', style: 'display:flex;justify-content:space-between;color:var(--text-3);font-size:12px' }, h('span', {}, total ? `step ${step.toLocaleString()} of ${total.toLocaleString()}` : ''), h('span', {}, run ? '' : (j.eta != null ? 'about ' + fmtMin(j.eta) + ' left' : ''))),
    h('div', { class: 'kpis' }, kp('Loss', last.loss != null ? (+last.loss).toFixed(3) : '–'), kp('Validation', (run ? finalv.val : j.val) != null ? (+(run ? finalv.val : j.val)).toFixed(3) : '–'),
      kp('Speed', last.tps ? Math.round(last.tps).toLocaleString() + ' tok/s' : '–'), kp('Learning rate', last.lr != null ? (+last.lr).toExponential(1) : '–'), kp('Elapsed', fmtMin(last.min)), kp('Device', j.device || T.opts.current_device)),
    h('div', { class: 'chart-wrap' }, h('canvas', { id: 'chart' }), h('div', { class: 'chart-tip hidden', id: 'chart-tip' })),
    h('div', { class: 'legend' }, h('span', {}, h('i', { style: 'background:var(--accent)' }), 'training loss'), h('span', {}, h('i', { style: 'background:var(--gold)' }), 'validation loss')),
    h('div', { class: 'log', id: 'log' }, lines.map(l => h('div', { class: /error|Traceback|exit code|failed/i.test(l) ? 'err' : /^\$|FINAL|===/.test(l) ? 'hl' : '' }, l))));
  const lg = $('#log'); lg.scrollTop = lg.scrollHeight; drawChart(pts, evs);
}

function cssVar(n) { return getComputedStyle(document.documentElement).getPropertyValue(n).trim(); }
function drawChart(pts, evs) {
  const cv = $('#chart'); if (!cv) return; const dpr = devicePixelRatio || 1, W = cv.clientWidth, H = cv.clientHeight; cv.width = W * dpr; cv.height = H * dpr;
  const g = cv.getContext('2d'); g.scale(dpr, dpr); g.clearRect(0, 0, W, H);
  const ink = cssVar('--text-3') || '#888', line = cssVar('--border') || '#ddd', acc = cssVar('--accent') || '#c0562d', gold = cssVar('--gold') || '#b8893b';
  const L = 42, R = 10, Tp = 8, B = 22, pw = W - L - R, ph = H - Tp - B;
  const series = pts.filter(p => p.loss != null).map(p => ({ s: p.stage + p.step, x: p.step, y: p.loss, st: p.stage }));
  if (series.length < 2) { g.fillStyle = ink; g.font = '12px system-ui'; g.textAlign = 'center'; g.fillText('The curve appears after the first few steps…', W / 2, H / 2); return; }
  const stages = [...new Set(pts.map(p => p.stage))]; const offs = {}; let acc0 = 0;
  for (const st of stages) { offs[st] = acc0; acc0 += Math.max(...pts.filter(p => p.stage === st).map(p => p.total || p.step)); }
  const X = (st, step) => offs[st] + step; const xs = acc0 || 1;
  const ys = series.map(p => p.y).concat(evs.map(e => e.val)); const lo0 = Math.min(...ys), hi0 = Math.min(Math.max(...ys), lo0 * 6 + 1);
  const lo = Math.max(0, Math.floor(lo0 * 10) / 10 - 0.05), hi = Math.ceil(hi0 * 10) / 10 + 0.05;
  const px = v => L + v / xs * pw, py = v => Tp + (1 - (clamp(v, lo, hi) - lo) / (hi - lo)) * ph;
  g.strokeStyle = line; g.fillStyle = ink; g.font = '11px ui-monospace, monospace'; g.lineWidth = 1; g.textAlign = 'right';
  for (let i = 0; i <= 4; i++) { const v = lo + (hi - lo) * i / 4, y = py(v); g.beginPath(); g.moveTo(L, y); g.lineTo(W - R, y); g.stroke(); g.fillText(v.toFixed(2), L - 6, y + 4); }
  g.textAlign = 'center'; for (let i = 0; i <= 4; i++) g.fillText(Math.round(xs * i / 4).toLocaleString(), px(xs * i / 4), H - 6);
  if (stages.length > 1) { const x = px(offs[stages[1]]); g.setLineDash([4, 4]); g.beginPath(); g.moveTo(x, Tp); g.lineTo(x, Tp + ph); g.stroke(); g.setLineDash([]); g.textAlign = 'left'; g.fillText(stages[1], x + 5, Tp + 12); }
  const path = (arr, key, col, w, smooth) => { g.beginPath(); let ema = null; arr.forEach((p, i) => { const v = smooth ? (ema = ema == null ? p[key] : ema * 0.85 + p[key] * 0.15) : p[key]; const x = px(X(p.st, p.x)), y = py(v); i ? g.lineTo(x, y) : g.moveTo(x, y); }); g.strokeStyle = col; g.lineWidth = w; g.lineJoin = 'round'; g.stroke(); };
  g.globalAlpha = 0.28; path(series, 'y', acc, 1, false); g.globalAlpha = 1;
  const bySt = {}; series.forEach(p => (bySt[p.st] = bySt[p.st] || []).push(p)); Object.values(bySt).forEach(a => path(a, 'y', acc, 2.2, true));
  const ev = evs.map(e => ({ x: e.step, y: e.val, st: e.stage })); if (ev.length) { path(ev, 'y', gold, 2, false); ev.forEach(p => { g.beginPath(); g.arc(px(X(p.st, p.x)), py(p.y), 3.2, 0, 7); g.fillStyle = gold; g.fill(); }); }
  const tip = $('#chart-tip'); cv.onmousemove = e => { const r = cv.getBoundingClientRect(), mx = e.clientX - r.left; let best = null, bd = 1e9;
    series.forEach(p => { const d = Math.abs(px(X(p.st, p.x)) - mx); if (d < bd) { bd = d; best = p; } });
    if (best && bd < 30) { tip.classList.remove('hidden'); tip.style.left = px(X(best.st, best.x)) + 'px'; tip.style.top = py(best.y) + 'px'; tip.textContent = `step ${best.x.toLocaleString()} · loss ${best.y.toFixed(3)}`; } else tip.classList.add('hidden'); };
  cv.onmouseleave = () => tip.classList.add('hidden');
}
addEventListener('resize', () => { if (S.view === 'train') { const p = T.viewRun ? T.viewRun.points : T.pts, e = T.viewRun ? T.viewRun.evals : T.evs; drawChart(p, e); } });

function paintRuns() {
  const box = $('#runs-list'); if (!box) return; box.replaceChildren();
  if (!T.runs.length) { box.append(h('div', { class: 'empty-state' }, 'Finished runs are saved here.')); return; }
  for (const r of T.runs) {
    const del = h('button', { class: 'icon-btn sm', title: 'Delete', onclick: async e => { e.stopPropagation(); await api('train_delete_run', r.id); T.runs = await api('train_runs'); if (T.viewRun && T.viewRun.id === r.id) T.viewRun = null; paintRuns(); paintLive(); } }, icon('trash'));
    box.append(h('div', { class: 'run-item', onclick: async () => { T.viewRun = await api('train_run', r.id); paintLive(); $('#live-card').scrollIntoView({ behavior: 'smooth', block: 'start' }); } },
      h('span', { class: 'dot' + (r.status === 'done' ? ' on' : '') }), h('div', { class: 'grow' }, h('div', { class: 'name' }, r.title), h('div', { class: 'sub' }, `${fmtDate(r.started)} · ${r.status}${r.final && r.final.val != null ? ' · val ' + (+r.final.val).toFixed(2) : ''}`)), del));
  }
  if (T.viewRun) box.append(h('button', { class: 'btn ghost', style: 'margin-top:8px', onclick: () => { T.viewRun = null; paintLive(); } }, 'Back to live view'));
}

// ---------------------------------------------------------------- library view
const LB = { notes: [], q: '', editing: null };
async function renderLibrary() {
  const root = $('#library-root'); LB.notes = await api('notes'); const mine = (LB.notes.find(f => f.file === 'my_notes.txt') || { entries: [] }).entries;
  const others = LB.notes.filter(f => f.file !== 'my_notes.txt');
  const results = h('div', { id: 'lib-results' }, h('div', { class: 'empty-state' }, 'Ask a question to see what Ovid would find, and which entry he would quote.'));
  const qi = h('input', { class: 'inp', placeholder: 'e.g. Do you have lines about a storm at sea?', value: LB.q, autocomplete: 'off' });
  const run = async () => { LB.q = qi.value.trim(); if (!LB.q) return; const r = await api('lib_search', LB.q); paintResults(results, r); };
  qi.addEventListener('keydown', e => { if (e.key === 'Enter') run(); });
  const noteCard = (n, i) => h('div', { class: 'note' }, h('div', { class: 'nh' }, h('b', {}, n.title), h('span', { class: 'badge' }, n.kind), n.editable === false ? null : h('button', { class: 'icon-btn sm', title: 'Edit', onclick: () => noteEditor(n) }, icon('pencil')),
    n.editable === false ? null : h('button', { class: 'icon-btn sm', title: 'Delete', onclick: async () => { if (await confirmDialog('Delete note?', `"${n.title}"`, 'Delete')) { await api('note_delete', n.idx); renderLibrary(); } } }, icon('trash'))),
    h('div', { style: 'color:var(--text-2);font-size:13px;margin-top:5px;white-space:pre-wrap' }, n.text.length > 220 ? n.text.slice(0, 220) + '…' : n.text), n.tags ? h('div', { style: 'color:var(--text-3);font-size:11.5px;margin-top:6px' }, n.tags) : null);
  root.replaceChildren(h('div', { class: 'page' }, h('div', { class: 'page-head' }, h('div', {}, h('h1', {}, 'Library'), h('p', {}, 'Ovid looks things up here: his poems, the myth dictionary, computed facts, and notes you write yourself.')),
    h('button', { class: 'btn primary', onclick: () => noteEditor(null) }, icon('plus'), 'New note')),
    h('div', { class: 'lib-grid' },
      h('div', {}, h('div', { class: 'card', id: 'docs-card' }), h('div', { class: 'card' }, h('h3', {}, icon('search'), 'Try a question'), h('p', { class: 'sub' }, 'Highlighted = the entry Ovid would actually quote. Others were close but not good enough.'), h('div', { style: 'display:flex;gap:8px' }, qi, h('button', { class: 'btn primary', onclick: run }, 'Search')), results)),
      h('div', {}, h('div', { class: 'card' }, h('h3', {}, icon('note'), 'My notes'), h('p', { class: 'sub' }, 'Add facts or opinions. After saving, retrain with “Teach it to use the library” so the model learns to quote them; retrieval itself works immediately.'),
        mine.length ? mine.map(noteCard) : h('div', { class: 'empty-state' }, 'No notes yet. Add one: a fact, a story, an opinion.')),
        others.length ? h('div', { class: 'card' }, h('h3', {}, icon('book'), 'Built-in notes'), others.map(f => h('div', {}, h('div', { class: 'menu-label', style: 'padding-left:0' }, f.file), f.entries.map(e => noteCard(Object.assign({ editable: false }, e), 0))))) : null))));
  renderDocs(); if (LB.q) run();
}
function paintResults(box, r) {
  box.replaceChildren(); if (r.error) { box.append(h('div', { class: 'notice' }, r.error)); return; }
  if (!r.hits.length) { box.append(h('div', { class: 'empty-state' }, 'No matches. Ovid would answer from memory alone.')); return; }
  if (r.persona) box.append(h('div', { class: 'notice', style: 'margin:10px 0' }, 'This looks like a question about Ovid himself, so poem, myth and stat hits are ignored.'));
  r.hits.forEach(x => box.append(h('div', { class: 'hit' + (x.id === r.chosen ? ' used' : '') }, h('div', { class: 'hh' }, h('b', { class: 'grow' }, x.head), h('span', { class: 'badge' }, x.kind), x.id === r.chosen ? h('span', { class: 'badge accent' }, 'quoted') : null),
    h('small', { style: 'color:var(--text-3)' }, `${x.source} · score ${x.score} · coverage ${x.coverage} · matched: ${x.matched.join(', ')}`), h('pre', {}, x.body.split('\n').slice(1).join('\n').slice(0, 420)))));
  box.append(h('div', { style: 'color:var(--text-3);font-size:12px;margin-top:8px' }, `${r.total.toLocaleString()} entries searched`));
}
function noteEditor(n) {
  const v = n || { title: '', kind: 'note', tags: '', source: '', q: '', text: '' }, f = {};
  const field = (k, label, hint, area) => { const el = area ? h('textarea', { class: 'inp', rows: 6, style: 'resize:vertical' }) : h('input', { class: 'inp' }); el.value = v[k] || ''; f[k] = el; return h('div', { class: 'field', style: 'margin-bottom:12px' }, h('label', {}, label), el, hint ? h('small', {}, hint) : null); };
  const close = () => $('#modal-root').replaceChildren();
  const save = async () => { const note = { idx: n ? n.idx : null }; for (const k in f) note[k] = f[k].value; const r = await api('note_save', note); if (r.error) return toast(r.error, 'bad'); close(); toast('Note saved'); renderLibrary(); };
  const kind = selectEl([['note', 'Note'], ['fact', 'Fact'], ['opinion', 'Opinion'], ['essay', 'Essay']], v.kind, x => { f.kind.value = x; }); f.kind = { value: v.kind || 'note' };
  $('#modal-root').replaceChildren(h('div', { class: 'scrim', onmousedown: e => { if (e.target.classList.contains('scrim')) close(); } }, h('div', { class: 'modal' },
    h('div', { class: 'modal-head' }, h('h2', {}, n ? 'Edit note' : 'New note'), h('button', { class: 'icon-btn', onclick: close }, icon('x'))),
    h('div', { class: 'modal-body' }, field('title', 'Title', 'What it is about, in a few words.'), h('div', { class: 'field', style: 'margin-bottom:12px' }, h('label', {}, 'Type'), kind),
      field('text', 'What Ovid should know', 'Write it the way Ovid should say it, first person. He quotes this almost word for word.', true),
      field('tags', 'Keywords (optional)', 'Extra words that should find this note.'), field('q', 'Example question (optional)', 'A question this answers.'),
      h('div', { style: 'display:flex;gap:8px;justify-content:flex-end' }, h('button', { class: 'btn', onclick: close }, 'Cancel'), h('button', { class: 'btn primary', onclick: save }, 'Save'))))));
}

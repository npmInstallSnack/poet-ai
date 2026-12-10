/* Ovid app: settings (tabs), image gallery, lightbox, shortcuts, splash.  Loaded after app.js. */
'use strict';

// ---------------------------------------------------------------- splash
function endSplash() {
  const sp = $('#splash'); if (!sp) return;
  $('#splash-leaf').replaceChildren(icon('leaf'));
  setTimeout(() => { sp.classList.add('out'); setTimeout(() => sp.remove(), 500); }, reduced() ? 0 : 380);
}
document.addEventListener('DOMContentLoaded', () => { const l = $('#splash-leaf'); if (l) l.append(icon('leaf')); });

// ---------------------------------------------------------------- small form helpers
function txt(value, onchange, o = {}) { const i = h('input', { class: 'inp', type: o.type || 'text', placeholder: o.ph || '', value, autocomplete: 'off', spellcheck: 'false', style: `width:${o.w || 260}px` }); i.addEventListener('change', () => onchange(i.value.trim())); return i; }
function area(value, onchange, o = {}) {
  const t = h('textarea', { class: 'inp area', placeholder: o.ph || '', maxlength: o.max || 1500, rows: o.rows || 5, spellcheck: 'true' }); t.value = value || '';
  const cnt = h('small', { class: 'count' }, `${t.value.length}/${o.max || 1500}`);
  t.addEventListener('input', () => { cnt.textContent = `${t.value.length}/${o.max || 1500}`; });
  t.addEventListener('change', () => onchange(t.value.trim()));
  return h('div', { class: 'area-wrap' }, t, cnt);
}
function stack(label, hint, control) { return h('div', { class: 'stack-set' }, h('div', { class: 'l' }, h('b', {}, label), hint ? h('small', {}, hint) : null), control); }

// ---------------------------------------------------------------- settings
const TABS = [['general', 'General', 'sliders'], ['personal', 'Personalize', 'user'], ['chat', 'Chat', 'chat'], ['images', 'Images', 'image'], ['voice', 'Voice', 'speaker'], ['data', 'Data', 'folder']];
async function openSettings(tab) {
  tab = TABS.some(t => t[0] === tab) ? tab : (S.settingsTab || 'general'); S.settingsTab = tab;
  const io = await api('image_options');
  if (S.nativeTTS && !S.voices.length) S.voices = await api('voices');
  const s = S.settings, body = h('div', { class: 'tab-body' });
  const panes = {
    general: () => [
      setRow('Theme', 'System follows your computer.', seg([['system', 'System', 'system'], ['light', 'Light', 'sun'], ['dark', 'Dark', 'moon']], s.theme, v => setSetting({ theme: v }))),
      stack('Text size', 'Makes chat text bigger or smaller. Try it below.', textSize(s)),
      setRow('Reading font', 'The font Ovid’s answers are set in.', seg([['serif', 'Serif'], ['sans', 'Sans']], s.reading_font, v => setSetting({ reading_font: v }))),
      setRow('Motion', 'Reduce motion turns off typing, fading and sliding. “System” follows your computer’s accessibility setting.', seg([['system', 'System'], ['full', 'Full'], ['reduced', 'Reduced']], s.motion, v => setSetting({ motion: v }))),
      setRow('Keyboard shortcuts', 'Press ? any time.', h('button', { class: 'btn', onclick: openShortcuts }, icon('kbd'), 'Show')),
      setRow('Device', 'Applied the next time a model loads. Auto = GPU if there is one.', selectEl([['auto', 'Auto'], ['mps', 'Apple GPU (mps)'], ['cuda', 'NVIDIA (cuda)'], ['cpu', 'CPU']], s.device, v => setSetting({ device: v })))],
    personal: () => [
      stack('What should Ovid call you?', 'Used in the greeting, and Qwen models will use it in conversation.', txt(s.user_name, v => setSetting({ user_name: v.slice(0, 40) }).then(() => { if (!S.chat) renderThread(); }), { ph: 'e.g. Sam', w: 220 })),
      h('div', { class: 'notice soft' }, S.stage === 'qwen' ? 'Your Qwen model follows these.' : 'Custom instructions are followed by Qwen models. The from-scratch model is too small to follow free-form instructions, so it only uses your name in its greeting.'),
      stack('Custom instructions', 'Added on top of Ovid’s built-in persona and honesty rules. They can’t switch off the rule about not inventing quotations.', area(s.custom_chat, v => setSetting({ custom_chat: v }), { ph: 'e.g. Keep answers short. Explain Latin words when you use them. I’m in 9th grade.', rows: 6 })),
      h('div', { class: 'section' }, 'Chat titles'),
      setRow('Name chats automatically', 'Instead of copying your first message.', toggle(s.auto_title, v => setSetting({ auto_title: v }))),
      setRow('Let Qwen polish titles', 'A quick extra pass a moment after the answer. Never replaces a name you chose.', toggle(s.smart_title, v => setSetting({ smart_title: v })))],
    chat: () => [
      setRow('Temperature', 'Low: predictable. High: wild.', slider(0, 1.5, 0.05, s.temperature, v => setSetting({ temperature: v }), v => v.toFixed(2))),
      setRow('Top-k', 'Only the k likeliest words are considered.', slider(1, 200, 1, s.top_k, v => setSetting({ top_k: v }))),
      setRow('Top-p', 'Nucleus sampling.', slider(0.1, 1, 0.01, s.top_p, v => setSetting({ top_p: v }), v => v.toFixed(2))),
      setRow('Repetition penalty', 'Above 1 discourages loops. Quoting a library note ignores it.', slider(1, 1.6, 0.01, s.repetition, v => setSetting({ repetition: v }), v => v.toFixed(2))),
      setRow('Maximum answer length', 'In tokens (about 4 characters each).', slider(40, 500, 10, s.max_len, v => setSetting({ max_len: v }))),
      setRow('Memory', 'How many earlier exchanges Ovid remembers.', slider(0, 12, 1, s.memory, v => setSetting({ memory: v }))),
      setRow('Use the library', 'Look up poems, myths, stats and your notes.', toggle(s.library, v => setSetting({ library: v })))],
    images: () => imageSettings(io, s),
    voice: () => [
      setRow('Read answers aloud', 'Speak every new answer automatically.', toggle(s.auto_speak, v => setSetting({ auto_speak: v }))),
      S.nativeTTS ? setRow('Voice', 'Voices installed on this Mac.', selectEl([['', 'System default'], ...S.voices.map(v => [v.name, `${v.name} (${v.lang})`])], s.voice, v => setSetting({ voice: v }), 'inp')) : setRow('Voice', 'Uses your browser voice.', h('span', { class: 'badge' }, 'browser')),
      setRow('Speed', 'Words per minute.', slider(90, 300, 5, s.rate, v => setSetting({ rate: v }))),
      setRow('Try it', '', h('button', { class: 'btn', onclick: () => { stopSpeak(); api('speak', `Salve${s.user_name ? ', ' + s.user_name : ''}! I am Ovid. Ask me about love, exile, or the myths.`).then(r => { if (r.engine === 'browser') speechSynthesis.speak(new SpeechSynthesisUtterance(r.text)); }); } }, icon('speaker'), 'Speak'))],
    data: () => [
      setRow('Data folder', 'Chats, settings, images and training runs live in data/app/.', h('button', { class: 'btn', onclick: () => api('reveal', 'data') }, icon('folder'), 'Show')),
      setRow('Reset the look', 'Text size, font and motion back to default.', h('button', { class: 'btn', onclick: async () => { await setSetting({ text_size: 1, reading_font: 'serif', motion: 'system' }); openSettings('general'); } }, 'Reset')),
      setRow('Delete all chats', 'Cannot be undone. Your images stay in the gallery.', h('button', { class: 'btn danger', onclick: async () => { if (await confirmDialog('Delete every chat?', 'All saved conversations will be removed.', 'Delete all')) { await api('clear_chats'); S.chat = null; await refreshChats(); renderThread(); toast('All chats deleted'); } } }, icon('trash'), 'Delete'))],
  };
  body.append(...panes[tab]());
  const rail = h('div', { class: 'tab-rail', role: 'tablist' }, TABS.map(([id, label, ic]) => h('button', { class: 'tab' + (id === tab ? ' on' : ''), role: 'tab', onclick: () => openSettings(id) }, icon(ic), label)));
  const close = () => { $('#modal-root').replaceChildren(); updateComposer(); };
  const old = $('.modal.wide', $('#modal-root'));
  const modal = h('div', { class: 'modal wide' + (old ? ' still' : '') }, h('div', { class: 'modal-head' }, h('h2', {}, 'Settings'), h('button', { class: 'icon-btn', onclick: close, title: 'Close (Esc)' }, icon('x'))), h('div', { class: 'tabs-layout' }, rail, h('div', { class: 'tab-scroll' }, body)));
  $('#modal-root').replaceChildren(h('div', { class: 'scrim', onmousedown: e => { if (e.target.classList.contains('scrim')) close(); } }, modal));
}
function textSize(s) {
  const prev = h('div', { class: 'ts-prev' }, h('div', { class: 'bubble-prev user' }, 'How did you feel in Tomis?'), h('div', { class: 'bubble-prev ovid' }, 'Cold, mostly. The Black Sea freezes and so did my hopes of Rome.'));
  const out = h('output', {}, Math.round((s.text_size || 1) * 100) + '%');
  const r = h('input', { type: 'range', min: 0.85, max: 1.45, step: 0.05, value: s.text_size || 1, 'aria-label': 'Text size' });
  r.addEventListener('input', () => { document.documentElement.style.setProperty('--ts', r.value); out.textContent = Math.round(r.value * 100) + '%'; });
  r.addEventListener('change', () => setSetting({ text_size: +r.value }));
  return h('div', { class: 'ts-box' }, h('div', { class: 'range' }, h('small', {}, 'A'), r, h('big', {}, 'A'), out), prev);
}
function imageSettings(io, s) {
  const be = s.img_backend, info = io.backends.find(b => b.id === be) || io.backends[0], reopen = () => openSettings('images');
  const set = patch => async v => { await setSetting(typeof patch === 'function' ? patch(v) : patch); };
  const presets = io.presets || []; const cur = presets.find(p => p.id === s.img_preset) || presets[0] || { text: '' };
  const rows = [
    h('div', { class: 'section' }, 'Style'),
    setRow('Image style', 'Added to every prompt you send. Ovid’s default is an ancient Roman fresco.', selectEl(presets.map(p => [p.id, p.label]), s.img_preset, async v => { await setSetting({ img_preset: v }); reopen(); })),
    cur.text ? h('div', { class: 'preview-style' }, h('small', {}, 'Adds: '), cur.text) : h('div', { class: 'preview-style' }, h('small', {}, 'No extra style words. Your prompt is sent exactly as you wrote it.')),
    stack(s.img_preset === 'custom' ? 'Your style' : 'Extra style words', 'Layered on top of the style above, for every image. Example: “moody, blue hour, film grain”.', area(s.img_custom, v => setSetting({ img_custom: v.slice(0, 600) }), { ph: 'moody lighting, muted colors, no text', max: 600, rows: 3 })),
    setRow('Avoid', 'Things to keep out of the picture (when the model supports it).', txt(s.img_negative, set(v => ({ img_negative: v })), { ph: 'blurry, text, modern' })),
    setRow('“Draw me…” works', 'Also treat “draw/paint/sketch …” as an image request.', toggle(s.img_auto, v => setSetting({ img_auto: v }))),
    h('div', { class: 'section' }, 'Engine'),
    setRow('Image engine', 'Make pictures with /image …, the Image button, or “draw me …”.', selectEl(io.backends.map(b => [b.id, b.label]), be, async v => { const b = io.backends.find(x => x.id === v); await setSetting({ img_backend: v, img_model: b.model, img_url: b.url }); reopen(); }))];
  if (be === 'local') {
    const known = io.local_models.map(m => [m.id, m.label]); if (!known.some(k => k[0] === s.img_model)) known.push([s.img_model, s.img_model]);
    rows.push(setRow('Model', 'Downloads once from Hugging Face. Needs: pip install diffusers transformers accelerate safetensors.', selectEl(known, s.img_model, set(v => ({ img_model: v })))));
  }
  if (be === 'a1111' || be === 'openai') rows.push(setRow('Server address', be === 'a1111' ? 'Start AUTOMATIC1111 or Forge with --api.' : 'Any OpenAI-compatible images endpoint.', txt(s.img_url, set(v => ({ img_url: v })), { ph: info.url })));
  if (be === 'huggingface' || be === 'openai') rows.push(setRow('Model', 'The model id on that service.', txt(s.img_model, set(v => ({ img_model: v })))));
  if (be === 'huggingface' || be === 'openai') rows.push(setRow('API key', 'Stored only in data/app/ on this computer.', txt(s.img_key, set(v => ({ img_key: v })), { type: 'password', ph: 'paste a key' })));
  if (be === 'huggingface' || (be === 'openai' && !/127\.0\.0\.1|localhost/.test(s.img_url))) rows.push(h('div', { class: 'notice', style: 'margin:6px 0' }, 'With this engine, your image prompts are sent over the internet to that service. Local engines never do.'));
  rows.push(setRow('Size', 'Pixels per side. Bigger is slower.', selectEl([256, 384, 512, 768, 1024].map(n => [String(n), n + ' × ' + n]), String(s.img_size), v => setSetting({ img_size: +v }))),
    setRow('Steps', 'Auto picks a good number for the model.', slider(0, 60, 1, s.img_steps, v => setSetting({ img_steps: v }), v => v ? v : 'auto')),
    setRow('Prompt strength', 'How closely to follow the words. Turbo and FLUX models want auto.', slider(-1, 15, 0.5, s.img_guidance, v => setSetting({ img_guidance: v }), v => v < 0 ? 'auto' : v.toFixed(1))),
    setRow('Check it', '', h('button', { class: 'btn', onclick: async () => { const r = await api('image_test'); toast(r.message, r.ok ? '' : 'bad'); } }, icon('check'), 'Test')));
  return rows;
}

// ---------------------------------------------------------------- keyboard shortcuts
function openShortcuts() {
  const mod = /Mac/.test(navigator.platform) ? '⌘' : 'Ctrl';
  const rows = [['New chat', `${mod} K`], ['Chat / Images / Train / Library', `${mod} 1–4`], ['Settings', `${mod} ,`], ['Hide or show the sidebar', `${mod} B`], ['Focus the message box', '/'],
    ['Send / new line', 'Enter / Shift Enter'], ['Stop answering, close a window', 'Esc'], ['Rename a chat', 'double-click its name'], ['This list', '?']];
  const close = () => $('#modal-root').replaceChildren();
  $('#modal-root').replaceChildren(h('div', { class: 'scrim', onmousedown: e => { if (e.target.classList.contains('scrim')) close(); } }, h('div', { class: 'modal', style: 'width:min(460px,92vw)' },
    h('div', { class: 'modal-head' }, h('h2', {}, 'Keyboard shortcuts'), h('button', { class: 'icon-btn', onclick: close }, icon('x'))),
    h('div', { class: 'modal-body' }, rows.map(([a, k]) => h('div', { class: 'row-set' }, h('div', { class: 'l' }, a), h('span', { class: 'kbd' }, k)))))));
}

// ---------------------------------------------------------------- image gallery
const G = { items: [], q: '', io: null, loaded: false };
async function renderGallery() {
  const root = $('#gallery-root'); root.replaceChildren(h('div', { class: 'empty-state' }, 'Loading…'));
  G.items = await api('gallery'); G.loaded = true;
  const q = h('input', { class: 'inp', placeholder: 'Search your images by prompt', value: G.q, autocomplete: 'off' });
  const grid = h('div', { class: 'gal-grid' });
  const count = h('small', { class: 'gal-count' });
  const paint = () => {
    const f = filtered(); grid.replaceChildren(); count.textContent = `${f.length} ${f.length === 1 ? 'image' : 'images'}${G.q ? ' found' : ''}`;
    if (!f.length) { grid.replaceChildren(galleryEmpty()); return; }
    let last = '';
    f.forEach((it, n) => {
      const g = it.ts ? groupLabel(it.ts) : 'Older'; if (g !== last) { grid.append(h('div', { class: 'gal-group' }, g)); last = g; }
      const im = h('img', { alt: it.prompt, loading: 'lazy' }); const card = h('button', { class: 'gal-card', style: `--d:${Math.min(n, 12) * 35}ms`, title: it.prompt, onclick: () => lightbox(it.id, it.prompt, { list: f, index: n }) }, im, h('span', { class: 'gal-cap' }, it.prompt));
      card.append(h('span', { class: 'gal-shimmer' })); grid.append(card); lazyThumb(card, im, it.id);
    });
  };
  q.addEventListener('input', () => { G.q = q.value; paint(); });
  root.replaceChildren(h('div', { class: 'page-head' }, h('div', {}, h('h1', {}, 'Images'), h('p', {}, 'Everything you’ve made with Ovid, on this computer.')), h('div', { class: 'gal-tools' }, count, q)), grid);
  paint();
}
function filtered() { const q = G.q.toLowerCase().trim(); return G.items.filter(i => !q || (i.prompt + ' ' + (i.chat_title || '')).toLowerCase().includes(q)); }
function galleryEmpty() {
  return h('div', { class: 'gal-empty' }, h('div', { class: 'big-logo' }, icon('image')), h('h2', {}, G.q ? 'Nothing matches that.' : 'No images yet'), h('p', {}, G.q ? 'Try fewer words.' : 'Ask for one in chat: “draw me Daedalus at sunrise” or /image …'),
    G.q ? null : h('button', { class: 'btn primary', onclick: () => { S.imageMode = true; newChat(); updateComposer(); } }, icon('wand'), 'Make my first image'));
}
const thumbObs = 'IntersectionObserver' in window ? new IntersectionObserver(es => es.forEach(e => { if (e.isIntersecting) { thumbObs.unobserve(e.target); e.target._go(); } }), { rootMargin: '300px' }) : null;
function lazyThumb(card, im, id) {
  card._go = async () => { const u = await api('image', id, true); if (u) { im.src = u; im.onload = () => card.classList.add('ready'); } else card.classList.add('gone'); };
  if (thumbObs) thumbObs.observe(card); else card._go();
}

// ---------------------------------------------------------------- lightbox (with arrows, used in chat and gallery)
function lightbox(id, prompt, opt = {}) {
  if (window._lbOff) window._lbOff();
  const list = opt.list || [{ id, prompt }]; let i = opt.index || 0; const root = $('#modal-root');
  const im = h('img', { class: 'lb-img', alt: '' }), cap = h('div', { class: 'lb-cap' }), meta = h('small', { class: 'lb-meta' }), count = h('small', { class: 'lb-count' });
  const close = () => { document.removeEventListener('keydown', key, true); root.replaceChildren(); };
  const cur = () => list[i];
  async function show() {
    const it = cur(); cap.textContent = it.prompt || ''; count.textContent = list.length > 1 ? `${i + 1} / ${list.length}` : '';
    meta.textContent = [it.chat_title ? 'From “' + it.chat_title + '”' : '', it.ts ? fmtDate(it.ts) : ''].filter(Boolean).join(' · ');
    im.classList.add('loading'); const u = await loadImg(it.id); if (cur() === it) { im.src = u || ''; im.classList.remove('loading'); }
  }
  const go = d => { if (list.length < 2) return; i = (i + d + list.length) % list.length; show(); };
  function key(e) { if (e.key === 'ArrowRight') { e.preventDefault(); go(1); } else if (e.key === 'ArrowLeft') { e.preventDefault(); go(-1); } else if (e.key === 'Escape') { e.stopPropagation(); close(); } }
  document.addEventListener('keydown', key, true); window._lbOff = () => document.removeEventListener('keydown', key, true);
  const inGallery = !!opt.list;
  const acts = h('div', { class: 'lb-acts' },
    h('button', { class: 'btn', onclick: async () => { const r = await api('image_save', cur().id); toast(r.error || 'Saved to ' + r.path); } }, icon('download'), 'Save'),
    h('button', { class: 'btn', onclick: () => copyText(cur().prompt || '') }, icon('copy'), 'Copy prompt'),
    inGallery ? h('button', { class: 'btn', onclick: () => { const it = cur(); close(); S.imageMode = true; newChat(); $('#input').value = it.prompt; autoGrow(); } }, icon('wand'), 'Make another') : null,
    inGallery && cur().chat ? h('button', { class: 'btn', onclick: () => { const it = cur(); close(); openChat(it.chat); } }, icon('chat'), 'Open chat') : null,
    inGallery ? h('button', { class: 'btn danger', onclick: async () => {
      const it = cur(); if (!(await confirmDialog('Delete this image?', 'It will be removed from this computer and from its chat.', 'Delete'))) { lightbox(id, prompt, { list, index: i }); return; }
      await api('image_delete', it.id); imgCache.delete(it.id); G.items = G.items.filter(x => x.id !== it.id); list.splice(i, 1); toast('Image deleted'); if (S.view === 'gallery') renderGallery();
      if (!list.length) return close(); i = Math.min(i, list.length - 1); lightbox(list[i].id, list[i].prompt, { list, index: i });
    } }, icon('trash'), 'Delete') : null);
  const prev = list.length > 1 ? h('button', { class: 'lb-nav l', title: 'Previous (←)', onclick: e => { e.stopPropagation(); go(-1); } }, icon('chevron')) : null;
  const next = list.length > 1 ? h('button', { class: 'lb-nav r', title: 'Next (→)', onclick: e => { e.stopPropagation(); go(1); } }, icon('chevron')) : null;
  root.replaceChildren(h('div', { class: 'scrim', onmousedown: e => { if (e.target.classList.contains('scrim')) close(); } }, h('div', { class: 'lb' }, h('div', { class: 'lb-stage' }, prev, im, next), cap, h('div', { class: 'lb-foot' }, meta, count), acts)));
  show();
}

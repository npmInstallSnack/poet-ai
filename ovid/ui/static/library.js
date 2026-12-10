/* ======================================================================== Library: shelves, browsing, your note files */
Object.assign(ICONS, {
  list: '<path d="M8 6h13M8 12h13M8 18h13M3.5 6h.01M3.5 12h.01M3.5 18h.01"/>',
  feather: '<path d="M20.2 3.8a6.5 6.5 0 0 0-9.2 0L5.5 9.3a4 4 0 0 0 0 5.6L4 20.5l5.6-1.5a4 4 0 0 0 5.6 0l5.5-5.5a6.5 6.5 0 0 0-.5-9.7zM9 15l6-6"/>',
  star: '<path d="m12 3 2.7 5.6 6.1.8-4.5 4.2 1.1 6.1L12 16.7 6.6 19.7l1.1-6.1L3.2 9.4l6.1-.8z"/>',
});
const LB = { shelf: 'all', q: '', sort: 'file', view: 'list', items: [], total: 0, shelves: null, open: new Set(), test: false, tq: '', busy: 0 };
const kindHue = k => { let n = 0; for (const c of String(k)) n = (n * 31 + c.charCodeAt(0)) % 360; return ({ note: 215, fact: 160, opinion: 28, essay: 275, poem_lat: 12, poem_eng: 12, poem_pair: 12, myth: 330, stat: 190 })[k] ?? n; };
const kindLabel = k => ({ poem_lat: 'poem · Latin', poem_eng: 'poem · English', poem_pair: 'poem' })[k] || k;
const kBadge = k => h('span', { class: 'kbadge', style: `--k:hsl(${kindHue(k)} 62% var(--kl))` }, kindLabel(k));
const shelfTitle = () => { const s = LB.shelf, sh = LB.shelves; if (s === 'all') return 'Everything'; if (s.startsWith('file:')) return ((sh && sh.files.find(f => f.file === s.slice(5))) || { name: s.slice(5) }).name; if (s.startsWith('kind:')) return 'Kind: ' + s.slice(5); return ({ poems: 'Poems', myths: 'Myths', stats: 'Stats', documents: 'Documents' })[s] || s; };

async function renderLibrary() {
  const root = $('#library-root');
  if (!root.firstChild) root.replaceChildren(h('div', { class: 'page' }, h('div', { class: 'empty-state' }, 'Opening the library…')));
  const sh = await api('lib_shelves'); LB.shelves = sh;
  if (LB.shelf.startsWith('file:') && !sh.files.some(f => f.file === LB.shelf.slice(5))) LB.shelf = 'all';
  const side = h('aside', { class: 'shelves' });
  const shelfBtn = (id, icn, label, count, extra) => h('div', { class: 'shelf' + (LB.shelf === id ? ' on' : '') }, h('button', { class: 'shelf-b', onclick: () => { LB.shelf = id; renderLibrary(); } }, icon(icn), h('span', { class: 'grow' }, label), h('em', {}, count == null ? '' : count.toLocaleString())), extra || null);
  side.append(shelfBtn('all', 'book', 'Everything', sh.total));
  side.append(h('div', { class: 'sh-head' }, h('span', {}, 'Your files'), h('button', { class: 'icon-btn sm', title: 'New file', 'aria-label': 'New file', onclick: newFile }, icon('plus'))));
  for (const f of sh.files) side.append(shelfBtn('file:' + f.file, 'note', f.name, f.count, f.file === 'my_notes.txt' && !f.count ? null : h('div', { class: 'sh-act' },
    h('button', { class: 'icon-btn sm', title: 'Rename', 'aria-label': 'Rename ' + f.name, onclick: () => renameFile(f) }, icon('pencil')), h('button', { class: 'icon-btn sm', title: 'Delete the file', 'aria-label': 'Delete ' + f.name, onclick: () => deleteFile(f) }, icon('trash')))));
  if (sh.kinds.length) { side.append(h('div', { class: 'sh-head' }, h('span', {}, 'Kinds'))); const wrap = h('div', { class: 'kinds' });
    for (const k of sh.kinds) wrap.append(h('button', { class: 'kchip' + (LB.shelf === 'kind:' + k.kind ? ' on' : ''), style: `--k:hsl(${kindHue(k.kind)} 62% var(--kl))`, onclick: () => { LB.shelf = LB.shelf === 'kind:' + k.kind ? 'all' : 'kind:' + k.kind; renderLibrary(); } }, k.kind, h('em', {}, k.count)));
    side.append(wrap); }
  side.append(h('div', { class: 'sh-head' }, h('span', {}, 'Built in')));
  [['poems', 'feather', 'Poems'], ['myths', 'star', 'Myths'], ['stats', 'chart', 'Stats'], ['documents', 'folder', 'Documents']].forEach(([id, i, l]) => side.append(shelfBtn(id, ICONS[i] ? i : 'note', l, sh.built[id])));
  if (sh.error) side.append(h('div', { class: 'notice', style: 'margin-top:10px' }, 'Poems, myths and stats appear after you build the library (Train tab, Data).'));

  const qi = h('input', { class: 'inp', placeholder: 'Filter by words in a title, text, tag or source…', value: LB.q, autocomplete: 'off', 'aria-label': 'Filter the library' });
  let tm = 0; qi.addEventListener('input', () => { clearTimeout(tm); tm = setTimeout(() => { LB.q = qi.value.trim(); load(true); }, 220); });
  const sort = selectEl([['file', 'File order'], ['az', 'A to Z'], ['kind', 'By kind'], ['long', 'Longest first']], LB.sort, v => { LB.sort = v; load(true); }, 'inp sm');
  const viewBtn = (v, i, t) => h('button', { class: LB.view === v ? 'on' : '', title: t, 'aria-label': t, onclick: () => { LB.view = v; paintList(); $$('.lib-view button').forEach(b => b.classList.toggle('on', b.title === t)); } }, icon(i));
  const bar = h('div', { class: 'lib-bar' }, h('div', { class: 'search' }, icon('search'), qi), sort, h('div', { class: 'lib-view seg' }, viewBtn('list', 'list', 'List'), viewBtn('grid', 'grid', 'Grid')),
    h('button', { class: 'btn' + (LB.test ? ' primary' : ''), title: 'See which entry Ovid would quote for a question', onclick: () => { LB.test = !LB.test; renderLibrary(); } }, icon('wand'), 'Ask like Ovid'));
  const tester = LB.test ? testerCard() : null;
  const list = h('div', { class: 'lib-list ' + LB.view, id: 'lib-list' }), more = h('div', { class: 'lib-more' }), count = h('div', { class: 'lib-count', id: 'lib-count' });
  const mine = LB.shelf === 'all' || LB.shelf.startsWith('file:') || LB.shelf.startsWith('kind:');
  root.replaceChildren(h('div', { class: 'page wide' }, h('div', { class: 'page-head' }, h('div', {}, h('h1', {}, 'Library'), h('p', {}, 'Everything Ovid can look up: your note files, his poems, the myth dictionary, facts and your documents. Click an entry to read it all.')),
    h('button', { class: 'btn primary', onclick: () => noteEditor(null) }, icon('plus'), 'New note')),
    h('div', { class: 'lib2' }, side, h('div', { class: 'lib-main' }, h('div', { class: 'lib-title' }, h('h2', {}, shelfTitle()), count), bar, tester, list, more, h('div', { class: 'card', id: 'docs-card', style: 'margin-top:18px' })))));
  LB._els = { list, more, count };
  renderDocs(); load(true);
}

async function load(reset) {
  const my = ++LB.busy, off = reset ? 0 : LB.items.length;
  const r = await api('lib_browse', LB.shelf, LB.q, LB.sort, off, 30); if (my !== LB.busy || !LB._els || !LB._els.list.isConnected) return;
  LB.items = reset ? r.items : LB.items.concat(r.items); LB.total = r.total; LB.words = r.words; paintList();
}
function paintList() {
  const { list, more, count } = LB._els; if (!list.isConnected) return;
  count.textContent = LB.total ? `${LB.total.toLocaleString()} ${LB.total === 1 ? 'entry' : 'entries'}${LB.q ? ' match' : ''}` : '';
  list.className = 'lib-list ' + LB.view;
  list.replaceChildren(...LB.items.map(entryCard));
  if (!LB.items.length) list.append(h('div', { class: 'empty-state' }, LB.q ? `Nothing matches “${LB.q}” here.` : LB.shelf.startsWith('file:') ? 'This file is empty. Add a note, or write entries into the .txt file in data/library.' : LB.shelf === 'documents' ? 'No documents yet. Add a PDF, Word or text file below.' : 'Nothing on this shelf yet.'));
  more.replaceChildren(...(LB.items.length < LB.total ? [h('button', { class: 'btn', onclick: () => load(false) }, `Show more (${(LB.total - LB.items.length).toLocaleString()} left)`)] : []));
}
function mark(text, words) {                                   // highlight the filter words
  if (!words || !words.length) return text;
  const re = new RegExp('(' + words.map(w => w.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')).join('|') + ')', 'gi'), out = [];
  String(text).split(re).forEach((p, i) => out.push(i % 2 ? h('mark', {}, p) : p)); return out;
}
function entryCard(n) {
  const open = LB.open.has(n.key), poem = n.kind.startsWith('poem');
  const body = poem ? n.text.split('\n').slice(0).join('\n') : n.text;
  const card = h('article', { class: 'entry' + (open ? ' open' : ''), style: `--k:hsl(${kindHue(n.kind)} 62% var(--kl))` },
    h('div', { class: 'eh', role: 'button', tabindex: 0, 'aria-expanded': open, onclick: () => toggleEntry(n, card), onkeydown: e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); toggleEntry(n, card); } } },
      h('b', { class: 'et' }, mark(n.title, LB.words)), kBadge(n.kind), icon('chevron')),
    h('div', { class: 'eb' + (poem ? ' poem' : '') }, mark(body, LB.words)),
    h('div', { class: 'ef' }, n.group ? h('span', { class: 'eg' }, icon(n.editable ? 'note' : 'book'), n.group) : null, ...(n.tags || []).slice(0, 6).map(t => h('button', { class: 'tag', title: 'Filter by ' + t, onclick: e => { e.stopPropagation(); LB.q = t; renderLibrary(); } }, t)),
      h('span', { class: 'grow' }), n.source ? h('small', { class: 'es', title: 'Source' }, n.source) : null,
      h('button', { class: 'icon-btn sm', title: 'Copy the text', 'aria-label': 'Copy', onclick: e => { e.stopPropagation(); navigator.clipboard && navigator.clipboard.writeText(n.text); toast('Copied'); } }, icon('copy')),
      n.editable ? h('button', { class: 'icon-btn sm', title: 'Edit', 'aria-label': 'Edit', onclick: e => { e.stopPropagation(); noteEditor(n); } }, icon('pencil')) : null,
      n.editable ? h('button', { class: 'icon-btn sm', title: 'Delete', 'aria-label': 'Delete', onclick: async e => { e.stopPropagation(); if (await confirmDialog('Delete this note?', `“${n.title}” will be removed from ${n.group}. A backup of the file is kept (.bak).`, 'Delete')) { await api('note_delete', n.idx, n.file); renderLibrary(); } } }, icon('trash')) : null),
    n.q && n.q.length ? h('div', { class: 'eq' }, h('small', {}, 'Asked as: '), n.q.join('  ·  ')) : null);
  return card;
}
function toggleEntry(n, card) { const on = card.classList.toggle('open'); on ? LB.open.add(n.key) : LB.open.delete(n.key); card.querySelector('.eh').setAttribute('aria-expanded', on); }

function testerCard() {
  const results = h('div', {}), qi = h('input', { class: 'inp', placeholder: 'e.g. Do you have lines about a storm at sea?', value: LB.tq, autocomplete: 'off' });
  const run = async () => { LB.tq = qi.value.trim(); if (!LB.tq) return; paintResults(results, await api('lib_search', LB.tq)); };
  qi.addEventListener('keydown', e => { if (e.key === 'Enter') run(); });
  const c = h('div', { class: 'card', style: 'margin-bottom:14px' }, h('h3', {}, icon('wand'), 'Ask like Ovid'), h('p', { class: 'sub' }, 'Type a question and see which entry Ovid would quote. Highlighted = the one he would use; the others were close but not good enough.'),
    h('div', { style: 'display:flex;gap:8px' }, qi, h('button', { class: 'btn primary', onclick: run }, 'Search')), results);
  if (LB.tq) run(); return c;
}
function paintResults(box, r) {
  box.replaceChildren(); if (r.error) { box.append(h('div', { class: 'notice' }, r.error)); return; }
  if (!r.hits.length) { box.append(h('div', { class: 'empty-state' }, 'No matches. Ovid would answer from memory alone.')); return; }
  if (r.persona) box.append(h('div', { class: 'notice', style: 'margin:10px 0' }, 'This looks like a question about Ovid himself, so poem, myth and stat hits are ignored.'));
  r.hits.forEach(x => box.append(h('div', { class: 'hit' + (x.id === r.chosen ? ' used' : '') }, h('div', { class: 'hh' }, h('b', { class: 'grow' }, x.head), kBadge(x.kind), x.id === r.chosen ? h('span', { class: 'badge accent' }, 'quoted') : null),
    h('small', { style: 'color:var(--text-3)' }, `${x.source} · score ${x.score} · coverage ${x.coverage} · matched: ${x.matched.join(', ')}`), h('pre', {}, x.body.split('\n').slice(1).join('\n').slice(0, 420)))));
  box.append(h('div', { style: 'color:var(--text-3);font-size:12px;margin-top:8px' }, `${r.total.toLocaleString()} entries searched`));
}

async function newFile() { const n = await promptDialog('New file', '', 'Name it by theme: Childhood, Exile, Politics. It becomes data/library/<name>.txt.'); if (!n) return; const r = await api('file_create', n); if (r.error) return toast(r.error, 'bad'); LB.shelf = 'file:' + r.file; toast('File created'); renderLibrary(); }
async function renameFile(f) { const n = await promptDialog('Rename “' + f.name + '”', f.name); if (!n || n === f.name) return; const r = await api('file_rename', f.file, n); if (r.error) return toast(r.error, 'bad'); if (LB.shelf === 'file:' + f.file) LB.shelf = 'file:' + r.file; renderLibrary(); }
async function deleteFile(f) { if (!(await confirmDialog('Delete “' + f.name + '”?', `${f.count} note${f.count === 1 ? '' : 's'} leave the library. The file is kept as ${f.file}.deleted, so you can rename it back.`, 'Delete'))) return; await api('file_delete', f.file); if (LB.shelf === 'file:' + f.file) LB.shelf = 'all'; renderLibrary(); }

function noteEditor(n) {
  const sh = LB.shelves || { files: [], kinds: [] };
  const curFile = n ? n.file : LB.shelf.startsWith('file:') ? LB.shelf.slice(5) : 'my_notes.txt';
  const v = n || { title: '', kind: LB.shelf.startsWith('kind:') ? LB.shelf.slice(5) : 'note', tags: [], source: '', q: [], text: '' }, f = {};
  const field = (k, label, hint, area) => { const el = area ? h('textarea', { class: 'inp', rows: 5, style: 'resize:vertical' }) : h('input', { class: 'inp' }); el.value = Array.isArray(v[k]) ? v[k].join(k === 'q' ? ' | ' : ', ') : (v[k] || ''); f[k] = el; return h('div', { class: 'field', style: 'margin-bottom:12px' }, h('label', {}, label), el, hint ? h('small', {}, hint) : null); };
  const close = () => $('#modal-root').replaceChildren();
  const files = sh.files.some(x => x.file === curFile) ? sh.files : sh.files.concat([{ file: curFile, name: curFile }]);
  const fileSel = selectEl(files.map(x => [x.file, x.name]), curFile, () => {});
  const kinds = [...new Set(['note', 'fact', 'opinion', 'essay', ...sh.kinds.map(k => k.kind)])];
  const kindIn = h('input', { class: 'inp', list: 'kind-list', value: v.kind, placeholder: 'note, fact, geo, history, anything…', autocomplete: 'off' });
  const save = async () => { const note = { idx: n ? n.idx : null, src: n ? n.file : null, file: fileSel.value, kind: kindIn.value }; for (const k in f) note[k] = f[k].value; const r = await api('note_save', note); if (r.error) return toast(r.error, 'bad'); close(); toast('Note saved'); renderLibrary(); };
  $('#modal-root').replaceChildren(h('div', { class: 'scrim', onmousedown: e => { if (e.target.classList.contains('scrim')) close(); } }, h('div', { class: 'modal' },
    h('div', { class: 'modal-head' }, h('h2', {}, n ? 'Edit note' : 'New note'), h('button', { class: 'icon-btn', 'aria-label': 'Close', onclick: close }, icon('close'))),
    h('div', { class: 'modal-body' }, field('title', 'Title', 'What it is about, in the words a person would ask with.'),
      h('div', { style: 'display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-bottom:12px' }, h('div', { class: 'field' }, h('label', {}, 'File'), fileSel), h('div', { class: 'field' }, h('label', {}, 'Kind'), kindIn, h('datalist', { id: 'kind-list' }, ...kinds.map(k => h('option', { value: k }))))),
      field('text', 'Text', 'Write it the way Ovid should say it. He quotes this almost word for word.', true),
      field('tags', 'Keywords (optional)', 'Comma-separated words that should find this note.'), field('source', 'Source (optional)', 'Shown in citations.'), field('q', 'Example questions (optional)', 'Separate with  |'),
      h('div', { style: 'display:flex;gap:8px;justify-content:flex-end' }, h('button', { class: 'btn', onclick: close }, 'Cancel'), h('button', { class: 'btn primary', onclick: save }, 'Save'))))));
  setTimeout(() => f.title.focus(), 30);
}

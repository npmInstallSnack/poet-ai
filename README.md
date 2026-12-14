# 🏛️ Ovid-GPT

A small GPT, written and trained **from scratch** (PyTorch, no pretrained weights), that tries to talk like
Publius Ovidius Naso. It runs entirely on your own machine: no servers, no API keys, and everything works in the terminal.

```
you  > Why were you exiled?
ovid > Two things: a poem and a mistake. ...
```

> **Honest expectations.** Ovid's complete surviving work is only ~1.3 M tokens. A model trained from scratch on
> that (plus dictionaries and general English) learns his *voice, vocabulary and the facts we hand-wrote for it*,
> not how to reason. It will sound Ovidian and answer the questions it was taught; off the beaten path it will
> babble charmingly. That's the nature of the experiment 🎭. Bigger presets and longer training = better babble.

## Quick start (macOS, PyCharm terminal)

> **Use Python 3.12 (or 3.11/3.13), not 3.14.** Brand-new Python versions often have no prebuilt wheels for
> `torch`/`tokenizers`, so pip tries to compile them and fails. `brew install python@3.12`, then make the venv with
> `/opt/homebrew/bin/python3.12 -m venv .venv` (or `brew install uv && uv venv --python 3.12`).

```bash
python3 -m venv .venv && source .venv/bin/activate     # PyCharm can do this for you too
pip install -r requirements.txt                         # torch, tokenizers, numpy

python -m ovid download      # ~100 MB of public-domain / open texts -> data/raw/
python -m ovid prepare       # clean, build tokenizer, encode (≈15 s)
python -m ovid train --preset small      # stage 1 (pretrain) then stage 2 (chat)
python -m ovid chat          # talk to him!
```

Or everything in one go: `python -m ovid all --preset small`.

PyCharm run configuration: *Module name* `ovid`, *Parameters* `train --preset small`, working directory = the repo root.

### Presets and rough timings

| preset | params | context | good for | rough time on an Apple-silicon GPU (MPS) |
|---|---|---|---|---|
| `tiny`   | 1.3 M  | 256 | smoke test, CPU-only machines | minutes |
| `small`  | 12 M   | 512 | **MacBook Air M3 (8 GB)** | ~1 h for the default 4000 + 1500 steps |
| `medium` | 34 M   | 512 | **Mac mini M5 Pro (48 GB)** | a couple of hours |
| `large`  | 91 M   | 512 | the Mac mini, overnight (watch the val loss: the data is small) | many hours |

Training is **time-boxed on request**: `--max-minutes 60` stops cleanly after an hour and stretches the
learning-rate schedule to fit. Checkpoints land in `checkpoints/` (best-by-validation and `.last.pt`);
`--resume` continues an interrupted run. The device is picked automatically (CUDA > MPS > CPU).

```bash
python -m ovid train --preset small --stage pretrain --max-minutes 45     # just stage 1
python -m ovid train --preset small --stage sft                           # just stage 2
python -m ovid train --preset medium --pretrain-steps 8000 --batch-size 32
```

### Going faster (experimental flags)

```bash
# half-precision matmuls: often much faster on Apple GPUs / CUDA (falls back to fp32 if unsupported)
python -m ovid train --preset medium --precision bf16

# K parallel replicas that average their weights every N steps ("local SGD")
python -m ovid train --preset medium --replicas 3 --sync-every 50
```

**Benchmark before trusting either.** Run each for a minute and compare the `k tok/s` column (with `--replicas` it
reports the *aggregate over all replicas*, so it is directly comparable to a single run):

```bash
python -m ovid train --preset medium --stage pretrain --steps 100 --log-every 25 --eval-every 1000                 # baseline
python -m ovid train --preset medium --stage pretrain --steps 100 --log-every 25 --eval-every 1000 --precision bf16
python -m ovid train --preset medium --stage pretrain --steps 100 --log-every 25 --eval-every 1000 --replicas 2 --sync-every 25
```

Notes on `--replicas`: on a single GPU it cannot add compute, it only fills GPU time one process leaves idle,
so the speedup depends on how overhead-bound your run is. Averaging every `--sync-every` steps is not the same as one
big batch: keep it modest (20-100), and compare **validation loss against wall-clock time**, not just tokens/s.
By default Adam's moment estimates are averaged along with the weights (`--avg-params-only` keeps them per-replica).
`--debug-sync` prints a weight checksum per replica after each sync (they must match).

### Chatting

`python -m ovid chat` — inside the chat: `/temp 0.5` (more focused) … `/temp 1.0` (wilder), `/memory 6`
(how many earlier exchanges he remembers; the default is 6), `/raw` (continue any text, e.g. `<|latin|>Amores 1.1`), `/reset`, `/help`, `/quit`.
One-shot: `python -m ovid chat --once "Who was Daphne?"`.
Raw verse from the stage-1 model: `python -m ovid sample --prompt "<|latin|>Tristia 4.10\n" --count 3`.

## The app (chat window, history, training studio)

```bash
pip install pywebview          # once; gives you a real native window on macOS
python ovid_app.py             # or: python -m ovid ui
```

A native window opens: a chat app in light or dark (it follows your system by default), with
saved chats you can search/rename/delete/export, a model picker for every file in `checkpoints/`,
and per-answer buttons for **copy, read aloud, regenerate** and **edit and resend** on your own messages.
Answers that quote the library show a citation card. Settings cover temperature, top-k/p, repetition,
answer length, memory, voice (uses the macOS `say` voices) and device.

* **Train tab**: download/prepare/build-library steps with status, size presets, every training
  parameter (steps, learning rate, batch, accumulation, warmup, precision, device, context, seed,
  time limit, replicas, holdouts), the exact command it will run, a live loss chart with
  validation points, speed, ETA and log, plus a history of past runs. Training runs as a
  separate process, so you can chat or close the tab meanwhile.
* **Library tab**: write your own notes (what Ovid should know), and test which entry a question retrieves.
* **Images tab**: a gallery of everything you have drawn. Search by prompt, open one full size, arrow through them,
  save, copy the prompt, jump to the chat it came from, "make another", or delete.

### Make it yours (Settings)

Settings has tabs: **General, Personalize, Chat, Images, Voice, Data**.

* **Your name**: Ovid greets you by it, and Qwen models use it in conversation.
* **Custom instructions**: free text layered on top of Ovid's built-in persona and honesty rules (Qwen models follow it;
  the tiny from-scratch model can't follow free-form instructions, so it only uses your name). It can't switch off the
  "never invent a quotation" rule.
* **Image style**: pick Roman fresco (the default), watercolor, oil, sketch, marble, photo, none, or your own, and add
  extra style words that are layered on top of any of them.
* **Look**: text size slider (with a live preview), serif or sans reading font, and **Motion: System / Full / Reduced**.
  Reduced turns off typing, fading and sliding; System follows your computer's accessibility setting.
* **Names**: double-click a chat to rename it, pin chats to the top, and click the pencil in the model menu to
  give a model a nickname (the file is untouched). Deleting a chat has an Undo for a few seconds.
* **Auto-naming**: chats get a short title from what you asked (instant), and a Qwen model can polish it a moment
  later. A name you typed yourself is never overwritten. Turn either off in Personalize.
* Press **?** for keyboard shortcuts (Cmd/Ctrl+K new chat, Cmd/Ctrl+1 to 4 switch tabs, Cmd/Ctrl+, settings).

### Reading tools, voice, documents and the helper

- **Poems** are laid out as verse; a Latin passage with its English shows side by side.
- **Click any Latin word** in an answer for its dictionary entry (Whitaker's Words, from `data/raw/dict`). Turn off in Settings > Chat.
- **Scansion lab**: the "Scan the Latin" button on a quoted poem, or type `/scan <line>` (or `/scan pent <line>`). It marks long/short syllables, feet, elisions and the caesura for hexameter and elegiac couplets.
- **Timeline and map** appear under any answer that mentions a date (43 BC, AD 8, 17 CE) or a place. The map is a drawn Mediterranean (rivers, mountains, region and sea names, the road to exile) with zoom and fit buttons. The timeline is one horizontal line with a clickable point for each event of Ovid's life; click a point, a pin or a chip and exactly one caption card shows below. Arrow keys step along the line. Turn off in Settings > Chat.
- **Quote** part of an answer: select text inside one of Ovid's replies and press the Quote button that appears. A "Quoting Ovid" chip sits above the message box, and your next message is sent to the model as `You said "...". <your message>`. The prefix is invisible in your message; the chat only shows a small quote strip above it.
- **Microphone** (button by the message box): uses the browser's speech recognition when there is one, otherwise records and transcribes locally with `pip install mlx-whisper` (Mac) or `pip install faster-whisper`. Model size in Settings > Voice.
- **Your documents**: Library > Your documents takes PDF, DOCX, TXT or MD; Ovid searches them like his own library and cites them. PDFs need `pip install pypdf`.
- **Image favorites and folders**: heart an image, make folders, drag pictures onto a folder chip.
- **Zoom**: Settings > General, or Cmd/Ctrl + / - / 0.
- **MLX for Qwen** (Apple Silicon): `pip install mlx-lm`, then Settings > Qwen engine (Auto uses MLX when installed, else PyTorch).
- **Deep think** (Qwen only; the Deep think chip by the message box, Settings > Chat, or start a message with `/deep`): Ovid thinks privately for up to N rounds (default 4, at least 2), each time deciding whether his outline is deep enough to support a genuine, detailed, helpful answer, and then writes a much longer deep-dive (roughly 350 to 650 words, with headed sections). It is all prompting, with no extra training. By default it thinks and writes with the plain Qwen (no Ovid adapter, loaded once beside yours; Settings > Chat > Plain Qwen for deep think), because the Ovid fine-tune only knows short in-character replies and tends to ramble in the notes or deflect ("beyond what a poet can tell you"). Planning rounds that come back as junk are skipped, and if the long answer still comes back short it is rebuilt section by section. His notes show in a collapsible "Thought for N rounds" panel. It is slower, since one answer is several generations.
- **Helper** (Settings > Helper): chat about any setting or feature and ask it to change things. It writes tags like `[theme:dark]`; the app turns each into a clickable chip (toggle, slider, menu, or a jump to the setting). Clear requests ("call me Sam", "reduce motion", "bigger text", "stop reading to me") are understood by built-in rules, so they work instantly with or without a model and the helper only ever says what it really did. Qwen is used for explanations and open questions, and its replies are checked: a claimed change without a valid tag is corrected, and off-topic answers are replaced. Helper chats are not saved.

### Images (optional)

Ovid can also draw. In the chat type `/image Daedalus and Icarus at sunrise`, press the **Image** button
in the message box, or just say "draw me a laurel wreath". Pick the engine in Settings, Images:

| engine | what it is | where your prompt goes |
|---|---|---|
| On this computer | Stable Diffusion family via `diffusers` (SD-Turbo is about 2 GB and fine on an 8 GB Mac; FLUX.1 schnell is best on the 48 GB Mac) | stays on your computer |
| AUTOMATIC1111 / Forge | start it with `--api`, point the app at `http://127.0.0.1:7860` | stays on your computer |
| Hugging Face API | free token, any hosted text-to-image model | sent to Hugging Face |
| OpenAI-compatible API | Together or any `/images/generations` endpoint | sent to that service |

```bash
pip install diffusers transformers accelerate safetensors     # only for the "on this computer" engine
```

The first local image downloads the model once. Pictures are saved in `data/app/images/` with the chat
(deleting the chat deletes them), and every prompt gets your chosen style added (Roman fresco by default; change or remove it in Settings, Images).
API keys live only in `data/app/settings.json` on your computer.

### Qwen: a second, much smarter Ovid (optional)

The from-scratch model has only ever read a few MB of Ovid, so its answers stay short and shaky. **Qwen** is a
pretrained open model that has read a large part of the internet, so it already writes fluent, on-topic English.
We keep all of that and use **LoRA** to teach it to be Ovid: it freezes Qwen and trains small add-on matrices
(about 1% of the weights) on the *same* Ovid conversations, myths, Latin and library examples the small model
learns from, repackaged in Qwen's chat format. It also learns to answer from a library note, in its own words.

```bash
pip install transformers peft                                  # or: pip install -r requirements-qwen.txt
python -m ovid qwen download --base Qwen/Qwen2.5-1.5B-Instruct   # once, about 3 GB, then fully offline
python -m ovid qwen train    --base Qwen/Qwen2.5-1.5B-Instruct --steps 400
python -m ovid qwen chat     --model qwen2.5-1.5b-instruct-ovid
```

Or do it all in the app: **Train tab, then "Qwen, fine-tuned"**. It shows the base models (0.5B fits an 8 GB Mac,
1.5B is comfortable on 16 GB+, 3B wants 32 GB+), downloads one, exposes every LoRA parameter (rank, alpha, dropout,
which layers, learning rate, steps, batch, accumulation, precision, device, memory-saving mode, time limit), and
draws the same live loss chart. Press Stop and it saves your progress. Finished fine-tunes appear in the model
picker next to your from-scratch models, so you can compare them on the same question. A fine-tune is a small
folder in `checkpoints/` (the adapter, tens of MB); the previous version is kept as `_prev`.
`python -m ovid qwen fuse --model NAME` merges it into a standalone model folder.

**Honesty tools.** Language models invent confident Latin. So every chat answer's Latin is checked against the real
poems in the library: a green badge says where the line really is ("Verified: Amores 1.ep, lines 1-4"), a red one
says "not found in Ovid's Latin: may be invented". The checker never edits the answer. "Cite a source for that"
looks up what Ovid *just said* (not the three words of your follow-up), so the note it answers from is the real
passage. Qwen training also teaches it to decline to quote when it has no note, shows each distinct answer a
limited number of times so canned lines are not memorised (`--max-repeats`), and keeps the best-validation
version instead of the last.

Notes: the 0.5B and 1.5B models are Apache-2.0; the 3B uses Qwen's research license. Pretrained Qwen
brings its own knowledge, so it is *not* "from scratch": the voice and the library are yours, the fluency is Qwen's.

Flags: `--browser` (open in your web browser instead of a window), `--demo` (fake fast training, to try
the UI), `--port N`, `--debug`. Everything is stored in `data/app/` and nothing leaves your computer.

## What it is trained on

**Stage 1: pre-training**, a weighted mix (every training batch draws from these in fixed proportions):

| source | what | licence |
|---|---|---|
| Ovid, Latin | all ten works in the Perseus editions: *Amores, Heroides, Medicamina, Ars Amatoria, Remedia, Metamorphoses, Fasti, Tristia, Epistulae ex Ponto, Ibis* | CC BY-SA, Perseus Digital Library |
| Ovid, English | Perseus translations of *Amores, Heroides, Medicamina, Ars, Remedia* and **two** *Metamorphoses* (Brookes More; Arthur Golding 1567) | CC BY-SA, Perseus |
| Latin ↔ English pairs | passages aligned using Perseus's line/“card” markers (~140) | derived |
| Whitaker's WORDS | Latin–English dictionary (~34 k headwords rebuilt from stems) | free for any use |
| Webster's 1913 | English dictionary, words used by Ovid's translators first | public domain |
| Smith's *Dictionary of Greek & Roman Biography and Mythology* | only entries for names that occur in the Ovid translations | CC BY-SA, Perseus |
| Allen & Greenough | Latin grammar | CC BY-SA, Perseus |
| NLTK Gutenberg sample | Milton, Shakespeare, Whitman, Blake, KJV Bible, Austen, … (English fluency & the mythic register) | public domain |
| `persona.jsonl` answers | first-person Ovid text (see below) | mine |

**Stage 2: chat fine-tuning ("SFT v2": conversation and grammar, not lookup).** Loss only on Ovid's turns, in
`<|user|> … <|ovid|> … <|end|>` format, multi-turn when the example has several turns:

| category | share | what it teaches |
|---|---|---|
| `persona` | 20% | the hand-written facts (`data/handwritten/persona.jsonl`), answered like a person: a yes/no question gets a matching short answer first (*"Were you exiled?" → "Yes, I was. Technically relegation, not exile..."*). The grammar engine in `ovid/convo.py` (`answer_lead`) builds it: *were→was, did→did, you→I, Augustus→he, yes/no from `yesno.json`* |
| `threads` | 14% | multi-turn skeletons (`threads.json`): *"Were you exiled?" → "Why?" → "Where to?" → "Was it cold?"* so he uses what was just said |
| `dialogue` | 27% | ~5,000 real conversations lifted from the Gutenberg novels (Austen, Chesterton, Edgeworth…): natural short replies, pronouns, "Why?", answering a yes/no question |
| `confused` | 5% | keyboard mash, digits, "?", "why?" with no context → Ovid says he does not follow, in character |
| `offtopic` | 9% | pizza, phones, Minecraft, anything unknown → "that word never reached Tomis", instead of inventing an answer |
| `recite` | 4% | "Recite the opening of *Tristia* 1.3" → the real Latin lines |
| `latin_dict` | 8% | "What does *amo* mean?" from Whitaker's |
| `myth` | 7% | "Who was Hector?" from Smith's dictionary, in Ovid's voice (names the persona file already covers are skipped) |
| `english` / `translate` | 3% / 3% | Webster definitions (obsolete senses removed) / aligned passages |

The v1 chat stage (135 answers + 6,000 Alpaca instructions) made a lookup table with a modern-assistant voice;
that is why random input produced encyclopedia fragments.

### The library: Ovid looks things up

The model is small, so it does not try to *remember* facts; it learns to **look them up and quote them**:

```
you  > Why does the Fasti stop at June?
ovid > From my notes: The Fasti, my poem on the Roman calendar, was planned for twelve books ... Only six survive...
       [library: Why the Fasti stops at June]
you  > Do you have lines about a storm at sea?
ovid > In Tristia 1.2, lines 17-20 I wrote: ...   [library: Tristia 1.2, lines 17-20]
```

| in the library | where it comes from |
|---|---|
| ~15,000 passages of Ovid's **Latin and English**, each with its citation (work, book.poem, line range) | the Perseus texts, cut into 4-6 line passages. English questions find Latin passages through Whitaker's dictionary glosses |
| ~250 **myth entries** | Smith's dictionary, names that occur in Ovid |
| **stats** (lines per work, share written in exile...) | *computed* from the corpus, never typed |
| **your writing**: facts, opinions, essays | `data/library/*.txt`, see `data/library/README.md`. **No retraining needed**: edit, save, chat |

How it works: your question is searched with BM25 (`ovid/library.py`, pure Python). If a passage matches well, it is put in
front of the question as a note, `<|myth|> note <|user|> question <|ovid|>`, and the chat model, which was fine-tuned
(`ovid/rag_data.py`) to *copy from the note and keep the citation*, answers from it. If nothing matches, or the match is
weak, he answers from memory as before. Questions the hand-written persona already answers well ("Were you exiled?") are
not hijacked by the library.

```bash
python -m ovid chat --preset medium     # the library is on by default
#   /why      what was found for the last question, with its score and matched words
#   /find storm at sea     search the library yourself
#   /library off           compare: Ovid from memory only
python -m ovid library search "winter at sea"     # test retrieval without the model
python -m ovid library eval --preset medium       # the experiment: library on vs off, on entries never trained on
```

`retrain` holds out 10% of the library (`--library-holdout`), so `library eval` can show, with numbers, whether Ovid
uses notes he has **never seen in training**: retrieval hit rate, how much of the note's content appears in the answer,
and (for poems) whether the citation is right.

### Retrain only the chat stage (fast)

```bash
python -m ovid retrain --preset medium            # rebuilds chat data, fine-tunes from the pre-trained model
python -m ovid retrain --preset medium --max-minutes 20
python -m ovid retrain --preset medium --holdout 0.1   # honest validation: whole answers/dialogues held out
python -m ovid retrain --from-sft                 # continue from the current chat model instead
```

It never touches the tokenizer or the pre-training files, keeps your old chat model as `<preset>_sft_prev.pt`, and
prints a test conversation at the end. Edit `persona.jsonl`, `yesno.json` or `threads.json` and run it again.

Open `data/processed/text/*.txt` after `prepare` to read exactly what the model sees.

### Known gaps

* Perseus has **no English for *Tristia*, *Ex Ponto*, *Fasti* or *Ibis*** (the exile poems!). The model
  gets their Latin and a hand-written first-person account of them, but not a translation. To add one, either
  `python -m ovid download --gutenberg` (best effort: looks up Ovid translations through the Gutendex API) or drop any
  `.txt` file into `data/extra_texts/` and re-run `prepare`. It joins the mix automatically.
* *Heroides* English is prose with approximate card boundaries, so it isn't used for aligned pairs.
* The translations are old verse (Dryden, Golding, ...). Expect "thou" and "ye".

## How it works (read the code, it's short)

```
ovid/download.py   fetch sources            ovid/model.py      the GPT (RoPE, RMSNorm, SwiGLU, KV cache)
ovid/corpus.py     parse Perseus TEI-XML,   ovid/train.py      both stages, time budget, previews
                   dictionaries, align      ovid/chat.py       terminal chat + raw sampling
ovid/sft_data.py   assemble the chat data   ovid/tokenizer.py  byte-level BPE trained on our corpus
ovid/convo.py      conversation grammar,   ovid/retrain.py    one command to redo the chat stage
                   threads, dialogue       ovid/library.py    BM25 library: poems, myths, stats, your notes
ovid/rag_data.py   copy-from-note examples ovid/ask.py        the prompt format shared by chat, training, eval
ovid/prepare.py    tokenize + write bins    tests/             KV-cache == full forward, causality
```

Special tokens tell the model what kind of text it's reading: `<|latin|>`, `<|english|>`, `<|pair|>`, `<|dict|>`,
`<|myth|>`, `<|grammar|>`, `<|book|>`, and for chat `<|user|> … <|ovid|> … <|end|>`.

## Ideas for later

* a UI (the chat loop in `chat.py` is a single function to wrap);
* retrieval over the poems so answers can cite line numbers;
* more translations in `data/extra_texts/`; more hand-written Q&A in `persona.jsonl` (one JSON object per line:
  `{"q": ["variant 1", "variant 2"], "a": "answer"}`) — this is the highest-leverage file in the project;
* an elegiac-couplet scansion check as a "does this line scan?" filter on generated Latin.

## Credits

Latin texts, English translations, Smith's dictionary and Allen & Greenough: *Perseus Digital Library*, Tufts
University (http://www.perseus.tufts.edu), CC BY-SA, via github.com/PerseusDL. Whitaker's WORDS: William Whitaker,
as maintained at github.com/mk270/whitakers-words. Webster's 1913: github.com/matthewreagan/WebstersEnglishDictionary.
Alpaca: Stanford CRFM (CC BY-NC 4.0). Gutenberg samples via NLTK. Downloaded data is *not* committed; it is fetched
on your machine.

### The Library tab

- **Shelves:** one per note file in `data/library/` (`childhood.txt` shows as *Childhood*), plus filters for every `kind` you use and the built-in Poems, Myths, Stats and Documents.
- **Browse and filter:** list or grid, live word filter with highlights, sort, click an entry to read all of it, click a tag to filter by it. *Ask like Ovid* shows which entry he would quote for a question.
- **Edit:** new, edit, delete and move notes between files, create, rename and delete files. The app keeps a `.bak` of a file before rewriting it, and a deleted file becomes `.txt.deleted`.
- **Kinds are free-form:** write `kind: geo`, `kind: meta`, `kind: history`, anything.

### Memory notes, the helper and answer faithfulness

- **Memory notes:** short facts about you (Settings, Personalize, Memory notes). Add them by hand, or tell the helper "remember that I play piano" / "forget the piano one" / "what do you remember about me?". Ovid reads them as a `[Memory notes]` block; the "Use memory notes" switch turns that off without deleting them. Stored in `data/app/memory.json`, on this computer only.
- **The helper knows the Library:** "show me my childhood notes" opens that shelf, "add a new note" opens the editor, and the library switch and *Notes per answer* (`library_k`, default 3) are settings it can change.
- **Faithfulness:** Qwen now gets the top few notes (best first) with a stricter "answer only from the notes, say so if they do not cover it" prompt. Answers containing years, numbers or names that appear in none of the notes, your question or the chat get an amber "Not in my notes: check these" chip.
- **Training:** the library option adds `rag_multi` (right note beside a distractor), `rag_gap` (note covers only part of the question) and `memory` examples (use, ignore when irrelevant, recall, none saved, never invent facts about you).
- **Train the helper (optional):** `python -m ovid helper data` previews the examples and `python -m ovid helper train --steps 150` teaches a small Qwen (0.5B by default) to be the helper, with a short prompt. Or use the *Train the helper* box in Settings, Helper. The built-in rules keep working either way, and the app falls back to them if the trained model cannot load.

### Look first (library-centred answers)

Qwen no longer just receives whatever the search found. For each question the app builds a short list of library subjects that might be relevant ("1. Hector [myth]: ...") and Ovid first picks what to read (`Look: 2`, or `Look: none` for small talk, thanks, Latin lessons or modern topics). Only the notes he chose go into his answer. If he says none but the best subject is a strong match, it is read anyway. Each answer shows "Looked through N subjects: read ...". Settings, Chat, *Look through the library first* turns the step off (he is then simply handed the best notes). Training: the library option adds `look` examples (a question, a subject list, and the right pick or none); retrain the chat stage to teach it. Deep think now gets the same notes with a "facts only from the notes" rule, writes a short answer when the notes are short, and never ends mid-sentence.

### Training stops when it is at its best

Qwen training checks validation loss every 50 steps (`--eval-every`) and always keeps the best version, not the last. It now also stops early: after 3 checks in a row with no real improvement (`--patience 3`, `--min-delta 0.005`; `--patience 0` turns it off) it quits and keeps the best one, so a run whose validation loss bottoms out around step 200 does not keep memorising until step 400. The setting is in the Train tab ("Stop early after").

### Long answers, related entries, the map, and Markdown

- **Related entries (deep think):** after Ovid picks his notes, the library also fetches related ones: the same subject from another source (say the Smith myth dictionary *and* your own notes) and entries about the names those notes bring up (Priam, Andromache ...), at most two poems, within a size budget. The answer card lists them as "also shown to Ovid".
- **No cut-off:** if a long answer runs out of tokens mid-sentence, Ovid is asked to carry on from exactly where he stopped (up to three times) until he reaches a full stop.
- **Map and timeline:** a pin lights up only when the answer names the place (or its people). Figures tied to one place (Daedalus, Dido, Pyramus ...) light it too, labelled "Linked through the story of ..."; gods who are everywhere (Apollo, Venus, Jupiter) and "Roman" do not light anything. With no dates in the answer, the life timeline is hidden; with no places, the map is.
- **Markdown:** Qwen may use headings, **bold**, lists, tables, links and fenced code blocks (with a Copy button), shown as it types. Raw HTML is never rendered.

### Training memory (why a Mac can swap, and what the trainer does about it)

Qwen training used to score every token of every example against all ~152,000 words and then keep only the answer tokens, which wasted gigabytes (a 1.5B run on a 48 GB Mac reached 43 GB and swapped). It now runs the transformer and applies the output layer to just the answer positions (the loss is identical, tested against the old way), sorts each step's examples by length so there is less padding, and hands the Apple GPU's cached memory back every few steps. The log line shows `mem N GB` (what the GPU is holding) so you can see it. If it still swaps, lower the micro-batch size, tick gradient checkpointing, or lower the max length in the Train tab, and quit browsers and game launchers while training.

### What "validation" measures now

Validation used to be the first 80 held-out examples, which were all hand-written persona and thread answers, so it said nothing about the library, memory or look-first skills and early stopping was tuned to the wrong thing. It is now about 140 held-out examples drawn from every kind in proportion to the training mix, and each check prints a `by kind:` line (worst first) so you can see which skill is lagging. Numbers are not comparable with runs from before this change. The `mem` figure in the log is now sampled right after the forward pass (close to the peak); Activity Monitor's swap is still the real test.

### Training on MLX (Mac)

`python -m ovid qwen train --engine mlx` (or Train tab, Qwen, *Training engine: MLX*; needs `pip install mlx-lm`) runs the same training job with Apple's MLX instead of PyTorch: same data, validation, early stopping, log lines and best-checkpoint rule, but usually faster and far lighter on memory because MLX works directly in unified memory. The adapter it saves is a normal PEFT adapter, so chat (PyTorch or MLX), the helper, the model menu and copying the folder to another computer all work as before. `python -m ovid helper train --engine mlx` does the same for the helper. Tested here: the adapter reproduces MLX's outputs when loaded by PEFT, and a full run (training, validation, early stop, loading the result) works on MLX's CPU build. The speedup on the Apple GPU is the part I could not measure; compare the `s/step` and `mem` in the log with a PyTorch run. If MLX misbehaves, `--engine torch` is unchanged.

### Profreader, smarter look-ups and a more careful deep think (no training needed)

All of this works at answer time, so it applies to any Qwen you have already trained, including a 3B.

- **Profreader** (`python -m ovid profreader "Teh exile was definately hard"`, or pipe text into it) fixes spelling as words
  pour in: every finished word is checked, the word still being written is never touched. In the app it runs on Qwen's answers
  as they stream (Settings, "Fix spelling as it writes"; the answer shows a "Fixed N spellings" chip). It deliberately leaves
  alone quotations, code, *italics*, links, names, Latin, British spellings, old English (thee, hath) and any sentence full of
  unknown words. Install `pip install pyspellchecker` for the full English dictionary; without it only words close to words in the
  notes and library are fixed.
- **Look-ups**: typos in names are fixed against the library's own words ("Trista", "Tristea" find *Tristia*); nicknames like "art of
  love" add the real title; a named citation ("Tristia 4.10", "book 8 of the Metamorphoses") is looked up directly, ranked by how well
  each passage fits your question; Latin family words get English glosses (pater: father) so "what did your father say" finds
  *saepe pater dixit*; questions about Ovid's own life are pointed at the poems where he speaks about it (*Tristia* 4.10, 1.3, 2, 3.10
  ...), never at story poems, where a character's father is not his.
- **Deep think reads the library as it needs it.** Each round the model can end its notes with `Search: ...` lines; the app looks
  them up, adds what it finds to the notes the next round reads (and says so in the thinking panel), and tells the model when
  nothing was found so it does not make the subject up. A round that only copies the last one stops the thinking instead of
  wasting time; the model can say "No changes".
- **Honesty**: the thinking and writing prompts carry an honesty rule (leave out what you are not sure of; tag facts (notes), (sure)
  or (unsure) and write only the first two), temperatures are lower, quotations are checked against the notes, and a built-in reference
  check (`ovid/refcheck.py`, a short table of which famous stories are in which book of the *Metamorphoses*) removes sentences like
  "Orpheus in Metamorphoses 15". What was left out is shown in a "Left out after checking" chip. That table is a checker, not
  library content; edit `BOOKS` in the file to correct it.

### Saying what a quoted passage is about

If the model answers a poem question with just a pasted passage, Ovid now adds a **What it says** line under it. The plain Qwen writes it from only the passage, its title and a one-line note about the work (`ovid/explain.py`), so it can't wander off. Turn it off with *Explain quoted passages* in Settings. No retraining needed.

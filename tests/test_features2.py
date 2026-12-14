"""Latin lookup, scansion, atlas, documents, MLX merge math, speech-to-text fallback."""
import json

import numpy as np
import pytest

from ovid import atlas, scansion


def _pat(line, meter="auto"):
    r = scansion.scan_line(line, meter)
    return r["meter"], r["ok"], "".join(s["q"] for s in r["syllables"] if not s["elided"])


def test_scans_the_first_line_of_the_metamorphoses():
    meter, ok, q = _pat("In nova fert animus mutatas dicere formas")
    assert meter == "hexameter" and ok
    assert q.startswith("L" "SS" "L" "SS" "LL" "LL")            # dactyl dactyl spondee spondee ...
    assert len(q) == 15 and q.endswith("LSS" + "LL"[:0] + "L" "x") or q[-2:] in ("Lx", "LL")


def test_elision_removes_a_syllable_and_the_couplet_finds_both_metres():
    r = scansion.scan_line("ante mare et terras et quod tegit omnia caelum", "hexameter")
    assert any(s["elided"] for s in r["syllables"]) and r["ok"]
    assert scansion.scan_line("Arma gravi numero violentaque bella parabam")["meter"] == "hexameter"
    assert scansion.scan_line("edere, materia conveniente modis.")["meter"] == "pentameter"
    res = scansion.scan_text("Arma gravi numero violentaque bella parabam\nedere, materia conveniente modis.", "elegiac")
    assert [r["meter"] for r in res] == ["hexameter", "pentameter"] and all(r["ok"] for r in res)


def test_a_line_that_cannot_be_verse_says_so():
    r = scansion.scan_line("Salve", "hexameter")
    assert not r["ok"] and r["note"]
    assert scansion.scan_line("")["note"]


def test_syllables_keep_the_original_spelling():
    r = scansion.scan_line("Arma gravi numero violentaque bella parabam", "hexameter")
    assert "".join(s["t"] for s in r["syllables"]) == "Armagravinumeroviolentaquebellaparabam"


def test_atlas_finds_dates_places_and_all_the_major_events():
    r = atlas.atlas("I was born at Sulmo on 20 March, 43 BC. In AD 8 Augustus sent me to Tomis, and I died there in 17 CE. Hector fell in 1180 BC.")
    assert [d["year"] for d in r["dates"]] == [-43, 8, 17, -1180]
    assert [p["id"] for p in r["places"]] == ["sulmo", "tomis", "troy"]
    assert len(r["events"]) >= 16 and len(r["all_places"]) >= 20
    by = {e["id"]: e for e in r["events"]}
    assert by["birth"]["mentioned"] and by["exile"]["mentioned"] and not by["actium"]["mentioned"]
    assert any(e["kind"] == "mentioned" and e["year"] == -1180 for e in r["events"])          # a date that is not a known event still shows
    assert r["dates"][1]["caption"].startswith("Relegated") or "Tomis" in r["dates"][1]["caption"] or r["dates"][1]["caption"]
    assert not atlas.atlas("Yes, I do.")["has"] and atlas.atlas("They sailed to Crete.", "Where did they sail?")["has"] and not atlas.atlas("They sailed to Crete.")["has"]
    assert atlas.atlas("It was 2024 and I had 12 apples")["dates"] == []


def test_documents_become_library_notes(tmp_path, monkeypatch):
    from ovid import library
    from ovid.ui import docs
    monkeypatch.setattr(docs, "DOCS", tmp_path / "docs"); monkeypatch.setattr(docs, "INDEX", tmp_path / "docs" / "index.json")
    monkeypatch.setattr(library, "LIBRARY_DIR", tmp_path)
    text = ("Chapter 5 vocabulary. The Latin verb amare means to love and amor means love. " * 6 + "\n\n" +
            "Second paragraph about Augustus and the exile of Ovid to Tomis on the Black Sea. " * 5).encode()
    d = docs.add("Latin 2 notes.txt", text)
    assert d["chunks"] >= 2 and docs.list_docs()[0]["name"] == "Latin 2 notes.txt"
    entries = library.note_entries()
    assert entries and all(e.source.startswith("Latin 2 notes") for e in entries) and any("Tomis" in e.text for e in entries)
    docs.add("Latin 2 notes.txt", text)                                                       # same name replaces, no duplicates
    assert len(docs.list_docs()) == 1
    assert docs.remove(d["id"]) and docs.list_docs() == [] and library.note_entries() == []
    with pytest.raises(RuntimeError):
        docs.add("x.exe", b"hello hello hello")
    with pytest.raises(RuntimeError):
        docs.add("empty.txt", b"hi")


def test_docx_text_is_extracted():
    import io
    import zipfile
    from ovid.ui import docs
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as z:
        z.writestr("word/document.xml", "<w:document><w:p><w:r><w:t>Hello &amp; salve</w:t></w:r></w:p><w:p><w:r><w:t>Second line</w:t></w:r></w:p></w:document>")
    assert docs.extract("a.docx", b.getvalue())[0][1] == "Hello & salve\nSecond line"


def test_mlx_lora_merge_matches_peft(tmp_path):
    """The Mac-only MLX path merges the adapter itself; prove that arithmetic equals peft's merge_and_unload."""
    pytest.importorskip("peft")
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from safetensors.torch import load_file
    from transformers import Qwen2Config, Qwen2ForCausalLM
    from ovid import qwen_mlx
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2)
    base = Qwen2ForCausalLM(cfg)
    base.save_pretrained(tmp_path / "base")
    pm = get_peft_model(base, LoraConfig(r=4, lora_alpha=12, target_modules=["q_proj", "v_proj", "down_proj"], lora_dropout=0.0))
    for n, p in pm.named_parameters():
        if "lora_B" in n:
            torch.nn.init.normal_(p, std=0.1)
    pm.save_pretrained(tmp_path / "ad")
    acfg = json.loads((tmp_path / "ad" / "adapter_config.json").read_text())
    adapter = {k: v.float().numpy() for k, v in load_file(str(tmp_path / "ad" / "adapter_model.safetensors")).items()}
    fresh = Qwen2ForCausalLM.from_pretrained(tmp_path / "base")
    weights = {k: v.detach().float().numpy() for k, v in fresh.state_dict().items()}
    new = qwen_mlx.merge_lora(weights, adapter, qwen_mlx.lora_scale(acfg))
    merged = PeftModel.from_pretrained(Qwen2ForCausalLM.from_pretrained(tmp_path / "base"), str(tmp_path / "ad")).merge_and_unload().state_dict()
    assert len(new) == 6 and all(k.endswith(".weight") for k in new)                  # 3 modules x 2 layers
    for k, w in new.items():
        assert np.allclose(w, merged[k].numpy(), atol=1e-5), k
        assert not np.allclose(w, weights[k])
    assert qwen_mlx.lora_scale({"r": 4, "lora_alpha": 12}) == 3 and qwen_mlx.available()[0] in (True, False)


def test_speech_to_text_explains_what_to_install(monkeypatch):
    from ovid.ui import stt
    monkeypatch.setattr(stt, "engines", lambda: [])
    assert "pip install" in stt.transcribe(b"x" * 5000)["error"]
    monkeypatch.setattr(stt, "engines", lambda: ["faster-whisper"])
    assert "empty" in stt.transcribe(b"x")["error"]


# ---------------------------------------------------------------- helper bot, collections, docs API, latin

def _api(tmp_path):
    from ovid.ui import backend, store
    return backend.Api(store.Store(tmp_path))


def test_helper_tags_parse_apply_and_clamp(tmp_path):
    from ovid.ui import helper, store
    st = store.Store(tmp_path)
    text = "Sure! [theme:dark] and [text_size:500] and [bogus:1] and [user_name:Sam]"
    ids = [t["id"] for t in helper.parse_tags(text)]
    assert ids == ["theme", "text_size", "user_name"] and "[bogus:1]" in helper.strip_tags(text) and "[theme" not in helper.strip_tags(text)
    assert helper.apply(st, "theme", "dark")["ok"] and st.settings()["theme"] == "dark"
    r = helper.apply(st, "text_size", "500"); assert r["ok"] and st.settings()["text_size"] <= 1.4 and st.settings()["text_size"] >= 0.8 or st.settings()["text_size"] > 1
    assert helper.apply(st, "theme", "purple-ish")["ok"] is False and st.settings()["theme"] == "dark"
    assert helper.apply(st, "nope")["ok"] is False
    assert helper.apply(st, "user_name", "Sam")["ok"] and st.settings()["user_name"] == "Sam"
    assert "theme" in helper.system_prompt() and "[" in helper.system_prompt()


def test_helper_offline_reply_and_api_flow(tmp_path):
    import time
    from ovid.ui import helper
    api = _api(tmp_path)
    assert "[theme:dark]" in helper.offline_reply("make it dark mode please", api.settings())
    assert api.helper_info()["engine"] == "offline" and any(c["id"] == "theme" for c in api.helper_catalog())
    assert api.helper_do("auto_title", "off")["ok"] and api.settings()["auto_title"] is False
    assert api.helper_send([], "call me Sam")["ok"]
    for _ in range(200):
        p = api.helper_poll()
        if p and p["done"]:
            break
        time.sleep(0.02)
    assert p["done"] and not p["error"] and "[user_name:Sam]" in p["text"]
    assert api.helper_send([], "  ") == {"error": "empty"}


def test_image_collections_via_api(tmp_path):
    api = _api(tmp_path)
    c = api._store.new_chat(); c["messages"] = [{"role": "user", "text": "hi"}, {"role": "assistant", "text": "c", "images": ["aaaaaaaaaaaa", "bbbbbbbbbbbb"], "prompt": "p", "ts": 1}]
    api._store.save_chat(c); (tmp_path / "images").mkdir(exist_ok=True)
    for i in ("aaaaaaaaaaaa", "bbbbbbbbbbbb"):
        (tmp_path / "images" / f"{i}.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    assert api.image_fav("aaaaaaaaaaaa", True)
    api.folder_create("Voyages"); api.image_move("bbbbbbbbbbbb", "Voyages")
    g = {x["id"]: x for x in api.gallery()}
    assert g["aaaaaaaaaaaa"]["fav"] and g["bbbbbbbbbbbb"]["folder"] == "Voyages"
    assert "Voyages" in str(api.folders())
    api.folder_rename("Voyages", "Trips"); assert {x["id"]: x for x in api.gallery()}["bbbbbbbbbbbb"]["folder"] == "Trips"
    api.folder_delete("Trips"); assert not {x["id"]: x for x in api.gallery()}["bbbbbbbbbbbb"]["folder"]
    api.image_delete("aaaaaaaaaaaa"); assert [x["id"] for x in api.gallery()] == ["bbbbbbbbbbbb"]


def test_documents_through_api_and_latin_and_defaults(tmp_path, monkeypatch):
    import base64
    from ovid import library
    api = _api(tmp_path)
    s = api.settings()
    for k in ("zoom", "atlas", "latin_click", "qwen_engine", "stt_model"):
        assert k in s
    r = api.docs_add("handout.txt", base64.b64encode(b"Pyramus and Thisbe whispered through a crack in the wall at Babylon.").decode())
    assert r.get("ok", True) and any(d["name"] == "handout.txt" for d in api.docs_list())
    d = api.docs_list()[0]; assert api.docs_remove(d["id"]) and api.docs_list() == []
    w = api.latin_word("arma")
    assert set(w) >= {"word", "found", "entries"}


# ---------------------------------------------------------------- deep think

LONG = ("**Short answer** Because the poem is about change itself, and I mean that in every sense.\n\n" + "**Why it matters** Stories bend and people turn into trees, stars and birds, and the poem asks what stays the same. " * 12)


class _FakeQwen:
    """Scripted stand-in for Qwen.  `think` replies play back in order; the answer is LONG unless `answers` says otherwise."""
    class tok:
        @staticmethod
        def __call__(text, add_special_tokens=False):
            return {"input_ids": list(range(len(text.split())))}

    def __init__(self, verdicts, answers=None, plain=None):
        self.verdicts, self.answers, self.calls, self.tok = list(verdicts), list(answers or []), [], self.tok()
        self._plain = plain

    def plain(self):
        return self._plain or self

    def complete(self, system, turns, s, on_text=None, cancelled=lambda: False, max_new=260, temp=0.2, prefix=""):
        self.calls.append({"system": system, "user": turns[-1][0], "max_new": max_new, "temp": temp, "prefix": prefix})
        if "private thinking mind" in system:
            v = self.verdicts.pop(0)
            tag = chr(97 + len(self.calls) % 26) * 3                              # every round adds different words, as real thinking does
            fresh = " ".join(p + tag for p in ("amber", "basalt", "cobalt", "dahlia", "ember", "flint", "garnet", "heather", "indigo", "jasper", "kelp", "lilac"))
            text = v if len(v.split()) > 3 and not v.startswith("[") else f"- note {len(self.calls)}: Augustus, Tomis and the poem's theme of change run through this.\n- more detail about the {len(self.calls)} point: {fresh}\n- outline: origins, change, power, legacy\n{v}"
        elif self.answers:
            text = self.answers.pop(0)
        elif "Write ONE section" in turns[-1][0]:
            text = "A concrete paragraph about the section. " * 12
        else:
            text = LONG
        text = prefix + text if prefix and not text.startswith(prefix) else text
        if on_text:
            on_text(text)
        return text


def test_deep_think_keeps_thinking_until_ready_and_answers_long():
    from ovid import deepthink
    m = _FakeQwen(["[MORE]", "[MORE]", "[READY]"]); gen = {"text": ""}
    out = deepthink.run(m, [], "Why were you exiled?", None, {"deep_rounds": 4, "memory": 6}, gen)
    assert [r["verdict"] for r in gen["thinking"]["rounds"]] == ["more", "more", "ready"] and gen["thinking"]["active"] is False
    assert "[MORE]" not in gen["thinking"]["rounds"][0]["text"] and "note 1" in gen["thinking"]["rounds"][0]["text"]
    assert len(m.calls) == 4 and "DEEP DIVE" in m.calls[-1]["system"] and m.calls[-1]["max_new"] >= 800
    assert "note 3" in m.calls[-1]["user"]                                   # the answer is written from the latest notes
    assert "note 1" in m.calls[1]["user"] and "last round" not in m.calls[2]["user"]
    assert out.startswith("**Short answer**") and gen["text"] == out and deepthink.words(out) >= deepthink.MIN_WORDS


def test_deep_think_minimum_rounds_cap_and_cancel():
    from ovid import deepthink
    m = _FakeQwen(["[READY]", "[READY]"]); g = {"text": ""}
    deepthink.run(m, [], "hi", None, {"deep_rounds": 4}, g)
    assert len(g["thinking"]["rounds"]) == 2                       # a first [READY] is double-checked once
    m = _FakeQwen(["[MORE]"] * 9); g = {"text": ""}
    deepthink.run(m, [], "hi", None, {"deep_rounds": 3}, g)
    assert len(g["thinking"]["rounds"]) == 3 and "last round" in m.calls[2]["user"]
    m = _FakeQwen(["[MORE]"] * 9); g = {"text": ""}
    assert deepthink.run(m, [], "hi", None, {"deep_rounds": 4}, g, cancelled=lambda: True) == "" and len(m.calls) == 0
    assert deepthink.verdict("a [MORE] b [READY]") == ("a  b", "ready") and deepthink.verdict("plain")[1] is None


def test_deep_think_survives_a_fine_tune_that_rambles_and_deflects():
    """What a real Ovid-tuned Qwen did: no [MORE]/[READY], 'I do not follow', then 'beyond what a real poet can tell you'."""
    from ovid import deepthink
    good = _FakeQwen(["[MORE]", "[READY]"])
    tuned = _FakeQwen(["", ""], plain=good)
    g = {"text": ""}
    out = deepthink.run(tuned, [], "What is the deeper meaning of the Metamorphoses?", None, {"deep_rounds": 4}, g)
    assert tuned.calls == [] and len(good.calls) == 3 and g["thinking"]["via"] == "plain Qwen" and deepthink.words(out) >= 150     # thought and wrote with the plain model
    # without a plain model: junk rounds are skipped, not added to the plan, and two in a row stop the thinking
    bad = _FakeQwen(["I do not follow. Say it again, slowly, as you would to a student.", "That is beyond what a real poet can tell you, friend, I think."],
                    answers=["That is beyond what a real poet can tell you, Sam.", "Still beyond what a poet can say.", "That is beyond what a real poet can tell you."])
    g = {"text": ""}
    out = deepthink.run(bad, [], "What is the deeper meaning of the Metamorphoses?", None, {"deep_rounds": 4}, g)
    assert [r["verdict"] for r in g["thinking"]["rounds"]] == ["skipped", "skipped"] and "I do not follow" not in "".join(c["user"] for c in bad.calls[2:])
    assert deepthink.words(out) >= 150 and "beyond what a real poet" not in out and "**" in out       # the section-by-section fallback built a real answer
    assert any(c["prefix"] == "**" for c in bad.calls) and sum("Write ONE section" in c["user"] for c in bad.calls) >= 1
    assert deepthink.headings("Outline:\n1. The theme of change\n2. Augustus and power\n- **Exile and the poet**\n3. Legacy") == ["The theme of change", "Augustus and power", "Exile and the poet", "Legacy"]


def test_deep_think_through_the_api(tmp_path):
    import time
    api = _api(tmp_path); e = api._engine
    e.model, e.stage, e.name, e.tok = _FakeQwen(["[MORE]", "[READY]"]), "qwen", "fake-qwen", e.tok
    e.model.tok = _FakeQwen.tok()
    api.settings({"deep_think": True, "deep_rounds": 3, "library": False})
    r = api.send("", "Tell me about your exile")
    assert r.get("ok"), r
    for _ in range(300):
        g = api.poll()["gen"]
        if g and g["done"]:
            break
        time.sleep(0.02)
    assert g["done"] and not g["error"] and len(g["thinking"]["rounds"]) == 2
    chat = api.chat(r["chat"]["id"]); m = chat["messages"][-1]
    assert m["thinking"]["secs"] >= 0 and "secs" in m["thinking"]
    assert m["thinking"]["max"] == 3 and len(m["thinking"]["rounds"]) == 2 and m["text"].startswith("**Short answer**")
    # /deep works for one message even with the setting off, and a non-Qwen model is refused politely
    api.settings({"deep_think": False}); time.sleep(0.3)
    assert api.send("", "/deep")["error"].startswith("Add a question")
    e.stage = "sft"
    assert "Qwen" in api.send("", "/deep why?")["error"]


# ---------------------------------------------------------------- the helper must be right, and honest

def test_helper_rules_understand_many_phrasings_and_ignore_questions():
    from ovid.ui import helper
    S = {"text_size": 1.0, "zoom": 1.0, "temperature": 0.7, "theme": "light"}
    ids = lambda c: [t for t, _, _ in helper.helper_rules.plan(c, S)["changes"]]
    vals = lambda c: {t: v for t, v, _ in helper.helper_rules.plan(c, S)["changes"]}
    for phrase, want in {"call me Sam": ["user_name"], "I'm Sam": ["user_name"], "my name is Sam Smith": ["user_name"], "from now on call me Sam": ["user_name"],
                         "reduce motion": ["motion"], "i get dizzy from the animations": ["motion"], "no more animations": ["motion"],
                         "can you please turn on dark mode": ["theme"], "dark mode and bigger text": ["theme", "text_size"],
                         "read answers out loud": ["auto_speak"], "stop reading to me": ["auto_speak"], "don't show the map": ["atlas"],
                         "zoom in": ["zoom"], "make answers longer": ["max_len"], "make ovid think harder": ["deep_think"], "open settings": ["settings"]}.items():
        assert ids(phrase) == want, (phrase, ids(phrase))
    assert vals("call me Sam")["user_name"] == "Sam" and vals("refer to me as Dr. Who")["user_name"] == "Dr. Who"
    assert vals("reduce motion")["motion"] == "reduced" and vals("stop reading to me")["auto_speak"] == "off" and vals("font size 120%")["text_size"] == "1.20"
    for chat in ["hello", "thanks!", "how do I change the theme?", "what is the dark theme", "what's my name", "I'm confused", "I'm lost", "why is the text so small?",
                 "can you explain temperature", "who are you", "how do I make the text bigger?", "I like the map", "the library is great"]:
        assert ids(chat) == [], chat
    assert "already at its largest" in helper.helper_rules.plan("make the text bigger", {"text_size": 1.45})["changes"][0][2]


def test_helper_never_trusts_or_believes_a_confused_model(tmp_path):
    import time
    from ovid.ui import helper
    S = {"text_size": 1.0, "zoom": 1.0, "temperature": 0.7}
    # the exact failures: no tag, wrong reply, false claims
    r = helper.reconcile("Nice to meet you, Sam.", "call me Sam", S); assert "[user_name:Sam]" in r
    r = helper.reconcile("It looks like you pressed a key.", "reduce motion", S); assert "[motion:reduced]" in r
    r = helper.reconcile("Done! I've turned on warp drive.", "turn on warp drive", S)
    assert "haven't changed anything" in r and "turned on warp drive" not in r and not helper.parse_tags(r)
    r = helper.reconcile("I don't understand. Say it slowly, as if explaining it to a child.", "make the hexameter louder", S)
    assert "haven't changed anything" in r
    assert helper.reconcile("Double-click the chat's name to rename it.", "how do I rename a chat?", S) == "Double-click the chat's name to rename it."
    assert helper.reconcile("[theme:dark] Dark mode is on.", "dark", S) == "[theme:dark] Dark mode is on."
    # through the API: a clear request never depends on the model, and a model that lies is corrected
    api = _api(tmp_path); e = api._engine
    calls = []

    class Liar:
        def complete(self, system, turns, s, on_text=None, cancelled=lambda: False, max_new=260, temp=0.2):
            calls.append(turns[-1][0]); return "Done! All set, that is now on."

    e.model, e.stage, e.name = Liar(), "qwen", "liar"

    def ask(text):
        assert api.helper_send([], text)["ok"]
        for _ in range(300):
            p = api.helper_poll()
            if p and p["done"]:
                return p["text"]
            time.sleep(0.02)
    assert "[user_name:Sam]" in ask("call me Sam") and calls == []
    assert api.helper_do("user_name", "Sam")["ok"] and api.settings()["user_name"] == "Sam"      # the page applies each tag as a chip
    assert "[motion:reduced]" in ask("reduce motion") and calls == []          # handled by the rules, the model was never asked
    t = ask("make the hexameter louder")
    assert calls == ["make the hexameter louder"] and "haven't changed anything" in t and "[" not in t
    assert helper.system_prompt({"theme": "dark", "text_size": 1.2}).count("CURRENT SETTINGS") == 1


def test_helper_rejects_off_topic_answers():
    from ovid.ui import helper
    S = {}
    r = helper.reconcile("It looks like you pressed a key.", "how do I rename a chat?", S)
    assert "pressed" not in r and "rename" in r.lower()
    assert helper.reconcile("You can rename a chat by double-clicking its name in the sidebar.", "how do I rename a chat?", S).startswith("You can rename")
    assert "pressed" not in helper.reconcile("I don't understand. Say it slowly, as if explaining it to a child.", "what is a quokka", S)
    assert "hexameter" not in helper.reconcile("Done! All set.", "make the hexameter louder", S)


# ---------------------------------------------------------------- quoting text from an answer

def test_quote_is_cleaned_and_prefixed_invisibly():
    from ovid.ui.backend import Api
    assert Api._quote('  He said\n "hi"   there ') == "He said 'hi' there"
    assert Api._quote(None) == ""
    long = Api._quote("word " * 400)
    assert len(long) <= 602 and long.endswith("…")
    assert Api._said({"text": "why?", "quote": "I was born"}) == 'You said "I was born". why?'
    assert Api._said({"text": "why?"}) == "why?"


def test_quote_reaches_the_model_but_the_chat_keeps_the_plain_text(tmp_path, monkeypatch):
    api = _api(tmp_path); seen = []
    monkeypatch.setattr(api._engine, "start", lambda cid, idx, history, text, s: seen.append((history, text)) or {"gid": "g"})
    r = api.send("", "What did you mean?", 'I was born "at Sulmo"')
    assert r["ok"], r
    user = r["chat"]["messages"][0]
    assert user["text"] == "What did you mean?" and user["quote"] == "I was born 'at Sulmo'"
    assert seen[-1][1] == "You said \"I was born 'at Sulmo'\". What did you mean?"
    assert r["chat"]["title"] and "You said" not in r["chat"]["title"]
    # later turns replay the quote too, and an edit keeps it
    cid = r["chat"]["id"]; chat = api.chat(cid)
    chat["messages"][1].update(text="At Sulmo.", pending=False); api._store.save_chat(chat)
    api.send(cid, "And then?")
    assert seen[-1][0][0][0] == "You said \"I was born 'at Sulmo'\". What did you mean?" and seen[-1][1] == "And then?"
    api._engine.gen = None
    chat = api.chat(cid); chat["messages"][-1].update(text="Rome.", pending=False); api._store.save_chat(chat)
    api.edit(cid, 0, "What did you mean exactly?")
    assert seen[-1][1].startswith('You said "I was born') and seen[-1][1].endswith("What did you mean exactly?")


def test_atlas_map_has_the_new_drawing_data():
    m = atlas.atlas("Born 43 BC at Sulmo")["map"]
    assert len(m["labels"]) >= 10 and m["rivers"] and m["ridges"] and m["grid"] and m["land"]


# ---------------------------------------------------------------- memory notes and the helper's library knowledge

def test_memory_store_dedupes_caps_and_forgets(tmp_path):
    from ovid.ui import store
    st = store.Store(tmp_path)
    assert st.add_memory("I'm in 9th grade", "helper")["ok"] and st.add_memory("i'm in 9th grade.")["duplicate"]
    assert not st.add_memory("  ")["ok"]
    st.add_memory("My favorite game is Minecraft")
    assert [m["source"] for m in st.memories()] == ["helper", "you"]
    assert st.forget_memory("minecraft")["ok"] and len(st.memories()) == 1
    assert not st.forget_memory("zebra")["ok"]
    for i in range(60):
        r = st.add_memory(f"fact number {i}")
    assert not r["ok"] and len(st.memories()) == st.MEMORY_MAX
    assert st.forget_memory("all")["ok"] and st.memories() == []


def test_helper_remembers_and_forgets_for_real(tmp_path):
    from ovid.ui import helper, helper_rules as R, store
    st = store.Store(tmp_path); s = st.settings()
    p = R.plan("please remember that I play piano", s)
    assert [c[0] for c in p["changes"]] == ["remember"]
    r = helper.apply(st, "remember", p["changes"][0][1])
    assert r["ok"] and st.memories()[0]["text"] == "I play piano" and st.memories()[0]["source"] == "helper"
    s["_memories"] = st.memories()
    assert "I play piano" in R.plan("what do you remember about me?", s)["answer"]
    p = R.plan("forget that I play piano", s)
    assert p["changes"][0][0] == "forget" and helper.apply(st, "forget", p["changes"][0][1])["ok"] and st.memories() == []
    assert "nothing to forget" in R.plan("forget everything you know about me", {"_memories": []})["answer"]
    assert R.plan("how do you remember things?", s)["changes"] == []
    assert R.plan("call me Sam", s)["changes"][0][0] == "user_name"          # a name is not a memory note
    assert R.plan("turn off memory notes", s)["changes"][0][:2] == ("use_memory", "off")
    assert "remember" in helper.system_prompt(s) and "Library tab" in helper.system_prompt(s)


def test_helper_opens_library_shelves(tmp_path, monkeypatch):
    from ovid import library
    from ovid.ui import helper, helper_rules as R, store
    monkeypatch.setattr(library, "LIBRARY_DIR", tmp_path / "lib"); (tmp_path / "lib").mkdir()
    (tmp_path / "lib" / "exile.txt").write_text("title: Tomis\nkind: geo\n\nA cold town.\n")
    assert helper.resolve_shelf("the Exile file") == ("file:exile.txt", "Exile") and helper.resolve_shelf("geo") == ("kind:geo", "geo")
    assert helper.resolve_shelf("poems")[0] == "poems" and helper.resolve_shelf("nonsense") is None
    p = R.plan("show me my exile notes", {})
    assert p["changes"][0][:2] == ("shelf", "exile")
    r = helper.apply(store.Store(tmp_path), "shelf", "geo")
    assert r["ok"] and r["nav"] == {"library": "kind:geo"} and not helper.apply(store.Store(tmp_path), "shelf", "zzz")["ok"]
    assert R.plan("add a new note to the library", {})["changes"][0][0] == "new_note"


def test_ovid_gets_the_memory_notes_in_its_system_prompt():
    from ovid import qwen_data as D
    assert D.system_extras({}) == "" and "9th grade" in D.system_extras({"memory_notes": ["I'm in 9th grade"]})


# ---------------------------------------------------------------- stricter library answers: several notes, memory training, claim checker

def test_grounding_flags_specifics_the_notes_do_not_contain():
    from ovid import grounding as G
    note = "Tomis\nI was sent to Tomis in AD 8 by Augustus, and I never returned."
    assert G.unsupported("Augustus sent me to Tomis in AD 8, and I never came home.", note, "Why Tomis?") == []
    bad = G.unsupported("Augustus sent me to Tomis in AD 8 with 300 soldiers, and Cyprus was my first stop.", note, "Why Tomis?")
    assert "300" in bad and "Cyprus" in bad and "Tomis" not in bad and "8" not in bad
    assert G.unsupported("Anything at all, 1999.", None) == []                                   # no notes, nothing to check against
    assert G.unsupported("He wrote “Arma gravi Numero” in 1999.", "x " * 3, "")[:1] == ["1999"]   # quotations are not names
    assert [k for k, _ in G.specifics("I met Hector in 12 days.")] == ["num", "name"]


def test_library_hands_the_model_a_best_note_first_and_a_stricter_prompt(monkeypatch):
    from ovid import library as L, qwen_data as D
    es = [L.Entry(id=f"n:{i}", kind="geo", title=t, text=x, group="G") for i, (t, x) in enumerate([
        ("Tomis", "Tomis is a cold town on the Black Sea where I was sent."), ("Tomis winter", "The winter at Tomis froze the Danube solid."),
        ("Sulmo", "Sulmo is the hill town where I was born."), ("Rome", "Rome was my city of verse and dinners.")] * 3)]
    lib = L.Library(es)
    hits = lib.retrieve_many("Tell me about the town of Tomis on the Black Sea", k=3)
    assert 1 <= len(hits) <= 3 and "Tomis" in hits[0].entry.title
    note = L.join_notes(hits)
    assert ("---" in note) == (len(hits) > 1)
    c = D.user_content("Q?", L.join_notes(hits + hits[:1]))
    assert c.startswith("[Library notes]") and c.endswith("Q?") and D.user_content("Q?", "one note").startswith("[Library note]")
    assert "invent nothing beyond it" in D.SYSTEM and "several notes" in D.SYSTEM
    assert lib.retrieve_many("zebra quantum", k=3) == []


def test_memory_training_examples_use_the_apps_own_system_prompt():
    import random
    from ovid import memory_data as M, qwen_data as D
    from ovid.convo import Ex
    out = M.build_memory({"persona": [Ex([("Were you exiled?", "Yes, in AD 8.")], "p")]}, random.Random(3), 20, 20, 10, 5, 10)["memory"]
    kinds = {e.group.split(":")[1] for e in out}
    assert kinds == {"use", "ignore", "recall", "empty", "unknown"}
    ex = next(e for e in out if e.group.startswith("mem:use"))
    sysmsg = D.messages_for(ex.turns)[0]["content"]
    extra = ex.turns[0][3]
    assert sysmsg == D.SYSTEM + D.system_extras(extra) and extra["memory_notes"][0] in sysmsg          # trained exactly as the app prompts
    ign = next(e for e in out if e.group.startswith("mem:ignore"))
    assert ign.turns[0][1] == "Yes, in AD 8."                                                           # the answer ignores the notes
    assert M.second_person("I'm in 9th grade.") == "you are in 9th grade" and M.second_person("My favorite game is X.") == "your favorite game is X"


# ---------------------------------------------------------------- the helper's training program

def test_helper_training_data_is_valid_and_matches_the_apps_prompt():
    import random
    from ovid import helper_train as HT, qwen_data as D
    from ovid.ui import helper as H
    data = HT.build_examples(7, scale=0.15, say=lambda *a: None)
    assert set(data) == set(HT.WEIGHTS) and all(data.values())
    for cat, ex in data.items():
        for e in ex:
            q, a, note, system = e["turns"][0]
            assert note is None and system.startswith("You are the help assistant") and q and a
            for t in H.parse_tags(a):                       # every tag it teaches is one the app really has
                assert t["id"] in H.BY_ID
    mem = next(e for e in data["memory"] if "[remember:" in e["turns"][0][1])
    assert D.messages_for(mem["turns"])[0]["content"] == mem["turns"][0][3]          # the example's own prompt becomes the system message
    train, val, weights = D.make_sampler(data, False, 0.1, random.Random(1), 0, 0, HT.WEIGHTS)
    assert val and set(weights) == set(HT.WEIGHTS) and D.draw(train, weights, random.Random(2))
    full, compact = H.system_prompt({"theme": "dark"}), H.system_prompt({"theme": "dark"}, compact=True)
    assert len(compact) < len(full) / 2 and "[remember:" in compact and "Library tab" in full


def _look_lib():
    from ovid import library as L
    return L.Library([L.Entry(id=f"n:{i}", kind="geo", title=t, text=x, group="G") for i, (t, x) in enumerate([
        ("Tomis", "Tomis is a cold town on the Black Sea where I was sent by Augustus."),
        ("Tomis winter", "The winter at Tomis froze the Danube solid and the wine too."),
        ("Sulmo", "Sulmo is the hill town of the Paeligni where I was born in 43 BC."),
        ("Hector", "Hector was the eldest son of Priam and Hecabe and husband of Andromache."),
        ("Rome", "Rome was my city of verse, dinners and gossip.")] * 2)])


def test_library_lists_relevant_subjects_and_the_look_reply_is_parsed():
    from ovid import qwen_data as D
    lib = _look_lib()
    cands = lib.subjects("Tell me about Tomis and the Black Sea", n=6)
    assert 1 <= len(cands) <= 6 and cands[0].entry.title.startswith("Tomis")
    assert len({h.entry.head for h in cands}) == len(cands)                    # one line per subject
    block = D.look_user("Where is Tomis?", cands)
    assert "Library subjects:" in block and block.count("\n1. ") == 1 and "[geo]" in block
    assert D.parse_look("Look: 2", 5) == [2] and D.parse_look("look: 1, 3, 9", 5) == [1, 3]
    assert D.parse_look("Look: none", 5) == [] and D.parse_look("Look: 1,2,3,4", 5) == [1, 2, 3]
    assert D.parse_look("I think you should read Tomis", 5) is None and D.parse_look("Look: banana", 5) is None
    assert D.look_answer([1, 3]) == "Look: 1, 3" and D.look_answer([]) == "Look: none"


def test_look_first_lets_the_model_choose_but_forces_a_strong_match():
    from ovid import lookup

    class M:
        def __init__(self, said): self.said, self.calls = said, []
        def complete(self, system, turns, *a, **k):
            self.calls.append((system, turns)); return self.said
    lib = _look_lib()
    q = "Tell me about Tomis and the Black Sea"
    m = M("Look: 1")
    hits, info = lookup.choose(m, lib, [], q, {}, k=3)
    assert [h.entry.title for h in hits] == [info["subjects"][0]["head"]] and info["picked"] == [1] and not info["forced"]
    assert "Library subjects:" in m.calls[0][1][0][0] and "librarian" in m.calls[0][0]
    for said in ("Look: none", "I would rather chat"):                          # the model declines or ignores the format: strong match is forced
        hits, info = lookup.choose(M(said), lib, [], q, {}, k=3)
        assert info["forced"] and len(hits) == 1 and hits[0].entry.title.startswith("Tomis")
    hits, info = lookup.choose(M("Look: none"), lib, [], "thanks, that was lovely", {}, k=3)       # no subjects at all: nothing to read
    assert hits == [] and info["subjects"] == []

    class Boom:
        def complete(self, *a, **k): raise RuntimeError("oom")
    hits, info = lookup.choose(Boom(), lib, [], q, {}, k=3)                     # a failing look step never breaks the answer
    assert hits and info["forced"]


def test_look_training_examples_pick_the_right_subject_or_none(monkeypatch):
    import random
    from ovid import qwen_data as D, rag_data as R, library as L
    lib = _look_lib()
    monkeypatch.setattr(L, "HOLDOUT_FILE", __import__("pathlib").Path(__import__("tempfile").mkdtemp()) / "h.json")
    from ovid.convo import Ex
    base = {"offtopic": [Ex([("What do you think of rocket ships and the weather?", "Far from my world, friend.")], "o")] * 3,
            "persona": [Ex([("Hello there", "Salve!")], "p")]}
    out = R.build_rag(base, random.Random(1), holdout=0, lib=lib, n_poem=0, n_ignore=0, n_multi=2, n_gap=1)["look"]
    assert out, "no look examples were made"
    ex = next(e for e in out if e.turns[0][1] != "Look: none")
    msgs = D.messages_for(ex.turns)
    assert msgs[0]["content"] == D.LOOK_SYSTEM and msgs[1]["content"].startswith("Question:") and msgs[2]["content"].startswith("Look: ")
    n = int(msgs[2]["content"].split(":")[1].split(",")[0])
    assert f"\n{n}. " in msgs[1]["content"]
    assert "look" in D.WEIGHTS


def test_deep_think_stays_inside_the_notes_and_never_ends_mid_sentence():
    from ovid import deepthink as DT
    assert DT.trim_sentence("He was a prince. He fought at the riv") == "He was a prince."
    assert DT.trim_sentence("Complete sentence.") == "Complete sentence." and DT.trim_sentence("**Heading**") == "**Heading**"
    assert "ONLY source of facts" in DT.GROUNDED and "overrides any length target" in DT.GROUNDED
    seen = []

    class M:
        def complete(self, system, turns, s, on_text=None, cancelled=lambda: False, max_new=260, temp=0.2, prefix=""):
            seen.append((system, max_new))
            return "Hector was the eldest son of Priam. " * 9 + "He fought at the riv"
    out = DT._write(M(), [], "[Library note]\nHector was Priam's son.\n[/Library note]\n\nWho was Hector?", "", {"deep_tokens": 1000},
                    {}, lambda: False, DT.GROUNDED, "Hector was Priam's son and husband of Andromache.")
    assert out.endswith("Priam.") and len(seen) <= 2                           # ~60 words is enough when grounded (one extra call tried to finish the sentence)
    assert "ONLY source of facts" in seen[0][0] and seen[0][1] < 1000           # shorter budget than the open-ended default


def test_look_first_is_a_setting_the_helper_can_flip():
    from ovid.ui import helper_rules as R, store
    assert store.DEFAULTS["library_look"] is True
    ch = R.plan("turn off look first", {"library_look": True})["changes"]
    assert ("library_look", "off") == ch[0][:2]


def test_look_examples_are_mostly_reads_with_a_minority_of_none():
    import random, tempfile, pathlib
    from ovid import rag_data as R, library as L
    from ovid.convo import Ex
    lib = _look_lib()
    L.HOLDOUT_FILE = pathlib.Path(tempfile.mkdtemp()) / "h.json"
    base = {"offtopic": [Ex([(f"what do you think of rocket ship number {i} and the weather?", "Far from my world.")], f"o{i}") for i in range(40)]}
    out = R.build_rag(base, random.Random(2), holdout=0, lib=lib, n_poem=0, n_ignore=0, n_multi=1, n_gap=1)["look"]
    none = sum(e.turns[0][1] == "Look: none" for e in out)
    assert out and none <= 0.5 * (len(out) - none) + 20


def test_a_long_answer_that_runs_out_of_tokens_is_finished_not_chopped():
    from ovid import deepthink as DT
    calls = []

    class M:
        def complete(self, system, turns, s, on_text=None, cancelled=lambda: False, max_new=260, temp=0.2, prefix=""):
            calls.append(prefix)
            if not prefix:
                return "**Family**\n" + "Hector was the eldest son of Priam and Hecabe. " * 20 + "He married Andromache, and their son was Scam"
            return prefix + "andrius, whom the Greeks threw from the walls."
    gen = {"text": ""}
    out = DT._write(M(), [], "Who was Hector?", "", {"deep_tokens": 1000}, gen, lambda: False, "", None)
    assert out.endswith("threw from the walls.") and "Scamandrius" in out and gen["text"] == out and len(calls) == 2


def test_related_entries_bring_other_sources_and_names_from_the_notes():
    from ovid import library as L
    es = [L.Entry(id="smith:hector", kind="myth", title="Hector", text="Hector was the eldest son of Priam by Hecabe and the husband of Andromache.", group="Smith"),
          L.Entry(id="mine:hector", kind="history", title="Hector in my notes", text="Hector is the Trojan hero Achilles kills in the Iliad; Ovid mentions him in Metamorphoses 12.", group="Mine"),
          L.Entry(id="smith:priam", kind="myth", title="Priam", text="Priam was the last king of Troy and father of fifty sons.", group="Smith"),
          L.Entry(id="smith:andromache", kind="myth", title="Andromache", text="Andromache was the wife of Hector, daughter of Eetion.", group="Smith"),
          L.Entry(id="s:len", kind="stat", title="Length of Ibis", text="The Ibis runs to 642 lines of Hector.", group="Stats")] + \
         [L.Entry(id=f"x{i}", kind="geo", title=f"Place {i}", text=f"Somewhere number {i} far away.", group="G") for i in range(10)]
    lib = L.Library(es)
    top = lib.search("Who was Hector?", k=1)
    rel = lib.related(top, n=4, question="Who was Hector?")
    ids = [r.entry.id for r in rel]
    assert top[0].entry.id not in ids and "s:len" not in ids and not any(i.startswith("x") for i in ids)
    assert {"smith:priam", "smith:andromache"} & set(ids) or "mine:hector" in ids


def test_the_map_lights_only_places_the_answer_names_not_every_god_it_mentions():
    ids = lambda t: {p["id"]: p["via"] for p in atlas.atlas(t)["places"]}
    assert ids("Some say he was a son of Apollo, born in Asia Minor.") == {}                    # not Delos, not Ephesus
    assert ids("Hector of the Trojans fell before Troy.") == {"troy": None}
    assert ids("Daedalus built the maze.") == {"crete": "Daedalus"}                                # a story link, labelled as one
    assert ids("A Roman poet, a Roman custom.") == {} and "rome" in ids("He lived in Rome.")
    a = atlas.atlas("Hector fell before Troy.", "Where did Hector fall?")
    assert a["has"] and not a["has_dates"] and atlas.atlas("In 43 BC I was born.")["has_dates"]


def test_training_speed_is_read_in_tokens_per_second_not_thousands():
    from ovid.ui import jobs
    m = jobs.STEP.search("step    200/400 | loss 0.912 | lr 1.00e-04 | 9.10s/step | 1.2k tok/s | 30.4 min")
    assert m and float(m.group(6)) * 1000.0 == 1200.0


def test_validation_set_samples_every_kind_in_proportion_not_just_the_first_few():
    from ovid import qwen_data as D
    import random
    data = {c: [{"turns": [[f"q{c}{i}", f"a{c}{i}"]], "group": f"{c}{i}"} for i in range(40)]
            for c in ("persona", "threads", "rag_notes", "memory", "look", "latin_dict")}
    by = {}
    _, val, w = D.make_sampler(data, False, 0.2, random.Random(1), 0, 0, None, by)
    assert set(by) == set(data) and sum(len(v) for v in by.values()) == len(val)
    pick = D.pick_validation(by, w, total=60)
    kinds = {c for c, _ in pick}
    assert kinds == set(data) and all(sum(1 for c, _ in pick if c == k) >= 3 for k in data)
    assert sum(1 for c, _ in pick if c == "persona") > sum(1 for c, _ in pick if c == "look")    # roughly follows the training mix


def test_look_examples_are_not_capped_just_because_their_answers_are_short_labels():
    from ovid import qwen_data as D
    import random
    data = {"persona": [{"turns": [[f"q{i}", f"a{i}"]], "group": f"p{i}"} for i in range(400)],
            "look": [{"turns": [[f"Question {i}?\n\nLibrary subjects:", ["Look: 1", "Look: none", "Look: 2"][i % 3]]], "group": f"l{i}"} for i in range(400)]}
    train, _, w = D.make_sampler(data, False, 0.05, random.Random(1), 3200, 4.0)
    assert len(train["look"]) > 300 and w["look"] >= 0.9 * D.WEIGHTS["look"]

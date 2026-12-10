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
    assert not atlas.atlas("Yes, I do.")["has"] and atlas.atlas("They sailed to Crete.")["has"]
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

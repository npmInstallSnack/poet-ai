"""Backend tests for the desktop app (no window, no model needed)."""
import time
from pathlib import Path

from ovid.ui import store as S, tts, backend


def test_store_chats_roundtrip(tmp_path):
    st = S.Store(tmp_path)
    c = st.new_chat()
    c["messages"].append({"role": "user", "text": "Were you exiled?"})
    st.save_chat(c)
    assert st.get_chat(c["id"])["messages"][0]["text"] == "Were you exiled?"
    assert st.list_chats()[0]["id"] == c["id"]
    st.delete_chat(c["id"])
    assert st.list_chats() == []


def test_settings_defaults_and_patch(tmp_path):
    st = S.Store(tmp_path)
    assert st.settings()["theme"] == "system"
    assert st.set_settings({"theme": "dark", "bogus": 1})["theme"] == "dark"
    assert "bogus" not in st.settings()


def test_speech_cleaning():
    out = tts.clean_for_speech("[library: x]\nSalve!  *Ovid*")
    assert "library" not in out and "Salve" in out


def test_build_commands_and_validation(tmp_path):
    api = backend.Api(S.Store(tmp_path))
    r = api.train_preview({"mode": "download"})
    assert "download" in r["commands"][0]
    bad = api.train_preview({"mode": "chat", "preset": "nope"})
    assert "error" in bad
    r = api.train_preview({"mode": "chat", "preset": "tiny", "device": "cpu", "batch_size": 99999})
    if "commands" in r:
        assert "--batch-size 512" in r["commands"][0]          # clamped


def test_notes_save_and_delete(tmp_path, monkeypatch):
    from ovid import library
    monkeypatch.setattr(library, "LIBRARY_DIR", tmp_path / "lib")
    api = backend.Api(S.Store(tmp_path))
    assert "error" in api.note_save({"title": "", "text": ""})
    r = api.note_save({"title": "My cat", "kind": "fact", "text": "I had a cat named Corinna.\n=== sneaky"})
    assert r["ok"]
    mine = next(f for f in r["notes"] if f["file"] == "my_notes.txt")["entries"]
    assert len(mine) == 1 and mine[0]["title"] == "My cat" and "\n===" not in (tmp_path / "lib" / "my_notes.txt").read_text().split("\n===\n")[0]
    r = api.note_delete(0)
    assert next(f for f in r["notes"] if f["file"] == "my_notes.txt")["entries"] == []


def test_titles_name_the_topic():
    from ovid.ui.titles import make_title as t
    assert t("hello") == "Saying hello" and t("Were you exiled?") == "Were you exiled"
    assert t("tell me about Hector") == "Hector"
    assert t("Could you please tell me what the story of Daedalus and Icarus was about and why it matters?") == "Story of Daedalus and Icarus"
    assert t("anything", note=("fact", "Born at Sulmo")) == "Born at Sulmo"
    assert t("Do you have lines about a storm?", note=("poem_eng", "Metamorphoses 11, lines 787-792 (English translation)")) == "Lines from Metamorphoses 11"
    assert t("/image x", image_prompt="a laurel wreath on marble") == "A laurel wreath on marble" and t("") == "New chat"


def test_image_style_layers_your_words_on_top():
    from ovid.ui import images
    g = images.ImageGen.full_prompt
    assert g("a wreath", {"img_preset": "fresco", "img_custom": ""}).startswith("a wreath, ancient Roman fresco")
    assert g("a wreath", {"img_preset": "none", "img_custom": ""}) == "a wreath"
    assert g("a wreath", {"img_preset": "watercolor", "img_custom": "moody, blue hour"}) == "a wreath, soft watercolor painting, loose washes, visible paper texture, moody, blue hour"
    assert g("a wreath", {"img_preset": "custom", "img_custom": "neon"}) == "a wreath, neon"


def test_names_pins_gallery_and_instructions(tmp_path, monkeypatch):
    from ovid import qwen_data
    from ovid.ui import backend, images, store
    api = backend.Api(store.Store(tmp_path))
    c = api._store.new_chat(); c["messages"] = [{"role": "user", "text": "hi"}, {"role": "assistant", "text": "cap", "images": ["abcdefabcdef"], "prompt": "a wreath", "ts": 5}]
    api._store.save_chat(c); (tmp_path / "images").mkdir(exist_ok=True); (tmp_path / "images" / "abcdefabcdef.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    assert api.pin_chat(c["id"], True) and api.chats()[0]["pinned"] and api.chats()[0]["images"] == 1
    t0 = api.chats()[0]["updated"]; api.rename_chat(c["id"], "My wreaths"); assert api.chats()[0]["updated"] == t0 and api.chats()[0]["title"] == "My wreaths"
    g = api.gallery(); assert [x["id"] for x in g] == ["abcdefabcdef"] and g[0]["prompt"] == "a wreath" and g[0]["chat_title"] == "My wreaths"
    api.image_delete("abcdefabcdef"); assert api.gallery() == [] and api.chat(c["id"])["messages"][1]["images"] == []
    api.rename_model("tiny_sft.pt", "  My tiny Ovid "); assert api.settings()["model_names"] == {"tiny_sft.pt": "My tiny Ovid"}
    assert next(m for m in api.models() if m["file"] == "tiny_sft.pt")["alias"] == "My tiny Ovid" if any(m["file"] == "tiny_sft.pt" for m in api.models()) else True
    api.rename_model("tiny_sft.pt", ""); assert api.settings()["model_names"] == {}
    x = qwen_data.system_extras({"user_name": "Sam", "custom_chat": "Be brief."})
    assert "called Sam" in x and "Be brief." in x and qwen_data.system_extras({}) == ""


def test_library_kinds_are_free_and_files_are_shelves(tmp_path, monkeypatch):
    from ovid import library
    monkeypatch.setattr(library, "LIBRARY_DIR", tmp_path / "lib")
    monkeypatch.setattr(library, "INDEX_FILE", tmp_path / "none.jsonl")
    assert [library.clean_kind(k) for k in ("Geo", " meta ", "Latin!", "stat", "poem_lat", "", None)] == ["geo", "meta", "latin", "note", "note", "note", "note"]
    assert library.pretty_name("my_notes") == "My Notes" and library.pretty_name("childhood") == "Childhood"
    (tmp_path / "lib").mkdir()
    (tmp_path / "lib" / "exile.txt").write_text("title: Tomis\nkind: geo\ntags: black sea\n\nA cold town on the Black Sea.\n===\ntitle: Why\nkind: history\n\nAugustus acted in AD 8.\n")
    ents = library.note_entries()
    assert {e.kind for e in ents} == {"geo", "history"} and {e.group for e in ents} == {"Exile"}
    api = backend.Api(S.Store(tmp_path))
    api.note_save({"title": "Childhood note", "kind": "Meta", "text": "I loved poetry as a boy.", "file": "childhood.txt"})
    assert api.file_create("Politics")["file"] == "politics.txt" and "error" in api.file_create("politics")
    shelves = api._engine.library and api.lib_shelves()
    assert {f["name"] for f in shelves["files"]} >= {"Exile", "Childhood", "Politics"} and {k["kind"] for k in shelves["kinds"]} == {"geo", "history", "meta"}
    b = api.lib_browse("file:exile.txt")
    assert b["total"] == 2 and all(i["group"] == "Exile" for i in b["items"])
    assert api.lib_browse("kind:meta")["items"][0]["title"] == "Childhood note"
    assert api.lib_browse("file:exile.txt", "black sea")["total"] == 1 and api.lib_browse("file:exile.txt", "augustus ad")["total"] == 1 and api.lib_browse("file:exile.txt", "zzz")["total"] == 0
    # move a note to another file, keeping a backup of the file the app rewrote
    r = api.note_save({"idx": 0, "src": "exile.txt", "file": "politics.txt", "title": "Tomis", "kind": "geo", "text": "A cold town."})
    assert [e["title"] for e in next(f for f in r["notes"] if f["file"] == "politics.txt")["entries"]] == ["Tomis"]
    assert (tmp_path / "lib" / "exile.txt.bak").exists()
    assert api.file_rename("politics.txt", "Power")["file"] == "power.txt"
    api.file_delete("power.txt")
    assert not (tmp_path / "lib" / "power.txt").exists() and (tmp_path / "lib" / "power.txt.deleted").exists()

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

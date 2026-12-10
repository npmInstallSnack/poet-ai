"""Run from the repo root with:  python -m pytest tests   (needs the downloaded data: python -m ovid download)"""
import random
import types

import pytest

from ovid import ask, library as L, prepare, rag_data
from ovid import tokenizer as T
from ovid.convo import Ex
from ovid.paths import RAW

pytestmark = pytest.mark.skipif(not (RAW / "ovid").exists(), reason="run `python -m ovid download` first")


@pytest.fixture(scope="module")
def lib():
    return L.load(rebuild=True)


def test_stemmer_unifies_forms():
    assert L.stem("exiled") == L.stem("exile") == L.stem("exiles")
    assert L.stem("translated") == L.stem("translation")


def test_parse_notes_format():
    txt = "title: A\nkind: opinion\ntags: x, y\nq: one? | two?\n\nBody text here.\n===\ntitle: B\n\nSecond."
    got = L.parse_notes(txt, "f")
    assert [m["title"] for m, _, _ in got] == ["A", "B"]
    assert got[0][0]["q"] == "one? | two?" and got[1][1] == "Second."


def test_retrieval_finds_the_right_things(lib):
    h = lib.retrieve("Why does the Fasti stop at June?")
    assert h and h.entry.id.startswith("starter") and "Fasti" in h.entry.text
    h = lib.retrieve("How many lines does the Tristia have?")
    assert h and h.entry.kind == "stat" and "Tristia" in h.entry.title
    h = lib.retrieve("storm at sea")
    assert h and h.entry.kind.startswith("poem")


def test_no_retrieval_for_nonsense_or_modern_things(lib):
    for q in ["asdkfjhasd", "What is pizza?", "hello", "0934-5089034567547", "Who are you?"]:
        assert lib.retrieve(q) is None, q


def test_persona_questions_are_not_hijacked(lib):
    assert lib.retrieve("Were you exiled?") is None
    assert lib.retrieve("Who was Daphne?") is None            # the persona tells that story


def test_stats_are_computed_not_typed(lib):
    e = lib.by_id["stat:lines:Metamorphoses"]
    n = sum(len(u.lines) for u in __import__("ovid.corpus", fromlist=["x"]).load_ovid()["Metamorphoses"]["lat"])
    assert f"{n:,}" in e.text


def test_held_out_entries_are_never_trained_on(lib, tmp_path, monkeypatch):
    monkeypatch.setattr(L, "HOLDOUT_FILE", tmp_path / "held.json")      # do not clobber the real hold-out list
    rng = random.Random(0)
    base = {"persona": [Ex([("Hello", "Salve!")], "p0")], "offtopic": [Ex([("What is pizza?", "Unknown.")])]}
    out = rag_data.build_rag(base, rng, holdout=0.3, n_poem=150, n_ignore=60, lib=lib)
    held = set(__import__("json").loads(L.HOLDOUT_FILE.read_text()))
    assert held and out["rag_poem"]
    for cats in out.values():
        for ex in cats:
            for t in ex.turns:
                if len(t) > 2:
                    assert ex.group.split(":", 1)[1] not in held, ex.group
    # and every positive example really copies its note
    for ex in out["rag_poem"][:20]:
        q, a, note = ex.turns[-1]
        body = note.split("\n", 1)[1]
        assert body.split("\n")[0] in a


def test_note_is_masked_out_of_the_loss():
    class Stub:
        def encode_batch(self, xs):
            return [types.SimpleNamespace(ids=[20 + ord(c) % 50 for c in x]) for x in xs]
    ex = {"c": [Ex([("ab", "cd", "NN")], "g")] * 3}
    rows = prepare.encode_sft(ex, Stub(), 64, 0.5, 0.0, random.Random(0))["c"]
    ids, mask = (rows["train"] + rows["val"])[0]
    # <|myth|> N N <|user|> a b <|ovid|> | c d <|end|>
    assert ids[0] == T.MYTH and list(mask) == [0, 0, 0, 0, 0, 0, 0, 1, 1, 1]


def test_prompt_matches_training_format(lib):
    class Tok:
        def encode(self, s):
            return types.SimpleNamespace(ids=list(range(len(s) // 4)))
    p, hit = ask.make_prompt([("Hello", "Salve!", None)], "How many lines does the Tristia have?", lib, Tok(), 4096, 100)
    assert p.startswith("<|user|>Hello<|ovid|>Salve!<|end|><|myth|>")
    assert p.endswith("<|user|>How many lines does the Tristia have?<|ovid|>") and hit

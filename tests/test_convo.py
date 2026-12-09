"""Run from the repo root with:  python -m pytest tests   (or  PYTHONPATH=. python tests/test_convo.py)"""
import json
import random
import types

import numpy as np

from ovid import convo as V
from ovid import prepare
from ovid import tokenizer as T
from ovid.paths import HANDWRITTEN


def test_answer_lead_grammar():
    r = random.Random(0)
    cases = [("Were you exiled?", "y", "I was"), ("Did Augustus forgive you?", "n", "he did"),
             ("Is love an art?", "y", "it is"), ("Are you an AI?", "y", "I am"), ("Can I trust you?", "y", "you can"),
             ("Did you hate him?", "n", "I did"), ("Do you like war?", "n", "I do")]
    for q, pol, must in cases:
        for _ in range(20):                       # every random variant must contain the right agreement
            lead = V.answer_lead(q, pol, r)
            low = lead.lower().replace("n't", " not").replace("cannot", "can not").replace("'m", " am")
            words = must.lower().split()
            assert all(w in low for w in words), (q, lead)
            assert lead.lower().startswith(("yes", "no", "i ", "he ", "it ", "you ", "indeed")), lead
    assert V.answer_lead("Who were you?", "y", r) is None
    assert V.answer_lead("Tell me about Rome", "y", r) is None


def test_strip_lead_no_doubling():
    assert V.strip_lead("Yes, a brother older than me.") == "A brother older than me."
    assert V.strip_lead("Never. I begged Augustus.") == "I begged Augustus."
    assert V.strip_lead("Because love is more fun.") == "Love is more fun."
    assert V.strip_lead("Yes.") == "Yes."                      # never strips down to nothing


def test_every_yesno_persona_question_is_labelled():
    yn = V.load_yesno()
    missing = [q for d in V.load_persona() for q in d["q"] if V.is_yesno_form(q) and q not in yn]
    assert not missing, missing


def test_threads_point_at_real_persona_answers():
    persona = {q for d in V.load_persona() for q in d["q"]}
    for th in json.loads((HANDWRITTEN / "threads.json").read_text())["threads"]:
        assert th["turns"][0].get("ctx") is None or not th["turns"][0]["ctx"], th["id"]
        for t in th["turns"]:
            assert t["a"] in persona, (th["id"], t["a"])
            assert t["q"], th["id"]


def test_persona_answers_start_with_matching_yes_no():
    r = random.Random(1)
    for e in V.persona_examples(r):
        q, a = e.turns[0]
        if V.is_yesno_form(q) and V.load_yesno().get(q) == "y":
            assert not a.startswith("No"), (q, a)
        if V.load_yesno().get(q) == "n":
            assert not a.startswith("Yes"), (q, a)


def test_exile_thread_flows():
    r = random.Random(2)
    ex = V.thread_examples(r)
    full = [e for e in ex if e.group == "t-exile"][0]
    assert full.turns[0][1].startswith(("Yes", "I was", "Indeed")), full.turns[0]
    assert "Augustus" in full.turns[1][1]                       # "Why?" -> the reason, not a random fact


def test_confused_never_invents():
    r = random.Random(3)
    ex = V.confused_examples(r)
    assert len(ex) > 500
    assert all(e.turns[0][1] in V.CONFUSED or any(e.turns[0][1] in v for v in V.VAGUE.values()) for e in ex)


def test_encode_sft_masks_only_ovid_turns():
    class Stub:                                       # one token per character, offset from the specials
        def encode_batch(self, xs):
            return [types.SimpleNamespace(ids=[20 + ord(c) % 50 for c in x]) for x in xs]
    ex = {"c": [V.Ex([("ab", "cd"), ("e", "fg")], "g1"), V.Ex([("x", "y")], "g2")]}
    out = prepare.encode_sft(ex, Stub(), 64, 0.0, 0.5, random.Random(0))
    rows = out["c"]["train"] + out["c"]["val"]
    two = [r for r in rows if len(r[0]) > 8][0]
    ids, mask = two
    # <|user|> a b <|ovid|> | c d <|end|> | <|user|> e <|ovid|> | f g <|end|>
    assert list(mask) == [0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1]
    assert ids[0] == T.USER and ids[3] == T.OVID and ids[6] == T.END
    assert len(out["c"]["val"]) == 1                            # one whole group held out


def test_dialogue_extraction_has_conversations():
    r = random.Random(4)
    ex = V.dialogue_examples(r, n=300)
    assert len(ex) > 100
    assert any(len(e.turns) > 1 for e in ex)
    assert all(a and q for e in ex for q, a in e.turns)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)

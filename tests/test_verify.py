"""The quote checker and the follow-up lookup."""
import pytest

from ovid import ask, library as L
from ovid.verify import QuoteChecker


@pytest.fixture(scope="module")
def checker():
    return QuoteChecker(L.load())


def test_real_line_is_verified_with_its_source(checker):
    r = checker.check("I opened the Amores: Qui modo Nasonis fueramus quinque libelli, Tres sumus; hoc illi praetulit auctor opus.")
    assert r and r[0]["status"] == "verified" and r[0]["source"].startswith("Amores 1.ep")


def test_invented_line_is_flagged(checker):
    r = checker.check("The most famous line of the Ars Amatoria: Et dixit, et ipse se mutatus amavi.")
    assert r and r[0]["status"] == "unverified"


def test_plain_english_and_dictionary_answers_are_left_alone(checker):
    assert checker.check("Rome was founded by Romulus and the poem begins with the creation of the world out of chaos.") == []
    assert checker.check("Salve, if you greet one person; salvete, if more. Farewell is vale, or valete for many.") == []
    assert checker.check("Amor is love, as a feeling and as the god, Cupid. Its verb is amare, to love.") == []


def test_follow_ups_look_up_what_ovid_just_said():
    hist = [("quote something", "Tres sumus; hoc illi praetulit auctor opus.", None)]
    assert ask.retrieval_query(hist, "Cite a source for that").startswith("Tres sumus")
    assert ask.retrieval_query(hist, "Were you exiled?") == "Were you exiled?"
    assert ask.retrieval_query([], "cite a source") == "cite a source"                      # nothing to refer back to
    lib = L.load()
    hit = lib.retrieve(ask.retrieval_query(hist, "Where is that from?"))
    assert hit and hit.entry.head.startswith("Amores 1.ep")

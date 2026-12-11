"""Retrieval-time fixes for 'my father's disapproval' going wrong: story poems are not evidence about Ovid's life, notes say who
speaks, and quotations are checked after the fact.  None of this needs retraining."""
from ovid import deepthink, library as L, quotes

DAPHNE = ("Did fold about hir fathers necke with fauning armes: and sed: Deare father, graunt me while I live my maidenhead for to have, "
          "as to Diana here tofore hir father freely gave. Thy father (Daphne) could consent to that thou doest require, but that thy "
          "beautie and thy forme impugne thy chaste desire: So that thy will and his consent are nothing in this case.")
HOMER = "Often my father said: why try a useless art? Even Homer left no wealth."


def lib():
    return L.Library([
        L.Entry(id="p1", kind="poem_eng", title="Metamorphoses 1", cite="Metamorphoses 1, lines 480-486 (English translation)", source="Perseus", eng=DAPHNE),
        L.Entry(id="p2", kind="poem_eng", title="Tristia 4.10", cite="Tristia 4.10, lines 21-26 (English translation)", source="Perseus", eng=HOMER),
        L.Entry(id="n1", kind="history", title="My father", text="My father wanted me in the law courts and public life, and thought poetry useless.", group="Childhood"),
    ])


def test_personal_questions_do_not_find_story_poems():
    q = "write a personal piece on how your father's disapproval affected your poetry throughout your life"
    assert L.personal(q)
    ids = {h.entry.id for h in lib().search(q, k=5)}
    assert "p1" not in ids and ids & {"p2", "n1"}
    assert "p1" not in {h.entry.id for h in lib().subjects(q, n=6)}


def test_story_questions_still_find_story_poems():
    l = lib()
    assert not L.personal("What did Daphne's father say to her?")
    assert "p1" in {h.entry.id for h in l.search("What did Daphne's father say to her?", k=3)}
    assert not L.personal("What do you say about life in the Metamorphoses?")          # names a story work: keep the poems
    assert L.personal("tell me about your exile")
    assert "p1" in {h.entry.id for h in l.search("Metamorphoses: how does the father react when you tell the story of Daphne", k=3)}


def test_related_entries_also_skip_story_poems_for_personal_questions():
    l = lib()
    hits = l.search("your father wanted a public career", k=1)
    rel = l.related(hits, n=4, question="your father and your life")
    assert all(not L.story_poem(r.entry) for r in rel)


def test_notes_say_who_is_speaking_but_the_trained_format_is_untouched():
    l = lib()
    story, auto, note = l.by_id["p1"], l.by_id["p2"], l.by_id["n1"]
    assert "never by Ovid" in story.labeled() and story.labeled().startswith(story.head)
    assert "the 'I' is Ovid" in auto.labeled()
    assert "keeps" in note.labeled()
    assert L.join_notes([story]) == story.note()                                        # training format: no label
    assert "[What this is:" in L.join_notes([story, auto], labeled=True)


ESSAY = (
    'When I first ventured into public life I wished to please my father. His words, "Did fold about hir fathers necke with fauning '
    "armes: and sed: Deare father, graunt me while I live my maidenhead for to have, as to Diana here tofore hir father freely gave\", "
    "were a constant reminder of his disappointment. He told me, \"Even Homer left no wealth\". "
    'In the Ars Amatoria I wrote "Do not be deceived by the beauty of the eyes, but rather by the voice and the charm of the tongue". '
    "I left the courts anyway."
)
NOTES = L.join_notes([x.note() for x in [L.Entry(id="p1", kind="poem_eng", title="Metamorphoses 1", cite="Metamorphoses 1, lines 480-486 (English translation)", eng=DAPHNE),
                      L.Entry(id="p2", kind="poem_eng", title="Tristia 4.10", cite="Tristia 4.10, lines 21-26 (English translation)", eng=HOMER)]])


def test_audit_catches_the_misattributed_and_the_invented_quotation():
    found = quotes.audit(ESSAY, NOTES, "your father")
    why = {p["why"] for p in found}
    assert why == {"story poem", "not in notes"}
    assert len(found) == 2                                       # the short Homer quote is under five words: left alone
    clean = quotes.scrub(ESSAY, found)
    assert "Daphne" not in clean and "hir fathers" not in clean and "voice and the charm" not in clean
    assert "I left the courts anyway." in clean and "When I first ventured into public life" in clean
    assert quotes.describe(found) and all("“" in d for d in quotes.describe(found))


def test_a_real_quote_from_the_notes_passes_even_with_small_edits():
    ok = 'He asked: "Often my father said, why try a useless art? Even Homer left no wealth." I listened.'
    assert quotes.audit(ok, NOTES, "") == []
    assert quotes.audit('He said "Often my father said why try a useless art... Even Homer left no wealth"', NOTES, "") == []


def test_a_story_quote_is_fine_when_not_credited_to_a_real_person():
    text = 'In the first book Daphne is told: "Thy father (Daphne) could consent to that thou doest require, but that thy beautie and thy forme impugne thy chaste desire".'
    assert quotes.audit(text, NOTES, "") == []


def test_quotes_from_the_question_or_conversation_are_allowed():
    q = "Explain this line: \"Arma virumque cano Troiae qui primus ab oris\""
    assert quotes.audit('You gave me "Arma virumque cano Troiae qui primus ab oris" and that is Vergil.', NOTES, q) == []


def test_deep_think_removes_bad_quotes_and_reports_them():
    gen = {"text": ESSAY}
    out = deepthink._audit(gen, ESSAY, NOTES, "your father", [])
    assert out == gen["text"] and "voice and the charm" not in out and len(gen["removed"]) == 2
    gen2 = {"text": "Plain answer."}
    assert deepthink._audit(gen2, "Plain answer.", NOTES, "x", []) == "Plain answer." and "removed" not in gen2
    assert deepthink._audit({}, ESSAY, None, "x", []) == ESSAY                       # no notes: nothing to check against


def test_library_note_tags_never_show_in_the_thinking():
    assert "[Library notes]" not in deepthink.verdict("[Library notes]\nMy plan is X.\n[/Library notes]")[0]

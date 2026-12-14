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


# ---------------------------------------------------------------- profreader, smarter lookup, reading while thinking
import pytest

from ovid import profreader, refcheck

pytest.importorskip("spellchecker")


def test_profreader_fixes_real_typos_and_leaves_everything_else_alone():
    p = profreader.Proofreader(known=["tomis", "daphne"])
    out = p.fix("Teh exile was definately hard, becuase I recieve no letters. Daphne fled to Tomis; thee hath wich.")
    assert out == "The exile was definitely hard, because I receive no letters. Daphne fled to Tomis; thee hath which."
    safe = 'Colour and travelled are fine. "Teh quote stays" and `teh code`, *teh italics*. Arma virumque cano Troiae qui primus ab oris.'
    assert p.fix(safe) == safe                                   # British spellings, quotes, code, italics, Latin
    assert profreader.Proofreader().fix("Hector, Priam and Tomis") == "Hector, Priam and Tomis"            # names untouched


def test_profreader_never_touches_the_word_still_being_written():
    p = profreader.Proofreader()
    assert p.fix("The poet wrote beautfu", final=False) == "The poet wrote beautfu"
    assert p.fix("The poet wrote beautful ", final=False) == "The poet wrote beautiful "
    grow = ""
    for ch in "He was definately an exile, teh poet.":
        grow += ch
        shown = p.fix(grow, final=False)
        assert shown.startswith("He was ") or len(grow) < 8
    assert p.fix(grow, final=True) == "He was definitely an exile, the poet."


def test_profreader_uses_the_notes_and_library_words():
    assert profreader.Proofreader().fix("The pyrrhic stuff") == "The pyrrhic stuff"
    p = profreader.for_library(lib(), "Often my father said: why try a useless art?")
    assert p.is_known("homer") and p.is_known("maidenhead") and p.fix("teh maidenhead") == "the maidenhead"


def test_profreader_streams_chunks_and_keeps_open_quotes_intact():
    p = profreader.Proofreader()
    out = "".join(p.feed(c) for c in ["Teh poe", "t wrote 'hello' and ", 'said "teh', ' quote" definately ', "well."]) + p.flush()
    assert out == 'The poet wrote \'hello\' and said "teh quote" definitely well.'


def test_a_misspelled_work_name_still_finds_the_poem():
    l = lib()
    assert [h.entry.id for h in l.search("what does Trista say about my father", k=3)][:1] == ["p2"]
    q, fixes = l.correct_query("Tell me about Tristea")
    assert "Tristia" in q
    q2, _ = l.correct_query("the art of love")
    assert "Ars Amatoria" in q2 and "Metamorphoses" in L.add_work_names("Metamorphosis themes")
    assert l.fuzzy("daphnee") is None or l.fuzzy("daphnee")                      # never crashes on unseen terms


def test_a_named_citation_is_looked_up_directly():
    l = L.Library([L.Entry(id=f"t{i}", kind="poem_eng", title=t, cite=f"{t}, lines 1-6 (English translation)", eng=f"line about something number {i} " * 4)
                   for i, t in enumerate(["Tristia 4.10", "Tristia 4.1", "Metamorphoses 15", "Metamorphoses 1", "Metamorphoses 10"])])
    assert [h.entry.title for h in l.by_cite("what happens in Tristia 4.10?")] == ["Tristia 4.10"]
    assert [h.entry.title for h in l.by_cite("book 15 of the Metamorphoses")] == ["Metamorphoses 15"]
    assert [h.entry.title for h in l.search("Tell me about Metamorphoses 1", k=3)][0] == "Metamorphoses 1"
    assert L.citations("Ex Ponto 2.3 and tristia 4") == [("Epistulae ex Ponto", "2", "3"), ("Tristia", "4", "")]


def test_reference_check_flags_only_real_contradictions():
    t = ("In Metamorphoses 6, the goddess Minerva transforms herself. The transformation of Orpheus in Metamorphoses 15 is moving. "
         "Daphne in Metamorphoses 1 flees. Orpheus sings in book 10 of the Metamorphoses. Proserpina in Metamorphoses 13 is taken.")
    found = refcheck.audit(t)
    assert [p["figure"] for p in found] == ["Orpheus", "Proserpina"]
    clean = refcheck.scrub(t, found)
    assert "Orpheus in Metamorphoses 15" not in clean and "Daphne in Metamorphoses 1 flees" in clean and "book 10" in clean
    assert refcheck.describe(found)[0].startswith("Orpheus is in Metamorphoses 10, 11")
    assert refcheck.audit("Hector and Priam in Metamorphoses 12.") == []


class _Think:
    """Scripted stand-in for Qwen: thinking replies play back in order, the writer returns `answer`."""
    class _Tok:
        def __call__(self, t, add_special_tokens=False):
            return {"input_ids": list(range(len(t.split())))}

    def __init__(self, rounds, answer):
        self.rounds, self.answer, self.calls, self.tok = list(rounds), answer, [], self._Tok()

    def plain(self):
        return self

    def complete(self, system, turns, s, on_text=None, cancelled=lambda: False, max_new=260, temp=0.2, prefix=""):
        self.calls.append({"system": system, "user": turns[-1][0]})
        out = self.rounds.pop(0) if "private thinking mind" in system else self.answer
        if on_text:
            on_text(out)
        return out


NOTES_A = "- He wanted public life for me, as the poem says (notes).\n- Homer left no wealth (notes).\n- Outline: father, Homer, verse, exile (sure). " * 3


def test_deep_think_reads_the_library_when_it_asks_and_uses_what_it_finds():
    from ovid import deepthink
    l = lib()
    long_answer = "**Short answer** My father wanted the courts for me. " + "He said Homer left no wealth, and I wrote verse anyway. " * 30
    m = _Think([NOTES_A.replace("(notes)", "(sure)") + "\nSearch: Tristia 4.10\nSearch: none\n[MORE]",
                "- Checked: Homer left no wealth (notes). Father wanted public life (notes). The Tristia poem is Ovid speaking (notes). Outline: courts, Homer, verse.\n[READY]"],
               long_answer)
    g = {"text": ""}
    out = deepthink.run(m, [], "write about your father's disapproval", None, {"deep_rounds": 4}, g, lib=l)
    r1, r2 = g["thinking"]["rounds"][:2]
    assert r1["reads"][0]["query"] == "Tristia 4.10" and r1["reads"][0]["found"] and "Tristia 4.10" in r1["reads"][0]["found"][0]
    assert "Search:" not in r1["text"]
    assert "Often my father said" in m.calls[1]["user"] and "[What this is: A poem in which Ovid speaks" in m.calls[1]["user"]       # round 2 really reads it
    assert "found Tristia 4.10" in m.calls[1]["user"]
    assert [h.entry.id for h in g["_read"]] == ["p2"] and "Often my father said" in g["_deep_note"]
    assert "HONESTY RULE" in m.calls[0]["system"] and "LIBRARY RULE" in m.calls[1]["system"]
    assert deepthink.words(out) > 150 and g["text"] == out


def test_deep_think_stops_when_a_round_only_copies_the_last_one():
    from ovid import deepthink
    notes = "- Augustus relegated the poet to Tomis in AD 8, the poems say (sure). Outline: cause, journey, life, legacy. " * 3
    m = _Think([notes + "\n[MORE]", notes + "\n[MORE]", "should never be asked"], "**Answer** " + "A real sentence about exile. " * 40)
    g = {"text": ""}
    deepthink.run(m, [], "why exile?", None, {"deep_rounds": 4, "deep_min": 1}, g)
    rounds = g["thinking"]["rounds"]
    assert len(rounds) == 2 and rounds[1].get("same") and rounds[1]["text"] == "The notes did not change." and rounds[1]["verdict"] == "ready"
    m2 = _Think([notes + "\n[MORE]", "No changes\n[READY]"], "**Answer** " + "A real sentence about exile. " * 40)
    g2 = {"text": ""}
    deepthink.run(m2, [], "why exile?", None, {"deep_rounds": 4, "deep_min": 1}, g2)
    assert g2["thinking"]["rounds"][1]["same"] and len(g2["thinking"]["rounds"]) == 2


def test_deep_think_audit_removes_wrong_books_and_strips_tags_even_without_notes():
    from ovid import deepthink
    answer = ("**Short answer** The poem changes things (sure). " + "Real filler sentence about change. " * 30 +
              "Orpheus is transformed in Metamorphoses 15. Daphne becomes a tree in Metamorphoses 1.")
    m = _Think(["- notes about change and art, with enough different words here to count as a real set of notes for the writer to use now.\n[READY]"] * 2, answer)
    g = {"text": ""}
    out = deepthink.run(m, [], "themes of change?", None, {"deep_rounds": 3, "deep_min": 1}, g)
    assert "Orpheus" not in out and "Daphne becomes a tree in Metamorphoses 1" in out and "(sure)" not in out
    assert g["removed"] and g["removed"][0].startswith("Orpheus is in Metamorphoses 10")


def test_deep_think_runs_the_profreader_on_what_it_writes():
    from ovid import deepthink
    answer = "**Short answer** The exile was definately hard. " + "A true sentence about the poet and his sea. " * 40
    m = _Think(["- some notes about the exile, with enough words to count as notes for the plan.\n[READY]"] * 2, answer)
    g = {"text": "", "_proof": profreader.Proofreader()}
    out = deepthink.run(m, [], "exile?", None, {"deep_rounds": 3, "deep_min": 1}, g)
    assert "definitely" in out and "definately" not in out and g["proofread"] == ["definately → definitely"]


def test_kin_gloss_lets_an_english_question_find_a_latin_family_line():
    assert "father" in L.kin_gloss("saepe pater dixit studium quid inutile temptas") and "mother" in L.kin_gloss("matris")
    assert L.kin_gloss("arma virumque cano") == ""
    e = L.Entry(id="x", kind="poem_lat", title="Tristia 4.10", cite="Tristia 4.10, lines 21-24", lat="saepe pater dixit studium quid inutile temptas", gloss="often say useless")
    other = L.Entry(id="y", kind="poem_lat", title="Tristia 4.10", cite="Tristia 4.10, lines 1-4", lat="ille ego qui fuerim tenerorum lusor amorum", gloss="that i be")
    e.gloss += " " + L.kin_gloss(e.lat)
    l = L.Library([e, other])
    assert l.by_cite("Tristia 4.10", k=2, context="what did your father say?")[0].entry.id == "x"


def test_life_questions_are_routed_to_the_poems_where_he_speaks_about_his_life():
    assert L.life_seeds("how did your father's disapproval affect your poetry") == ["Tristia 4.10"]
    assert L.life_seeds("why were you exiled") == ["Tristia 2", "Tristia 1.3"]
    assert L.life_seeds("what is the capital of France") == []
    ents = [L.Entry(id="s", kind="poem_eng", title="Metamorphoses 1", cite="Metamorphoses 1, lines 1-6 (English translation)", eng="father father father poetry poetry life life of the world"),
            L.Entry(id="t", kind="poem_eng", title="Tristia 4.10", cite="Tristia 4.10, lines 21-26 (English translation)", eng="Homer left no wealth, my sire said, and the verse of the sea.")]
    l = L.Library(ents)
    got = [h.entry.id for h in l.search("how did your father's disapproval affect your poetry throughout your life", k=3)]
    assert got[0] == "t" and "s" not in got                      # the story is skipped, the autobiography is offered even without a word match


def test_a_typo_becomes_the_common_library_word_and_aliases_are_not_guessed_twice():
    l = L.Library([L.Entry(id=str(i), kind="poem_eng", title="Tristia 1.1", cite="Tristia 1.1", eng="tristis sorrow") for i in range(3)] +
                  [L.Entry(id="r", kind="history", title="Tristem", text="rare word tristem here", group="G")])
    q, fixes = l.correct_query("what does Tristea say")
    assert "Tristia" in q and "tristem" not in q and fixes == []
    assert l.fuzzy("tristem") is None                            # already a word it knows


# ---------------------------------------------------------------- follow-ups, synonyms, and when the map is worth showing
def test_follow_ups_are_searched_with_the_last_answer_but_new_topics_are_not():
    from ovid import ask
    hist = [("tell me more", "In Tristia 3.3, lines 37-40 I wrote: tam procul ignotis igitur moriemur in oris", None)]
    for q in ("what is that in english", "tell me more about this one", "translate that", "what does it mean?", "cite a source for that"):
        assert ask.retrieval_query(hist, q).startswith("In Tristia 3.3"), q
    for q in ("what is it like in Tomis?", "Who was Hector?", "How much of your poetry was written in exile?", "Tell me about Daphne and Apollo"):
        assert ask.retrieval_query(hist, q) == q, q
    assert ask.retrieval_query([], "what is that in english") == "what is that in english"


def test_banished_finds_the_note_about_relegation_and_the_quoted_lines_are_the_ones_found():
    l = L.Library([L.Entry(id="n", kind="fact", title="Relegatio, not exilium", text="Augustus relegated me. Relegation kept my citizenship and property.", group="G"),
                   L.Entry(id="m", kind="poem_eng", title="Metamorphoses 11", cite="Metamorphoses 11, lines 647-651 (English translation)", eng="the banished nymph of the sea went home again")])
    assert l.search("Why were you banished", k=2)[0].entry.id == "n"
    l2 = L.Library([L.Entry(id=f"t{i}", kind="poem_lat", title="Tristia 3.3", cite=f"Tristia 3.3, lines {a}-{a + 3}", lat=f"verse number {i} about the shore") for i, a in enumerate((1, 37, 41))])
    got = l2.by_cite("In Tristia 3.3, lines 37-40 I wrote: verse", k=3)
    assert [h.entry.cite for h in got] == ["Tristia 3.3, lines 37-40"]


def test_the_map_only_shows_when_the_answer_or_question_is_about_places_and_dates():
    from ovid import atlas
    assert atlas.atlas("The Epistulae ex Ponto (letters from the Black Sea), the Ibis and the Fasti.", "what did you do?")["has"] is False
    assert atlas.atlas("I was born in Sulmo.", "Where were you born?")["has"] is True       # the question asked where
    assert atlas.atlas("I was born in Sulmo.", "tell me about yourself")["has"] is False     # one place, no date, not asked
    assert atlas.atlas("In AD 8 Augustus sent me to Tomis.", "")["has"] is True              # a date and a place
    assert atlas.atlas("I went from Rome to Tomis.", "")["has"] is True                       # two places
    assert atlas.atlas("Nothing here.", "where?")["has"] is False


# ---------------------------------------------------------------- saying what a quoted passage is about
from ovid import explain

TRIST = ("his ego deceptus non tristia carmina feci,\nsed tristis nostros poena secuta iocos.\n"
         "denique nec video tot de scribentibus unum,\nquem sua perdiderit Musa; repertus ego.")
BARE = "Tristia 2.1, lines 493-496:\n\n" + TRIST


def _trist_hit():
    from types import SimpleNamespace
    e = L.Entry(id="x", kind="poem_lat", title="Tristia 2.1", cite="Tristia 2.1, lines 493-496", lat=TRIST, gloss="deceive sad poem punish joke muse")
    return SimpleNamespace(entry=e)


class _Explainer:
    def __init__(self, reply):
        self.reply, self.calls = reply, []

    def plain(self):
        return self

    def complete(self, system, turns, s, on_text=None, cancelled=lambda: False, max_new=260, temp=0.2, prefix=""):
        self.calls.append((system, turns[-1][0]))
        if on_text:
            on_text(self.reply)
        return self.reply


def test_a_pasted_passage_is_recognised_and_a_real_answer_is_not():
    h = _trist_hit()
    assert explain.bare_quote(BARE, [h]) is h.entry
    assert explain.bare_quote(BARE.replace("Tristia 2.1, lines 493-496:", "Here is one."), [h]) is h.entry
    prose = ("This is where I defend myself to Augustus. I say my poems were jokes, and that the sorrow came later, as the penalty "
             "that followed them. " + TRIST)
    assert explain.bare_quote(prose, [h]) is None                               # it already explained itself
    assert explain.bare_quote("I was relegated in AD 8.", [h]) is None and explain.bare_quote("", [h]) is None


def test_the_explanation_is_grounded_on_the_passage_and_added_under_it():
    h = _trist_hit()
    m = _Explainer("Here I am telling Augustus that I wrote these verses as jokes, not as sad poems, and that the sorrow of exile only came afterwards as my punishment. "
                   "I add that no other writer I can see was ruined by his own Muse, so I stand alone.")
    gen = {"text": BARE}
    out = explain.add_gist(m, [h], BARE, {"deep_base": True}, gen, proof=profreader.Proofreader())
    assert out.startswith(BARE) and "\n\n**What it says:** Here I am telling Augustus" in out and gen["text"] == out and gen["gist"] == "Tristia 2.1, lines 493-496"
    system, user = m.calls[0]
    assert "ONLY what is given" in system and "five books of poems of sorrow written from his exile at Tomis" in user and "his ego deceptus" in user
    assert "Ovid speaks here about his own life" in user and "deceive sad poem" in user          # who speaks, and the dictionary hints
    assert "Tristia" in gen["_ctx"]


def test_a_useless_explanation_is_dropped_and_other_answers_are_untouched():
    h = _trist_hit()
    for bad in ("", "I cannot help with that request, sorry about it all.", "Hmm."):
        gen = {"text": BARE}
        assert explain.add_gist(_Explainer(bad), [h], BARE, {}, gen) == BARE and gen["text"] == BARE and "gist" not in gen
    gen = {"text": "He was relegated."}
    m = _Explainer("unused " * 20)
    assert explain.add_gist(m, [h], "He was relegated.", {}, gen) == "He was relegated." and m.calls == []

    class Boom(_Explainer):
        def complete(self, *a, **k):
            raise RuntimeError("out of memory")
    assert explain.add_gist(Boom(""), [h], BARE, {}, {"text": BARE}) == BARE                    # never lose the answer for a bonus


def test_story_passages_are_explained_as_a_story_not_as_ovid_speaking():
    e = L.Entry(id="s", kind="poem_eng", title="Metamorphoses 1", cite="Metamorphoses 1, lines 480-486 (English translation)", eng=DAPHNE)
    u = explain._user(e)
    assert "said by a character in the story" in u and "epic poem in fifteen books" in u and "Daphne" in u and "Ovid speaks here" not in u


def test_life_questions_drop_unrelated_dictionary_entries_and_deep_think_gets_english():
    lib = L.load()
    q = "how could have your father's view of your poetry shaped your poems?"
    hits = lib.retrieve_many(q, k=6)
    assert hits and not [h for h in hits if h.entry.kind == "myth"]
    assert not [r for r in lib.related(hits, n=6, question=q) if r.entry.kind == "myth"]
    named = lib.retrieve_many("Tell me about Sappho", k=3)
    assert any(h.entry.title == "Sappho" for h in named)                       # named figures still come through
    m = _Explainer("Here my father asks why I chase a useless pursuit, since Homer left no wealth, and I was moved by his words.")
    pn = explain.plain_notes(m, hits, {"deep_base": True})
    assert "Tristia" in pn and "plain English" in pn and "useless pursuit" in pn and len(m.calls) <= 3
    assert explain.plain_notes(_Explainer(""), hits, {}) == ""


def test_deep_think_never_keeps_the_models_own_latin_or_translation():
    from ovid import quotes
    note = "Tristia 4.10, lines 5-6\nediturs hinc ego sum nec non ut tempora noris cum cecidit fato consul uterque pari"
    t = ('My father spoke to me. As seen in Tristia 4.10, lines 1-4, I say, "hinc ego sum nec non ut tempora noris cum cecidit fato consul uterque pari." '
         '[I am now edited.] These lines show the impact of his words. I kept writing anyway.')
    found = quotes.audit(t, note, "q", (), latin=True)
    assert [p["why"] for p in found] == ["latin"]
    out = quotes.scrub(t, found)
    assert "hinc ego" not in out and "These lines" not in out and out.startswith("My father spoke to me.") and out.endswith("I kept writing anyway.")
    assert "can't be trusted" in quotes.describe(found)[0]
    assert quotes.audit(t, note, "q", ()) == [] and not quotes.latin_ish("my father said that I should not write poems at all")


def test_questions_about_a_work_find_notes_not_pasted_poems():
    lib = L.load()
    for q in ("Was your amores successful?", "what came after amores?", "Tell me about the Tristia", "Why did augustus not like the ars amatoria"):
        assert L.about_work(q, lib), q
        assert not [h for h in lib.search(q, k=10) if h.entry.kind.startswith("poem")], q
        assert not [h for h in lib.retrieve_many(q, k=4) if h.entry.kind.startswith("poem")], q
    for q in ("Quote a passage from the Amores", "show me lines from the Tristia", "Tristia 4.10", "what is that in english", "What did you write after you were exiled?", "Tell me about Daphne"):
        assert not L.about_work(q, lib), q
    assert any(h.entry.kind.startswith("poem") for h in lib.search("Quote a passage from the Amores", k=6))
    assert any(h.entry.kind.startswith("poem") for h in lib.search("Tristia 4.10", k=3))


def test_an_unrequested_pasted_poem_is_swapped_for_what_it_means():
    h = _trist_hit()
    reply = "Here I am telling Augustus that I wrote these verses as jokes, and that the sorrow of exile only came afterwards as my punishment."
    gen = {"text": BARE}
    out = explain.add_gist(_Explainer(reply), [h], BARE, {}, gen, question="what was your defence to Augustus?")
    assert "his ego deceptus" not in out and out.startswith("Here I am telling Augustus") and "*(Tristia 2.1, lines 493-496)*" in out
    gen = {"text": BARE}
    out = explain.add_gist(_Explainer(reply), [h], BARE, {}, gen, question="show me the lines of the Tristia")
    assert out.startswith(BARE) and "**What it says:**" in out                 # asked for the words: keep them, explain underneath


def test_a_note_about_the_work_beats_hundreds_of_its_poem_passages():
    notes = [L.Entry(id="n1", kind="fact", title="Early success", text="My first work, the Amores, had an immediate success and was followed by the Heroides.",
                     q=["What did you write after the Amores?"]),
             L.Entry(id="n2", kind="fact", title="Amores", text="The Amores was my first published work.", tags=["amores"])]
    poems = [L.Entry(id=f"p{i}", kind="poem_lat", title=f"Amores 1.{i}", cite=f"Amores 1.{i}, lines 1-4", lat=f"amor amores puella carmen {i}") for i in range(40)]
    filler = [L.Entry(id=f"f{i}", kind="fact", title=f"Topic {i}", text=f"unrelated matter number {i} about wine, roads and weather") for i in range(80)]
    lb = L.Library(notes + poems + filler)
    for q in ("Was your amores successful?", "what came after amores?"):
        got = lb.retrieve_many(q, k=3)
        assert got and all(not h.entry.kind.startswith("poem") for h in got), q
    assert {h.entry.id for h in lb.retrieve_many("what came after amores?", k=3)} >= {"n1"}
    assert L.stem("successful") == L.stem("success")


def test_from_my_notes_is_never_shown():
    from ovid.tidy import tidy
    assert tidy("From my notes: Amores 1.2, lines 5-8:\n\nNam puto") == "Amores 1.2, lines 5-8:\n\nNam puto"
    assert tidy("Sure. from my notes, he left.") == "Sure. he left."
    assert tidy("From my no") == "" and tidy("From my") == "" and tidy("Fine answer.") == "Fine answer."


def test_follow_ups_about_a_work_search_the_work_not_the_words_of_the_last_answer():
    from ovid import ask
    notes = [L.Entry(id="n1", kind="fact", title="Early success", text="My first work, the Amores, had an immediate success and was followed by the Heroides.", q=["Was your first work successful?"]),
             L.Entry(id="n2", kind="fact", title="Amores", text="The Amores was my first published work.", tags=["amores"])]
    poems = [L.Entry(id=f"p{i}", kind="poem_eng", title=f"Metamorphoses 15", cite=f"Metamorphoses 15, lines {i}-{i+3}", eng=f"what did you make after it, a poem about making things {i}") for i in range(30)]
    filler = [L.Entry(id=f"f{i}", kind="fact", title=f"Topic {i}", text=f"unrelated matter {i} about wine and roads") for i in range(80)]
    lb = L.Library(notes + poems + filler)
    h = [("What was your first work?", "My first published work was the Amores, or Love Poems. Corinna was an elusive lover.", None)]
    for line in ("Was it successful?", "what did you make after it"):
        q = ask.retrieval_query(h, line)
        got = lb.retrieve_many(q, k=3)
        assert got and all(not x.entry.kind.startswith("poem") for x in got), line
        assert "n1" in {x.entry.id for x in got}, line
    assert "nopoemsmarker" not in ask.retrieval_query(h, "what is that in english")


def test_mlx_engine_device_never_reaches_pytorch():
    import torch
    from ovid.train import pick_device
    assert isinstance(pick_device("mlx"), torch.device) and isinstance(pick_device("nonsense"), torch.device)
    from ovid.ui import backend
    class E: device = "mlx"
    b = backend.Api.__new__(backend.Api)
    b._engine = E()
    assert isinstance(b._torch_device({"device": "mlx"}), torch.device)
    E.device = torch.device("cpu")
    assert b._torch_device({}) == torch.device("cpu")

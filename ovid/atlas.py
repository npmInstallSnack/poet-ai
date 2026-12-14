"""Timeline and map for an answer: which dates and places does it mention, and where do they sit in Ovid's world?

`atlas(text)` finds years ("43 BC", "AD 8", "17 CE") and place names ("Tomis", "Rome", "Troy") in an answer and returns
them with captions, together with ALL the major events of Ovid's life and ALL the major places, so the page can draw one
timeline and one map with the mentioned ones lit up.  It is plain data, no network and no model.
"""
from __future__ import annotations

import re

# (id, year (negative = BC), approx?, short title, caption, place id or None, kind)
EVENTS = [
    ("birth", -43, False, "Ovid is born", "Born 20 March at Sulmo, in the Apennine hills; the year both consuls died at Mutina.", "sulmo", "life"),
    ("mutina", -43, False, "Battle of Mutina", "The year of the civil wars after Caesar's murder.", "mutina", "world"),
    ("actium", -31, False, "Battle of Actium", "Octavian beats Antony and Cleopatra; Ovid is twelve. The Roman world has one ruler.", "actium", "world"),
    ("augustus", -27, False, "Augustus takes power", "Octavian becomes Augustus, first emperor, and rules for 41 years.", "rome", "world"),
    ("study", -29, True, "Studies in Rome", "Ovid and his brother study rhetoric in Rome to become lawyers; he drifts to poetry.", "rome", "life"),
    ("grand tour", -25, True, "Travels to Athens and Asia", "A young man's tour of Greece and Asia Minor, then Sicily, with the poet Macer.", "athens", "life"),
    ("amores", -16, True, "Amores", "His first book of love elegies, in five books (later cut to three).", "rome", "work"),
    ("heroides", -10, True, "Heroides", "Letters from heroines of myth to the men who left them.", "rome", "work"),
    ("julia", -2, False, "Julia the Elder exiled", "Augustus banishes his own daughter for scandal: a warning of what he does to the 'immoral'.", "rome", "world"),
    ("ars", 1, True, "Ars Amatoria", "The Art of Love: a witty handbook on seduction. Augustus later cites it as a reason for his anger.", "rome", "work"),
    ("met", 8, True, "Metamorphoses finished", "15 books of changing shapes, from the creation of the world to Julius Caesar. He leaves it unrevised.", "rome", "work"),
    ("exile", 8, False, "Relegated to Tomis", "Augustus sends him to the Black Sea for 'a poem and a mistake'. He is never allowed home.", "tomis", "life"),
    ("tristia", 9, True, "Tristia begins", "Sad letters in verse from exile, sent to Rome (and a plea to the emperor).", "tomis", "work"),
    ("augdeath", 14, False, "Augustus dies", "Tiberius succeeds. Ovid hopes for a pardon and does not get one.", "rome", "world"),
    ("expont", 13, True, "Epistulae ex Ponto", "Letters from the Black Sea to friends, begging them to lobby for his return.", "tomis", "work"),
    ("death", 17, True, "Ovid dies at Tomis", "He dies in exile, around AD 17 or 18, about sixty years old.", "tomis", "life"),
]
# (id, name, lat, lon, caption, aliases)
PLACES = [
    ("sulmo", "Sulmo", 42.05, 13.93, "Ovid's home town, high in the Apennines (modern Sulmona).", ["sulmo", "sulmona", "paeligni", "paelignian"]),
    ("rome", "Rome", 41.90, 12.50, "The centre of his world: school, poetry, friends, and the place he was thrown out of.", ["rome", "roma", "roman", "romans", "urbs"]),
    ("tomis", "Tomis", 44.17, 28.65, "His place of exile on the Black Sea coast (modern Constanța, Romania).", ["tomis", "tomi", "tomitae", "constanta", "constanța", "pontus", "scythia", "getae", "black sea", "euxine"]),
    ("athens", "Athens", 37.98, 23.73, "Stop on his youthful tour of Greece.", ["athens", "athenian", "athenians", "attica"]),
    ("sicily", "Sicily", 37.50, 14.00, "Visited on his tour; the island of Ceres and the nymph Arethusa.", ["sicily", "sicilian", "syracuse", "trinacria", "etna", "aetna"]),
    ("troy", "Troy", 39.96, 26.24, "The war of the Iliad and the start of Aeneas' journey (told in Metamorphoses 11-13).", ["troy", "troia", "trojan", "trojans", "ilium", "ilion", "hector", "priam"]),
    ("crete", "Crete", 35.24, 24.81, "Home of King Minos, the Minotaur and Daedalus' labyrinth.", ["crete", "cretan", "minos", "minotaur", "labyrinth", "daedalus", "icarus"]),
    ("naples", "Naples", 40.85, 14.27, "The Bay of Naples: Cumae, Baiae and the Sibyl, as in Metamorphoses 14.", ["naples", "baiae", "cumae", "campania", "vesuvius", "sibyl"]),
    ("mutina", "Mutina", 44.65, 10.93, "Where the consuls died in 43 BC (modern Modena).", ["mutina", "modena"]),
    ("actium", "Actium", 38.95, 20.76, "The sea battle of 31 BC that made Augustus master of Rome.", ["actium", "cleopatra"]),
    ("thebes", "Thebes", 38.32, 23.32, "City of Cadmus and Pentheus; the setting of Metamorphoses 3-4.", ["thebes", "theban", "cadmus", "pentheus", "narcissus", "boeotia"]),
    ("delos", "Delos", 37.40, 25.27, "The island where Apollo and Diana were born.", ["delos", "delian", "apollo", "diana", "latona"]),
    ("colchis", "Colchis", 42.50, 41.70, "Land of the Golden Fleece and the witch Medea.", ["colchis", "colchian", "medea", "jason", "argo", "argonauts", "golden fleece"]),
    ("cyprus", "Cyprus", 35.00, 33.20, "Island of Venus, and of Pygmalion's ivory girl.", ["cyprus", "cypriot", "paphos", "pygmalion", "venus", "aphrodite"]),
    ("brundisium", "Brundisium", 40.63, 17.94, "Port on the heel of Italy where he took ship into exile.", ["brundisium", "brindisi"]),
    ("corinth", "Corinth", 37.91, 22.88, "He crossed the Gulf of Corinth in the winter storms of his exile voyage.", ["corinth", "corinthian"]),
    ("samothrace", "Samothrace", 40.48, 25.52, "Island he sailed past on the way to Tomis.", ["samothrace", "samothracian"]),
    ("egypt", "Alexandria", 31.20, 29.92, "The great city of Egypt, linked to Isis and to Cleopatra.", ["egypt", "egyptian", "alexandria", "nile", "isis"]),
    ("carthage", "Carthage", 36.85, 10.32, "Dido's city, where Aeneas' story turns tragic.", ["carthage", "carthaginian", "dido"]),
    ("babylon", "Babylon", 32.54, 44.42, "Where Pyramus and Thisbe met by a mulberry tree.", ["babylon", "babylonian", "pyramus", "thisbe"]),
    ("ephesus", "Ephesus", 37.94, 27.34, "Greek city in Asia Minor; part of the tour of his youth.", ["ephesus", "ionia", "asia minor", "lydia", "arachne"]),
    ("danube", "The Danube (Ister)", 45.10, 29.60, "The great river at the edge of the empire; frozen solid in his winters at Tomis.", ["danube", "ister", "istros"]),
    ("sparta", "Sparta", 37.07, 22.43, "The city of Menelaus and Helen.", ["sparta", "spartan", "helen", "menelaus"]),
    ("olympus", "Mount Olympus", 40.09, 22.36, "Home of the gods in myth.", ["olympus", "olympian", "jupiter", "jove", "zeus"]),
]
# A pin lights up only when the answer names the place itself (or its people or an old name).  Figures who belong to ONE place
# (Minos, Dido, Pyramus ...) light it too, marked as a "story link" so the page can say why.  Gods and heroes who are everywhere
# (Apollo, Venus, Jupiter, Helen) never light a pin: "Apollo" does not mean Delos.
STORY = {"troy": ["hector", "priam"], "crete": ["minos", "minotaur", "labyrinth", "daedalus", "icarus"], "naples": ["sibyl"],
         "thebes": ["cadmus", "pentheus"], "colchis": ["medea", "jason", "argo", "argonauts", "golden fleece"], "cyprus": ["pygmalion"],
         "egypt": ["isis", "cleopatra"], "carthage": ["dido"], "babylon": ["pyramus", "thisbe"]}
NEVER = {"tomis": ["pontus"], "actium": ["cleopatra"], "thebes": ["narcissus"], "delos": ["apollo", "diana", "latona"],
         "ephesus": ["ionia", "asia minor", "lydia", "arachne"], "sparta": ["helen", "menelaus"], "olympus": ["jupiter", "jove", "zeus"],
         "cyprus": ["venus", "aphrodite"], "rome": ["roman", "romans"]}


def _rx(words) -> re.Pattern | None:
    words = sorted(words, key=len, reverse=True)
    return re.compile(r"\b(?:" + "|".join(re.escape(a) for a in words) + r")\b", re.I) if words else None


_PLACE_RE = {p[0]: _rx([a for a in p[5] if a not in STORY.get(p[0], []) and a not in NEVER.get(p[0], [])]) for p in PLACES}
_STORY_RE = {pid: _rx(w) for pid, w in STORY.items()}
# 43 BC / 43 B.C. / 43 BCE / AD 8 / A.D. 8 / 8 AD / 17 CE / the year 8
_YEAR = re.compile(r"(?:\b(?:AD|A\.D\.|CE|C\.E\.)\s*(\d{1,4})\b|\b(\d{1,4})\s*(BCE?|B\.C\.E?\.?|AD|A\.D\.|CE|C\.E\.)(?![A-Za-z]))", re.I)


def find_dates(text: str) -> list[dict]:
    out, seen = [], set()
    for m in _YEAR.finditer(text):
        if m.group(1):
            year = int(m.group(1))
        else:
            year = int(m.group(2))
            if m.group(3).upper().replace(".", "").startswith("B"):
                year = -year
        if year == 0 or abs(year) > 3000 or year in seen:
            continue
        seen.add(year)
        label = f"{-year} BC" if year < 0 else f"AD {year}"
        # sentence it sits in, as a caption fallback
        s = text.rfind(".", 0, m.start()) + 1
        e = text.find(".", m.end())
        sent = text[s: e if e != -1 else len(text)].strip(" \n-")
        out.append({"year": year, "label": label, "snippet": sent[:140]})
    return out


def locate(text: str) -> list[tuple[str, str | None]]:
    """-> [(place id, the story figure that linked it or None)] in the order they first appear in the text."""
    found = []
    for p in PLACES:
        m = _PLACE_RE[p[0]].search(text) if _PLACE_RE[p[0]] else None
        via = None
        if not m and _STORY_RE.get(p[0]):
            m = _STORY_RE[p[0]].search(text)
            via = m.group(0).title() if m else None
        if m:
            found.append((m.start(), p[0], via))
    return [(pid, via) for _, pid, via in sorted(found)]


def find_places(text: str) -> list[str]:
    return [pid for pid, _ in locate(text)]


def _year_label(y: int, approx: bool) -> str:
    return ("c. " if approx else "") + (f"{-y} BC" if y < 0 else f"AD {y}")


_ASKS_WHERE = re.compile(r"\b(?:where|when|map|timeline|travel\w*|journey\w*|route|born|birth|city|town|place|located|sail\w*|road|distance|how far|"
                         r"exile\w*|banish\w*|relegat\w*|died|death|year|date|century|era|geograph\w*|east|west|north|south)\b", re.I)


def worth_showing(dates: list, place_ids: list, text: str, question: str = "") -> bool:
    """A map under every answer that happens to name the Black Sea once is noise.  Show it when the answer is really about
    places or dates (two or more places, or a place with a date, or two dates), or when the question asked where or when."""
    if not (dates or place_ids):
        return False
    if question and _ASKS_WHERE.search(question):
        return True
    if len(place_ids) >= 2 or len(dates) >= 2 or (dates and place_ids):
        return True
    return False


def atlas(text: str, question: str = "") -> dict:
    """-> {"has": bool, "dates": [...], "places": [...], "events": [...all...], "all_places": [...all...], "map": {...}}"""
    dates = find_dates(text)
    located = locate(text)
    place_ids = [pid for pid, _ in located]
    via_of = dict(located)
    mentioned_years = {d["year"] for d in dates}
    ev_by_year: dict[int, list] = {}
    for e in EVENTS:
        ev_by_year.setdefault(e[1], []).append(e)
    events = []
    for e in sorted(EVENTS, key=lambda e: e[1]):
        events.append({"id": e[0], "year": e[1], "label": _year_label(e[1], e[2]), "title": e[3], "caption": e[4], "place": e[5], "kind": e[6],
                       "mentioned": e[1] in mentioned_years})
    extra = []                                              # mentioned years that are not one of the major events
    for d in dates:
        if d["year"] not in ev_by_year:
            extra.append({"id": f"y{d['year']}", "year": d["year"], "label": d["label"], "title": d["label"], "caption": d["snippet"],
                          "place": None, "kind": "mentioned", "mentioned": True})
    for d in dates:
        d["caption"] = (ev_by_year[d["year"]][0][3] + ": " + ev_by_year[d["year"]][0][4]) if d["year"] in ev_by_year else d["snippet"]
        d["event"] = ev_by_year[d["year"]][0][0] if d["year"] in ev_by_year else None
    all_events = sorted(events + extra, key=lambda e: (e["year"], e["kind"] == "mentioned"))
    # a place is "lit" when the text names it OR a mentioned event happened there
    lit = set(place_ids)
    places = []
    for p in PLACES:
        places.append({"id": p[0], "name": p[1], "lat": p[2], "lon": p[3], "caption": p[4], "mentioned": p[0] in lit, "via": via_of.get(p[0]),
                       "x": round(_x(p[3]), 1), "y": round(_y(p[2]), 1)})
    mentioned_places = [p for p in places if p["mentioned"]]
    return {"has": worth_showing(dates, place_ids, text, question), "has_dates": bool(dates), "dates": dates, "places": mentioned_places, "events": all_events, "all_places": places,
            "map": {"w": MAP_W, "h": MAP_H, "land": [_poly(p) for p in LAND], "labels": _labels(), "rivers": [_line(r) for r in RIVERS],
                    "ridges": [[round(_x(lo), 1), round(_y(la), 1)] for lo, la in RIDGES], "grid": _grid()}}


# ---- a small hand-made map of Ovid's world (equirectangular, lon -10..45, lat 28..51)
MAP_W, MAP_H = 880, 520
_LON0, _LON1, _LAT0, _LAT1 = -10.0, 45.0, 28.0, 51.0


def _x(lon: float) -> float:
    return (lon - _LON0) / (_LON1 - _LON0) * MAP_W


def _y(lat: float) -> float:
    return (_LAT1 - lat) / (_LAT1 - _LAT0) * MAP_H


def _poly(pts) -> str:
    return "M" + "L".join(f"{_x(lo):.1f},{_y(la):.1f}" for lo, la in pts) + "Z"


EUROPE = [(-12, 52), (-12, 43.5), (-9.5, 43.2), (-9.3, 41), (-8.9, 38.8), (-9.0, 37.0), (-7.4, 37.2), (-6.3, 36.8), (-5.4, 36.0), (-4.4, 36.7), (-2.2, 36.7),
          (-0.7, 37.6), (0, 38.8), (-0.3, 39.7), (0.9, 41.0), (3.2, 41.9), (3.1, 43.1), (4.5, 43.5), (6.0, 43.1), (7.4, 43.8), (8.7, 44.4), (9.9, 44.1),
          (10.3, 43.1), (11.1, 42.4), (12.2, 41.8), (13.1, 41.2), (14.3, 40.8), (15.1, 40.0), (15.9, 39.6), (16.2, 38.9), (15.7, 38.0), (16.1, 38.4),
          (16.6, 39.3), (17.1, 39.1), (17.2, 40.5), (18.5, 40.1), (17.9, 40.7), (16.9, 41.1), (16.0, 41.9), (14.7, 42.2), (13.7, 43.5), (12.3, 44.3),
          (12.3, 45.2), (13.5, 45.7), (14.2, 45.0), (15.2, 44.0), (16.4, 43.5), (17.5, 43.0), (18.5, 42.4), (19.4, 41.8), (19.5, 40.5), (20.0, 39.7),
          (20.7, 38.8), (21.1, 38.3), (21.5, 37.9), (21.7, 36.9), (22.4, 36.5), (23.1, 36.4), (23.0, 37.5), (23.4, 37.9), (24.0, 37.7), (24.1, 38.4),
          (23.3, 39.0), (22.9, 39.6), (23.0, 40.1), (23.9, 40.2), (24.0, 40.6), (23.2, 40.5), (22.7, 40.5), (23.9, 40.9), (24.5, 40.9), (26.0, 40.8),
          (26.7, 40.4), (27.0, 40.6), (28.0, 41.0), (29.0, 41.2), (28.4, 42.0), (28.0, 43.2), (28.6, 44.2), (28.7, 45.0), (29.7, 45.2), (30.5, 45.9),
          (30.7, 46.5), (32.0, 46.6), (33.5, 46.2), (33.6, 45.5), (35.0, 45.3), (36.5, 45.4), (37.5, 44.7), (38.5, 44.3), (39.7, 43.4), (41.5, 42.0),
          (41.7, 41.5), (45, 43), (50, 56)]
ANATOLIA = [(41.6, 41.6), (39.7, 41.0), (38.3, 40.9), (36.5, 41.3), (35.1, 42.0), (34.0, 42.0), (32.5, 42.0), (31.0, 41.1), (30.0, 41.2), (29.1, 41.2),
            (28.9, 40.4), (27.5, 40.4), (26.2, 40.0), (26.2, 39.4), (26.9, 39.0), (26.8, 38.4), (27.3, 37.7), (27.2, 37.0), (28.2, 36.7), (29.1, 36.6),
            (30.5, 36.2), (31.9, 36.8), (32.6, 36.1), (33.7, 36.2), (34.7, 36.8), (35.9, 36.7), (36.2, 36.0), (35.8, 35.0), (35.5, 33.9), (35.0, 33.0),
            (34.3, 31.5), (34.2, 31.3), (35.0, 29.5), (45, 27), (47, 41.7)]
AFRICA = [(-12, 36), (-8, 34), (-6.0, 35.8), (-5.3, 35.9), (-3.0, 35.3), (-1.9, 35.1), (-0.6, 35.8), (1.0, 36.5), (3.1, 36.8), (5.1, 36.7), (6.4, 37.1),
          (8.2, 36.9), (9.8, 37.3), (10.3, 37.0), (11.1, 37.0), (10.7, 35.8), (10.1, 34.6), (11.5, 33.2), (13.2, 32.9), (15.0, 32.3), (16.0, 31.2),
          (18.5, 30.4), (19.0, 30.3), (20.0, 32.3), (22.0, 32.9), (24.5, 32.0), (25.0, 31.6), (28.0, 31.0), (29.9, 31.2), (30.0, 31.3), (32.3, 31.3),
          (34.2, 31.3), (34.9, 29.5), (34.9, 27), (-12, 24)]
SICILY = [(12.4, 38.0), (13.4, 38.2), (15.6, 38.3), (15.1, 37.3), (15.0, 36.7), (14.3, 37.0), (12.5, 37.6)]
SARDINIA = [(8.2, 41.0), (9.5, 41.2), (9.8, 40.5), (9.6, 39.2), (8.5, 39.0), (8.4, 40.0)]
CORSICA = [(8.6, 42.4), (9.4, 43.0), (9.5, 42.0), (9.2, 41.4), (8.7, 41.9)]
CRETE = [(23.5, 35.3), (24.7, 35.4), (26.3, 35.2), (26.2, 35.0), (24.5, 34.9), (23.6, 35.1)]
CYPRUS = [(32.3, 35.0), (33.5, 35.4), (34.6, 35.7), (34.0, 35.0), (33.0, 34.6)]
EUBOEA = [(23.2, 38.5), (24.0, 38.7), (24.5, 38.0), (24.0, 38.0)]
RHODES = [(27.7, 36.4), (28.2, 36.4), (28.1, 35.9), (27.8, 35.9)]
LAND = [EUROPE, ANATOLIA, AFRICA, SICILY, SARDINIA, CORSICA, CRETE, CYPRUS, EUBOEA, RHODES]


# ---- the details that make it look like a map: names of seas and lands, rivers, mountain ranges, a graticule
# (text, lon, lat, size, rotation in degrees, kind)   sea names are spaced capitals in italics, lands upright
LABELS = [
    ("MARE INTERNUM", 17.6, 34.2, 15, 0, "sea"), ("PONTUS EUXINUS", 34.6, 43.5, 13, 0, "sea"), ("MARE ADRIATICUM", 15.6, 42.9, 9.5, 38, "sea"),
    ("MARE AEGAEUM", 25.0, 38.9, 9.5, 0, "sea"), ("MARE TYRRHENUM", 11.8, 39.5, 10.5, 0, "sea"), ("OCEANUS", -8.2, 44.6, 10, -90, "sea"),
    ("ITALIA", 12.7, 43.3, 12, 40, "land"), ("HISPANIA", -3.6, 40.0, 14, 0, "land"), ("GALLIA", 2.4, 46.6, 14, 0, "land"), ("GERMANIA", 11.0, 50.0, 12, 0, "land"),
    ("DACIA", 24.0, 46.4, 11, 0, "land"), ("THRACIA", 25.8, 42.1, 9.5, 0, "land"), ("MACEDONIA", 21.8, 41.0, 8.5, 0, "land"), ("GRAECIA", 22.0, 38.9, 9.5, -62, "land"),
    ("ASIA", 33.0, 38.9, 14, 0, "land"), ("AEGYPTUS", 27.0, 29.6, 11, 0, "land"), ("AFRICA", 4.0, 31.6, 14, 0, "land"), ("NUMIDIA", 5.2, 34.7, 8.5, 0, "land"),
]
RIVERS = [
    [(8.5, 48.0), (11.0, 48.6), (14.0, 48.3), (17.0, 48.1), (19.0, 47.6), (19.1, 46.0), (20.3, 45.0), (22.5, 44.6), (25.0, 43.9), (27.0, 44.1), (28.2, 45.3), (29.0, 45.2)],   # Danube / Ister
    [(12.1, 43.3), (12.4, 42.3), (12.3, 41.75)], [(7.1, 44.8), (9.0, 45.1), (11.0, 44.95), (12.3, 44.95)], [(5.8, 46.3), (4.8, 45.2), (4.7, 44.1), (4.6, 43.4)],
    [(31.1, 28.2), (31.3, 30.0), (31.0, 31.0)], [(7.6, 47.6), (8.3, 49.5), (6.9, 51.0)], [(-3.2, 40.3), (-6.4, 39.6), (-8.7, 38.9)], [(-1.5, 41.7), (0.2, 41.0), (0.8, 40.7)],
]
RIDGES = [(6.4, 45.1), (7.6, 45.8), (9.0, 46.2), (10.4, 46.4), (11.8, 46.6), (13.2, 46.5), (14.6, 46.3), (10.4, 44.2), (11.6, 43.5), (12.7, 42.9), (13.5, 42.2), (14.5, 41.6),
          (15.5, 40.7), (-1.6, 42.8), (-0.2, 42.7), (1.2, 42.6), (2.2, 42.4), (16.8, 44.2), (17.9, 43.4), (19.0, 42.5), (20.2, 41.7), (30.0, 37.4), (32.0, 37.1), (34.0, 37.4),
          (23.0, 48.0), (24.6, 47.6), (26.2, 46.8), (-5.2, 33.0), (-3.0, 33.6), (-0.8, 34.4), (1.5, 35.0), (22.6, 40.3), (21.4, 39.6)]


def _line(pts) -> str:
    return "M" + "L".join(f"{_x(lo):.1f},{_y(la):.1f}" for lo, la in pts)


def _labels() -> list[dict]:
    return [{"text": t, "x": round(_x(lo), 1), "y": round(_y(la), 1), "size": sz, "rot": rot, "kind": k} for t, lo, la, sz, rot, k in LABELS]


def _grid() -> list[dict]:
    out = []
    for lon in range(-10, 46, 5):
        out.append({"d": f"M{_x(lon):.1f},0V{MAP_H}", "label": f"{abs(lon)}\u00b0{'W' if lon < 0 else 'E' if lon else ''}", "x": round(_x(lon), 1), "y": 12})
    for lat in range(30, 51, 5):
        out.append({"d": f"M0,{_y(lat):.1f}H{MAP_W}", "label": f"{lat}\u00b0N", "x": 6, "y": round(_y(lat) - 4, 1)})
    return out

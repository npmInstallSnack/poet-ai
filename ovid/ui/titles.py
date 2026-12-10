"""Chat titles.  A good title says what the chat is about; "Were you exiled?" beats the first 46 characters of a
rambling first message.  Rules first (instant, work for every model); a Qwen can polish it a moment later."""
from __future__ import annotations

import re

_LEAD = re.compile(
    r"^(?:(?:please|hey|hi|hello|ok(?:ay)?|so|um|well|and|but)[,!.]?\s+)*"
    r"(?:(?:can|could|would|will)\s+you\s+(?:please\s+)?|i\s+(?:want|would like|need)\s+(?:you\s+)?to\s+|tell\s+me\s+(?:about\s+)?)?(?:tell\s+me\s+(?:about\s+)?)?", re.I)
_WH = re.compile(r"^(?:what|who|how|why|when|where|which)(?:\s+(?:is|are|was|were|do|does|did|much|many|can|could|would|should|the))*(?:\s+of)?\s+", re.I)
_FILLER = set("you your my i me was were is are does did do am the a an it its that this".split())
_STOP = set("""a an the and or but if of to in on at by for with from as is are was were be been being am do does did
doing have has had it its this that these those i me my you your he she they we us our them his her their there here
what who whom whose which when where why how can could would should will shall may might must just really very
also so than then too not no yes about tell say said please some any more most much many""".split())
_GREET = re.compile(r"^(?:hello|hi|hey|salve|greetings|good (?:morning|evening|day)|hola|ave)\W*(?:ovid|there)?\W*$", re.I)


def _cap(s: str) -> str:
    s = s.strip()
    return s[:1].upper() + s[1:]


def _clip(s: str, limit: int = 44) -> str:
    s = re.sub(r"\s+", " ", s).strip(" .,;:!?-–—\"'“”")
    if len(s) <= limit:
        return s
    cut = s[:limit].rsplit(" ", 1)[0]
    return cut or s[:limit]


def make_title(question: str, answer: str = "", note: tuple[str, str] | None = None, image_prompt: str | None = None) -> str:
    """note = (kind, head) of the library entry the answer was built from, if any."""
    if image_prompt:
        words = image_prompt.split()[:6]
        while len(words) > 2 and words[-1].lower() in _STOP:
            words.pop()
        return _cap(_clip(" ".join(words)))
    q = re.sub(r"\s+", " ", question or "").strip()
    if not q:
        return "New chat"
    if _GREET.match(q):
        return "Saying hello"
    if note and not note[0].startswith("poem") and note[0] != "stat":
        head = _clip(note[1], 40)
        if head:
            return _cap(head)
    if note and note[0].startswith("poem"):
        work = re.split(r",| \(", note[1])[0]
        if work:
            return _cap(f"Lines from {work}")
    body = _LEAD.sub("", q).rstrip(" ?!.,;:")
    words = body.split()
    if 0 < len(words) <= 7:
        return _cap(_clip(body))
    words = [w for w in _WH.sub("", body).split() if w.lower() not in _FILLER]
    words = words[:6]
    while words and words[-1].lower().strip(",.") in _STOP:       # never end on "and", "of", "about" ...
        words.pop()
    return _cap(_clip(" ".join(words))) or _cap(_clip(q))

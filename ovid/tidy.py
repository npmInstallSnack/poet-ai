"""Output scrubber: phrases Ovid must never say, removed from the text as it streams and when it is saved."""
import re

_PHRASE = "From my notes:"
_NOTES = re.compile(r"(?i)\bfrom my notes\s*[:,\-–—]?\s*")


def tidy(text: str) -> str:
    if not text:
        return text
    t = text.lstrip()
    if len(t) < len(_PHRASE) and _PHRASE.lower().startswith(t.lower()):     # half-typed while streaming
        return ""
    out = _NOTES.sub("", text)
    return out[:1].upper() + out[1:] if out != text and text[:1].isupper() else out

"""Text normalisation shared by the classical and neural models."""
from __future__ import annotations

import re
import string

_PUNCT_TABLE = str.maketrans("", "", string.punctuation)
_NON_WORD = re.compile(r"[^\w\s]")
_MULTI_SPACE = re.compile(r"\s+")


def clean_text_tfidf(text: object) -> str:
    """Lowercase and drop punctuation (kept identical to the original notebook)."""
    return str(text).lower().translate(_PUNCT_TABLE)


def clean_text_neural(text: object) -> str:
    """Lowercase, replace punctuation with spaces, collapse whitespace."""
    text = _NON_WORD.sub(" ", str(text).lower())
    return _MULTI_SPACE.sub(" ", text).strip()

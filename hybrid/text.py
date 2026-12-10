"""Tokenização em pt-BR comum aos dois recuperadores."""

from __future__ import annotations

import re
import unicodedata

STOP_WORDS = frozenset(
    """
    a o as os um uma uns umas de da do das dos em na no nas nos por para pra
    com sem e ou que se ao aos sao foi era esta estao isso esse essa este
    meu minha meus minhas seu sua seus suas eu voce ele ela eles elas deles me te lhe mais menos
    como qual quais quando onde quem quanto porque pelo pela ja tambem so ate
    depois antes entre sobre tem ter fica pode nao sim consigo consegue
    """.split()
)

# Códigos como R-201 viram um token só.
_TOKEN = re.compile(r"[a-z]-\d+|[0-9a-z%]+")
CODE = re.compile(r"^[a-z]-\d+$")


def normalize(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", text.lower())
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")


def stem(word: str) -> str:
    if CODE.match(word) or word[0].isdigit():
        return word
    return word[:5]


def words(text: str) -> list[str]:
    """Palavras normalizadas, sem stop words e sem radical."""
    return [w for w in _TOKEN.findall(normalize(text)) if w not in STOP_WORDS]


def tokens(text: str) -> list[str]:
    return [stem(w) for w in words(text)]

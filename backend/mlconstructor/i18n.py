"""Stage 24 — the backend speaks the editor's language: English or Russian.

Every text a person reads is written in English in the code and passed through
:func:`tr` where it is used; the request's language (its ``Accept-Language``
header, set per request by the app's middleware) picks the translation. The
Russian texts live in ``locale/ru/*.json`` — one table, English text -> Russian,
split into files by topic. A text with ``{name}`` placeholders is translated as a
template and filled in afterwards, so the translation may move them around.

Codes stay codes: an error's ``code``, a layer's ``type``, a dataset's ``id`` never
change with the language — only the words around them do.
"""

from __future__ import annotations

import glob
import json
import numbers
import os
import re
import string
from contextlib import contextmanager
from contextvars import ContextVar, Token
from functools import lru_cache
from typing import Iterator

LANGS = ("en", "ru")
DEFAULT_LANG = "en"
LOCALE_DIR = os.path.join(os.path.dirname(__file__), "locale")

_lang: ContextVar[str] = ContextVar("mlc_lang", default=DEFAULT_LANG)

#: a placeholder of a template: ``{node}``, ``{n:,}``, ``{id!r}`` (``{{`` and ``}}`` are literal braces)
PLACEHOLDER = re.compile(r"(?<!\{)\{([A-Za-z_][A-Za-z0-9_]*(?:![rsa])?(?::[^{}]*)?)\}(?!\})")


def lang_from_header(value: str | None) -> str:
    """The language an ``Accept-Language`` header asks for, of the ones we have
    (``ru``, ``ru-RU,ru;q=0.9`` -> ru; anything else, or nothing -> en)."""
    best, best_q = DEFAULT_LANG, -1.0
    for part in (value or "").split(","):
        tag, _, params = part.strip().partition(";")
        base = tag.strip().lower().split("-")[0]
        if base not in LANGS:
            continue
        q = 1.0
        for p in params.split(";"):
            k, _, v = p.strip().partition("=")
            if k == "q":
                try:
                    q = float(v)
                except ValueError:
                    q = 0.0
        if q > best_q:
            best, best_q = base, q
    return best


def current_lang() -> str:
    return _lang.get()


def set_lang(lang: str) -> Token:
    return _lang.set(lang if lang in LANGS else DEFAULT_LANG)


def reset_lang(token: Token) -> None:
    _lang.reset(token)


@contextmanager
def language(lang: str) -> Iterator[None]:
    """Speak ``lang`` inside the block (scripts and tests; the app sets it per request)."""
    token = set_lang(lang)
    try:
        yield
    finally:
        reset_lang(token)


def load_table(lang: str) -> tuple[dict[str, str], list[str]]:
    """One language's table, merged from its files — and the texts two files translate
    differently (the tests insist there are none)."""
    table: dict[str, str] = {}
    conflicts: list[str] = []
    for path in sorted(glob.glob(os.path.join(LOCALE_DIR, lang, "*.json"))):
        with open(path, encoding="utf-8") as f:
            part = json.load(f)
        for src, dst in part.items():
            if src in table and table[src] != dst:
                conflicts.append(f"{os.path.basename(path)}: {src!r}")
            table[src] = dst
    return table, conflicts


@lru_cache(maxsize=None)
def _table(lang: str) -> dict[str, str]:
    return load_table(lang)[0]


class _RussianNumbers(string.Formatter):
    """A Russian template filled in: its numbers as Russian writes them — a decimal comma and a space between
    thousands (0,001; 1 024), as the editor shows them. Text, shapes, lists and ``!r`` values keep theirs."""

    def format_field(self, value: object, format_spec: str) -> str:
        out = super().format_field(value, format_spec)
        return ru_number(out) if isinstance(value, numbers.Real) and not isinstance(value, bool) else out


def ru_number(text: str) -> str:
    """A number written the English way (1,234.5) written the Russian way (1 234,5 — a no-break space)."""
    return text.replace(",", "\u00a0").replace(".", ",")


_RU = _RussianNumbers()


def tr(text: str, /, **values: object) -> str:
    """``text`` in the request's language; ``{name}`` placeholders filled from ``values`` (in Russian its numbers
    with a decimal comma). A text with no translation stays English (the tests make sure there is none)."""
    lang = _lang.get()
    if lang != DEFAULT_LANG:
        text = _table(lang).get(text, text)
    if not values:
        return text
    return _RU.vformat(text, (), values) if lang == "ru" else text.format(**values)


def N_(text: str) -> str:
    """Mark a constant for translation without translating it now (it is translated where it is
    shown, with :func:`tr`); the tests collect these texts like the ones passed to :func:`tr`."""
    return text


def tr_opt(text: str | None) -> str | None:
    """:func:`tr` for an optional text (a parameter's label or help)."""
    return tr(text) if text else text


def placeholders(text: str) -> set[str]:
    return set(PLACEHOLDER.findall(text))


#: nouns that follow a number: English one / many, Russian one / few / many (1 нода, 2 ноды, 5 нод)
NOUNS: dict[str, tuple[str, str, str, str, str]] = {
    "node": ("node", "nodes", "нода", "ноды", "нод"),
    "more node": ("more node", "more nodes", "нода", "ноды", "нод"),
    "row": ("row", "rows", "строка", "строки", "строк"),
    "class": ("class", "classes", "класс", "класса", "классов"),
    "number": ("number", "numbers", "число", "числа", "чисел"),
    "channel": ("channel", "channels", "канал", "канала", "каналов"),
    "step": ("step", "steps", "шаг", "шага", "шагов"),
    "expert": ("expert", "experts", "эксперт", "эксперта", "экспертов"),
    "connection": ("connection", "connections", "связь", "связи", "связей"),
    "input": ("input", "inputs", "вход", "входа", "входов"),
    "layer": ("layer", "layers", "слой", "слоя", "слоёв"),
    "patch": ("patch", "patches", "патч", "патча", "патчей"),
    "query head": ("query head", "query heads", "голова запросов", "головы запросов", "голов запросов"),
    "window": ("window", "windows", "окно", "окна", "окон"),
    "candle": ("candle", "candles", "свеча", "свечи", "свечей"),
    "gap": ("gap", "gaps", "пропуск", "пропуска", "пропусков"),
    "feature": ("feature", "features", "признак", "признака", "признаков"),  # Stage 32
}


def noun(n: int, word: str) -> str:
    """The form of ``word`` that goes with the number ``n`` in the request's language."""
    en_one, en_many, ru_one, ru_few, ru_many = NOUNS[word]
    if _lang.get() == "ru":
        n10, n100 = abs(n) % 10, abs(n) % 100
        if n10 == 1 and n100 != 11:
            return ru_one
        if 2 <= n10 <= 4 and not 12 <= n100 <= 14:
            return ru_few
        return ru_many
    return en_one if n == 1 else en_many


def plural(n: int, word: str, *, grouped: bool = False) -> str:
    """``3 nodes`` / ``3 ноды`` (``grouped``: 1,234 with thousands marked — 1 234 in Russian)."""
    if not grouped:
        return f"{n} {noun(n, word)}"
    return f"{ru_number(f'{n:,}') if _lang.get() == 'ru' else f'{n:,}'} {noun(n, word)}"

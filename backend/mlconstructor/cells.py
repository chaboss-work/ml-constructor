"""A table's cells (Stage 27; on their own since Stage 28, where the wiring of the columns needs them too).

What a cell holds, by the same rules everywhere — the editor follows them exactly (core/table.ts, tested on the
backend's own cases): a point in time written as text, an empty cell, a value that fits a column's type, a number
written plainly.
"""

from __future__ import annotations

import math
import re
from typing import Any

import numpy as np

_ISO = re.compile(
    r"^(\d{4})-(\d{1,2})-(\d{1,2})(?:[T ](\d{1,2}):(\d{2})(?::(\d{2})(?:\.(\d{1,9}))?)?)?\s*(Z|[+-]\d{2}(?::?\d{2})?)?$",
    re.IGNORECASE,
)
_DMY = re.compile(r"^(\d{1,2})\.(\d{1,2})\.(\d{4})(?:[ T](\d{1,2}):(\d{2})(?::(\d{2}))?)?$")
_DAYS = (31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)


def _leap(y: int) -> bool:
    return y % 4 == 0 and (y % 100 != 0 or y % 400 == 0)


def _days_from_civil(y: int, m: int, d: int) -> int:
    """Days from 1970-01-01 to a date of the proleptic Gregorian calendar."""
    y -= 1 if m <= 2 else 0
    era = (y if y >= 0 else y - 399) // 400
    yoe = y - era * 400
    doy = (153 * (m + (-3 if m > 2 else 9)) + 2) // 5 + d - 1
    doe = yoe * 365 + yoe // 4 - yoe // 100 + doy
    return era * 146097 + doe - 719468


def time_value(v: Any) -> float | None:
    """A point in time written as text — ``2024-03-01``, ``2024-03-01 14:30``,
    ``2024-03-01T14:30:05.250Z``, ``2024-03-01T14:30+03:00`` or ``01.03.2024 14:30`` — as
    milliseconds since 1970 (UTC; without a time zone, the time as written). None for
    anything else, an impossible date (31 February) included."""
    if not isinstance(v, str):
        return None
    s = v.strip()
    m = _ISO.match(s)
    if m:
        y, mo, d, h, mi, sec, frac, zone = m.groups()
    else:
        m = _DMY.match(s)
        if not m:
            return None
        d, mo, y, h, mi, sec = m.groups()
        frac = zone = None
    y, mo, d = int(y), int(mo), int(d)
    h, mi, sec = int(h or 0), int(mi or 0), int(sec or 0)
    if y < 1000 or not 1 <= mo <= 12:
        return None
    if not 1 <= d <= (29 if mo == 2 and _leap(y) else _DAYS[mo - 1]) or h > 23 or mi > 59 or sec > 59:
        return None
    ms = int((frac or "")[:3].ljust(3, "0"))
    off = 0
    if zone and zone.upper() != "Z":
        digits = zone[1:].replace(":", "")
        oh, om = int(digits[:2]), int(digits[2:4] or 0)
        if oh > 23 or om > 59:
            return None
        off = (-1 if zone[0] == "-" else 1) * (oh * 60 + om)
    return float(((_days_from_civil(y, mo, d) * 24 + h) * 60 + mi - off) * 60_000 + sec * 1000 + ms)


def is_number(v: Any) -> bool:
    return isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool) and math.isfinite(v)


def is_missing(v: Any) -> bool:
    """An empty cell: nothing, an empty text, or a number that is not one (NaN)."""
    if v is None:
        return True
    if isinstance(v, str):
        return not v.strip()
    return isinstance(v, (float, np.floating)) and math.isnan(v)


def fits(kind: str, v: Any) -> bool:
    """Whether a value (not a missing one) fits a column of this type."""
    if kind == "number":
        return is_number(v)
    if kind == "category":
        return is_number(v) or isinstance(v, str)
    if kind == "text":
        return isinstance(v, str)
    if kind == "time":
        return time_value(v) is not None
    return True  # a picture


def plain(v: Any) -> int | float | str:
    """A number as an int when it is whole (the class 3, not 3.0)."""
    if isinstance(v, str):
        return v
    f = float(v)
    return int(f) if f.is_integer() and abs(f) < 2**53 else f


def cell_text(v: Any) -> str:
    """A cell as text (a class's or a category's name): numbers written plainly (3, not 3.0)."""
    if v is None:
        return ""
    if isinstance(v, str):
        return v
    p = plain(v)
    return str(p) if not isinstance(p, float) else repr(p)

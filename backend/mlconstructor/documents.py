"""Stage 29 — a document as text for "Your text": a PDF (through ``pypdf``) or a DOCX
(a zip of XML: read with the standard library).

A book in a PDF is laid out in lines: a sentence breaks wherever the page ends a line,
and a word broken at a line's end keeps its hyphen. A language model learns from what
it is given, so the text is put back together the way it was written — a line that
goes on in lowercase joins the next, a word hyphenated across a line becomes one
word — and the typesetting's ligatures (ﬁ, ﬂ…) become letters again.
"""

from __future__ import annotations

import io
import re
import zipfile
from xml.etree import ElementTree as ET

from .i18n import tr
from .schema import TextExtractResult
from .shapes import GraphError

#: "Your text" takes up to this many characters (TrainSpec.text)
MAX_TEXT_CHARS = 1_000_000
#: a document file's largest size, in bytes
MAX_DOCUMENT_BYTES = 30 * 2**20
#: a DOCX's text part, unpacked, at most (a zip that would unpack into more is refused)
_MAX_DOCX_XML = 200 * 2**20
#: a PDF's pages read at most (a book is a few hundred)
MAX_PDF_PAGES = 3000

_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_LIGATURES = {"ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl", "ﬃ": "ffi", "ﬄ": "ffl", "ﬅ": "st", "ﬆ": "st"}
#: a sentence or a line that ends here does not go on in the next line
_ENDS = ".!?:;…»\"”)]"


def extract_text(name: str, data: bytes) -> TextExtractResult:
    """The text of a PDF or DOCX file — told apart by their first bytes, not the name."""
    if len(data) > MAX_DOCUMENT_BYTES:
        raise GraphError(tr("the file is over {v} MB: save a part of it, or its text as .txt", v=MAX_DOCUMENT_BYTES // 2**20),
                         code="text_file_too_big")
    if data[:5] == b"%PDF-":
        text, pages, kind = *_pdf_text(data), "pdf"
    elif data[:2] == b"PK":
        text, pages, kind = _docx_text(data), None, "docx"
    else:
        raise GraphError(tr("{name} is neither a PDF nor a DOCX file: open a PDF, a DOCX, or a plain text (.txt)", name=name or tr("the file")),
                         code="text_file_unknown")
    text = _tidy(text, joined=kind == "pdf")
    if not text.strip():
        raise GraphError(tr("{name} holds no text to read — a scanned book is pictures of pages: its text needs recognising (OCR) first", name=name or tr("the file")),
                         code="text_file_empty")
    return TextExtractResult(format=kind, text=text[:MAX_TEXT_CHARS], chars=len(text), pages=pages,
                             truncated=len(text) > MAX_TEXT_CHARS)


def _pdf_text(data: bytes) -> tuple[str, int]:
    from pypdf import PdfReader
    from pypdf.errors import PdfReadError

    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted and not reader.decrypt(""):
            raise GraphError(tr("the PDF is protected with a password: open it, save a copy without the password, and try again"),
                             code="text_file_protected")
        pages = reader.pages
        texts = [(p.extract_text() or "") for p in pages[:MAX_PDF_PAGES]]
        return "\n\n".join(t.strip("\n") for t in texts), len(pages)
    except GraphError:
        raise
    except (PdfReadError, ValueError, KeyError, TypeError, AttributeError, IndexError) as exc:
        raise GraphError(tr("the PDF could not be read ({exc}): it may be damaged — save it again, or its text as .txt", exc=type(exc).__name__),
                         code="text_file_broken")


def _docx_text(data: bytes) -> str:
    """Every paragraph of the document, in order: its runs' text, tabs and line breaks."""
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            info = z.getinfo("word/document.xml")
            if info.file_size > _MAX_DOCX_XML:
                raise GraphError(tr("the DOCX's text is too large to read here"), code="text_file_too_big")
            xml = z.read(info)
        out: list[str] = []
        for event, el in ET.iterparse(io.BytesIO(xml), events=("start", "end")):
            if event == "start":
                if el.tag == _W + "tab":
                    out.append("\t")
                elif el.tag in (_W + "br", _W + "cr"):
                    out.append("\n")
            elif el.tag == _W + "t":
                out.append(el.text or "")
            elif el.tag == _W + "p":
                out.append("\n")
        return "".join(out)
    except GraphError:
        raise
    except KeyError:
        raise GraphError(tr("the file is a zip, but not a DOCX (it has no word/document.xml): open a PDF, a DOCX, or a plain text (.txt)"),
                         code="text_file_unknown")
    except (zipfile.BadZipFile, ET.ParseError, ValueError, OSError) as exc:
        raise GraphError(tr("the DOCX could not be read ({exc}): it may be damaged — save it again, or its text as .txt", exc=type(exc).__name__),
                         code="text_file_broken")


def _tidy(text: str, joined: bool) -> str:
    """The text as written: ligatures as letters, no soft hyphens or stray controls, at
    most one empty line in a row — and, for a PDF (``joined``), a word hyphenated at a
    line's end made whole and a line that goes on in lowercase joined to the next."""
    for lig, letters in _LIGATURES.items():
        text = text.replace(lig, letters)
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("­", "").replace("\x00", "").replace("\f", "\n")
    lines = [ln.rstrip() for ln in text.split("\n")]
    if joined:
        merged: list[str] = []
        for ln in lines:
            prev = merged[-1] if merged else ""
            head = ln.lstrip()
            if prev and head and head[0].islower():
                if prev.endswith("-") and len(prev) > 1 and prev[-2].isalpha():
                    merged[-1] = prev[:-1] + head  # a word broken at the line's end
                    continue
                if prev[-1] not in _ENDS:
                    merged[-1] = prev + " " + head  # the sentence goes on
                    continue
            merged.append(ln)
        lines = merged
    text = "\n".join(lines)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip("\n")

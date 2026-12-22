"""Stage 36.2 — the editor without a server: what the static site needs from the backend, baked into JSON.

The site on the store runs no Python and trains nothing: training happens in the visitor's own Colab. The
editor works out shapes, parameter counts and problems itself (frontend/src/app/core/offline, TypeScript)
with what is written here once — the catalogues (layers, optimizers, datasets, the library, the errors and
their words, growing networks), the library's graphs, the backend's Russian texts and a few constants. The
tests (test_end_to_end.py) check that the files are the backend's as it is now, and write the cases the
TypeScript is checked against: the backend's own answers for the same graphs.

    python tools/offline_bake.py                 rewrite the baked files and the cases
    python tools/offline_bake.py --check         exit 1 when one of them is out of date
    python tools/offline_bake.py --files         rewrite the baked files only (the cases take minutes)
    python tools/offline_bake.py --full FILE     write the cases with the connection inspector's whole answers
                                                 (not their fingerprints) to FILE, to see where the TypeScript differs
"""

from __future__ import annotations

import json
import os
import sys

BACKEND = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BACKEND not in sys.path:
    sys.path.insert(0, BACKEND)

import mlconstructor as mlc  # noqa: E402
from mlconstructor.architectures import get_architecture, list_architectures  # noqa: E402
from mlconstructor.connections import MAX_AUTO_PARAMS  # noqa: E402
from mlconstructor.datasets import _ALIASES, _DATASETS  # noqa: E402
from mlconstructor.diagnostics import MAX_FIXES  # noqa: E402
from mlconstructor.error_codes import OTHER  # noqa: E402
from mlconstructor.i18n import LANGS, NOUNS, language, load_table, tr  # noqa: E402
from mlconstructor.schema import TrainSpec  # noqa: E402

FRONTEND_CORE = os.path.join(os.path.dirname(BACKEND), "frontend", "src", "app", "core")
BAKED_DIR = os.path.join(FRONTEND_CORE, "offline", "baked")
CASES_PATH = os.path.join(FRONTEND_CORE, "offline", "offline-cases.json")


def _dump(v):
    if hasattr(v, "model_dump"):
        return v.model_dump(mode="json")
    if isinstance(v, list):
        return [_dump(x) for x in v]
    if isinstance(v, dict):
        return {k: _dump(x) for k, x in v.items()}
    return v


def catalog(lang: str) -> dict:
    """Everything the editor fetches once, in one language — as the server gives it."""
    with language(lang):
        return {
            "layers": _dump(mlc.catalog()),
            "optimizers": _dump(mlc.optimizer_catalog()),
            "datasets": _dump(mlc.list_datasets()),
            "architectures": _dump(mlc.list_architectures()),
            "errors": _dump(mlc.error_catalog()),
            "growing": _dump(mlc.growing_catalog()),
            # a code the catalogue does not know is told with this entry's words (diagnostics.entry)
            "other": {"code": OTHER.code, "category": OTHER.category, "severity": OTHER.severity,
                      "title": tr(OTHER.title), "why": tr(OTHER.why), "todo": tr(OTHER.todo)},
        }


def engine() -> dict:
    """The constants the editor's own checks use, as the backend has them."""
    return {
        "version": mlc.__version__,
        "api": mlc.API_LEVEL,
        "layer_count": len(mlc.LAYER_REGISTRY),
        "train_defaults": TrainSpec().model_dump(mode="json"),
        "max_train_params": int(mlc.MAX_TRAIN_PARAMS),
        "max_auto_params": int(MAX_AUTO_PARAMS),
        "max_fixes": int(MAX_FIXES),
        "datasets": {d.id: {"fixed_shape": list(d.fixed_shape) if d.fixed_shape else None,
                            "fixed_classes": d.fixed_classes, "kind": d.kind} for d in _DATASETS},
        "dataset_aliases": dict(_ALIASES),
        "nouns": {k: list(v) for k, v in NOUNS.items()},
        "example_text": mlc.EXAMPLE_TEXT,
    }


def baked() -> dict[str, object]:
    """File name -> content, for every baked file."""
    out: dict[str, object] = {f"catalog.{lang}.json": catalog(lang) for lang in LANGS}
    # the library's graphs, and each flagship's real size (reached from its mini entry, not listed itself)
    ids = [i for a in list_architectures() for i in (a.id, a.real_id) if i]
    out["gallery.json"] = {i: _dump(get_architecture(i)) for i in ids}
    out["locale.ru.json"] = dict(sorted(load_table("ru")[0].items()))
    out["engine.json"] = engine()
    return out


def text_of(content) -> str:
    """One way to write every baked file: sorted keys, readable, Russian as it is."""
    return json.dumps(content, ensure_ascii=False, sort_keys=True, indent=1) + "\n"


def cases_text(cases: list[dict]) -> str:
    """The cases, one per line (the file stays small and a diff shows which case changed)."""
    return "[\n" + ",\n".join(json.dumps(c, ensure_ascii=False, sort_keys=True) for c in cases) + "\n]\n"


def _cases(full: bool = False) -> list[dict]:
    sys.path.insert(0, os.path.join(BACKEND, "tests"))
    from test_end_to_end import _offline_cases  # the tests own the broken graphs the cases are made of

    return _offline_cases(full=full)


def stale() -> list[str]:
    """The files that differ from what the backend gives now."""
    out = []
    for name, content in baked().items():
        path = os.path.join(BAKED_DIR, name)
        if not os.path.exists(path) or open(path, encoding="utf-8").read() != text_of(content):
            out.append(path)
    if not os.path.exists(CASES_PATH) or open(CASES_PATH, encoding="utf-8").read() != cases_text(_cases()):
        out.append(CASES_PATH)
    return out


def write(files_only: bool = False) -> None:
    os.makedirs(BAKED_DIR, exist_ok=True)
    for name, content in baked().items():
        with open(os.path.join(BAKED_DIR, name), "w", encoding="utf-8", newline="\n") as f:
            f.write(text_of(content))
    if files_only:
        print(f"записано: {len(baked())} файла в {BAKED_DIR} (случаи сверки не тронуты)")
        return
    cases = _cases()
    with open(CASES_PATH, "w", encoding="utf-8", newline="\n") as f:
        f.write(cases_text(cases))
    print(f"записано: {len(baked())} файла в {BAKED_DIR} и {len(cases)} случаев сверки в {CASES_PATH}")


if __name__ == "__main__":
    if "--full" in sys.argv[1:]:
        target = sys.argv[sys.argv.index("--full") + 1]
        cases = _cases(full=True)
        with open(target, "w", encoding="utf-8", newline="\n") as f:
            f.write(cases_text(cases))
        print(f"записано: {len(cases)} случаев сверки с полными ответами в {target}")
        sys.exit(0)
    if "--check" in sys.argv[1:]:
        old = stale()
        for path in old:
            print(f"устарел: {path}")
        sys.exit(1 if old else 0)
    write(files_only="--files" in sys.argv[1:])

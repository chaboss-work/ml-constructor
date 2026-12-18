"""FastAPI entry point for the ML Constructor backend.

Run from the ``backend/`` directory:

    .venv\\Scripts\\python.exe -m uvicorn app:app --port 8050 --reload

Endpoints:
    GET  /health   liveness + layer count
    GET  /layers   the layer palette the UI renders (with a hint per layer: its strengths, when to take it)
    GET  /optimizers   every optimizer the training can use, with what each is good at (Stage 31)
    POST /build    graph spec -> model summary (shapes, param counts) or 422
    POST /diagnose every problem and warning of a graph, explained, with one-click fixes (Stage 21)
    GET  /errors   the catalogue of every error / warning code and the glossary (Stage 21)
    POST /train    graph spec -> tiny training run -> loss curve + accuracy
    POST /test     the final test: a run's weights on the test rows (Stage 16)
    POST /generate continue a prompt with weights trained on your text (Stage 18; top-k / top-p: Stage 29)
    POST /text/extract   a PDF or DOCX as text for "Your text" (Stage 29)
    POST /candles/predict  a run's predictions over the held-out period of your candles (Stage 30)
    POST /formula/check    your activation's formula read and looked at: f and f' over x, the checks (Stage 31)
    GET  /growing          the growing networks: every growth rule and limit with what it does, the presets (Stage 33)
    POST /grow[/stream]    grow GNG, SOINN, ESOINN or a genetic algorithm on a shape or the project's rows (Stage 33)
    POST /grow/export      a grown network as standalone Python (NumPy only) (Stage 33)
    GET  /runs/{id}/weights   download a run's weights (.pt)
    POST /weights/upload      load a weights file into the graph (kept as a run)
    POST /projects/normalize   any project file version -> current format + warnings
    GET/PUT/DELETE /projects[/{slug}]   the optional server-side project store
"""

from __future__ import annotations

import base64
import binascii
import json
import math
import os
import urllib.parse

from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

import mlconstructor as mlc
from mlconstructor.projects import MAX_PROJECT_BYTES
from mlconstructor.schema import (
    ActivationsRequest,
    ActivationsResult,
    ArchitectureInfo,
    BuildResult,
    CandlePredictions,
    CandlePredictRequest,
    ConnectionOptions,
    ConnectionOptionsRequest,
    DataCopyRequest,
    DataCopyResult,
    DataPreview,
    DatasetInfo,
    Diagnosis,
    DrawRequest,
    DrawResult,
    ErrorCatalog,
    EvolveFinalRequest,
    EvolveRequest,
    ExportResult,
    FormulaCheckRequest,
    FormulaCheckResult,
    GenerateRequest,
    GenerateResult,
    GraphSpec,
    GrowRequest,
    InspectRequest,
    InspectResult,
    LayerInfo,
    OptimizerInfo,
    PredictRequest,
    PredictResult,
    ProjectLoadResult,
    ProjectSaveResult,
    ProjectSummary,
    RunResult,
    SuggestResult,
    TableRequest,
    TableView,
    TestRequest,
    TestResult,
    TextExtractRequest,
    TextExtractResult,
    TrainResult,
    WeightsInfo,
    WeightsUpload,
)
from mlconstructor.i18n import lang_from_header, reset_lang, set_lang
from mlconstructor.i18n import tr
from mlconstructor.i18n import tr
from mlconstructor.shapes import ShapeError

app = FastAPI(title="ML Constructor Backend", version=mlc.__version__)

# v1 dev: allow any origin so the Angular frontend (any port / host) can call in.
# Tighten to the real frontend origin before any public deployment.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class _LanguageMiddleware:
    """Stage 24 — every response speaks the language its request asks for
    (``Accept-Language: ru`` -> Russian; anything else -> English). Plain ASGI, so the
    language also holds while a training run streams."""

    def __init__(self, inner):
        self.inner = inner

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.inner(scope, receive, send)
        header = dict(scope.get("headers") or []).get(b"accept-language", b"").decode("latin-1")
        token = set_lang(lang_from_header(header))
        try:
            await self.inner(scope, receive, send)
        finally:
            reset_lang(token)


app.add_middleware(_LanguageMiddleware)

_USER_ERRORS = (ShapeError, KeyError, ValueError)


def _error_info(exc: Exception, spec: GraphSpec | None = None) -> dict:
    """Stage 21 — the problem in plain words: its code, title, why, what to do and fixes
    checked on ``spec`` (plus Stage 14's message / node_id / edge / hint)."""
    try:
        return mlc.describe_error(exc, spec)
    except Exception:  # noqa: BLE001 - explaining an error must never hide it
        return {"message": str(exc), "node_id": getattr(exc, "node_id", None), "edge": None,
                "hint": getattr(exc, "hint", None), "code": getattr(exc, "code", None)}


def _unprocessable(exc: Exception, spec: GraphSpec | None = None) -> JSONResponse:
    """422 for a mistake in the graph: ``detail`` is the message (as before) and,
    since Stage 14, ``error`` says where it is (node / connection) and what to do —
    since Stage 21 with its catalogue code, why it happens and one-click fixes."""
    return JSONResponse(status_code=422, content={"detail": str(exc), "error": _error_info(exc, spec)})


def _not_found(exc: Exception) -> JSONResponse:
    """404 for weights that are gone (Stage 21: with what to do about it)."""
    return JSONResponse(status_code=404, content={"detail": str(exc), "error": _error_info(exc)})


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "version": mlc.__version__,
        "layers": len(mlc.LAYER_REGISTRY),
        "cuda_available": mlc.cuda_available(),  # no when the GPUs were hidden at start (see mlconstructor.gpu)
        "server_projects": mlc.server_projects_enabled(),
        "api": mlc.API_LEVEL,
    }


@app.get("/layers", response_model=list[LayerInfo])
def layers() -> list[LayerInfo]:
    return mlc.catalog()


@app.get("/optimizers", response_model=list[OptimizerInfo])
def optimizers() -> list[OptimizerInfo]:
    """Stage 31 (addition) — every optimizer: what it does, its strengths, the tasks it suits, what to
    watch out for, a learning rate it usually starts well with — in the request's language."""
    return mlc.optimizer_catalog()


@app.post("/build", response_model=BuildResult)
def build(spec: GraphSpec) -> BuildResult:
    """Shapes and parameter counts. Built on the meta device (Stage 17): no weight is
    made, so even a 671-billion-parameter flagship is sized in seconds."""
    try:
        _model, result = mlc.build_model(spec, meta=True)
        result.task = _model.task_plan.task  # Stage 20
        result.runnable = result.total_params <= mlc.MAX_TRAIN_PARAMS
        # Stage 19: several inputs, or a picture as output — it builds and runs, not trains (yet)
        result.train_note = mlc.train_block_reason(spec, result) if result.runnable else None
        result.trainable = result.runnable and result.train_note is None
        result.max_train_params = mlc.MAX_TRAIN_PARAMS
        return result
    except _USER_ERRORS as exc:
        return _unprocessable(exc, spec)


@app.post("/diagnose", response_model=Diagnosis)
def diagnose(spec: GraphSpec) -> Diagnosis:
    """Stage 21 — the editor's live check after each edit: every problem at once (not
    just the first), warnings for graphs that build but are probably wrong, each with
    a title in plain words, why, what to do and fixes checked on a copy of the graph;
    plus the build (as ``/build`` gives it) when there is one. Never a 422."""
    return mlc.diagnose(spec)


@app.get("/errors", response_model=ErrorCatalog)
def errors() -> ErrorCatalog:
    """Stage 21 — every error and warning the editor can meet, and the glossary."""
    return mlc.error_catalog()


@app.post("/generate/images", response_model=DrawResult)
def generate_images(req: DrawRequest) -> DrawResult:
    """Stage 20 — draw pictures with a run's weights (a diffusion model or a VAE)."""
    try:
        return mlc.draw(req.spec, req.run_id, req.count, req.label, req.steps, req.guidance, req.seed)
    except mlc.RunNotFound as exc:
        return _not_found(exc)
    except _USER_ERRORS as exc:
        return _unprocessable(exc, req.spec)


@app.post("/run", response_model=RunResult)
def run(spec: GraphSpec) -> RunResult:
    """Stage 19 — one forward pass on random inputs: the network really runs (the
    output's shape and numbers, the time it took). Works for several inputs."""
    try:
        return mlc.run_once(spec)
    except _USER_ERRORS as exc:
        return _unprocessable(exc, spec)


def _prepare_training(spec: GraphSpec):
    """Build the model with reproducible starting weights (Stage 16: the run's seed)
    and load the weights to start from, if any. Returns (model, in_shape, train spec)."""
    mlc.check_trainable(spec)  # sized on the meta device first: a real-scale flagship is refused here
    model, result = mlc.build_model(spec, seed=spec.train.seed)
    if not result.layers or result.layers[0].out_shape is None:
        raise ShapeError(tr("graph has no Input node to take a shape from"))
    in_shape = tuple(result.layers[0].out_shape)
    return model, in_shape, mlc.start_from_run(model, spec.train)


def _json_safe(v):
    """Stage 26 — a number that is not finite (a run that broke down) as null: JSON has no NaN."""
    if isinstance(v, float):
        return v if math.isfinite(v) else None
    if isinstance(v, dict):
        return {k: _json_safe(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_json_safe(x) for x in v]
    return v


@app.post("/train", response_model=TrainResult)
def train(spec: GraphSpec) -> TrainResult:
    try:
        model, in_shape, train_spec = _prepare_training(spec)
        result = mlc.train_model(model, in_shape, train_spec)
        return JSONResponse(content=_json_safe(mlc.save_trained(model, in_shape, train_spec, result).model_dump()))
    except _USER_ERRORS as exc:
        return _unprocessable(exc, spec)


@app.post("/train/stream")
def train_stream(spec: GraphSpec) -> StreamingResponse:
    """Live training (Stage 11): stream newline-delimited JSON progress events —
    ``start`` once, a ``step`` per optimizer step, an ``epoch`` per finished epoch,
    then ``done`` with the full TrainResult. A bad graph still fails fast with 422."""
    try:
        model, in_shape, train_spec = _prepare_training(spec)
    except _USER_ERRORS as exc:
        return _unprocessable(exc, spec)

    def events():
        try:
            for event in mlc.train_iter(model, in_shape, train_spec):
                if event["type"] == "done":  # keep the trained weights first (Stage 16): the result names them
                    result = mlc.save_trained(model, in_shape, train_spec, event["result"])
                    event = {"type": "done", "result": result.model_dump()}
                yield json.dumps(_json_safe(event)) + "\n"
        except _USER_ERRORS as exc:  # a training-time error -> stream it, don't 500
            yield json.dumps({"type": "error", "detail": str(exc), "error": _error_info(exc, spec)}) + "\n"

    return StreamingResponse(events(), media_type="application/x-ndjson")


@app.post("/suggest", response_model=SuggestResult)
def suggest(spec: GraphSpec) -> SuggestResult:
    """Smart adapters: propose nodes (e.g. Flatten) to reconcile mismatched
    connections. Never fails on a shape mismatch — it returns the fixes."""
    try:
        return SuggestResult(ok=True, proposals=mlc.suggest_for_graph(spec))
    except _USER_ERRORS as exc:
        return _unprocessable(exc, spec)


@app.get("/architectures", response_model=list[ArchitectureInfo])
def architectures() -> list[ArchitectureInfo]:
    """The library of ready public architectures (MLP, CNN, ResNet, GPT, …) the
    editor offers to drop onto the canvas as full, editable graphs."""
    return mlc.list_architectures()


@app.get("/architectures/{arch_id}", response_model=GraphSpec)
def architecture(arch_id: str) -> GraphSpec:
    """The full graph for one architecture — plain, editable nodes and edges."""
    try:
        return mlc.get_architecture(arch_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.get("/datasets", response_model=list[DatasetInfo])
def datasets() -> list[DatasetInfo]:
    """The datasets the trainer can run on (Stage 8). v1 = self-contained synthetic
    tasks (no download, no GPU); real datasets plug in behind the same contract."""
    return mlc.list_datasets()


@app.post("/data/preview", response_model=DataPreview)
def data_preview(spec: GraphSpec, rows: int = 6) -> DataPreview:
    """A few real rows of the training set for this graph, plus its format — the
    exact data training will see (Stage 8's data modal)."""
    try:
        return mlc.data_preview(spec, rows)
    except _USER_ERRORS as exc:
        return _unprocessable(exc, spec)


@app.post("/data/table", response_model=TableView)
def data_table(req: TableRequest) -> TableView:
    """Stage 27 — any dataset as a table: its typed columns with their statistics over
    every row, a page of the rows training sees (one part, one class or a text found in
    them, if asked) and the split into training, validation and test."""
    try:
        return mlc.dataset_table(req.spec, offset=req.offset, limit=req.limit, part=req.part, label=req.label,
                                 search=req.search, stats=req.stats)
    except _USER_ERRORS as exc:
        return _unprocessable(exc, req.spec)


@app.post("/data/copy", response_model=DataCopyResult)
def data_copy(req: DataCopyRequest) -> DataCopyResult:
    """08.12 — a built-in dataset copied into a table of your own, to change as you like: the rows training sees,
    wired as the dataset was. The built-in dataset stays as it is."""
    try:
        return DataCopyResult(**mlc.dataset_copy(req.spec, req.rows))
    except _USER_ERRORS as exc:
        return _unprocessable(exc, req.spec)


@app.post("/export/pytorch", response_model=ExportResult)
def export_pytorch(spec: GraphSpec, include_training: bool = True) -> ExportResult:
    """Standalone PyTorch source for this graph — a real ``nn.Module`` (optionally
    with a tiny training loop) that depends on nothing but torch (Stage 8)."""
    try:
        code = mlc.generate_pytorch(spec, include_training=include_training)
        return ExportResult(ok=True, filename="model.py", code=code)
    except _USER_ERRORS as exc:
        return _unprocessable(exc, spec)


@app.post("/connections/options", response_model=ConnectionOptions)
def connections_options(req: ConnectionOptionsRequest) -> ConnectionOptions:
    """The connection inspector (Stage 14): for one edge, the shape arriving, what
    "auto" picks, and every transform that applies — with parameters, presets and
    whether the target accepts the result."""
    try:
        return mlc.connection_options(req.spec, req.source, req.target)
    except _USER_ERRORS as exc:
        return _unprocessable(exc, req.spec)


# --- Final test & trained weights (Stage 16) --------------------------------------
@app.post("/test", response_model=TestResult)
def test(req: TestRequest) -> TestResult:
    """The final test: a run's weights on the rows kept out of training and out of
    the epoch-by-epoch validation, plus whether it is a fair check (same split)."""
    try:
        return mlc.test_run(req.spec, req.run_id)
    except mlc.RunNotFound as exc:
        return _not_found(exc)
    except _USER_ERRORS as exc:
        return _unprocessable(exc, req.spec)


@app.post("/predict", response_model=PredictResult)
def predict(req: PredictRequest) -> PredictResult:
    """Stage 25 — try the model: every class's probability for one input (a row, or a
    picture made the way the training pictures were), by a run's weights."""
    try:
        return mlc.predict(req.spec, req.run_id, input=req.input, image=req.image, invert=req.invert, row=req.row)
    except mlc.RunNotFound as exc:
        return _not_found(exc)
    except _USER_ERRORS as exc:
        return _unprocessable(exc, req.spec)


# --- Inside the model (Stage 26) ---------------------------------------------------
@app.post("/inspect", response_model=InspectResult)
def inspect_route(req: InspectRequest) -> InspectResult:
    """Stage 26 — what a trained run gets right and wrong on the held-out rows: the
    confusion matrix, every class's numbers, the most confident mistakes (with pictures)."""
    try:
        return mlc.inspect_run(req.spec, req.run_id, pair=req.pair, limit=req.limit)
    except mlc.RunNotFound as exc:
        return _not_found(exc)
    except _USER_ERRORS as exc:
        return _unprocessable(exc, req.spec)


@app.post("/activations", response_model=ActivationsResult)
def activations_route(req: ActivationsRequest) -> ActivationsResult:
    """Stage 26 — what every convolution sees in one example (a held-out row, or a picture
    or row of your own), and the first convolution's filters."""
    try:
        return mlc.run_activations(req.spec, req.run_id, index=req.index, input=req.input, image=req.image,
                                   invert=req.invert, channels=req.channels)
    except mlc.RunNotFound as exc:
        return _not_found(exc)
    except _USER_ERRORS as exc:
        return _unprocessable(exc, req.spec)


@app.post("/generate", response_model=GenerateResult)
def generate(req: GenerateRequest) -> GenerateResult:
    """Stage 18 — your GPT writes: continue a prompt with a run's weights, trained on
    "Your text", one character at a time."""
    try:
        return mlc.generate(req.spec, req.run_id, req.prompt, req.length, req.temperature, req.seed, req.top_k, req.top_p)
    except mlc.RunNotFound as exc:
        return _not_found(exc)
    except _USER_ERRORS as exc:
        return _unprocessable(exc, req.spec)


@app.post("/candles/predict", response_model=CandlePredictions)
def candles_predict(req: CandlePredictRequest) -> CandlePredictions:
    """Stage 30 — what a run trained on candles says about the held-out period (the test part,
    else validation), window by window next to what happened, and the plain baseline to beat."""
    try:
        return mlc.candle_predict(req.spec, req.run_id)
    except mlc.RunNotFound as exc:
        return _not_found(exc)
    except _USER_ERRORS as exc:
        return _unprocessable(exc, req.spec)


@app.post("/formula/check", response_model=FormulaCheckResult)
def formula_check(req: FormulaCheckRequest) -> FormulaCheckResult:
    """Stage 31 — your activation's formula read by the allow-list parser (never run as code):
    the coefficients it uses, f and f' (autograd) over x, and what is worth knowing — or where
    and why it cannot be read."""
    return mlc.check_formula(req)


@app.get("/growing")
def growing_catalog() -> dict:
    """Stage 33 — the growing networks: every algorithm with its growth rules (each with what it does and
    the rule whose effect it moves), the limits of expansion and stop rules, the 2D shapes, the presets."""
    return mlc.growing_catalog()


@app.post("/grow")
def grow(req: GrowRequest):
    """Stage 33 — grow a network on a 2D shape or the rows the project trains on: its snapshots to replay,
    the numbers over the steps, what every rule did and every limit reached, the network itself."""
    try:
        return JSONResponse(content=_json_safe(mlc.grow_run(mlc.grow_prepare(req))))
    except _USER_ERRORS as exc:
        return _unprocessable(exc, req.project)


@app.post("/grow/stream")
def grow_stream(req: GrowRequest) -> StreamingResponse:
    """Stage 33 — the growth live, as newline-delimited JSON: ``start`` with the data's picture, a ``snap``
    per snapshot as the network grows, then ``done`` with the result. Bad settings or data fail fast (422)."""
    try:
        prep = mlc.grow_prepare(req)
    except _USER_ERRORS as exc:
        return _unprocessable(exc, req.project)

    def events():
        try:
            for event in mlc.grow_stream(prep):
                yield json.dumps(_json_safe(event)) + "\n"
        except _USER_ERRORS as exc:
            yield json.dumps({"type": "error", "detail": str(exc), "error": _error_info(exc, req.project)}) + "\n"

    return StreamingResponse(events(), media_type="application/x-ndjson")


@app.post("/evolve/plan")
def evolve_plan(req: EvolveRequest):
    """Stage 35 — Hybrids, before the search: every knob of the project (the learning rate, the batch size,
    the optimizer, the weight decay, every Dropout node's share; on or off, its range), the settings of the
    search, how many copies it trains and what is worth knowing. The network itself is never changed."""
    try:
        return JSONResponse(content=_json_safe(mlc.evolve_plan(req)))
    except mlc.RunNotFound as exc:
        return _not_found(exc)
    except _USER_ERRORS as exc:
        return _unprocessable(exc, req.project)


@app.post("/evolve/stream")
def evolve_stream(req: EvolveRequest) -> StreamingResponse:
    """Stage 35 — the search live, as newline-delimited JSON: ``start``, then for every copy ``training``,
    ``tick`` while it trains and ``copy`` with its score on the validation rows; ``estimate`` after the
    first copy, ``generation`` after each generation (the evolution's and the random search's beside it),
    then ``done`` with the journal. The test rows are never read. Bad settings fail fast (422)."""
    try:
        prep = mlc.evolve_prepare(req)
    except mlc.RunNotFound as exc:
        return _not_found(exc)
    except _USER_ERRORS as exc:
        return _unprocessable(exc, req.project)

    def events():
        try:
            for event in mlc.evolve_stream(prep):
                yield json.dumps(_json_safe(event)) + "\n"
        except _USER_ERRORS as exc:
            yield json.dumps({"type": "error", "detail": str(exc), "error": _error_info(exc, req.project)}) + "\n"

    return StreamingResponse(events(), media_type="application/x-ndjson")


@app.post("/evolve/final")
def evolve_final(req: EvolveFinalRequest) -> StreamingResponse:
    """Stage 35 — the final check, once, after the search, as newline-delimited JSON: ``start`` (the
    contestants — the project's settings, the evolution's best, the random search's best — and the new
    seeds), then for every network ``training``, ``tick`` while it trains and ``result`` with its score on
    the test rows (validation and training beside it), then ``done`` with the means, the spreads between the
    seeds and the verdicts. Each trains anew with the project's full budget; the rows and the split stay the
    search's. Bad settings fail fast (422)."""
    try:
        prep = mlc.evolve_final_prepare(req)
    except mlc.RunNotFound as exc:
        return _not_found(exc)
    except _USER_ERRORS as exc:
        return _unprocessable(exc, req.project)

    def events():
        try:
            for event in mlc.evolve_final_stream(prep):
                yield json.dumps(_json_safe(event)) + "\n"
        except _USER_ERRORS as exc:
            yield json.dumps({"type": "error", "detail": str(exc), "error": _error_info(exc, req.project)}) + "\n"

    return StreamingResponse(events(), media_type="application/x-ndjson")


@app.post("/grow/export", response_model=ExportResult)
def grow_export(req: GrowRequest) -> ExportResult:
    """Stage 33 — the network as standalone Python that needs only NumPy: the growing code itself, the
    settings, the nodes as grown here, ``classify(rows)`` — and, for a shape, growing it again to check."""
    try:
        return ExportResult(**mlc.grow_export(mlc.grow_prepare(req)))
    except _USER_ERRORS as exc:
        return _unprocessable(exc, req.project)


@app.post("/text/extract", response_model=TextExtractResult)
async def text_extract(request: Request) -> TextExtractResult:
    """Stage 29 — a PDF or DOCX file (base64 in ``data``) read as text for "Your text":
    a book's lines put back together, its first 1,000,000 characters."""
    too_big = tr("the file is over {v} MB: save a part of it, or its text as .txt", v=mlc.MAX_DOCUMENT_BYTES // 2**20)
    raw = await _read_json(request, mlc.MAX_DOCUMENT_BYTES * 4 // 3 + 4096, too_big)
    try:
        req = TextExtractRequest.model_validate(raw)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=tr("not a document upload: {exc}", exc=exc))
    try:
        data = base64.b64decode(req.data, validate=True)
    except (binascii.Error, ValueError):
        raise HTTPException(status_code=422, detail=tr("the file did not arrive intact (bad base64)"))
    try:
        return await run_in_threadpool(mlc.extract_text, req.name, data)
    except _USER_ERRORS as exc:
        return _unprocessable(exc)


@app.get("/text/example")
def text_example() -> dict:
    """Stage 18 — the example text for "Your text" (an original short story)."""
    return {"text": mlc.EXAMPLE_TEXT}


@app.get("/runs/{run_id}/weights")
def run_weights(run_id: str, name: str = "model") -> Response:
    """Download a run's weights as a ``.pt`` file (``torch.load(weights_only=True)``
    reads it; so does ``load_weights()`` in the exported ``model.py``)."""
    try:
        path = mlc.run_path(run_id)
    except mlc.RunNotFound as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    with open(path, "rb") as f:
        raw = f.read()
    base = (name or "model").strip()[:80] or "model"
    ascii_base = "".join(c if c.isascii() and (c.isalnum() or c in "-_ .") else "_" for c in base).strip()
    if not any(c.isalnum() for c in ascii_base):  # e.g. a Cyrillic name: the UTF-8 filename* carries it
        ascii_base = "model"
    quoted = urllib.parse.quote(base + "-weights.pt")
    disposition = f'attachment; filename="{ascii_base}-weights.pt"; filename*=UTF-8' + "''" + quoted
    return Response(content=raw, media_type="application/octet-stream", headers={"Content-Disposition": disposition})


# base64 makes an upload a third bigger than the file; the graph rides along.
_MAX_UPLOAD_JSON = mlc.MAX_WEIGHTS_BYTES * 4 // 3 + MAX_PROJECT_BYTES


@app.post("/weights/upload", response_model=WeightsInfo)
async def weights_upload(request: Request) -> WeightsInfo:
    """Load a weights file (``.pt``, base64 in ``data``) into the graph in ``spec``:
    it must fit; it is read safely (tensors only) and kept as a run to test or to
    train from."""
    too_big = tr("weights file is over {v} MB", v=mlc.MAX_WEIGHTS_BYTES // 2**20)
    raw = await _read_json(request, _MAX_UPLOAD_JSON, too_big)
    try:
        req = WeightsUpload.model_validate(raw)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=tr("not a weights upload: {exc}", exc=exc))
    try:
        data = base64.b64decode(req.data, validate=True)
    except (binascii.Error, ValueError):
        raise HTTPException(status_code=422, detail=tr("the weights file did not arrive intact (bad base64)"))
    if len(data) > mlc.MAX_WEIGHTS_BYTES:
        raise HTTPException(status_code=413, detail=too_big)
    try:
        return await run_in_threadpool(mlc.adopt_weights, req.spec, data)
    except _USER_ERRORS as exc:
        return _unprocessable(exc, req.spec)


# --- Projects: open any format version, optional server-side store (Stage 13) --
async def _read_json(request: Request, limit: int, too_big: str) -> object:
    """The request body as JSON, refusing anything over ``limit`` bytes before it
    is parsed."""
    declared = request.headers.get("content-length")
    if declared and declared.isdigit() and int(declared) > limit:
        raise HTTPException(status_code=413, detail=too_big)
    body = bytearray()
    async for chunk in request.stream():
        body += chunk
        if len(body) > limit:
            raise HTTPException(status_code=413, detail=too_big)
    try:
        return json.loads(bytes(body).decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        raise HTTPException(status_code=422, detail=tr("not a valid JSON file"))


async def _read_project_json(request: Request) -> object:
    """A project file from the body, within the project size limit. Raw JSON on
    purpose: older formats (and a bare graph spec) must be migrated *before* they
    are validated against the current model."""
    return await _read_json(request, MAX_PROJECT_BYTES, tr("project file is over {v} MB", v=MAX_PROJECT_BYTES // 2**20))


def _require_server_projects() -> None:
    if not mlc.server_projects_enabled():
        raise HTTPException(status_code=404, detail=tr("server-side projects are switched off on this instance"))


@app.post("/projects/normalize", response_model=ProjectLoadResult)
async def projects_normalize(request: Request) -> ProjectLoadResult:
    """Open a project file of any supported version — or a bare graph spec — and
    return it in the current format with warnings (migrated, unknown layers, broken
    edges, missing positions). Stateless: nothing is stored."""
    raw = await _read_project_json(request)
    try:
        return await run_in_threadpool(mlc.normalize_project, raw)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))


@app.get("/projects", response_model=list[ProjectSummary])
def projects_list() -> list[ProjectSummary]:
    """Projects stored on this server, most recently saved first."""
    _require_server_projects()
    return mlc.list_projects()


@app.post("/projects", response_model=ProjectSaveResult)
async def projects_create(request: Request) -> ProjectSaveResult:
    """Store a new project on the server under a fresh name derived from its title."""
    _require_server_projects()
    raw = await _read_project_json(request)

    def _create() -> ProjectSaveResult:
        return mlc.create_project(mlc.normalize_project(raw).project)

    try:
        return await run_in_threadpool(_create)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))


@app.get("/projects/{slug}", response_model=ProjectLoadResult)
def projects_get(slug: str) -> ProjectLoadResult:
    _require_server_projects()
    try:
        return mlc.load_project(slug)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=exc.args[0])
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))


@app.put("/projects/{slug}", response_model=ProjectSaveResult)
async def projects_put(slug: str, request: Request) -> ProjectSaveResult:
    """Save (create or overwrite) a project on the server. The body is a project
    file of any supported version; it is stored in the current format."""
    _require_server_projects()
    raw = await _read_project_json(request)

    def _save() -> ProjectSaveResult:
        return mlc.save_project(slug, mlc.normalize_project(raw).project)

    try:
        return await run_in_threadpool(_save)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))


@app.delete("/projects/{slug}")
def projects_delete(slug: str) -> dict:
    _require_server_projects()
    try:
        mlc.delete_project(slug)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=exc.args[0])
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    return {"ok": True, "slug": slug}


# --- Serve the built frontend so one process hosts the whole app on :8050 -----
# The API routes above are registered first, so they win over this catch-all
# mount; everything else (index.html, JS/CSS chunks, SPA routes) is served from
# the Angular production build. Requires `ng build` in ../frontend first.
_FRONTEND_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "frontend", "dist", "mlconstructor", "browser"
)
if os.path.isdir(_FRONTEND_DIR):
    app.mount("/", StaticFiles(directory=_FRONTEND_DIR, html=True), name="frontend")

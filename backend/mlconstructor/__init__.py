"""ML Constructor core — graph spec → ``nn.Module`` → training.

Public surface:

* :func:`catalog` — the layer palette (for ``GET /layers``).
* :func:`build_model` — turn a :class:`~mlconstructor.schema.GraphSpec` into a
  :class:`~mlconstructor.blocks.NeuralNetwork` plus a per-layer summary.
* :func:`train_model` — run the tiny v1 training loop and return the loss curve
  (since Stage 15 with a held-out validation part, see :func:`split_indices`).
* :func:`test_run` / :func:`adopt_weights` — the final test on kept or uploaded
  weights (Stage 16).
* :func:`normalize_project` & co. — open / save versioned project files (Stage 13).
"""

from __future__ import annotations

from .gpu import CUDA_HIDDEN, cuda_available  # first: settles hidden GPUs before torch starts the driver
from . import layers  # noqa: F401  (import-time side effect: registers all layers)
from .adapters import apply_adapter, suggest_for_graph
from .architectures import get_architecture, list_architectures
from .builder import build_model, connection_options
from .diagnostics import describe_error, diagnose, error_catalog, lint
from .fixes import apply_fix
from .datasets import list_datasets, make_dataset, make_rows, split_indices, split_parts, split_rows
from .documents import MAX_DOCUMENT_BYTES, extract_text  # Stage 29: a PDF or DOCX as text
from .example_text import EXAMPLE_TEXT
from .export import generate_pytorch
from .formula import check_formula  # Stage 31
from .growing import catalog as growing_catalog  # Stage 33: growing networks
from .growing import export_python as grow_export
from .growing import prepare as grow_prepare
from .growing import run as grow_run
from .growing import stream as grow_stream
from .evolve import plan as evolve_plan  # Stage 35: Hybrids — evolution tunes the training settings
from .evolve import prepare as evolve_prepare
from .evolve import run as evolve_run
from .evolve import stream as evolve_stream
from .evolve import final_prepare as evolve_final_prepare  # Stage 35: the final check on the test rows
from .evolve import final_run as evolve_final_run
from .evolve import final_stream as evolve_final_stream
from .optimizers import catalog as optimizer_catalog  # Stage 31 (addition)
from .projects import (
    create_project,
    delete_project,
    list_projects,
    load_project,
    normalize_project,
    save_project,
    server_projects_enabled,
    slugify,
)
from .registry import LAYER_REGISTRY, catalog, get_layer_cls
from .predict import predict  # Stage 25: try the model
from .inside import inspect_run, run_activations  # Stage 26: inside the model
from .tables import column_stats, dataset_copy, dataset_table  # Stage 27: datasets as tables (08.12: a copy of your own)
from .trainer import (
    MAX_TRAIN_PARAMS,
    adopt_weights,
    candle_predict,
    check_trainable,
    count_params,
    data_preview,
    draw,
    generate,
    run_once,
    save_trained,
    start_from_run,
    test_run,
    train_block_reason,
    train_iter,
    train_model,
)
from .weights import MAX_WEIGHTS_BYTES, RunNotFound, read_weights, run_path, weights_bytes

__version__ = "0.1.0"
#: The latest stage whose HTTP contract this backend serves (``GET /health`` reports
#: it), so the editor can tell when the server runs an older backend than the page.
API_LEVEL = 35

__all__ = [
    "extract_text",
    "MAX_DOCUMENT_BYTES",
    "build_model",
    "connection_options",
    "diagnose",
    "describe_error",
    "error_catalog",
    "lint",
    "apply_fix",
    "train_model",
    "train_iter",
    "data_preview",
    "candle_predict",
    "check_formula",
    "optimizer_catalog",
    "catalog",
    "get_layer_cls",
    "suggest_for_graph",
    "apply_adapter",
    "list_architectures",
    "get_architecture",
    "list_datasets",
    "make_dataset",
    "split_indices",
    "split_parts",
    "split_rows",
    "make_rows",
    "generate",
    "EXAMPLE_TEXT",
    "check_trainable",
    "run_once",
    "draw",
    "train_block_reason",
    "count_params",
    "MAX_TRAIN_PARAMS",
    "save_trained",
    "start_from_run",
    "test_run",
    "predict",
    "inspect_run",
    "run_activations",
    "dataset_table",
    "dataset_copy",
    "column_stats",
    "adopt_weights",
    "read_weights",
    "weights_bytes",
    "run_path",
    "RunNotFound",
    "MAX_WEIGHTS_BYTES",
    "generate_pytorch",
    "normalize_project",
    "create_project",
    "list_projects",
    "load_project",
    "save_project",
    "delete_project",
    "server_projects_enabled",
    "slugify",
    "cuda_available",
    "CUDA_HIDDEN",
    "LAYER_REGISTRY",
    "__version__",
    "API_LEVEL",
]

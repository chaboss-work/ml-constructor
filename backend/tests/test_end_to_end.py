"""End-to-end M1 proof — no UI, no network, no dataset download.

Proves the whole backend pipeline from a hand-written graph spec:

* the layer catalogue is populated;
* a graph builds into a model with correct, auto-inferred shapes;
* training the model makes the loss drop (synthetic but learnable task);
* an invalid connection is rejected with a clear, node-pointed error;
* the Block mother-class repeats a group N times.

Run directly:  .venv\\Scripts\\python.exe tests\\test_end_to_end.py
Or via pytest: .venv\\Scripts\\python.exe -m pytest tests -q
"""

from __future__ import annotations

import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # backend/ on path
# Stage 16: every /train keeps its weights as a run — in a throwaway folder during the suite,
# removed when the process ends (unless the caller chose the folder).
if "MLC_RUNS_DIR" not in os.environ:
    import atexit
    import shutil

    os.environ["MLC_RUNS_DIR"] = tempfile.mkdtemp(prefix="mlc-test-runs-")
    atexit.register(shutil.rmtree, os.environ["MLC_RUNS_DIR"], True)

import torch  # noqa: E402

import mlconstructor as mlc  # noqa: E402
from mlconstructor.adapters import apply_adapter, suggest_for_graph  # noqa: E402
from mlconstructor.architectures import get_architecture, list_architectures  # noqa: E402
from mlconstructor.blocks import Block  # noqa: E402
from mlconstructor.layers.activation import ReLUNode  # noqa: E402
from mlconstructor.layers.linear import LinearNode  # noqa: E402
from mlconstructor.schema import GraphSpec  # noqa: E402
from mlconstructor.shapes import ShapeError  # noqa: E402

CNN_MLP = {
    "nodes": [
        {"id": "in", "type": "Input", "params": {"shape": [1, 28, 28]}},
        {"id": "conv", "type": "Conv2d", "params": {"out_channels": 8, "kernel_size": 3}},
        {"id": "bn", "type": "BatchNorm2d", "params": {}},
        {"id": "act1", "type": "ReLU", "params": {}},
        {"id": "flat", "type": "Flatten", "params": {}},
        {"id": "fc1", "type": "Linear", "params": {"out_features": 32}},
        {"id": "act2", "type": "ReLU", "params": {}},
        {"id": "fc2", "type": "Linear", "params": {"out_features": 10}},
        {"id": "out", "type": "Output", "params": {}},
    ],
    "edges": [
        ["in", "conv"], ["conv", "bn"], ["bn", "act1"], ["act1", "flat"],
        ["flat", "fc1"], ["fc1", "act2"], ["act2", "fc2"], ["fc2", "out"],
    ],
    "train": {"epochs": 3, "lr": 0.01, "batch_size": 64, "samples": 512, "seed": 0},
}


def _pinned(graph: dict, src: str, dst: str, transform: str = "none", **params) -> dict:
    """``graph`` with the connection ``src -> dst`` pinned to ``transform`` (Stage 14).
    Pinned to "none" (Direct), a connection passes data through unchanged — the way
    every connection behaved before Stage 14 made them adapt shapes on their own."""
    settings = [s for s in graph.get("edge_settings", []) if (s["source"], s["target"]) != (src, dst)]
    settings.append({"source": src, "target": dst, "transform": transform, "params": params})
    return {**graph, "edge_settings": settings}


def test_layer_catalog():
    cat = mlc.catalog()
    types = {c.type for c in cat}
    assert {"Input", "Output", "Linear", "Conv2d", "ReLU", "BatchNorm2d", "Flatten"} <= types
    assert {"Add", "Concat"} <= types, "Stage 1 merge nodes should be in the catalogue"
    assert {
        "Dropout", "MaxPool2d", "AvgPool2d", "AdaptiveAvgPool2d", "GELU", "LeakyReLU",
        "Softmax", "BatchNorm1d", "LayerNorm", "GroupNorm", "ConvTranspose2d",
    } <= types, "Stage 2 layers should be in the catalogue"
    assert {"Embedding", "RNN", "LSTM", "GRU"} <= types, "Stage 3 sequence layers should be in the catalogue"
    assert {"MultiheadAttention", "TransformerEncoderLayer", "PositionalEncoding"} <= types, (
        "Stage 4 attention layers should be in the catalogue"
    )
    assert "Repeat" in types, "Stage 6 block (Repeat) should be in the catalogue"
    print(f"[catalog] {len(cat)} layers: {sorted(types)}")


def test_build_summary_shapes():
    spec = GraphSpec.model_validate(CNN_MLP)
    _model, build = mlc.build_model(spec)
    assert build.ok and build.total_params > 0
    out = {s.id: s.out_shape for s in build.layers}
    assert out["conv"] == [8, 26, 26]        # (1,28,28), k=3, no pad -> (8,26,26)
    assert out["flat"] == [8 * 26 * 26]       # 5408
    assert out["fc2"] == [10]
    print(f"[build] total_params={build.total_params:,}  order={build.order}")


def test_train_loss_drops():
    spec = GraphSpec.model_validate(CNN_MLP)
    model, build = mlc.build_model(spec)
    in_shape = tuple(build.layers[0].out_shape)
    res = mlc.train_model(model, in_shape, spec.train)
    print(
        f"[train] steps={res.steps}  loss {res.loss_curve[0]:.3f} -> {res.final_loss:.3f}"
        f"  acc={res.final_accuracy:.3f}  device={res.device}"
    )
    assert res.steps > 0 and res.loss_curve
    assert res.final_loss < res.loss_curve[0], (res.final_loss, res.loss_curve[0])
    assert res.final_accuracy > 0.8


def test_shape_error_is_clear():
    bad = {
        "nodes": [
            {"id": "in", "type": "Input", "params": {"shape": [1, 28, 28]}},
            {"id": "fc", "type": "Linear", "params": {"out_features": 10}},  # no Flatten!
            {"id": "out", "type": "Output", "params": {}},
        ],
        "edges": [["in", "fc"], ["fc", "out"]],
    }
    # Pinned to "Direct", the connection cannot work: a clear error that points at it.
    try:
        mlc.build_model(GraphSpec.model_validate(_pinned(bad, "in", "fc")))
        raise AssertionError("expected a ShapeError for a Linear fed a 3-D feature map")
    except ShapeError as exc:
        assert "fc" in str(exc) and exc.edge == ("in", "fc") and exc.node_id == "fc" and exc.hint, exc
        print(f"[validate] caught clear ShapeError: {exc}")
    # Left on "auto" (the default since Stage 14), the connection flattens the image itself.
    _m, build = mlc.build_model(GraphSpec.model_validate(bad))
    edge = next(e for e in build.edges if (e.source, e.target) == ("in", "fc"))
    assert (edge.transform, edge.auto, edge.label, edge.out_shape) == ("flatten", True, "flatten", [784]), edge
    print("[validate] on auto the same connection flattens 1×28×28 -> 784 by itself")


def test_block_repeat():
    block = Block(lambda: [LinearNode("l", {"out_features": 16}), ReLUNode("r")], in_shape=(16,), repeat=3)
    assert len(block.layers) == 6             # 3 x (Linear + ReLU)
    y = block(torch.zeros(4, 16))
    assert tuple(y.shape) == (4, 16)
    print(f"[block] repeat=3 -> {len(block.layers)} modules, out_shape={block.out_shape}")


BRANCH_ADD = {
    "nodes": [
        {"id": "in", "type": "Input", "params": {"shape": [16]}},
        {"id": "fc1", "type": "Linear", "params": {"out_features": 32}},
        {"id": "pa", "type": "ReLU", "params": {}},
        {"id": "pb", "type": "Tanh", "params": {}},
        {"id": "sum", "type": "Add", "params": {}},
        {"id": "fc2", "type": "Linear", "params": {"out_features": 4}},
        {"id": "out", "type": "Output", "params": {}},
    ],
    "edges": [
        ["in", "fc1"],
        ["fc1", "pa"], ["fc1", "pb"],        # branch: fc1 fans out to two paths
        ["pa", "sum"], ["pb", "sum"],         # merge: Add combines the two paths
        ["sum", "fc2"], ["fc2", "out"],
    ],
    "train": {"epochs": 3, "lr": 0.01, "batch_size": 64, "samples": 512, "seed": 0},
}


def test_branch_add_builds_and_trains():
    spec = GraphSpec.model_validate(BRANCH_ADD)
    model, build = mlc.build_model(spec)
    out = {s.id: s.out_shape for s in build.layers}
    assert out["fc1"] == [32] and out["sum"] == [32] and out["fc2"] == [4], out
    in_shape = tuple(build.layers[0].out_shape)
    res = mlc.train_model(model, in_shape, spec.train)
    assert res.final_loss < res.loss_curve[0] and res.final_accuracy > 0.8
    print(f"[branch+Add] params={build.total_params} acc={res.final_accuracy:.3f} loss {res.loss_curve[0]:.3f}->{res.final_loss:.3f}")


def test_concat_merge():
    spec = GraphSpec.model_validate({
        "nodes": [
            {"id": "in", "type": "Input", "params": {"shape": [16]}},
            {"id": "l1", "type": "Linear", "params": {"out_features": 8}},
            {"id": "l2", "type": "Linear", "params": {"out_features": 8}},
            {"id": "cc", "type": "Concat", "params": {"dim": 0}},
            {"id": "fc", "type": "Linear", "params": {"out_features": 3}},
            {"id": "out", "type": "Output", "params": {}},
        ],
        "edges": [["in", "l1"], ["in", "l2"], ["l1", "cc"], ["l2", "cc"], ["cc", "fc"], ["fc", "out"]],
    })
    model, build = mlc.build_model(spec)
    out = {s.id: s.out_shape for s in build.layers}
    assert out["cc"] == [16], out            # concat of two (8,) along dim 0 -> (16,)
    y = model(torch.zeros(2, 16))
    assert tuple(y.shape) == (2, 3)
    print(f"[Concat] cc out_shape={out['cc']}, forward ok")


def test_merge_needs_two_inputs():
    spec = GraphSpec.model_validate({
        "nodes": [
            {"id": "in", "type": "Input", "params": {"shape": [8]}},
            {"id": "sum", "type": "Add", "params": {}},
            {"id": "out", "type": "Output", "params": {}},
        ],
        "edges": [["in", "sum"], ["sum", "out"]],
    })
    try:
        mlc.build_model(spec)
    except ShapeError as exc:
        assert "sum" in str(exc) and "only 1 is connected" in str(exc), exc
        assert exc.node_id == "sum" and "two branches" in exc.hint, (exc.node_id, exc.hint)
        print(f"[validate] Add with 1 input rejected: {exc}")
        return
    raise AssertionError("expected a ShapeError for a merge node with one input")


def test_layer_without_input_says_how_to_connect():
    spec = GraphSpec.model_validate({
        "nodes": [
            {"id": "in", "type": "Input", "params": {"shape": [8]}},
            {"id": "fc", "type": "Linear", "params": {"out_features": 3}},
            {"id": "lone", "type": "ReLU", "params": {}},
            {"id": "out", "type": "Output", "params": {}},
        ],
        "edges": [["in", "fc"], ["fc", "out"], ["lone", "out"]],
    })
    from mlconstructor.builder import plan_graph

    plan = plan_graph(spec, tolerant=True)
    lone = next(e for e in plan.errors if e.node_id == "lone")
    # a layer with nothing connected: say so and how to connect — not "use a merge node"
    assert "has no input" in str(lone) and "port" in lone.hint and "merge" not in str(lone), (str(lone), lone.hint)
    print(f"[validate] a layer with no input: {lone} → {lone.hint}")


def test_stage2_layers():
    spec = GraphSpec.model_validate({
        "nodes": [
            {"id": "in", "type": "Input", "params": {"shape": [1, 28, 28]}},
            {"id": "c", "type": "Conv2d", "params": {"out_channels": 8, "kernel_size": 3}},
            {"id": "bn", "type": "BatchNorm2d", "params": {}},
            {"id": "g", "type": "GELU", "params": {}},
            {"id": "mp", "type": "MaxPool2d", "params": {"kernel_size": 2, "stride": 2}},
            {"id": "gn", "type": "GroupNorm", "params": {"num_groups": 4}},
            {"id": "ap", "type": "AdaptiveAvgPool2d", "params": {"output_size": [4, 4]}},
            {"id": "fl", "type": "Flatten", "params": {}},
            {"id": "dp", "type": "Dropout", "params": {"p": 0.3}},
            {"id": "ln", "type": "LayerNorm", "params": {}},
            {"id": "fc", "type": "Linear", "params": {"out_features": 10}},
            {"id": "sm", "type": "Softmax", "params": {"dim": -1}},
            {"id": "out", "type": "Output", "params": {}},
        ],
        "edges": [
            ["in", "c"], ["c", "bn"], ["bn", "g"], ["g", "mp"], ["mp", "gn"],
            ["gn", "ap"], ["ap", "fl"], ["fl", "dp"], ["dp", "ln"], ["ln", "fc"],
            ["fc", "sm"], ["sm", "out"],
        ],
    })
    model, build = mlc.build_model(spec)
    out = {s.id: s.out_shape for s in build.layers}
    assert out["c"] == [8, 26, 26] and out["mp"] == [8, 13, 13] and out["ap"] == [8, 4, 4], out
    assert out["fl"] == [128] and out["fc"] == [10], out
    y = model(torch.zeros(2, 1, 28, 28))
    assert tuple(y.shape) == (2, 10)
    print(f"[stage2] {len(build.layers)} nodes, shapes ok, params={build.total_params:,}")


def test_conv_transpose_upsamples():
    spec = GraphSpec.model_validate({
        "nodes": [
            {"id": "in", "type": "Input", "params": {"shape": [4, 8, 8]}},
            {"id": "up", "type": "ConvTranspose2d", "params": {"out_channels": 2, "kernel_size": 2, "stride": 2}},
            {"id": "out", "type": "Output", "params": {}},
        ],
        "edges": [["in", "up"], ["up", "out"]],
    })
    _model, build = mlc.build_model(spec)
    out = {s.id: s.out_shape for s in build.layers}
    assert out["up"] == [2, 16, 16], out            # (8-1)*2 - 0 + 2 = 16
    print(f"[ConvTranspose2d] (4,8,8) -> {out['up']}")


# --------------------------------------------------------------------------- #
# Stage 3 — sequence models (Embedding, RNN, LSTM, GRU)
# Shapes are per-sample (L, F): the batched tensor is (B, L, F), batch_first.
# --------------------------------------------------------------------------- #
SEQ_LSTM = {
    "nodes": [
        {"id": "in", "type": "Input", "params": {"shape": [8, 4]}},       # (L=8, F=4)
        {"id": "lstm", "type": "LSTM", "params": {"hidden_size": 16}},     # last step -> (16,)
        {"id": "fc", "type": "Linear", "params": {"out_features": 3}},
        {"id": "out", "type": "Output", "params": {}},
    ],
    "edges": [["in", "lstm"], ["lstm", "fc"], ["fc", "out"]],
    "train": {"epochs": 4, "lr": 0.01, "batch_size": 64, "samples": 512, "seed": 0},
}


def test_lstm_sequence_trains():
    spec = GraphSpec.model_validate(SEQ_LSTM)
    model, build = mlc.build_model(spec)
    out = {s.id: s.out_shape for s in build.layers}
    assert out["lstm"] == [16] and out["fc"] == [3], out
    in_shape = tuple(build.layers[0].out_shape)
    res = mlc.train_model(model, in_shape, spec.train)
    assert res.final_loss < res.loss_curve[0] and res.final_accuracy > 0.8
    print(f"[LSTM] (8,4)->last(16)->3  acc={res.final_accuracy:.3f} loss {res.loss_curve[0]:.3f}->{res.final_loss:.3f}")


def test_embedding_lstm_classifier_trains():
    spec = GraphSpec.model_validate({
        "nodes": [
            {"id": "in", "type": "Input", "params": {"shape": [6]}},                              # (L=6,) token ids
            {"id": "emb", "type": "Embedding", "params": {"num_embeddings": 20, "embedding_dim": 8}},
            {"id": "lstm", "type": "LSTM", "params": {"hidden_size": 16}},
            {"id": "fc", "type": "Linear", "params": {"out_features": 4}},
            {"id": "out", "type": "Output", "params": {}},
        ],
        "edges": [["in", "emb"], ["emb", "lstm"], ["lstm", "fc"], ["fc", "out"]],
        "train": {"epochs": 6, "lr": 0.01, "batch_size": 64, "samples": 512, "seed": 0},
    })
    model, build = mlc.build_model(spec, seed=0)  # fixed starting weights: not hostage to the tests before it
    out = {s.id: s.out_shape for s in build.layers}
    assert out["emb"] == [6, 8] and out["lstm"] == [16] and out["fc"] == [4], out
    in_shape = tuple(build.layers[0].out_shape)
    res = mlc.train_model(model, in_shape, spec.train)
    assert res.final_loss < res.loss_curve[0] and res.final_accuracy > 0.8
    print(f"[Embedding+LSTM] (6,)->emb(6,8)->lstm(16)->4  acc={res.final_accuracy:.3f} loss {res.loss_curve[0]:.3f}->{res.final_loss:.3f}")


def test_gru_return_sequence_then_flatten():
    spec = GraphSpec.model_validate({
        "nodes": [
            {"id": "in", "type": "Input", "params": {"shape": [5, 3]}},
            {"id": "gru", "type": "GRU", "params": {"hidden_size": 7, "return_sequence": True}},   # -> (5,7)
            {"id": "flat", "type": "Flatten", "params": {}},                                        # -> (35,)
            {"id": "fc", "type": "Linear", "params": {"out_features": 2}},
            {"id": "out", "type": "Output", "params": {}},
        ],
        "edges": [["in", "gru"], ["gru", "flat"], ["flat", "fc"], ["fc", "out"]],
    })
    model, build = mlc.build_model(spec)
    out = {s.id: s.out_shape for s in build.layers}
    assert out["gru"] == [5, 7] and out["flat"] == [35] and out["fc"] == [2], out
    y = model(torch.zeros(2, 5, 3))
    assert tuple(y.shape) == (2, 2)
    print("[GRU seq] (5,3)->gru(5,7)->flat(35)->2, forward ok")


def test_rnn_relu_and_bad_nonlinearity():
    ok = GraphSpec.model_validate({
        "nodes": [
            {"id": "in", "type": "Input", "params": {"shape": [4, 3]}},
            {"id": "rnn", "type": "RNN", "params": {"hidden_size": 5, "nonlinearity": "relu"}},
            {"id": "fc", "type": "Linear", "params": {"out_features": 2}},
            {"id": "out", "type": "Output", "params": {}},
        ],
        "edges": [["in", "rnn"], ["rnn", "fc"], ["fc", "out"]],
    })
    model, build = mlc.build_model(ok)
    assert {s.id: s.out_shape for s in build.layers}["rnn"] == [5]
    assert tuple(model(torch.zeros(2, 4, 3)).shape) == (2, 2)

    bad = GraphSpec.model_validate({
        "nodes": [
            {"id": "in", "type": "Input", "params": {"shape": [4, 3]}},
            {"id": "rnn", "type": "RNN", "params": {"nonlinearity": "swish"}},
            {"id": "out", "type": "Output", "params": {}},
        ],
        "edges": [["in", "rnn"], ["rnn", "out"]],
    })
    try:
        mlc.build_model(bad)
    except ShapeError as exc:
        assert "rnn" in str(exc)
        print(f"[validate] bad RNN nonlinearity rejected: {exc}")
        return
    raise AssertionError("expected a ShapeError for an unknown RNN nonlinearity")


def test_embedding_needs_1d_sequence():
    spec = GraphSpec.model_validate({
        "nodes": [
            {"id": "in", "type": "Input", "params": {"shape": [3, 4]}},    # 2-D, not a (L,) index sequence
            {"id": "emb", "type": "Embedding", "params": {"num_embeddings": 10}},
            {"id": "out", "type": "Output", "params": {}},
        ],
        "edges": [["in", "emb"], ["emb", "out"]],
    })
    try:
        mlc.build_model(GraphSpec.model_validate(_pinned(spec.model_dump(), "in", "emb")))
        raise AssertionError("expected a ShapeError for an Embedding fed a 2-D shape")
    except ShapeError as exc:
        assert "emb" in str(exc) and exc.edge == ("in", "emb"), exc
        print(f"[validate] Embedding fed 2-D rejected: {exc}")
    _m, build = mlc.build_model(spec)  # auto: the 3×4 grid is read as 12 token ids
    assert build.edges[0].transform == "flatten" and build.edges[0].out_shape == [12], build.edges[0]


# --------------------------------------------------------------------------- #
# Stage 4 — attention & transformers (self-attention + encoder block + pos-enc)
# All shape-preserving over the (L, E) sequence convention; a Flatten + Linear
# turns the sequence into class logits.
# --------------------------------------------------------------------------- #
def test_multihead_attention_shape():
    spec = GraphSpec.model_validate({
        "nodes": [
            {"id": "in", "type": "Input", "params": {"shape": [6, 8]}},
            {"id": "att", "type": "MultiheadAttention", "params": {"num_heads": 2}},   # -> (6,8)
            {"id": "flat", "type": "Flatten", "params": {}},                            # -> (48,)
            {"id": "fc", "type": "Linear", "params": {"out_features": 3}},
            {"id": "out", "type": "Output", "params": {}},
        ],
        "edges": [["in", "att"], ["att", "flat"], ["flat", "fc"], ["fc", "out"]],
    })
    model, build = mlc.build_model(spec)
    out = {s.id: s.out_shape for s in build.layers}
    assert out["att"] == [6, 8] and out["flat"] == [48] and out["fc"] == [3], out
    y = model(torch.zeros(2, 6, 8))
    assert tuple(y.shape) == (2, 3)
    print("[MHA] (6,8) self-attn -> (6,8) -> flat(48) -> 3, forward ok")


def test_transformer_encoder_trains():
    spec = GraphSpec.model_validate({
        "nodes": [
            {"id": "in", "type": "Input", "params": {"shape": [5, 8]}},
            {"id": "pe", "type": "PositionalEncoding", "params": {}},
            {"id": "enc", "type": "TransformerEncoderLayer",
             "params": {"nhead": 2, "dim_feedforward": 16, "dropout": 0.0}},
            {"id": "flat", "type": "Flatten", "params": {}},
            {"id": "fc", "type": "Linear", "params": {"out_features": 3}},
            {"id": "out", "type": "Output", "params": {}},
        ],
        "edges": [["in", "pe"], ["pe", "enc"], ["enc", "flat"], ["flat", "fc"], ["fc", "out"]],
        "train": {"epochs": 8, "lr": 0.01, "batch_size": 64, "samples": 512, "seed": 0},
    })
    model, build = mlc.build_model(spec)
    out = {s.id: s.out_shape for s in build.layers}
    assert out["pe"] == [5, 8] and out["enc"] == [5, 8] and out["flat"] == [40], out
    in_shape = tuple(build.layers[0].out_shape)
    res = mlc.train_model(model, in_shape, spec.train)
    assert res.final_loss < res.loss_curve[0] and res.final_accuracy > 0.8
    print(f"[Transformer] (5,8)->PE->encoder->flat->3  acc={res.final_accuracy:.3f} loss {res.loss_curve[0]:.3f}->{res.final_loss:.3f}")


def test_embedding_transformer_classifier_builds():
    spec = GraphSpec.model_validate({
        "nodes": [
            {"id": "in", "type": "Input", "params": {"shape": [6]}},                                 # (L=6,) token ids
            {"id": "emb", "type": "Embedding", "params": {"num_embeddings": 20, "embedding_dim": 8}},
            {"id": "pe", "type": "PositionalEncoding", "params": {}},
            {"id": "enc", "type": "TransformerEncoderLayer",
             "params": {"nhead": 2, "dim_feedforward": 16, "dropout": 0.0}},
            {"id": "flat", "type": "Flatten", "params": {}},
            {"id": "fc", "type": "Linear", "params": {"out_features": 4}},
            {"id": "out", "type": "Output", "params": {}},
        ],
        "edges": [["in", "emb"], ["emb", "pe"], ["pe", "enc"], ["enc", "flat"], ["flat", "fc"], ["fc", "out"]],
    })
    model, build = mlc.build_model(spec)
    out = {s.id: s.out_shape for s in build.layers}
    assert out["emb"] == [6, 8] and out["enc"] == [6, 8] and out["fc"] == [4], out
    y = model(torch.zeros(2, 6))
    assert tuple(y.shape) == (2, 4)
    print("[Embedding+Transformer] (6,)->emb->PE->encoder->flat->4, forward ok")


def test_attention_head_divisibility():
    spec = GraphSpec.model_validate({
        "nodes": [
            {"id": "in", "type": "Input", "params": {"shape": [6, 8]}},
            {"id": "att", "type": "MultiheadAttention", "params": {"num_heads": 3}},   # 8 % 3 != 0
            {"id": "out", "type": "Output", "params": {}},
        ],
        "edges": [["in", "att"], ["att", "out"]],
    })
    try:
        mlc.build_model(spec)
    except ShapeError as exc:
        assert "att" in str(exc) and "num_heads" in str(exc)
        print(f"[validate] embed_dim indivisible by heads rejected: {exc}")
        return
    raise AssertionError("expected a ShapeError for embed_dim not divisible by num_heads")


# --------------------------------------------------------------------------- #
# Stage 5 — smart adapters: a mismatched connection is proposed a fix (Flatten),
# and applying the proposal makes the graph build.
# --------------------------------------------------------------------------- #
CONV_NO_FLATTEN = {
    "nodes": [
        {"id": "in", "type": "Input", "params": {"shape": [1, 28, 28]}},
        {"id": "conv", "type": "Conv2d", "params": {"out_channels": 4, "kernel_size": 3}},
        {"id": "fc", "type": "Linear", "params": {"out_features": 10}},    # fed a (4,26,26) map, no Flatten
        {"id": "out", "type": "Output", "params": {}},
    ],
    "edges": [["in", "conv"], ["conv", "fc"], ["fc", "out"]],
}


def test_suggest_flatten_for_conv_to_linear():
    # since Stage 14 an "auto" connection flattens by itself; a Direct one still needs the adapter node
    spec = GraphSpec.model_validate(_pinned(CONV_NO_FLATTEN, "conv", "fc"))
    props = suggest_for_graph(spec)
    assert len(props) == 1, props
    p = props[0]
    assert p.adapter_type == "Flatten" and p.source_id == "conv" and p.target_id == "fc"
    assert p.in_shape == [4, 26, 26] and p.out_shape == [4 * 26 * 26]
    print(f"[suggest] {p.reason}")


def test_apply_adapter_makes_graph_build():
    spec = GraphSpec.model_validate(_pinned(CONV_NO_FLATTEN, "conv", "fc"))
    try:
        mlc.build_model(spec)
        raise AssertionError("expected the un-flattened Conv->Linear graph to fail to build")
    except ShapeError:
        pass
    fixed = apply_adapter(spec, suggest_for_graph(spec)[0])
    _model, build = mlc.build_model(fixed)
    flats = [s for s in build.layers if s.type == "Flatten"]
    assert len(flats) == 1 and flats[0].out_shape == [4 * 26 * 26], build.order
    # the inserted Flatten sits on the conv->fc edge
    assert build.order.index("conv") < build.order.index(flats[0].id) < build.order.index("fc")
    assert fixed.edge_settings == [], fixed.edge_settings  # the replaced edge's Direct pin went with it
    print(f"[apply] inserted {flats[0].id} -> graph builds, params={build.total_params:,}")


def test_suggest_empty_for_valid_graph():
    assert suggest_for_graph(GraphSpec.model_validate(CNN_MLP)) == []
    print("[suggest] valid graph -> no proposals")


def test_suggest_flatten_for_sequence_to_linear():
    spec = GraphSpec.model_validate({
        "nodes": [
            {"id": "in", "type": "Input", "params": {"shape": [5, 4]}},
            {"id": "lstm", "type": "LSTM", "params": {"hidden_size": 6, "return_sequence": True}},  # (5,6)
            {"id": "fc", "type": "Linear", "params": {"out_features": 3}},
            {"id": "out", "type": "Output", "params": {}},
        ],
        "edges": [["in", "lstm"], ["lstm", "fc"], ["fc", "out"]],
    })
    assert suggest_for_graph(spec) == []  # auto (the default) adapts the sequence by itself
    spec = GraphSpec.model_validate(_pinned(spec.model_dump(), "lstm", "fc"))
    props = suggest_for_graph(spec)
    assert len(props) == 1 and props[0].adapter_type == "Flatten"
    assert props[0].in_shape == [5, 6] and props[0].out_shape == [30]
    print(f"[suggest] seq->Linear: {props[0].reason}")


# --------------------------------------------------------------------------- #
# Stage 6 — reusable blocks: a Repeat node stamps an inner linear chain N times
# (reusing the Block mother class), behaving like any single-input layer.
# --------------------------------------------------------------------------- #
REPEAT_MLP = {
    "nodes": [
        {"id": "in", "type": "Input", "params": {"shape": [16]}},
        {"id": "blk", "type": "Repeat", "params": {"repeat": 3, "layers": [
            {"type": "Linear", "params": {"out_features": 16}},
            {"type": "ReLU", "params": {}},
        ]}},
        {"id": "fc", "type": "Linear", "params": {"out_features": 4}},
        {"id": "out", "type": "Output", "params": {}},
    ],
    "edges": [["in", "blk"], ["blk", "fc"], ["fc", "out"]],
    "train": {"epochs": 4, "lr": 0.01, "batch_size": 64, "samples": 512, "seed": 0},
}


def test_repeat_block_builds_and_trains():
    spec = GraphSpec.model_validate(REPEAT_MLP)
    model, build = mlc.build_model(spec)
    out = {s.id: s.out_shape for s in build.layers}
    assert out["blk"] == [16] and out["fc"] == [4], out
    blk = next(s for s in build.layers if s.id == "blk")
    assert blk.num_params == 3 * (16 * 16 + 16), blk.num_params  # 3 stamps of Linear(16->16)+bias
    in_shape = tuple(build.layers[0].out_shape)
    res = mlc.train_model(model, in_shape, spec.train)
    assert res.final_loss < res.loss_curve[0] and res.final_accuracy > 0.8
    print(f"[Repeat] [Linear,ReLU]x3 block params={blk.num_params} acc={res.final_accuracy:.3f}")


def test_repeat_block_shape_changes_each_stamp():
    spec = GraphSpec.model_validate({
        "nodes": [
            {"id": "in", "type": "Input", "params": {"shape": [16]}},
            {"id": "blk", "type": "Repeat", "params": {"repeat": 2, "layers": [
                {"type": "Linear", "params": {"out_features": 8}},
                {"type": "ReLU", "params": {}},
            ]}},
            {"id": "out", "type": "Output", "params": {}},
        ],
        "edges": [["in", "blk"], ["blk", "out"]],
    })
    _model, build = mlc.build_model(spec)
    out = {s.id: s.out_shape for s in build.layers}
    assert out["blk"] == [8], out            # (16)->L8->(8) then (8)->L8->(8)
    blk = next(s for s in build.layers if s.id == "blk")
    assert blk.num_params == (16 * 8 + 8) + (8 * 8 + 8), blk.num_params
    print(f"[Repeat] shape-changing block (16->8)x2 params={blk.num_params}, out={out['blk']}")


def test_empty_block_rejected():
    spec = GraphSpec.model_validate({
        "nodes": [
            {"id": "in", "type": "Input", "params": {"shape": [8]}},
            {"id": "blk", "type": "Repeat", "params": {"repeat": 2, "layers": []}},
            {"id": "out", "type": "Output", "params": {}},
        ],
        "edges": [["in", "blk"], ["blk", "out"]],
    })
    try:
        mlc.build_model(spec)
    except ShapeError as exc:
        assert "blk" in str(exc) and "empty" in str(exc)
        print(f"[validate] empty block rejected: {exc}")
        return
    raise AssertionError("expected an empty block to be rejected")


def test_block_rejects_inner_io_node():
    spec = GraphSpec.model_validate({
        "nodes": [
            {"id": "in", "type": "Input", "params": {"shape": [8]}},
            {"id": "blk", "type": "Repeat", "params": {"repeat": 1, "layers": [
                {"type": "Output", "params": {}},
            ]}},
            {"id": "out", "type": "Output", "params": {}},
        ],
        "edges": [["in", "blk"], ["blk", "out"]],
    })
    try:
        mlc.build_model(spec)
    except ShapeError as exc:
        assert "blk" in str(exc)
        print(f"[validate] inner Output rejected: {exc}")
        return
    raise AssertionError("expected an inner Output to be rejected")


# --------------------------------------------------------------------------- #
# Stage 7 — architecture library: ready public architectures (MLP, CNN, ResNet,
# GPT) drop onto the canvas as full, EDITABLE graphs — ordinary nodes, real
# Add skip-merges, a Repeat-powered transformer stack — and each one builds and
# trains end to end.
# --------------------------------------------------------------------------- #
ARCH_IDS = ("mlp", "cnn", "resnet", "gpt")


def test_architecture_catalog():
    lib = list_architectures()
    ids = {a.id for a in lib}
    assert set(ARCH_IDS) <= ids, ids
    for a in lib:
        assert a.name and a.description and a.node_count > 0 and a.input_shape
    print(f"[arch] library: {[(a.id, a.node_count) for a in lib]}")


def test_architecture_nodes_are_editable_layers():
    # Stage 7's promise: a ready architecture is NOT a black box — every node is
    # an ordinary registered layer (and so are the inner layers of a Repeat block),
    # so the user can select and deeply edit each one.
    for aid in ARCH_IDS:
        spec = get_architecture(aid)
        for n in spec.nodes:
            assert n.type in mlc.LAYER_REGISTRY, (aid, n.id, n.type)
            if n.type == "Repeat":
                for inner in n.params.get("layers", []):
                    assert inner["type"] in mlc.LAYER_REGISTRY, (aid, inner)
    print("[arch] every node is an editable registered layer")


def test_architectures_build_with_expected_shapes():
    _m, b = mlc.build_model(get_architecture("mlp"))
    assert {s.id: s.out_shape for s in b.layers}["fc3"] == [10]

    _m, b = mlc.build_model(get_architecture("cnn"))
    out = {s.id: s.out_shape for s in b.layers}
    assert out["flat"] == [32 * 7 * 7] and out["fc2"] == [10], out

    model, b = mlc.build_model(get_architecture("resnet"))
    out = {s.id: s.out_shape for s in b.layers}
    assert out["b1_add"] == [16, 28, 28] and out["b2_add"] == [32, 14, 14], out
    assert out["gap"] == [32, 1, 1] and out["flat"] == [32] and out["fc"] == [10], out
    assert tuple(model(torch.zeros(2, 1, 28, 28)).shape) == (2, 10)   # Add skip-merges run

    model, b = mlc.build_model(get_architecture("gpt"))
    out = {s.id: s.out_shape for s in b.layers}
    assert out["emb"] == [16, 64] and out["blocks"] == [16, 64], out
    assert out["flat"] == [16 * 64] and out["fc"] == [10], out
    assert tuple(model(torch.zeros(2, 16)).shape) == (2, 10)
    print("[arch] MLP/CNN/ResNet/GPT build with the expected shapes")


def test_each_architecture_trains():
    for aid in ARCH_IDS:
        spec = get_architecture(aid)
        model, build = mlc.build_model(spec)
        in_shape = tuple(build.layers[0].out_shape)
        res = mlc.train_model(model, in_shape, spec.train)
        assert res.steps > 0 and res.loss_curve
        assert res.final_loss < res.loss_curve[0], (aid, res.final_loss, res.loss_curve[0])
        assert res.final_accuracy > 0.5, (aid, res.final_accuracy)
        print(
            f"[arch:{aid}] params={build.total_params:,} acc={res.final_accuracy:.3f} "
            f"loss {res.loss_curve[0]:.3f}->{res.final_loss:.3f}"
        )


# --------------------------------------------------------------------------- #
# Stage 8 — datasets, data preview, the accuracy curve, and standalone PyTorch
# export. The headline proof: a graph built in the app exports to a .py that
# depends on nothing but torch and rebuilds to the same model (params + output).
# --------------------------------------------------------------------------- #
def test_dataset_catalog():
    ds = mlc.list_datasets()
    kinds = {d.id: d.kind for d in ds}
    assert {"blobs", "shells"} <= set(kinds), kinds
    assert kinds["blobs"] == "synthetic" and kinds["shells"] == "synthetic"
    for d in ds:
        assert d.name and d.description and d.kind
    print(f"[datasets] {[d.id for d in ds]}")


def test_datasets_generate_valid_tensors():
    cfg = GraphSpec.model_validate(CNN_MLP).train
    dev = torch.device("cpu")
    for name in ("blobs", "shells", "synthetic"):
        for in_shape in [(8,), (1, 12, 12)]:
            X, y = mlc.make_dataset(name, in_shape, 5, cfg, dev)
            assert tuple(X.shape) == (cfg.samples, *in_shape), (name, in_shape, X.shape)
            assert tuple(y.shape) == (cfg.samples,) and 0 <= int(y.min()) and int(y.max()) < 5
            X2, y2 = mlc.make_dataset(name, in_shape, 5, cfg, dev)
            assert torch.equal(X, X2) and torch.equal(y, y2), name  # deterministic per seed
    a = mlc.make_dataset("synthetic", (8,), 5, cfg, dev)
    b = mlc.make_dataset("blobs", (8,), 5, cfg, dev)
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])  # 'synthetic' aliases blobs
    print("[datasets] blobs/shells valid + deterministic; 'synthetic' == 'blobs'")


def test_trainer_reports_accuracy_curve():
    spec = GraphSpec.model_validate(CNN_MLP)
    model, build = mlc.build_model(spec)
    in_shape = tuple(build.layers[0].out_shape)
    res = mlc.train_model(model, in_shape, spec.train)
    assert len(res.acc_curve) == spec.train.epochs, (len(res.acc_curve), spec.train.epochs)
    assert all(0.0 <= a <= 1.0 for a in res.acc_curve)
    assert abs(res.acc_curve[-1] - res.final_accuracy) < 1e-6  # last epoch == final state
    print(f"[curve] acc per epoch: {[round(a, 3) for a in res.acc_curve]}")


def test_shells_dataset_trains():
    spec = GraphSpec.model_validate({
        "nodes": [
            {"id": "in", "type": "Input", "params": {"shape": [8]}},
            {"id": "fc1", "type": "Linear", "params": {"out_features": 32}},
            {"id": "a1", "type": "ReLU", "params": {}},
            {"id": "fc2", "type": "Linear", "params": {"out_features": 16}},
            {"id": "a2", "type": "ReLU", "params": {}},
            {"id": "fc3", "type": "Linear", "params": {"out_features": 4}},
            {"id": "out", "type": "Output", "params": {}},
        ],
        "edges": [["in", "fc1"], ["fc1", "a1"], ["a1", "fc2"], ["fc2", "a2"], ["a2", "fc3"], ["fc3", "out"]],
        "train": {"dataset": "shells", "epochs": 25, "lr": 0.01, "batch_size": 64, "samples": 512, "seed": 0},
    })
    model, build = mlc.build_model(spec)
    in_shape = tuple(build.layers[0].out_shape)
    res = mlc.train_model(model, in_shape, spec.train)
    assert res.final_loss < res.loss_curve[0]
    assert res.final_accuracy > 0.6, res.final_accuracy  # non-linear radial task, needs a hidden layer
    print(f"[shells] radial task acc={res.final_accuracy:.3f} loss {res.loss_curve[0]:.3f}->{res.final_loss:.3f}")


def test_data_preview_is_the_training_data():
    spec = GraphSpec.model_validate(CNN_MLP)
    prev = mlc.data_preview(spec, rows=5)
    assert prev.input_shape == [1, 28, 28] and prev.feature_count == 784
    assert prev.num_classes == 10 and prev.dataset == "blobs" and prev.num_samples == spec.train.samples
    assert len(prev.rows) == 5
    for r in prev.rows:
        assert 0 <= r.label < 10 and r.total == 784 and r.truncated and len(r.values) == 12
    # the preview rows are literally the first rows of the real training set
    X, y = mlc.make_dataset(spec.train.dataset, (1, 28, 28), 10, spec.train, torch.device("cpu"))
    assert prev.rows[0].label == int(y[0])
    for a, b in zip(prev.rows[0].values, X[0].reshape(-1)[:12].tolist()):
        assert abs(a - round(float(b), 3)) < 1e-6
    print(f"[preview] {prev.dataset_name}: {prev.input_shape} x{prev.num_classes}, rows == training data")


def _exec_exported(code: str) -> dict:
    ns: dict = {"__name__": "exported_model"}
    exec(compile(code, "<exported_model>", "exec"), ns)
    return ns


CONCAT_GRAPH = {
    "nodes": [
        {"id": "in", "type": "Input", "params": {"shape": [16]}},
        {"id": "l1", "type": "Linear", "params": {"out_features": 8}},
        {"id": "l2", "type": "Linear", "params": {"out_features": 8}},
        {"id": "cc", "type": "Concat", "params": {"dim": 0}},
        {"id": "fc", "type": "Linear", "params": {"out_features": 3}},
        {"id": "out", "type": "Output", "params": {}},
    ],
    "edges": [["in", "l1"], ["in", "l2"], ["l1", "cc"], ["l2", "cc"], ["cc", "fc"], ["fc", "out"]],
}

TRANSFORMER_GRAPH = {
    "nodes": [
        {"id": "in", "type": "Input", "params": {"shape": [5, 8]}},
        {"id": "pe", "type": "PositionalEncoding", "params": {}},
        {"id": "enc", "type": "TransformerEncoderLayer", "params": {"nhead": 2, "dim_feedforward": 16, "dropout": 0.0}},
        {"id": "flat", "type": "Flatten", "params": {}},
        {"id": "fc", "type": "Linear", "params": {"out_features": 3}},
        {"id": "out", "type": "Output", "params": {}},
    ],
    "edges": [["in", "pe"], ["pe", "enc"], ["enc", "flat"], ["flat", "fc"], ["fc", "out"]],
}

MHA_GRAPH = {
    "nodes": [
        {"id": "in", "type": "Input", "params": {"shape": [6, 8]}},
        {"id": "att", "type": "MultiheadAttention", "params": {"num_heads": 2}},
        {"id": "flat", "type": "Flatten", "params": {}},
        {"id": "fc", "type": "Linear", "params": {"out_features": 3}},
        {"id": "out", "type": "Output", "params": {}},
    ],
    "edges": [["in", "att"], ["att", "flat"], ["flat", "fc"], ["fc", "out"]],
}


def test_export_is_standalone_and_equivalent():
    graphs = {aid: get_architecture(aid) for aid in ARCH_IDS}
    graphs["branch_add"] = GraphSpec.model_validate(BRANCH_ADD)
    graphs["concat"] = GraphSpec.model_validate(CONCAT_GRAPH)
    graphs["lstm"] = GraphSpec.model_validate(SEQ_LSTM)
    graphs["transformer"] = GraphSpec.model_validate(TRANSFORMER_GRAPH)
    graphs["mha"] = GraphSpec.model_validate(MHA_GRAPH)
    for name, spec in graphs.items():
        model, build = mlc.build_model(spec)
        in_shape = tuple(build.layers[0].out_shape)
        ncls = int(model(torch.zeros(2, *in_shape)).shape[1])
        code = mlc.generate_pytorch(spec, include_training=False)
        assert "mlconstructor" not in code, name  # truly standalone
        gen = _exec_exported(code)["Model"]()
        gp = sum(p.numel() for p in gen.parameters())
        assert gp == build.total_params, (name, gp, build.total_params)  # same parameters
        y = gen(torch.zeros(2, *in_shape))
        assert tuple(y.shape) == (2, ncls), (name, tuple(y.shape))  # same output
        print(f"[export:{name}] standalone Model: params={gp:,} out={tuple(y.shape)}")


def test_export_file_trains_end_to_end():
    code = mlc.generate_pytorch(get_architecture("mlp"), include_training=True)
    assert "import mlconstructor" not in code and "def make_data" in code and "def main" in code
    _exec_exported(code)["main"]()  # runs the generated training loop on synthetic data, start to finish
    print("[export] generated MLP file trains end to end")


# --------------------------------------------------------------------------- #
# Stage 9 — bring your own data (the "custom" dataset) + state_dict / ONNX export.
# --------------------------------------------------------------------------- #
from mlconstructor.schema import TrainSpec  # noqa: E402

CUSTOM_MLP_NODES = [
    {"id": "in", "type": "Input", "params": {"shape": [4]}},
    {"id": "fc1", "type": "Linear", "params": {"out_features": 16}},
    {"id": "a1", "type": "ReLU", "params": {}},
    {"id": "fc2", "type": "Linear", "params": {"out_features": 3}},
    {"id": "out", "type": "Output", "params": {}},
]
CUSTOM_MLP_EDGES = [["in", "fc1"], ["fc1", "a1"], ["a1", "fc2"], ["fc2", "out"]]
# 12 linearly separable rows in 4-D, 3 classes (features..., label):
CUSTOM_ROWS = [
    [2.0, 0.0, 0.0, 0.0, 0], [2.0, 0.1, 0.0, 0.0, 0], [1.8, 0.0, 0.1, 0.0, 0], [2.1, 0.0, 0.0, 0.1, 0],
    [0.0, 2.0, 0.0, 0.0, 1], [0.1, 2.0, 0.0, 0.0, 1], [0.0, 1.8, 0.1, 0.0, 1], [0.0, 2.1, 0.0, 0.0, 1],
    [0.0, 0.0, 2.0, 0.0, 2], [0.0, 0.1, 2.0, 0.0, 2], [0.0, 0.0, 1.8, 0.1, 2], [0.0, 0.0, 2.1, 0.0, 2],
]


def _custom_graph(rows, **train):
    return GraphSpec.model_validate({
        "nodes": CUSTOM_MLP_NODES,
        "edges": CUSTOM_MLP_EDGES,
        "train": {"dataset": "custom", "custom_rows": rows, **train},
    })


def test_custom_dataset_in_catalog():
    assert "custom" in {d.id for d in mlc.list_datasets()}
    print("[custom] dataset in catalogue")


def test_custom_dataset_trains_on_your_rows():
    spec = _custom_graph(CUSTOM_ROWS, epochs=60, lr=0.05, batch_size=64, seed=0)
    model, build = mlc.build_model(spec)
    in_shape = tuple(build.layers[0].out_shape)
    res = mlc.train_model(model, in_shape, spec.train)
    assert res.steps == 60, res.steps  # 12 rows, one batch per epoch -> uses EXACTLY our data
    assert res.final_loss < res.loss_curve[0] and res.final_accuracy > 0.8
    print(f"[custom] trained on 12 pasted rows: acc={res.final_accuracy:.3f} loss {res.loss_curve[0]:.3f}->{res.final_loss:.3f}")


def test_custom_dataset_validation():
    dev = torch.device("cpu")
    # wrong row length (4 features expected + 1 label = 5)
    try:
        mlc.make_dataset("custom", (4,), 3, _custom_graph([[1.0, 2.0, 3.0, 0]]).train, dev)
        raise AssertionError("expected a length error")
    except ValueError as exc:
        assert "expected 4 feature" in str(exc), exc
    # label out of range for a 3-class network
    try:
        mlc.make_dataset("custom", (4,), 3, _custom_graph([[0.0, 0.0, 0.0, 0.0, 5]]).train, dev)
        raise AssertionError("expected an out-of-range error")
    except ValueError as exc:
        assert "out of range" in str(exc), exc
    # no rows at all
    try:
        mlc.make_dataset("custom", (4,), 3, _custom_graph([]).train, dev)
        raise AssertionError("expected a needs-rows error")
    except ValueError as exc:
        assert "needs rows" in str(exc), exc
    # non-finite value
    try:
        bad = TrainSpec(dataset="custom", custom_rows=[[0.0, 0.0, 0.0, float("nan"), 0]])
        mlc.make_dataset("custom", (4,), 3, bad, dev)
        raise AssertionError("expected a non-finite error")
    except ValueError as exc:
        assert "non-finite" in str(exc), exc
    print("[custom] bad rows rejected with clear messages")


def test_custom_data_preview_echoes_your_rows():
    spec = _custom_graph(CUSTOM_ROWS)
    prev = mlc.data_preview(spec, rows=4)
    assert prev.dataset == "custom" and prev.input_shape == [4] and prev.num_classes == 3
    assert len(prev.rows) == 4 and prev.rows[0].total == 4
    for a, b in zip(prev.rows[0].values, CUSTOM_ROWS[0][:4]):
        assert abs(a - b) < 1e-6
    assert prev.rows[0].label == CUSTOM_ROWS[0][4]
    print("[custom] preview echoes the pasted rows")


def test_export_custom_embeds_your_data():
    spec = _custom_graph(CUSTOM_ROWS, epochs=5, lr=0.05)
    code = mlc.generate_pytorch(spec, include_training=True)
    assert "CUSTOM_ROWS = " in code and "def make_data" in code and "mlconstructor" not in code
    model = _exec_exported(code)["main"]()  # trains on the embedded rows
    _m, build = mlc.build_model(spec)
    assert sum(p.numel() for p in model.parameters()) == build.total_params
    print("[export:custom] embeds your rows and trains end to end")


def test_export_saves_state_dict_and_onnx():
    import os
    import shutil
    import tempfile

    code = mlc.generate_pytorch(get_architecture("mlp"), include_training=True)
    assert "def export_model" in code and "torch.save" in code and "torch.onnx.export" in code
    ns = _exec_exported(code)
    d = tempfile.mkdtemp()
    cwd = os.getcwd()
    try:
        os.chdir(d)
        ns["export_model"](ns["main"]())
        assert os.path.exists("model.pt"), "state_dict should be saved"
        onnx_ok = os.path.exists("model.onnx")
    finally:
        os.chdir(cwd)
        shutil.rmtree(d, ignore_errors=True)
    print(f"[export] state_dict saved; onnx={'yes' if onnx_ok else 'skipped (best-effort)'}")


# --------------------------------------------------------------------------- #
# Stage 10 — built-in real datasets (MNIST / CIFAR-10). These offline checks cover
# the catalogue and the fixed-shape validation (which runs BEFORE any download).
# The actual download + train is verified separately (scratchpad/verify_real.py),
# so the always-run suite stays offline and fast.
# --------------------------------------------------------------------------- #
def test_real_datasets_in_catalog():
    by = {d.id: d for d in mlc.list_datasets()}
    assert "mnist" in by and "cifar10" in by, list(by)
    assert by["mnist"].kind == "real" and by["mnist"].input_shape == [1, 28, 28]
    assert by["cifar10"].kind == "real" and by["cifar10"].input_shape == [3, 32, 32]
    assert by["custom"].kind == "custom"
    assert by["blobs"].input_shape is None  # adaptive datasets advertise no fixed shape
    print(f"[real] catalogue: mnist{by['mnist'].input_shape} cifar10{by['cifar10'].input_shape}")


def test_real_dataset_shape_validation():
    dev = torch.device("cpu")
    cfg = TrainSpec(dataset="mnist", samples=16, seed=0)
    try:  # wrong input shape -> clear error, WITHOUT downloading (validated first)
        mlc.make_dataset("mnist", (4,), 10, cfg, dev)
        raise AssertionError("expected a shape error")
    except ValueError as exc:
        assert "Input of shape [1, 28, 28]" in str(exc), exc
    try:  # too few output classes -> clear error, also before any download
        mlc.make_dataset("mnist", (1, 28, 28), 3, cfg, dev)
        raise AssertionError("expected a class-count error")
    except ValueError as exc:
        assert "10 classes" in str(exc), exc
    print("[real] fixed-shape / class validation rejects mismatches (no download)")


# --------------------------------------------------------------------------- #
# Stage 11 — live training: streamed progress events + checkpoints (save/resume).
# --------------------------------------------------------------------------- #
def test_train_iter_streams_events():
    spec = GraphSpec.model_validate(BRANCH_ADD)
    model, build = mlc.build_model(spec)
    in_shape = tuple(build.layers[0].out_shape)
    events = list(mlc.train_iter(model, in_shape, spec.train))
    assert events[0]["type"] == "start" and events[0]["total_params"] > 0, events[0]
    steps = [e for e in events if e["type"] == "step"]
    epochs = [e for e in events if e["type"] == "epoch"]
    done = [e for e in events if e["type"] == "done"]
    assert len(done) == 1 and len(steps) == done[0]["result"].steps
    assert len(epochs) == spec.train.epochs  # 3 full epochs, no step cap
    assert steps[-1]["loss"] < steps[0]["loss"]  # the loss drops as events stream
    res = done[0]["result"]
    assert res.final_loss < res.loss_curve[0] and res.final_accuracy > 0.8
    print(f"[stream] {len(steps)} step + {len(epochs)} epoch events; acc={res.final_accuracy:.3f}")


CKPT_MLP = {
    "nodes": [
        {"id": "in", "type": "Input", "params": {"shape": [12]}},
        {"id": "fc1", "type": "Linear", "params": {"out_features": 24}},
        {"id": "a1", "type": "ReLU", "params": {}},
        {"id": "fc2", "type": "Linear", "params": {"out_features": 6}},
        {"id": "out", "type": "Output", "params": {}},
    ],
    "edges": [["in", "fc1"], ["fc1", "a1"], ["a1", "fc2"], ["fc2", "out"]],
    "train": {"dataset": "blobs", "epochs": 4, "lr": 0.05, "batch_size": 64, "samples": 256, "seed": 0},
}


def _train(graph, **train_over):
    spec = GraphSpec.model_validate({**graph, "train": {**graph["train"], **train_over}})
    model, build = mlc.build_model(spec)
    return mlc.train_model(model, tuple(build.layers[0].out_shape), spec.train)


def test_checkpoint_save_and_resume():
    import os as _os
    from mlconstructor.trainer import _CKPT_DIR

    fresh = _train(CKPT_MLP)                      # no checkpoint
    saved = _train(CKPT_MLP, checkpoint=True)     # save the best-accuracy weights
    assert saved.checkpoint is not None and saved.best_accuracy is not None
    path = _os.path.join(_CKPT_DIR, saved.checkpoint + ".pt")
    assert _os.path.exists(path), path
    try:
        resumed = _train(CKPT_MLP, resume=True)   # load those weights, keep training
        assert resumed.resumed is True
        # resuming from trained weights starts far below a fresh run's first loss
        assert resumed.loss_curve[0] < fresh.loss_curve[0], (resumed.loss_curve[0], fresh.loss_curve[0])
    finally:
        if _os.path.exists(path):
            _os.remove(path)
    print(f"[checkpoint] saved {saved.checkpoint}; resumed first-loss "
          f"{resumed.loss_curve[0]:.3f} << fresh {fresh.loss_curve[0]:.3f}")


# --------------------------------------------------------------------------- #
# Stage 12 — GPU as an explicit opt-in. The default never touches the (shared) GPU;
# "cuda" fails clearly when no CUDA device exists; "auto" falls back to the CPU. The
# real on-card run is verified separately, inside a coordinated GPU window.
# --------------------------------------------------------------------------- #
def test_device_default_cpu_and_cuda_optin():
    import torch as _torch

    res = _train(CKPT_MLP)
    assert res.device == "cpu", res.device  # default: never touches the GPU
    real = _torch.cuda.is_available
    try:
        _torch.cuda.is_available = lambda: False  # simulate a backend without CUDA
        try:
            _train(CKPT_MLP, device="cuda")
            raise AssertionError("expected a clear no-CUDA error")
        except ValueError as exc:
            assert "CUDA" in str(exc), exc
        assert _train(CKPT_MLP, device="auto").device == "cpu"  # auto falls back
    finally:
        _torch.cuda.is_available = real
    print("[device] default cpu; device=cuda errors clearly without CUDA; auto -> cpu")


def test_probe_runs_on_the_model_device():
    # Regression (found by the promotion session recording Stage 11 on a CUDA venv):
    # the class-count probe must run on the MODEL's device. Stage 11 built it on the
    # CPU, so a model moved to CUDA crashed with "Input type (torch.FloatTensor) and
    # weight type (torch.cuda.FloatTensor)". The meta device exercises it, GPU-free.
    from mlconstructor.trainer import _infer_num_classes

    model, build = mlc.build_model(get_architecture("cnn"))
    model = model.to("meta")
    assert _infer_num_classes(model, tuple(build.layers[0].out_shape)) == 10
    print("[probe] class-count probe follows the model's device (meta) — Stage 11 CUDA crash fixed")


# --------------------------------------------------------------------------- #
# Stage 13 — projects: a versioned file format with migrations and warnings, plus
# the optional server-side store (exercised in a temp folder, and over HTTP).
# --------------------------------------------------------------------------- #
def _project_from(graph: dict, name: str = "Test project") -> dict:
    """A current-format project dict for a graph, every node placed on the canvas."""
    from mlconstructor.schema import PROJECT_FORMAT_VERSION

    return {
        "format": "mlconstructor.project",
        "version": PROJECT_FORMAT_VERSION,
        "name": name,
        "description": "made by the test suite",
        "graph": {
            "nodes": [
                {**n, "position": {"x": 70.0 + 13.5 * i, "y": 24.0 + 112.25 * i}}
                for i, n in enumerate(graph["nodes"])
            ],
            "edges": [list(e) for e in graph["edges"]],
            "edge_settings": [dict(s) for s in graph.get("edge_settings", [])],
        },
        "train": dict(graph.get("train", {})),
        "editor": {"custom_text": "1, 2, 0\n# a comment", "view": {"pan_x": -12.5, "pan_y": 40.0, "zoom": 0.8}},
    }


def _graph_spec_of(project) -> GraphSpec:
    """The plain GraphSpec a saved project trains with (positions dropped)."""
    return GraphSpec.model_validate({
        "nodes": [n.model_dump(exclude={"position"}) for n in project.graph.nodes],
        "edges": project.graph.edges,
        "train": project.train.model_dump(),
        "edge_settings": [s.model_dump() for s in project.graph.edge_settings],
    })


def test_project_round_trip_is_exact():
    gpt = get_architecture("gpt").model_dump()  # nested params: a Repeat block's inner layers
    custom = _custom_graph(CUSTOM_ROWS, epochs=7).model_dump()  # pasted rows travel with the project
    for graph in (CNN_MLP, gpt, custom):
        raw = _project_from(graph)
        first = mlc.normalize_project(raw)
        assert first.ok and first.migrated_from is None and first.warnings == [], first.warnings
        saved = json.loads(first.project.model_dump_json())   # what "Save" writes
        again = mlc.normalize_project(saved)                  # what "Open" reads back
        assert again.project == first.project and again.warnings == []
        # ids, types, params (nested ones too), positions, edges, train setup and view survive exactly
        for got, want in zip(again.project.graph.nodes, raw["graph"]["nodes"], strict=True):
            assert (got.id, got.type, got.params) == (want["id"], want["type"], want["params"])
            assert (got.position.x, got.position.y) == (want["position"]["x"], want["position"]["y"])
        assert again.project.graph.edges == raw["graph"]["edges"]
        for key, value in raw["train"].items():
            if key == "dataset":  # the legacy default "synthetic" opens as its catalogue id
                value = {"synthetic": "blobs"}.get(value, value)
            if key == "custom_rows":  # Stage 27: your rows travel as the project's table (below)
                continue
            assert getattr(again.project.train, key) == value, key
        assert again.project.editor.model_dump() == raw["editor"]
        assert (again.project.name, again.project.description) == (raw["name"], raw["description"])
        # ... and the reopened project builds into exactly the same model
        _m, b_open = mlc.build_model(_graph_spec_of(again.project))
        _m, b_orig = mlc.build_model(GraphSpec.model_validate(graph))
        assert (b_open.total_params, b_open.order) == (b_orig.total_params, b_orig.order)
    assert again.project.train.custom_rows is None and again.project.train.dataset == "custom"
    assert again.project.data.rows == CUSTOM_ROWS and again.project.data.columns[-1].name == "label"  # Stage 27: a table
    print("[project] save -> open is exact for CNN / GPT (Repeat) / custom rows; reopened graphs build identically")


def test_project_opens_a_bare_graph_spec():
    # "Version 0" = a bare graph spec (the JSON of /architectures/{id} or /build):
    # it opens, is upgraded, and its nodes have no positions (the editor lays them out).
    bare = get_architecture("resnet").model_dump()
    res = mlc.normalize_project(bare)
    from mlconstructor.schema import PROJECT_FORMAT_VERSION

    assert res.migrated_from == 0 and res.project.version == PROJECT_FORMAT_VERSION
    assert res.project.name == "Imported graph"
    assert {w.code for w in res.warnings} == {"migrated", "missing_positions"}, res.warnings
    assert [n.id for n in res.project.graph.nodes] == [n["id"] for n in bare["nodes"]]
    assert all(n.position is None for n in res.project.graph.nodes)
    assert res.project.graph.edges == bare["edges"]
    assert bare["train"]["dataset"] == "synthetic" and res.project.train.dataset == "blobs"  # legacy alias
    assert res.project.train == TrainSpec.model_validate({**bare["train"], "dataset": "blobs"})
    _m, b = mlc.build_model(_graph_spec_of(res.project))
    print(f"[project] bare graph spec (format 0) opens: upgraded to {PROJECT_FORMAT_VERSION}, {len(bare['nodes'])} nodes to lay out, "
          f"{b.total_params:,} params")


def test_project_warnings_and_repairs():
    raw = _project_from(CNN_MLP)
    raw["graph"]["nodes"].append({"id": "mystery", "type": "QuantumLayer", "params": {}, "position": {"x": 1, "y": 2}})
    raw["graph"]["nodes"].append({"id": "loose", "type": "ReLU", "params": {}})  # no position
    raw["graph"]["edges"] += [["fc2", "ghost"], ["mystery", "loose"]]
    res = mlc.normalize_project(raw)
    codes = [w.code for w in res.warnings]
    assert sorted(codes) == ["dangling_edge", "missing_positions", "unknown_layer"], codes
    unknown = next(w for w in res.warnings if w.code == "unknown_layer")
    assert unknown.node_id == "mystery" and "QuantumLayer" in unknown.message
    assert ["fc2", "ghost"] not in res.project.graph.edges  # the broken edge is dropped...
    assert ["mystery", "loose"] in res.project.graph.edges  # ...a valid one to an unknown layer is kept
    assert len(res.project.graph.nodes) == len(CNN_MLP["nodes"]) + 2  # nothing the user made is lost
    print("[project] unknown layer kept + warned, dangling edge dropped + warned, missing position warned")


def test_project_rejects_bad_files():
    from mlconstructor import projects as P

    dup = _project_from(CNN_MLP)
    dup["graph"]["nodes"].append(dict(dup["graph"]["nodes"][0]))
    bad = {
        "not an object": [1, 2, 3],
        "not a project": {"hello": "world"},
        "newer format": {"format": "mlconstructor.project", "version": 99},
        "bad version": {"format": "mlconstructor.project", "version": "1"},
        "bad edge": {"format": "mlconstructor.project", "version": 1, "graph": {"edges": [["a"]]}},
        "bad train": {"format": "mlconstructor.project", "version": 1, "train": {"epochs": 0}},
        "duplicate ids": dup,
    }
    msgs = {}
    for case, raw in bad.items():
        try:
            mlc.normalize_project(raw)
            raise AssertionError(f"{case}: expected a clear error")
        except ValueError as exc:
            msgs[case] = str(exc)
    assert "newer version" in msgs["newer format"] and "update" in msgs["newer format"]
    assert "invalid format version" in msgs["bad version"]
    assert "graph.edges" in msgs["bad edge"] and "train.epochs" in msgs["bad train"]
    assert "duplicate node ids: in" in msgs["duplicate ids"]
    old = P.MAX_NODES
    P.MAX_NODES = 3
    try:
        try:
            mlc.normalize_project(_project_from(CNN_MLP))
            raise AssertionError("expected the node limit to trip")
        except ValueError as exc:
            assert "limit is 3" in str(exc), exc
    finally:
        P.MAX_NODES = old
    print(f"[project] {len(msgs) + 1} kinds of bad file rejected with clear messages")


def test_server_project_store():
    import tempfile

    from mlconstructor import projects as P

    loaded = mlc.normalize_project(_project_from(CNN_MLP, name="Моя сеть")).project
    with tempfile.TemporaryDirectory() as root:
        assert mlc.list_projects(root) == []
        first = mlc.create_project(loaded, root)
        second = mlc.create_project(loaded, root)  # the same title gets a fresh name, never overwrites
        assert (first.slug, second.slug) == ("moya-set", "moya-set-2"), (first.slug, second.slug)
        assert not [f for f in os.listdir(root) if f.endswith(".tmp")]  # atomic writes leave no temp files
        listing = mlc.list_projects(root)
        assert {s.slug for s in listing} == {"moya-set", "moya-set-2"}
        assert all(s.name == "Моя сеть" and s.node_count == len(CNN_MLP["nodes"]) for s in listing)
        back = mlc.load_project("moya-set", root)
        assert back.project.graph == loaded.graph and back.project.train == loaded.train
        assert back.project.created_at and back.project.updated_at
        again = mlc.save_project("moya-set", back.project, root)  # overwrite keeps the creation date
        assert mlc.load_project("moya-set", root).project.created_at == back.project.created_at
        assert again.updated_at >= back.project.updated_at
        mlc.delete_project("moya-set-2", root)
        assert [s.slug for s in mlc.list_projects(root)] == ["moya-set"]
        # path traversal and junk names are refused before any file is touched
        for evil in ["../evil", "..", "a/b", "a\\b", "", "Caps", "-x", "x.y", "x" * 65, "c:evil"]:
            for op in (mlc.load_project, mlc.delete_project):
                try:
                    op(evil, root)
                    raise AssertionError(f"{evil!r} accepted by {op.__name__}")
                except ValueError:
                    pass
            try:
                mlc.save_project(evil, loaded, root)
                raise AssertionError(f"{evil!r} accepted by save_project")
            except ValueError:
                pass
        try:
            mlc.load_project("missing", root)
            raise AssertionError("expected KeyError for a missing project")
        except KeyError:
            pass
        # limits: the file size and the number of stored projects
        old_bytes, old_count = P.MAX_PROJECT_BYTES, P.MAX_PROJECTS
        P.MAX_PROJECT_BYTES, P.MAX_PROJECTS = 8192, 2
        try:
            big = loaded.model_copy(update={"train": loaded.train.model_copy(update={"custom_rows": CUSTOM_ROWS * 40})})
            try:
                mlc.save_project("big", big, root)
                raise AssertionError("expected the size limit to trip")
            except ValueError as exc:
                assert "too large" in str(exc), exc
            mlc.create_project(loaded, root)  # 2 of 2
            try:
                mlc.create_project(loaded, root)
                raise AssertionError("expected the project-count limit to trip")
            except ValueError as exc:
                assert "limit 2" in str(exc), exc
        finally:
            P.MAX_PROJECT_BYTES, P.MAX_PROJECTS = old_bytes, old_count
        # a damaged file never breaks the listing
        with open(os.path.join(root, "broken.mlc.json"), "w", encoding="utf-8") as f:
            f.write("{not json")
        assert sorted(s.slug for s in mlc.list_projects(root)) == ["moya-set", "moya-set-2"]
    assert mlc.slugify("Моя сеть!") == "moya-set" and mlc.slugify("***") == "project"
    print("[project] server store: create/list/load/overwrite/delete, unique names, traversal refused, limits hold")


def _asgi(method: str, path: str, body: bytes = b"", content_length: bool = True,
          extra_headers: list[tuple[bytes, bytes]] | None = None) -> tuple[int, object]:
    """Call the FastAPI app in-process over raw ASGI (no network, no httpx)."""
    import asyncio

    from app import app as asgi_app

    headers = [(b"content-type", b"application/json")] + list(extra_headers or [])
    if content_length:
        headers.append((b"content-length", str(len(body)).encode()))
    scope = {
        "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": method,
        "scheme": "http", "path": path, "raw_path": path.encode(), "root_path": "", "query_string": b"",
        "headers": headers, "client": ("127.0.0.1", 50000), "server": ("127.0.0.1", 8050),
    }
    pending = [body[i:i + 65536] for i in range(0, len(body), 65536)] or [b""]
    out = {"status": 0, "body": b""}

    async def receive():
        if pending:
            chunk = pending.pop(0)
            return {"type": "http.request", "body": chunk, "more_body": bool(pending)}
        return {"type": "http.disconnect"}

    async def send(message):
        if message["type"] == "http.response.start":
            out["status"] = message["status"]
        elif message["type"] == "http.response.body":
            out["body"] += message.get("body", b"")

    asyncio.run(asgi_app(scope, receive, send))
    return out["status"], (json.loads(out["body"]) if out["body"] else None)


def test_project_http_endpoints():
    import tempfile

    from mlconstructor import projects as P

    raw = json.dumps(_project_from(CNN_MLP, name="Через HTTP")).encode()
    old_dir = P._PROJECTS_DIR
    with tempfile.TemporaryDirectory() as root:
        P._PROJECTS_DIR = root  # keep the real store untouched
        try:
            st, health = _asgi("GET", "/health")
            assert st == 200 and health["server_projects"] is True, health
            st, res = _asgi("POST", "/projects/normalize", raw)
            assert st == 200 and res["migrated_from"] is None and res["warnings"] == [], res
            st, res = _asgi("POST", "/projects/normalize", json.dumps(get_architecture("mlp").model_dump()).encode())
            assert st == 200 and res["migrated_from"] == 0, res
            st, res = _asgi("POST", "/projects/normalize", b"{oops")
            assert st == 422 and "JSON" in res["detail"], res
            st, res = _asgi("POST", "/projects/normalize", b'{"format": "mlconstructor.project", "version": 7}')
            assert st == 422 and "newer version" in res["detail"], res
            huge = b" " * (P.MAX_PROJECT_BYTES + 1)
            st, _ = _asgi("POST", "/projects/normalize", huge)  # refused from the declared size
            assert st == 413, st
            st, _ = _asgi("POST", "/projects/normalize", huge, content_length=False)  # and while streaming
            assert st == 413, st
            st, saved = _asgi("POST", "/projects", raw)
            assert st == 200 and saved["slug"] == "cherez-http", saved
            st, listing = _asgi("GET", "/projects")
            assert st == 200 and [p["slug"] for p in listing] == ["cherez-http"], listing
            st, opened = _asgi("GET", "/projects/cherez-http")
            assert st == 200 and opened["project"]["graph"] == json.loads(raw)["graph"], opened
            st, saved = _asgi("PUT", "/projects/cherez-http", raw)
            assert st == 200 and saved["slug"] == "cherez-http", saved
            st, res = _asgi("GET", "/projects/..%2Fevil")
            assert st in (404, 422), (st, res)
            st, res = _asgi("PUT", "/projects/Bad.Name", raw)
            assert st == 422 and "invalid project name" in res["detail"], res
            st, res = _asgi("GET", "/projects/missing")
            assert st == 404, (st, res)
            st, res = _asgi("DELETE", "/projects/cherez-http")
            assert st == 200 and res["ok"] is True, res
            st, listing = _asgi("GET", "/projects")
            assert listing == [], listing
            os.environ["MLC_SERVER_PROJECTS"] = "0"  # the store can be switched off...
            try:
                assert _asgi("GET", "/projects")[0] == 404
                assert _asgi("POST", "/projects", raw)[0] == 404
                assert _asgi("POST", "/projects/normalize", raw)[0] == 200  # ...opening files still works
                assert _asgi("GET", "/health")[1]["server_projects"] is False
            finally:
                del os.environ["MLC_SERVER_PROJECTS"]
        finally:
            P._PROJECTS_DIR = old_dir
    print("[project] HTTP: normalize (any version, 413 / 422), server CRUD, bad names refused, store switch")


# --------------------------------------------------------------------------- #
# Stage 14 — smart connections: every edge adapts shapes ("auto"), or uses the
# transform the user picked, with its parameters; a connection can be inspected.
# --------------------------------------------------------------------------- #
#: The graph from the user's screenshot (25.11): an MLP with a Conv2d and an LSTM
#: wired onto a dense layer. Before Stage 14 it failed with "conv2d_12 expects a
#: 3-D input (C,H,W), got shape (128,)".
SCREENSHOT_GRAPH = {
    "nodes": [
        {"id": "in", "type": "Input", "params": {"shape": [64]}},
        {"id": "fc1", "type": "Linear", "params": {"out_features": 128}},
        {"id": "act1", "type": "ReLU", "params": {}},
        {"id": "drop", "type": "Dropout", "params": {"p": 0.1}},
        {"id": "fc2", "type": "Linear", "params": {"out_features": 64}},
        {"id": "conv2d_12", "type": "Conv2d", "params": {"out_channels": 16, "kernel_size": 3}},
        {"id": "lstm_13", "type": "LSTM", "params": {"hidden_size": 64}},
        {"id": "concat_10", "type": "Concat", "params": {}},
        {"id": "relu_11", "type": "ReLU", "params": {}},
        {"id": "fc3", "type": "Linear", "params": {"out_features": 10}},
        {"id": "out", "type": "Output", "params": {}},
    ],
    "edges": [
        ["in", "fc1"], ["fc1", "act1"], ["act1", "drop"], ["drop", "fc2"], ["drop", "conv2d_12"],
        ["conv2d_12", "lstm_13"], ["fc2", "concat_10"], ["lstm_13", "concat_10"], ["concat_10", "relu_11"],
        ["relu_11", "fc3"], ["fc3", "out"],
    ],
    "train": {"epochs": 3, "lr": 0.01, "batch_size": 64, "samples": 256, "seed": 0},
}


def test_screenshot_graph_builds_and_trains():
    spec = GraphSpec.model_validate(SCREENSHOT_GRAPH)
    model, build = mlc.build_model(spec)
    adapted = {(e.source, e.target): e for e in build.edges if e.transform != "none"}
    assert set(adapted) == {("drop", "conv2d_12"), ("conv2d_12", "lstm_13")}, adapted
    to_img = adapted[("drop", "conv2d_12")]
    assert (to_img.transform, to_img.out_shape, to_img.label, to_img.auto) == ("to_image", [2, 8, 8], "→ 2×8×8", True)
    rows = adapted[("conv2d_12", "lstm_13")]
    assert (rows.transform, rows.params, rows.out_shape) == ("image_to_sequence", {"mode": "rows"}, [6, 96])
    res = mlc.train_model(model, tuple(build.layers[0].out_shape), spec.train)
    assert res.final_accuracy > 0.9 and res.final_loss < res.loss_curve[0], res
    print(f"[connections] screenshot graph builds by itself (→2×8×8, rows) and trains: acc={res.final_accuracy:.3f}")


def _auto_edge(in_shape, target: dict, then: list[dict] | None = None):
    """What "auto" puts on Input(in_shape) -> target (followed by ``then`` and an Output)."""
    from mlconstructor.builder import plan_graph

    nodes = [{"id": "in", "type": "Input", "params": {"shape": list(in_shape)}}, {"id": "t", **target}]
    edges = [["in", "t"]]
    prev = "t"
    for i, extra in enumerate(then or []):
        nodes.append({"id": f"x{i}", **extra})
        edges.append([prev, f"x{i}"])
        prev = f"x{i}"
    nodes.append({"id": "out", "type": "Output", "params": {}})
    edges.append([prev, "out"])
    plan = plan_graph(GraphSpec.model_validate({"nodes": nodes, "edges": edges}))
    r = plan.edges[("in", "t")]
    return r.transform.kind, r.transform.resolved_params(r.in_shape), list(r.out_shape)


def test_connection_auto_choices():
    linear = {"type": "Linear", "params": {"out_features": 4}}
    conv = {"type": "Conv2d", "params": {"out_channels": 4, "kernel_size": 3}}
    lstm = {"type": "LSTM", "params": {"hidden_size": 8}}
    cases = [
        ((1, 28, 28), linear, None, ("flatten", {}, [784])),
        ((16, 6, 6), lstm, None, ("image_to_sequence", {"mode": "rows"}, [6, 96])),
        ((128,), conv, None, ("to_image", {"channels": 2, "height": 8, "width": 8}, [2, 8, 8])),
        ((784,), conv, None, ("to_image", {"channels": 1, "height": 28, "width": 28}, [1, 28, 28])),
        ((10,), conv, None, ("project", {"shape": [1, 8, 8]}, [1, 8, 8])),  # no fitting picture -> learn one
        ((5, 6), linear, None, ("flatten", {}, [30])),
        ((64,), lstm, None, ("to_sequence", {"length": 1}, [1, 64])),
        ((5, 6), conv, None, ("to_image", {"channels": 1, "height": 5, "width": 6}, [1, 5, 6])),
        ((7, 3, 3), linear, [{"type": "ReLU", "params": {}}], ("flatten", {}, [63])),
        ((32,), linear, None, ("none", {}, [32])),  # shapes already fit: nothing at all
    ]
    for in_shape, target, then, expected in cases:
        got = _auto_edge(in_shape, target, then)
        assert got == expected, (in_shape, target["type"], got, expected)
    # a sequence into the Output is flattened too (Output takes one score per class)
    _m, b = mlc.build_model(GraphSpec.model_validate({
        "nodes": [{"id": "in", "type": "Input", "params": {"shape": [5, 6]}},
                  {"id": "rnn", "type": "GRU", "params": {"hidden_size": 3, "return_sequence": True}},
                  {"id": "out", "type": "Output", "params": {}}],
        "edges": [["in", "rnn"], ["rnn", "out"]],
    }))
    assert (b.edges[-1].transform, b.edges[-1].out_shape) == ("flatten", [15]), b.edges[-1]
    print(f"[connections] auto picks the simplest fitting transform in {len(cases) + 1} situations")


def test_every_transform_matches_its_module():
    from mlconstructor.connections import make_transform

    cases = [
        ("none", {}, (5,)), ("flatten", {}, (3, 4, 4)), ("flatten", {}, (6, 2)),
        ("global_pool", {"mode": "avg"}, (3, 5, 5)), ("global_pool", {"mode": "max"}, (3, 5, 5)),
        ("seq_pool", {"mode": "last"}, (4, 6)), ("seq_pool", {"mode": "first"}, (4, 6)),
        ("seq_pool", {"mode": "mean"}, (4, 6)), ("seq_pool", {"mode": "max"}, (4, 6)),
        ("to_image", {"channels": 2, "height": 4, "width": 4}, (32,)),
        ("to_image", {"channels": 1, "height": 4, "width": 6}, (4, 6)),
        ("to_sequence", {"length": 1}, (12,)), ("to_sequence", {"length": 4}, (12,)),
        ("image_to_sequence", {"mode": "rows"}, (3, 4, 5)), ("image_to_sequence", {"mode": "columns"}, (3, 4, 5)),
        ("image_to_sequence", {"mode": "pixels"}, (3, 4, 5)),
        ("image_to_sequence", {"mode": "patches", "patch": 2}, (3, 4, 6)),
        ("reshape", {"shape": [2, 3]}, (6,)), ("reshape", {"shape": [6]}, (2, 3)),
        ("project", {"shape": [7]}, (5,)), ("project", {"shape": [4, 9]}, (4, 6)),
        ("project", {"shape": [8, 5, 5]}, (3, 5, 5)), ("project", {"shape": [8, 2, 2]}, (3, 5, 5)),
        ("project", {"shape": [1, 8, 8]}, (10,)),
    ]
    x_seq = torch.arange(2 * 3 * 4 * 5, dtype=torch.float).reshape(2, 3, 4, 5)
    for kind, params, in_shape in cases:
        t = make_transform(kind, params)
        out = t.out_shape(in_shape)
        mod = t.build(in_shape)
        y = torch.randn(2, *in_shape) if mod is not None else None
        if mod is not None:
            assert tuple(mod(y).shape[1:]) == tuple(out), (kind, params, in_shape, tuple(mod(y).shape), out)
    # the rows / pixels readings put the right values in the right steps
    from mlconstructor.connections import ImageToSeq

    rows = ImageToSeq("rows")(x_seq)
    assert torch.equal(rows[0, 1], x_seq[0, :, 1, :].reshape(-1))  # step 1 = row 1 of every channel
    pixels = ImageToSeq("pixels")(x_seq)
    assert torch.equal(pixels[0, 7], x_seq[0, :, 1, 2])  # step 7 = the pixel (1, 2), all channels
    print(f"[connections] {len(cases)} transform settings: declared shape == module output, values in place")


def test_connection_choice_and_clear_errors():
    seq_graph = {
        "nodes": [
            {"id": "in", "type": "Input", "params": {"shape": [5, 4]}},
            {"id": "lstm", "type": "LSTM", "params": {"hidden_size": 6, "return_sequence": True}},
            {"id": "fc", "type": "Linear", "params": {"out_features": 3}},
            {"id": "out", "type": "Output", "params": {}},
        ],
        "edges": [["in", "lstm"], ["lstm", "fc"], ["fc", "out"]],
    }
    # the user's choice is used (mean over time instead of auto's flatten)
    _m, b = mlc.build_model(GraphSpec.model_validate(_pinned(seq_graph, "lstm", "fc", "seq_pool", mode="mean")))
    e = next(x for x in b.edges if x.target == "fc")
    assert (e.transform, e.auto, e.params, e.out_shape, e.label) == ("seq_pool", False, {"mode": "mean"}, [6], "mean")
    # a choice that cannot take the data, or whose result the layer refuses: clear, pointed errors
    bad_cases = [
        (_pinned(seq_graph, "lstm", "fc", "global_pool"), "cannot take"),  # pooling an image, but this is a sequence
        (_pinned(seq_graph, "lstm", "fc", "to_sequence", length=1), "cannot take"),
        (_pinned(seq_graph, "lstm", "fc", "image_to_sequence"), "cannot take"),
        (_pinned(seq_graph, "lstm", "fc", "reshape", shape=[5, 6]), "cannot take that"),  # still 2-D for a Linear
        (_pinned(seq_graph, "lstm", "fc", "to_image", channels=1, height=3, width=3), "multiply to 30"),
    ]
    for graph, phrase in bad_cases:
        try:
            mlc.build_model(GraphSpec.model_validate(graph))
            raise AssertionError(f"expected an error for {graph['edge_settings']}")
        except ShapeError as exc:
            assert phrase in str(exc) and exc.edge == ("lstm", "fc") and exc.hint, (phrase, str(exc))
    try:
        mlc.build_model(GraphSpec.model_validate(_pinned(seq_graph, "lstm", "fc", "teleport")))
        raise AssertionError("expected an unknown-transform error")
    except ValueError as exc:
        assert "unknown connection transform" in str(exc), exc
    print("[connections] the picked transform is used; bad picks fail clearly, pointing at the connection")


def test_merge_inputs_are_matched_automatically():
    head = [{"id": "fc", "type": "Linear", "params": {"out_features": 3}}, {"id": "out", "type": "Output", "params": {}}]
    tail = [["m", "fc"], ["fc", "out"]]
    # Add: two vectors of different length -> a learnable projection on the second input
    add_vec = GraphSpec.model_validate({
        "nodes": [{"id": "in", "type": "Input", "params": {"shape": [16]}},
                  {"id": "a", "type": "Linear", "params": {"out_features": 24}},
                  {"id": "b", "type": "Linear", "params": {"out_features": 16}},
                  {"id": "m", "type": "Add", "params": {}}] + head,
        "edges": [["in", "a"], ["in", "b"], ["a", "m"], ["b", "m"]] + tail,
    })
    _m, b = mlc.build_model(add_vec)
    e = next(x for x in b.edges if (x.source, x.target) == ("b", "m"))
    assert (e.transform, e.out_shape, e.num_params) == ("project", [24], 16 * 24 + 24), e
    # Add: an image and a vector holding the same number of values -> a free reshape
    add_img = GraphSpec.model_validate({
        "nodes": [{"id": "in", "type": "Input", "params": {"shape": [2, 4, 4]}},
                  {"id": "c", "type": "Conv2d", "params": {"out_channels": 2, "kernel_size": 3, "padding": 1}},
                  {"id": "f", "type": "Flatten", "params": {}},
                  {"id": "m", "type": "Add", "params": {}}] + head,
        "edges": [["in", "c"], ["in", "f"], ["c", "m"], ["f", "m"]] + tail,
    })
    _m, b = mlc.build_model(add_img)
    e = next(x for x in b.edges if (x.source, x.target) == ("f", "m"))
    assert (e.transform, e.out_shape, e.num_params) == ("reshape", [2, 4, 4], 0), e
    # Concat: an image and a vector -> the image is flattened, the vector stays
    concat = GraphSpec.model_validate({
        "nodes": [{"id": "in", "type": "Input", "params": {"shape": [1, 8, 8]}},
                  {"id": "c", "type": "Conv2d", "params": {"out_channels": 2, "kernel_size": 3, "padding": 1}},
                  {"id": "f", "type": "Flatten", "params": {}},
                  {"id": "l", "type": "Linear", "params": {"out_features": 5}},
                  {"id": "m", "type": "Concat", "params": {}}] + head,
        "edges": [["in", "c"], ["in", "f"], ["f", "l"], ["c", "m"], ["l", "m"]] + tail,
    })
    model, b = mlc.build_model(concat)
    by = {(x.source, x.target): x for x in b.edges}
    assert (by[("c", "m")].transform, by[("c", "m")].out_shape) == ("flatten", [128]), by[("c", "m")]
    assert by[("l", "m")].transform == "none"
    assert next(s for s in b.layers if s.id == "m").out_shape == [133]
    assert tuple(model(torch.zeros(2, 1, 8, 8)).shape) == (2, 3)
    # ResNet's own skip connections still need nothing (shapes already match)
    _m, b = mlc.build_model(get_architecture("resnet"))
    assert all(x.transform == "none" for x in b.edges), [x for x in b.edges if x.transform != "none"]
    print("[connections] Add inputs projected / reshaped, Concat inputs flattened; ResNet untouched")


def test_architectures_unchanged_by_connections():
    expected_params = {}
    for aid in ARCH_IDS:
        _m, b = mlc.build_model(get_architecture(aid))
        assert all(e.transform == "none" for e in b.edges), (aid, [e for e in b.edges if e.transform != "none"])
        expected_params[aid] = b.total_params
    print(f"[connections] every library architecture builds with plain connections: {expected_params}")


def test_export_reproduces_connections_exactly():
    graphs = {
        "screenshot": GraphSpec.model_validate(SCREENSHOT_GRAPH),
        "merge": GraphSpec.model_validate(_pinned({
            "nodes": [
                {"id": "in", "type": "Input", "params": {"shape": [64]}},
                {"id": "fc1", "type": "Linear", "params": {"out_features": 128}},
                {"id": "conv", "type": "Conv2d", "params": {"out_channels": 8, "kernel_size": 3}},
                {"id": "lstm", "type": "LSTM", "params": {"hidden_size": 16, "return_sequence": True}},
                {"id": "fc2", "type": "Linear", "params": {"out_features": 24}},
                {"id": "add", "type": "Add", "params": {}},
                {"id": "out", "type": "Output", "params": {}},
            ],
            "edges": [["in", "fc1"], ["fc1", "conv"], ["conv", "lstm"], ["lstm", "add"], ["fc1", "fc2"],
                      ["fc2", "add"], ["add", "out"]],
        }, "lstm", "add", "seq_pool", mode="mean")),
        "patches": GraphSpec.model_validate(_pinned({
            "nodes": [
                {"id": "in", "type": "Input", "params": {"shape": [1, 28, 28]}},
                {"id": "att", "type": "MultiheadAttention", "params": {"num_heads": 2}},
                {"id": "out", "type": "Output", "params": {}},
            ],
            "edges": [["in", "att"], ["att", "out"]],
        }, "in", "att", "image_to_sequence", mode="patches", patch=4)),
    }
    for name, spec in graphs.items():
        model, build = mlc.build_model(spec)
        code = mlc.generate_pytorch(spec, include_training=False)
        assert "mlconstructor" not in code, name
        gen = _exec_exported(code)["Model"]()
        with torch.no_grad():
            for p_gen, p_app in zip(gen.parameters(), model.parameters(), strict=True):
                p_gen.copy_(p_app)  # same weights in the same order...
        model.eval()
        gen.eval()
        x = torch.randn(3, *build.layers[0].out_shape)
        assert torch.allclose(gen(x), model(x), atol=1e-6), name  # ...give the same outputs
        print(f"[export:{name}] connections exported exactly: params={build.total_params:,}")


def test_connection_options_for_the_inspector():
    spec = GraphSpec.model_validate(SCREENSHOT_GRAPH)
    opts = mlc.connection_options(spec, "drop", "conv2d_12")
    assert opts.in_shape == [128] and opts.current == "auto" and opts.problem is None
    assert (opts.auto_transform, opts.auto_out_shape) == ("to_image", [2, 8, 8])
    by = {o.transform: o for o in opts.options}
    assert "flatten" not in by and "image_to_sequence" not in by  # they need an image / a 2-D input
    assert by["to_image"].fits and by["to_image"].presets[0] == {"channels": 2, "height": 8, "width": 8}
    assert not by["none"].fits and "picture (C×H×W" in by["none"].note  # Direct: Conv2d needs C×H×W
    assert not by["to_sequence"].fits and by["project"].learnable
    assert by["project"].presets[0] == {"shape": [2, 8, 8]}  # offered with auto's shape
    # into a merge node: Concat with the other input as it is
    opts = mlc.connection_options(spec, "lstm_13", "concat_10")
    assert opts.in_shape == [64] and opts.auto_transform == "none"
    # a connection pinned to a bad transform reports the problem, and the options still come
    bad = GraphSpec.model_validate(_pinned(SCREENSHOT_GRAPH, "drop", "conv2d_12"))
    opts = mlc.connection_options(bad, "drop", "conv2d_12")
    assert opts.current == "none" and opts.problem and "picture (C×H×W" in opts.problem and opts.options
    try:
        mlc.connection_options(spec, "in", "out")
        raise AssertionError("expected an error for a connection that does not exist")
    except ValueError:
        pass
    print("[connections] inspector: shape in, auto's pick, every option with fits / presets / reasons")


def test_project_format_2_keeps_connection_settings():
    from mlconstructor.schema import PROJECT_FORMAT_VERSION

    pinned = _pinned(SCREENSHOT_GRAPH, "conv2d_12", "lstm_13", "image_to_sequence", mode="columns")
    raw = _project_from(pinned)
    res = mlc.normalize_project(json.loads(mlc.normalize_project(raw).project.model_dump_json()))
    assert res.warnings == [] and [s.model_dump() for s in res.project.graph.edge_settings] == pinned["edge_settings"]
    _m, b = mlc.build_model(_graph_spec_of(res.project))
    e = next(x for x in b.edges if x.target == "lstm_13")
    assert (e.transform, e.params, e.auto) == ("image_to_sequence", {"mode": "columns"}, False)
    # a format-1 file (Stage 13) opens and is upgraded: its connections are all auto
    v1 = {**_project_from(SCREENSHOT_GRAPH), "version": 1}
    del v1["graph"]["edge_settings"]
    res = mlc.normalize_project(v1)
    assert res.migrated_from == 1 and res.project.version == PROJECT_FORMAT_VERSION
    assert [w.code for w in res.warnings] == ["migrated"] and res.project.graph.edge_settings == []
    # settings for a missing connection, or with an unknown transform, are dropped with a warning
    junk = _project_from({**SCREENSHOT_GRAPH, "edge_settings": [
        {"source": "fc1", "target": "out", "transform": "flatten", "params": {}},
        {"source": "fc3", "target": "out", "transform": "teleport", "params": {}},
    ]})
    res = mlc.normalize_project(junk)
    assert sorted(w.code for w in res.warnings) == ["dangling_setting", "unknown_transform"], res.warnings
    assert res.project.graph.edge_settings == []
    print("[project] format 2 keeps connection settings; format 1 upgrades; junk settings dropped with warnings")


def test_connection_http_endpoints():
    spec = json.dumps({"spec": SCREENSHOT_GRAPH, "source": "drop", "target": "conv2d_12"}).encode()
    st, res = _asgi("POST", "/connections/options", spec)
    assert st == 200 and res["auto_transform"] == "to_image" and res["in_shape"] == [128], res
    st, health = _asgi("GET", "/health")
    assert st == 200 and health["api"] == mlc.API_LEVEL >= 14, health  # the editor warns below this level
    st, res = _asgi("POST", "/build", json.dumps(SCREENSHOT_GRAPH).encode())
    assert st == 200 and any(e["transform"] == "to_image" for e in res["edges"]), res
    bad = _pinned(SCREENSHOT_GRAPH, "drop", "conv2d_12")
    st, res = _asgi("POST", "/build", json.dumps(bad).encode())
    assert st == 422 and isinstance(res["detail"], str), res  # the plain message stays where it was...
    assert res["error"]["edge"] == ["drop", "conv2d_12"] and res["error"]["node_id"] == "conv2d_12", res
    assert res["error"]["hint"], res  # ...and the structured part says where and what to do
    print("[connections] HTTP: /connections/options, /build edges, structured 422 (edge, node, hint)")


# --------------------------------------------------------------------------- #
# Stage 15 — honest accuracy: a held-out validation part the network never trains on.
# --------------------------------------------------------------------------- #
from mlconstructor.datasets import split_indices  # noqa: E402

SPLIT_MLP = {
    "nodes": [
        {"id": "in", "type": "Input", "params": {"shape": [12]}},
        {"id": "fc1", "type": "Linear", "params": {"out_features": 32}},
        {"id": "a1", "type": "ReLU", "params": {}},
        {"id": "fc2", "type": "Linear", "params": {"out_features": 4}},
        {"id": "out", "type": "Output", "params": {}},
    ],
    "edges": [["in", "fc1"], ["fc1", "a1"], ["a1", "fc2"], ["fc2", "out"]],
    "train": {"dataset": "blobs", "epochs": 5, "lr": 0.01, "batch_size": 64, "samples": 512, "seed": 0,
              "test_fraction": 0},  # Stage 15's checks are about validation alone
}

INSEPARABLE_MLP = {
    "nodes": [
        {"id": "in", "type": "Input", "params": {"shape": [2]}},
        {"id": "fc1", "type": "Linear", "params": {"out_features": 32}},
        {"id": "a1", "type": "ReLU", "params": {}},
        {"id": "fc2", "type": "Linear", "params": {"out_features": 32}},
        {"id": "a2", "type": "ReLU", "params": {}},
        {"id": "fc3", "type": "Linear", "params": {"out_features": 2}},
        {"id": "out", "type": "Output", "params": {}},
    ],
    "edges": [["in", "fc1"], ["fc1", "a1"], ["a1", "fc2"], ["fc2", "a2"], ["a2", "fc3"], ["fc3", "out"]],
    "train": {"dataset": "custom", "epochs": 40, "lr": 0.02, "batch_size": 64, "seed": 0, "test_fraction": 0},
}


def _inseparable_rows(seed: int = 7) -> list[list[float]]:
    """2 features, 2 classes, 500 rows that NO network can fit perfectly: 100 points
    on the diagonal x1 = x2 appear twice (rows i and i + 100), once labelled 0 and
    once 1, plus 300 clean points labelled x1 > x2. The best possible error over
    all 500 rows is exactly 20 % — one row of each identical pair must be wrong."""
    g = torch.Generator().manual_seed(seed)
    u = torch.rand(100, generator=g) * 2 - 1
    rows = [[float(a), float(a), 0] for a in u] + [[float(a), float(a), 1] for a in u]
    p = torch.rand(300, 2, generator=g) * 2 - 1
    rows += [[float(a), float(b), int(a > b)] for a, b in p]
    return rows


def _legacy_loss_curve(model, in_shape, s) -> list[float]:
    """The pre-Stage-15 training loop (every row, no hold-out), for the byte-for-byte check."""
    torch.manual_seed(s.seed)
    model.eval()
    with torch.no_grad():
        num_classes = int(model(torch.zeros(2, *in_shape)).shape[1])
    model.train()
    X, y = mlc.make_dataset(s.dataset, in_shape, num_classes, s, torch.device("cpu"))
    n = X.shape[0]
    bs = min(s.batch_size, n)
    opt = torch.optim.Adam(model.parameters(), lr=s.lr)
    loss_fn = torch.nn.CrossEntropyLoss()
    curve: list[float] = []
    for _ in range(s.epochs):
        perm = torch.randperm(n)
        for i in range(0, n, bs):
            idx = perm[i : i + bs]
            opt.zero_grad()
            loss = loss_fn(model(X[idx]), y[idx])
            loss.backward()
            opt.step()
            curve.append(float(loss.detach()))
    return curve


def test_split_is_stratified_deterministic_and_safe():
    y = torch.tensor([0] * 600 + [1] * 300 + [2] * 100)
    tr, va = split_indices(y, 0.2, 0)
    assert (len(tr), len(va)) == (800, 200), (len(tr), len(va))
    assert [int((y[va] == c).sum()) for c in range(3)] == [120, 60, 20]  # every class keeps its share
    assert sorted(tr.tolist() + va.tolist()) == list(range(1000))  # disjoint, nothing lost
    assert torch.equal(va, split_indices(y, 0.2, 0)[1])  # the same seed -> the same split
    assert not torch.equal(va, split_indices(y, 0.2, 1)[1])  # another seed -> another split
    assert len(split_indices(y, 0.0, 0)[1]) == 0  # 0 = validation off
    # Tiny sets: every class keeps a row to train on, so nothing is held out when that is impossible.
    for ys, n_val in (([0], 0), ([0, 1], 0), ([0, 0], 1), ([0, 0, 1], 1), ([0, 1, 2, 3, 4], 0)):
        tr, va = split_indices(torch.tensor(ys), 0.2, 0)
        assert len(va) == n_val and {ys[i] for i in tr.tolist()} == set(ys), (ys, tr, va)
    # Randomised: the guarantees hold on 1000 random label sets and fractions.
    g = torch.Generator().manual_seed(1)
    for trial in range(1000):
        n = int(torch.randint(1, 80, (1,), generator=g))
        ys = torch.randint(0, int(torch.randint(1, 12, (1,), generator=g)), (n,), generator=g)
        f = round(float(torch.rand(1, generator=g)) * 0.5, 2)
        tr, va = split_indices(ys, f, trial)
        assert sorted(tr.tolist() + va.tolist()) == list(range(n)), trial
        assert set(ys[tr].tolist()) == set(ys.tolist()), trial  # no class vanishes from training
        want = min(max(1, round(n * f)), n - 1) if n >= 2 and f > 0 else 0
        assert len(va) <= want, (trial, len(va), want)
        for c in set(ys.tolist()):  # stratified: close to the class's proportional share
            nc, vc = int((ys == c).sum()), int((ys[va] == c).sum())
            assert vc <= nc - 1 and vc >= nc * len(va) // n - 1, (trial, c, nc, vc)
    print("[split] stratified 120/60/20, deterministic per seed, tiny sets safe, 1000 random sets hold")


def test_blobs_generalises_to_held_out_rows():
    res = _train(SPLIT_MLP)
    assert (res.train_samples, res.val_samples) == (410, 102), (res.train_samples, res.val_samples)
    assert res.final_accuracy >= 0.95 and res.final_val_accuracy is not None and res.final_val_accuracy >= 0.9, res
    assert len(res.acc_curve) == len(res.val_acc_curve) == len(res.val_loss_curve) == 5
    assert abs(res.val_acc_curve[-1] - res.final_val_accuracy) < 1e-6  # the last epoch == the final state
    assert res.final_val_loss is not None and res.final_val_loss < 0.5, res.final_val_loss
    assert res.fit == "generalises" and res.fit_note and not res.warnings, (res.fit, res.warnings)
    print(f"[validation] blobs: train {res.final_accuracy:.3f}, held-out {res.final_val_accuracy:.3f} "
          f"({res.val_samples} rows it never saw) -> {res.fit}")


def test_inseparable_data_keeps_an_error():
    rows = _inseparable_rows()
    res = _train(INSEPARABLE_MLP, custom_rows=rows)
    assert (res.train_samples, res.val_samples) == (400, 100), (res.train_samples, res.val_samples)
    assert res.final_val_accuracy is not None  # measured at all
    # The floor: identical inputs with both labels inside one part -> one of each pair must be wrong.
    tr, va = split_indices(torch.tensor([int(r[-1]) for r in rows]), 0.2, 0)

    def floor(idx: torch.Tensor) -> float:
        part = set(idx.tolist())
        return sum(1 for i in range(100) if i in part and i + 100 in part) / len(part)

    assert 1 - res.final_accuracy >= floor(tr) - 1e-6 and floor(tr) > 0.1, (res.final_accuracy, floor(tr))
    assert 1 - res.final_val_accuracy >= floor(va) - 1e-6, (res.final_val_accuracy, floor(va))
    assert 0.6 < res.final_accuracy < 0.9 and 0.6 < res.final_val_accuracy < 0.9, res  # an error stays on both
    assert res.fit != "generalises", res.fit
    print(f"[validation] inseparable set: train {res.final_accuracy:.3f} (floor {1 - floor(tr):.3f}), "
          f"held-out {res.final_val_accuracy:.3f} -> {res.fit}; the error never reaches 0")


def test_overfitting_shows_on_held_out_rows():
    # shells: the MLP aces its training rows but not new ones -- the gap the old full-set accuracy hid
    spec = GraphSpec.model_validate({**SPLIT_MLP, "train": {**SPLIT_MLP["train"], "dataset": "shells", "epochs": 25}})
    model, build = mlc.build_model(spec)
    res = mlc.train_model(model, (12,), spec.train)
    assert res.fit == "overfits" and res.final_accuracy - res.final_val_accuracy > 0.1, res
    assert "Overfitting" in res.fit_note, res.fit_note
    # the numbers are what the trained model really scores on exactly those rows
    X, y = mlc.make_dataset("shells", (12,), 4, spec.train, torch.device("cpu"))
    tr, va = split_indices(y, 0.2, 0)
    model.eval()
    with torch.no_grad():
        acc_tr = float((model(X[tr]).argmax(1) == y[tr]).float().mean())
        acc_va = float((model(X[va]).argmax(1) == y[va]).float().mean())
    assert abs(acc_tr - res.final_accuracy) < 1e-6 and abs(acc_va - res.final_val_accuracy) < 1e-6, (
        acc_tr, res.final_accuracy, acc_va, res.final_val_accuracy)
    print(f"[validation] shells: train {res.final_accuracy:.3f} vs held-out {res.final_val_accuracy:.3f} "
          f"-> {res.fit} (the old full-set number hid this)")


def test_validation_off_is_the_original_loop():
    import copy

    spec = GraphSpec.model_validate({**SPLIT_MLP, "train": {**SPLIT_MLP["train"], "samples": 256, "seed": 3,
                                                            "epochs": 3, "val_fraction": 0}})
    model, build = mlc.build_model(spec)
    a, b = copy.deepcopy(model), copy.deepcopy(model)
    res = mlc.train_model(a, (12,), spec.train)
    assert res.loss_curve == _legacy_loss_curve(b, (12,), spec.train)  # byte for byte
    assert res.train_samples == 256 and res.val_samples == 0 and res.final_val_accuracy is None
    assert res.val_acc_curve == [] and res.fit == "unknown" and "Validation is off" in res.warnings[0], res
    print("[validation] val_fraction = 0 reproduces the pre-Stage-15 loop byte for byte, with a clear note")


def test_tiny_custom_sets_fall_back_clearly():
    for n, n_val in ((1, 0), (2, 0), (3, 1), (12, 2)):
        rows = [[float(i), float(-i), i % 2] for i in range(n)]
        res = _train(INSEPARABLE_MLP, custom_rows=rows, epochs=5)
        assert (res.train_samples, res.val_samples) == (n - n_val, n_val), (n, res.train_samples, res.val_samples)
        assert res.fit == "unknown" and len(res.warnings) == 1, (n, res.fit, res.warnings)
        if n_val:
            assert res.final_val_accuracy is not None and "Only" in res.warnings[0], res.warnings
        else:
            assert res.final_val_accuracy is None and "Too few rows" in res.warnings[0], res.warnings
    # A set too small to split still trains on what it has, with no error.
    st, out = _asgi("POST", "/train", json.dumps({**INSEPARABLE_MLP, "train": {
        **INSEPARABLE_MLP["train"], "epochs": 2, "custom_rows": [[0.0, 1.0, 0]]}}).encode())
    assert st == 200 and out["val_samples"] == 0 and out["warnings"], (st, out)
    print("[validation] 1-2 rows: nothing held out (a warning says why); 3 / 12 rows: 1 / 2 held out, no verdict")


def test_stream_and_checkpoint_use_validation():
    import os as _os

    from mlconstructor.trainer import _CKPT_DIR

    # shells, so the training and held-out curves differ and the checkpoint's choice shows
    spec = GraphSpec.model_validate({**CKPT_MLP, "train": {**CKPT_MLP["train"], "dataset": "shells", "epochs": 6,
                                                           "checkpoint": True, "test_fraction": 0}})
    model, build = mlc.build_model(spec)
    events = list(mlc.train_iter(model, tuple(build.layers[0].out_shape), spec.train))
    start, done = events[0], events[-1]["result"]
    try:
        assert start["samples"] == 256 and (start["train_samples"], start["val_samples"]) == (205, 51), start
        epochs = [e for e in events if e["type"] == "epoch"]
        assert len(epochs) == 6 and all(e["val_acc"] is not None and e["val_loss"] is not None for e in epochs)
        assert [e["val_acc"] for e in epochs] == done.val_acc_curve
        assert [e["acc"] for e in epochs] == done.acc_curve and done.acc_curve != done.val_acc_curve
        assert max(done.acc_curve) != max(done.val_acc_curve), (done.acc_curve, done.val_acc_curve)
        assert done.best_accuracy == max(done.val_acc_curve), (done.best_accuracy, done.val_acc_curve)
    finally:
        path = _os.path.join(_CKPT_DIR, f"{done.checkpoint}.pt")
        if done.checkpoint and _os.path.exists(path):
            _os.remove(path)
    print(f"[validation] stream: start {start['train_samples']}+{start['val_samples']} rows, val_acc per epoch; "
          f"checkpoint keeps the best held-out accuracy {done.best_accuracy:.3f}")


def test_preview_and_export_share_the_split():
    import contextlib
    import io

    spec = GraphSpec.model_validate(SPLIT_MLP)
    prev = mlc.data_preview(spec, rows=40)
    _, va = split_indices(mlc.make_dataset("blobs", (12,), 4, spec.train, torch.device("cpu"))[1], 0.2, 0)
    held = set(va.tolist())
    assert (prev.train_samples, prev.val_samples) == (410, 102), (prev.train_samples, prev.val_samples)
    assert [r.split for r in prev.rows] == ["validation" if i in held else "train" for i in range(40)]
    assert {r.split for r in prev.rows} == {"train", "validation"}
    code = mlc.generate_pytorch(spec, include_training=True)
    assert "VAL_FRACTION = 0.2" in code and "def split_parts" in code and "mlconstructor" not in code
    ns = _exec_exported(code)
    for ys in (torch.randint(0, 5, (97,)), torch.tensor([0, 0, 1]), torch.tensor([3])):
        for f in (0.0, 0.2, 0.5):
            assert all(torch.equal(p, q) for p, q in zip(ns["split_parts"](ys, f, 0.0, 4), split_indices(ys, f, 4)))
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        ns["main"]()
    lines = buf.getvalue().strip().splitlines()
    assert len(lines) == 5 and all("train_acc" in ln and "val_acc" in ln for ln in lines), lines
    print(f"[validation] preview marks held-out rows; the export splits like the app: {lines[-1].strip()}")


def test_stage15_http():
    st, health = _asgi("GET", "/health")
    assert st == 200 and health["api"] == mlc.API_LEVEL >= 15, health  # the editor needs this level
    st, res = _asgi("POST", "/train", json.dumps(SPLIT_MLP).encode())
    assert st == 200 and res["val_samples"] == 102 and res["final_val_accuracy"] >= 0.9, res
    assert len(res["val_acc_curve"]) == 5 and res["fit"] == "generalises", res
    st, prev = _asgi("POST", "/data/preview", json.dumps(SPLIT_MLP).encode())
    assert st == 200 and prev["val_samples"] == 102 and all(r["split"] in ("train", "validation") for r in prev["rows"])
    bad = {**SPLIT_MLP, "train": {**SPLIT_MLP["train"], "val_fraction": 0.9}}
    st, res = _asgi("POST", "/train", json.dumps(bad).encode())
    assert st == 422, (st, res)  # at most half the rows can be held out
    print("[validation] HTTP: /health api 15, /train held-out fields + verdict, /data/preview split, 0.9 rejected")


# --------------------------------------------------------------------------- #
# Stage 16 — the same seed, the same numbers; a test part; keep / load / test weights.
# --------------------------------------------------------------------------- #
import base64  # noqa: E402
import io  # noqa: E402

from mlconstructor import weights as W  # noqa: E402
from mlconstructor.datasets import split_parts  # noqa: E402

RUN_MLP = {
    "nodes": SPLIT_MLP["nodes"],
    "edges": SPLIT_MLP["edges"],
    "train": {"dataset": "blobs", "epochs": 3, "lr": 0.01, "batch_size": 64, "samples": 512, "seed": 0},
}


def _post(path: str, obj) -> tuple[int, object]:
    return _asgi("POST", path, json.dumps(obj).encode())


def _get_raw(path: str, query: str = "") -> tuple[int, bytes, dict]:
    """GET over raw ASGI, returning the body as bytes (a file download)."""
    import asyncio

    from app import app as asgi_app

    scope = {
        "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "GET", "scheme": "http",
        "path": path, "raw_path": path.encode(), "root_path": "", "query_string": query.encode(), "headers": [],
        "client": ("127.0.0.1", 50000), "server": ("127.0.0.1", 8050),
    }
    out = {"status": 0, "body": b"", "headers": {}}

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message):
        if message["type"] == "http.response.start":
            out["status"] = message["status"]
            out["headers"] = {k.decode().lower(): v.decode() for k, v in message.get("headers", [])}
        elif message["type"] == "http.response.body":
            out["body"] += message.get("body", b"")

    asyncio.run(asgi_app(scope, receive, send))
    return out["status"], out["body"], out["headers"]


def _upload(spec: dict, raw: bytes) -> tuple[int, object]:
    return _post("/weights/upload", {"spec": spec, "data": base64.b64encode(raw).decode()})


def test_same_seed_same_weights_and_numbers():
    spec = GraphSpec.model_validate(RUN_MLP)
    before = torch.get_rng_state()
    a, _ = mlc.build_model(spec, seed=3)
    b, _ = mlc.build_model(spec, seed=3)
    c, _ = mlc.build_model(spec, seed=4)
    assert torch.equal(torch.get_rng_state(), before)  # the global random state is left alone
    sa, sb, sc = a.state_dict(), b.state_dict(), c.state_dict()
    assert all(torch.equal(sa[k], sb[k]) for k in sa)  # the same seed -> the same starting weights
    assert not all(torch.equal(sa[k], sc[k]) for k in sa)  # another seed -> other weights
    # Through the app: Train twice, the same numbers — curves, validation, the final test.
    (s1, r1), (s2, r2) = _post("/train", RUN_MLP), _post("/train", RUN_MLP)
    assert s1 == s2 == 200 and r1["loss_curve"] == r2["loss_curve"], (s1, s2)
    assert r1["val_acc_curve"] == r2["val_acc_curve"] and r1["run_id"] != r2["run_id"]
    t1, t2 = (_post("/test", {"spec": RUN_MLP, "run_id": r["run_id"]})[1] for r in (r1, r2))
    assert (t1["accuracy"], t1["loss"]) == (t2["accuracy"], t2["loss"]), (t1, t2)
    assert not torch.cuda.is_initialized()  # seeding never opens CUDA
    print(f"[seed] the same seed -> the same weights, curves and test ({t1['accuracy']:.3f}); global RNG untouched")


def test_three_part_split_keeps_its_guarantees():
    y = torch.tensor([0] * 600 + [1] * 300 + [2] * 100)
    tr, va, te = split_parts(y, 0.2, 0.1, 0)
    assert (len(tr), len(va), len(te)) == (700, 200, 100), (len(tr), len(va), len(te))
    assert [int((y[te] == c).sum()) for c in range(3)] == [60, 30, 10]  # stratified test part
    assert [int((y[va] == c).sum()) for c in range(3)] == [120, 60, 20]  # and validation part
    assert sorted(tr.tolist() + va.tolist() + te.tolist()) == list(range(1000))  # disjoint, nothing lost
    assert all(torch.equal(p, q) for p, q in zip(split_parts(y, 0.2, 0.1, 0), split_parts(y, 0.2, 0.1, 0)))
    g = torch.Generator().manual_seed(2)
    for trial in range(400):
        n = int(torch.randint(1, 90, (1,), generator=g))
        ys = torch.randint(0, int(torch.randint(1, 10, (1,), generator=g)), (n,), generator=g)
        fv = round(float(torch.rand(1, generator=g)) * 0.4, 2)
        ft = round(float(torch.rand(1, generator=g)) * 0.3, 2)
        tr, va, te = split_parts(ys, fv, ft, trial)
        assert sorted(tr.tolist() + va.tolist() + te.tolist()) == list(range(n)), trial
        assert set(ys[tr].tolist()) == set(ys.tolist()), trial  # no class vanishes from training
        old = split_indices(ys, fv, trial)  # without a test part it is exactly Stage 15's split
        assert all(torch.equal(p, q) for p, q in zip(split_parts(ys, fv, 0.0, trial)[:2], old)), trial
    for ys in ([0], [0, 1], [0, 0, 1]):  # tiny sets: training keeps every class
        tr, va, te = split_parts(torch.tensor(ys), 0.2, 0.1, 0)
        assert {ys[i] for i in tr.tolist()} == set(ys), (ys, tr, va, te)
    try:
        GraphSpec.model_validate({**RUN_MLP, "train": {**RUN_MLP["train"], "val_fraction": 0.5, "test_fraction": 0.3}})
        raise AssertionError("80 % held out should be refused")
    except ValueError as exc:
        assert "at least 30 %" in str(exc), exc
    print("[split] train / validation / test 700/200/100 stratified; test 0 == Stage 15; 400 random sets hold")


def test_weights_download_upload_and_test():
    st, res = _post("/train", RUN_MLP)
    assert st == 200 and (res["train_samples"], res["val_samples"], res["test_samples"]) == (359, 102, 51), res
    st, raw, headers = _get_raw(f"/runs/{res['run_id']}/weights", "name=My%20net")
    assert st == 200 and headers["content-type"] == "application/octet-stream", (st, headers)
    assert 'filename="My net-weights.pt"' in headers["content-disposition"], headers
    payload = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)  # plain tensors and values
    assert payload["format"] == W.WEIGHTS_FORMAT and payload["data"] and payload["metrics"]["steps"] == res["steps"]
    # the very weights the run ended with (training repeats exactly, so retrain and compare)
    spec = GraphSpec.model_validate(RUN_MLP)
    model, build = mlc.build_model(spec, seed=0)
    mlc.train_model(model, (12,), spec.train)
    assert all(torch.equal(payload["state_dict"][k], v) for k, v in model.state_dict().items())
    st, test = _post("/test", {"spec": RUN_MLP, "run_id": res["run_id"]})
    assert st == 200 and test["samples"] == 51 and test["same_split"] is True and test["accuracy"] >= 0.9, test
    st, up = _upload(RUN_MLP, raw)  # the downloaded file loads back, knows its data, tests the same
    assert st == 200 and up["matched"] == "names" and up["data_known"] and up["same_split"] is True, up
    st, again = _post("/test", {"spec": RUN_MLP, "run_id": up["run_id"]})
    assert (again["accuracy"], again["loss"]) == (test["accuracy"], test["loss"]), (again, test)
    assert _get_raw("/runs/0123456789abcdef/weights")[0] == 404 and _get_raw("/runs/..%2Fx/weights")[0] == 404
    print(f"[weights] download -> {len(raw):,} bytes (safe to load), upload -> the same test {test['accuracy']:.3f}")


def test_final_test_reports_honestly():
    st, res = _post("/train", RUN_MLP)
    st, test = _post("/test", {"spec": RUN_MLP, "run_id": res["run_id"]})
    assert test["note"].startswith("Confirmed") and test["confirmed"] is True and not test["warnings"], test
    other = {**RUN_MLP, "train": {**RUN_MLP["train"], "seed": 9}}  # another split: some test rows were trained on
    st, unfair = _post("/test", {"spec": other, "run_id": res["run_id"]})
    assert st == 200 and unfair["same_split"] is False and "not a fair check" in unfair["warnings"][0], unfair
    st, none = _post("/test", {"spec": {**RUN_MLP, "train": {**RUN_MLP["train"], "test_fraction": 0}},
                               "run_id": res["run_id"]})
    assert st == 422 and "no test part" in none["detail"], none
    st, gone = _post("/test", {"spec": RUN_MLP, "run_id": "0123456789abcdef"})
    assert st == 404 and "no longer on the server" in gone["detail"], gone
    # the inseparable set keeps an error on the test rows too
    insep = {**INSEPARABLE_MLP, "train": {**INSEPARABLE_MLP["train"], "test_fraction": 0.1,
                                          "custom_rows": _inseparable_rows()}}
    st, r2 = _post("/train", insep)
    st, t2 = _post("/test", {"spec": insep, "run_id": r2["run_id"]})
    assert st == 200 and t2["samples"] == 50 and 0.5 < t2["accuracy"] < 0.95, t2
    # a tiny test part: a warning, no reading
    tiny = {**RUN_MLP, "train": {**RUN_MLP["train"], "samples": 100}}
    st, r3 = _post("/train", tiny)
    st, t3 = _post("/test", {"spec": tiny, "run_id": r3["run_id"]})
    assert t3["samples"] == 10 and t3["note"] is None and "Only 10 rows" in t3["warnings"][-1], t3
    print(f"[test] blobs confirmed; another split flagged unfair; inseparable test {t2['accuracy']:.3f}; "
          "no test part / gone run / tiny part explained")


def test_exported_script_runs_app_weights():
    graphs = {aid: get_architecture(aid) for aid in ("mlp", "cnn", "gpt")}
    graphs["screenshot"] = GraphSpec.model_validate(SCREENSHOT_GRAPH)
    for name, spec in graphs.items():
        model, build = mlc.build_model(spec, seed=1)
        in_shape = tuple(build.layers[0].out_shape)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "w.pt")
            with open(path, "wb") as f:
                f.write(W.weights_bytes(model, data=None))
            ns = _exec_exported(mlc.generate_pytorch(spec, include_training=False))
            gen = ns["load_weights"](ns["Model"](), path)
        model.eval()
        gen.eval()
        x = (torch.randint(0, 10, (3, *in_shape)) if name == "gpt" else torch.randn(3, *in_shape))
        with torch.no_grad():
            assert torch.allclose(gen(x), model(x), atol=1e-6), name  # the same network, the same answers
    print("[weights] the exported model.py loads app weights (mlp, cnn + BatchNorm, gpt + Repeat, screenshot)")


def test_uploads_are_checked_and_safe():
    model, _ = mlc.build_model(GraphSpec.model_validate(RUN_MLP), seed=0)
    good = W.weights_bytes(model, data=None)
    wider = {**RUN_MLP, "nodes": [dict(n, params={"out_features": 64}) if n["id"] == "fc1" else n
                                  for n in RUN_MLP["nodes"]]}
    st, res = _upload(wider, good)
    assert st == 422 and "fc1.weight is [32, 12] in the file but [64, 12] here" in res["detail"], res
    st, res = _upload({**RUN_MLP, "nodes": SPLIT_MLP["nodes"][:3] + [
        {"id": "fc9", "type": "Linear", "params": {"out_features": 4}}, SPLIT_MLP["nodes"][4]],
        "edges": [["in", "fc1"], ["fc1", "a1"], ["a1", "fc9"], ["fc9", "out"]]}, good)
    assert st == 200 and res["matched"] == "order", res  # renamed layer, same shapes: matched by position
    st, res = _upload(get_architecture("cnn").model_dump(), good)
    assert st == 422 and "different network" in res["detail"], res
    bare = io.BytesIO()
    torch.save({k.removeprefix("_mods."): v for k, v in model.state_dict().items()}, bare)  # the exported script's
    st, res = _upload(RUN_MLP, bare.getvalue())
    assert st == 200 and res["matched"] == "order" and res["data_known"] is False and res["same_split"] is None
    st, res = _upload(RUN_MLP, b"definitely not a torch file")
    assert st == 422 and "not a PyTorch weights file" in res["detail"], res
    marker = os.path.join(tempfile.gettempdir(), f"mlc-pwned-{os.getpid()}")

    class Evil:
        def __reduce__(self):
            return (os.makedirs, (marker,))

    evil = io.BytesIO()
    torch.save({"w": Evil()}, evil)
    st, res = _upload(RUN_MLP, evil.getvalue())
    assert st == 422 and "nothing in it was run" in res["detail"] and not os.path.exists(marker), res
    st, res = _post("/weights/upload", {"spec": RUN_MLP, "data": "@@not base64@@"})
    assert st == 422 and "bad base64" in res["detail"], res
    big = json.dumps({"spec": RUN_MLP, "data": "A" * 16}).encode()
    st, res = _asgi("POST", "/weights/upload", big[:10], content_length=False)  # truncated JSON
    assert st == 422, (st, res)
    import app as app_module

    old = app_module._MAX_UPLOAD_JSON
    app_module._MAX_UPLOAD_JSON = 1000
    try:
        st, res = _upload(RUN_MLP, good)
        assert st == 413, (st, res)
    finally:
        app_module._MAX_UPLOAD_JSON = old
    print("[weights] uploads: a resized layer named, renamed / bare files by position, another network refused, "
          "junk refused, a code-running file refused before it runs, too big -> 413")


def test_training_starts_from_saved_weights():
    st, first = _post("/train", RUN_MLP)
    st, cont = _post("/train", {**RUN_MLP, "train": {**RUN_MLP["train"], "init_run": first["run_id"]}})
    assert st == 200 and cont["loss_curve"][0] < 0.25 * first["loss_curve"][0], (cont["loss_curve"][0],
                                                                                   first["loss_curve"][0])
    st, stale = _post("/train", {**RUN_MLP, "train": {**RUN_MLP["train"], "init_run": "ffffffffffffffff"}})
    assert st == 422 and "no longer on the server" in stale["detail"], stale
    print(f"[weights] training from saved weights starts at loss {cont['loss_curve'][0]:.3f} "
          f"(fresh {first['loss_curve'][0]:.3f}); a stale id is explained")


def test_runs_are_pruned():
    old_max = W.MAX_RUNS
    with tempfile.TemporaryDirectory() as d:
        os.environ["MLC_RUNS_DIR"], prev = d, os.environ["MLC_RUNS_DIR"]
        W.MAX_RUNS = 3
        try:
            model, _ = mlc.build_model(GraphSpec.model_validate(RUN_MLP), seed=0)
            ids = [W.save_run(W.weights_bytes(model, data=None)) for _ in range(5)]
            left = sorted(f[:-3] for f in os.listdir(d) if f.endswith(".pt"))
            assert sorted(ids[-3:]) == left, (ids, left)  # exactly the newest three survive
            # an id is never a path: a .pt next to the store stays out of reach
            outside = os.path.join(os.path.dirname(d), f"outside-{os.getpid()}.pt")
            with open(outside, "wb") as f:
                f.write(W.weights_bytes(model, data=None))
            try:
                for bad in ("../" + os.path.basename(outside)[:-3], "..\\" + os.path.basename(outside)[:-3]):
                    st, res = _post("/test", {"spec": RUN_MLP, "run_id": bad})
                    assert st == 404, (bad, st, res)
            finally:
                os.remove(outside)
        finally:
            W.MAX_RUNS = old_max
            os.environ["MLC_RUNS_DIR"] = prev
    print("[weights] the server keeps the last runs only (oldest removed first)")


def test_stage16_http():
    st, health = _asgi("GET", "/health")
    assert st == 200 and health["api"] == mlc.API_LEVEL >= 16, health
    st, prev = _post("/data/preview", RUN_MLP)
    assert st == 200 and (prev["train_samples"], prev["val_samples"], prev["test_samples"]) == (359, 102, 51), prev
    assert {r["split"] for r in prev["rows"]} <= {"train", "validation", "test"}
    code = mlc.generate_pytorch(GraphSpec.model_validate(RUN_MLP), include_training=True)
    assert "TEST_FRACTION = 0.1" in code and "def load_weights" in code
    import contextlib

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        _exec_exported(code)["main"]()
    assert "final test on 51 rows" in buf.getvalue(), buf.getvalue()
    print("[stage16] HTTP: /health api 16, preview marks train / validation / test, export tests once at the end")


# --------------------------------------------------------------------------- #
# Stage 17 — flagship language models: real sizes on "meta", mini models that train.
# --------------------------------------------------------------------------- #
from mlconstructor.flagships import FLAGSHIPS, mini_spec, real_spec  # noqa: E402
from mlconstructor.shapes import ShapeError as _ShapeError  # noqa: E402

GQA_GRAPH = {
    "nodes": [
        {"id": "in", "type": "Input", "params": {"shape": [8]}},
        {"id": "emb", "type": "Embedding", "params": {"num_embeddings": 32, "embedding_dim": 32}},
        {"id": "att", "type": "GQAttention", "params": {"heads": 4, "kv_heads": 2, "head_dim": 8}},
        {"id": "mlp", "type": "GatedMLP", "params": {"hidden": 64}},
        {"id": "norm", "type": "RMSNorm", "params": {}},
        {"id": "head", "type": "LMHead", "params": {"vocab": 32}},
        {"id": "out", "type": "Output", "params": {}},
    ],
    "edges": [["in", "emb"], ["emb", "att"], ["att", "mlp"], ["mlp", "norm"], ["norm", "head"], ["head", "out"]],
    "edge_settings": [{"source": "norm", "target": "head", "transform": "seq_pool", "params": {"mode": "last"}}],
    "train": {"dataset": "tokens", "epochs": 1, "samples": 64, "seed": 0},
}


def _with(graph: dict, node_id: str, **params) -> dict:
    g = json.loads(json.dumps(graph))
    for n in g["nodes"]:
        if n["id"] == node_id:
            n["params"].update(params)
    return g


def test_flagship_real_sizes_match_hugging_face():
    for fam in FLAGSHIPS:
        model, build = mlc.build_model(GraphSpec.model_validate(real_spec(fam)), meta=True)
        total = sum(p.numel() for p in model.parameters())
        assert total == build.total_params, (fam["id"], total, build.total_params)
        assert all(p.is_meta for p in model.parameters()), fam["id"]  # sized, not allocated
        if fam["id"] == "deepseek_v3":  # the Hub's 684.5B adds the multi-token-prediction module
            assert total == 671_026_419_200 and abs(total - fam["official"]) / fam["official"] < 0.01, total
        else:
            assert total == fam["official"], (fam["real_name"], total, fam["official"])  # to the parameter
    print("[flagships] real sizes on meta == Hugging Face: " + ", ".join(
        f"{f['real_name']} {f['official'] / 1e9:.2f}B" for f in FLAGSHIPS))


def test_flagship_minis_train_on_next_token():
    for fam in FLAGSHIPS:  # every mini model learns (a short run each)
        raw = mini_spec(fam)
        raw["train"].update({"samples": 1200, "epochs": 2})
        spec = GraphSpec.model_validate(raw)
        model, build = mlc.build_model(spec, seed=0)
        res = mlc.train_model(model, (16,), spec.train)
        assert build.total_params < 400_000 and res.final_loss < res.loss_curve[0], (fam["id"], res.final_loss)
        assert res.final_val_accuracy > 0.15, (fam["id"], res.final_val_accuracy)  # chance is 1/32
    spec = GraphSpec.model_validate(mini_spec(FLAGSHIPS[3]))  # Llama 3 mini, its full default run
    model, _ = mlc.build_model(spec, seed=0)
    res = mlc.train_model(model, (16,), spec.train)
    assert res.final_val_accuracy >= 0.85, res.final_val_accuracy
    print(f"[flagships] 8 mini models learn the next token; Llama 3 mini on new data {res.final_val_accuracy:.3f}")


def test_flagship_minis_export_exactly():
    for fam in FLAGSHIPS:
        spec = GraphSpec.model_validate(mini_spec(fam))
        model, _ = mlc.build_model(spec, seed=1)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "w.pt")
            with open(path, "wb") as f:
                f.write(W.weights_bytes(model, data=None))
            ns = _exec_exported(mlc.generate_pytorch(spec, include_training=False))
            gen = ns["load_weights"](ns["Model"](), path)
        model.eval()
        gen.eval()
        x = torch.randint(0, 32, (3, 16)).float()
        with torch.no_grad():
            assert torch.allclose(gen(x), model(x), atol=1e-5), fam["id"]
        assert sum(p.numel() for p in gen.parameters()) == sum(p.numel() for p in model.parameters()), fam["id"]
    print("[flagships] every mini model exports to model.py: the same parameters, the same answers")


def test_llm_layers_behave_and_explain():
    model, build = mlc.build_model(GraphSpec.model_validate(GQA_GRAPH), seed=0)
    model.eval()
    x = torch.randint(0, 32, (2, 8)).float()
    att = model._mods["n_att"]
    h = model._mods["n_emb"](x)
    with torch.no_grad():
        later = h.clone()
        later[:, -1] += 1.0  # change the last token only
        a, b = att(h), att(later)
    assert torch.allclose(a[:, :-1], b[:, :-1], atol=1e-6) and not torch.allclose(a[:, -1], b[:, -1])  # causal
    win = mlc.llm_modules.GroupedQueryAttention(32, 4, 2, 8, sliding_window=2).eval()
    with torch.no_grad():
        far = h.clone()
        far[:, 0] += 1.0  # token 0 is out of the last position's 2-token window
        assert torch.allclose(win(h)[:, -1], win(far)[:, -1], atol=1e-6)
    # latent attention with unequal head sizes: the exact parameter formula, and it runs
    mla = mlc.llm_modules.LatentAttention(32, 2, q_lora_rank=16, kv_lora_rank=8, qk_nope_dim=6, qk_rope_dim=4,
                                          v_dim=10).eval()
    expected = (32 + 32 * 16 + 16 + 16 * 2 * (6 + 4)  # pre-norm, query down / norm / up
                + 32 * (8 + 4) + 8 + 8 * 2 * (6 + 10)  # key/value latent + shared rotary key, norm, up
                + 2 * 10 * 32)  # output projection
    assert sum(p.numel() for p in mla.parameters()) == expected
    with torch.no_grad():
        assert tuple(mla(h).shape) == (2, 8, 32)
    # a tied head shares the embedding table: counted once, the very same tensor
    tied = GraphSpec.model_validate(_with(GQA_GRAPH, "head", tie_embedding=True))
    tm, tb = mlc.build_model(tied, seed=0)
    assert tm._mods["n_head"].weight is tm._mods["n_emb"].emb.weight
    assert tb.total_params == build.total_params - 32 * 32 == sum(p.numel() for p in tm.parameters())
    # clear messages for contradictory settings — the layer is named, not the connection
    cases = [
        (_with(GQA_GRAPH, "att", heads=4, kv_heads=3), "cannot be shared evenly", "multiple of the key/value heads"),
        (_with(GQA_GRAPH, "att", head_dim=7), "must be even", "even head size"),
        (_with(GQA_GRAPH, "head", tie_embedding=True, vocab=64), "sizes differ", "embedding's vocabulary size"),
    ]
    for graph, msg, hint in cases:
        try:
            mlc.build_model(GraphSpec.model_validate(graph))
            raise AssertionError(f"expected an error: {msg}")
        except _ShapeError as exc:
            assert msg in str(exc) and hint in (exc.hint or ""), (str(exc), exc.hint)
    moe = _with(GQA_GRAPH, "mlp")
    moe["nodes"][3] = {"id": "mlp", "type": "MoE", "params": {"experts": 2, "top_k": 3}}
    st, res = _asgi("POST", "/build", json.dumps(moe).encode())
    assert st == 422 and "each token goes to 3 experts" in res["detail"] and res["error"]["node_id"] == "mlp", res
    assert "no automatic transform" not in res["detail"] and "between 1 and the number" in res["error"]["hint"], res
    print("[llm layers] causal + sliding window hold; a tied head shares the table; clashing settings named")


def test_real_scale_is_inspect_only():
    real = get_architecture("gemma3_real").model_dump()
    st, b = _asgi("POST", "/build", json.dumps(real).encode())
    assert st == 200 and b["total_params"] == 999_885_952 and b["trainable"] is False, b
    st, res = _asgi("POST", "/train", json.dumps(real).encode())
    assert st == 422 and "far too big to train" in res["detail"] and "mini version" in res["detail"], res
    st, res = _upload(real, b"PK\x03\x04 not really")
    assert st == 422 and "far too big" in res["detail"], res
    st, prev = _asgi("POST", "/data/preview", json.dumps(real).encode())
    assert st == 200 and prev["num_classes"] == 262144, prev  # sized on meta: no weights made
    st, ex = _asgi("POST", "/export/pytorch", json.dumps(real).encode())
    assert st == 200 and "class GroupedQueryAttention" in ex["code"] and ".emb.weight" in ex["code"], st
    st, b = _asgi("POST", "/build", json.dumps(get_architecture("gemma3").model_dump()).encode())
    assert b["trainable"] is True and b["max_train_params"] == mlc.MAX_TRAIN_PARAMS
    print("[flagships] a real-size model builds and exports (inspect), but never trains or loads weights")


def test_next_token_dataset():
    spec = GraphSpec.model_validate(GQA_GRAPH)
    X, y = mlc.make_dataset("tokens", (8,), 32, spec.train, torch.device("cpu"))
    assert X.shape == (64, 8) and y.shape == (64,) and int(X.max()) < 32 and int(y.max()) < 32
    for row, nxt in zip(X.long().tolist(), y.tolist()):  # the label continues the repeating pattern
        period = next(p for p in (2, 3, 4) if all(row[i] == row[i - p] for i in range(p, 8)))
        assert nxt == row[8 - period], (row, nxt)
    X2, y2 = mlc.make_dataset("tokens", (8,), 32, spec.train, torch.device("cpu"))
    assert torch.equal(X, X2) and torch.equal(y, y2)
    for bad in ((1, 28, 28), (2,)):
        try:
            mlc.make_dataset("tokens", bad, 32, spec.train, torch.device("cpu"))
            raise AssertionError(bad)
        except ValueError as exc:
            assert "next token" in str(exc), exc
    print("[data] next token: each label continues its row's pattern; deterministic; wrong inputs explained")


def test_stage17_http():
    st, health = _asgi("GET", "/health")
    assert st == 200 and health["api"] == mlc.API_LEVEL >= 17, health
    st, lib = _asgi("GET", "/architectures")
    flags = {a["id"]: a for a in lib if a.get("scale") == "mini"}
    assert set(flags) == {f["id"] for f in FLAGSHIPS} | {f["id"] for f in VISION_FLAGSHIPS}, sorted(flags)
    ds = flags["deepseek_v3"]
    assert ds["real_id"] == "deepseek_v3_real" and ds["real_params"] == 671_000_000_000
    assert ds["hf_url"] == "https://huggingface.co/deepseek-ai/DeepSeek-V3" and "moe" in ds["tags"], ds
    st, real = _asgi("GET", "/architectures/qwen3_real")
    assert st == 200 and [n["type"] for n in real["nodes"]][:3] == ["Input", "Embedding", "Repeat"], real
    print(f"[stage17] HTTP: /health api 17; the library lists {len(flags)} flagships with real size + model card")


# --------------------------------------------------------------------------- #
# Stage 18 — your text: a GPT that learns your text at every position and writes.
# --------------------------------------------------------------------------- #
from mlconstructor import text as TX  # noqa: E402
from mlconstructor.datasets import split_rows  # noqa: E402


def _your_gpt(**train) -> dict:
    spec = get_architecture("your_gpt").model_dump()
    spec["train"].update(train)
    return spec


def test_text_vocab_and_windows():
    vocab = TX.text_vocab("abracadabra!", 10)
    assert vocab[:3] == ["a", "b", "r"] and set(vocab) == set("abracadabra!")  # most frequent first
    small = TX.text_vocab("abracadabra!", 3)
    assert small == ["a", "b", TX.UNKNOWN], small  # the rarest share one unknown token
    assert TX.decode_text(TX.encode_text("abcd", small), small) == "ab" + TX.UNKNOWN * 2
    text = mlc.EXAMPLE_TEXT
    X, y, groups = TX.text_windows(text, 64, 96, 10**6, 0)
    vocab = TX.text_vocab(text, 96)
    ids = TX.encode_text(text, vocab)
    assert X.shape == y.shape == (len(groups), 64)
    assert torch.equal(y[:, :-1], X[:, 1:].long())  # every position's label is the next character
    block = TX.text_block(len(text), 64)
    for row, g in zip(X.long().tolist()[::97], groups.tolist()[::97]):
        start = next(i for i in range(g * block, (g + 1) * block) if ids[i:i + 64] == row)
        assert start + 64 < (g + 1) * block, (start, g)  # a window and its labels stay inside the block
    X2, y2, g2 = TX.text_windows(text, 64, 96, 500, 0)
    assert len(X2) == 500 and torch.equal(X2, TX.text_windows(text, 64, 96, 500, 0)[0])  # capped, deterministic
    print(f"[text] vocabulary by frequency (+unknown), {len(X)} windows of 64 with next-character labels, in blocks")


def test_text_split_keeps_blocks_whole():
    X, y, groups = TX.text_windows(mlc.EXAMPLE_TEXT, 16, 96, 10**6, 3)
    tr, va, te = split_rows(y, groups, 0.2, 0.1, 3)
    parts = [set(groups[p].tolist()) for p in (tr, va, te)]
    assert not (parts[0] & parts[1]) and not (parts[0] & parts[2]) and not (parts[1] & parts[2])  # whole blocks
    assert sorted(tr.tolist() + va.tolist() + te.tolist()) == list(range(len(y)))
    n_blocks = len(set(groups.tolist()))
    assert len(parts[1]) == round(n_blocks * 0.2) and len(parts[2]) == round(n_blocks * 0.1), (len(parts[1]), n_blocks)
    yy = torch.randint(0, 4, (200,))
    assert all(torch.equal(a, b) for a, b in zip(split_rows(yy, None, 0.2, 0.1, 5), split_parts(yy, 0.2, 0.1, 5)))
    print(f"[text] the split keeps {n_blocks} blocks whole: no held-out window has a neighbour in training")


def test_your_gpt_learns_and_writes():
    spec = _your_gpt(samples=1600, epochs=3)
    st, res = _post("/train", spec)
    assert st == 200 and res["final_loss"] < res["loss_curve"][0] * 0.75, res["loss_curve"][:3]
    assert res["final_accuracy"] > 0.3 and res["test_samples"] > 0, res  # every position scored: it learns fast
    st, g = _post("/generate", {"spec": spec, "run_id": res["run_id"], "prompt": "The little", "length": 60,
                                "temperature": 0.0})
    vocab = set(mlc.EXAMPLE_TEXT)
    assert st == 200 and len(g["text"]) == 60 and set(g["text"]) <= vocab and g["context"] == 64, g
    again = _post("/generate", {"spec": spec, "run_id": res["run_id"], "prompt": "The little", "length": 60,
                                "temperature": 0.0})[1]
    assert again["text"] == g["text"]  # temperature 0: the most likely character every time
    hot = _post("/generate", {"spec": spec, "run_id": res["run_id"], "prompt": "", "length": 40, "seed": 2})[1]
    assert hot["prompt"] == mlc.EXAMPLE_TEXT[:64] and len(hot["text"]) == 40  # no prompt: the text's start
    st, test = _post("/test", {"spec": spec, "run_id": res["run_id"]})
    assert st == 200 and test["same_split"] is True and 0 < test["accuracy"] < 1, test
    other = _your_gpt(samples=1600, epochs=3, text=mlc.EXAMPLE_TEXT.replace("network", "machine"))
    st, unfair = _post("/test", {"spec": other, "run_id": res["run_id"]})
    assert st == 200 and unfair["same_split"] is False, unfair  # trained on another text: not a fair check
    print(f"[your gpt] learns the text at every position (train {res['final_accuracy']:.2f}) and writes: "
          f"«The little{g['text'][:40]}»")


def test_text_export_writes_like_the_app():
    spec = GraphSpec.model_validate(_your_gpt(samples=800, epochs=1))
    model, _ = mlc.build_model(spec, seed=0)
    code = mlc.generate_pytorch(spec, include_training=True)
    assert "TEXT = " in code and "def write" in code and "def split_rows" in code and "mlconstructor" not in code
    ns = _exec_exported(code)
    X, y, groups = ns["make_data"](800, (64,), 96, 0)
    Xa, ya, ga = mlc.make_rows("text", (64,), 96, spec.train, torch.device("cpu"))
    assert torch.equal(X, Xa) and torch.equal(y, ya) and torch.equal(groups, ga)  # the same rows
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "w.pt")
        with open(path, "wb") as f:
            f.write(W.weights_bytes(model, data=None))
        gen = ns["load_weights"](ns["Model"](), path)
    vocab = TX.text_vocab(spec.train.text, 96)
    model.eval()
    with torch.no_grad():  # the next character is what the LAST position scores highest
        scores = model(torch.tensor([TX.encode_text("Once", vocab)], dtype=torch.float32))[0, -1, : len(vocab)]
    assert TX.generate_text(model, vocab, 64, "Once", 1, 0.0) == vocab[int(scores.argmax())]
    app_text = TX.generate_text(model, vocab, 64, "Once", 30, 0.0)
    assert ns["write"](gen, "Once", 30, 0.0) == app_text  # the exported file writes exactly like the app
    print("[your gpt] the exported model.py builds the same rows and writes the same text")


def test_text_errors_are_clear():
    from mlconstructor.trainer import _fit_labels

    out, y = torch.randn(2, 5, 7), torch.randint(0, 7, (2, 5))
    o, t = _fit_labels(out, y)  # scores at every position learn from every next token
    assert o.shape == (10, 7) and torch.equal(t, y.reshape(-1))
    o, t = _fit_labels(out[:, -1], y)  # a last-position model learns from the last label
    assert o.shape == (2, 7) and torch.equal(t, y[:, -1])
    st, res = _post("/train", {**get_architecture("cnn").model_dump(),
                               "train": {"dataset": "text", "text": mlc.EXAMPLE_TEXT}})
    assert st == 422 and "needs an Input of token ids" in res["detail"], res
    st, res = _post("/train", _your_gpt(text="far too short"))
    assert st == 422 and "the text is too short" in res["detail"], res
    st, res = _post("/train", _your_gpt(text=""))
    assert st == 422 and "has no text yet" in res["detail"], res
    st, res = _post("/train", {**_your_gpt(), "train": {**_your_gpt()["train"], "dataset": "tokens"}})
    assert st == 422 and "scores every position" in res["detail"], res  # per-position output, one label per row
    small = _your_gpt(samples=400, epochs=1)
    for n in small["nodes"]:
        if n["id"] in ("emb", "head"):
            n["params"]["num_embeddings" if n["id"] == "emb" else "vocab"] = 20
    st, res = _post("/train", small)
    assert st == 200 and "the 24 rarest read as one" in res["warnings"][-1], res["warnings"]
    st, rr = _post("/train", {**get_architecture("qwen3").model_dump(),
                              "train": {**get_architecture("qwen3").model_dump()["train"], "samples": 300, "epochs": 1}})
    st, res = _post("/generate", {"spec": get_architecture("qwen3").model_dump(), "run_id": rr["run_id"]})
    assert st == 422 and "Generate continues text" in res["detail"], res
    st, b = _post("/build", _your_gpt())
    assert st == 200 and b["layers"][-1]["out_shape"] == [64, 96], b["layers"][-1]  # scores at every position
    print("[text] clear messages: wrong input, too short / no text, per-position vs one label, small vocabulary")


def test_stage18_http():
    st, health = _asgi("GET", "/health")
    assert st == 200 and health["api"] == mlc.API_LEVEL >= 18, health
    st, ex = _asgi("GET", "/text/example")
    assert st == 200 and ex["text"] == mlc.EXAMPLE_TEXT
    st, prev = _post("/data/preview", _your_gpt())
    assert st == 200 and prev["text_chars"] == len(mlc.EXAMPLE_TEXT) and prev["distinct_chars"] == 43, prev
    row = prev["rows"][0]
    assert len(row["text"]) == 64 and row["label_text"] == mlc.EXAMPLE_TEXT[64], row  # the window, then what follows
    st, lib = _asgi("GET", "/architectures")
    assert any(a["id"] == "your_gpt" for a in lib)
    print("[stage18] HTTP: /health api 18, /text/example, preview shows windows as text, Your GPT in the library")


def test_meta_builds_take_turns():
    # Two meta builds at once crashed a CPU-only backend (a native access violation in torch's
    # Python meta kernels): every meta build holds the lock, so they run one at a time.
    import threading as _th

    from mlconstructor import builder as B

    seen = []
    real = B._build_model

    def probe(spec, plan=None):
        free = []

        def try_lock():  # from another thread: is the lock free right now?
            ok = B.META_LOCK.acquire(blocking=False)
            if ok:
                B.META_LOCK.release()
            free.append(ok)

        t = _th.Thread(target=try_lock)
        t.start()
        t.join()
        seen.append(free[0])
        return real(spec, plan)

    B._build_model = probe
    try:
        mlc.build_model(get_architecture("gemma3"), meta=True)
        mlc.build_model(get_architecture("gemma3"))  # a CPU build does not need it
    finally:
        B._build_model = real
    assert seen == [False, True], seen  # taken during the meta build, free during the CPU one
    # ... and a meta build runs no kernel at all: initialization is skipped, so torch's meta
    # kernels (whose Python implementations crashed a CPU-only server) are never entered
    from torch.utils._python_dispatch import TorchDispatchMode

    class AtenOps(TorchDispatchMode):  # the operators that really reach torch's dispatcher
        def __init__(self):
            super().__init__()
            self.ops = []

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            self.ops.append(func.overloadpacket.__name__)
            return func(*args, **(kwargs or {}))

    with AtenOps() as meta_ops:
        model, build = mlc.build_model(get_architecture("gpt"), meta=True)  # Linear, Embedding, attention
    fills = [o for o in meta_ops.ops if o.endswith("_")]  # uniform_, normal_, fill_, zero_, copy_ ...
    assert not fills and all(p.is_meta for p in model.parameters()), sorted(set(fills))
    assert build.total_params == mlc.build_model(get_architecture("gpt"))[1].total_params
    with AtenOps() as cpu_ops:
        mlc.build_model(get_architecture("mlp"))
    assert any(o.endswith("_") for o in cpu_ops.ops), "a CPU build still initializes its weights"
    print("[meta] meta builds take turns and run no kernel (initialization skipped); CPU builds unchanged")


_HIDDEN_GPU_PROBE = r'''
import ctypes, json, os, sys
import mlconstructor as mlc
from mlconstructor import trainer
import app
import torch

out = {"hidden": mlc.CUDA_HIDDEN, "var_left": "CUDA_VISIBLE_DEVICES" in os.environ,
       "health": app.health()["cuda_available"], "auto": str(trainer._device("auto"))}
try:
    trainer._device("cuda")  # only a device object: nothing reaches the GPU even if this broke
    out["refused"] = ""
except ValueError as exc:
    out["refused"] = str(exc)
m = torch.nn.Linear(4, 2)
opt = torch.optim.Adam(m.parameters(), lr=0.01)
for _ in range(3):  # the first backward pass is what started the hidden driver
    opt.zero_grad()
    m(torch.randn(8, 4)).sum().backward()
    opt.step()
out["torch_cuda_initialized"] = torch.cuda.is_initialized()
out["driver"] = None
if sys.platform == "win32":
    try:
        cu = ctypes.WinDLL("nvcuda.dll")
    except OSError:
        cu = None  # no NVIDIA driver here
    if cu is not None:
        ctx, dev, flags, active = ctypes.c_void_p(), ctypes.c_int(), ctypes.c_uint(), ctypes.c_int()
        started = cu.cuCtxGetCurrent(ctypes.byref(ctx)) == 0  # 3 = not initialized (it stays so when hidden)
        has_ctx = None
        if started and cu.cuDeviceGet(ctypes.byref(dev), 0) == 0:
            if cu.cuDevicePrimaryCtxGetState(dev, ctypes.byref(flags), ctypes.byref(active)) == 0:
                has_ctx = bool(active.value)
        out["driver"] = {"started": started, "context": has_ctx}
print(json.dumps(out))
'''


def test_hidden_gpus_stay_unused_and_never_crash():
    # 26.11: the demo backend, started with CUDA_VISIBLE_DEVICES=-1, died (an access violation in
    # the NVIDIA driver's own thread) a minute or so after torch first started the driver — in
    # /health, and in the first backward pass even on the CPU. Hidden GPUs now stay unused by the
    # app, and on Windows the variable is removed before the driver starts: the driver then starts
    # normally, and CPU training opens no CUDA context (no video memory taken).
    import subprocess

    from mlconstructor.gpu import hides_every_gpu

    for value, hidden in [(None, False), ("-1", True), ("", True), (" -1 ", True), ("none", True),
                          ("-1,0", True), ("0", False), ("1,2", False), ("0,-1", False),
                          ("GPU-5c1e2a", False), ("MIG-1", False)]:
        assert hides_every_gpu(value) is hidden, (value, hidden)
    backend = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", PYTHONIOENCODING="utf-8")
    env.pop("PYTORCH_NVML_BASED_CUDA_CHECK", None)
    proc = subprocess.run([sys.executable, "-c", _HIDDEN_GPU_PROBE], cwd=backend, env=env, stdin=subprocess.DEVNULL,
                          capture_output=True, text=True, encoding="utf-8", timeout=180)
    assert proc.returncode == 0, proc.stderr[-2000:]
    out = json.loads(proc.stdout.strip().splitlines()[-1])
    assert out["hidden"] and out["health"] is False and out["auto"] == "cpu", out
    assert "CUDA_VISIBLE_DEVICES='-1'" in out["refused"], out["refused"]
    assert out["torch_cuda_initialized"] is False, out
    if sys.platform == "win32":
        assert out["var_left"] is False and "hides every GPU" in proc.stderr, out  # removed, and said so
        driver = out["driver"]
        if driver and driver["started"]:
            assert driver["context"] is False, driver  # the driver runs, the card stays free
    else:
        assert out["var_left"] is True, out  # elsewhere the variable is left as it was
    print(f"[gpu] hidden GPUs: /health no, 'cuda' refused, auto -> cpu; driver {out['driver']} "
          "(on Windows the variable is removed before the driver starts — no crash, no CUDA context)")


# --------------------------------------------------------------------------- #
# Stage 19 — flagships for images, 3D, sound and vision: several inputs, layers
# with named inputs, real sizes to the parameter, minis that run once.
# --------------------------------------------------------------------------- #
from mlconstructor.vision_flagships import VISION_FLAGSHIPS, flux_spec  # noqa: E402
from mlconstructor.vision_flagships import mini_spec as vision_mini  # noqa: E402
from mlconstructor.vision_flagships import real_spec as vision_real  # noqa: E402

_VISION_OUT = {"vit": [10], "clip": [1], "stable_diffusion": [3, 32, 32], "dit": [8, 8, 8], "flux": [16, 16],
               "triposr": [256, 4], "whisper": [16, 64]}


def _vfam(fid: str) -> dict:
    return next(f for f in VISION_FLAGSHIPS if f["id"] == fid)


def test_vision_real_sizes_match_published():
    for fam in VISION_FLAGSHIPS:
        _m, res = mlc.build_model(GraphSpec.model_validate(vision_real(fam)), meta=True)
        assert res.total_params == fam["official"], (fam["id"], res.total_params, fam["official"])
    _m, sd = mlc.build_model(GraphSpec.model_validate(vision_real(_vfam("stable_diffusion"))), meta=True)
    parts = {s.id: s.num_params for s in sd.layers}
    want = _vfam("stable_diffusion")["parts"]
    assert parts["unet"] == want["unet"] == 859_520_964, parts["unet"]
    assert parts["vae_encoder"] + parts["vae_decoder"] == want["vae"], parts
    assert sum(parts[k] for k in ("tokens", "positions", "text_layers", "text_norm")) == want["text"], parts
    # FLUX.1 [dev] = [schnell] + the guidance embedder: both match the Hub to the parameter
    _m, dev = mlc.build_model(GraphSpec.model_validate(flux_spec({**_vfam("flux")["real"], "guidance": True})),
                              meta=True)
    assert dev.total_params == 11_901_408_320, dev.total_params
    # TripoSR has no published count: its checkpoint (1,677,246,742 bytes of 32-bit numbers) holds the graph's
    # weights plus DINO's unused pooler (590,592) and a little file structure
    stored = (_vfam("triposr")["official"] + 590_592) * 4
    assert 0 < 1_677_246_742 - stored < 200_000, 1_677_246_742 - stored
    print("[stage19] real sizes: ViT, CLIP, Stable Diffusion (U-Net, text, VAE), DiT, FLUX (schnell + dev), "
          "TripoSR, Whisper — to the parameter")


def test_vision_minis_run_once():
    for fam in VISION_FLAGSHIPS:
        spec = GraphSpec.model_validate(vision_mini(fam))
        r = mlc.run_once(spec)
        assert r.output_shape == _VISION_OUT[fam["id"]] and r.finite, (fam["id"], r)
        assert r.total_params < 2_000_000 and r.ms >= 0, r
        again = mlc.run_once(spec)
        assert again.sample == r.sample, "the same seed must give the same numbers"
    kinds = {i.name: i.kind for i in mlc.run_once(GraphSpec.model_validate(vision_mini(_vfam("stable_diffusion")))).inputs}
    assert kinds == {"image": "noise", "noise": "noise", "timestep": "timestep", "text": "tokens"}, kinds
    kinds = {i.name: i.kind for i in mlc.run_once(GraphSpec.model_validate(vision_mini(_vfam("dit")))).inputs}
    assert kinds["class"] == "tokens" and kinds["timestep"] == "timestep", kinds
    model, build = mlc.build_model(GraphSpec.model_validate(vision_mini(_vfam("clip"))), seed=0)
    assert [i.name for i in build.inputs] == ["image", "text"], build.inputs
    try:
        model(torch.randn(2, 3, 32, 32))
        raise AssertionError("one input for a two-input model must be refused")
    except TypeError as exc:
        assert "2 input" in str(exc), exc
    print("[stage19] every mini runs a forward pass on random inputs (token ids, timesteps, noise), repeatably")


def test_vision_minis_export_exactly():
    for fam in VISION_FLAGSHIPS:
        spec = GraphSpec.model_validate(vision_mini(fam))
        code = mlc.generate_pytorch(spec)
        assert "mlconstructor" not in code, fam["id"]
        ns: dict = {"__name__": "exported"}
        exec(compile(code, f"<{fam['id']}>", "exec"), ns)
        exported = ns["Model"]().eval()
        model, build = mlc.build_model(spec, seed=0)
        model.eval()
        sd, esd = model.state_dict(), exported.state_dict()
        assert [tuple(v.shape) for v in sd.values()] == [tuple(v.shape) for v in esd.values()], fam["id"]
        exported.load_state_dict(dict(zip(esd.keys(), sd.values())))
        g = torch.Generator().manual_seed(3)
        xs = [torch.randn(2, *i.shape, generator=g) for i in build.inputs]
        with torch.no_grad():
            assert torch.allclose(model(*xs), exported(*xs), atol=1e-5), fam["id"]
        if fam["id"] == "vit":
            assert "def main():" in code and "OPTIMIZER" in code  # one input, class scores: it trains
        else:
            assert "def random_inputs" in code and "INPUTS = [" in code, fam["id"]
            assert tuple(ns["main"]()(*ns["random_inputs"]()).shape[1:]) == tuple(_VISION_OUT[fam["id"]])
    code = mlc.generate_pytorch(GraphSpec.model_validate(vision_mini(_vfam("stable_diffusion"))))
    assert "def forward(self, image, noise, timestep, text):" in code, code[:200]
    print("[stage19] every mini exports to plain PyTorch that computes exactly what the app computes")


def test_ported_layers_wire_and_explain():
    base = vision_mini(_vfam("stable_diffusion"))
    # the U-Net with its text input unplugged: a plain-words error naming every input
    spec = json.loads(json.dumps(base))
    spec["edges"] = [e for e in spec["edges"] if e != ["text_norm", "unet"]]
    spec["nodes"] = [n for n in spec["nodes"] if n["id"] not in ("text", "tokens", "positions", "text_layers",
                                                                   "text_norm")]
    spec["edges"] = [e for e in spec["edges"] if all(x in {n["id"] for n in spec["nodes"]} for x in e)]
    try:
        mlc.build_model(GraphSpec.model_validate(spec), meta=True)
        raise AssertionError("a U-Net with two of its three inputs must be refused")
    except ShapeError as exc:
        msg = str(exc)
        assert "takes 3 inputs" in msg and "“context”" in msg and exc.node_id == "unet", msg
        assert exc.hint and "latent → timestep → context" in exc.hint, exc.hint
    # the order of the connections decides the inputs: the text first is explained, not crashed
    spec = json.loads(json.dumps(base))
    i, j = spec["edges"].index(["add_noise", "unet"]), spec["edges"].index(["text_norm", "unet"])
    spec["edges"][i], spec["edges"][j] = spec["edges"][j], spec["edges"][i]
    plan = mlc.builder.plan_graph(GraphSpec.model_validate(spec), tolerant=True)
    assert plan.errors and any("latent" in str(e) for e in plan.errors), [str(e) for e in plan.errors]
    # a latent the U-Net cannot halve
    spec = json.loads(json.dumps(base))
    for n in spec["nodes"]:
        if n["id"] == "image":
            n["params"]["shape"] = [3, 30, 30]  # the VAE halves it to 15×15 …
        if n["id"] == "noise":
            n["params"]["shape"] = [4, 15, 15]
    try:
        mlc.build_model(GraphSpec.model_validate(spec), meta=True)
        raise AssertionError("… which the U-Net cannot halve again")
    except ShapeError as exc:
        assert "must divide by 2" in str(exc), exc
    # every connection into a several-input layer says which input it feeds
    _m, res = mlc.build_model(GraphSpec.model_validate(base), meta=True)
    ports = {(e.source, e.target): e.port for e in res.edges}
    assert ports[("timestep", "unet")] == "timestep" and ports[("add_noise", "predict_clean")] == "noisy latent"
    assert ports[("unet", "predict_clean")] == "predicted noise" and ports[("image", "vae_encoder")] is None
    label = next(e.label for e in res.edges if (e.source, e.target) == ("text_norm", "unet"))
    assert label == "context", label
    # a block whose inner layers read a condition takes it as its own second input
    dit = vision_mini(_vfam("dit"))
    blocks = mlc.get_layer_cls("Repeat")("blocks", next(n for n in dit["nodes"] if n["id"] == "blocks")["params"])
    assert blocks.input_ports() == ("tokens", "condition"), blocks.input_ports()
    spec = json.loads(json.dumps(dit))
    spec["edges"].remove(["condition", "blocks"])
    try:
        mlc.build_model(GraphSpec.model_validate(spec), meta=True)
        raise AssertionError("a DiT block without its condition must be refused")
    except ShapeError as exc:
        assert "takes 2 inputs" in str(exc) and exc.node_id == "blocks", exc
    # the connection inspector knows which input an edge feeds
    opts = mlc.connection_options(GraphSpec.model_validate(base), "timestep", "unet")
    assert opts.problem is None and opts.auto_transform == "none", opts
    assert any(o.transform == "none" and o.fits for o in opts.options), opts.options
    # CLIP's two embeddings must agree in size
    clip = vision_mini(_vfam("clip"))
    for n in clip["nodes"]:
        if n["id"] == "text_proj":
            n["params"]["out_features"] = 24
    try:
        mlc.build_model(GraphSpec.model_validate(clip), meta=True)
        raise AssertionError("embeddings of different sizes must be refused")
    except ShapeError as exc:
        assert "same size" in str(exc), exc
    print("[stage19] several-input layers: inputs in connection order, named on the wires, clear errors")


def test_new_generic_layers():
    def build(nodes, edges, meta=False):
        return mlc.build_model(GraphSpec.model_validate({"nodes": nodes, "edges": edges}), meta=meta)

    def shapes(res):
        return {s.id: (s.out_shape, s.num_params) for s in res.layers}

    _m, r = build([{"id": "in", "type": "Input", "params": {"shape": [16, 64]}},
                   {"id": "c1", "type": "Conv1d", "params": {"out_channels": 32, "kernel_size": 3, "stride": 2,
                                                             "padding": 1}},
                   {"id": "tr", "type": "Transpose", "params": {}},
                   {"id": "sl", "type": "SliceTokens", "params": {"start": 4, "length": 8}},
                   {"id": "lin", "type": "Linear", "params": {"out_features": 10, "per_token": True}},
                   {"id": "ln", "type": "LayerNorm", "params": {"last_axis": True}},
                   {"id": "out", "type": "Output", "params": {"any_shape": True}}],
                  [["in", "c1"], ["c1", "tr"], ["tr", "sl"], ["sl", "lin"], ["lin", "ln"], ["ln", "out"]])
    s = shapes(r)
    assert s["c1"] == ([32, 32], 16 * 32 * 3 + 32) and s["tr"][0] == [32, 32] and s["sl"][0] == [8, 32], s
    assert s["lin"] == ([8, 10], 32 * 10 + 10) and s["ln"] == ([8, 10], 20) and s["out"][0] == [8, 10], s
    _m, r = build([{"id": "in", "type": "Input", "params": {"shape": [2, 4, 8, 8]}},
                   {"id": "c3", "type": "Conv3d", "params": {"out_channels": 3, "kernel_size": 3, "padding": 1}},
                   {"id": "out", "type": "Output", "params": {"any_shape": True}}], [["in", "c3"], ["c3", "out"]])
    assert shapes(r)["c3"] == ([3, 4, 8, 8], 2 * 3 * 27 + 3), shapes(r)
    _m, r = build([{"id": "in", "type": "Input", "params": {"shape": [3, 8, 8]}},
                   {"id": "up", "type": "Upsample", "params": {"scale": 2}},
                   {"id": "act", "type": "SiLU", "params": {}},
                   {"id": "out", "type": "Output", "params": {"any_shape": True}}],
                  [["in", "up"], ["up", "act"], ["act", "out"]])
    assert shapes(r)["up"] == ([3, 16, 16], 0), shapes(r)
    # what was there before keeps its meaning: a plain Linear still takes a flat vector (auto-flattened),
    # a plain LayerNorm still normalizes the whole example
    _m, r = build([{"id": "in", "type": "Input", "params": {"shape": [4, 8]}},
                   {"id": "ln", "type": "LayerNorm", "params": {}},
                   {"id": "lin", "type": "Linear", "params": {"out_features": 5}},
                   {"id": "out", "type": "Output", "params": {}}], [["in", "ln"], ["ln", "lin"], ["lin", "out"]])
    s = shapes(r)
    assert s["ln"] == ([4, 8], 64) and s["lin"] == ([5], 32 * 5 + 5), s
    # fixed tables are frozen and filled; learned ones learn
    pe = mlc.gen_modules.PositionEmbedding(10, 8, "sinusoidal")
    assert not pe.weight.requires_grad and float(pe.weight.abs().sum()) > 0
    assert mlc.gen_modules.PositionEmbedding(10, 8, "learned").weight.requires_grad
    patches = mlc.gen_modules.PatchEmbed(4, 16, 2, 4, position="sincos")
    assert not patches.pos.requires_grad and float(patches.pos.abs().sum()) > 0
    try:
        build([{"id": "t", "type": "Input", "params": {"shape": [2]}},
               {"id": "emb", "type": "TimestepEmbedding", "params": {"dim": 8}},
               {"id": "out", "type": "Output", "params": {}}], [["t", "emb"], ["emb", "out"]])
        raise AssertionError("a timestep is one number")
    except ShapeError as exc:
        assert "one number" in str(exc), exc
    print("[stage19] new layers: Conv1d, Conv3d, Upsample, SiLU, Transpose, Slice tokens, per-token Linear, "
          "per-token LayerNorm, any-shape Output; the old meanings unchanged")


def test_vit_mini_trains():
    spec = GraphSpec.model_validate(vision_mini(_vfam("vit")))
    assert spec.train.dataset == "mnist"  # the library entry learns real digits
    spec.train.dataset, spec.train.samples, spec.train.epochs = "blobs", 600, 3  # offline here
    model, _b = mlc.build_model(spec, seed=0)
    res = mlc.train_model(model, (1, 28, 28), spec.train)
    assert res.final_val_accuracy is not None and res.final_val_accuracy >= 0.9, res.final_val_accuracy
    print(f"[stage19] ViT (mini) trains: {res.final_accuracy:.2f} on training rows, "
          f"{res.final_val_accuracy:.2f} on new data")


def test_generative_blocks_behave():
    G = mlc.gen_modules
    torch.manual_seed(0)
    # adding noise and predicting the clean latent undo each other
    x0, eps = torch.randn(3, 4, 6, 6), torch.randn(3, 4, 6, 6)
    t = torch.tensor([[0.0], [500.0], [999.0]])
    noisy = G.AddNoise()(x0, eps, t)
    assert not torch.allclose(noisy, x0) and torch.allclose(G.PredictClean()(noisy, eps, t), x0, atol=1e-4)
    assert float((G.AddNoise()(x0, eps, torch.zeros(3, 1)) - x0).abs().mean()) < 0.05  # step 0 is almost clean
    # unpatchify is the inverse of cutting an image into patches (DiT's order)
    img = torch.randn(2, 3, 8, 8)
    p, g = 2, 4
    tokens = img.reshape(2, 3, g, p, g, p).permute(0, 2, 4, 3, 5, 1).reshape(2, g * g, p * p * 3)
    assert torch.equal(G.Unpatchify(p, 3)(tokens), img)
    # the triplane is read on the xy, xz and yz planes, in that order: on each plane the first coordinate runs
    # along the width, the second along the height. Every plane holds width + 10 * height (cell centres), so any
    # swapped plane or axis shows.
    centres = -0.875 + 0.25 * torch.arange(8.0)
    planes = (centres[None, :] + 10 * centres[:, None]).expand(1, 3, 1, 8, 8).clone()
    pts = torch.tensor([[[0.5, -0.3, 0.7], [-0.5, 0.2, -0.6]]])
    f = G.TriplaneSample(radius=1.0)(planes, pts)
    x, y, z = pts[0, :, 0], pts[0, :, 1], pts[0, :, 2]
    assert f.shape == (1, 2, 3), f.shape
    assert torch.allclose(f[0], torch.stack([x + 10 * y, x + 10 * z, y + 10 * z], dim=1), atol=1e-4), f
    # causal attention: an early token does not see later ones
    att = G.AttentionBlock(16, 4, causal=True).eval()
    a = torch.randn(1, 6, 16)
    b = a.clone()
    b[:, 4:] += torch.randn(1, 2, 16)  # (a constant shift would vanish in the LayerNorm)
    with torch.no_grad():
        assert torch.allclose(att(a)[:, :4], att(b)[:, :4], atol=1e-6) and not torch.allclose(att(a), att(b))
    # cross-attention reads its context
    cross = G.CrossAttentionBlock(16, 8, 4).eval()
    with torch.no_grad():
        assert not torch.allclose(cross(a, torch.randn(1, 5, 8)), cross(a, torch.randn(1, 5, 8)))
    # a fresh DiT block starts as the identity (adaLN-Zero), and the condition steers it once trained
    blk = G.DiTBlock(16, 8, 4)
    toks, cond = torch.randn(2, 5, 16), torch.randn(2, 8)
    with torch.no_grad():
        assert torch.equal(blk(toks, cond), toks)
        blk.adaLN.weight.normal_()
        assert not torch.allclose(blk(toks, cond), blk(toks, cond + 1.0))
    print("[stage19] blocks behave: noise round trip, unpatchify inverts patches, triplane axes, causal and "
          "cross-attention, DiT starts as the identity")


def test_stage19_http():
    st, health = _asgi("GET", "/health")
    assert st == 200 and health["api"] == mlc.API_LEVEL >= 19, health
    st, lib = _asgi("GET", "/architectures")
    minis = {a["id"]: a for a in lib if a.get("scale") == "mini"}
    assert {f["id"] for f in VISION_FLAGSHIPS} <= set(minis), sorted(minis)
    sd = minis["stable_diffusion"]
    assert sd["real_id"] == "stable_diffusion_real" and sd["real_params"] == 1_066_235_307, sd
    assert sd["hf_url"] == "https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5", sd
    st, real = _asgi("GET", "/architectures/whisper_real")
    assert st == 200 and sum(1 for n in real["nodes"] if n["type"] == "Input") == 2, real
    st, b = _post("/build", vision_mini(_vfam("stable_diffusion")))
    assert st == 200 and b["runnable"] and not b["trainable"] and "4 inputs" in b["train_note"], b
    assert [i["name"] for i in b["inputs"]] == ["image", "noise", "timestep", "text"], b["inputs"]
    st, b = _post("/build", vision_real(_vfam("stable_diffusion")))
    assert st == 200 and not b["runnable"] and not b["trainable"] and b["train_note"] is None, b
    st, b = _post("/build", vision_mini(_vfam("vit")))
    assert st == 200 and b["trainable"] and b["runnable"] and b["train_note"] is None, b
    st, r = _post("/run", vision_mini(_vfam("dit")))
    assert st == 200 and r["output_shape"] == [8, 8, 8] and len(r["inputs"]) == 3, r
    st, r = _post("/run", vision_real(_vfam("flux")))
    assert st == 422 and "too big" in r["detail"], r
    st, r = _post("/train", vision_mini(_vfam("clip")))
    assert st == 422 and "2 inputs" in r["detail"], r
    st, r = _post("/data/preview", vision_mini(_vfam("whisper")))
    assert st == 422 and "2 inputs" in r["detail"], r
    print("[stage19] HTTP: /health api 19; library with real sizes; /build says runnable / trainable and why; "
          "/run runs once; training a several-input network is explained")

# --------------------------------------------------------------------------- #
# Stage 20 — teach it to generate: reconstruction (autoencoder, VAE) and
# denoising diffusion, a sampler, the gallery, Draw, the export.
# --------------------------------------------------------------------------- #
from mlconstructor import generative as GENR  # noqa: E402


def _tiny_vae(kl_weight: float = 1.0) -> dict:
    ids = ["image", "code", "sample", "back", "out"]
    return {
        "nodes": [
            {"id": "image", "type": "Input", "params": {"shape": [1, 8, 8], "name": "image"}},
            {"id": "code", "type": "Linear", "params": {"out_features": 16}},
            {"id": "sample", "type": "Reparameterize", "params": {"kl_weight": kl_weight}},
            {"id": "back", "type": "Linear", "params": {"out_features": 64}},
            {"id": "out", "type": "Output", "params": {"any_shape": True}},
        ],
        "edges": [[a, b] for a, b in zip(ids, ids[1:])],
        "edge_settings": [{"source": "back", "target": "out", "transform": "to_image",
                           "params": {"channels": 1, "height": 8, "width": 8}}],
        "train": {"dataset": "blobs", "epochs": 3, "lr": 0.01, "batch_size": 32, "samples": 320, "seed": 0,
                  "sample_steps": 5},
    }


def _tiny_diffusion(rows: int = 11) -> dict:
    return {
        "nodes": [
            {"id": "noisy", "type": "Input", "params": {"shape": [1, 8, 8], "name": "noisy image"}},
            {"id": "timestep", "type": "Input", "params": {"shape": [1], "name": "timestep"}},
            {"id": "label", "type": "Input", "params": {"shape": [1], "name": "class"}},
            {"id": "label_emb", "type": "Embedding", "params": {"num_embeddings": rows, "embedding_dim": 16}},
            {"id": "unet", "type": "UNet2D", "params": {"out_channels": 1, "block_channels": [8, 16],
                                                        "layers_per_block": 1, "attention_levels": [0, 1],
                                                        "heads": 2, "groups": 4}},
            {"id": "out", "type": "Output", "params": {"any_shape": True}},
        ],
        "edges": [["label", "label_emb"], ["noisy", "unet"], ["timestep", "unet"], ["label_emb", "unet"],
                  ["unet", "out"]],
        "train": {"dataset": "blobs", "epochs": 3, "lr": 0.005, "batch_size": 32, "samples": 320, "seed": 0,
                  "sample_steps": 5},
    }


def _post_raw_stream(path: str, obj) -> tuple[int, str]:
    """POST over raw ASGI and return the streamed body as text (the client stays connected)."""
    import asyncio

    from app import app as asgi_app

    body = json.dumps(obj).encode()
    scope = {
        "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "POST",
        "scheme": "http", "path": path, "raw_path": path.encode(), "root_path": "", "query_string": b"",
        "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())],
        "client": ("127.0.0.1", 50000), "server": ("127.0.0.1", 8050),
    }
    state = {"sent": False}
    out = {"status": 0, "body": b""}

    async def receive():
        if not state["sent"]:
            state["sent"] = True
            return {"type": "http.request", "body": body, "more_body": False}
        await asyncio.Event().wait()  # never disconnects: the stream runs to its end

    async def send(message):
        if message["type"] == "http.response.start":
            out["status"] = message["status"]
        elif message["type"] == "http.response.body":
            out["body"] += message.get("body", b"")

    asyncio.run(asgi_app(scope, receive, send))
    return out["status"], out["body"].decode("utf-8")


def _train_events(spec: GraphSpec):
    model, build = mlc.build_model(spec, seed=spec.train.seed)
    events = list(mlc.train_iter(model, tuple(build.inputs[0].shape), spec.train))
    return model, build, events, events[-1]["result"]


def test_task_is_chosen_from_the_graph():
    def plan(raw):
        spec = GraphSpec.model_validate(raw)
        return mlc.build_model(spec, meta=True)[0].task_plan

    assert plan(get_architecture("mlp").model_dump()).task == "classification"
    p = plan(get_architecture("digit_vae").model_dump())
    assert p.task == "reconstruction" and p.vae and p.sigmoid_out, p
    p = plan(get_architecture("digit_diffusion").model_dump())
    assert (p.task, p.image_input, p.timestep_input, p.class_input, p.class_rows) == \
        ("diffusion", "noisy", "timestep", "digit", 11), p
    assert plan(_tiny_vae()).task == "reconstruction" and plan(_tiny_diffusion()).task == "diffusion"
    # a pipeline that is not a denoiser (Stable Diffusion's one-step graph) is explained, not trained
    sd = plan(vision_mini(_vfam("stable_diffusion")))
    assert sd.task is None and "takes 4 inputs" in sd.reason and "diffusion" in sd.reason, sd.reason
    # an output of another shape cannot reconstruct its input
    raw = _tiny_vae()
    raw["edge_settings"][0]["params"] = {"channels": 1, "height": 4, "width": 16}
    p = plan(raw)
    assert p.task is None and "input's shape" in p.reason, p.reason
    # asking for classification of a picture-shaped output: a clear no
    raw = _tiny_vae()
    raw["train"]["task"] = "classification"
    assert plan(raw).task is None and "Any shape" in plan(raw).reason
    st, b = _post("/build", get_architecture("digit_diffusion").model_dump())
    assert st == 200 and b["task"] == "diffusion" and b["trainable"] and b["train_note"] is None, b
    print("[stage20] the task comes from the graph: classification, reconstruction (VAE) or diffusion — "
          "or a plain-words reason")


def test_generative_math():
    alphas = GENR.noise_schedule(1000)
    assert alphas.shape == (1000,) and bool((alphas[1:] < alphas[:-1]).all()) and 0 < float(alphas[-1]) < 0.01
    # a perfect noise predictor: DDIM gives back the very picture
    x0 = torch.rand(3, 1, 6, 6) * 2 - 1

    def perfect(x, t):
        a = alphas[t.view(-1).long()].view(-1, 1, 1, 1)
        return (x - a.sqrt() * x0) / (1 - a).sqrt()

    out = GENR.ddim_sample(perfect, (3, 1, 6, 6), alphas, steps=20, generator=torch.Generator().manual_seed(0))
    assert torch.allclose(out, x0, atol=1e-4), float((out - x0).abs().max())
    t, noise, xt = GENR.noisy_batch(x0, alphas, torch.Generator().manual_seed(1))
    a = alphas[t].view(-1, 1, 1, 1)
    assert torch.allclose(xt, a.sqrt() * x0 + (1 - a).sqrt() * noise)
    # the VAE sampling layer: a sample while training, the mean otherwise, noise from the prior; its KL
    rep = mlc.gen_modules.Reparameterize(kl_weight=2.0)
    h = torch.cat([torch.zeros(4, 3), torch.zeros(4, 3)], dim=1)
    rep.eval()
    assert torch.equal(rep(h), torch.zeros(4, 3)) and float(rep.kl) == 0.0
    h2 = torch.cat([torch.ones(4, 3), torch.zeros(4, 3)], dim=1)
    rep(h2)
    assert abs(float(rep.kl) - 2.0 * 0.5 * 3) < 1e-5  # KL(N(1, 1) || N(0, 1)) = 1/2 per number, ×3, × weight 2
    rep.train()
    assert not torch.equal(rep(h), torch.zeros(4, 3))
    rep.from_prior = True
    assert rep(h2).shape == (4, 3) and not torch.equal(rep(h2), torch.ones(4, 3))
    assert torch.equal(GENR.kl_total(torch.nn.Sequential(rep)), rep.kl) and GENR.kl_total(torch.nn.Linear(2, 2)) == 0.0
    assert float(GENR.recon_loss(torch.full((2, 3), 0.5), torch.ones(2, 3), "bce")) == pytest_approx(0.6931, 1e-3)
    # classifier-free guidance: 1 = the class alone; more pushes past it, away from the class-free guess
    c, f = torch.full((2,), 3.0), torch.full((2,), 1.0)
    assert torch.equal(GENR.guide(c, f, 1.0), c) and torch.equal(GENR.guide(c, f, 0.0), f)
    assert torch.equal(GENR.guide(c, f, 2.0), torch.full((2,), 5.0))
    # gallery pictures: 0…1 -> bytes, channels last
    items = GENR.image_items(torch.full((2, 1, 3, 4), 0.5), ["a", "b"])
    raw = base64.b64decode(items[0]["data"])
    assert [(i["w"], i["h"], i["c"], i["label"]) for i in items] == [(4, 3, 1, "a"), (4, 3, 1, "b")]
    assert len(raw) == 12 and set(raw) == {128}
    rgb = GENR.image_items(torch.stack([torch.zeros(2, 2), torch.ones(2, 2), torch.zeros(2, 2)]).unsqueeze(0), [])
    assert base64.b64decode(rgb[0]["data"])[:3] == bytes([0, 255, 0])
    # the learning rate falls from 1 to a tenth; the averaged weights swap in and back
    assert GENR.lr_factor(0, 100) == 1.0 and abs(GENR.lr_factor(100, 100) - 0.1) < 1e-9
    assert GENR.lr_factor(50, 100) < 1.0 and GENR.ema_decay(100) == 0.99 and GENR.ema_decay(10**6) == 0.999
    net = torch.nn.Linear(2, 2)
    ema = GENR.EMA(net, 0.5)
    before = net.weight.detach().clone()
    with torch.no_grad():
        net.weight.add_(1.0)
    ema.update(net)
    assert torch.allclose(ema.shadow[0], before + 0.5)
    ema.swap(net)
    assert torch.allclose(net.weight, before + 0.5)
    ema.swap(net)
    assert torch.allclose(net.weight, before + 1.0)
    print("[stage20] the math: schedule, noisy pictures, DDIM (a perfect predictor gives the picture back), "
          "VAE sampling and its KL, losses, the learning-rate curve, averaged weights")


def pytest_approx(v: float, tol: float):
    class _A:
        def __eq__(self, other):
            return abs(float(other) - v) <= tol
    return _A()


def test_vae_learns_and_draws():
    spec = GraphSpec.model_validate(_tiny_vae())
    model, build, events, res = _train_events(spec)
    epochs = [e for e in events if e["type"] == "epoch"]
    samples = [e for e in events if e["type"] == "samples"]
    assert res.task == "reconstruction" and len(epochs) == 3 and len(samples) == 3, [e["type"] for e in events]
    assert epochs[-1]["val_loss"] < epochs[0]["val_loss"], [e["val_loss"] for e in epochs]
    assert all(e["acc"] is None for e in epochs) and res.final_kl and res.final_kl > 0 and res.final_recon > 0
    labels = [g.label for g in res.gallery]
    assert labels == ["original"] * 8 + ["reconstruction"] * 8 + ["new"] * 8, labels
    assert res.draw_free and res.draw_classes == 0 and "reconstruction error" in res.loss_name and "KL" in res.loss_name
    assert res.final_loss == epochs[-1]["loss"]  # no averaged weights for a VAE: the last epoch's network
    res = mlc.save_trained(model, (1, 8, 8), spec.train, res)
    d1 = mlc.draw(spec, res.run_id, count=5, seed=3)
    d2 = mlc.draw(spec, res.run_id, count=5, seed=3)
    assert [i.label for i in d1.images] == ["new"] * 5 and [i.data for i in d1.images] == [i.data for i in d2.images]
    assert (d1.images[0].w, d1.images[0].h, d1.images[0].c) == (8, 8, 1)
    t = mlc.test_run(spec, res.run_id)
    assert t.task == "reconstruction" and t.same_split is True and t.loss > 0 and t.val_loss is not None, t
    # without the KL (weight 0) it is a plain autoencoder's loss: no KL term at all
    spec0 = GraphSpec.model_validate(_tiny_vae(kl_weight=0.0))
    _m, _b, _e, res0 = _train_events(spec0)
    assert res0.final_kl == 0.0, res0.final_kl
    print(f"[stage20] a VAE learns to reconstruct ({epochs[0]['val_loss']:.3f} → {epochs[-1]['val_loss']:.3f}), "
          "fills the gallery every epoch and draws new pictures, repeatably")


def test_diffusion_learns_and_draws():
    spec = GraphSpec.model_validate(_tiny_diffusion())
    model, build, events, res = _train_events(spec)
    epochs = [e for e in events if e["type"] == "epoch"]
    assert res.task == "diffusion" and len([e for e in events if e["type"] == "samples"]) == 3
    assert epochs[-1]["val_loss"] < epochs[0]["val_loss"], [e["val_loss"] for e in epochs]
    assert [g.label for g in res.gallery] == [str(i) for i in range(10)] and res.draw_classes == 10 and res.draw_free
    assert res.final_val_loss is not None and res.final_val_accuracy is None and res.acc_curve == []
    assert res.final_loss != epochs[-1]["loss"]  # it draws (and is kept) with its averaged weights
    from mlconstructor.trainer import _Gen

    class _Spy(torch.nn.Module):
        def forward(self, *xs):
            seen.append(xs[2].view(-1).clone())
            return torch.zeros_like(xs[0])

    g = _Gen(model, model.task_plan, spec.train, torch.device("cpu"))
    g.model = _Spy()
    seen: list = []
    g.loss(g.X, g.y, torch.Generator().manual_seed(0), train=True)
    dropped = float((seen[0] == 10).float().mean())
    assert 0.05 < dropped < 0.16 and bool((seen[0][seen[0] != 10] == g.y[seen[0] != 10].float()).all()), dropped
    seen.clear()
    g.loss(g.X, g.y, torch.Generator().manual_seed(0), train=False)
    assert not bool((seen[0] == 10).any())  # measuring never drops a label
    res = mlc.save_trained(model, (1, 8, 8), spec.train, res)
    d = mlc.draw(spec, res.run_id, count=4, label=3, steps=8, guidance=3.0, seed=1)
    assert [i.label for i in d.images] == ["3"] * 4 and d.task == "diffusion"
    again = mlc.draw(spec, res.run_id, count=4, label=3, steps=8, guidance=3.0, seed=1)
    other = mlc.draw(spec, res.run_id, count=4, label=7, steps=8, guidance=3.0, seed=1)
    assert [i.data for i in d.images] == [i.data for i in again.images]
    assert [i.data for i in d.images] != [i.data for i in other.images]  # the class steers the picture
    try:
        mlc.draw(spec, res.run_id, count=2, label=12)
        raise AssertionError("a class out of range must be refused")
    except ValueError as exc:
        assert "between 0 and 9" in str(exc), exc
    t = mlc.test_run(spec, res.run_id)
    assert t.task == "diffusion" and t.loss > 0 and t.same_split is True, t
    # a class embedding without a spare row: no guidance, still trains (labels drawn at random)
    spec10 = GraphSpec.model_validate(_tiny_diffusion(rows=10))
    _m, _b, _e, res10 = _train_events(spec10)
    assert res10.draw_classes == 10 and not res10.draw_free
    # too few rows for the data's classes: a clear message
    try:
        _train_events(GraphSpec.model_validate(_tiny_diffusion(rows=5)))
        raise AssertionError("5 class rows for 10 classes must be refused")
    except ValueError as exc:
        assert "at least 10" in str(exc), exc
    print(f"[stage20] a diffusion model learns ({epochs[0]['val_loss']:.3f} → {epochs[-1]['val_loss']:.3f}) "
          "and draws the class it is asked for, repeatably, with guidance")


def test_generative_export_trains_like_the_app():
    import contextlib
    import io
    import re as _re

    for raw in (_tiny_vae(), _tiny_diffusion()):
        spec = GraphSpec.model_validate(raw)
        _model, _build, events, _res = _train_events(spec)
        app = [(round(e["loss"], 4), round(e["val_loss"], 4)) for e in events if e["type"] == "epoch"]
        code = mlc.generate_pytorch(spec)
        assert "mlconstructor" not in code and "TASK = " in code and "def draw(" in code
        ns: dict = {"__name__": "exported"}
        exec(compile(code, "exported", "exec"), ns)
        cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as tmp:
            os.chdir(tmp)
            buf = io.StringIO()
            try:
                with contextlib.redirect_stdout(buf):
                    model = ns["main"]()
                png = os.path.getsize("samples.png")
            finally:
                os.chdir(cwd)
        out = buf.getvalue()
        exported = list(zip([float(v) for v in _re.findall(r"loss ([0-9.]+)  new", out)],
                            [float(v) for v in _re.findall(r"new data ([0-9.]+)", out)]))
        assert exported == app, (raw["nodes"][1]["type"], exported, app)
        assert png > 100 and "final test on" in out
        assert sum(p.numel() for p in model.parameters()) == sum(p.numel() for p in _model.parameters())
    unit = _tiny_diffusion()
    g = torch.Generator().manual_seed(5)
    unit["train"].update(dataset="custom", custom_rows=[[round(float(v), 4) for v in torch.rand(64, generator=g)]
                                                        + [i % 10] for i in range(120)])
    spec = GraphSpec.model_validate(unit)
    _model, _build, events, _res = _train_events(spec)
    app = [(round(e["loss"], 4), round(e["val_loss"], 4)) for e in events if e["type"] == "epoch"]
    code = mlc.generate_pytorch(spec)
    assert "CUSTOM_ROWS = " in code
    ns = {"__name__": "exported"}
    exec(compile(code, "exported", "exec"), ns)
    cwd = os.getcwd()
    with tempfile.TemporaryDirectory() as tmp:
        os.chdir(tmp)
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                ns["main"]()
        finally:
            os.chdir(cwd)
    out = buf.getvalue()
    exported = list(zip([float(v) for v in _re.findall(r"loss ([0-9.]+)  new", out)],
                        [float(v) for v in _re.findall(r"new data ([0-9.]+)", out)]))
    assert exported == app, (exported, app)
    print("[stage20] the export trains a VAE and a diffusion model exactly like the app (same losses every "
          "epoch, on noise-like and on 0…1 pictures, your own rows too), then draws samples.png")


def test_mnist_export_reads_the_same_digits():
    from mlconstructor.datasets import _CACHE

    images = os.path.join(_CACHE, "mnist", "train-images-idx3-ubyte.gz")
    if not os.path.exists(images):
        print("[stage20] (skipped: MNIST is not cached here — the export would download it)")
        return
    spec = get_architecture("digit_vae")
    code = mlc.generate_pytorch(spec)
    ns: dict = {"__name__": "exported"}
    exec(compile(code, "exported", "exec"), ns)
    ns["_download"] = lambda url, dest: os.path.join(_CACHE, "mnist", os.path.basename(dest))
    X, y = ns["make_data"](500, (1, 28, 28), 10, seed=4)
    t = spec.train.model_copy(update={"samples": 500, "seed": 4})
    Xa, ya, _g = mlc.make_rows("mnist", (1, 28, 28), 10, t, torch.device("cpu"))
    assert torch.equal(X, Xa) and torch.equal(y, ya)
    print("[stage20] an exported MNIST model reads the very digits the app trains on")


def test_stage20_http():
    st, health = _asgi("GET", "/health")
    assert st == 200 and health["api"] == mlc.API_LEVEL >= 20, health
    st, lib = _asgi("GET", "/architectures")
    ids = {a["id"] for a in lib}
    assert {"digit_vae", "digit_diffusion"} <= ids, ids
    spec = _tiny_vae()
    st, body = _post_raw_stream("/train/stream", spec)
    assert st == 200, body
    kinds = [json.loads(line)["type"] for line in body.splitlines() if line.strip()]
    assert kinds.count("samples") == 3 and kinds[-1] == "done", kinds
    done = json.loads(body.splitlines()[-1])["result"]
    assert done["task"] == "reconstruction" and done["run_id"] and len(done["gallery"]) == 24, done.keys()
    st, d = _post("/generate/images", {"spec": spec, "run_id": done["run_id"], "count": 3, "seed": 2})
    assert st == 200 and [i["label"] for i in d["images"]] == ["new"] * 3, d
    st, d = _post("/generate/images", {"spec": spec, "run_id": "0123456789abcdef", "count": 3})
    assert st == 404, d
    st, d = _post("/generate/images", {"spec": get_architecture("mlp").model_dump(), "run_id": done["run_id"]})
    assert st == 422, d
    st, t = _post("/test", {"spec": spec, "run_id": done["run_id"]})
    assert st == 200 and t["task"] == "reconstruction" and t["loss"] > 0, t
    print("[stage20] HTTP: /health api 20; the library has the digit VAE and diffusion; /train/stream sends the "
          "gallery every epoch; /generate/images draws; /test measures the error")


# =========================================================================== #
# Stage 21 — clear errors with fixes
# =========================================================================== #
import ast  # noqa: E402
import pickle  # noqa: E402

from mlconstructor import error_codes as CAT  # noqa: E402
from mlconstructor import diagnostics as DG  # noqa: E402
from mlconstructor import fixes as FX  # noqa: E402
from mlconstructor.shapes import GraphError  # noqa: E402


def _g(nodes, edges, train=None, settings=None) -> GraphSpec:
    return GraphSpec.model_validate({
        "nodes": [{"id": i, "type": t, "params": p} for i, t, p in nodes],
        "edges": edges, "train": train or {}, "edge_settings": settings or []})


_I784 = ("in", "Input", {"shape": [784]})
_IMG = ("in", "Input", {"shape": [1, 28, 28]})
_OUT = ("out", "Output", {})
_LM = [("in", "Input", {"shape": [16]}), ("emb", "Embedding", {"num_embeddings": 50, "embedding_dim": 32})]
#: Stage 39 — a small denoiser (a noisy picture and its timestep in, the predicted noise out) with a PredictClean
#: before the Output; h2's 784 numbers fold back into the picture on the way to it
_DENOISER = [("noisy", "Input", {"shape": [1, 28, 28], "name": "noisy image"}), ("h1", "Linear", {"out_features": 64}),
             ("timestep", "Input", {"shape": [1], "name": "timestep"}), ("temb", "TimestepEmbedding", {"dim": 64, "freq_dim": 32}),
             ("norm", "AdaLayerNorm", {}), ("h2", "Linear", {"out_features": 784}),
             ("clean", "PredictClean", {"schedule": "linear", "beta_start": 0.0001, "beta_end": 0.02}),
             ("out", "Output", {"any_shape": True})]
_DENOISER_BODY = [["noisy", "h1"], ["timestep", "temb"], ["h1", "norm"], ["temb", "norm"], ["norm", "h2"]]
_DENOISER_EDGES = _DENOISER_BODY + [["noisy", "clean"], ["h2", "clean"], ["timestep", "clean"], ["clean", "out"]]
_FOLD_H2 = [{"source": "h2", "target": "clean", "transform": "to_image", "params": {"channels": 1, "height": 28, "width": 28}}]

#: 27.12 — a picture read as rows by an attention block, cut into patches and put together again
_PATCHED = [("in", "Input", {"shape": [3, 32, 32]}), ("att", "AttentionBlock", {"heads": 8})]
_UNPATCH = [("un", "Unpatchify", {"patch_size": 2, "channels": 1}), ("fc", "Linear", {"out_features": 10}), _OUT]
_PATCHED_EDGES = [["in", "att"], ["att", "pe"], ["pe", "un"], ["un", "fc"], ["fc", "out"]]

#: The test set of broken graphs (Stage 21's "done when"): name -> (graph, the code it must report, where:
#: the node and/or the connection). A newcomer must repair every one with the offered buttons alone.
BROKEN_GRAPHS = {
    "no_input": (_g([("fc", "Linear", {"out_features": 10}), _OUT], [["fc", "out"]]), "no_input", None, None),
    "several_outputs": (_g([_I784, ("a", "Linear", {"out_features": 10}), ("b", "Linear", {"out_features": 10}),
                            _OUT, ("out2", "Output", {})], [["in", "a"], ["a", "out"], ["in", "b"], ["b", "out2"]]),
                        "several_outputs", None, None),
    "input_has_input": (_g([_I784, ("in2", "Input", {"shape": [784]}), ("fc", "Linear", {"out_features": 10}), _OUT],
                           [["in2", "in"], ["in", "fc"], ["fc", "out"]]), "input_has_input", "in", None),
    "no_connection": (_g([_I784, ("fc1", "Linear", {"out_features": 64}), ("act", "ReLU", {}),
                          ("fc2", "Linear", {"out_features": 10}), _OUT],
                         [["in", "fc1"], ["fc1", "act"], ["fc2", "out"]]), "no_connection", "fc2", None),
    "too_many_inputs": (_g([_I784, ("a", "Linear", {"out_features": 32}), ("b", "Linear", {"out_features": 32}),
                            ("c", "Linear", {"out_features": 10}), _OUT],
                           [["in", "a"], ["in", "b"], ["a", "c"], ["b", "c"], ["c", "out"]]), "too_many_inputs", "c", None),
    "merge_needs_two": (_g([_I784, ("fc", "Linear", {"out_features": 784}), ("act", "ReLU", {}), ("sum", "Add", {}),
                            ("head", "Linear", {"out_features": 10}), _OUT],
                           [["in", "fc"], ["fc", "act"], ["act", "sum"], ["sum", "head"], ["head", "out"]]),
                        "merge_needs_two", "sum", None),
    "ports_count": (_g([("lat", "Input", {"shape": [4, 8, 8], "name": "latent"}),
                        ("t", "Input", {"shape": [1], "name": "timestep"}),
                        ("txt", "Input", {"shape": [7, 32], "name": "text"}),
                        ("unet", "UNet2D", {"block_channels": [32, 64], "layers_per_block": 1, "attention_levels": [0, 1],
                                            "heads": 4, "groups": 8, "out_channels": 4}),
                        ("out", "Output", {"any_shape": True})],
                       [["lat", "unet"], ["t", "unet"], ["unet", "out"]]), "ports_count", "unet", None),
    "port_order": (_g([("lat", "Input", {"shape": [4, 8, 8], "name": "latent"}),
                       ("t", "Input", {"shape": [1], "name": "timestep"}),
                       ("txt", "Input", {"shape": [7, 32], "name": "text"}),
                       ("unet", "UNet2D", {"block_channels": [32, 64], "layers_per_block": 1, "attention_levels": [0, 1],
                                           "heads": 4, "groups": 8, "out_channels": 4}),
                       ("out", "Output", {"any_shape": True})],
                      [["t", "unet"], ["lat", "unet"], ["txt", "unet"], ["unet", "out"]]), None, "unet", None),
    "cycle": (_g([_I784, ("a", "Linear", {"out_features": 32}), ("b", "Linear", {"out_features": 32}), _OUT],
                 [["in", "a"], ["a", "b"], ["b", "a"], ["b", "out"]]), "cycle", "a", ("b", "a")),
    "duplicate_id": (_g([_I784, ("fc", "Linear", {"out_features": 10}), ("fc", "ReLU", {}), _OUT],
                        [["in", "fc"], ["fc", "out"]]), "duplicate_id", "fc", None),
    "unknown_node": (_g([_I784, ("fc", "Linear", {"out_features": 10}), _OUT], [["in", "fc"], ["fc", "out"], ["fc", "ghost"]]),
                     "unknown_node", None, ("fc", "ghost")),
    "pinned_transform": (_g([_IMG, ("fc", "Linear", {"out_features": 10}), _OUT], [["in", "fc"], ["fc", "out"]],
                            settings=[{"source": "in", "target": "fc", "transform": "none"}]),
                         "pinned_transform", "fc", ("in", "fc")),
    "bad_transform": (_g([_IMG, ("fc", "Linear", {"out_features": 10}), _OUT], [["in", "fc"], ["fc", "out"]],
                         settings=[{"source": "in", "target": "fc", "transform": "teleport"}]),
                      "bad_transform", "fc", ("in", "fc")),
    "no_auto_transform": (_g([("in", "Input", {"shape": [5]}), ("c", "Conv2d", {"out_channels": 4, "kernel_size": 9}),
                              _OUT], [["in", "c"], ["c", "out"]]), "no_auto_transform", "c", ("in", "c")),
    "merge_shapes": (_g([_I784, ("a", "Linear", {"out_features": 2000}), ("b", "Linear", {"out_features": 3000}),
                         ("sum", "Add", {}), ("act", "ReLU", {}), ("fc", "Linear", {"out_features": 10}), _OUT],
                        [["in", "a"], ["in", "b"], ["a", "sum"], ["b", "sum"], ["sum", "act"], ["act", "fc"],
                         ["fc", "out"]]),
                     "merge_shapes", "sum", None),  # a learned 3000 -> 2000 projection would be 6 million weights
    "too_small": (_g([("in", "Input", {"shape": [1, 8, 8]}), ("c1", "Conv2d", {"out_channels": 8, "kernel_size": 5}),
                      ("p1", "MaxPool2d", {}), ("c2", "Conv2d", {"out_channels": 8, "kernel_size": 3}),
                      ("fc", "Linear", {"out_features": 10}), _OUT],
                     [["in", "c1"], ["c1", "p1"], ["p1", "c2"], ["c2", "fc"], ["fc", "out"]]), "too_small", "c2", None),
    "wrong_shape": (_g([("in", "Input", {"shape": [3, 28, 56]}), ("pe", "PatchEmbed", {"patch_size": 4, "dim": 32}),
                        ("fc", "Linear", {"out_features": 10}), _OUT], [["in", "pe"], ["pe", "fc"], ["fc", "out"]]),
                    "wrong_shape", "pe", None),
    # 27.12 (the author's network) — "auto" folded a 32×96 sequence into a 1×32×96 picture: 2×6 patches, a square at no
    # patch size; a token of another size; and a class token among the patches
    "patches_rectangle": (_g(_PATCHED + [("pe", "PatchEmbed", {"patch_size": 16, "dim": 4, "position": "none"}), *_UNPATCH],
                             _PATCHED_EDGES), "wrong_shape", "un", None),
    "patches_token_size": (_g(_PATCHED + [("pe", "PatchEmbed", {"patch_size": 16, "dim": 32}), *_UNPATCH],
                              _PATCHED_EDGES), "wrong_shape", "un", None),
    "patches_class_token": (_g(_PATCHED + [("pe", "PatchEmbed", {"patch_size": 16, "dim": 4, "cls_token": True}), *_UNPATCH],
                               _PATCHED_EDGES), "wrong_shape", "un", None),
    "patches_rows": (_g([("in", "Input", {"shape": [3, 32, 96]}), ("pe", "PatchEmbed", {"patch_size": 16, "dim": 4, "position": "none"}),
                         ("un", "Unpatchify", {"patch_size": 2, "channels": 1, "rows": 5}), ("fc", "Linear", {"out_features": 10}), _OUT],
                        [["in", "pe"], ["pe", "un"], ["un", "fc"], ["fc", "out"]]), "wrong_shape", "un", None),
    # 27.12: the same dead end elsewhere — a problem that came without a single button
    "patches_strip": (_g([("in", "Input", {"shape": [12, 16]}), ("un", "Unpatchify", {}), ("fc", "Linear", {"out_features": 10}), _OUT],
                         [["in", "un"], ["un", "fc"], ["fc", "out"]]), "wrong_shape", "un", None),
    "patches_picture": (_g([("in", "Input", {"shape": [3, 32, 96]}), ("un", "Unpatchify", {}), ("fc", "Linear", {"out_features": 10}), _OUT],
                           [["in", "un"], ["un", "fc"], ["fc", "out"]]), "no_auto_transform", "un", ("in", "un")),
    "heads_block": (_g([("in", "Input", {"shape": [1, 28, 28]}), ("att", "AttentionBlock", {}), ("fc", "Linear", {"out_features": 10}), _OUT],
                       [["in", "att"], ["att", "fc"], ["fc", "out"]]), "not_divisible", "att", None),
    "heads_rope": (_g([("in", "Input", {"shape": [10, 30]}), ("att", "GQAttention", {}), ("fc", "Linear", {"out_features": 10}), _OUT],
                      [["in", "att"], ["att", "fc"], ["fc", "out"]]), "not_divisible", "att", None),
    "vae_picture": (_g([("in", "Input", {"shape": [1, 28, 28]}), ("enc", "VAEEncoder", {"block_channels": [32, 32, 32, 32], "layers_per_block": 1}),
                        ("fc", "Linear", {"out_features": 10}), _OUT], [["in", "enc"], ["enc", "fc"], ["fc", "out"]]), "wrong_shape", "enc", None),
    "odd_code": (_g([("in", "Input", {"shape": [1, 28, 28]}), ("fc", "Linear", {"out_features": 15}), ("vae", "Reparameterize", {}),
                     ("head", "Linear", {"out_features": 10}), _OUT],
                    [["in", "fc"], ["fc", "vae"], ["vae", "head"], ["head", "out"]]), "wrong_shape", "vae", None),
    "not_divisible": (_g([("in", "Input", {"shape": [10, 30]}), ("att", "MultiheadAttention", {"num_heads": 4}),
                          ("fc", "Linear", {"out_features": 10}), _OUT], [["in", "att"], ["att", "fc"], ["fc", "out"]]),
                      "not_divisible", "att", None),
    "param_range": (_g([_I784, ("blk", "Repeat", {"repeat": 0, "layers": [{"type": "Linear", "params": {"out_features": 784}}]}),
                        ("fc", "Linear", {"out_features": 10}), _OUT], [["in", "blk"], ["blk", "fc"], ["fc", "out"]]),
                    "param_range", "blk", None),
    "param_choice": (_g([("in", "Input", {"shape": [8, 32]}), ("enc", "TransformerEncoderLayer", {"nhead": 4, "activation": "swish"}),
                         ("fc", "Linear", {"out_features": 10}), _OUT], [["in", "enc"], ["enc", "fc"], ["fc", "out"]]),
                     "param_choice", "enc", None),
    "param_list": (_g([("lat", "Input", {"shape": [4, 8, 8]}), ("t", "Input", {"shape": [1]}), ("txt", "Input", {"shape": [7, 32]}),
                       ("unet", "UNet2D", {"block_channels": "wide", "groups": 8}), ("out", "Output", {"any_shape": True})],
                      [["lat", "unet"], ["t", "unet"], ["txt", "unet"], ["unet", "out"]]), "param_list", "unet", None),
    "settings_conflict": (_g(_LM + [("att", "GQAttention", {"heads": 4, "kv_heads": 2, "head_dim": 7}), ("head", "LMHead", {"vocab": 50}),
                                    ("out", "Output", {"per_token": True})],
                             [["in", "emb"], ["emb", "att"], ["att", "head"], ["head", "out"]],
                             train={"dataset": "text", "text": "abc " * 400}),
                          "settings_conflict", "att", None),
    "input_shape": (_g([("in", "Input", {"shape": [0, 28]}), ("fc", "Linear", {"out_features": 10}), _OUT],
                       [["in", "fc"], ["fc", "out"]]), "input_shape", "in", None),
    "block_empty": (_g([_I784, ("blk", "Repeat", {"repeat": 2, "layers": []}), ("fc", "Linear", {"out_features": 10}), _OUT],
                       [["in", "blk"], ["blk", "fc"], ["fc", "out"]]), "block_empty", "blk", None),
    "block_bad_inner": (_g([_I784, ("blk", "Repeat", {"repeat": 2, "layers": [
        {"type": "Linear", "params": {"out_features": 784}}, {"type": "Output", "params": {}}]}),
        ("fc", "Linear", {"out_features": 10}), _OUT], [["in", "blk"], ["blk", "fc"], ["fc", "out"]]),
        "block_bad_inner", "blk", None),
    "inner_layer": (_g([_IMG, ("blk", "Repeat", {"repeat": 1, "layers": [
        {"type": "Conv2d", "params": {"out_channels": 4, "kernel_size": 3, "padding": 1}},
        {"type": "GroupNorm", "params": {"num_groups": 3}}]}),
        ("fc", "Linear", {"out_features": 10}), _OUT], [["in", "blk"], ["blk", "fc"], ["fc", "out"]]),
        "not_divisible", "blk", None),
    "inner_settings": (_g(_LM + [("blk", "Repeat", {"repeat": 2, "layers": [
        {"type": "GQAttention", "params": {"heads": 4, "kv_heads": 2, "head_dim": 7}}]}),
        ("head", "LMHead", {"vocab": 50}), ("out", "Output", {"per_token": True})],
        [["in", "emb"], ["emb", "blk"], ["blk", "head"], ["head", "out"]], train={"dataset": "text", "text": "abc " * 400}),
        "settings_conflict", "blk", None),
    "block_needs_input": (_g([("tok", "Input", {"shape": [16, 32]}), ("blk", "Repeat", {"repeat": 2, "layers": [
        {"type": "DiTBlock", "params": {"heads": 4}}]}), ("fc", "Linear", {"out_features": 10}), _OUT],
        [["tok", "blk"], ["blk", "fc"], ["fc", "out"]]), "block_needs_input", "blk", None),
    "unknown_layer": (_g([_I784, ("q", "QuantumLayer", {}), ("fc", "Linear", {"out_features": 10}), _OUT],
                         [["in", "q"], ["q", "fc"], ["fc", "out"]]), "unknown_layer", "q", None),
    "tie_no_embedding": (_g([("in", "Input", {"shape": [16, 32]}), ("head", "LMHead", {"vocab": 50, "tie_embedding": True}),
                             ("out", "Output", {"per_token": True})], [["in", "head"], ["head", "out"]]),
                         "tie_no_embedding", "head", None),
    "tie_size": (_g(_LM + [("head", "LMHead", {"vocab": 60, "tie_embedding": True}), ("out", "Output", {"per_token": True})],
                    [["in", "emb"], ["emb", "head"], ["head", "out"]], train={"dataset": "text", "text": "abc " * 400}),
                 "tie_size", "head", None),
    # the data would refuse the network
    "dataset_shape": (_g([_I784, ("fc", "Linear", {"out_features": 10}), _OUT], [["in", "fc"], ["fc", "out"]],
                         train={"dataset": "mnist"}), "dataset_shape", "in", None),
    "dataset_classes": (_g([_IMG, ("fc", "Linear", {"out_features": 5}), _OUT], [["in", "fc"], ["fc", "out"]],
                           train={"dataset": "mnist"}), "dataset_classes", "fc", None),
    "dataset_needs_tokens": (_g([_IMG, ("fc", "Linear", {"out_features": 10}), _OUT], [["in", "fc"], ["fc", "out"]],
                                train={"dataset": "tokens"}), "dataset_needs_tokens", "in", None),
    "tokens_too_short": (_g([("in", "Input", {"shape": [2]}), ("emb", "Embedding", {"num_embeddings": 8, "embedding_dim": 8}),
                             ("fc", "Linear", {"out_features": 8}), _OUT], [["in", "emb"], ["emb", "fc"], ["fc", "out"]],
                            train={"dataset": "tokens"}), "tokens_too_short", "in", None),
    "text_too_short": (_g(_LM + [("head", "LMHead", {"vocab": 50}), ("out", "Output", {"per_token": True})],
                          [["in", "emb"], ["emb", "head"], ["head", "out"]], train={"dataset": "text", "text": "hello world " * 8}),
                       "text_too_short", "in", None),
    "custom_row_length": (_g([("in", "Input", {"shape": [10]}), ("fc", "Linear", {"out_features": 3}), _OUT],
                             [["in", "fc"], ["fc", "out"]],
                             train={"dataset": "custom", "custom_rows": [[0.1, 0.2, 0.3, 0], [0.5, 0.1, 0.9, 1]] * 20}),
                          "custom_row_length", "in", None),
    "custom_label_range": (_g([("in", "Input", {"shape": [3]}), ("fc", "Linear", {"out_features": 3}), _OUT],
                              [["in", "fc"], ["fc", "out"]],
                              train={"dataset": "custom", "custom_rows": [[0.1, 0.2, 0.3, 0], [0.5, 0.1, 0.9, 7]] * 20}),
                           "custom_label_range", "fc", None),
    "unknown_dataset": (_g([_I784, ("fc", "Linear", {"out_features": 10}), _OUT], [["in", "fc"], ["fc", "out"]],
                           train={"dataset": "imagenet-22k"}), "unknown_dataset", None, None),
    "every_position": (_g(_LM + [("head", "LMHead", {"vocab": 50}), ("out", "Output", {"per_token": True})],
                          [["in", "emb"], ["emb", "head"], ["head", "out"]]), "every_position", "out", None),
    "class_rows": (None, "class_rows", "emb", None),  # Digit diffusion with too few class rows (made below)
    # warnings: it builds, but is probably not what was meant
    "dropout_high": (_g([_I784, ("fc", "Linear", {"out_features": 64}), ("drop", "Dropout", {"p": 0.9}),
                         ("act", "ReLU", {}), ("head", "Linear", {"out_features": 10}), _OUT],
                        [["in", "fc"], ["fc", "drop"], ["drop", "act"], ["act", "head"], ["head", "out"]]),
                     "dropout_high", "drop", None),
    "tiny_hidden": (_g([_I784, ("fc", "Linear", {"out_features": 2}), ("act", "ReLU", {}),
                        ("head", "Linear", {"out_features": 10}), _OUT],
                       [["in", "fc"], ["fc", "act"], ["act", "head"], ["head", "out"]]), "tiny_hidden", "fc", None),
    "unused_branch": (_g([_I784, ("fc", "Linear", {"out_features": 10}), ("side", "Linear", {"out_features": 5}),
                          ("side2", "ReLU", {}), _OUT], [["in", "fc"], ["fc", "out"], ["in", "side"], ["side", "side2"]]),
                      "unused_branch", "side", None),
    "after_output": (_g([_I784, ("fc", "Linear", {"out_features": 64}), ("act", "ReLU", {}), _OUT,
                         ("head", "Linear", {"out_features": 10})],
                        [["in", "fc"], ["fc", "act"], ["act", "out"], ["out", "head"]]), "after_output", "out", None),
    "softmax_before_loss": (_g([_I784, ("fc", "Linear", {"out_features": 10}), ("sm", "Softmax", {}), _OUT],
                               [["in", "fc"], ["fc", "sm"], ["sm", "out"]]), "softmax_before_loss", "sm", None),
    "linear_linear": (_g([_I784, ("a", "Linear", {"out_features": 64}), ("b", "Linear", {"out_features": 10}), _OUT],
                         [["in", "a"], ["a", "b"], ["b", "out"]]), "linear_linear", "b", ("a", "b")),
    "no_output_node": (_g([_I784, ("fc", "Linear", {"out_features": 10})], [["in", "fc"]]), "no_output_node", "fc", None),
    "lr_extreme": (_g([_I784, ("fc", "Linear", {"out_features": 10}), _OUT], [["in", "fc"], ["fc", "out"]],
                      train={"lr": 5.0}), "lr_extreme", None, None),
    "batch_too_big": (_g([_I784, ("fc", "Linear", {"out_features": 10}), _OUT], [["in", "fc"], ["fc", "out"]],
                         train={"batch_size": 2048, "samples": 512}), "batch_too_big", None, None),
    # Stage 38 — Rprop and L-BFGS step on the whole data: a small batch; a dropout that changes the loss L-BFGS remeasures
    "full_batch_small": (_g([_I784, ("fc", "Linear", {"out_features": 10}), _OUT], [["in", "fc"], ["fc", "out"]],
                            train={"optimizer": "rprop", "lr": 0.01, "batch_size": 32, "samples": 512}),
                         "full_batch_small", None, None),
    "lbfgs_dropout": (_g([_I784, ("fc", "Linear", {"out_features": 64}), ("drop", "Dropout", {"p": 0.2}), ("act", "ReLU", {}),
                          ("head", "Linear", {"out_features": 10}), _OUT],
                         [["in", "fc"], ["fc", "drop"], ["drop", "act"], ["act", "head"], ["head", "out"]],
                         train={"optimizer": "lbfgs", "lr": 1.0, "batch_size": 512, "samples": 512}),
                      "lbfgs_dropout", "drop", None),
    # Stage 34 — a growing network: no gradient through its output to the layers before; growth taking every epoch
    "growing_no_gradient": (_g([_I784, ("fc", "Linear", {"out_features": 32}), ("act", "ReLU", {}),
                                ("grow", "GrowingNet", {"output": "onehot", "max_nodes": 16}), ("head", "Linear", {"out_features": 10}), _OUT],
                               [["in", "fc"], ["fc", "act"], ["act", "grow"], ["grow", "head"], ["head", "out"]]),
                            "growing_no_gradient", "grow", None),
    "growing_order": (_g([_I784, ("grow", "GrowingNet", {"schedule": "grow_first", "grow_epochs": 5, "max_nodes": 16}),
                          ("head", "Linear", {"out_features": 10}), _OUT], [["in", "grow"], ["grow", "head"], ["head", "out"]],
                         train={"epochs": 3}), "growing_order", "grow", None),
    # 08.12 fix-up — a several-input layer whose one connection is its second input (a lone condition): the fix
    # connects the free Input first and keeps the condition where it fits
    "ports_lone_condition": (_g([("tok", "Input", {"shape": [16, 32], "name": "tokens"}),
                                 ("c", "Input", {"shape": [1], "name": "condition"}),
                                 ("dit", "DiTBlock", {"heads": 4}), ("out", "Output", {"any_shape": True})],
                                [["c", "dit"], ["dit", "out"]]), "ports_count", "dit", None),
    # Stage 39 — a mixture of experts that renormalizes the weight of its one expert (on the canvas, inside a block)
    "moe_one_expert": (_g(_LM + [("moe", "MoE", {"experts": 4, "top_k": 1, "expert_hidden": 16}), ("head", "LMHead", {"vocab": 50}),
                                 ("out", "Output", {"per_token": True})],
                          [["in", "emb"], ["emb", "moe"], ["moe", "head"], ["head", "out"]], train={"dataset": "text", "text": "abc " * 400}),
                       "moe_one_expert", "moe", None),
    "inner_moe_one_expert": (_g(_LM + [("blk", "Repeat", {"repeat": 2, "layers": [
        {"type": "GQAttention", "params": {"heads": 4, "kv_heads": 1}}, {"type": "MoE", "params": {"experts": 3, "top_k": 1}}]}),
        ("head", "LMHead", {"vocab": 50}), ("out", "Output", {"per_token": True})],
        [["in", "emb"], ["emb", "blk"], ["blk", "head"], ["head", "out"]], train={"dataset": "text", "text": "abc " * 400}),
        "moe_one_expert", "blk", None),
    # Stage 39 — inputs that fit in the order they are wired, but by their names belong in another
    "ports_order": (_g([("ctx", "Input", {"shape": [7, 32], "name": "context"}), ("tok", "Input", {"shape": [16, 32], "name": "tokens"}),
                        ("cross", "CrossAttentionBlock", {"heads": 4}), ("out", "Output", {"any_shape": True})],
                       [["ctx", "cross"], ["tok", "cross"], ["cross", "out"]]), "ports_order", "cross", None),
    # Stage 39 — a PredictClean before the Output of a network that learns by diffusion (its training would compare a
    # clean picture with the noise): told when training is asked for (the train issue)
    "task_predict_clean": (_g(_DENOISER, _DENOISER_EDGES, train={"dataset": "mnist", "epochs": 1, "samples": 256},
                              settings=_FOLD_H2), "task_predict_clean", "clean", None),
}


def _broken(name: str) -> GraphSpec:
    spec = BROKEN_GRAPHS[name][0]
    if spec is None and name == "class_rows":
        spec = get_architecture("digit_diffusion")
        for n in spec.nodes:
            if n.type == "Embedding":
                n.params["num_embeddings"] = 5  # MNIST has 10 classes
    return spec


def _class_rows_node() -> str:
    spec = get_architecture("digit_diffusion")
    return next(n.id for n in spec.nodes if n.type == "Embedding")


def _graph_only(f) -> bool:
    return all(o["op"] != "ui" for o in (f["ops"] if isinstance(f, dict) else [o for o in f.ops]))


def _novice(spec: GraphSpec, clicks: int = 4):
    """A newcomer who reads nothing but the buttons: press the first button that changes
    the graph, on the first problem that has one, until nothing is left."""
    pressed = []
    for _ in range(clicks):
        d = mlc.diagnose(spec)
        items = d.problems + d.warnings
        if not items:
            return spec, pressed, d
        target = next((p for p in items if any(_graph_only(f.model_dump()) for f in p.fixes)), None)
        assert target is not None, ("no button to press", [(p.code, [f.label for f in p.fixes]) for p in items])
        fix = next(f for f in target.fixes if _graph_only(f.model_dump()))
        pressed.append(f"{target.code}: {fix.label}")
        spec = mlc.apply_fix(spec, fix.model_dump())
    return spec, pressed, mlc.diagnose(spec)


def test_every_broken_graph_is_explained_and_repaired():
    """Stage 21's "done when": each graph of the test set reports what is wrong where it
    is, in plain words, with fixes — and a newcomer repairs it with the buttons alone."""
    for name, (_spec, code, node, edge) in BROKEN_GRAPHS.items():
        spec = _broken(name)
        d = mlc.diagnose(spec)
        items = d.problems + d.warnings
        if code is not None:
            if name == "class_rows":
                node = _class_rows_node()
            hit = [p for p in items + ([d.train_issue] if d.train_issue else []) if p.code == code]  # Stage 39: or why it cannot train
            assert hit, (name, [(p.code, p.message) for p in items])
            p = hit[0]
            assert (p.node_id == node or node is None) and (edge is None or tuple(p.edge or ()) == edge), (name, p)
            assert p.title and p.why and p.todo and p.message, (name, p)
            assert p.title == CAT.CATALOG[code].title and p.severity == CAT.CATALOG[code].severity, (name, p)
            assert p.fixes, (name, "no fix offered", p)
            for term in CAT.terms_in(p.why + " " + p.todo):
                assert term in p.terms, (name, term)
            if name.startswith("inner_"):  # a layer inside a block: the block is pointed at, its fixes edit that layer
                assert p.inner is not None and "__inner" not in p.message and "__inner" not in json.dumps(
                    [f.model_dump() for f in p.fixes]), (name, p)
                assert all(o["node"] == "blk" for f in p.fixes for o in f.ops), (name, p.fixes)
        fixed, pressed, final = _novice(spec)
        assert not final.problems and not final.warnings and final.build is not None, (name, pressed, final.problems)
        assert len(pressed) <= 3, (name, pressed)
        print(f"[stage21] {name}: {code} -> {' | '.join(pressed)}")
    # "port_order": a several-input layer wired out of order is reconnected in the right order on one click
    d = mlc.diagnose(_broken("port_order"))
    fix = d.problems[0].fixes[0]
    assert fix.ops[0]["op"] == "reorder_inputs" and fix.ops[0]["sources"] == ["lat", "t", "txt"], fix
    print(f"[stage21] {len(BROKEN_GRAPHS)} broken graphs explained and repaired with the buttons alone")


import numpy as _np  # noqa: E402


#: a small autoencoder (it gives back its input: no classes to rate — Stage 25's Try it refuses it)
_AUTOENCODER = {"nodes": [{"id": "in", "type": "Input", "params": {"shape": [8]}},
                          {"id": "enc", "type": "Linear", "params": {"out_features": 3}},
                          {"id": "dec", "type": "Linear", "params": {"out_features": 8}},
                          {"id": "out", "type": "Output", "params": {"any_shape": True}}],
                "edges": [["in", "enc"], ["enc", "dec"], ["dec", "out"]],
                "train": {"dataset": "blobs", "epochs": 1}}


def test_every_code_is_explained_with_a_fix():
    """Every code of the catalogue has a title, why and what to do in plain words, its
    glossary words defined, and at least one fix — offered for a real case."""
    for e in CAT.CATALOG.values():
        assert e.title and e.why and e.todo and e.category in CAT.CATEGORIES and e.severity in ("error", "warning"), e
        assert len(e.title) <= 80 and "Error" not in e.title.split()[0], e.title
        for term in CAT.terms_in(e.why + " " + e.todo):
            assert term in CAT.GLOSSARY, (e.code, term)
    fixes: dict[str, list] = {}
    for name in BROKEN_GRAPHS:
        d = mlc.diagnose(_broken(name))
        for p in d.problems + d.warnings + ([d.train_issue] if d.train_issue else []):
            fixes.setdefault(p.code, []).extend(p.fixes)
    # codes met at training, testing, drawing or loading weights: raised for real where it is cheap
    mlp = get_architecture("mlp")
    clip = get_architecture("clip")
    raised = []
    for call in (
        lambda: mlc.check_trainable(get_architecture("qwen3_real")),           # too_big
        lambda: mlc.check_trainable(clip),                                      # task_inputs
        lambda: mlc.read_weights(b"not a weights file"),                         # weights_file
        lambda: mlc.read_weights(_pickled_object()),                             # weights_unsafe
        lambda: mlc.read_weights(_newer_weights()),                              # weights_newer
        lambda: W.fit_state_dict(torch.nn.Linear(4, 3), {"weight": torch.zeros(5, 4), "bias": torch.zeros(5)}),
        lambda: mlc.run_path("0123456789abcdef"),                                # run_missing
        lambda: mnist_like(_np.zeros(5)),                                        # predict_input
        lambda: mlc.predict(GraphSpec.model_validate(_AUTOENCODER), "0123456789abcdef", input=[0.0] * 8),
        lambda: mlc.inspect_run(GraphSpec.model_validate(_AUTOENCODER), "0123456789abcdef"),  # inside_needs_classifier
    ):
        try:
            call()
        except (GraphError, KeyError) as exc:
            raised.append(exc)
    assert {getattr(e, "code", None) for e in raised} >= {
        "too_big", "task_inputs", "weights_file", "weights_unsafe", "weights_newer", "weights_mismatch", "run_missing",
        "predict_input", "predict_needs_classifier", "inside_needs_classifier"}, \
        [getattr(e, "code", None) for e in raised]
    for exc in raised:
        p = mlc.describe_error(exc, mlp)
        fixes.setdefault(p["code"], []).extend(p["fixes"])
    # the rest: the very error the code raises, with the facts its fixes need
    synthetic = {
        "wrong_rank": (lambda: LinearNode("fc", {"out_features": 10}).out_shape((1, 28, 28)),
                       _g([_IMG, ("fc", "Linear", {"out_features": 10}), _OUT], [["in", "fc"], ["fc", "out"]])),
        "transform_param": (None, _g([_IMG, ("fc", "Linear", {"out_features": 10}), _OUT], [["in", "fc"], ["fc", "out"]],
                                     settings=[{"source": "in", "target": "fc", "transform": "reshape",
                                                "params": {"shape": [5]}}])),
    }
    for code, (call, spec) in synthetic.items():
        if call is not None:
            try:
                call()
            except GraphError as exc:
                assert exc.code == code, exc
                fixes.setdefault(code, []).extend(mlc.describe_error(exc, spec)["fixes"])
        else:
            exc = GraphError("the connection's setting does not fit", code=code, edge=("in", "fc"), node_id="fc")
            fixes.setdefault(code, []).extend(mlc.describe_error(exc, spec)["fixes"])
    for code, facts, spec in (
        ("output_not_classes", {}, _g([_IMG, ("c", "Conv2d", {}), ("out", "Output", {"any_shape": True})],
                                      [["in", "c"], ["c", "out"]])),
        ("text_missing", {}, mlp), ("custom_missing", {}, mlp), ("custom_too_many", {}, mlp),
        ("custom_value", {}, mlp), ("custom_label", {}, mlp), ("task_output_shape", {}, mlp),
        ("task_needs_any_shape", {}, mlp), ("task_any_shape_on", {}, mlp), ("no_gpu", {}, mlp),
        ("no_test_part", {}, mlp), ("few_rows", {}, mlp), ("draw_needs_generative", {}, mlp),
        ("draw_class", {}, mlp), ("generate_needs_text", {}, mlp), ("generate_needs_lm", {}, mlp),
        # Stage 28 — a wired table's mistakes (raised for real in test_wiring_mistakes_are_told_with_codes)
        ("mapping_no_target", {}, mlp), ("mapping_unknown_column", {}, mlp), ("mapping_no_inputs", {}, mlp),
        ("mapping_target_input", {}, mlp), ("mapping_not_numeric", {}, mlp), ("mapping_missing", {}, mlp),
        ("mapping_log_negative", {}, mlp), ("regression_output", {"outputs": 10}, mlp),
        # Stage 29 — a document that cannot be read as text (raised for real in test_documents_become_text)
        ("text_file_unknown", {}, mlp), ("text_file_broken", {}, mlp), ("text_file_empty", {}, mlp),
        ("text_file_protected", {}, mlp), ("text_file_too_big", {}, mlp),
        # Stage 30 — candles that cannot train (raised for real in test_candles_mistakes_are_told)
        ("candles_missing", {}, mlp), ("candles_columns", {}, mlp), ("candles_too_short", {"candles": 30, "windows": 3}, mlp),
        # Stage 31 — your activation's formula (raised for real in test_formula_mistakes_are_told)
        ("formula_syntax", {"pos": 1}, mlp), ("formula_name", {"pos": 0}, mlp), ("formula_function", {"pos": 0}, mlp),
        ("formula_arity", {"pos": 0}, mlp), ("formula_size", {}, mlp), ("formula_coeff", {}, mlp), ("formula_no_x", {}, mlp),
        ("formula_nan", {}, mlp), ("formula_dead", {}, mlp), ("formula_explodes", {}, mlp),
        # Stage 31 (addition) — L-BFGS and a generative network (raised for real in test_lbfgs_cannot_train_...)
        ("optimizer_full_loss", {}, mlp),
        # Stage 32 — weights, sizes, a slope of its own (raised for real in test_weights_shapes_and_slopes_are_told)
        ("formula_weight", {}, mlp), ("formula_shape", {}, mlp), ("formula_grad_weights", {}, mlp),
    ):
        p = mlc.describe_error(GraphError("x", code=code, facts=facts), spec)
        fixes.setdefault(code, []).extend(p["fixes"])
    missing = [c for c in CAT.CATALOG if not fixes.get(c)]
    assert not missing, f"codes without a fix: {missing}"
    print(f"[stage21] all {len(CAT.CATALOG)} codes explained in plain words, each with a fix "
          f"({sum(len(v) for v in fixes.values())} fixes offered)")


def _pickled_object() -> bytes:
    buf = io.BytesIO()
    torch.save({"weights": torch.zeros(2), "thing": ValueError("not a tensor")}, buf)
    return buf.getvalue()


def _newer_weights() -> bytes:
    buf = io.BytesIO()
    torch.save({"format": W.WEIGHTS_FORMAT, "version": W.WEIGHTS_VERSION + 1, "state_dict": {"w": torch.zeros(1)}}, buf)
    return buf.getvalue()


def test_every_error_carries_a_code():
    """No error the user can meet is raised without its catalogue code: every
    ``ShapeError(...)`` / ``GraphError(...)`` in the package names one, and every code
    named exists in the catalogue."""
    root = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "mlconstructor")
    named: set[str] = set()
    bare: list[str] = []
    for dirpath, _dirs, files in os.walk(root):
        for fname in files:
            if not fname.endswith(".py"):
                continue
            path = os.path.join(dirpath, fname)
            tree = ast.parse(open(path, encoding="utf-8").read())
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call):
                    continue
                fn = node.func.id if isinstance(node.func, ast.Name) else (
                    node.func.attr if isinstance(node.func, ast.Attribute) else "")
                kw = {k.arg: k.value for k in node.keywords}
                if fn in ("ShapeError", "GraphError", "_fail", "_bad", "TaskPlan") and "code" in kw and isinstance(
                        kw["code"], ast.Constant) and isinstance(kw["code"].value, str):
                    named.add(kw["code"].value)
                if fn in ("ShapeError", "GraphError") and "code" not in kw:
                    bare.append(f"{os.path.relpath(path, root)}:{node.lineno}")
    assert not bare, f"errors raised without a code: {bare}"
    named -= {"other"}
    unknown = sorted(c for c in named if c not in CAT.CATALOG)
    assert not unknown, f"codes not in the catalogue: {unknown}"
    print(f"[stage21] every error names its code ({len(named)} codes raised, all in the catalogue)")


def _fix_cases() -> list[dict]:
    """The cases the editor's fixes.ts is checked against: a broken graph, a fix, and the
    graph after it — written by the backend (frontend/src/app/core/fix-cases.json)."""
    cases = []
    for name in BROKEN_GRAPHS:
        spec = _broken(name)
        if name == "class_rows":
            continue  # a big template: the others cover its edits
        d = mlc.diagnose(spec)
        for p in d.problems + d.warnings + ([d.train_issue] if d.train_issue else []):  # Stage 39: the train issue's too
            for f in [f.model_dump() for f in p.fixes if _graph_only(f.model_dump())][:2]:
                after = mlc.apply_fix(spec, f)
                train_set = {o["name"]: o["value"] for o in f["ops"] if o["op"] == "set_train"}
                cases.append({
                    "name": f"{name}: {f['label']}",
                    "before": {"nodes": [n.model_dump() for n in spec.nodes], "edges": spec.edges,
                               "edge_settings": [s.model_dump() for s in spec.edge_settings]},
                    "ops": f["ops"],
                    "after": {"nodes": [n.model_dump() for n in after.nodes], "edges": after.edges,
                              "edge_settings": [s.model_dump() for s in after.edge_settings], "train": train_set},
                })
    return cases


FIX_CASES_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                              "frontend", "src", "app", "core", "fix-cases.json")


def test_fixes_match_the_editor():
    """The editor applies a fix's edits itself (fixes.ts). The cases it is tested against
    are the backend's own: the file holds exactly what apply_fix makes of each."""
    with open(FIX_CASES_PATH, encoding="utf-8") as f:
        stored = json.load(f)
    now = json.loads(json.dumps(_fix_cases()))
    assert stored == now, "fix-cases.json is out of date: regenerate it from _fix_cases()"
    kinds = {o["op"] for c in stored for o in c["ops"]}
    assert kinds >= {"set_param", "set_inner_param", "add_inner", "remove_inner", "set_transform", "insert_node",
                     "add_node", "remove_node", "add_edge", "remove_edge", "reorder_inputs", "rename_node",
                     "set_train"}, kinds
    # a fix applies to a copy: the graph passed in is left as it was
    spec = _broken("too_many_inputs")
    before = spec.model_dump()
    mlc.apply_fix(spec, mlc.diagnose(spec).problems[0].fixes[0].model_dump())
    assert spec.model_dump() == before
    print(f"[stage21] {len(stored)} fix cases shared with the editor, every edit kind among them")


def test_library_is_free_of_problems_and_quick_to_check():
    """Every template of the library — the real-size flagships too — builds without a
    problem or a warning; the live check stays quick (the picture foldings of Stage 14
    are now only worked out when needed)."""
    import time as _t

    slow = []
    for info in list_architectures():
        for aid in [info.id] + ([info.real_id] if info.real_id else []):
            if aid == "deepseek_v3_real":
                continue  # 671B on the meta device takes seconds: sized elsewhere
            t0 = _t.time()
            d = mlc.diagnose(get_architecture(aid))
            took = _t.time() - t0
            assert not d.problems and not d.warnings and d.build is not None, (aid, d.problems, d.warnings)
            if took > 4.0:
                slow.append((aid, round(took, 2)))
    assert not slow, slow
    # the quick folding gives the very same pictures as before
    from math import isqrt
    from mlconstructor.connections import _image_factorizations

    def old(n, limit=8):
        found = []
        for c in range(1, n + 1):
            if n % c:
                continue
            hw = n // c
            for h in range(2, isqrt(hw) + 1):
                if hw % h == 0 and hw // h >= 2:
                    found.append((c, h, hw // h))
        found.sort(key=lambda t: (t[1] < 4, t[1] != t[2], t[2] / t[1], t[0], -t[1]))
        return found[:limit]

    for n in list(range(1, 1500)) + [3072, 12288, 50176, 65536, 99991]:
        assert _image_factorizations(n) == old(n), n
    print("[stage21] the whole library checks clean, each real-size flagship in a few seconds at most")


def test_diagnosis_reports_everything_at_once():
    """Several problems are reported together (not just the first), shapes worked out
    before a problem are kept, warnings come with the build, a train issue with its fix."""
    spec = _g([_I784, ("a", "Linear", {"out_features": 30}), ("att", "MultiheadAttention", {"num_heads": 4}),
               ("b", "Linear", {"out_features": 10}), ("lone", "ReLU", {}), _OUT],
              [["in", "a"], ["a", "out"], ["b", "out"]])
    d = mlc.diagnose(spec)
    codes = sorted(p.code for p in d.problems)
    assert codes == ["no_connection", "no_connection", "no_connection", "too_many_inputs"], codes
    assert d.shapes["in"] == [784] and d.shapes["a"] == [30] and d.build is None, d.shapes
    # a branch cut off by a broken connection is the error's consequence: no "leads nowhere" warning on top
    cut = mlc.diagnose(_broken("no_connection"))
    assert [p.code for p in cut.problems] == ["no_connection"] and not cut.warnings, cut.warnings
    # a working graph: its build, as /build gives it
    ok = mlc.diagnose(get_architecture("mlp"))
    assert ok.ok and ok.build.total_params > 0 and ok.build.task == "classification" and ok.build.trainable
    # CLIP's mini builds but cannot be trained here: the note comes with "Run once instead"
    clip = mlc.diagnose(get_architecture("clip"))
    assert clip.ok and clip.train_issue.code == "task_inputs" and clip.train_issue.fixes[0].ops[0]["action"] == "run_once"
    # a fix that would not remove the problem is never offered: each one was tried on a copy
    for name in ("no_connection", "merge_shapes", "too_small", "not_divisible"):
        sp = _broken(name)
        prob = next(p for p in mlc.diagnose(sp).problems if p.code == BROKEN_GRAPHS[name][1])
        for f in prob.fixes:
            after = mlc.diagnose(mlc.apply_fix(sp, f.model_dump()))
            assert not any(DG._key(GraphError("", code=p.code, node_id=p.node_id, edge=tuple(p.edge) if p.edge else None))
                           == DG._key(GraphError("", code=prob.code, node_id=prob.node_id,
                                                 edge=tuple(prob.edge) if prob.edge else None))
                           for p in after.problems), (name, f.label)
    print("[stage21] every problem at once; shapes before a problem kept; fixes all tried first")


def test_stage21_http():
    st, health = _asgi("GET", "/health")
    assert st == 200 and health["api"] >= 21, health
    st, d = _post("/diagnose", _broken("too_small").model_dump())
    assert st == 200 and d["problems"][0]["code"] == "too_small" and d["problems"][0]["fixes"], d
    assert d["problems"][0]["fixes"][0]["ops"][0]["op"] == "set_param" and d["build"] is None, d
    st, d = _post("/diagnose", get_architecture("mlp").model_dump())
    assert st == 200 and d["ok"] and d["build"]["total_params"] > 0, d
    st, cat = _asgi("GET", "/errors")
    assert st == 200 and {e["code"] for e in cat["entries"]} == set(CAT.CATALOG), cat.keys()
    assert "C×H×W" in cat["glossary"] and cat["categories"]["wiring"] == "Connections", cat["categories"]
    # /build: the 422 keeps its message, and explains it with its fixes
    st, res = _post("/build", _broken("not_divisible").model_dump())
    err = res["error"]
    assert st == 422 and isinstance(res["detail"], str) and err["code"] == "not_divisible", res
    assert err["node_id"] == "att" and err["title"] and err["why"] and "hint" in err and err["fixes"], err
    # training a real-size flagship: too big, with the way out
    st, res = _post("/train/stream", get_architecture("qwen3_real").model_dump())
    assert st == 422 and res["error"]["code"] == "too_big" and res["error"]["fixes"][0]["ops"][0]["action"] == "open_library", res
    # weights that are gone: a 404 that says what to do
    st, res = _post("/test", {"spec": get_architecture("mlp").model_dump(), "run_id": "0123456789abcdef"})
    assert st == 404 and "detail" in res and res["error"]["code"] == "run_missing", res
    assert [o["action"] for f in res["error"]["fixes"] for o in f["ops"]] == ["train", "open_weights"], res
    print("[stage21] HTTP: /diagnose, /errors, explained 422s and 404s")


# ----------------------------------------------------------------------------------------------
# Stage 22 — a new look: the design system and live training on the canvas. The look itself is
# tested by the editor's unit tests (design.spec.ts: every colour from a token, both themes, WCAG
# contrast); here — what the backend gives it: the run's step count up front, the time it took, and
# a family (colour + icon) for every layer category.

import re  # noqa: E402
import time  # noqa: E402

FAMILIES_PATH = os.path.join(os.path.dirname(FIX_CASES_PATH), "families.json")
TOKENS_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(FIX_CASES_PATH))), "theme", "tokens.css")


def _events(graph: dict, pause: float = 0.0, **train_over) -> list[dict]:
    """Drain a training stream; `pause` seconds per step event play a reader that draws slowly."""
    spec = GraphSpec.model_validate({**graph, "train": {**graph["train"], **train_over}})
    model, build = mlc.build_model(spec, seed=spec.train.seed)
    out = []
    for e in mlc.train_iter(model, tuple(build.layers[0].out_shape), spec.train):
        out.append(e)
        if pause and e["type"] == "step":
            time.sleep(pause)
    return out


def test_stream_says_how_many_steps():
    """The first event says how many steps the run takes: the canvas draws a true progress ring."""
    for graph, over in [(CKPT_MLP, {}), (CKPT_MLP, {"batch_size": 50, "epochs": 3}), (CKPT_MLP, {"steps": 7}),
                        (CKPT_MLP, {"batch_size": 1000}), (_tiny_vae(), {})]:
        ev = _events(graph, **over)
        start, done = ev[0], ev[-1]
        steps = sum(e["type"] == "step" for e in ev)
        assert start["type"] == "start" and done["type"] == "done", (start, done)
        assert start["total_steps"] == steps == done["result"].steps, (over, start["total_steps"], steps)
        assert start["epochs"] == {**graph["train"], **over}["epochs"], start
        # the editor's fallback for an older backend counts the same way: epochs × ⌈rows / batch⌉ (capped)
        n, bs = start["train_samples"], {**graph["train"], **over}["batch_size"]
        guess = start["epochs"] * -(-n // min(bs, n))
        assert min(guess, over.get("steps") or guess) == steps, (over, guess, steps)
    print("[stage22] the start event's total_steps = the step events, for classification and generation")


def test_result_says_how_long_training_took():
    """`seconds` is measured on the server and counts the reading of the stream too: a page that
    read too slowly would show here — the meter for "the animation does not slow training down"."""
    fast = _events(CKPT_MLP)[-1]["result"]
    slow = _events(CKPT_MLP, pause=0.01)[-1]["result"]
    n_steps = slow.steps
    assert fast.seconds and fast.seconds > 0, fast.seconds
    assert slow.seconds - fast.seconds >= 0.8 * 0.01 * n_steps, (fast.seconds, slow.seconds, n_steps)
    assert slow.loss_curve == fast.loss_curve  # the same run: only the reader differed
    gen = _events(_tiny_vae())[-1]["result"]
    assert gen.seconds and gen.seconds > 0, gen.seconds
    print(f"[stage22] seconds: {fast.seconds:.3f} s read at once, {slow.seconds:.3f} s read slowly "
          f"({n_steps} steps × 10 ms) — the same losses")


def test_every_layer_has_a_family_and_a_colour():
    """Every category of the catalogue has a family in the editor (families.json), and every
    family a colour in both themes (tokens.css): a new kind of layer cannot arrive without its look."""
    with open(FAMILIES_PATH, encoding="utf-8") as f:
        fam = json.load(f)
    with open(TOKENS_PATH, encoding="utf-8") as f:
        css = f.read()
    dark_at = css.index(":root.mlc-dark {")  # the block, not the mention in the header
    light_part, dark_part = css[:dark_at], css[dark_at:]
    cats = {l.category for l in mlc.catalog()}
    assert cats <= set(fam["categories"]), sorted(cats - set(fam["categories"]))
    assert set(fam["categories"].values()) <= set(fam["families"]), fam["categories"]
    for key in fam["families"]:
        for part in (light_part, dark_part):
            assert re.search(rf"--fam-{re.escape(key)}:\s*#[0-9a-f]{{6}};", part), key
    types = {l.type for l in mlc.catalog()}
    assert set(fam["typeIcons"]) <= types, set(fam["typeIcons"]) - types
    params = {p.name for l in mlc.catalog() for p in l.params}
    assert set(fam["advancedParams"]) <= params, set(fam["advancedParams"]) - params
    arch_cats = {a.category for a in list_architectures()}
    assert arch_cats <= set(fam["architectures"]), arch_cats - set(fam["architectures"])
    print(f"[stage22] {len(cats)} layer categories, {len(fam['families'])} families with a colour in both themes, "
          f"{len(arch_cats)} library categories")


def test_stage22_http():
    st, health = _asgi("GET", "/health")
    assert st == 200 and health["api"] == mlc.API_LEVEL >= 22, health
    st, body = _post_raw_stream("/train/stream", CKPT_MLP)
    assert st == 200, body
    lines = [json.loads(line) for line in body.splitlines() if line.strip()]
    steps = sum(e["type"] == "step" for e in lines)
    assert lines[0]["type"] == "start" and lines[0]["total_steps"] == steps > 0, lines[0]
    assert lines[-1]["type"] == "done" and lines[-1]["result"]["seconds"] > 0, lines[-1]
    st, res = _post("/train", CKPT_MLP)
    assert st == 200 and res["seconds"] > 0, res
    print("[stage22] HTTP: /health api 22; the stream starts with total_steps; results carry seconds")


# ----------------------------------------------------------------------------------------------
# Stage 23 — an interactive editor. The editing itself (undo, copy / paste, drag & drop, the
# context menu, the shortcuts) is the editor's and is tested there (vitest + the editor's own
# end-to-end tests); the backend tells it how many inputs each layer takes and keeps a layer
# switched off in a project file.


def test_catalog_names_each_layers_inputs():
    """A several-input layer lists its inputs, in connection order; the rest list none —
    the editor uses this to highlight where a wire can go while it is dragged."""
    info = {l.type: l for l in mlc.catalog()}
    assert info["Similarity"].inputs == ["image", "text"]
    assert info["UNet2D"].inputs == ["latent", "timestep", "context"]
    assert info["CrossAttentionBlock"].inputs == ["tokens", "context"]
    assert info["Linear"].inputs == [] and info["Add"].inputs == [] and info["Repeat"].inputs == []
    several = sorted(t for t, l in info.items() if l.inputs)
    assert len(several) >= 9, several
    for t in several:  # what the catalogue says is what the layer reads
        assert tuple(info[t].inputs) == mlc.LAYER_REGISTRY[t].ports, t
    print(f"[stage23] {len(several)} several-input layers name their inputs: {', '.join(several)}")


def test_switched_off_layer_stays_off_in_a_project():
    raw = _project_from(CNN_MLP)
    raw["graph"]["nodes"][2]["disabled"] = True
    first = mlc.normalize_project(raw)
    assert first.ok and first.warnings == [], first.warnings
    flags = [n.disabled for n in first.project.graph.nodes]
    assert flags[2] is True and sum(flags) == 1, flags
    saved = json.loads(first.project.model_dump_json())
    assert saved["graph"]["nodes"][2]["disabled"] is True
    again = mlc.normalize_project(saved)
    assert again.project == first.project
    # an older file (no mark) opens with every layer on
    assert not any(n.disabled for n in mlc.normalize_project(_project_from(CNN_MLP)).project.graph.nodes)
    # ... and only a switched-off layer carries the mark when saved: other files stay as they were
    plain = json.loads(mlc.normalize_project(_project_from(CNN_MLP)).project.model_dump_json())
    assert not any("disabled" in n for n in plain["graph"]["nodes"]), plain["graph"]["nodes"][0]
    assert sum("disabled" in n for n in saved["graph"]["nodes"]) == 1
    print("[stage23] a switched-off layer survives save and open; older files open with every layer on")


def test_stage23_http():
    st, health = _asgi("GET", "/health")
    assert st == 200 and health["api"] == mlc.API_LEVEL >= 23, health
    st, layers = _asgi("GET", "/layers")
    by = {l["type"]: l for l in layers}
    assert st == 200 and by["Similarity"]["inputs"] == ["image", "text"] and by["ReLU"]["inputs"] == [], by["Similarity"]
    raw = _project_from(CNN_MLP)
    raw["graph"]["nodes"][1]["disabled"] = True
    st, res = _post("/projects/normalize", raw)
    assert st == 200 and res["project"]["graph"]["nodes"][1]["disabled"] is True, res
    print("[stage23] HTTP: /health api 23; /layers names the inputs; projects keep a switched-off layer")


# --------------------------------------------------------------------------- #
# Stage 24 — the backend in English and Russian
# --------------------------------------------------------------------------- #
import ast as _ast  # noqa: E402
import glob as _glob  # noqa: E402
import re as _re  # noqa: E402

from mlconstructor.i18n import NOUNS, lang_from_header, language, load_table, placeholders, plural  # noqa: E402

_CYR = _re.compile(r"[А-Яа-яЁё]")
#: an English phrase: three lowercase words in a row (names, codes and quotes are taken out first)
_EN_PHRASE = _re.compile(r"\b[a-z]{3,} [a-z]{3,} [a-z]{3,}\b")
#: English words a message might still get from the code (a plural, a verb, a unit…)
_EN_WORDS = {"the", "and", "or", "of", "to", "in", "on", "at", "by", "for", "with", "from", "into", "per", "as", "is",
             "are", "be", "it", "its", "this", "that", "not", "but", "only", "more", "node", "nodes", "branch",
             "branches", "connection", "connections", "goes", "go", "head", "heads", "group", "groups", "side", "level",
             "narrowest", "million", "billion", "thousand", "trillion", "train", "test", "run", "use", "before",
             "after", "inputs", "layer", "layers", "number", "numbers", "row", "rows", "class", "classes", "step",
             "steps", "channel", "channels", "expert", "experts", "picture", "pictures", "vector", "sequence", "error"}


def _i18n_msgids() -> set[str]:
    """Every text the backend shows, as written in English: what tr() and N_() are given in the
    code, and the catalogues (layers, errors, glossary, library, datasets, connection transforms)."""
    from mlconstructor import architectures as arch_mod
    from mlconstructor import datasets as ds_mod
    from mlconstructor.connections import TRANSFORMS
    from mlconstructor.error_codes import CATALOG, CATEGORIES, GLOSSARY, OTHER
    from mlconstructor.registry import summary

    root = os.path.dirname(mlc.__file__)
    files = _glob.glob(os.path.join(root, "*.py")) + _glob.glob(os.path.join(root, "layers", "*.py"))
    files.append(os.path.join(os.path.dirname(root), "app.py"))
    ids: set[str] = set()
    for path in files:
        for node in _ast.walk(_ast.parse(open(path, encoding="utf-8").read())):
            if (isinstance(node, _ast.Call) and isinstance(node.func, _ast.Name) and node.func.id in ("tr", "N_", "tr_opt")
                    and node.args and isinstance(node.args[0], _ast.Constant) and isinstance(node.args[0].value, str)):
                ids.add(node.args[0].value)
    for name, cls in mlc.LAYER_REGISTRY.items():
        ids.add(summary(cls.__doc__))
        if cls.label and cls.label != name and " " in cls.label:
            ids.add(cls.label)
        for p in cls.param_defs():
            ids |= {t for t in (p.label, p.help) if t}
    for e in [*CATALOG.values(), OTHER]:
        ids |= {e.title, e.why, e.todo} | {f["label"] for f in e.fixes}
    ids |= set(CATEGORIES.values()) | set(GLOSSARY.values())
    for a in arch_mod._ARCHITECTURES:
        ids |= {a.name, a.description}
    for d in ds_mod._DATASETS:
        ids |= {d.name, d.description}
    for cls in TRANSFORMS.values():
        ids |= {cls.label, cls.description}
        for p in cls.param_defs((8, 4, 4)):
            ids |= {t for t in (p.label, p.help) if t}
    return {t for t in ids if t and _re.search(r"[A-Za-z]{2,}", _re.sub(r"\{[^{}]*\}", "", t))}


def _english_left(text: str, ids: set[str] = frozenset()) -> list[str]:
    """English phrases left in a Russian text (quoted names, code, node ids and glossary keys taken out)."""
    for nid in sorted(ids, key=len, reverse=True):
        text = _re.sub(r"(?<![\w\-])" + _re.escape(nid) + r"(?![\w\-])", " ", text)
    t = _re.sub(r"«[^»]*»|“[^”]*”|\"[^\"]*\"|'[^']*'|`[^`]*`|\[\[[^\]]*\]\]|\([A-Za-z0-9_, ×→.:\-]*\)", " ", text)
    words = [w for w in _re.findall(r"(?<![\w\-])[a-z]{2,}(?![\w\-])", t) if w in _EN_WORDS]
    return words + _EN_PHRASE.findall(t)


def test_russian_table_is_complete():
    """Every text the backend shows has a Russian translation — with the same placeholders, the same
    glossary words, in Russian — and the table holds nothing else (it cannot go stale)."""
    from mlconstructor.error_codes import GLOSSARY, terms_in

    table, conflicts = load_table("ru")
    assert not conflicts, conflicts[:5]
    ids = _i18n_msgids()
    names = {cls.label for cls in mlc.LAYER_REGISTRY.values() if cls.label}  # a layer's name may stay a name
    missing = sorted(ids - table.keys())
    assert not missing, f"{len(missing)} untranslated, e.g. {missing[:8]}"
    unused = sorted(set(table) - ids)
    assert not unused, f"{len(unused)} translations of texts the backend no longer has, e.g. {unused[:8]}"
    bad = []
    for en in ids:
        ru = table[en]
        if placeholders(en) != placeholders(ru):
            bad.append(("placeholders", en, ru))
        if terms_in(en) != terms_in(ru) and sorted(terms_in(en)) != sorted(terms_in(ru)):
            bad.append(("glossary words", en, ru))
        for inner in _re.findall(r"\[\[([^\]]+)\]\]", ru):
            if "|" not in inner or inner.split("|", 1)[1] not in GLOSSARY:
                bad.append(("glossary key", en, ru))
        if _re.search(r"[A-Za-z]{3,} [a-z]{3,}", en) and not _CYR.search(ru) and en not in names:
            bad.append(("not Russian", en, ru))
        if en.startswith(" ") != ru.startswith(" ") or en.endswith(" ") != ru.endswith(" "):
            bad.append(("edge spaces", en, ru))
    assert not bad, bad[:6]
    print(f"[stage24] {len(ids)} texts of the backend, every one translated (placeholders and glossary words kept)")


def test_layer_messages_go_through_the_translation():
    """Stage 38 — a layer never tells the user a bare English literal: what ``_bad``, ``_fail``, ``ShapeError`` and
    ``GraphError`` say (and their hints), ``_rank``'s description and ``_require_shape``'s ``what`` go through tr()
    or N_() (a shape's notation alone, such as "(C,H,W)", needs no words)."""
    import ast
    import re as _re

    def bare(a) -> bool:
        if isinstance(a, ast.JoinedStr):
            return True
        return (isinstance(a, ast.Constant) and isinstance(a.value, str) and a.value.strip() != ""
                and not _re.fullmatch(r"\([\w ,]+\)", a.value))

    root = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "mlconstructor", "layers")
    found = []
    for fname in sorted(os.listdir(root)):
        if not fname.endswith(".py"):
            continue
        with open(os.path.join(root, fname), encoding="utf-8") as fh:
            tree = ast.parse(fh.read())
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            f = node.func
            name = f.attr if isinstance(f, ast.Attribute) else f.id if isinstance(f, ast.Name) else ""
            texts = []
            if name in ("_bad", "_fail", "ShapeError", "GraphError"):
                texts += node.args[:1] + [k.value for k in node.keywords if k.arg == "hint"]
            if name == "_require_shape":
                texts += node.args[2:3] + [k.value for k in node.keywords if k.arg == "what"]
            if name == "_rank":
                texts += node.args[3:4] + [k.value for k in node.keywords if k.arg == "what"]
            found += [f"{fname}:{a.lineno} {name}: {ast.unparse(a)[:80]}" for a in texts if bare(a)]
    assert not found, found
    print("[stage38] every message of a layer goes through the translation (no bare English literal)")


def test_backend_speaks_russian():
    """In Russian: the palette, the error catalogue, the library — and every problem of the 49 broken
    graphs, with its fixes, has no English phrase left."""
    with language("ru"):
        info = {l.type: l for l in mlc.catalog()}
        assert _CYR.search(info["Linear"].doc) and _CYR.search(info["Conv2d"].params[0].label or ""), info["Linear"]
        assert info["Linear"].type == "Linear" and info["ReLU"].label == "ReLU"  # names stay names
        cat = mlc.error_catalog()
        assert all(_CYR.search(e.title) and _CYR.search(e.why) for e in cat.entries)
        assert all(_CYR.search(v) for v in cat.glossary.values()) and set(cat.glossary) >= {"shape", "batch"}
        assert all(_CYR.search(a.description) for a in list_architectures())
        # a connection's choices: the selector's labels, descriptions and settings
        conv = GraphSpec.model_validate(CNN_MLP)
        opts = mlc.connection_options(conv, conv.edges[0][0] if isinstance(conv.edges[0], (list, tuple)) else conv.edges[0].source,
                                      conv.edges[0][1] if isinstance(conv.edges[0], (list, tuple)) else conv.edges[0].target)
        assert opts.options and all(_CYR.search(o.label) and _CYR.search(o.description) for o in opts.options), opts.options
        assert all(_CYR.search(p.label or "") for o in opts.options for p in o.params), [p.label for o in opts.options for p in o.params]
        left = []
        for name in BROKEN_GRAPHS:
            spec = _broken(name)
            node_ids = {n.id for n in spec.nodes}
            d = mlc.diagnose(spec)
            for p in d.problems + d.warnings:
                for text in [p.title, p.message, p.why, p.todo, *[f.label for f in p.fixes], *p.terms.values()]:
                    left += [(name, text, e) for e in _english_left(text or "", node_ids)]
        assert not left, left[:8]
    # and English stays English
    assert not _CYR.search(mlc.diagnose(_broken("port_order")).problems[0].title)
    print(f"[stage24] Russian: palette, catalogue, library and {len(BROKEN_GRAPHS)} broken graphs, no English left")


def test_language_follows_the_request():
    assert lang_from_header("ru") == "ru" and lang_from_header("ru-RU,ru;q=0.9,en;q=0.8") == "ru"
    assert lang_from_header("en-US,en;q=0.9,ru;q=0.5") == "en" and lang_from_header("de-DE") == "en"
    assert lang_from_header(None) == "en" and lang_from_header("") == "en"
    st, en = _asgi("GET", "/layers")
    st2, ru = _asgi("GET", "/layers", extra_headers=[(b"accept-language", b"ru")])
    assert st == 200 and st2 == 200
    en_lin = next(l for l in en if l["type"] == "Linear")
    ru_lin = next(l for l in ru if l["type"] == "Linear")
    assert not _CYR.search(en_lin["doc"]) and _CYR.search(ru_lin["doc"]), (en_lin["doc"], ru_lin["doc"])
    raw = json.dumps(_broken("no_connection").model_dump()).encode()
    st3, diag = _asgi("POST", "/diagnose", raw, extra_headers=[(b"accept-language", b"ru-RU,ru;q=0.9")])
    assert st3 == 200 and diag["problems"] and _CYR.search(diag["problems"][0]["title"]), diag
    st4, health = _asgi("GET", "/health")
    assert health["api"] == mlc.API_LEVEL >= 24
    print("[stage24] HTTP: Accept-Language picks the language of /layers and /diagnose; API 24")


def test_numbers_agree_in_russian():
    from mlconstructor.i18n import tr as _tr

    with language("ru"):
        assert [plural(n, "node") for n in (1, 2, 5, 11, 21, 22, 112)] == [
            "1 нода", "2 ноды", "5 нод", "11 нод", "21 нода", "22 ноды", "112 нод"]
        # Stage 38: Russian writes 1 234 (a no-break space between thousands) and 0,001
        assert plural(3, "row") == "3 строки" and plural(1234, "number", grouped=True) == "1\u00a0234 числа"
        assert plural(1235, "number", grouped=True) == "1\u00a0235 чисел"
        assert _tr("Set the learning rate to {good:g}", good=0.001).endswith("0,001")
        assert _tr("{type_name} “{id}”: “{label}” {rule}, got {v}", type_name="Dropout", id="d", label="p",
                   rule="", v=1.5).endswith("1,5") and _tr("{n!r}", n=0.5) == "0.5"  # a repr stays as Python writes it
    assert plural(1, "node") == "1 node" and plural(2, "class") == "2 classes"
    assert plural(1234, "number", grouped=True) == "1,234 numbers"
    assert all(len(forms) == 5 for forms in NOUNS.values())
    print("[stage24] numbers agree with their nouns in Russian (1 нода, 2 ноды, 5 нод)")


# --------------------------------------------------------------------------- #
# Stage 25 — try the model
# --------------------------------------------------------------------------- #
import numpy as np  # noqa: E402

from mlconstructor.predict import class_labels, fit_picture, mnist_like  # noqa: E402
from mlconstructor.weights import fit_state_dict as _fit_sd  # noqa: E402
from mlconstructor.weights import load_run as _load_run  # noqa: E402


def _offline_probs(spec_dict: dict, run_id: str, x) -> list[float]:
    """What a run's weights make of ``x``, computed here without /predict — the offline result."""
    model, _b = mlc.build_model(GraphSpec.model_validate(spec_dict))
    mapped, _how = _fit_sd(model, _load_run(run_id)["state_dict"])
    model.load_state_dict(mapped)
    model.eval()
    with torch.no_grad():
        scores = model(torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))[None])
    return torch.softmax(scores[0].double(), dim=-1).tolist()


def _stroke_digit(size: int = 84) -> np.ndarray:
    """A "1" drawn the way the page draws: white strokes on black, off-centre."""
    img = np.zeros((size, size), dtype=np.float32)
    img[size // 8: size - size // 6, size // 2 - 3: size // 2 + 3] = 255
    img[size // 8: size // 8 + 6, size // 2 - 12: size // 2 + 3] = 255
    return img


def test_predict_matches_the_offline_result():
    """/predict gives exactly what the run's weights compute offline — for a row, for a picture
    brought to the Input's size, and for a drawn digit made MNIST-like."""
    st, res = _post("/train", RUN_MLP)
    run = res["run_id"]
    n = next(nd for nd in RUN_MLP["nodes"] if nd["type"] == "Input")["params"]["shape"][0]
    rng = np.random.default_rng(25)
    for _ in range(3):
        row = rng.normal(size=n).round(3).tolist()
        st, p = _post("/predict", {"spec": RUN_MLP, "run_id": run, "input": row})
        assert st == 200, p
        off = _offline_probs(RUN_MLP, run, row)
        assert np.allclose(p["probs"], off, atol=1e-12) and abs(sum(p["probs"]) - 1) < 1e-9, (p["probs"], off)
        assert p["prediction"] == int(np.argmax(off)) and p["confidence"] == max(p["probs"])
        assert [t["index"] for t in p["top"]] == sorted(range(len(off)), key=lambda i: (-off[i], i))[:3]
        assert p["labels"] == [str(i) for i in range(len(off))] and p["note"] is None
    # a picture network: a drawing, brought to the Input's size, gives the offline result too
    cnn = {**CNN_MLP, "train": {**CNN_MLP["train"], "dataset": "blobs", "epochs": 1, "samples": 256}}
    st, r2 = _post("/train", cnn)
    img = _stroke_digit()
    st, p2 = _post("/predict", {"spec": cnn, "run_id": r2["run_id"], "image": img.tolist(), "invert": "no"})
    seen = fit_picture(img, (1, 28, 28), "no")
    assert st == 200 and np.allclose(p2["probs"], _offline_probs(cnn, r2["run_id"], seen), atol=1e-12), p2
    # MNIST: the same weights, the graph set to MNIST — the drawing is made like MNIST's digits
    mn = {**cnn, "train": {**cnn["train"], "dataset": "mnist"}}
    st, p3 = _post("/predict", {"spec": mn, "run_id": r2["run_id"], "image": img.tolist()})
    want = mnist_like(img)[None]
    assert st == 200 and np.allclose(np.asarray(p3["input_used"]), want, atol=1e-4), p3.get("note")
    assert np.allclose(p3["probs"], _offline_probs(mn, r2["run_id"], want), atol=1e-12)
    assert "MNIST" in p3["note"]
    print(f"[stage25] /predict = the offline result for rows, a picture and a drawn digit made MNIST-like "
          f"(guess {p3['prediction']} at {p3['confidence']:.3f})")


def test_pictures_are_made_like_the_training_ones():
    img = _stroke_digit()
    out = mnist_like(img)
    ys, xs = np.nonzero(out > 0.1)
    assert out.shape == (28, 28) and max(ys.max() - ys.min(), xs.max() - xs.min()) + 1 <= 20
    m = out.sum()
    cy = float((np.arange(28)[:, None] * out).sum() / m)
    cx = float((np.arange(28)[None, :] * out).sum() / m)
    assert abs(cy - 13.5) <= 0.6 and abs(cx - 13.5) <= 0.6, (cy, cx)  # centred by its mass, as MNIST is
    assert np.allclose(mnist_like(255 - img), out)  # dark ink on light paper is turned around
    assert np.allclose(mnist_like(img / 255), out)  # 0…1 values read the same as 0…255
    assert not mnist_like(np.zeros((40, 40))).any()  # nothing drawn: an empty picture
    small = np.zeros((10, 10))
    small[2:8, 4:6] = 255
    ys2, _xs2 = np.nonzero(mnist_like(small) > 0.1)
    assert ys2.max() - ys2.min() + 1 == 20  # a tiny drawing is enlarged to MNIST's 20 px
    pic = fit_picture(np.full((64, 48), 128.0), (3, 32, 32))
    assert pic.shape == (3, 32, 32) and np.allclose(pic, 128 / 255, atol=1e-6)
    assert class_labels("cifar10", 10)[:2] == ["airplane", "automobile"]
    assert class_labels("mnist", 10) == [str(i) for i in range(10)] and class_labels("blobs", 3) == ["0", "1", "2"]
    with language("ru"):
        assert class_labels("cifar10", 10)[:3] == ["самолёт", "автомобиль", "птица"]
    print("[stage25] a drawing is made MNIST-like (white on black, 20×20, centred by mass); pictures resized; "
          "CIFAR-10 names in both languages")


def test_predict_explains_what_does_not_fit():
    st, res = _post("/train", RUN_MLP)
    run = res["run_id"]
    for body in ({"input": [1, 2, 3]}, {"image": [[0, 255], [255, 0]]}, {}):
        st, bad = _post("/predict", {"spec": RUN_MLP, "run_id": run, **body})
        assert st == 422 and bad["error"]["code"] == "predict_input", bad
    st, gone = _post("/predict", {"spec": RUN_MLP, "run_id": "0123456789abcdef", "input": [0.0]})
    assert st == 404, gone
    ae = {"nodes": [{"id": "in", "type": "Input", "params": {"shape": [8]}},
                    {"id": "enc", "type": "Linear", "params": {"out_features": 3}},
                    {"id": "dec", "type": "Linear", "params": {"out_features": 8}},
                    {"id": "out", "type": "Output", "params": {"any_shape": True}}],
          "edges": [["in", "enc"], ["enc", "dec"], ["dec", "out"]],
          "train": {"dataset": "blobs", "epochs": 1}}
    st, gen = _post("/predict", {"spec": ae, "run_id": run, "input": [0.0] * 8})
    assert st == 422 and gen["error"]["code"] == "predict_needs_classifier", gen
    body = json.dumps({"spec": RUN_MLP, "run_id": run, "input": [1, 2, 3]}).encode()
    st, ru = _asgi("POST", "/predict", body, extra_headers=[(b"accept-language", b"ru")])
    assert st == 422 and _CYR.search(ru["error"]["title"]) and _CYR.search(ru["detail"]), ru
    st, health = _asgi("GET", "/health")
    assert health["api"] == mlc.API_LEVEL >= 25
    print("[stage25] a wrong input, no input, a gone run and a generative network are explained (in Russian too)")


# --------------------------------------------------------------------------- #
# Stage 26 — inside the model
# --------------------------------------------------------------------------- #
import math  # noqa: E402

from mlconstructor.watch import GRAD_BINS, VANISH_RATIO, WEIGHT_BINS, LayerWatch, grads_hist  # noqa: E402


def _deep_sigmoid(depth: int = 8) -> dict:
    """A deep stack of Sigmoids without normalization: the classic network whose gradients fade."""
    nodes = [{"id": "in", "type": "Input", "params": {"shape": [16]}}]
    edges, prev = [], "in"
    for i in range(depth):
        nodes += [{"id": f"fc{i}", "type": "Linear", "params": {"out_features": 32}},
                  {"id": f"s{i}", "type": "Sigmoid", "params": {}}]
        edges += [[prev, f"fc{i}"], [f"fc{i}", f"s{i}"]]
        prev = f"s{i}"
    nodes += [{"id": "head", "type": "Linear", "params": {"out_features": 4}}, {"id": "out", "type": "Output", "params": {}}]
    edges += [[prev, "head"], ["head", "out"]]
    return {"nodes": nodes, "edges": edges,
            "train": {"dataset": "blobs", "epochs": 4, "lr": 0.1, "optimizer": "sgd", "samples": 1024, "num_classes": 4}}


def _library(arch: str, dataset: str, **train) -> dict:
    """A library architecture on MNIST or CIFAR-10 — its Input set to the dataset's pictures (and a ViT's
    patches to a size that divides them) — trained small."""
    spec = get_architecture(arch).model_dump()
    shape = [1, 28, 28] if dataset == "mnist" else [3, 32, 32]
    nodes = []
    for nd in spec["nodes"]:
        if nd["type"] == "Input":
            nd = {**nd, "params": {**nd["params"], "shape": shape}}
        if nd["type"] == "PatchEmbed" and dataset == "cifar10":
            nd = {**nd, "params": {**nd["params"], "patch_size": 8}}
        nodes.append(nd)
    return {**spec, "nodes": nodes,
            "train": {**spec["train"], "dataset": dataset, "samples": 400, "epochs": 2, "batch_size": 64, **train}}


def test_layers_are_watched_while_training():
    """Every layer with weights is followed, in the graph's order: a snapshot before training and
    after every epoch. The weights' histogram holds every weight, the gradients' every gradient."""
    st, r = _post("/train", RUN_MLP)
    assert st == 200, r
    _model, build = mlc.build_model(GraphSpec.model_validate(RUN_MLP))
    sizes = {lay.id: lay.num_params for lay in build.layers if lay.num_params}
    assert [t["id"] for t in r["layers"]] == list(sizes) and r["layers_total"] == len(sizes), r["layers"]
    epochs = RUN_MLP["train"]["epochs"]
    for t in r["layers"]:
        assert t["epochs"] == list(range(epochs + 1)) and t["params"] == sizes[t["id"]] and t["type"] == "Linear"
        for h in t["weights"]:
            assert len(h["counts"]) == WEIGHT_BINS and sum(h["counts"]) == t["params"] and h["lo"] < h["hi"], h
        assert t["grads"][0] is None and t["grad_rms"][0] is None  # before training: no gradients yet
        for h in t["grads"][1:]:
            assert len(h["counts"]) == GRAD_BINS and sum(h["counts"]) + h["zeros"] == t["params"], h
        assert all(v is not None and v > 0 for v in t["grad_rms"][1:]) and not any(t["broken"])
        assert t["weights"][0] != t["weights"][-1] and len(t["weight_rms"]) == epochs + 1  # the weights moved
    assert r["grad_warnings"] == [] and r["early_stop"] == 0 and r["best_epoch"] is None
    assert r["stopped_epoch"] is None and r["diverged_step"] is None
    # a long run keeps a snapshot every few epochs, the last one always
    long = {**RUN_MLP, "train": {**RUN_MLP["train"], "epochs": 45, "samples": 128}}
    st, r2 = _post("/train", long)
    ep = r2["layers"][0]["epochs"]
    assert ep[0] == 0 and ep[-1] == 45 and len(ep) <= 32 and ep == sorted(set(ep)), ep
    print(f"[stage26] {len(sizes)} layers followed over {epochs} epochs (histograms of every weight and gradient); "
          f"a 45-epoch run keeps {len(ep)} snapshots")


def test_gradients_that_vanish_or_explode_are_told():
    """Gradients fading on the way back to the input, and steps so big the numbers break, are told in
    plain words; a run whose numbers break stops before the step and keeps weights that work."""
    st, r = _post("/train", _deep_sigmoid())
    v = [w for w in r["grad_warnings"] if w["kind"] == "vanishing"]
    assert len(v) == 1 and v[0]["ids"][0] == "fc0" and "head" not in v[0]["ids"] and v[0]["value"] < VANISH_RATIO, r["grad_warnings"]
    rms = {t["id"]: t["grad_rms"][-1] for t in r["layers"]}
    assert rms["fc0"] < rms["fc4"] < rms["fc7"] < rms["head"], rms  # fainter and fainter towards the input
    body = json.dumps(_deep_sigmoid()).encode()
    st, ru = _asgi("POST", "/train", body, extra_headers=[(b"accept-language", b"ru")])
    assert st == 200 and _CYR.search(ru["grad_warnings"][0]["text"]) and "млн" in ru["grad_warnings"][0]["text"], ru["grad_warnings"]
    # a step far too big: training stops before the step that would break the weights, and says why
    hot = {**RUN_MLP, "train": {**RUN_MLP["train"], "lr": 1e4, "optimizer": "sgd"}}
    st, h = _post("/train", hot)
    assert st == 200 and h["diverged_step"] and h["steps"] == h["diverged_step"] - 1, h.get("detail")
    e = [w for w in h["grad_warnings"] if w["kind"] == "exploding"]
    assert e and set(e[0]["ids"]) == {t["id"] for t in h["layers"]} and "count" in e[0]["text"], h["grad_warnings"]
    assert any("broke down at step" in w for w in h["warnings"]) and all(math.isfinite(x) for x in h["loss_curve"])
    assert h["final_loss"] is None or math.isfinite(h["final_loss"])
    assert all(bool(torch.isfinite(t).all()) for t in _load_run(h["run_id"])["state_dict"].values())
    st, text = _post_raw_stream("/train/stream", hot)
    events = [json.loads(line) for line in text.splitlines() if line.strip()]  # every line is JSON: no NaN
    stop = [ev for ev in events if ev["type"] == "stopped"]
    assert stop and stop[0]["reason"] == "diverged" and stop[0]["step"] == h["diverged_step"], stop
    assert events[-1]["type"] == "done" and events[-1]["result"]["diverged_step"] == h["diverged_step"]
    # the two ways of exploding, told apart: huge numbers, or no numbers at all
    two = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Linear(4, 2))
    w = LayerWatch(two, epochs=1)
    w.snapshot(0)
    for p in two.parameters():
        p.grad = torch.full_like(p, 50.0)
    assert w.after_backward()
    w.snapshot(1)
    big = w.warnings()
    assert [x.kind for x in big] == ["exploding"] and big[0].value == 50.0 and "huge" in big[0].text, big
    w2 = LayerWatch(two, epochs=1)
    w2.snapshot(0)
    for p in two.parameters():
        p.grad = torch.full_like(p, float("nan"))
    assert not w2.after_backward()
    w2.finish(1)
    broke = w2.warnings()
    assert broke[0].kind == "exploding" and broke[0].value is None and "count" in broke[0].text, broke
    # sizes beyond the histogram's 1e-12…1e2 land in its end bins; exact zeros are counted apart
    gh = grads_hist(torch.tensor([0.0, 1e-20, -1e-3, 1e9, float("inf")]))
    assert gh.zeros == 1 and gh.counts[0] == 1 and gh.counts[-1] == 2 and sum(gh.counts) == 4, gh
    print(f"[stage26] vanishing told (fc0's gradients {rms['head'] / rms['fc0']:.1e} times fainter than the head's), "
          f"exploding told; lr 1e4 stopped at step {h['diverged_step']} with working weights")


def test_early_stopping_keeps_the_best_epoch():
    """Early stopping on the held-out loss: training stops once it has not improved for `early_stop`
    epochs, and the weights of the best epoch are the ones kept and measured."""
    patience = 2
    spec = {**RUN_MLP, "train": {**RUN_MLP["train"], "epochs": 60, "early_stop": patience}}
    st, r = _post("/train", spec)
    assert st == 200, r
    s, b = r["stopped_epoch"], r["best_epoch"]
    assert s is not None and s < 60 and b == s - patience and r["early_stop"] == patience, (s, b)
    curve = r["val_loss_curve"]
    assert len(curve) == s and len(r["acc_curve"]) == s and curve[b - 1] <= min(curve) + 1e-4
    assert abs(r["final_val_loss"] - curve[b - 1]) < 1e-9, (r["final_val_loss"], curve[b - 1])  # the best epoch's weights
    assert abs(r["final_val_accuracy"] - r["val_acc_curve"][b - 1]) < 1e-9
    assert r["layers"][0]["epochs"][-1] == s
    st, text = _post_raw_stream("/train/stream", spec)
    events = [json.loads(line) for line in text.splitlines() if line.strip()]
    stop = [ev for ev in events if ev["type"] == "stopped"]
    assert stop == [{"type": "stopped", "reason": "early", "epoch": s, "best_epoch": b, "step": None}], stop
    # without held-out rows there is nothing to watch: it says so and trains every epoch
    st, r0 = _post("/train", {**spec, "train": {**spec["train"], "val_fraction": 0.0, "test_fraction": 0.0, "epochs": 4}})
    assert r0["stopped_epoch"] is None and r0["early_stop"] == 0 and len(r0["acc_curve"]) == 4
    assert any("Early stopping" in w for w in r0["warnings"]), r0["warnings"]
    # a network that generates: it says so too
    st, g = _post("/train", {**_AUTOENCODER, "train": {**_AUTOENCODER["train"], "early_stop": 2, "epochs": 2}})
    assert st == 200 and any("Early stopping" in w for w in g["warnings"]) and g["layers"], g.get("detail")
    print(f"[stage26] early stopping: stopped after epoch {s} of 60, kept epoch {b}'s weights "
          f"(held-out loss {r['final_val_loss']:.4f})")


def test_inspect_tells_what_is_confused():
    """/inspect: the confusion matrix of the held-out rows (rows: the right class, columns: the answer),
    every class's numbers, and the surest mistakes first — one cell's on request."""
    spec = _library("cnn", "mnist", epochs=1, samples=300)
    st, r = _post("/train", spec)
    run = r["run_id"]
    st, ins = _post("/inspect", {"spec": spec, "run_id": run})
    assert st == 200 and ins["part"] == "validation" and ins["samples"] == r["val_samples"], ins
    C = np.asarray(ins["confusion"])
    assert C.shape == (10, 10) and C.sum() == ins["samples"] and abs(np.trace(C) / C.sum() - ins["accuracy"]) < 1e-12
    assert abs(ins["accuracy"] - r["final_val_accuracy"]) < 1e-6  # the very rows training measured
    for c in ins["classes"]:
        i = c["index"]
        row = C[i].copy()
        assert c["count"] == row.sum() and c["correct"] == C[i, i] and c["label"] == str(i)
        assert c["accuracy"] == (C[i, i] / row.sum() if row.sum() else None)
        assert c["precision"] == (C[i, i] / C[:, i].sum() if C[:, i].sum() else None)
        row[i] = 0
        assert c["confused_with"] == (int(np.argmax(row)) if row.max() else None) and c["confused_count"] == row.max()
    ms = ins["mistakes"]
    assert ins["mistakes_total"] == C.sum() - np.trace(C) > 0 and len(ms) == min(48, ins["mistakes_total"])
    assert all(m["true"] != m["answer"] and m["prob"] >= m["true_prob"] for m in ms)
    assert [m["prob"] for m in ms] == sorted((m["prob"] for m in ms), reverse=True)  # the surest first
    assert all((m["image"]["w"], m["image"]["h"], m["image"]["c"]) == (28, 28, 1) for m in ms)
    t, a = ms[0]["true"], ms[0]["answer"]
    st, cell = _post("/inspect", {"spec": spec, "run_id": run, "pair": [t, a], "limit": 3})
    assert cell["mistakes_total"] == C[t, a] and cell["pair"] == [t, a] and len(cell["mistakes"]) == min(3, C[t, a])
    assert all(m["true"] == t and m["answer"] == a for m in cell["mistakes"])
    # a mistake's index leads Activations to the very same row
    st, act = _post("/activations", {"spec": spec, "run_id": run, "index": ms[0]["index"]})
    brief = ({k: act.get(k) for k in ("true", "prediction", "confidence")}, {k: ms[0][k] for k in ("true", "answer", "prob")})
    assert st == 200 and act["true"] == t and act["prediction"] == a and abs(act["confidence"] - ms[0]["prob"]) < 1e-6, brief
    assert act["input"]["data"] == ms[0]["image"]["data"]
    # vector rows have no pictures; a run that keeps no held-out rows says its numbers flatter it
    flat = {**RUN_MLP, "train": {**RUN_MLP["train"], "val_fraction": 0.0, "test_fraction": 0.0, "epochs": 1, "lr": 0.001}}
    st, r2 = _post("/train", flat)
    st, i2 = _post("/inspect", {"spec": flat, "run_id": r2["run_id"]})
    assert i2["part"] == "training" and i2["note"] and all(m["image"] is None for m in i2["mistakes"]), i2["note"]
    st, other = _post("/inspect", {"spec": {**spec, "train": {**spec["train"], "seed": 7}}, "run_id": run})
    assert other["same_split"] is False and other["warnings"]
    st, gone = _post("/inspect", {"spec": spec, "run_id": "0123456789abcdef"})
    assert st == 404, gone
    st, gen = _post("/inspect", {"spec": _AUTOENCODER, "run_id": run})
    assert st == 422 and gen["error"]["code"] == "inside_needs_classifier", gen
    st, ru = _asgi("POST", "/inspect", json.dumps({"spec": _AUTOENCODER, "run_id": run}).encode(),
                   extra_headers=[(b"accept-language", b"ru")])
    assert st == 422 and _CYR.search(ru["error"]["title"]) and _CYR.search(ru["detail"]), ru
    print(f"[stage26] /inspect: {ins['samples']} held-out digits, {ins['mistakes_total']} mistakes "
          f"(surest: {t} taken for {a} at {ms[0]['prob']:.2f}); one cell, vector rows, refusals")


def test_activations_show_every_convolution():
    """/activations: every convolution's most active maps for one example, the first one's filters, the
    example as the network reads it — for a held-out row or a drawing made as Try it makes it."""
    spec = _library("cnn", "mnist", epochs=1, samples=300)
    st, r = _post("/train", spec)
    run = r["run_id"]
    st, a = _post("/activations", {"spec": spec, "run_id": run, "index": 0, "channels": 8})
    assert st == 200 and [lay["id"] for lay in a["layers"]] == ["conv1", "conv2"], a
    c1, c2 = a["layers"]
    assert (c1["shape"], c1["total"], c2["shape"], c2["total"]) == ([16, 28, 28], 16, [32, 14, 14], 32)
    for lay in a["layers"]:
        assert len(lay["maps"]) == len(lay["channels"]) == 8 and lay["channels"] == sorted(lay["channels"])
        for m in lay["maps"]:
            px = np.frombuffer(base64.b64decode(m["data"]), dtype=np.uint8)
            assert (m["w"], m["h"], m["c"]) == (lay["shape"][2], lay["shape"][1], 1) and px.size == m["w"] * m["h"]
            assert px.max() == 255 or px.min() == px.max()  # each map scaled to its own range
    # the most active channels, computed here with a hook
    model, _b = mlc.build_model(GraphSpec.model_validate(spec))
    mapped, _how = _fit_sd(model, _load_run(run)["state_dict"])
    model.load_state_dict(mapped)
    model.eval()
    seen = {}
    hook = model._mods[model._key("conv2")].register_forward_hook(lambda m, i, o: seen.setdefault("o", o))
    x = torch.from_numpy(np.frombuffer(base64.b64decode(a["input"]["data"]), dtype=np.uint8).astype(np.float32) / 255)
    with torch.no_grad():
        model(x.reshape(1, 1, 28, 28))
    hook.remove()
    strength = seen["o"][0].abs().mean(dim=(1, 2))
    assert sorted(torch.argsort(-strength)[:8].tolist()) == c2["channels"]
    f = a["filters"]
    assert f["id"] == "conv1" and f["shape"] == [16, 1, 3, 3] and len(f["images"]) == f["total"] == 16
    assert (f["images"][0]["w"], f["images"][0]["c"]) == (3, 1)
    assert (a["input"]["w"], a["input"]["c"]) == (28, 1) and a["true"] is not None and a["label"] == str(a["true"])
    # a drawing of your own, made as Try it makes it: the same answer as /predict
    img = _stroke_digit().tolist()
    st, d = _post("/activations", {"spec": spec, "run_id": run, "image": img})
    st2, p = _post("/predict", {"spec": spec, "run_id": run, "image": img})
    assert st == 200 and d["index"] is None and d["true"] is None and d["prediction"] == p["prediction"]
    assert abs(d["confidence"] - p["confidence"]) < 1e-12 and len(d["layers"]) == 2
    st, bad = _post("/activations", {"spec": spec, "run_id": run, "index": 10 ** 6})
    assert st == 422 and bad["error"]["code"] == "predict_input", bad
    # a network without convolutions: nothing to map, said so
    st, rm = _post("/train", RUN_MLP)
    st, m0 = _post("/activations", {"spec": RUN_MLP, "run_id": rm["run_id"], "index": 0})
    assert st == 200 and m0["layers"] == [] and m0["filters"] is None and m0["note"] and m0["input"] is None
    print("[stage26] /activations: conv1 16×28×28 and conv2 32×14×14 (the 8 most active maps), 16 filters 3×3; "
          "a drawing answered as /predict does")


def test_inside_views_work_for_the_library_on_mnist_and_cifar10():
    """Stage 26's "done when": every view works for the library's picture classifiers — the CNN, the
    ResNet and the mini ViT — on MNIST and on CIFAR-10."""
    convs = {"cnn": ["conv1", "conv2"],
             "resnet": ["stem_conv", "b1_conv1", "b1_conv2", "b2_conv1", "b2_proj", "b2_conv2"],
             "vit": ["patches.proj"]}
    done = []
    for arch in ("cnn", "resnet", "vit"):
        for ds, ch in (("mnist", 1), ("cifar10", 3)):
            spec = _library(arch, ds)
            st, r = _post("/train", spec)
            assert st == 200 and r["layers"] and all(t["epochs"] == [0, 1, 2] for t in r["layers"]), (arch, ds, r.get("detail"))
            st, ins = _post("/inspect", {"spec": spec, "run_id": r["run_id"], "limit": 6})
            assert st == 200 and np.asarray(ins["confusion"]).shape == (10, 10) and ins["samples"] == r["val_samples"], (arch, ds)
            assert len(ins["mistakes"]) == min(6, ins["mistakes_total"]) and all(m["image"]["c"] == ch for m in ins["mistakes"])
            assert ins["labels"][0] == ("airplane" if ds == "cifar10" else "0")
            st, act = _post("/activations", {"spec": spec, "run_id": r["run_id"], "index": 0})
            assert st == 200 and [lay["id"] for lay in act["layers"]] == convs[arch] and act["input"]["c"] == ch, (arch, ds)
            assert act["filters"]["shape"][1] == ch and act["filters"]["images"][0]["c"] == ch
            done.append(f"{arch}/{ds} {ins['accuracy']:.2f}")
    print(f"[stage26] inside views for the library on MNIST and CIFAR-10: {', '.join(done)}")


# --------------------------------------------------------------------------- #
# Stage 27 — datasets as tables
# --------------------------------------------------------------------------- #
from datetime import datetime, timezone  # noqa: E402

from mlconstructor.schema import MAX_TABLE_ROWS, ColumnStats, ProjectFile, TableView  # noqa: E402
from mlconstructor.tables import TOP_MAX, column_stats, time_value  # noqa: E402

TABLE_CASES_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                                "frontend", "src", "app", "core", "table-cases.json")


def test_columns_are_described_by_their_type():
    """A column's statistics follow its type: numbers, categories (the class balance), text (its
    lengths), points in time — empty cells and values of another type counted apart."""
    st = column_stats("number", [1, 2, 3, None, "x", 4, float("nan"), True])
    assert (st.count, st.missing, st.invalid, st.unique) == (4, 2, 2, 4), st  # NaN is empty; a word or a yes is not a number
    xs = _np.array([1, 2, 3, 4.0])
    assert (st.min, st.max) == (1, 4) and abs(st.mean - xs.mean()) < 1e-12 and abs(st.std - xs.std()) < 1e-12, st
    assert len(st.hist.counts) == 20 and sum(st.hist.counts) == 4 and st.hist.counts[0] == st.hist.counts[-1] == 1, st.hist
    one = column_stats("number", [5, 5, 5])
    assert one.hist.counts == [3] and one.std == 0 and one.unique == 1, one
    assert column_stats("number", []).model_dump() == ColumnStats().model_dump()
    huge = column_stats("number", [1e308, -1e308, 1e308])  # too big to average: no made-up numbers
    assert huge.count == 3 and huge.mean is None and huge.hist is None, huge
    cat = column_stats("category", ["b", "a", "b", 2, 1.0, 1, None, ""])
    assert (cat.count, cat.missing, cat.unique) == (6, 2, 4), cat
    # the most frequent first; on a tie numbers (smallest first) before words (in order)
    assert [(t.value, t.count) for t in cat.top] == [(1, 2), ("b", 2), (2, 1), ("a", 1)], cat.top
    many = column_stats("category", [f"c{i}" for i in range(TOP_MAX + 7)])
    assert len(many.top) == TOP_MAX and many.others == 7 and many.unique == TOP_MAX + 7
    txt = column_stats("text", ["ab", "abcd", "", None, 5, "мир"])
    assert (txt.count, txt.missing, txt.invalid, txt.unique, txt.min, txt.max, txt.mean) == (3, 2, 1, 3, 2, 4, 3), txt
    tm = column_stats("time", ["2024-03-01", "2024-03-02", "never", None, "2024-03-01T00:00Z"])
    assert (tm.count, tm.invalid, tm.missing, tm.unique) == (3, 1, 1, 2) and tm.max - tm.min == 86_400_000, tm
    # a moment written in several ways is one moment; an impossible date is none
    assert time_value("2024-03-01") == time_value("01.03.2024") == time_value("2024-03-01T03:00+03:00") == 1709251200000
    assert time_value("2024-03-01T14:30:05.250Z") - time_value("2024-03-01") == (14 * 3600 + 30 * 60 + 5) * 1000 + 250
    assert time_value("2024-02-29") and time_value("2000-02-29") and not time_value("2023-02-29") and not time_value("1900-02-29")
    assert not any(time_value(s) for s in ("2024-13-01", "2024-03-01T24:00", "yesterday", "2024/03/01", 1709251200000, None))
    when = datetime.fromtimestamp(time_value("1999-12-31 23:59:59") / 1000, tz=timezone.utc)
    assert when == datetime(1999, 12, 31, 23, 59, 59, tzinfo=timezone.utc), when
    print("[stage27] a column is described by its type: numbers, the class balance, text lengths, points in time")


def _wiring_cases() -> list[dict]:
    """Stage 28 — tables wired to a network and what the backend makes of them: the task, the input
    features by name, the classes, the rows that train (core/mapping.ts must agree)."""
    from mlconstructor.mapping import wire as _wire
    from mlconstructor.schema import TrainSpec as _Spec

    num = lambda n: {"name": n, "type": "number"}  # noqa: E731
    cat = lambda n: {"name": n, "type": "category"}  # noqa: E731
    cases = [
        ({"columns": [num("sl"), num("sw"), cat("species")],
          "rows": [[5.1, 3.5, "setosa"], [7.0, 3.2, "versicolor"], [6.3, 3.3, "virginica"], [4.9, 3.0, "setosa"]]}, None),
        ({"columns": [num("x1"), num("x2"), cat("label")], "rows": [[1, 2, 0], [3, 4, 2], [5, 6, 1], [7, 8, None]]}, None),
        ({"columns": [num("x"), cat("city"), num("price")],
          "rows": [[1, 3, 10.5], [2, "blue", 11], [3, "red", 12.25], [4, 10, None], [5, 2, 14], [6, "blue", "n/a"]]},
         {"inputs": [{"column": "x", "scale": "zscore"}, {"column": "city"}], "target": "price"}),
        ({"columns": [num("a"), cat("c"), {"name": "t", "type": "time"}, num("g"), cat("y")],
          "rows": [[1, "b", "2024-01-02", 5, "yes"], [2, "a", "2024-01-01", None, "no"], [3, "a", "2024-01-03", 7, 2.5],
                   [4, None, "2024-01-05", 9, "yes"], [5, "b", "2024-01-04", 3, "no"]]},
         {"inputs": [{"column": "a", "log": True}, {"column": "c", "encode": "label", "fill": "mode"}, {"column": "t"},
                     {"column": "g", "fill": "drop"}], "target": "y"}),
        ({"columns": [num("n"), num("score")], "rows": [[1, 0], [2, 1], [3, 0], [4, 1]]},
         {"inputs": [{"column": "n"}], "target": "score", "task": "classification"}),
        ({"columns": [num("x"), num("grade")], "rows": [[1, 0], [2, 2], [3, 2], [4, 0], [5, 2]]},
         {"inputs": [{"column": "x"}], "target": "grade", "task": "classification"}),  # whole numbers: class 1 has no row
    ]
    out = []
    for table, mapping in cases:
        w = _wire(_Spec(dataset="custom", table=table, mapping=mapping))
        out.append({"table": table, "mapping": mapping, "task": w.fit.task, "features": w.fit.features,
                    "classes": w.fit.classes, "rows": w.kept})
    return out


def _table_cases() -> dict:
    """The cases the editor's table.ts is checked against: a column's values and what the backend
    makes of them (column_stats), and texts read as points in time (time_value) — written by the
    backend (frontend/src/app/core/table-cases.json)."""
    columns = [
        ("number", [1, 2, 3, None, "x", 4]),
        ("number", [0.1, 0.2, 0.30000000000000004, -5.5, 1000000, None, "", 2.5]),
        ("number", [7, 7, 7]),
        ("number", []),
        ("number", [-1.5, 2.25, 3.125, 0, 10, 11, 12.5, -7, 100, 3, 3, 3, 0.001, 42, 17, 16, 15, 14, 13, 12, 11.5]),
        ("number", [1e308, -1e308, 1e308]),
        ("category", ["cat", "dog", "cat", 1, None, "", "bird", 1, 2.5, "  "]),
        ("category", [f"c{i % 60}" for i in range(130)]),
        ("category", [3, 1, 2, 1, 3, 3, 0, 2.5, -1]),
        ("text", ["ab", "abcd", "", None, 5, "привет мир", "ab", "🙂 ok"]),
        ("time", ["2024-03-01", "2024-03-01 14:30", "2024-03-01T14:30:05.250Z", "2024-03-01T14:30+03:00",
                  "01.03.2024 14:30", "2024-02-30", "yesterday", None, "2023-12-31T23:59:59-0130", 5]),
    ]
    times = ["2024-03-01", "2024-1-5", "2024-01-05 7:05", "2024-01-05T07:05:09", "2024-01-05t07:05z",
             "2024-03-01T12:00:00.123456789Z", "2024-03-01T12:00+0530", "2024-03-01T12:00+05", "2024-03-01T12:00-05:45",
             " 2024-03-01 ", "31.12.1999", "31.12.1999 23:59:59", "1.1.2000", "1.1.2000T08:00", "2024-02-29",
             "2000-02-29", "1900-02-29", "2023-02-29", "2024-04-31", "2024-13-01", "0999-01-01", "1000-01-01",
             "9999-12-31T23:59:59.999Z", "1969-07-20T20:17Z", "2024-03-01T24:00", "2024-03-01T23:60", "2024-03-01T12:00+24:00",
             "2024/03/01", "1710000000000", "", "yesterday"]
    return {"wiring": _wiring_cases(),
            "stats": [{"type": kind, "values": values, "stats": column_stats(kind, values).model_dump()} for kind, values in columns],
            "times": [{"text": t, "ms": time_value(t)} for t in times]}


def test_table_cases_match_the_editor():
    """The editor describes your own columns itself (table.ts). The cases it is tested against are
    the backend's, so a column has the same statistics wherever they are counted."""
    with open(TABLE_CASES_PATH, encoding="utf-8") as f:
        stored = json.load(f)
    now = json.loads(json.dumps(_table_cases()))
    assert stored == now, "table-cases.json is out of date: regenerate it from _table_cases()"
    assert {c["type"] for c in stored["stats"]} == {"number", "category", "text", "time"}
    assert sum(t["ms"] is None for t in stored["times"]) >= 10 and sum(t["ms"] is not None for t in stored["times"]) >= 15
    print(f"[stage27] the editor's table cases are the backend's own ({len(stored['stats'])} columns, {len(stored['times'])} dates)")


def _table(spec: dict, **kw) -> TableView:
    return mlc.dataset_table(GraphSpec.model_validate(spec), **kw)


def _decode(pic: GalleryImage | dict) -> torch.Tensor:
    p = pic if isinstance(pic, dict) else pic.model_dump()
    px = _np.frombuffer(base64.b64decode(p["data"]), dtype=_np.uint8).reshape(p["h"], p["w"], p["c"])
    return torch.from_numpy(px.copy()).permute(2, 0, 1)


def _blobs(k: int = 6, classes: int = 4, **train) -> dict:
    return {"nodes": [{"id": "in", "type": "Input", "params": {"shape": [k]}},
                      {"id": "fc", "type": "Linear", "params": {"out_features": classes}},
                      {"id": "out", "type": "Output", "params": {}}],
            "edges": [["in", "fc"], ["fc", "out"]],
            "train": {"dataset": "blobs", "samples": 300, "seed": 3, **train}}


def test_every_dataset_is_a_table():
    """Every dataset — synthetic, real, a text, your rows — is one kind of table: typed columns, the
    rows training sees in their order, its very split, the classes by name, every column's numbers
    over all the rows."""
    rows = [[float(i % 5), float((i * 7) % 3), float(i % 3)] for i in range(60)]
    cases = {
        "blobs": (_blobs(), ["x1", "x2", "x3", "x4", "x5", "x6", "label"]),
        "shells": (_blobs(k=3) | {"train": {"dataset": "shells", "samples": 200}}, ["x1", "x2", "x3", "label"]),
        "tokens": ({**_your_gpt(), "train": {**_your_gpt()["train"], "dataset": "tokens", "samples": 120}}, ["tokens", "next"]),
        "text": (_your_gpt(samples=150), ["window", "next"]),
        "custom": (_blobs(k=2, classes=3) | {"train": {"dataset": "custom", "custom_rows": rows}}, ["x1", "x2", "label"]),
        "mnist": (_library("cnn", "mnist", samples=500), ["image", "label"]),
        "cifar10": (_library("cnn", "cifar10", samples=300), ["image", "label"]),
        "wide": (_blobs(k=80), ["values", "label"]),
    }
    for name, (spec, columns) in cases.items():
        g = GraphSpec.model_validate(spec)
        v = mlc.dataset_table(g, limit=40)
        assert [c.name for c in v.columns] == columns, (name, [c.name for c in v.columns])
        in_shape, n_cls = mlc.trainer.data_shapes(g)
        X, y_rows, groups = mlc.make_rows(g.train.dataset, in_shape, n_cls, g.train, torch.device("cpu"))
        tr_i, va_i, te_i = split_rows(y_rows, groups, g.train.val_fraction, g.train.test_fraction, g.train.seed)
        y = y_rows if y_rows.dim() == 1 else y_rows[:, -1]  # a language model's class: the character after the window
        part = torch.zeros(len(y), dtype=torch.long)
        part[va_i], part[te_i] = 1, 2
        assert v.total == len(y) and v.matched == len(y) and v.parts == [len(tr_i), len(va_i), len(te_i)], (name, v.parts)
        assert [r.index for r in v.rows] == list(range(40)) and [r.part for r in v.rows] == part[:40].tolist(), name
        lab = v.label_column
        assert lab == len(columns) - 1 and v.columns[lab].type == "category", name
        classes = v.columns[lab].classes
        assert [r.cells[lab] for r in v.rows] == [classes[int(c)] for c in y[:40]], name
        assert sum(t.count for t in v.columns[lab].stats.top) + 0 == len(y) or v.columns[lab].stats.others, name
        if len(classes) <= TOP_MAX:
            assert [sum(p) for p in v.part_classes] == v.parts, name
            assert v.part_classes[1] == torch.bincount(y[va_i], minlength=len(classes))[:len(classes)].tolist(), name
        else:  # too many classes to count per part (a language model's tokens)
            assert v.part_classes is None, name
        kind = v.columns[0].type
        if kind == "number":
            flat = X.flatten(1).double()
            for j in range(len(columns) - 1):
                st = v.columns[j].stats
                col = flat[:, j]
                assert st.count == len(y) and abs(st.mean - float(col.mean())) < 1e-9 and abs(st.std - float(col.std(unbiased=False))) < 1e-9, (name, j)
                assert st.min == float(col.min()) and st.max == float(col.max()) and sum(st.hist.counts) == len(y), (name, j)
            got = torch.tensor([r.cells[:-1] for r in v.rows], dtype=torch.float64)
            assert torch.allclose(got, flat[:40], rtol=1e-5, atol=1e-6), name  # six significant digits
        elif kind == "image":
            for r in v.rows[:6]:
                want = (X[r.index].clamp(0, 1) * 255).round().to(torch.uint8)
                assert torch.equal(_decode(r.cells[0]), want), name
            st = v.columns[0].stats
            assert st.shape == list(X.shape[1:]) and abs(st.mean - float(X.flatten(1).double().mean(1).mean())) < 1e-9, name
        elif name == "wide":
            assert v.rows[0].cells[0].endswith("… (+68)") and v.columns[0].stats is None, v.rows[0].cells[0]
        else:  # a text's windows, the token ids
            assert v.columns[0].type == "text" and v.columns[0].stats.count == len(y), name
            if name == "text":
                vocab = TX.text_vocab(g.train.text or "", n_cls)
                assert v.rows[0].cells[0] == "".join(vocab[int(t)] for t in X[0].tolist()) and classes == list(vocab), name
            else:
                assert v.rows[0].cells[0] == " ".join(str(int(t)) for t in X[0].tolist()), name
    print(f"[stage27] every dataset is a table: {len(cases)} kinds — the rows, split and classes training uses")


def test_table_pages_filters_and_search():
    """A table pages through all its rows: the pages together are every row once, in order; a part,
    a class and a text found narrow them down, and the counts say how many are left."""
    spec = _blobs(samples=300)
    seen, off = [], 0
    while True:
        v = _table(spec, offset=off, limit=70, stats=False)
        if not v.rows:
            break
        seen += [r.index for r in v.rows]
        off += 70
    assert seen == list(range(300)) and all(c.stats is None for c in v.columns), seen[-3:]
    g = GraphSpec.model_validate(spec)
    X, y, groups = mlc.make_rows("blobs", (6,), 4, g.train, torch.device("cpu"))
    _tr, va, _te = split_rows(y, groups, g.train.val_fraction, g.train.test_fraction, g.train.seed)
    val = _table(spec, part=1, limit=200)
    assert val.matched == len(va) and [r.index for r in val.rows] == va.tolist() and {r.part for r in val.rows} == {1}
    two = (y == 2).nonzero().flatten().tolist()
    cls = _table(spec, label=2, limit=200)
    assert cls.matched == len(two) and [r.index for r in cls.rows] == two and cls.total == 300
    both = _table(spec, part=1, label=2, limit=200)
    assert [r.index for r in both.rows] == sorted(set(two) & set(va.tolist()))
    assert _table(spec, part=1, label=2, offset=1, limit=2).rows[0].index == both.rows[1].index
    # a text found: windows of "Your text" holding a word (whatever its case)
    gpt = _your_gpt(samples=200)
    found = _table(gpt, search="NETWORK", limit=200, stats=False)
    every = _table(gpt, limit=200, stats=False)
    want = [r.index for r in every.rows if "network" in r.cells[0].lower()]
    assert found.matched == len(want) > 0 and [r.index for r in found.rows] == want, (found.matched, len(want))
    # in MNIST there is no text: a class's name is found
    mn = _library("cnn", "mnist", samples=400)
    sevens = _table(mn, search="7", limit=200, stats=False)
    Xm, ym, _g = mlc.make_rows("mnist", (1, 28, 28), 10, GraphSpec.model_validate(mn).train, torch.device("cpu"))
    assert sevens.matched == int((ym == 7).sum()) and all(r.cells[1] == "7" for r in sevens.rows)
    assert _table(mn, search="zebra", stats=False).matched == 0
    held = _table(mn, part=1, offset=3, limit=5, stats=False)
    for r in held.rows:  # a page of one part: every picture is its own row's
        assert torch.equal(_decode(r.cells[0]), (Xm[r.index].clamp(0, 1) * 255).round().to(torch.uint8)), r.index
    print(f"[stage27] pages hold every row once; a part ({len(va)}), a class ({len(two)}), a word found ({len(want)} windows)")


def test_your_data_split_preview():
    """The data preview tells every row of your data which part it is in — the very split training
    makes; a built-in dataset pages through its table instead."""
    rows = [[float(i % 5), float((i * 7) % 3), float(i % 3)] for i in range(50)]
    spec = _blobs(k=2, classes=3) | {"train": {"dataset": "custom", "custom_rows": rows, "val_fraction": 0.2, "test_fraction": 0.2}}
    p = mlc.data_preview(GraphSpec.model_validate(spec))
    y = torch.tensor([int(r[-1]) for r in rows])
    _tr, va, te = split_rows(y, None, 0.2, 0.2, 0)
    want = [0] * 50
    for i in va.tolist():
        want[i] = 1
    for i in te.tolist():
        want[i] = 2
    assert p.parts == want and (p.train_samples, p.val_samples, p.test_samples) == (want.count(0), want.count(1), want.count(2))
    assert mlc.data_preview(GraphSpec.model_validate(_blobs())).parts is None
    print(f"[stage27] your rows' parts: {want.count(0)} training, {want.count(1)} validation, {want.count(2)} test — training's split")


def test_projects_keep_your_data_as_a_table():
    """Format 3 keeps your data as a table: an older project's rows become one (columns x1 … xk and
    label); a table of numbers, words, dates and empty cells is saved and opened back exactly; a
    broken table is refused, saying what is wrong."""
    old = {"format": "mlconstructor.project", "version": 2, "name": "old", "graph": {"nodes": [], "edges": []},
           "train": {"dataset": "custom", "custom_rows": [[1, 2.5, 0], [3, 4, 1]]}, "editor": {"custom_text": "1, 2.5, 0\n3, 4, 1"}}
    r = mlc.normalize_project(old)
    assert r.migrated_from == 2 and r.project.version == 3 and r.warnings[0].code == "migrated"
    assert r.project.data.model_dump() == {"columns": [{"name": "x1", "type": "number"}, {"name": "x2", "type": "number"},
                                                       {"name": "label", "type": "category"}], "rows": [[1, 2.5, 0], [3, 4, 1]]}
    assert r.project.train.custom_rows is None and r.project.editor.custom_text == ""
    bare = mlc.normalize_project({"nodes": [], "edges": [], "train": {"dataset": "custom", "custom_rows": [[1, 0], [2, 1, 9]]}})
    assert [c.name for c in bare.project.data.columns] == ["x1", "x2", "label"] and bare.project.data.rows[0] == [1, 0, None]
    # a format-3 file written by hand with rows under train.custom_rows: they become the table
    hand = mlc.normalize_project({**old, "version": 3})
    assert hand.migrated_from is None and hand.project.data.rows == [[1, 2.5, 0], [3, 4, 1]] and hand.project.train.custom_rows is None
    table = {"columns": [{"name": "length", "type": "number"}, {"name": "species", "type": "category"},
                         {"name": "note", "type": "text"}, {"name": "when", "type": "time"}],
             "rows": [[5.1, "setosa", "ok", "2024-03-01"], [None, "virginica", None, "01.03.2024 14:30"],
                      [7, 3, "très bien, «да»\nline 2", None]]}
    project = ProjectFile.model_validate({"name": "Таблица", "train": {"dataset": "custom"}, "data": table})
    with tempfile.TemporaryDirectory() as root:
        mlc.save_project("tbl", project, root=root)
        with open(os.path.join(root, "tbl.mlc.json"), encoding="utf-8") as f:
            text = f.read()
        assert "\n" not in text.strip(), "a table is written compactly"
        back = mlc.load_project("tbl", root=root)
        assert back.migrated_from is None and back.project.data.model_dump() == table
        assert type(back.project.data.rows[2][0]) is int and type(back.project.data.rows[0][0]) is float
    for bad, words in [({"columns": [{"name": "a"}], "rows": [[1, 2]]}, "row 1 has 2 cells"),
                       ({"columns": [{"name": "a"}, {"name": "a"}], "rows": []}, "two columns are called"),
                       ({"columns": [{"name": "a", "type": "colour"}], "rows": []}, "data.columns.0.type"),
                       ({"columns": [{"name": ""}], "rows": []}, "data.columns.0.name"),
                       ({"columns": [{"name": "a"}], "rows": [[1]] * (MAX_TABLE_ROWS + 1)}, "at most 10000 rows")]:
        try:
            mlc.normalize_project({**old, "version": 3, "train": {}, "data": bad})
            raise AssertionError(f"accepted a broken table: {bad['columns']}")
        except ValueError as exc:
            assert words in str(exc), (words, str(exc))
    print("[stage27] format 3: older rows become a table; numbers, words, dates and empty cells saved and opened back exactly")


def test_stage27_http():
    """/data/table over HTTP: MNIST's pictures a page at a time, CIFAR-10's classes in Russian, a
    page too long refused, a network that does not build said so; API level 27."""
    st, v = _post("/data/table", {"spec": _library("cnn", "mnist", samples=300), "limit": 8, "part": 0})
    assert st == 200 and v["columns"][0]["type"] == "image" and len(v["rows"]) == 8 and v["rows"][0]["cells"][0]["w"] == 28, v
    assert {r["part"] for r in v["rows"]} == {0} and v["columns"][1]["stats"]["count"] == 300
    raw = json.dumps({"spec": _library("cnn", "cifar10", samples=200), "limit": 3}).encode()
    st, ru = _asgi("POST", "/data/table", raw, extra_headers=[(b"accept-language", b"ru")])
    assert st == 200 and ru["columns"][1]["classes"][:2] == ["самолёт", "автомобиль"] and _CYR.search(ru["dataset_name"] + ru["description"]), ru["columns"][1]
    assert all(t["value"] in ru["columns"][1]["classes"] for t in ru["columns"][1]["stats"]["top"])
    st, bad = _post("/data/table", {"spec": _blobs(), "limit": 500})
    assert st == 422, bad
    broken = _blobs()
    broken["edges"] = [["in", "fc"]]  # the Output is left unconnected
    st, err = _post("/data/table", {"spec": broken})
    assert st == 422 and err["error"]["code"], err
    st, health = _asgi("GET", "/health")
    assert health["api"] == mlc.API_LEVEL >= 27
    print("[stage27] HTTP /data/table: pictures by the page, classes in Russian, limits kept; API 27")


# --------------------------------------------------------------------------- #
# Stage 28 — your table wired to the network
# --------------------------------------------------------------------------- #
import random as _random  # noqa: E402

from mlconstructor.mapping import class_names, default_mapping, ordered_values, wire, wired_task  # noqa: E402
from mlconstructor.schema import ColumnMapping, DataTable, TrainSpec as _TS  # noqa: E402


def _net(k: int, out: int, hidden: int = 32) -> dict:
    return {"nodes": [{"id": "in", "type": "Input", "params": {"shape": [k]}},
                      {"id": "fc1", "type": "Linear", "params": {"out_features": hidden}},
                      {"id": "act", "type": "ReLU", "params": {}},
                      {"id": "fc2", "type": "Linear", "params": {"out_features": out}},
                      {"id": "out", "type": "Output", "params": {}}],
            "edges": [["in", "fc1"], ["fc1", "act"], ["act", "fc2"], ["fc2", "out"]]}


def _iris(n: int = 150, seed: int = 1) -> dict:
    rnd = _random.Random(seed)
    kinds = [("setosa", (5.0, 3.4, 1.5, 0.25)), ("versicolor", (5.9, 2.8, 4.3, 1.3)), ("virginica", (6.6, 3.0, 5.6, 2.0))]
    rows = []
    for i in range(n):
        name, mu = kinds[i % 3]
        rows.append([round(m + rnd.gauss(0, 0.25), 2) for m in mu] + [name])
    return {"columns": [{"name": c, "type": "number"} for c in ("sl", "sw", "pl", "pw")] + [{"name": "species", "type": "category"}],
            "rows": rows}


def _prices(n: int = 400, seed: int = 2, scale: float = 1.0) -> dict:
    """y = 3·x1 − 2·x2 (+5 in city B) + noise — times ``scale``."""
    rnd = _random.Random(seed)
    rows = []
    for _ in range(n):
        x1, x2, city = rnd.uniform(0, 10), rnd.uniform(-5, 5), rnd.choice(["A", "B", "C"])
        rows.append([round(x1, 3), round(x2, 3), city, round((3 * x1 - 2 * x2 + (5 if city == "B" else 0) + rnd.gauss(0, 0.5)) * scale, 4)])
    return {"columns": [{"name": "x1", "type": "number"}, {"name": "x2", "type": "number"}, {"name": "city", "type": "category"},
                        {"name": "price", "type": "number"}], "rows": rows}


_IRIS_WIRING = {"inputs": [{"column": c, "scale": "zscore"} for c in ("sl", "sw", "pl", "pw")], "target": "species"}
_PRICE_WIRING = {"inputs": [{"column": "x1", "scale": "zscore"}, {"column": "x2", "scale": "zscore"}, {"column": "city"}],
                 "target": "price"}


def _wired(table: dict, wiring: dict | None, k: int, out: int, **train) -> dict:
    return {**_net(k, out), "train": {"dataset": "custom", "table": table, "mapping": wiring, "epochs": 30, "lr": 0.01,
                                      "seed": 0, **train}}


def test_default_wiring_follows_stage_9():
    """Without a wiring of its own a table trains as Stage 9 did: the last column is the target, the
    number and category columns before it the inputs; a number target is a value to predict."""
    legacy = DataTable.model_validate({"columns": [{"name": "x1", "type": "number"}, {"name": "x2", "type": "number"},
                                                   {"name": "label", "type": "category"}], "rows": [[1, 2, 0], [3, 4, 1]]})
    m = default_mapping(legacy)
    assert [c.column for c in m.inputs] == ["x1", "x2"] and m.target == "label" and m.task == "auto"
    assert wired_task(_TS(dataset="custom", table=legacy)) == "classification"
    mixed = DataTable.model_validate({"columns": [{"name": "when", "type": "time"}, {"name": "note", "type": "text"},
                                                  {"name": "city", "type": "category"}, {"name": "price", "type": "number"}],
                                      "rows": [["2024-01-01", "a", "B", 1.5]]})
    m2 = default_mapping(mixed)
    assert [c.column for c in m2.inputs] == ["city"] and m2.target == "price"  # text never; time only when wired by hand
    assert wired_task(_TS(dataset="custom", table=mixed)) == "regression"
    told = _TS(dataset="custom", table=mixed, mapping=ColumnMapping(inputs=m2.inputs, target="price", task="classification"))
    assert wired_task(told) == "classification" and wired_task(_TS(dataset="blobs", table=mixed)) is None
    assert default_mapping(None).target is None and default_mapping(DataTable(columns=[{"name": "a"}], rows=[])).target is None
    # classes and categories in the editor's order: whole numbers as they are, else numbers first, then words
    assert class_names([2, 0, 1, None]) == (["0", "1", "2"], {"0": 0, "1": 1, "2": 2})
    assert class_names(["virginica", "setosa", 2.5, "setosa"])[0] == ["2.5", "setosa", "virginica"]
    assert ordered_values(["b", 10, "a", 2, None, " ", 2.0]) == ["2", "10", "a", "b"]
    print("[stage28] the default wiring is Stage 9's rule; classes and categories in the editor's order")


def test_wiring_makes_numbers_from_the_training_rows():
    """Every column becomes features the way the wiring says — and whatever is learned from the data
    (fill values, scales) comes from the training rows only: the held-out rows stay unseen."""
    rows = [[float(i), float(i % 7), ["red", "blue", 3][i % 3], f"2024-01-{1 + i % 28:02d}", float(i % 5) * 10, i % 2]
            for i in range(60)]
    rows[5][1] = None  # an empty cell, filled with the training rows' mean
    rows[9][2] = None  # an empty category, filled with the training rows' most frequent value
    rows[11][4] = None  # an empty cell in a "drop" column: that row is left out
    rows[13][5] = None  # no target: left out
    table = {"columns": [{"name": "n", "type": "number"}, {"name": "m", "type": "number"}, {"name": "c", "type": "category"},
                         {"name": "t", "type": "time"}, {"name": "g", "type": "number"}, {"name": "y", "type": "category"}],
             "rows": rows}
    wiring = {"inputs": [{"column": "n", "scale": "zscore"}, {"column": "m", "fill": "mean", "scale": "minmax"},
                         {"column": "c", "fill": "mode"}, {"column": "t"}, {"column": "g", "log": True, "fill": "drop"},
                         {"column": "c", "encode": "label", "fill": "mode"}], "target": "y"}
    spec = _TS(dataset="custom", table=table, mapping=wiring, val_fraction=0.2, test_fraction=0.1, seed=4)
    w = wire(spec)
    assert w.fit.features == ["n", "m", "c=3", "c=blue", "c=red", "t", "g", "c"], w.fit.features
    assert w.kept == [i for i in range(60) if i not in (11, 13)] and w.fit.dropped == 2 and w.fit.rows == 58
    tr_idx, va, te = split_rows(w.y, None, 0.2, 0.1, 4)
    X = w.X.double()
    train = X[tr_idx]
    raw_n = torch.tensor([float(rows[i][0]) for i in w.kept], dtype=torch.float64)
    mu_t, sd_t = raw_n[tr_idx].mean(), raw_n[tr_idx].std(unbiased=False)
    assert torch.allclose(X[:, 0], (raw_n - mu_t) / sd_t, atol=1e-5)  # z-score with the training rows' mean and spread ...
    assert not torch.allclose(X[:, 0], (raw_n - raw_n.mean()) / raw_n.std(unbiased=False), atol=1e-5)  # ... not all rows'
    assert float(train[:, 1].min()) == 0 and float(train[:, 1].max()) == 1  # min-max on the training rows
    m_train = [rows[w.kept[int(i)]][1] for i in tr_idx if rows[w.kept[int(i)]][1] is not None]
    fill = float(_np.mean(m_train))
    lo, hi = min(m_train), max(m_train)
    assert abs(float(X[w.kept.index(5), 1]) - (fill - lo) / (hi - lo)) < 1e-6  # the empty cell: the training rows' mean
    assert float(X[:, 2:5].sum(dim=1).min()) == 1 and float(X[:, 2:5].sum(dim=1).max()) == 1  # one-hot: one 1 per row
    cats = [rows[w.kept[int(i)]][2] for i in tr_idx]
    mode = max(set(c for c in cats if c is not None), key=lambda c: (cats.count(c), -["3", "blue", "red"].index(str(c))))
    assert X[w.kept.index(9), 2:5].tolist() == [1.0 * (str(mode) == k) for k in ("3", "blue", "red")]
    assert X[w.kept.index(0), 5] == 0 and X[w.kept.index(27), 5] == 27  # days since the column's first moment
    assert abs(float(X[w.kept.index(3), 6]) - math.log1p(30)) < 1e-6  # log(1 + x)
    assert X[w.kept.index(1), 7] == ["3", "blue", "red"].index("blue")  # label: the value's number
    assert w.y.tolist()[:4] == [0, 1, 0, 1] and w.fit.classes == ["0", "1"]
    # a number to predict: the mean and spread it is learned on come from the training rows too
    wr = wire(_TS(dataset="custom", table=_prices(), mapping=_PRICE_WIRING, val_fraction=0.2, test_fraction=0.1, seed=4))
    tr_r, _va_r, _te_r = split_rows(wr.y, None, 0.2, 0.1, 4)
    yt = wr.y.double()[tr_r]
    assert abs(wr.fit.target_mean - float(yt.mean())) < 1e-9 and abs(wr.fit.target_std - float(yt.std(unbiased=False))) < 1e-9
    assert abs(wr.fit.target_mean - float(wr.y.double().mean())) > 1e-6  # ... not all rows'
    print("[stage28] z-score, min-max, fills and the most frequent value — from the training rows; one-hot, label, days, log")


def test_wiring_mistakes_are_told_with_codes():
    """Every mistake of a wiring that stops training says what it is, with a code the live check
    can explain and often fix — the Input's width, the classes, one number to predict."""
    table = _iris(30)

    def code(wiring: dict | None, k: int = 4, out: int = 3, tbl: dict = table) -> tuple[str, dict]:
        try:
            wire(_TS(dataset="custom", table=tbl, mapping=wiring), (k,), out)
        except GraphError as exc:
            return exc.code, exc.facts
        return "", {}

    inputs = [{"column": c} for c in ("sl", "sw", "pl", "pw")]
    assert code({"inputs": inputs})[0] == "mapping_no_target"
    assert code({"inputs": inputs, "target": "kind"}) == ("mapping_unknown_column", {"column": "kind"})
    assert code({"inputs": inputs + [{"column": "petal"}], "target": "species"})[0] == "mapping_unknown_column"
    assert code({"inputs": [], "target": "species"})[0] == "mapping_no_inputs"
    assert code({"inputs": inputs + [{"column": "species"}], "target": "species"})[0] == "mapping_target_input"
    texty = {"columns": table["columns"] + [{"name": "note", "type": "text"}], "rows": [r + ["hi"] for r in table["rows"]]}
    assert code({"inputs": [{"column": "note"}], "target": "species"}, tbl=texty)[0] == "mapping_not_numeric"
    holey = {"columns": table["columns"], "rows": [r[:] for r in table["rows"]]}
    holey["rows"][4][0] = None
    assert code({"inputs": inputs, "target": "species"}, tbl=holey) == ("mapping_missing", {"column": "sl", "count": 1})
    assert code({"inputs": [{**inputs[0], "fill": "median"}] + inputs[1:], "target": "species"}, tbl=holey) == ("", {})
    negative = {"columns": table["columns"], "rows": [[-r[0]] + r[1:] for r in table["rows"]]}
    assert code({"inputs": [{"column": "sl", "log": True}], "target": "species"}, k=1, tbl=negative)[0] == "mapping_log_negative"
    assert code({"inputs": inputs, "target": "species"}, k=5) == ("custom_row_length", {"row": None, "features": 5, "row_features": 4})
    assert code({"inputs": inputs, "target": "species"}, out=2) == ("custom_label_range", {"row": None, "classes": 2, "needed": 3})
    assert code({"inputs": inputs[:3], "target": "pw"}, k=3, out=3) == ("regression_output", {"outputs": 3})
    blank = {"columns": table["columns"], "rows": [r[:4] + [None] for r in table["rows"]]}
    assert code({"inputs": inputs, "target": "species"}, tbl=blank)[0] == "custom_missing"
    print("[stage28] every wiring mistake has its code: target, inputs, text, empty cells, log, width, classes, one output")


def test_a_wired_table_trains_both_ways():
    """A wired table trains end to end as classes (iris: species by name) and as a number to predict
    (a price): R² and the average error — in the target's own units, whatever its scale."""
    from mlconstructor.trainer import _r2, _sig

    assert [_sig(v) for v in (468.406, 12345.6, 7.0, 0.0123456, -2.5, 0.0)] == ["468.4", "12346", "7", "0.01235", "-2.5", "0"]

    t = torch.tensor([1.0, 2.0, 4.0])
    assert abs(_r2(torch.tensor([1.0, 2.0, 2.0]), t) - (1 - 4 / (42 / 9))) < 1e-12  # 1 − squared errors ÷ the spread around the mean
    assert _r2(t, t) == 1.0 and abs(_r2(torch.full((3,), 7 / 3), t)) < 1e-12  # every value right: 1; always the mean: 0
    st, r = _post("/train", _wired(_iris(), _IRIS_WIRING, 4, 3))
    assert st == 200 and r["task"] == "classification" and r["metric"] == "accuracy", r
    assert r["final_val_accuracy"] >= 0.9 and r["classes"] == ["setosa", "versicolor", "virginica"] and r["target"] == "species"
    st, p = _post("/train", _wired(_prices(), _PRICE_WIRING, 5, 1, epochs=40))
    assert st == 200 and p["task"] == "regression" and p["metric"] == "r2" and p["classes"] is None, p
    assert p["final_val_accuracy"] > 0.95 and 0.2 < p["final_val_mae"] < 1.2 and p["fit"] == "generalises", p
    assert len(p["acc_curve"]) == 40 and all(-10 < v <= 1 for v in p["acc_curve"])  # R² per epoch
    st, big = _post("/train", _wired(_prices(scale=1000.0), _PRICE_WIRING, 5, 1, epochs=40))
    assert st == 200 and abs(big["final_val_accuracy"] - p["final_val_accuracy"]) < 0.01, (big["final_val_accuracy"], p["final_val_accuracy"])
    assert 500 < big["final_val_mae"] / p["final_val_mae"] < 2000  # the error is told in the target's units
    st, mae = _post("/train", _wired(_prices(), {**_PRICE_WIRING, "loss": "mae"}, 5, 1, epochs=40))
    assert st == 200 and mae["final_val_accuracy"] > 0.9  # learned with the absolute error too
    print(f"[stage28] iris {r['final_val_accuracy']:.3f}; price R² {p['final_val_accuracy']:.3f}, off by {p['final_val_mae']:.3f} "
          f"(×1000: {big['final_val_mae']:.0f}); with MAE R² {mae['final_val_accuracy']:.3f}")


def test_try_and_test_a_wired_run():
    """Trying a run on a row of the table's own values makes it into numbers the way training did —
    with what the run learned, even after the table changed; the final test of a number to predict
    is its R² and its average error."""
    spec = _wired(_prices(), _PRICE_WIRING, 5, 1, epochs=40)
    st, r = _post("/train", spec)
    st, p = _post("/predict", {"spec": spec, "run_id": r["run_id"], "row": [4.0, 1.0, "B"]})
    assert st == 200 and p["task"] == "regression" and p["target"] == "price" and abs(p["value"] - 15.0) < 1.5, p
    assert len(p["input_used"]) == 5 and p["probs"] == []
    st, p2 = _post("/predict", {"spec": spec, "run_id": r["run_id"], "row": ["4,0", 1, "B"]})
    assert st == 200 and abs(p2["value"] - p["value"]) < 1e-6  # "4,0" as typed in Russian
    edited = json.loads(json.dumps(spec))
    edited["train"]["table"]["rows"] = [[x1 * 100, x2, c, y] for x1, x2, c, y in edited["train"]["table"]["rows"]]
    st, p3 = _post("/predict", {"spec": edited, "run_id": r["run_id"], "row": [4.0, 1.0, "B"]})
    assert st == 200 and abs(p3["value"] - p["value"]) < 1e-6  # the run keeps what it learned from its table
    for row, word in [([4.0, 1.0, "D"], "has no value 'D'"), ([4.0, 1.0], "give one value per input column (3")]:
        st, bad = _post("/predict", {"spec": spec, "run_id": r["run_id"], "row": row})
        assert st == 422 and bad["error"]["code"] == "predict_input" and word in bad["detail"], bad
    st, t = _post("/test", {"spec": spec, "run_id": r["run_id"]})
    assert st == 200 and t["metric"] == "r2" and t["task"] == "regression" and t["accuracy"] > 0.9 and t["mae"] < 1.5, t
    assert t["same_split"] is True and "R²" in (t["note"] or "")
    st, t2 = _post("/test", {"spec": edited, "run_id": r["run_id"]})
    assert st == 200 and t2["same_split"] is False  # another table: not a fair check, and it says so
    iris = _wired(_iris(), _IRIS_WIRING, 4, 3)
    st, ri = _post("/train", iris)
    st, pi = _post("/predict", {"spec": iris, "run_id": ri["run_id"], "row": [6.6, 3.0, 5.5, 2.1]})
    assert st == 200 and pi["labels"] == ["setosa", "versicolor", "virginica"] and pi["top"][0]["label"] == "virginica", pi
    st, ins = _post("/inspect", {"spec": iris, "run_id": ri["run_id"]})
    assert st == 200 and ins["labels"] == ["setosa", "versicolor", "virginica"], ins["labels"]
    print(f"[stage28] tried on a row: {p['value']:.2f} for 15 (the run's own scaling after the table changed); test R² {t['accuracy']:.3f}")


def test_live_check_fixes_a_wired_table():
    """The live check names a wiring's mistakes with their codes and fixes them in one click: one
    output for a number to predict, the Input's width, one output per class."""
    for spec, want, param in [(_wired(_prices(60), _PRICE_WIRING, 5, 3), "regression_output", ("fc2", "out_features", 1)),
                              (_wired(_prices(60), _PRICE_WIRING, 3, 1), "custom_row_length", ("in", "shape", [5])),
                              (_wired(_iris(60), _IRIS_WIRING, 4, 2), "custom_label_range", ("fc2", "out_features", 3))]:
        g = GraphSpec.model_validate(spec)
        d = mlc.diagnose(g)
        p = next(p for p in d.problems if p.code == want)
        fix = p.fixes[0].model_dump()
        op = fix["ops"][0]
        assert (op["node"], op["name"], op["value"]) == param, (want, fix)
        fixed = mlc.apply_fix(g, fix)
        assert not [q.code for q in mlc.diagnose(fixed).problems], (want, [q.code for q in mlc.diagnose(fixed).problems])
    st, d = _post("/diagnose", _wired(_iris(30), {"inputs": [], "target": "species"}, 4, 3))
    assert st == 200 and d["problems"][0]["code"] == "mapping_no_inputs" and d["problems"][0]["fixes"][0]["ops"][0]["action"] == "open_data"
    print("[stage28] the live check fixes a wired table in one click: 1 output, the Input's width, the classes")


def test_a_number_is_split_by_its_quantiles():
    """A number to predict is split by its quantiles: every part holds low, middle and high values;
    the split is the same every time, and a small table is split at random."""
    y = torch.tensor([float(i) for i in range(200)])
    tr_i, va, te = split_rows(y, None, 0.2, 0.1, 0)
    assert (len(tr_i), len(va), len(te)) == (140, 40, 20)
    for part, each in ((va, 8), (te, 4)):
        vals = y[part]
        assert float(vals.min()) < 40 and float(vals.max()) > 160, vals  # every fifth of the range is there ...
        assert torch.bincount((vals // 40).long(), minlength=5).tolist() == [each] * 5  # ... in its exact share
    again = split_rows(y, None, 0.2, 0.1, 0)
    assert all(torch.equal(a, b) for a, b in zip((tr_i, va, te), again))
    small = torch.tensor([3.5, 1.0, 2.0, 7.0, 4.5, 6.0, 0.5, 9.0])
    assert sum(len(p) for p in split_rows(small, None, 0.25, 0.0, 0)) == 8
    print("[stage28] a number is split by its quantiles: each part spans the range")


def test_preview_and_export_of_a_wired_table():
    """The data preview tells what the table gives the network — the task, the features by name, the
    target, the classes — and every table row's part (-1: it does not train); the export embeds the
    wired rows of a classifier."""
    table = _iris(60)
    table["rows"][2][4] = None  # no target: this row does not train
    spec = GraphSpec.model_validate(_wired(table, {**_IRIS_WIRING, "inputs": _IRIS_WIRING["inputs"][:2] + [{"column": "species"}][:0]}, 2, 3))
    p = mlc.data_preview(spec)
    assert (p.task, p.features, p.target, p.classes, p.dropped) == ("classification", ["sl", "sw"], "species",
                                                                     ["setosa", "versicolor", "virginica"], 1)
    assert len(p.parts) == 60 and p.parts[2] == -1 and set(p.parts) - {-1} <= {0, 1, 2} and p.num_samples == 59
    reg = GraphSpec.model_validate(_wired(_prices(50), _PRICE_WIRING, 5, 1))
    pr = mlc.data_preview(reg, 3)
    assert pr.task == "regression" and pr.features == ["x1", "x2", "city=A", "city=B", "city=C"] and pr.rows[0].value is not None
    code = mlc.generate_pytorch(spec, include_training=True)
    assert "CUSTOM_ROWS = [[" in code and "training on your custom data" in code
    assert "your table predicts a number" in mlc.generate_pytorch(reg, include_training=True)
    print("[stage28] the preview names the features, the target and the classes; the export embeds a classifier's wired rows")


def test_stage28_http_and_projects():
    """Over HTTP: a wired table trains, its run is tried and tested; the wiring travels in the project
    and its data key follows the table; API level 28."""
    spec = _wired(_iris(150), _IRIS_WIRING, 4, 3, epochs=10)
    raw = json.dumps(spec).encode()
    st, ru = _asgi("POST", "/train", raw, extra_headers=[(b"accept-language", b"ru")])
    assert st == 200 and ru["classes"] == ["setosa", "versicolor", "virginica"] and _CYR.search(ru["fit_note"]), ru["fit_note"]
    reg = _wired(_prices(200), _PRICE_WIRING, 5, 1, epochs=30)
    st, r = _asgi("POST", "/train", json.dumps(reg).encode(), extra_headers=[(b"accept-language", b"ru")])
    assert st == 200 and "R²" in (r["fit_note"] or "") and "," in r["fit_note"], r["fit_note"]  # 0,99 in Russian
    project = mlc.normalize_project({"format": "mlconstructor.project", "version": 3, "name": "wired", "graph": {"nodes": spec["nodes"], "edges": spec["edges"]},
                                     "train": {"dataset": "custom", "mapping": _IRIS_WIRING}, "data": spec["train"]["table"]})
    assert project.project.train.mapping.target == "species" and project.project.train.mapping.inputs[0].scale == "zscore"
    from mlconstructor.weights import data_key
    t = GraphSpec.model_validate(spec).train
    moved = t.model_copy(update={"mapping": ColumnMapping.model_validate({**_IRIS_WIRING, "inputs": _IRIS_WIRING["inputs"][:3]})})
    assert data_key(t, (4,), 3) != data_key(moved, (4,), 3)  # another wiring: other rows
    st, health = _asgi("GET", "/health")
    assert health["api"] == mlc.API_LEVEL >= 28
    print("[stage28] HTTP: a wired table trains in Russian (R² with a comma); the wiring is saved; API 28")


# --------------------------------------------------------------------------- #
# Stage 29 — bigger texts: a BPE vocabulary learned from the text, PDF / DOCX, top-k / top-p
# --------------------------------------------------------------------------- #
import zipfile  # noqa: E402

from mlconstructor import documents as DOCS  # noqa: E402


def _pdf(*pages) -> bytes:
    """A small, valid PDF: Helvetica, each page's lines one under another (Latin text)."""
    objs = [b"<< /Type /Catalog /Pages 2 0 R >>",
            ("<< /Type /Pages /Kids [" + " ".join(f"{4 + 2 * i} 0 R" for i in range(len(pages)))
             + f"] /Count {len(pages)} >>").encode(),
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"]
    for i, lines in enumerate(pages):
        shown = " ".join("(" + ln.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)") + ") Tj T*" for ln in lines)
        data = ("BT /F1 12 Tf 14 TL 72 720 Td " + shown + " ET").encode("latin-1")
        objs.append((f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 3 0 R >> >> "
                     f"/Contents {5 + 2 * i} 0 R >>").encode())
        objs.append(b"<< /Length " + str(len(data)).encode() + b" >>\nstream\n" + data + b"\nendstream")
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for k, body in enumerate(objs, 1):
        offsets.append(len(out))
        out += f"{k} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    out += b"".join(f"{off:010d} 00000 n \n".encode() for off in offsets)
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    return bytes(out)


def _docx(body: str) -> bytes:
    """A DOCX holding `body` (its paragraphs) in word/document.xml."""
    doc = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
           '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>'
           + body + "</w:body></w:document>")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml",
                   '<?xml version="1.0"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"/>')
        z.writestr("word/document.xml", doc)
    return buf.getvalue()


def _doc_code(name: str, data: bytes) -> str | None:
    try:
        mlc.extract_text(name, data)
    except GraphError as exc:
        return exc.code
    return None


def test_bpe_learns_words_and_pieces_from_the_text():
    """Stage 29 — a BPE vocabulary learned from the text itself: its characters first, then pieces of
    words merged inside words (never across them), the same every time; the text comes back exactly."""
    text = "low lower lowest newer newest wider widest " * 3
    vocab, merges = TX.bpe_learn(text, 60)
    first = len(vocab) - len(merges)
    assert vocab[:first] == TX.text_vocab(text, 60) and len(vocab) <= 60 and merges
    assert {" low", " lowest", "st"} <= set(vocab), vocab  # whole words with the space before them, and pieces
    assert all(t.isspace() or " " not in t[1:] for t in vocab), vocab  # never across words
    assert TX.bpe_learn(text, 60) == (vocab, merges)  # the same every time
    mixed = "Мороз и солнце; день чудесный!\n\tНомер_5:  12 345 — «ёлка» 🙂 end…  \n"
    for t in (mixed, mlc.EXAMPLE_TEXT, mixed * 20 + mlc.EXAMPLE_TEXT):
        v, m = TX.bpe_learn(t, 300)
        assert TX.decode_text(TX.encode_text(t, v, m), v) == t  # nothing lost or changed
    v, m = TX.bpe_learn(mlc.EXAMPLE_TEXT, 512)
    ids = TX.encode_text(mlc.EXAMPLE_TEXT, v, m)
    assert len(mlc.EXAMPLE_TEXT) / len(ids) > 3  # a token holds 3+ characters: a window reads 3× more text
    assert len(v) < 512  # the example runs out of pairs that occur twice
    cut_v, cut_m = TX.bpe_cut(v, m, 200)
    assert cut_v == v[:200] and cut_m == m[: 200 - (len(v) - len(m))]
    assert TX.decode_text(TX.encode_text(mlc.EXAMPLE_TEXT, cut_v, cut_m), cut_v) == mlc.EXAMPLE_TEXT
    assert len(TX.encode_text(mlc.EXAMPLE_TEXT, cut_v, cut_m)) > len(ids)  # fewer merges: more tokens
    small_v, small_m = TX.text_tokens(mlc.EXAMPLE_TEXT, 20, "bpe", 512)
    assert small_m == [] and small_v == TX.text_vocab(mlc.EXAMPLE_TEXT, 20)  # no room for every character
    long = "." * 10_000 + " the end"
    lv, lm = TX.bpe_learn(long, 64)
    assert TX.decode_text(TX.encode_text(long, lv, lm), lv) == long  # a very long piece is cut, not slow
    print(f"[stage29] BPE from the text: {len(v)} tokens, {len(mlc.EXAMPLE_TEXT) / len(ids):.2f} characters a token")


def test_top_k_and_top_p_draw_from_the_likeliest():
    """Stage 29 — a token drawn among the top k only, and among the fewest likeliest that make up p of the
    chances; temperature 0 is always the likeliest."""
    logits = torch.tensor([3.0, 2.0, 1.0, 0.5, -1.0])  # chances 0.62, 0.23, 0.08, 0.05, 0.01
    g = torch.Generator().manual_seed(0)
    draws = lambda **kw: {TX.pick_token(logits, g=g, **kw) for _ in range(400)}  # noqa: E731
    assert draws(temperature=1.0) == {0, 1, 2, 3, 4}
    assert draws(temperature=1.0, top_k=2) == {0, 1}
    assert draws(temperature=5.0, top_k=1) == {0}
    assert draws(temperature=1.0, top_p=0.5) == {0}  # the likeliest alone already makes 0.5
    assert draws(temperature=1.0, top_p=0.9) == {0, 1, 2}  # 0.62 + 0.23 < 0.9 ≤ 0.62 + 0.23 + 0.08
    assert draws(temperature=0.0, top_k=3, top_p=0.9) == {0}
    print("[stage29] top-k and top-p keep the draw to the likeliest tokens")


def test_text_windows_by_tokens():
    """Stage 29 — windows of L tokens: every label is the next token, a window and its labels stay in their
    block, the choice is capped and fixed, the learning is kept; a text too short is told in tokens."""
    cache = {}
    X, y, groups = TX.text_windows(mlc.EXAMPLE_TEXT, 32, 512, 5000, 0, "bpe", 512, cache)
    vocab, merges, ids = TX.text_ids(mlc.EXAMPLE_TEXT, 512, "bpe", 512, cache)
    assert X.shape == y.shape == (len(groups), 32) and torch.equal(y[:, :-1], X[:, 1:].long())
    ids = ids.tolist()
    block = TX.text_block(len(ids), 32)
    for row, g in zip(X.long().tolist()[::13], groups.tolist()[::13]):
        start = next(i for i in range(g * block, (g + 1) * block) if ids[i:i + 32] == row)
        assert start + 32 < (g + 1) * block, (start, g)  # a window and its labels stay inside the block
    X2 = TX.text_windows(mlc.EXAMPLE_TEXT, 32, 512, 100, 0, "bpe", 512, cache)[0]
    assert len(X2) == 100 and torch.equal(X2, TX.text_windows(mlc.EXAMPLE_TEXT, 32, 512, 100, 0, "bpe", 512)[0])
    assert any(k[0] == "bpe" for k in cache) and any(k[0] == "ids" for k in cache)  # learned once, kept
    spec = _TS(dataset="text", text=mlc.EXAMPLE_TEXT, tokenizer="bpe", bpe_vocab=512, samples=5000)
    Xd, yd, gd = mlc.make_rows("text", (32,), 512, spec, torch.device("cpu"))
    assert torch.equal(Xd, X) and torch.equal(yd, y) and torch.equal(gd, groups)  # the dataset cuts the same
    short = _TS(dataset="text", text=mlc.EXAMPLE_TEXT[:600], tokenizer="bpe", bpe_vocab=512)
    try:
        mlc.make_rows("text", (64,), 512, short, torch.device("cpu"))
        raise AssertionError("a text shorter than its windows trained")
    except GraphError as exc:  # 600 characters pass for characters, not for tokens
        assert exc.code == "text_too_short" and "tokens (BPE)" in str(exc), exc
    print(f"[stage29] {len(X)} windows of 32 tokens, next-token labels, whole blocks; a short text told in tokens")


def test_your_gpt_reads_and_writes_bpe():
    """Stage 29 — Your GPT on BPE tokens: a vocabulary too large for the network is told, then the network
    gets the BPE's size, trains and writes; top-k 1 is the most likely token (as temperature 0), top-p is
    fixed by its seed."""
    gpt = _your_gpt(text=mlc.EXAMPLE_TEXT, tokenizer="bpe", bpe_vocab=256, epochs=2, samples=1200)
    st, res = _post("/train", gpt)
    assert st == 200 and any("BPE vocabulary has 256 tokens, but the network scores 96" in w for w in res["warnings"]), res
    for n in gpt["nodes"]:  # Fit vocabulary: the Embedding and the LM head get the BPE's 256
        if n["type"] == "Embedding":
            n["params"]["num_embeddings"] = 256
        if n["type"] == "LMHead":
            n["params"]["vocab"] = 256
    st, res = _post("/train", gpt)
    assert st == 200 and not any("BPE" in w for w in res["warnings"]), res["warnings"]
    st, prev = _post("/data/preview", gpt)
    assert st == 200 and prev["tokenizer"] == "bpe" and prev["bpe_size"] == 256 and prev["vocab_size"] == 256, prev
    shown = "".join(prev["token_pieces"])
    assert shown == mlc.EXAMPLE_TEXT[: len(shown)] and len(prev["token_pieces"]) == 400  # the text, as it is cut
    assert prev["text_tokens"] < len(mlc.EXAMPLE_TEXT) / 2 and prev["text_chars"] == len(mlc.EXAMPLE_TEXT)
    req = {"spec": gpt, "run_id": res["run_id"], "prompt": "Once", "length": 20}
    st, greedy = _post("/generate", {**req, "temperature": 0})
    st2, top1 = _post("/generate", {**req, "temperature": 1.5, "top_k": 1, "seed": 3})
    assert st == st2 == 200 and top1["text"] == greedy["text"], (greedy, top1)
    st, nucleus = _post("/generate", {**req, "temperature": 1.0, "top_p": 0.9, "seed": 1})
    st2, again = _post("/generate", {**req, "temperature": 1.0, "top_p": 0.9, "seed": 1})
    assert st == st2 == 200 and nucleus["text"] == again["text"] and nucleus["vocab_size"] == 256, nucleus
    st, _bad = _post("/generate", {**req, "top_p": 0})
    assert st == 422  # top-p is a share of the chances: above 0
    print(f"[stage29] Your GPT on 256 BPE tokens writes: «Once{greedy['text'][:60]}»")


def test_bpe_export_writes_like_the_app():
    """Stage 29 — the exported model.py learns the same BPE, cuts the same windows and writes the same
    text with top-k and top-p."""
    spec = GraphSpec.model_validate(_your_gpt(samples=800, epochs=1, tokenizer="bpe", bpe_vocab=96))
    model, _ = mlc.build_model(spec, seed=0)
    code = mlc.generate_pytorch(spec, include_training=True)
    assert "TOKENIZER = 'bpe'" in code and "BPE_SIZE = 96" in code and "def bpe_learn" in code, code[:300]
    assert "mlconstructor" not in code and "BPE tokens" in code
    ns = _exec_exported(code)
    X, y, groups = ns["make_data"](800, (64,), 96, 0)
    Xa, ya, ga = mlc.make_rows("text", (64,), 96, spec.train, torch.device("cpu"))
    assert torch.equal(X, Xa) and torch.equal(y, ya) and torch.equal(groups, ga)  # the same rows
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "w.pt")
        with open(path, "wb") as f:
            f.write(W.weights_bytes(model, data=None))
        gen = ns["load_weights"](ns["Model"](), path)
    vocab, merges = TX.text_tokens(spec.train.text, 96, "bpe", 96)
    app_text = TX.generate_text(model, vocab, 64, "Once", 30, 0.9, 0, merges, 10, 0.9)
    assert ns["write"](gen, "Once", 30, 0.9, 10, 0.9) == app_text  # the exported file writes exactly like the app
    print("[stage29] the exported model.py learns the same BPE and writes the same text (top-k, top-p)")


def test_documents_become_text():
    """Stage 29 — a PDF (pypdf) or a DOCX (the standard library) read as text: a book's lines put back
    together, a word hyphenated across a line made whole, ligatures as letters; a scan, a password, a
    broken or foreign file, one too large — each told with its code; over HTTP too."""
    pdf = _pdf(["The cat sat on", "the mat. A dog", "ran away in a won-", "derful field."], ["Page two (here)."])
    r = mlc.extract_text("book.pdf", pdf)
    assert r.format == "pdf" and r.pages == 2 and not r.truncated, r
    assert r.text == "The cat sat on the mat. A dog ran away in a wonderful field.\n\nPage two (here).", r.text
    docx = _docx('<w:p><w:r><w:t>Привет,</w:t></w:r><w:r><w:tab/><w:t xml:space="preserve"> мир</w:t></w:r></w:p>'
                 '<w:p><w:r><w:t>Вторая</w:t><w:br/><w:t>строка ﬁnal</w:t><w:delText>удалено</w:delText></w:r></w:p>')
    r = mlc.extract_text("note.docx", docx)
    assert r.format == "docx" and r.pages is None and r.text == "Привет,\t мир\nВторая\nстрока final", r.text
    assert _doc_code("x.bin", b"\x00\x01 not a document") == "text_file_unknown"
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("hello.txt", "a zip, not a docx")
    assert _doc_code("x.docx", buf.getvalue()) == "text_file_unknown"
    assert _doc_code("x.pdf", b"%PDF-1.4\n%garbage, cut short") == "text_file_broken"
    assert _doc_code("x.docx", b"PK\x03\x04 broken zip") == "text_file_broken"
    assert _doc_code("scan.pdf", _pdf([])) == "text_file_empty"  # a page without letters, as a scan
    from pypdf import PdfWriter

    w = PdfWriter()
    w.add_blank_page(200, 200)
    w.encrypt(user_password="pw", algorithm="RC4-128")
    locked = io.BytesIO()
    w.write(locked)
    assert _doc_code("locked.pdf", locked.getvalue()) == "text_file_protected"
    keep = DOCS.MAX_DOCUMENT_BYTES
    DOCS.MAX_DOCUMENT_BYTES = 10
    try:
        assert _doc_code("big.pdf", pdf) == "text_file_too_big"
    finally:
        DOCS.MAX_DOCUMENT_BYTES = keep
    long = mlc.extract_text("long.docx", _docx("<w:p><w:r><w:t>" + "слово " * 200_000 + "</w:t></w:r></w:p>"))
    assert long.truncated and len(long.text) == DOCS.MAX_TEXT_CHARS < long.chars, (long.chars, len(long.text))
    st, res = _post("/text/extract", {"name": "note.docx", "data": base64.b64encode(docx).decode()})
    assert st == 200 and res["text"].startswith("Привет") and res["format"] == "docx", res
    st, res = _post("/text/extract", {"name": "x.bin", "data": base64.b64encode(b"nothing").decode()})
    assert st == 422 and res["error"]["code"] == "text_file_unknown", res
    st, res = _post("/text/extract", {"name": "x.pdf", "data": "%%% not base64"})
    assert st == 422, res
    st, health = _asgi("GET", "/health")
    assert st == 200 and health["api"] == mlc.API_LEVEL >= 29, health
    print("[stage29] PDF and DOCX read as text (lines joined, hyphens mended); scans, passwords, broken files told")


# --------------------------------------------------------------------------- #
# Stage 30 — time series: price candles
# --------------------------------------------------------------------------- #
import typing as _typing  # noqa: E402

from mlconstructor import series as SER  # noqa: E402
from mlconstructor.datasets import candle_data as _candle_data  # noqa: E402
from mlconstructor.datasets import split_for as _split_for  # noqa: E402
from mlconstructor.schema import CandleFeature as _CandleFeature  # noqa: E402

_CANDLE_SETTINGS = {"lookback": 8, "features": ["ret", "range", "vol", "rsi"], "period": 14, "horizon": 1}


def _candle_table(n: int = 900, seed: int = 1, ar: float = -0.8, step: int = 3600, drop: tuple[int, int] | None = None,
                  names: tuple = ("Open time", "Open", "High", "Low", "Close", "Volume")) -> dict:
    """Hourly candles whose next move leans against the last one (``ar`` < 0): a rule a network can find."""
    rng = _np.random.default_rng(seed)
    r = _np.zeros(n)
    for i in range(1, n):
        r[i] = ar * r[i - 1] + rng.normal(0, 0.01)
    c = 100 * _np.exp(_np.cumsum(r))
    o = _np.r_[c[0], c[:-1]]
    h = _np.maximum(o, c) * (1 + rng.uniform(0, 0.003, n))
    lo = _np.minimum(o, c) * (1 - rng.uniform(0, 0.003, n))
    v = rng.uniform(100, 200, n)
    rows = [[1704067200 + step * i, round(float(o[i]), 4), round(float(h[i]), 4), round(float(lo[i]), 4),
             round(float(c[i]), 4), round(float(v[i]), 2)] for i in range(n)]
    if drop:
        del rows[drop[0]:drop[1]]
    return {"columns": [{"name": x, "type": "number"} for x in names], "rows": rows}


def _candle_net(shape, out: int, hidden: int = 32) -> dict:
    return {"nodes": [{"id": "in", "type": "Input", "params": {"shape": [shape] if isinstance(shape, int) else list(shape)}},
                      {"id": "flat", "type": "Flatten", "params": {}},
                      {"id": "fc1", "type": "Linear", "params": {"out_features": hidden}},
                      {"id": "act", "type": "ReLU", "params": {}},
                      {"id": "fc2", "type": "Linear", "params": {"out_features": out}},
                      {"id": "out", "type": "Output", "params": {}}],
            "edges": [["in", "flat"], ["flat", "fc1"], ["fc1", "act"], ["act", "fc2"], ["fc2", "out"]]}


def _candle_dict(out: int = 2, shape=32, table: dict | None = None, candles: dict | None = None, **train) -> dict:
    return {**_candle_net(shape, out), "train": {
        "dataset": "candles", "table": table or _candle_table(), "candles": {**_CANDLE_SETTINGS, **(candles or {})},
        "epochs": 10, "lr": 0.01, "seed": 0, "samples": 2000, **train}}


def _candle_spec(*args, **kw) -> GraphSpec:
    return GraphSpec.model_validate(_candle_dict(*args, **kw))


def _code_of(fn) -> str | None:
    try:
        fn()
    except GraphError as exc:
        return exc.code
    return None


def test_candle_columns_and_moments_are_read_as_exported():
    """Stage 30 — the columns are found by their names as exchanges and terminals export them
    (Binance, Yahoo, Finam's <DATE> <TIME>, MetaTrader, MOEX, Russian names); a moment is read from
    epoch seconds / ms / µs, ISO, 05.01.2024, 2024.01.05 or 20240105 — and a time of day kept in a
    column of its own from 10:00, 100000 (hhmmss) or 1000 (hhmm)."""
    fc = SER.find_columns
    assert fc(["Open time", "Open", "High", "Low", "Close", "Volume", "Close time"]) == {
        "time": 0, "open": 1, "high": 2, "low": 3, "close": 4, "volume": 5, "clock": None}
    yahoo = fc(["Date", "Open", "High", "Low", "Close", "Adj Close", "Volume"])
    assert yahoo["time"] == 0 and yahoo["close"] == 4 and yahoo["volume"] == 6 and yahoo["clock"] is None, yahoo
    assert fc(["<TICKER>", "<PER>", "<DATE>", "<TIME>", "<OPEN>", "<HIGH>", "<LOW>", "<CLOSE>", "<VOL>"]) == {
        "time": 2, "clock": 3, "open": 4, "high": 5, "low": 6, "close": 7, "volume": 8}
    moex = fc(["open", "close", "high", "low", "value", "volume", "begin", "end"])
    assert moex["time"] == 6 and moex["open"] == 0 and moex["close"] == 1 and moex["volume"] == 5, moex
    assert fc(["Дата", "Открытие", "Максимум", "Минимум", "Закрытие", "Объём"]) == {
        "time": 0, "open": 1, "high": 2, "low": 3, "close": 4, "volume": 5, "clock": None}
    assert fc(["price"]) == {"time": None, "open": None, "high": None, "low": None, "close": 0, "volume": None, "clock": None}
    day = SER._day_ms
    jan5 = 1704412800000.0
    assert day("2024-01-05") == day(20240105) == day("2024.01.05") == day("2024/01/05") == day("05.01.2024") == jan5
    assert day(1704412800) == day(1704412800000) == day(1704412800000000) == day("1704412800000") == jan5
    assert day(20240230) is None and day("2024.02.30") is None and day("soon") is None and day(True) is None
    clock = SER._clock_ms
    assert clock(100000) == clock("10:00") == clock("100000") == clock(1000, True) == 36_000_000.0
    assert clock(93000) == 34_200_000.0 and clock("10:00:05.5") == 36_005_500.0
    assert clock(250000) is None and clock("24:00") is None and clock(1060, True) is None
    hours = [jan5 + 3_600_000.0 * (10 + h) for h in range(6)]
    for rows, names in (  # Finam in numbers; MetaTrader in text; hhmm (no number past 2359); the moment in "Time"
        ([[20240105, 100000 + 10000 * h, 1, 1, 1, 1 + h, 1] for h in range(6)],
         ["<DATE>", "<TIME>", "<OPEN>", "<HIGH>", "<LOW>", "<CLOSE>", "<VOL>"]),
        ([["2024.01.05", f"{10 + h}:00", 1, 1, 1, 1 + h, 1] for h in range(6)],
         ["Date", "Time", "Open", "High", "Low", "Close", "Volume"]),
        ([[20240105, 1000 + 100 * h, 1, 1, 1, 1 + h, 1] for h in range(6)],
         ["date", "time", "open", "high", "low", "close", "vol"]),
        ([["2024-01-05", f"2024-01-05 1{h}:00", 1, 1, 1, 1 + h, 1] for h in range(6)],
         ["Date", "Time", "Open", "High", "Low", "Close", "Volume"]),
    ):
        got = SER.candle_series(rows, fc(names))
        assert list(got["t"]) == hours and got["bad"] == 0 and got["dupes"] == 0, (names, got["t"])
        assert list(got["c"]) == [1.0 + h for h in range(6)], names
    print("[stage30] candle columns found by name (Binance, Yahoo, Finam, MetaTrader, MOEX, Russian); moments as exported")


def test_candle_series_sorts_and_leaves_out_what_is_no_candle():
    """Stage 30 — the candles are taken in time order (the table may not be), a repeated moment keeps
    its first row, a row with no time or no positive price is left out; a missing open / high / low
    is the close and a missing volume 0; every candle remembers its table row."""
    rows = [[None if t is None else 1704067200 + t, c] for t, c in
            ((180, 10.0), (60, 11.0), (120, 12.0), (120, 13.0), (None, 1.0), (240, -1.0), (300, "1,5"), (360, "x"))]
    got = SER.candle_series(rows, {"time": 0, "close": 1})
    assert got["unsorted"] and got["dupes"] == 1 and got["bad"] == 3, got
    assert list(got["c"]) == [11.0, 12.0, 10.0, 1.5] and got["order"] == [1, 2, 0, 6], got
    assert list(got["o"]) == list(got["h"]) == list(got["l"]) == list(got["c"]) and list(got["v"]) == [0.0] * 4
    calm = SER.candle_series(sorted(r for r in rows if r[0] is not None and r[0] % 120 == 0), {"time": 0, "close": 1})
    assert not calm["unsorted"], calm
    print("[stage30] candles sorted by time; repeated moments and rows with no time or price left out, and counted")


def test_candle_gaps_and_the_windows_across_them():
    """Stage 30 — a step several times the usual one is a gap in time (a weekend between daily candles
    is not); a window that spans a gap — or whose label does — is left out, unless asked to keep them."""
    t = _np.arange(100) * 60e3
    t[50:] += 600e3  # ten minutes missing
    assert SER.time_gaps(t) == (60e3, [(50, 10)])
    days = _np.arange(30) * 86_400e3
    days[5:] += 2 * 86_400e3  # a weekend
    assert SER.time_gaps(days)[1] == [] and SER.time_gaps(t[:2]) == (0.0, [])
    rng = _np.random.default_rng(0)
    feats = rng.normal(size=(300, 2))
    feats[0] = _np.nan  # the first candle has no return yet
    y = _np.r_[rng.integers(0, 2, 298).astype(float), _np.nan, _np.nan]  # horizon 2: the last labels unknown
    ends = SER.candle_windows(feats, y, 10, 2)
    assert ends[0] == 10 and ends[-1] == 297 and len(ends) == 288, (ends[0], ends[-1], len(ends))
    kept = SER.candle_windows(feats, y, 10, 2, [(150, 5)], True)
    # the gap sits between candles 149 and 150: windows ending 148…158 hold both, or label across it
    assert set(ends.tolist()) - set(kept.tolist()) == set(range(148, 159)), sorted(set(ends.tolist()) - set(kept.tolist()))
    assert len(SER.candle_windows(feats, y, 10, 2, [(150, 5)], False)) == 288
    feats[100, 1] = _np.nan  # an unknown feature breaks the windows over it
    assert not [e for e in SER.candle_windows(feats, y, 10, 2) if e - 9 <= 100 <= e]
    w = SER.window_rows(feats, kept[:2], 10)
    assert w.shape == (2, 10, 2) and _np.array_equal(w[0], feats[1:11]) and SER.window_rows(feats, [], 10).shape == (0, 10, 2)
    print("[stage30] gaps in time found (weekends are not); windows across a gap or with a label across it left out")


def test_candle_features_and_labels_never_look_ahead():
    """Stage 30 — the leak check: every feature of a candle comes from it and the candles before it,
    so changing what comes later changes no earlier feature; the label looks exactly ``horizon``
    candles ahead. RSI is Wilder's; SMA and EMA the usual means."""
    rng = _np.random.default_rng(3)
    n = 400
    c = 100 * _np.exp(_np.cumsum(rng.normal(0, 0.01, n)))
    o = _np.r_[c[0], c[:-1]]
    h, lo, v = _np.maximum(o, c) * 1.002, _np.minimum(o, c) * 0.998, rng.uniform(1, 2, n)
    every = list(_typing.get_args(_CandleFeature))
    assert every == ["ret", "logp", "vol", "range", "body", "sma", "ema", "rsi", "volat"]
    f1 = SER.candle_features(o, h, lo, c, v, every, 14)
    for cut in (30, 200, n - 1):
        o2, h2, l2, c2, v2 = o.copy(), h.copy(), lo.copy(), c.copy(), v.copy()
        o2[cut:] *= 1.3
        h2[cut:] *= 1.9
        l2[cut:] *= 0.5
        c2[cut:] *= 1.7
        v2[cut:] *= 9
        f2 = SER.candle_features(o2, h2, l2, c2, v2, every, 14)
        assert _np.allclose(f1[:cut], f2[:cut], equal_nan=True), cut  # the past never moves
        assert not _np.allclose(f1[cut:], f2[cut:], equal_nan=True), cut
        y1, y2 = SER.candle_target(c, 3, "return"), SER.candle_target(c2, 3, "return")
        assert _np.allclose(y1[:cut - 3], y2[:cut - 3], equal_nan=True) and y1[cut - 3] != y2[cut - 3], cut
    known = ~_np.isnan(f1)
    assert not known[0, 0] and known[1:, 0].all()  # a return from the second candle on
    assert not known[:13, 5].any() and known[13:, 5].all() and not known[:14, 7].any() and known[14:, 7].all()
    assert _np.abs(f1[14:, 7]).max() <= 0.5  # RSI as −0.5 … 0.5
    assert abs(SER._sma(c, 14)[20] - c[7:21].mean()) < 1e-12
    ema = SER._ema(c, 14)
    assert abs(ema[13] - c[:14].mean()) < 1e-12 and abs(ema[14] - (2 / 15 * c[14] + 13 / 15 * ema[13])) < 1e-12
    rsi = SER._rsi(_np.array([1, 2, 3, 2, 3, 4, 3.0]), 3)  # changes 1, 1, −1, 1, 1, −1
    au, ad = 2 / 3, 1 / 3
    assert _np.isnan(rsi[:3]).all() and abs(rsi[3] - (100 - 100 / (1 + au / ad))) < 1e-9
    au, ad = (au * 2 + 1) / 3, (ad * 2 + 0) / 3
    assert abs(rsi[4] - (100 - 100 / (1 + au / ad))) < 1e-9 and SER._rsi(_np.arange(1, 6.0), 3)[3] == 100.0
    r = 100 * _np.log(c[1:] / c[:-1])
    assert _np.array_equal(SER.candle_target(c, 1, "direction", 0.5)[:-1], _np.where(r > 0.5, 2, _np.where(r < -0.5, 0, 1)))
    assert _np.array_equal(SER.candle_target(c, 1)[:-1], (r > 0).astype(float)) and _np.isnan(SER.candle_target(c, 1)[-1])
    assert _np.isnan(SER.candle_target(c[:3], 5)).all()
    print("[stage30] features use only the candle and the ones before it; the label looks exactly horizon candles ahead")


def test_candle_split_keeps_time_order_and_purges_the_horizon():
    """Stage 30 — the leak check of the split: in time order (training, validation, test), with
    ``horizon`` windows left out before each held-out part, so no training label reaches into a
    held-out window's future — on the windows of real candles, gaps and all."""
    for n, val, test, h in ((100, 0.2, 0.1, 1), (100, 0.2, 0.1, 5), (57, 0.25, 0.0, 3), (57, 0.0, 0.2, 2),
                            (30, 0.0, 0.0, 4), (10, 0.5, 0.5, 3)):
        tr_, va, te = (p.tolist() for p in SER.split_in_time(n, val, test, h))
        flat = tr_ + va + te
        assert flat == sorted(set(flat)), (n, val, test, h)  # in time order, no window twice
        assert len(te) == (round(n * test) if test else 0) and te == list(range(n - len(te), n))
        if va and tr_:
            assert va[0] - tr_[-1] == h + 1, (n, val, test, h)
        if te and (va or tr_):
            assert te[0] - (va or tr_)[-1] == h + 1, (n, val, test, h)
    for horizon in (1, 4):
        spec = _candle_spec(table=_candle_table(700, drop=(400, 406)), candles={"horizon": horizon}).train
        d = _candle_data(spec)
        used = d["used"]
        tr_, va, te = (used[p.numpy()] for p in d["split"])
        assert len(tr_) and len(va) and len(te)
        assert tr_.max() + horizon < va.min() and va.max() + horizon < te.min(), horizon  # no label reaches across
        p = mlc.data_preview(_candle_spec(table=_candle_table(700, drop=(400, 406)), candles={"horizon": horizon}))
        assert p.candles.purged == 2 * horizon and p.train_samples == len(tr_) and p.test_samples == len(te)
        parts = [x for x in p.candles.window_parts if x >= 0]
        assert [x for x in parts if x != 3] == sorted(x for x in parts if x != 3) and parts.count(3) == 2 * horizon
    few = _candle_data(_candle_spec(samples=100).train)  # Samples: the newest windows are taken
    assert list(few["used"]) == list(few["ends"][-100:]) and len(few["ends"]) > 100
    assert any("the newest 100 are taken" in w for w in mlc.data_preview(_candle_spec(samples=100)).candles.warnings)
    print("[stage30] split in time order with horizon windows purged before validation and test: no label crosses")


def test_candle_scaling_looks_at_training_windows_only():
    """Stage 30 — the leak check of the scaling: every feature is put on the training windows' own
    mean and spread; the held-out candles are not looked at, so changing them changes no training row."""
    rng = _np.random.default_rng(5)
    x = rng.normal(3.0, 2.0, size=(50, 4, 2))
    s1 = SER.scale_windows(x, _np.arange(30))
    x2 = x.copy()
    x2[30:] *= 100
    s2 = SER.scale_windows(x2, _np.arange(30))
    assert _np.allclose(s1[:30], s2[:30]) and not _np.allclose(s1[30:], s2[30:])
    flat = s1[:30].reshape(-1, 2)
    assert _np.allclose(flat.mean(0), 0, atol=1e-9) and _np.allclose(flat.std(0), 1)
    table = _candle_table(600)
    later = json.loads(json.dumps(table))
    for row in later["rows"][-40:]:  # the newest candles (all in the test part) change wildly
        row[1:5] = [v * 3 for v in row[1:5]]
        row[5] *= 50
    d1, d2 = _candle_data(_candle_spec(table=table).train), _candle_data(_candle_spec(table=later).train)
    tr1 = d1["split"][0].numpy()
    assert _np.array_equal(d1["X"][tr1], d2["X"][tr1]) and _np.array_equal(d1["y"][tr1], d2["y"][tr1])
    assert not _np.array_equal(d1["X"][-5:], d2["X"][-5:])
    print("[stage30] features scaled by the training windows alone: held-out candles change no training row")


def test_candles_train_and_predict_the_held_out_period():
    """Stage 30 — your candles from preview to a trained network and its predictions over the test
    period, window by window, next to what happened and the baseline it has to beat (always the most
    frequent direction); a return predicted as a number; three classes with a threshold; a sequence
    Input either way round."""
    spec = _candle_spec()
    p = mlc.data_preview(spec)
    ci = p.candles
    assert p.dataset == "candles" and p.task == "classification" and p.classes == ["down", "up"], (p.task, p.classes)
    assert ci.columns["time"] == "Open time" and ci.columns["close"] == "Close" and ci.candles == 900
    assert ci.windows == ci.used == 900 - (14 + 8 - 1) - 1 and ci.purged == 2 and ci.order == list(range(900))
    assert p.train_samples + p.val_samples + p.test_samples + 2 == ci.used and p.features == _CANDLE_SETTINGS["features"]
    assert len(ci.targets) == 900 and ci.targets[-1] is None and set(ci.targets[:-1]) == {0, 1}
    assert len(ci.c) == len(ci.t) == 900 and ci.t == sorted(ci.t) and all(lo <= c <= h for lo, c, h in zip(ci.l, ci.c, ci.h))
    model, _ = mlc.build_model(spec, seed=0)
    res = mlc.save_trained(model, (32,), spec.train, mlc.train_model(model, (32,), spec.train))
    pr = mlc.candle_predict(spec, res.run_id)
    assert pr.part == "test" and len(pr.ends) == p.test_samples and pr.ends == sorted(pr.ends) and not pr.warnings
    assert all(ci.window_parts[e] == 2 for e in pr.ends)  # the very windows of the test part
    assert pr.actual == [float(ci.targets[e]) for e in pr.ends] and len(pr.confidence) == len(pr.ends)
    assert pr.accuracy > pr.baseline + 0.1 and pr.baseline_class in ("down", "up"), (pr.accuracy, pr.baseline)
    assert f"{round(100 * pr.accuracy)}%" in pr.note and "No better" not in pr.note and pr.verdict == "beats"
    walk = mlc.candle_predict(_candle_spec(table=_candle_table(900, seed=5, ar=0.0)), res.run_id)  # a random walk: no rule
    from mlconstructor.trainer import _verdict  # 52 % against 51 % over 195 windows is luck; 70 % is not
    assert [_verdict(a, 0.51, 195)[0] for a in (0.50, 0.51, 0.52, 0.58, 0.70)] == ["worse", "worse", "chance", "chance", "beats"]
    assert _verdict(0.53, 0.51, 100_000)[0] == "beats" and abs(_verdict(0.6, 0.5, 100)[1] - 0.05) < 1e-12
    assert walk.verdict in ("chance", "worse") and ("Within chance" in walk.note or "No better" in walk.note), walk.note
    assert abs(mlc.test_run(spec, res.run_id).accuracy - pr.accuracy) < 1e-9  # the very test part of the final test
    common = max(range(2), key=lambda c: ci.class_counts[0][c])  # the training part's most frequent direction
    assert pr.baseline_class == p.classes[common] and abs(pr.baseline - pr.actual.count(common) / len(pr.actual)) < 1e-6
    other = _candle_spec(table=_candle_table(900, seed=2))  # other candles: the weights may have seen these windows
    assert mlc.candle_predict(other, res.run_id).warnings
    sv = _candle_spec(test_fraction=0.0)
    assert mlc.candle_predict(sv, res.run_id).part == "validation"
    assert _code_of(lambda: mlc.candle_predict(_candle_spec(test_fraction=0.0, val_fraction=0.0), res.run_id)) == "no_test_part"
    sr = _candle_spec(out=1, candles={"target": "return", "loss": "mae"})
    pre = mlc.data_preview(sr)
    assert pre.task == "regression" and pre.classes is None and pre.candles.classes is None
    m2, _ = mlc.build_model(sr, seed=0)
    r2 = mlc.save_trained(m2, (32,), sr.train, mlc.train_model(m2, (32,), sr.train))
    assert r2.task == "regression" and r2.metric == "r2", (r2.task, r2.metric)
    q = mlc.candle_predict(sr, r2.run_id)
    assert q.r2 > 0.1 and q.sign_right > 0.6 and q.mae > 0 and q.classes is None and q.baseline <= 0.01, (q.r2, q.sign_right)
    assert q.verdict == "beats" and "No better" not in q.note
    flat = mlc.candle_predict(_candle_spec(out=1, table=_candle_table(900, seed=5, ar=0.0), candles={"target": "return", "loss": "mae"}), r2.run_id)
    assert (flat.verdict == "worse") == ("No better than always giving the training mean" in flat.note), flat.note
    final = mlc.test_run(sr, r2.run_id)  # in % of the price, as the final test tells them
    assert abs(final.accuracy - q.r2) < 1e-6 and abs(final.mae - q.mae) < 1e-6, (final.accuracy, q.r2, final.mae, q.mae)
    assert abs(q.sign_right - sum((a > 0) == (b > 0) for a, b in zip(q.actual, q.predicted)) / len(q.actual)) < 1e-9
    s3 = _candle_spec(out=3, candles={"threshold": 0.5})
    p3 = mlc.data_preview(s3)
    assert p3.classes == ["down", "flat", "up"] and all(len(c) == 3 for c in p3.candles.class_counts)
    for prev in (p, p3):  # "always the same answer" is told exactly when the classes lean one way (5 points or more)
        c0 = prev.candles.class_counts[0]
        lean = 100 * max(c0) / sum(c0) >= 100 / len(c0) + 5
        assert lean == any("Always saying" in w for w in prev.candles.warnings), (c0, prev.candles.warnings)
    first = {}
    for loss in ("mse", "mae"):  # a return learns by the error the candles ask for
        s_ = _candle_spec(out=1, epochs=1, candles={"target": "return", "loss": loss})
        m_, _ = mlc.build_model(s_, seed=0)
        first[loss] = mlc.train_model(m_, (32,), s_.train).loss_curve[0]
    assert first["mse"] != first["mae"], first
    for shape in ((8, 4), (4, 8)):  # a sequence of candles, or features first (as a Conv1d reads them)
        s = _candle_spec(shape=shape, epochs=3)
        m, _ = mlc.build_model(s, seed=0)
        assert mlc.train_model(m, shape, s.train).final_accuracy > 0.6, shape
    X1, _y1, _ = mlc.make_rows("candles", (8, 4), 2, _candle_spec(shape=(8, 4)).train, torch.device("cpu"))
    X2, _y2, _ = mlc.make_rows("candles", (4, 8), 2, _candle_spec(shape=(4, 8)).train, torch.device("cpu"))
    assert torch.equal(X1.transpose(1, 2), X2)
    print(f"[stage30] candles train: {pr.accuracy:.0%} over the test period vs {pr.baseline:.0%} always «{pr.baseline_class}»; "
          f"a return R² {q.r2:.2f}, sign right {q.sign_right:.0%}")


def test_candles_mistakes_are_told():
    """Stage 30 — what keeps candles from training is told with its code and a fix: no table, no time or
    close column, a chosen column gone, the volume feature without a volume column, too few candles, an
    Input the window does not fit, too few outputs for the classes, a return with several outputs; Try it
    sends you to the period's predictions."""
    def preview(**kw):
        return lambda: mlc.data_preview(_candle_spec(**kw))

    no_table = _candle_dict()
    no_table["train"]["table"] = None
    assert _code_of(lambda: mlc.data_preview(GraphSpec.model_validate(no_table))) == "candles_missing"
    assert _code_of(preview(table=_candle_table(names=("a", "b", "c", "d", "e", "f")))) == "candles_columns"
    assert _code_of(preview(candles={"close": "gone"})) == "candles_columns"
    assert _code_of(preview(table=_candle_table(names=("time", "open", "high", "low", "close", "turnover")))) == "candles_columns"
    assert _code_of(preview(table=_candle_table(names=("time", "open", "high", "low", "close", "turnover")),
                            candles={"features": ["ret", "range"]}, shape=16)) is None
    assert _code_of(preview(table=_candle_table(40))) == "candles_too_short"
    try:
        mlc.data_preview(_candle_spec(table=_candle_table(40)))
    except GraphError as exc:
        assert exc.facts == {"candles": 40, "windows": 18} and "18 windows" in str(exc), (exc.facts, str(exc))
    session = {"columns": [{"name": n, "type": "number"} for n in ("<DATE>", "<TIME>", "<OPEN>", "<HIGH>", "<LOW>", "<CLOSE>", "<VOL>")],
               "rows": [[20260601 + day, 100000 + 10000 * h, 1 + (h % 3) / 10, 1.3, 0.9, 1 + ((h + day) % 4) / 10, 5]
                        for day in range(26) for h in range(9)]}  # 10:00–18:00 every day: each night a gap
    try:
        mlc.data_preview(_candle_spec(table=session, candles={"lookback": 16}, shape=64))  # 16 > 9 candles a day
        raise AssertionError("the nights left no window, and nothing was said")
    except GraphError as exc:
        assert exc.code == "candles_too_short" and "untick" in str(exc) and exc.facts["windows"] == 0, (exc.code, str(exc))
        assert exc.facts["with_gaps"] > 20, exc.facts
    assert mlc.data_preview(_candle_spec(table=session, candles={"skip_gaps": False})).candles.gaps == 25
    unfit = mlc.data_preview(_candle_spec(shape=30))  # the candles show before the network fits a window
    assert unfit.candles.candles == 900 and unfit.rows == [] and unfit.input_shape == [30], unfit.input_shape
    assert unfit.train_samples + unfit.val_samples + unfit.test_samples + unfit.candles.purged == unfit.candles.used
    assert _code_of(lambda: mlc.data_preview(_candle_spec(table=_candle_table(40), shape=30))) == "candles_too_short"
    d = mlc.diagnose(_candle_spec(shape=30))
    row = [x for x in d.problems + ([d.train_issue] if d.train_issue else []) if x.code == "custom_row_length"]
    assert row and [f.label for f in row[0].fixes][:2] == [
        "Set the Input to 32: 8 candles × 4 features in one row", "Set the Input to [8, 4]: a sequence of candles"], row
    fixed = FX.apply_fix(_candle_spec(shape=30), row[0].fixes[1].model_dump())
    assert not [x for x in mlc.diagnose(fixed).problems if x.code == "custom_row_length"]
    d3 = mlc.diagnose(_candle_spec(out=2, candles={"threshold": 0.5}))
    assert [x for x in d3.problems + ([d3.train_issue] if d3.train_issue else []) if x.code == "custom_label_range"]
    dr = mlc.diagnose(_candle_spec(out=2, candles={"target": "return"}))
    assert [x for x in dr.problems + ([dr.train_issue] if dr.train_issue else []) if x.code == "regression_output"]
    spec = _candle_spec(epochs=1)
    model, _ = mlc.build_model(spec, seed=0)
    run = mlc.save_trained(model, (32,), spec.train, mlc.train_model(model, (32,), spec.train)).run_id
    assert _code_of(lambda: mlc.predict(spec, run, input=[0.0] * 32)) == "predict_input"
    blobs = GraphSpec.model_validate({**_candle_net(32, 2), "train": {"dataset": "blobs"}})
    assert _code_of(lambda: mlc.candle_predict(blobs, run)) == "candles_missing"
    print("[stage30] candles that cannot train are told with a code and a fix (Input flat or as a sequence)")


def test_candles_http_and_projects():
    """Stage 30 — the candles over HTTP: the preview with the candles, training, the period's
    predictions (404 for a run that is gone, 422 with a code for no candles); a project keeps them."""
    spec = _candle_dict(epochs=3)
    st, prev = _post("/data/preview", spec)
    assert st == 200 and prev["candles"]["candles"] == 900 and prev["classes"] == ["down", "up"], (st, prev.get("error"))
    st, res = _post("/train", spec)
    assert st == 200 and res["run_id"], res
    st, pr = _post("/candles/predict", {"spec": spec, "run_id": res["run_id"]})
    assert st == 200 and pr["part"] == "test" and len(pr["ends"]) == prev["test_samples"], pr
    st, gone = _post("/candles/predict", {"spec": spec, "run_id": "0123456789abcdef"})
    assert st == 404, gone
    empty = _candle_dict()
    empty["train"]["table"] = None
    st, bad = _post("/candles/predict", {"spec": empty, "run_id": res["run_id"]})
    assert st == 422 and bad["error"]["code"] == "candles_missing", bad
    st, health = _asgi("GET", "/health")
    assert st == 200 and health["api"] == mlc.API_LEVEL >= 30, health
    st, ds = _asgi("GET", "/datasets")
    assert st == 200 and any(d["id"] == "candles" and "not financial advice" in d["description"] for d in ds)
    project = _project_from({**spec, "train": {k: v for k, v in spec["train"].items() if k != "table"}}, name="Свечи")
    project["data"] = spec["train"]["table"]  # the table is kept once, as for "Your data"
    st, norm = _post("/projects/normalize", project)
    assert st == 200 and norm["project"]["train"]["candles"]["lookback"] == 8, norm
    assert norm["project"]["train"]["dataset"] == "candles" and len(norm["project"]["data"]["rows"]) == 900
    print("[stage30] candles over HTTP: preview, train, the period's predictions; kept in a project")


def test_candles_export_builds_the_same_windows():
    """Stage 30 — the exported model.py embeds your candles and builds the very windows, labels and
    split in time the app trains on (the functions copied as they are); a return is a placeholder yet."""
    spec = _candle_spec(table=_candle_table(500, drop=(200, 204)), candles={"horizon": 2, "features": ["ret", "ema", "volat"]},
                        shape=24, samples=300)
    code = mlc.generate_pytorch(spec, include_training=True)
    assert "CANDLES = {" in code and "def candle_windows" in code and "HORIZON = 2" in code and "mlconstructor" not in code
    assert "not financial advice" in code
    ns = _exec_exported(code)
    X, y = ns["make_data"](300, (24,), 2, 0)
    Xa, ya, _ = mlc.make_rows("candles", (24,), 2, spec.train, torch.device("cpu"))
    assert torch.allclose(X, Xa) and torch.equal(y, ya), (X.shape, Xa.shape)  # the same windows and labels
    parts = ns["split_rows"](y, None, spec.train.val_fraction, spec.train.test_fraction, spec.train.seed)
    assert all(torch.equal(a, b) for a, b in zip(parts, _split_for(spec.train, ya, None)))
    ret = mlc.generate_pytorch(_candle_spec(out=1, candles={"target": "return"}), include_training=True)
    assert "placeholder" in ret and "CANDLES" not in ret
    print("[stage30] the exported model.py builds the same candle windows, labels and split in time as the app")


# --------------------------------------------------------------------------- #
# Stage 31 — your own activations: a formula editor
# --------------------------------------------------------------------------- #
from mlconstructor import formula as FML  # noqa: E402
from mlconstructor.layers.formula import FormulaModule  # noqa: E402
from mlconstructor.schema import FormulaCheckRequest  # noqa: E402

FORMULA_CASES_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                                  "frontend", "src", "app", "core", "formula-cases.json")
_SWISH = [{"name": "b", "value": 1.0, "trainable": True, "min": 0.1, "max": 5.0}]
# Stage 32 — a slope of its own for a step (the fast sigmoid's), and weights: a linear layer, your normalization, a gate,
# a polynomial layer
_FAST_SIGMOID = "1 / (1 + abs(4 * x))^2"
_LINEAR_W = [{"name": "W", "shape": ["out", "in"]}, {"name": "b", "shape": ["out"], "init": "zeros"}]
_NORM_F = "(x - mean(x)) / sqrt(var(x) + 1e-5) * g + b"
_NORM_W = [{"name": "g", "shape": ["in"], "init": "ones"}, {"name": "b", "shape": ["in"], "init": "zeros"}]
_GATE_W = [{"name": "W", "shape": ["in", "in"]}, {"name": "b", "shape": ["in"], "init": "zeros"}]
_POLY_W = [{"name": "W1", "shape": ["out", "in"]}, {"name": "W2", "shape": ["out", "in"]}, {"name": "b", "shape": ["out"], "init": "zeros"}]
_FX = [-7.3, -2.5, -1.0, -0.3, 0.0, 0.4, 1.0, 2.2, 6.1, 15.0]


def _num(v: float):
    """A number for JSON: not-a-number and infinities as words."""
    v = float(v)
    return v if math.isfinite(v) else ("nan" if v != v else ("inf" if v > 0 else "-inf"))


def _formula_cases() -> dict:
    """What the editor's reader (core/formula.ts) must say exactly as the backend does: the errors and their
    places, f and f' (autograd) at points that include the kinks, the checks, the reserved names."""
    errors = []
    for text, coeffs in [
        ("__import__('os')", []), ("x.__class__", []), ("eval(x)", []), ("open(x)", []), ("os.system", []), ("x[0]", []),
        ("lambda", []), ("2x", []), ("exp", []), ("exp()", []), ("max(x)", []), ("clamp(x, 1)", []), ("x +", []), ("(x", []),
        ("x)", []), ("x < 1 < 2", []), ("1e400", []), ("\u03b1*x", []), ("x; 1", []), ("x == 1", []), ("x & 1", []), ("", []),
        ("   ", []), ("c * x", []), ("x * * 2", []), ("sin x", []), ("x ,1", []), ("\u0663 + x", []), ("x\u00a0+ 1", []),
        ("(" * 41 + "x" + ")" * 41, []), ("x" + " + x" * 100, []), ("a * x", [{"name": "2a", "value": 1}]),
        ("x", [{"name": "lambda", "value": 1}]), ("x", [{"name": "pi", "value": 1}]), ("x", [{"name": "exp", "value": 1}]),
        ("x", [{"name": "a", "value": 1}, {"name": "a", "value": 2}]), ("x", [{"name": "a", "value": "1"}]),
        ("x", [{"name": "a", "value": True}]), ("x", [{"name": "a", "value": 1, "min": 2, "max": 1}]),
        ("x", [{"name": f"k{i}", "value": 1} for i in range(9)]), ("x", [{"name": "a_very_long_name17", "value": 1}]),
        ("x", "not a list"),
    ]:
        try:
            FML.parse(text, FML.read_coeffs(coeffs))
            raise AssertionError(f"read without a word: {text!r}")
        except FML.FormulaError as exc:
            errors.append({"formula": text, "coeffs": coeffs, "weights": [], "code": exc.code, "pos": exc.pos})
    # Stage 32 — the weights, @ and the reductions
    for text, coeffs, weights in [
        ("x @", [], []), ("W @ x", [], []), ("mean(x, x)", [], []), ("sum()", [], []), ("@ x", [], []),
        ("W @ x", [], [{"name": "2W", "shape": [2, 2]}]), ("x", [{"name": "a", "value": 1}], [{"name": "a", "shape": [2]}]),
        ("x", [], [{"name": "W", "shape": [2, 2, 2]}]), ("x", [], [{"name": "W", "shape": [0]}]), ("x", [], [{"name": "W", "shape": ["inn"]}]),
        ("x", [], [{"name": "W", "shape": [2], "init": "xavier"}]), ("x", [], [{"name": f"W{i}", "shape": [2]} for i in range(7)]),
        ("x", [], "not a list"), ("x", [], [{"name": "sum", "shape": [2]}]), ("x", [], [{"name": "W", "shape": []}]),
        ("x", [], [{"name": "W", "shape": [5000]}]), ("x", [], [{"name": "W", "shape": [True]}]),
        ("x", [], [{"name": "W", "shape": [2]}, {"name": "W", "shape": [3]}]), ("x", [], [7]),
    ]:
        try:
            cs = FML.read_coeffs(coeffs)
            FML.parse(text, cs, FML.read_weights(weights, cs))
            raise AssertionError(f"read without a word: {text!r}")
        except FML.FormulaError as exc:
            errors.append({"formula": text, "coeffs": coeffs, "weights": weights, "code": exc.code, "pos": exc.pos})
    values = []
    for text, coeffs in [
        ("max(x, 0)", []), ("max(x, a * x)", [{"name": "a", "value": 0.01, "min": 0.0, "max": 1.0}]),
        ("0.5 * x * (1 + erf(x / sqrt(2)))", []), ("x * sigmoid(x)", []), ("1 / (1 + exp(-x))", []), ("tanh(x)", []),
        ("x * sigmoid(b * x)", [{"name": "b", "value": 9.0, "trainable": True, "min": 0.1, "max": 5.0}]),
        ("softplus(x)", []), ("softplus(3 * x)", []), ("log(1 + abs(x))", []), ("sqrt(x^2 + 1)", []), ("sqrt(x)", []),
        ("log(x)", []), ("x^3 - 2*x", []), ("2^x", []), ("x^0.5", []), ("pow(abs(x), p)", [{"name": "p", "value": 1.5}]),
        ("clamp(x, lo, hi)", [{"name": "lo", "value": -1.0}, {"name": "hi", "value": 1.0}]),
        ("where(x > 0, x, a * (exp(x) - 1))", [{"name": "a", "value": 1.0}]), ("where(x > 0, sqrt(x), 0)", []),
        ("step(x) * x", []), ("sign(x) * x^2", []), ("sin(x) + cos(2*x)", []), ("atan(x) + asinh(x)", []),
        ("sinh(x) / cosh(x)", []), ("min(x, 1) - min(-x, 1)", []), ("x / (1 + abs(x))", []), ("erf(x)", []),
        ("erf(x / 3) * 3", []), ("e^(-x^2)", []), ("pi * x", []), ("-x^2", []), ("2^-x", []), ("x ** 2", []),
        ("(x > 1) * x + (x <= 1) * 0.5", []), ("tan(x)", []), ("relu(x - 1) + relu(-x)", []), ("abs(x)", []),
        ("1 / x", []), ("x * 0 + c", [{"name": "c", "value": 2.0}]), ("exp(x) / (1 + exp(x))", []),
    ]:
        cs = FML.read_coeffs(coeffs)
        tree, _used = FML.parse(text, cs)
        x = torch.tensor(_FX, dtype=torch.float64, requires_grad=True)
        y = FML.evaluate(tree, x, {c.name: torch.tensor(c.effective(), dtype=torch.float64) for c in cs})
        if y.requires_grad:
            (dy,) = torch.autograd.grad(y.sum(), x, allow_unused=True)
            dy = torch.zeros_like(x) if dy is None else dy
        else:
            dy = torch.zeros_like(x)
        values.append({"formula": text, "coeffs": coeffs, "x": _FX, "y": [_num(v) for v in y.tolist()],
                       "dy": [_num(v) for v in dy.tolist()]})
    checks = []
    for text, coeffs, grad in [*[(t, c, "") for t, c in [
            ("log(x)", []), ("step(x)", []), ("exp(x)", []), ("x * sigmoid(b * x)", _SWISH), ("1", []), ("x^5", []), ("tanh(5 * x)", []),
            ("sqrt(x)", []), ("relu(x)", []), ("1 / x", []), ("x * 0 + c", [{"name": "c", "value": 2.0}]), ("exp(x / 2) * step(x - 8)", [])]],
            # Stage 32 — under a slope of its own, the slope looked at is that one
            ("step(x)", [], _FAST_SIGMOID), ("x", [], "1 / x"), ("x", [], "0 * x"),
            ("step(x - t)", [{"name": "t", "value": 0.5}], "where(abs(x - t) < 0.5, 1, 0)")]:
        r = FML.check_formula(FormulaCheckRequest(formula=text, coeffs=coeffs, grad=grad, points=3))
        cs = FML.read_coeffs(coeffs)
        tree = FML.parse(text, cs)[0]
        found = FML.checks(tree, cs, FML.parse_grad(grad, cs, tree))
        checks.append({"formula": text, "coeffs": coeffs, "grad": grad, "codes": [w.code for w in r.warnings],
                       "facts": [{k: _num(v) for k, v in f.items()} for _c, f in found]})
    # Stage 32 — the sizes a formula with weights gives, or that they do not fit
    shapes = []
    for text, weights, in_dim, out in [
        ("W @ x + b", _LINEAR_W, 8, 16), ("x @ W", [{"name": "W", "shape": ["in", 3]}], 10, 0), (_NORM_F, _NORM_W, 10, 0),
        ("x * sigmoid(W @ x + b)", _GATE_W, 6, 0), ("W1 @ x + W2 @ x^2 + b", _POLY_W, 5, 7), ("sum(x)", [], 4, 0), ("norm(x) * x", [], 4, 0),
        ("x + 1", [], 3, 0), ("max(x, mean(x))", [], 5, 0), ("W @ x", [{"name": "W", "shape": [16, 8]}], 10, 0),
        ("x + b", [{"name": "b", "shape": ["out"]}], 10, 5), ("W * x", [{"name": "W", "shape": ["out", "in"]}], 4, 4),
        ("mean(W)", [{"name": "W", "shape": [3, 3]}], 3, 0), ("W + x", [{"name": "W", "shape": [3, 3]}], 3, 0),
        ("x + W @ W", [{"name": "W", "shape": [3, 3]}], 3, 0), ("x @ x", [], 3, 0), ("x + mean(2)", [], 3, 0),
        ("max(W, x)", [{"name": "W", "shape": [3, 3]}], 3, 0), ("(W * 2) @ x", [{"name": "W", "shape": [3, 3]}], 3, 0),
        ("W", [{"name": "W", "shape": [3, 3]}], 3, 0), ("x @ W + x", [{"name": "W", "shape": ["in", "out"]}], 4, 4),
    ]:
        ws = FML.read_weights(weights)
        tree, _used = FML.parse(text, [], ws)
        try:
            k = FML.shape_of(tree, in_dim, out or in_dim, ws)
            shapes.append({"formula": text, "weights": weights, "in": in_dim, "out": out, "size": int(k[1]) if k[0] == "v" else 1, "code": None})
        except FML.FormulaError as exc:
            shapes.append({"formula": text, "weights": weights, "in": in_dim, "out": out, "size": None, "code": exc.code})
    # Stage 32 — a slope of its own: f as it is, and the slope training gets (not a number there: none)
    grads = []
    for text, grad, coeffs in [
        ("step(x)", _FAST_SIGMOID, []),
        ("step(x - t)", "sigmoid(k * (x - t)) * (1 - sigmoid(k * (x - t))) * k", [{"name": "t", "value": 0.5}, {"name": "k", "value": 4.0}]),
        ("sign(x)", "where(abs(x) < 1, 1, 0)", []), ("step(x) * x", "1", []), ("relu(x)", "(x > 0) * 1 + (x <= 0) * 0.1", []),
        ("x", "1 / x", []), ("step(x)", "sqrt(x)", []),
    ]:
        cs = FML.read_coeffs(coeffs)
        tree = FML.parse(text, cs)[0]
        g = FML.parse_grad(grad, cs, tree)
        x = torch.tensor(_FX, dtype=torch.float64, requires_grad=True)
        y = FML.evaluate(tree, x, {c.name: torch.tensor(c.effective(), dtype=torch.float64) for c in cs}, g)
        (dy,) = torch.autograd.grad(y.sum(), x)
        grads.append({"formula": text, "grad": grad, "coeffs": coeffs, "x": _FX, "y": [_num(v) for v in y.tolist()],
                      "dy": [_num(v) for v in dy.tolist()]})
    grad_errors = []
    for text, grad, weights in [("W @ x", "1", [{"name": "W", "shape": ["out", "in"]}]), ("x", "mean(x)", []), ("x", "2x", []),
                                ("x", "q * x", []), ("x", "x @ x", []), ("sum(x) * x", "1", []), ("x", "exp", [])]:
        try:
            ws = FML.read_weights(weights)
            tree = FML.parse(text, [], ws)[0]
            FML.parse_grad(grad, [], tree)
            raise AssertionError(f"a slope read without a word: {grad!r}")
        except FML.FormulaError as exc:
            grad_errors.append({"formula": text, "grad": grad, "weights": weights, "code": exc.code, "pos": exc.pos})
    return {"reserved": sorted(FML.RESERVED), "functions": FML.FUNCTIONS, "errors": errors, "values": values, "checks": checks,
            "shapes": shapes, "grads": grads, "grad_errors": grad_errors}


def test_formula_cases_match_the_editor():
    """Stage 31 — the editor reads formulas itself (core/formula.ts) to draw f and f' as you type; the cases
    it is tested against are the backend's: the same errors at the same places, the same values and slopes
    (torch's autograd, kinks included), the same checks, the same reserved names."""
    with open(FORMULA_CASES_PATH, encoding="utf-8") as f:
        stored = json.load(f)
    now = json.loads(json.dumps(_formula_cases()))
    assert stored == now, "formula-cases.json is out of date: regenerate it from _formula_cases()"
    assert len(stored["errors"]) >= 40 and len(stored["values"]) >= 40 and len(stored["checks"]) >= 12
    assert len(stored["shapes"]) >= 20 and len(stored["grads"]) >= 6 and len(stored["grad_errors"]) >= 6  # Stage 32
    print(f"[stage31] the editor's formula cases are the backend's ({len(stored['errors'])} mistakes, {len(stored['values'])} formulas)")


def test_formulas_are_read_never_run():
    """Stage 31 — the safe parser: anything outside the allow-list is refused with a code and its place —
    attributes, strings, brackets, unknown functions and names, Unicode lookalikes; nothing in the module
    runs text as code."""
    refused = {"__import__('os')": "formula_syntax", "x.__class__": "formula_syntax", "eval(x)": "formula_function",
               "open(x)": "formula_function", "os.system": "formula_syntax", "getattr(x, 1)": "formula_function",
               "lambda": "formula_name", "exec": "formula_name", "x[0]": "formula_syntax", "{x}": "formula_syntax",
               "x if 1 else 0": "formula_syntax", "\\x41": "formula_syntax", "\u0441os(x)": "formula_syntax",
               "x" + " + x" * 100: "formula_size", "(" * 41 + "x" + ")" * 41: "formula_size"}
    for text, code in refused.items():
        try:
            FML.parse(text, [])
            raise AssertionError(f"accepted: {text!r}")
        except FML.FormulaError as exc:
            assert exc.code == code and exc.pos is not None, (text, exc.code, exc.pos)
    import ast as _pyast
    tree = _pyast.parse(open(FML.__file__, encoding="utf-8").read())
    called = {n.func.id for n in _pyast.walk(tree) if isinstance(n, _pyast.Call) and isinstance(n.func, _pyast.Name)}
    assert not called & {"eval", "exec", "compile", "__import__"}, called
    # the export writes torch code from the tree: only torch calls, names it declared, numbers it formatted
    code = FML.source(FML.parse("where(x > a, x, a * (exp(x) - 1)) + 2^x", FML.read_coeffs([{"name": "a", "value": 0.5}]))[0])
    names = {n.id for n in _pyast.walk(_pyast.parse(code)) if isinstance(n, _pyast.Name)}
    assert names <= {"x", "a", "torch", "_t"}, names
    print("[stage31] formulas are read by the allow-list, never run: attributes, strings, unknown functions refused")


def test_formula_values_slopes_and_parents():
    """Stage 31 — a formula is computed by torch operations, its slope by autograd; the built-in activations
    written as formulas ("create a layer from…") give their very values; coefficients stay in their ranges."""
    x = torch.linspace(-8, 8, 801, dtype=torch.float64)
    built_in = {"ReLU": torch.nn.ReLU(), "LeakyReLU": torch.nn.LeakyReLU(0.01), "GELU": torch.nn.GELU(), "SiLU": torch.nn.SiLU(),
                "Sigmoid": torch.nn.Sigmoid(), "Tanh": torch.nn.Tanh()}
    assert set(FML.PARENTS) == set(built_in)
    for name, (text, coeffs) in FML.PARENTS.items():
        cs = FML.read_coeffs(coeffs)
        mod = FormulaModule(FML.parse(text, cs)[0], cs, text).double()
        assert torch.allclose(mod(x), built_in[name](x), atol=1e-12), name
    infos = {i.type: i for i in mlc.catalog()}
    assert infos["GELU"].formula.formula == FML.PARENTS["GELU"][0] and infos["Linear"].formula is None
    assert [p.type for p in infos["Formula"].params][:3] == ["str", "formula", "coeffs"] and infos["Formula"].category == "activation"
    # Stage 32 — a slope of its own, the weights and the output size come after
    assert [p.name for p in infos["Formula"].params] == ["name", "formula", "coeffs", "grad", "weights", "out"]
    cs = FML.read_coeffs([{"name": "b", "value": 9.0, "trainable": True, "min": 0.1, "max": 5.0}])
    mod = FormulaModule(FML.parse("x * sigmoid(b * x)", cs)[0], cs, "x * sigmoid(b * x)")
    assert abs(float(mod(torch.tensor([1.0]))[0]) - 1 / (1 + math.exp(-5.0))) < 1e-6  # 9 kept at 5
    xs, ys, dys = FML.curve(FML.parse("x^3", [])[0], [], -2, 2, 5)
    assert xs.tolist() == [-2, -1, 0, 1, 2] and ys.tolist() == [-8, -1, 0, 1, 8] and dys.tolist() == [12, 3, 0, 3, 12]
    print("[stage31] formulas computed by torch, slopes by autograd; ReLU, LeakyReLU, GELU, SiLU, Sigmoid, Tanh as formulas match")


def test_formula_checks_tell_what_breaks():
    """Stage 31 — over x from -10 to 10: not a number or infinite somewhere, a dead function (no slope on
    most of the range), explosive growth, no x at all."""
    def codes(text, coeffs=()):
        return [w.code for w in mlc.check_formula(FormulaCheckRequest(formula=text, coeffs=list(coeffs))).warnings]

    assert codes("log(x)") == ["formula_nan"] and codes("1 / x") == ["formula_nan"]
    assert codes("step(x)") == ["formula_dead"] and codes("exp(x)") == ["formula_explodes"]
    assert codes("1") == ["formula_no_x", "formula_dead"] and codes("x * sigmoid(b * x)", _SWISH) == []
    assert codes("relu(x)") == [] and codes("tanh(x)") == [] and codes("x^5") == ["formula_explodes"]
    r = mlc.check_formula(FormulaCheckRequest(formula="sqrt(x)", coeffs=[], lo=-1, hi=1, points=5))
    assert r.ok and r.y[:2] == [None, None] and r.y[2] == 0.0 and r.dy[2] is None and r.x == [-1, -0.5, 0, 0.5, 1]
    bad = mlc.check_formula(FormulaCheckRequest(formula="x * eval(x)", coeffs=[]))
    assert not bad.ok and bad.error.code == "formula_function" and bad.error.pos == 4
    unused = mlc.check_formula(FormulaCheckRequest(formula="a * x", coeffs=[{"name": "a", "value": 1}, {"name": "k", "value": 2}]))
    assert unused.used == ["a"] and unused.unused == ["k"]
    print("[stage31] the checks: not a number, dead, explosive, no x — and where a formula cannot be read")


def _formula_net(formula: str = "x * sigmoid(b * x)", coeffs=None, name: str = "Swish-β", **train) -> dict:
    return {"nodes": [{"id": "in", "type": "Input", "params": {"shape": [8]}},
                      {"id": "fc1", "type": "Linear", "params": {"out_features": 32}},
                      {"id": "act", "type": "Formula", "params": {"name": name, "formula": formula,
                                                                 "coeffs": _SWISH if coeffs is None else coeffs}},
                      {"id": "fc2", "type": "Linear", "params": {"out_features": 4}},
                      {"id": "out", "type": "Output", "params": {}}],
            "edges": [["in", "fc1"], ["fc1", "act"], ["act", "fc2"], ["fc2", "out"]],
            "train": {"dataset": "blobs", "epochs": 3, "lr": 0.01, "samples": 512, "seed": 0, **train}}


def test_a_formula_layer_trains_and_exports():
    """Stage 31 — a network with your activation trains (a learned coefficient moves, a fixed one stays), and
    the exported model.py has a class with your formula that gives the very same outputs."""
    spec = GraphSpec.model_validate(_formula_net(coeffs=_SWISH + [{"name": "k", "value": 1.0, "trainable": False}],
                                                 formula="k * x * sigmoid(b * x)"))
    model, build = mlc.build_model(spec, seed=0)
    assert [s.out_shape for s in build.layers if s.id == "act"][0] == [32]
    fm = [m for m in model.modules() if isinstance(m, FormulaModule)][0]
    res = mlc.train_model(model, (8,), spec.train)
    assert res.final_loss < res.loss_curve[0] and res.final_accuracy > 0.8, (res.loss_curve[0], res.final_loss)
    assert abs(float(fm.coef["b"]) - 1.0) > 1e-4 and float(fm.fixed_k) == 1.0  # b learned, k fixed
    assert set(model.state_dict()) >= {"_mods.n_act.coef.b", "_mods.n_act.fixed_k"}
    code = mlc.generate_pytorch(spec, include_training=True)
    assert "class Swish_" in code and "f(x) = k * x * sigmoid(b * x)" in code and "mlconstructor" not in code
    ns = _exec_exported(code)
    exported = ns["Model"]()
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "w.pt")
        with open(path, "wb") as f:
            f.write(W.weights_bytes(model, data=None))
        ns["load_weights"](exported, path)
    inp = torch.randn(6, 8)
    model.eval()
    exported.eval()
    assert torch.allclose(model(inp), exported(inp), atol=1e-6)
    two = GraphSpec.model_validate({**_formula_net(), "nodes": _formula_net()["nodes"][:3] + [
        {"id": "act2", "type": "Formula", "params": {"formula": "max(x, 0.1 * x)", "coeffs": []}},
        {"id": "act3", "type": "Formula", "params": {"name": "Swish-β", "formula": "x * sigmoid(b * x)", "coeffs": _SWISH}},
    ] + _formula_net()["nodes"][3:], "edges": [["in", "fc1"], ["fc1", "act"], ["act", "act2"], ["act2", "act3"], ["act3", "fc2"], ["fc2", "out"]]})
    code2 = mlc.generate_pytorch(two, include_training=False)
    assert code2.count("class Swish_") == 1 and code2.count("class Formula_") == 1  # one class per formula
    _exec_exported(code2)
    print(f"[stage31] your activation trains ({res.final_accuracy:.0%}, b {float(fm.coef['b']):.3f}) and exports as a class of its own")


def test_formula_mistakes_are_told():
    """Stage 31 — a formula that cannot be read is told at its node, with its place and a fix that opens the
    formula editor; one that breaks, dies or explodes is a warning."""
    def problems(formula, coeffs=None):
        d = mlc.diagnose(GraphSpec.model_validate(_formula_net(formula, coeffs)))
        return d.problems + ([d.train_issue] if d.train_issue else []), d.warnings

    errs, _ = problems("x * eval(x)")
    e = [p for p in errs if p.code == "formula_function"][0]
    assert e.node_id == "act" and [f.label for f in e.fixes] == ["Open the formula editor"], e
    for formula, coeffs, code in [("2x", [], "formula_syntax"), ("c * x", [], "formula_name"), ("max(x)", [], "formula_arity"),
                                  ("1", [], "formula_no_x"), ("x", [{"name": "x", "value": 1}], "formula_coeff")]:
        errs, _ = problems(formula, coeffs)
        assert [p.code for p in errs if p.node_id == "act"] == [code], (formula, [p.code for p in errs])
    for formula, code in [("log(x)", "formula_nan"), ("step(x) * 3", "formula_dead"), ("exp(x)", "formula_explodes")]:
        _, warns = problems(formula, [])
        assert code in [w.code for w in warns if w.node_id == "act"], (formula, [w.code for w in warns])
    try:
        mlc.build_model(GraphSpec.model_validate(_formula_net("x +", [])))
        raise AssertionError("built")
    except GraphError as exc:
        assert exc.code == "formula_syntax" and exc.node_id == "act" and exc.facts["pos"] == 3, (exc.code, exc.facts)
    print("[stage31] formula mistakes told at their node with a fix; breaking, dead and explosive formulas warned")


def test_formula_http_and_projects():
    """Stage 31 — POST /formula/check over HTTP (not-a-number as null), the palette with the Formula layer and
    the activations' formulas, and a project that keeps its own layers."""
    st, r = _post("/formula/check", {"formula": "log(x)", "coeffs": [], "lo": -1, "hi": 1, "points": 3})
    assert st == 200 and r["ok"] and r["y"][0] is None and r["warnings"][0]["code"] == "formula_nan", r
    st, r = _post("/formula/check", {"formula": "x.__class__", "coeffs": []})
    assert st == 200 and not r["ok"] and r["error"]["code"] == "formula_syntax" and r["error"]["pos"] == 1, r
    st, layers = _asgi("GET", "/layers")
    by = {li["type"]: li for li in layers}
    assert st == 200 and by["Formula"]["params"][1]["type"] == "formula" and by["SiLU"]["formula"]["formula"] == "x * sigmoid(x)"
    st, health = _asgi("GET", "/health")
    assert st == 200 and health["api"] == mlc.API_LEVEL >= 31, health
    mine = {"key": "swish-b", "name": "Swish-β", "description": "x · sigmoid(βx)", "family": "activation", "parent": "SiLU",
            "formula": "x * sigmoid(b * x)", "coeffs": _SWISH}
    project = _project_from(_formula_net(), name="Своя активация")
    project["layers"] = [mine]
    st, norm = _post("/projects/normalize", project)
    assert st == 200 and norm["project"]["layers"][0]["key"] == "swish-b" and norm["project"]["layers"][0]["coeffs"][0]["trainable"], norm
    st, trained = _post("/train", _formula_net())
    assert st == 200 and trained["final_accuracy"] > 0.5, trained
    print("[stage31] /formula/check over HTTP, the palette's formulas, My layers kept with the project")


# --------------------------------------------------------------------------- #
# Stage 31 (addition) — every optimizer this loop can use, and a hint for every layer
# --------------------------------------------------------------------------- #
import contextlib as _contextlib  # noqa: E402
import copy as _copy  # noqa: E402
from typing import get_args as _get_args  # noqa: E402

from mlconstructor import optimizers as OPT  # noqa: E402
from mlconstructor.guide import LAYER_GUIDE  # noqa: E402


def test_every_layer_has_a_hint():
    """Stage 31 (addition) — every layer of the palette has a hint on hover: its strengths and when to take
    it, none copied from another layer, told in Russian too; the guide holds no layer that is gone."""
    assert set(LAYER_GUIDE) == set(mlc.LAYER_REGISTRY), sorted(set(LAYER_GUIDE) ^ set(mlc.LAYER_REGISTRY))
    en = {li.type: li for li in mlc.catalog()}
    assert all(li.pros and li.use and li.pros != li.use and li.pros != li.doc for li in en.values())
    assert len({li.pros for li in en.values()}) == len(en) and len({li.use for li in en.values()}) == len(en)
    with language("ru"):
        ru = {li.type: li for li in mlc.catalog()}
    for t, li in ru.items():
        assert _CYR.search(li.pros) and _CYR.search(li.use) and li.pros != en[t].pros, (t, li.pros)
    st, layers = _asgi("GET", "/layers")
    assert st == 200 and all(li["pros"] and li["use"] for li in layers)
    print(f"[stage31+] {len(en)} layers, each with a hint on hover: its strengths and when to take it (EN and RU)")


def test_every_optimizer_is_its_torch_class_and_descends():
    """Stage 31 (addition) — the 16 optimizers: each is the torch class it names with its own settings
    (momentum, Nesterov, AMSGrad, L-BFGS' line search), the learning rate given and the weight decay —
    AdamW's 0.01 unless set (0 too), none for Rprop and L-BFGS; from the same start on the same batch each
    one lowers the loss (L-BFGS through its closure); a step of L-BFGS that breaks puts the weights back."""
    assert set(_get_args(TrainSpec.model_fields["optimizer"].annotation)) == set(OPT.IDS) and len(OPT.IDS) == 16
    torch.manual_seed(0)
    X = torch.randn(96, 6)
    y = (X[:, 0] + X[:, 1] > 0).long() + 2 * (X[:, 2] > 0).long()
    start = torch.nn.Sequential(torch.nn.Linear(6, 16), torch.nn.Tanh(), torch.nn.Linear(16, 4))
    loss_fn = torch.nn.CrossEntropyLoss()
    drops = {}
    for o in OPT.OPTIMIZERS:
        model = _copy.deepcopy(start)
        opt = OPT.make_optimizer(model.parameters(), TrainSpec(optimizer=o.id, lr=o.lr))
        g = opt.param_groups[0]
        assert type(opt) is getattr(torch.optim, o.cls) and g["lr"] == o.lr, (o.id, type(opt))
        assert all(g[k] == v for k, v in o.kwargs.items()), (o.id, g)
        assert g.get("weight_decay", 0.0) == (0.01 if o.id == "adamw" else 0.0), (o.id, g.get("weight_decay"))
        before = float(loss_fn(model(X), y))
        for _ in range(15):
            opt.zero_grad()
            loss = loss_fn(model(X), y)
            loss.backward()
            assert OPT.take_step(opt, model, loss, lambda: loss_fn(model(X), y)), o.id
        after = float(loss_fn(model(X), y))
        assert after < before, (o.id, before, after)
        drops[o.id] = before - after
    want = {"sgd": ("SGD", {"momentum": 0}), "momentum": ("SGD", {"momentum": 0.9, "nesterov": False}),
            "nesterov": ("SGD", {"momentum": 0.9, "nesterov": True}), "adam": ("Adam", {"amsgrad": False}),
            "adamw": ("AdamW", {"weight_decay": 0.01}), "amsgrad": ("Adam", {"amsgrad": True}),
            "lbfgs": ("LBFGS", {"line_search_fn": "strong_wolfe", "history_size": 10, "max_iter": 10})}
    for oid, (cls, kv) in want.items():  # what each one is, said apart from the table it comes from
        opt = OPT.make_optimizer(start.parameters(), TrainSpec(optimizer=oid))
        assert type(opt).__name__ == cls and all(opt.param_groups[0][k] == v for k, v in kv.items()), (oid, opt.param_groups[0])
    for oid, decay, want_decay in (("adamw", 0.1, 0.1), ("adamw", 0.0, 0.0), ("adam", 0.05, 0.05), ("sgd", 0.0, 0.0)):
        g = OPT.make_optimizer(start.parameters(), TrainSpec(optimizer=oid, weight_decay=decay)).param_groups[0]
        assert g["weight_decay"] == want_decay, (oid, decay, g["weight_decay"])
    for oid in ("rprop", "lbfgs"):
        assert "weight_decay" not in OPT.settings(TrainSpec(optimizer=oid, weight_decay=0.1))[1]
    try:
        TrainSpec(weight_decay=2.0)
        raise AssertionError("a weight decay of 2 was accepted")
    except ValueError:
        pass
    # L-BFGS: a loss that stops being a number is not taken — the weights stay as they were
    model = _copy.deepcopy(start)
    opt = OPT.make_optimizer(model.parameters(), TrainSpec(optimizer="lbfgs", lr=1.0))
    keep = [p.detach().clone() for p in model.parameters()]
    opt.zero_grad()
    loss = loss_fn(model(X), y)
    loss.backward()
    assert not OPT.take_step(opt, model, loss, lambda: (model(X) * float("nan")).sum())
    assert all(torch.equal(a, b) for a, b in zip(keep, model.parameters()))
    print(f"[stage31+] {len(drops)} optimizers, each its torch class with its settings, each lowers the loss "
          f"(L-BFGS by {drops['lbfgs']:.2f}, Adam by {drops['adam']:.3f}); a broken L-BFGS step is not taken")


def test_optimizers_train_export_and_are_told():
    """Stage 31 (addition) — through the app: AdamW and L-BFGS train a network (L-BFGS on the whole batch; on
    small batches with a warning); GET /optimizers, in Russian too; the export names the optimizer with its
    settings and trains with it — L-BFGS through its closure; the learning rate is judged against the
    optimizer's own (1 is right for Adadelta and L-BFGS, too far for Adam)."""
    import shutil

    def spec_with(**train):
        return GraphSpec.model_validate({**RUN_MLP, "train": {**RUN_MLP["train"], **train}})

    def run(**train):
        spec = spec_with(**train)
        model, build = mlc.build_model(spec, seed=0)
        return mlc.train_model(model, tuple(build.layers[0].out_shape), spec.train)

    adamw = run(optimizer="adamw", lr=0.003, epochs=4)
    full = run(optimizer="lbfgs", lr=1.0, batch_size=4096, epochs=8)
    assert adamw.final_accuracy > 0.8 and full.final_accuracy > 0.8 and not full.warnings, \
        (adamw.final_accuracy, full.final_accuracy, full.warnings)
    small = run(optimizer="lbfgs", lr=1.0, batch_size=64, epochs=1)
    assert any(w.startswith("L-BFGS takes every batch for the whole data") for w in small.warnings), small.warnings
    st, cat = _asgi("GET", "/optimizers")
    assert st == 200 and [o["id"] for o in cat] == list(OPT.IDS), cat
    assert all(o["summary"] and o["pros"] and o["best_for"] and o["watch"] and o["lr"] > 0 for o in cat)
    by = {o["id"]: o for o in cat}
    assert by["adamw"]["torch"] == "AdamW" and by["adamw"]["decay"] == 0.01 and not by["lbfgs"]["takes_decay"], by["adamw"]
    with language("ru"):
        ru = mlc.optimizer_catalog()
    assert all(_CYR.search(o.summary) and _CYR.search(o.pros) and _CYR.search(o.best_for) and _CYR.search(o.watch) for o in ru)
    assert {o.id: o.name for o in ru}["momentum"] == "SGD + импульс"
    code = mlc.generate_pytorch(spec_with(optimizer="adamw"), include_training=True)
    assert "OPTIMIZER = torch.optim.AdamW" in code and "OPTIMIZER_KW = {'weight_decay': 0.01}" in code, code[:200]
    assert code.count("lr=LR, **OPTIMIZER_KW)") == 1  # the settings reach the optimizer
    gen = mlc.generate_pytorch(GraphSpec.model_validate({**_AUTOENCODER, "train": {**_AUTOENCODER["train"], "optimizer": "adamw"}}),
                               include_training=True)
    assert "OPTIMIZER = torch.optim.AdamW" in gen and gen.count("lr=LR, **OPTIMIZER_KW)") == 1  # the generative loop too
    code = mlc.generate_pytorch(spec_with(optimizer="lbfgs", lr=1.0, batch_size=4096, epochs=3), include_training=True)
    assert "OPTIMIZER = torch.optim.LBFGS" in code and "'line_search_fn': 'strong_wolfe'" in code and "opt.step(closure)" in code
    ns = _exec_exported(code)
    out = io.StringIO()
    d = tempfile.mkdtemp()
    cwd = os.getcwd()
    try:
        os.chdir(d)
        with _contextlib.redirect_stdout(out):
            ns["main"]()
    finally:
        os.chdir(cwd)
        shutil.rmtree(d, ignore_errors=True)
    accs = [float(a) for a in _re.findall(r"train_acc ([0-9.]+)", out.getvalue())]
    assert len(accs) == 3 and accs[-1] > 0.8, out.getvalue()

    def lr_warned(**train):
        return [w for w in mlc.diagnose(spec_with(**train)).warnings if w.code == "lr_extreme"]

    assert not lr_warned(optimizer="adadelta", lr=1.0) and not lr_warned(optimizer="lbfgs", lr=1.0)
    w = lr_warned(optimizer="adam", lr=1.0)
    assert w and w[0].fixes[0].label == "Set the learning rate to 0.001", w
    w = lr_warned(optimizer="adadelta", lr=50.0)
    assert w and w[0].fixes[0].label == "Set the learning rate to 1", w
    print(f"[stage31+] AdamW {adamw.final_accuracy:.0%}, L-BFGS on the whole batch {full.final_accuracy:.0%}; "
          f"/optimizers in EN and RU; the export trains with L-BFGS ({accs[-1]:.0%}); the learning rate judged per optimizer")


def test_moe_balances_its_experts():
    """Stage 39 — a sigmoid router's balancing bias (DeepSeek-V3's rule, no extra loss): no gradient reaches it and
    the optimizer leaves it alone; after every training step it rises by the balancing speed for an expert that got
    fewer tokens than the average and falls for one that got more. Evaluation leaves it as it is, a softmax router
    has none, and the exported script nudges it after each step too."""
    from mlconstructor.export import _GEN_MAIN, _TRAIN_BODY, _balanced, generate_pytorch
    from mlconstructor.llm_modules import MixtureOfExperts
    from mlconstructor.optimizers import take_step

    torch.manual_seed(0)
    moe = MixtureOfExperts(16, 4, 1, 8, router="sigmoid", norm_topk=False, bias_speed=0.05)
    assert moe.router_bias is not None and not moe.router_bias.requires_grad
    with torch.no_grad():
        moe.router_bias[0] = 1.0  # every token goes to expert 0
    x = torch.randn(8, 12, 16)
    opt = torch.optim.SGD(moe.parameters(), lr=0.0)  # the weights stay: only the balancing moves the choice

    def step():
        opt.zero_grad()
        loss = moe(x).pow(2).mean()
        loss.backward()
        assert moe.router_bias.grad is None
        load = moe.load.clone()
        assert take_step(opt, moe, loss, lambda: loss)
        return load

    first = step()
    assert first.tolist() == [96.0, 0.0, 0.0, 0.0], first
    assert torch.allclose(moe.router_bias, torch.tensor([0.95, 0.05, 0.05, 0.05])), moe.router_bias
    for _ in range(40):
        load = step()
    assert load.min() > 0 and load.max() < 60, load  # every expert gets tokens now
    moe.eval()
    before = moe.router_bias.clone()
    moe(x)
    moe.balance()
    assert torch.equal(moe.router_bias, before) and moe.load is None
    assert MixtureOfExperts(16, 4, 2, 8).router_bias is None
    # the exported script: one nudge after each step, in both training loops, only when a sigmoid router is there
    for body in (_TRAIN_BODY, _GEN_MAIN):
        assert _balanced(body, {"BALANCE"}).count("balance_experts(model)") == 1 and _balanced(body, set()) == body

    def lm(router):
        return _g(_LM + [("moe", "MoE", {"experts": 4, "top_k": 2, "expert_hidden": 16, "router": router}),
                         ("head", "LMHead", {"vocab": 50}), ("out", "Output", {"per_token": True})],
                  [["in", "emb"], ["emb", "moe"], ["moe", "head"], ["head", "out"]], train={"dataset": "text", "text": "abc " * 400})

    sig, soft = generate_pytorch(lm("sigmoid")), generate_pytorch(lm("softmax"))
    for src in (sig, soft):
        compile(src, "train.py", "exec")
        assert "bias_speed=0.001" in src
    assert "    balance_experts(model)  #" in sig and "    balance_experts(model)  #" not in soft
    print("[stage39] a sigmoid router balances its experts after every step, here and in the exported script")


def test_stage39_wiring_checks():
    """Stage 39 — a PredictClean before the Output of a network that learns by diffusion is told (training would fit
    a clean picture to the noise), with a fix that connects the predicted noise in its place and keeps its
    connection's transform; inputs that fit in their order but by their names belong in another are warned about
    (and a PredictClean with two inputs swapped is repaired from the predicted noise); an AdaLayerNorm on a picture
    C×H×W is flattened with Auto and refused with Direct (it used to build and then fail on the first run); a port
    is named in the screen's language."""
    from mlconstructor.i18n import language

    spec = _broken("task_predict_clean")
    d = mlc.diagnose(spec)
    assert d.ok and d.build.trainable is False and d.train_issue.code == "task_predict_clean" and d.train_issue.node_id == "clean"
    fix = d.train_issue.fixes[0]
    assert fix.label == "Remove “clean” and connect “h2” in its place", fix
    fixed = mlc.apply_fix(spec, fix.model_dump())
    after = mlc.diagnose(fixed)
    assert after.build.trainable and after.build.task == "diffusion" and after.train_issue is None, after.train_issue
    assert ["h2", "out"] in fixed.edges and [(s.source, s.target, s.transform) for s in fixed.edge_settings] == [("h2", "out", "to_image")]
    with language("ru"):
        ru = mlc.diagnose(spec).train_issue
    assert ru.fixes[0].label == "Убрать “clean” и подключить “h2” на его место" and "PredictClean" in ru.message, ru
    # the denoiser and the noisy picture swapped: it fits, but the names say otherwise; the fix takes the predicted noise
    swapped = _g(_DENOISER, _DENOISER_BODY + [["h2", "clean"], ["noisy", "clean"], ["timestep", "clean"], ["clean", "out"]],
                 train={"dataset": "mnist"}, settings=_FOLD_H2)
    d = mlc.diagnose(swapped)
    order = [w for w in d.warnings if w.code == "ports_order"]
    assert order and order[0].node_id == "clean" and order[0].fixes[0].ops[0]["sources"] == ["noisy", "h2", "timestep"], d.warnings
    assert d.train_issue.fixes[0].label == "Remove “clean” and connect “h2” in its place", d.train_issue.fixes
    # the timestep first: it does not build; reconnecting goes by the names, with the connection's own transform
    first = _g(_DENOISER, _DENOISER_BODY + [["timestep", "clean"], ["h2", "clean"], ["noisy", "clean"], ["clean", "out"]],
               train={"dataset": "mnist"}, settings=_FOLD_H2)
    p = mlc.diagnose(first).problems[0]
    assert p.code == "wrong_shape" and p.node_id == "clean" and p.fixes[0].ops[0]["sources"] == ["noisy", "h2", "timestep"], p
    # an AdaLayerNorm on a picture
    ada = [("img", "Input", {"shape": [4, 8, 8]}), ("c", "Input", {"shape": [16]}), ("n", "AdaLayerNorm", {}),
           ("out", "Output", {"any_shape": True})]
    ada_edges = [["img", "n"], ["c", "n"], ["n", "out"]]
    auto = _g(ada, ada_edges)
    d = mlc.diagnose(auto)
    assert d.ok and {s.id: s.out_shape for s in d.build.layers}["n"] == [256], d.build.layers
    r = mlc.run_once(auto)
    assert r.output_shape == [256] and r.finite, r
    direct = _g(ada, ada_edges, settings=[{"source": "img", "target": "n", "transform": "none"}])
    with language("ru"):
        p = mlc.diagnose(direct).problems[0]
    assert p.code == "pinned_transform" and p.node_id == "n" and tuple(p.edge) == ("img", "n"), p
    assert "AdaLayerNorm, вход «tokens»" in p.message and "input “" not in p.message, p.message
    assert any(o["op"] == "set_transform" and o["transform"] == "flatten" for f in p.fixes for o in f.ops), p.fixes
    print("[stage39] PredictClean before the Output, inputs in the wrong order and an AdaLayerNorm on a picture are told and fixed")


def test_patches_that_are_not_a_square_are_put_together():
    """27.12 (the author's network: a 32×96 sequence into a Patch embedding, then an Unpatchify that takes a square
    only, with no fix offered) — patches go back together as a rectangle; the problem offers several ways out, two of
    them a converter on a connection, and each one works; with a position table "auto" finds the square picture by
    itself; and a network that does not build still tells what each of its connections does."""
    from mlconstructor.i18n import language

    # cut 32×96 into 2×6 patches and put them back: the very same picture
    G = mlc.gen_modules
    img = torch.randn(2, 3, 32, 96)
    tokens = img.reshape(2, 3, 2, 16, 6, 16).permute(0, 2, 4, 3, 5, 1).reshape(2, 12, 16 * 16 * 3)
    assert torch.equal(G.Unpatchify(16, 3, rows=2)(tokens), img)
    assert "rows" not in G.Unpatchify(2, 4).config  # a square one is exported as before
    # the author's network: what happened is said, and every way out works
    spec = _broken("patches_rectangle")
    d = mlc.diagnose(spec)
    (p,) = d.problems
    assert "12 patches do not form a square: that takes 9 or 16" in p.message and "Rows of patches" in p.todo, p
    assert [f.label for f in p.fixes] == [
        "Put the patches together as 2×6, the way “pe” cut them",
        "Set the connection att → pe to “Fold into an image (C×H×W)” (3×32×32)",
        "Set the connection pe → un to “Learnable projection” (16×4)"], p.fixes
    shapes = []
    for f in p.fixes:
        after = mlc.diagnose(mlc.apply_fix(spec, f.model_dump()))
        assert after.ok and after.build is not None and after.edges == [], (f.label, after.problems)
        shapes.append({s.id: s.out_shape for s in after.build.layers}["un"])
    assert shapes == [[1, 4, 12], [1, 4, 4], [1, 8, 8]], shapes
    with language("ru"):
        (ru,) = mlc.diagnose(spec).problems
    assert ru.fixes[0].label == "Собрать патчи прямоугольником 2×6 — так их порезал “pe”", ru.fixes
    assert "их 12, а нужно 9 или 16" in ru.message, ru.message
    # no build, yet the connections tell what they do: here "auto" made the picture that gives 2×6 patches
    assert d.build is None
    told = {(e.source, e.target): e for e in d.edges}
    e = told[("att", "pe")]
    assert e.transform == "to_image" and e.auto and e.label == "→ 1×32×96" and e.in_shape == [32, 96] and e.out_shape == [1, 32, 96], e
    assert ("pe", "un") not in told and told[("in", "att")].label == "rows", told  # nothing is known past the problem
    # the same connections as the build tells them, weights included (a projection's are counted from its shapes)
    fixed = mlc.apply_fix(spec, p.fixes[2].model_dump())
    build = mlc.diagnose(fixed).build
    fixed.nodes.append(type(fixed.nodes[0])(id="loose", type="Linear", params={"out_features": 3}))  # breaks the build only
    broken = mlc.diagnose(fixed)
    assert broken.build is None and [x.model_dump() for x in broken.edges] == [x.model_dump() for x in build.edges], broken.edges
    assert next(x for x in broken.edges if x.source == "pe").num_params == 12 * 4 * 64 + 64
    # with a position table only a square grid will do, and "auto" goes on until it finds one
    table = _g(_PATCHED + [("pe", "PatchEmbed", {"patch_size": 16, "dim": 4}), *_UNPATCH], _PATCHED_EDGES)
    d = mlc.diagnose(table)
    e = next(x for x in d.build.edges if x.target == "pe")
    assert d.ok and e.auto and e.out_shape == [3, 32, 32], d
    assert mlc.run_once(table).finite
    # tokens of another size: the layer before sets it — and when they are no square either, one button settles both
    d = mlc.diagnose(_broken("patches_token_size"))
    assert [f.label for f in d.problems[0].fixes] == [
        "Make the tokens of “pe” 4 numbers long", "Set the connection pe → un to “Learnable projection” (4×4)",
        "Set “Image channels” to 8"], d.problems[0].fixes
    both = _g(_PATCHED + [("pe", "PatchEmbed", {"patch_size": 16, "dim": 32, "position": "none"}), *_UNPATCH], _PATCHED_EDGES)
    fixes = mlc.diagnose(both).problems[0].fixes
    assert [f.label for f in fixes] == [
        "Make the tokens of “pe” 4 numbers long, and put the patches together as 2×6",
        "Set the connection pe → un to “Learnable projection” (16×4)",
        "Set “Image channels” to 8, and put the patches together as 2×6"], fixes
    assert all(mlc.diagnose(mlc.apply_fix(both, f.model_dump())).ok for f in fixes)
    # a rectangle in the exported script: the same numbers
    code = mlc.generate_pytorch(mlc.apply_fix(spec, p.fixes[0].model_dump()))
    assert "Unpatchify(patch=2, channels=1, rows=2)" in code, code
    ns: dict = {"__name__": "exported"}
    exec(compile(code, "exported", "exec"), ns)
    assert torch.equal(ns["Unpatchify"](16, 3, rows=2)(tokens), img)
    print("[27.12] patches that are not a square: a rectangle, another picture above or a projection — each works; "
          "auto finds the square by itself; connections tell what they do without a build")


#: 27.12 — layers whose data has to be made for them (a volume, a timestep, three planes and points): no button makes it
_MADE_FOR = {"Conv3d", "TimestepEmbedding", "TriplaneSample", "TriplaneUpsample"}


def test_no_layer_leaves_you_without_a_button():
    """27.12 — a head count that does not divide, a 28×28 picture into a VAE encoder, a picture or a strip of patches into
    an Unpatchify: each says what is wrong *and* offers ways out that work. And over the whole palette: a layer with its
    default settings, after a vector, a sequence or a picture, either works or comes with at least one button."""
    def labels(name):
        spec = _broken(name)
        fixes = mlc.diagnose(spec).problems[0].fixes
        for f in fixes:
            after = mlc.apply_fix(spec, f.model_dump())
            assert mlc.diagnose(after).ok and mlc.run_once(after).finite, (name, f.label)
        return [f.label for f in fixes]

    assert labels("heads_block") == ["Set “Heads” to 7 (28 ÷ 7 = 4 numbers per head)", "Set “Heads” to 14 (28 ÷ 14 = 2 numbers per head)"]
    assert labels("heads_rope") == ["Set the head size to 8"]  # 3 and 5 divide 30, but not by the 2 key/value heads
    assert labels("vae_picture") == ["Set the connection in → enc to “Learnable projection” (1×32×32)"]
    assert labels("odd_code") == ["Set the connection fc → vae to “Learnable projection” (16)"]
    assert labels("patches_strip") == ["Put the patches together as 3×4", "Set the connection in → un to “Learnable projection” (16×16)"]
    assert labels("patches_picture") == ["Insert a PatchEmbed between “in” and “un”: it cuts the picture into 2×2 patches",
                                         "Set the connection in → un to “Reshape (same values)” (576×16)"]
    # a picture cut and put back: the very same size, whatever its sides
    spec = _broken("patches_picture")
    after = mlc.apply_fix(spec, mlc.diagnose(spec).problems[0].fixes[0].model_dump())
    assert {s.id: s.out_shape for s in mlc.diagnose(after).build.layers}["un"] == [4, 32, 96]
    # the same numbers fill the layer's shape: a reshape, with no weights, before the projection
    line = _g([("in", "Input", {"shape": [64]}), ("un", "Unpatchify", {}), ("out", "Output", {"any_shape": True})], [["in", "un"], ["un", "out"]])
    assert [f.label for f in mlc.diagnose(line).problems[0].fixes][0] == "Set the connection in → un to “Reshape (same values)” (4×16)"
    told = {}
    count = 0
    for name in mlc.LAYER_REGISTRY:
        if name in ("Input", "Output"):
            continue
        for shape in ([7], [64], [784], [8, 16], [10, 30], [12, 4], [28, 28], [32, 96], [64, 1, 1], [1, 28, 28], [3, 20, 20], [3, 32, 32], [3, 32, 96]):
            d = mlc.diagnose(_g([("in", "Input", {"shape": shape}), ("l", name, {}), ("out", "Output", {"any_shape": True})], [["in", "l"], ["l", "out"]]))
            count += 1
            if any(not p.fixes for p in d.problems):
                told.setdefault(name, []).append(shape)
    assert set(told) <= _MADE_FOR, {k: v for k, v in told.items() if k not in _MADE_FOR}
    print(f"[27.12] {count} pairs of data and layer: a problem always comes with a button (but for {', '.join(sorted(told))})")


def test_lbfgs_cannot_train_a_generative_network():
    """Stage 31 (addition) — L-BFGS needs the same loss at every evaluation, and a generative network draws new
    noise at each: training refuses it with a code (over HTTP too), the editor tells it before training with a
    one-click fix (AdamW), and the fixed graph has nothing left to tell."""
    vae = GraphSpec.model_validate({**_AUTOENCODER, "train": {**_AUTOENCODER["train"], "optimizer": "lbfgs", "lr": 1.0}})
    for call in (lambda: mlc.check_trainable(vae),
                 lambda: mlc.train_model(mlc.build_model(vae, seed=0)[0], (8,), vae.train)):
        try:
            call()
            raise AssertionError("trained")
        except GraphError as exc:
            assert exc.code == "optimizer_full_loss", exc.code
    d = mlc.diagnose(vae)
    assert d.train_issue is not None and d.train_issue.code == "optimizer_full_loss", d.train_issue
    assert [f.label for f in d.train_issue.fixes] == ["Train with AdamW"], d.train_issue.fixes
    fixed = mlc.apply_fix(vae, d.train_issue.fixes[0].model_dump())
    assert fixed.train.optimizer == "adamw" and mlc.diagnose(fixed).train_issue is None
    st, res = _post("/train", vae.model_dump())
    assert st == 422 and res["error"]["code"] == "optimizer_full_loss", res
    st, res = _post("/train", fixed.model_dump())
    assert st == 200, res
    print("[stage31+] L-BFGS refused for a generative network: at training, over HTTP, and told before with AdamW as the fix")


# --------------------------------------------------------------------------- #
# Stage 32 — your own gradients and layers with weights; a chain saved as one block
# --------------------------------------------------------------------------- #
def _narrow_step_net(grad: str = "", first: int = 2) -> dict:
    return {"nodes": [{"id": "in", "type": "Input", "params": {"shape": [8]}},
                      {"id": "fc1", "type": "Linear", "params": {"out_features": first}},
                      {"id": "act", "type": "Formula", "params": {"name": "Spike", "formula": "step(x)", "coeffs": [], "grad": grad}},
                      {"id": "fc2", "type": "Linear", "params": {"out_features": 4}},
                      {"id": "out", "type": "Output", "params": {}}],
            "edges": [["in", "fc1"], ["fc1", "act"], ["act", "fc2"], ["fc2", "out"]],
            "train": {"dataset": "blobs", "epochs": 8, "lr": 0.01, "samples": 512, "num_classes": 4, "seed": 0}}


def _weighted_net(formula: str, weights: list, out: int = 0, name: str = "Mine") -> dict:
    return {"nodes": [{"id": "in", "type": "Input", "params": {"shape": [8]}},
                      {"id": "fc1", "type": "Linear", "params": {"out_features": 12}},
                      {"id": "mine", "type": "Formula", "params": {"name": name, "formula": formula, "coeffs": [], "weights": weights, "out": out}},
                      {"id": "fc2", "type": "Linear", "params": {"out_features": 4}},
                      {"id": "out", "type": "Output", "params": {}}],
            "edges": [["in", "fc1"], ["fc1", "mine"], ["mine", "fc2"], ["fc2", "out"]],
            "train": {"dataset": "blobs", "epochs": 6, "lr": 0.01, "samples": 512, "num_classes": 4, "seed": 0}}


def _same_as_exported(spec: GraphSpec, model) -> tuple:
    """The exported model.py's Model with the app's weights loaded: (exported, its namespace)."""
    ns = _exec_exported(mlc.generate_pytorch(spec, include_training=True))
    exported = ns["Model"]()
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "w.pt")
        with open(path, "wb") as f:
            f.write(W.weights_bytes(model, data=None))
        ns["load_weights"](exported, path)
    model.eval()
    exported.eval()
    return exported, ns


def test_a_slope_of_its_own_trains_what_the_true_one_cannot():
    """Stage 32 — a step's true slope is zero: the layer before it gets no gradient. With a slope of its own (a
    surrogate gradient) the forward pass still gives the step and training gets s(x): a network that barely learns
    learns; the export carries the same slope (its backward gives s(x) too)."""
    tree = FML.parse("step(x)")[0]
    g = FML.parse_grad(_FAST_SIGMOID, [], tree)
    xs = [-1.0, -0.1, 0.0, 0.2, 2.0]
    x = torch.tensor(xs, requires_grad=True)
    y = FML.evaluate(tree, x, {}, g)
    y.sum().backward()
    assert y.tolist() == [0.0, 0.0, 0.0, 1.0, 1.0]
    assert all(abs(a - 1 / (1 + abs(4 * v)) ** 2) < 1e-6 for a, v in zip(x.grad.tolist(), xs)), x.grad
    res = {}
    for grad in ("", _FAST_SIGMOID):
        spec = GraphSpec.model_validate(_narrow_step_net(grad))
        model, _build = mlc.build_model(spec, seed=0)
        res[grad] = mlc.train_model(model, (8,), spec.train)
    off, on = res[""].final_val_accuracy, res[_FAST_SIGMOID].final_val_accuracy
    assert off < 0.7 and on > 0.85, (off, on)
    spec = GraphSpec.model_validate(_narrow_step_net(_FAST_SIGMOID))
    model, _build = mlc.build_model(spec, seed=0)
    code = mlc.generate_pytorch(spec, include_training=True)
    assert "_xd = x.detach()" in code and "torch.nan_to_num" in code and "its slope in training" in code
    exported, _ns = _same_as_exported(spec, model)
    inp = torch.randn(6, 8)
    a, b = inp.clone().requires_grad_(), inp.clone().requires_grad_()
    out_a, out_b = model(a), exported(b)
    assert torch.allclose(out_a, out_b, atol=1e-6)
    out_a.sum().backward()
    out_b.sum().backward()
    assert torch.allclose(a.grad, b.grad, atol=1e-6) and float(a.grad.abs().sum()) > 0  # the same slope flows back
    print(f"[stage32] a step with a slope of its own: {off:.0%} -> {on:.0%} on new data; the export's backward is the same")


def test_a_layer_with_weights_trains_and_exports():
    """Stage 32 — a formula over the features and weights of its own: a linear layer of your making (out 16), a gate,
    a polynomial layer and your own normalization (the very LayerNorm) — shapes inferred, trained, exported to the
    very same outputs, one class each."""
    cases = {"linear": ("relu(W @ x + b)", _LINEAR_W, 16, 16), "gate": ("x * sigmoid(W @ x + b)", _GATE_W, 0, 12),
             "poly": ("W1 @ x + W2 @ x^2 + b", _POLY_W, 6, 6), "norm": (_NORM_F, _NORM_W, 0, 12)}
    for key, (formula, weights, out, size) in cases.items():
        spec = GraphSpec.model_validate(_weighted_net(formula, weights, out, name=key.title()))
        model, build = mlc.build_model(spec, seed=0)
        assert [s.out_shape for s in build.layers if s.id == "mine"][0] == [size], key
        fm = [m for m in model.modules() if isinstance(m, FormulaModule)][0]
        assert not fm.elementwise and set(fm.w) == {w["name"] for w in weights}, key
        before = {k: v.detach().clone() for k, v in fm.w.items()}
        res = mlc.train_model(model, (8,), spec.train)
        assert res.final_accuracy > 0.8, (key, res.final_accuracy)
        assert any(not torch.equal(before[k], fm.w[k].detach()) for k in before), key  # the weights learned
        exported, ns = _same_as_exported(spec, model)
        assert any(k.startswith(key.title() + "_") for k in ns), key  # a class of its own
        inp = torch.randn(5, 8)
        assert torch.allclose(model(inp), exported(inp), atol=1e-5), key
    tree = FML.parse(_NORM_F, [], FML.read_weights(_NORM_W))[0]
    x = torch.randn(3, 10)
    mine = FML.evaluate(tree, x, {"g": torch.ones(10), "b": torch.zeros(10)})
    assert torch.allclose(mine, torch.nn.functional.layer_norm(x, (10,)), atol=1e-5)  # your normalization is LayerNorm's
    print("[stage32] layers with weights — a linear one, a gate, a polynomial and a LayerNorm of your own — train and export")


def test_weights_shapes_and_slopes_are_told():
    """Stage 32 — a weight that is not right, sizes that do not fit, a slope of its own on a formula that mixes the
    numbers, a mistake in the slope: each told at its node, with its code, its part and a fix that opens the formula
    editor; too many numbers is refused; a layer with weights is checked on random inputs."""
    def problems(formula="W @ x", weights=_LINEAR_W, out=0, **extra):
        spec = GraphSpec.model_validate(_weighted_net(formula, weights, out))
        spec.nodes[2].params.update(extra)
        d = mlc.diagnose(spec)
        errs = [(p.code, p.node_id, p.param) for p in d.problems]
        assert all([f.label for f in p.fixes] == ["Open the formula editor"] for p in d.problems), d.problems
        return errs, [w.code for w in d.warnings if w.node_id == "mine"]

    assert problems(weights=[{"name": "W", "shape": [16, 9]}])[0] == [("formula_shape", "mine", "formula")]
    assert problems(weights=[{"name": "W", "shape": [3, "inn"]}])[0] == [("formula_weight", "mine", "weights")]
    assert problems(formula="relu(W @ x + b)", grad="1")[0] == [("formula_grad_weights", "mine", "grad")]
    assert problems(formula="step(x)", weights=[], grad="2x")[0] == [("formula_syntax", "mine", "grad")]
    assert problems(weights=_LINEAR_W + [{"name": "V", "shape": [4096, 4096]}], out=16)[0] == [("formula_size", "mine", "weights")]
    assert problems(formula="x + q", weights=[])[0] == [("formula_name", "mine", "formula")]
    errs, warns = problems(formula="log(W @ x - 100)", weights=[{"name": "W", "shape": ["out", "in"]}], out=4)
    assert not errs and "formula_nan" in warns, (errs, warns)
    errs, warns = problems(formula="exp(20 * (W @ x))", weights=[{"name": "W", "shape": ["out", "in"]}], out=4)
    assert not errs and "formula_explodes" in warns, (errs, warns)
    errs, warns = problems(formula="step(x)", weights=[], grad=_FAST_SIGMOID)
    assert not errs and "formula_dead" not in warns, warns  # its own slope is not dead
    assert "formula_dead" in problems(formula="step(x)", weights=[])[1]
    print("[stage32] weights, sizes and slopes of their own told at their node, with the part and a fix")


def test_formula_http_stage32():
    """Stage 32 — POST /formula/check with a slope of its own (the slope training uses and the true one), with weights
    (no plot, the output's size) and with a mistake in the slope (its part); a project keeps layers of yours with a
    slope, with weights, and a saved block."""
    st, r = _post("/formula/check", {"formula": "step(x)", "grad": _FAST_SIGMOID, "points": 5})
    assert st == 200 and r["ok"] and r["auto_dy"] == [0.0] * 5 and r["dy"][2] == 1.0 and r["elementwise"], r
    st, r = _post("/formula/check", {"formula": "step(x)", "grad": "1 / (1 + abs(k * x))^2", "coeffs": [{"name": "k", "value": 4}]})
    assert st == 200 and r["used"] == ["k"] and r["unused"] == [], r  # its slope's coefficient is used
    st, r = _post("/formula/check", {"formula": "relu(W @ x + b)", "weights": _LINEAR_W, "in_dim": 10, "out": 16})
    assert st == 200 and r["ok"] and not r["elementwise"] and r["out_dim"] == 16 and r["x"] == [] and r["used"] == ["W", "b"], r
    st, r = _post("/formula/check", {"formula": "step(x)", "grad": "2x"})
    assert st == 200 and not r["ok"] and r["error"]["field"] == "grad" and r["error"]["code"] == "formula_syntax", r
    st, r = _post("/formula/check", {"formula": "W @ x", "weights": [{"name": "W", "shape": [3, 3]}], "in_dim": 5})
    assert st == 200 and not r["ok"] and r["error"]["code"] == "formula_shape" and r["error"]["field"] == "formula", r
    mine = [{"key": "spike", "name": "Spike", "formula": "step(x)", "coeffs": [], "grad": _FAST_SIGMOID},
            {"key": "my-linear", "name": "My linear", "formula": "relu(W @ x + b)", "coeffs": [], "weights": _LINEAR_W, "out": 16},
            {"key": "mlp", "name": "MLP block", "kind": "block",
             "layers": [{"type": "Linear", "params": {"out_features": 16}}, {"type": "ReLU", "params": {}}]}]
    project = _project_from(_formula_net(), name="Слои с нуля")
    project["layers"] = mine
    st, norm = _post("/projects/normalize", project)
    assert st == 200, norm
    kept = {lay["key"]: lay for lay in norm["project"]["layers"]}
    assert kept["spike"]["grad"] == _FAST_SIGMOID and kept["my-linear"]["weights"][0]["shape"] == ["out", "in"], kept
    assert kept["mlp"]["kind"] == "block" and kept["mlp"]["layers"][1]["type"] == "ReLU" and kept["spike"]["kind"] == "formula", kept
    print("[stage32] /formula/check with a slope of its own and with weights; a project keeps slopes, weights and blocks")


def test_a_saved_block_comes_back_as_one_layer():
    """Stage 32 — a chain saved from the graph is a block: one Repeat node with its name and the chain inside — it
    builds with the chain's parameters, trains and exports as one."""
    chain = [{"type": "Linear", "params": {"out_features": 16}}, {"type": "ReLU", "params": {}},
             {"type": "Linear", "params": {"out_features": 16}}]
    g = {"nodes": [{"id": "in", "type": "Input", "params": {"shape": [8]}},
                   {"id": "blk", "type": "Repeat", "params": {"repeat": 1, "name": "My MLP", "layers": chain}},
                   {"id": "head", "type": "Linear", "params": {"out_features": 4}}, {"id": "out", "type": "Output", "params": {}}],
         "edges": [["in", "blk"], ["blk", "head"], ["head", "out"]],
         "train": {"dataset": "blobs", "epochs": 4, "lr": 0.01, "samples": 512, "num_classes": 4, "seed": 0}}
    flat = {"nodes": [g["nodes"][0]] + [{"id": f"l{i}", "type": c["type"], "params": c["params"]} for i, c in enumerate(chain)]
            + g["nodes"][2:], "edges": [["in", "l0"], ["l0", "l1"], ["l1", "l2"], ["l2", "head"], ["head", "out"]], "train": g["train"]}
    sb, sf = GraphSpec.model_validate(g), GraphSpec.model_validate(flat)
    mb, bb = mlc.build_model(sb, seed=0)
    _mf, bf = mlc.build_model(sf, seed=0)
    assert bb.total_params == bf.total_params and [s.out_shape for s in bb.layers if s.id == "blk"][0] == [16]
    res = mlc.train_model(mb, (8,), sb.train)
    assert res.final_accuracy > 0.8, res.final_accuracy
    exported, _ns = _same_as_exported(sb, mb)
    assert sum(p.numel() for p in exported.parameters()) == bb.total_params
    inp = torch.randn(4, 8)
    assert torch.allclose(mb(inp), exported(inp), atol=1e-6)
    info = {lay.type: lay for lay in mlc.catalog()}["Repeat"]
    assert [p.name for p in info.params] == ["repeat", "name"]
    broken = json.loads(json.dumps(g))
    broken["nodes"][1]["params"]["repeat"] = 0
    resets = [f for p in mlc.diagnose(GraphSpec.model_validate(broken)).problems for f in p.fixes if f.label.startswith("Reset")]
    assert resets and all(o.get("name") != "name" for f in resets for o in f.model_dump()["ops"]), resets  # its name stays
    print(f"[stage32] a saved chain is one block: {bb.total_params} parameters as the chain, {res.final_accuracy:.0%}, exported")


# --------------------------------------------------------------------------- #
# Stage 33 — growing networks: GNG, SOINN, ESOINN and a genetic algorithm
# --------------------------------------------------------------------------- #
import subprocess  # noqa: E402

from mlconstructor import growing as GR  # noqa: E402
from mlconstructor import growing_core as GC  # noqa: E402
from mlconstructor.schema import GrowRequest  # noqa: E402


def _grow(body: dict, lang: str = "en") -> dict:
    st, r = _asgi("POST", "/grow", json.dumps(body).encode(), extra_headers=[(b"accept-language", lang.encode())])
    assert st == 200, (st, r)
    return r


def test_growing_catalog():
    """Stage 33 — every algorithm with all its growth rules (each saying what it does, its range and its starting
    value, and the counted rule it moves), the limits, the shapes and the presets — every preset valid; in Russian
    too, the algorithms' own names kept."""
    st, cat = _asgi("GET", "/growing")
    assert st == 200 and [a["id"] for a in cat["algorithms"]] == ["gng", "soinn", "esoinn", "ga"], cat
    limits = {d["key"]: d for d in cat["limits"]}
    assert list(limits) == list(GC.LIMITS)
    for a in cat["algorithms"]:
        assert [p["key"] for p in a["params"]] == list(GC.DEFAULTS[a["id"]]), a["id"]  # every rule of the core, no more
        for p in a["params"]:
            assert p["lo"] <= p["value"] <= p["hi"] and p["label"] and len(p["help"]) > 30, p
            assert p["rule"] is None or p["rule"] in a["rules"], p
            assert all(code in GR.RULES for code in a["rules"])
        for key, value in a["limits"].items():
            assert limits[key]["lo"] <= value <= limits[key]["hi"], (a["id"], key, value)
    assert {sh["id"] for sh in cat["shapes"]} == set(GC.SHAPES) and len(cat["presets"]) >= 6
    for pr in cat["presets"]:
        GR.prepare(GrowRequest.model_validate({k: pr[k] for k in ("algorithm", "params", "limits", "shape", "labels") if k in pr}))
    assert {p["id"]: p.get("labels", True) for p in cat["presets"]}["ga-clusters"] is False  # evolution's curve: the cover
    st, ru = _asgi("GET", "/growing", extra_headers=[(b"accept-language", b"ru")])
    gng = ru["algorithms"][0]
    assert _CYR.search(gng["name"]) and _CYR.search(gng["summary"]) and _CYR.search(gng["params"][0]["help"]), gng
    assert ru["algorithms"][1]["name"] == "SOINN" and _CYR.search(ru["limits"][0]["help"]) and _CYR.search(ru["presets"][0]["name"])
    print(f"[stage33] the catalogue: 4 algorithms, {sum(len(a['params']) for a in cat['algorithms'])} growth rules, "
          f"{len(cat['limits'])} limits, {len(cat['presets'])} presets, in Russian too")


def test_gng_covers_a_ring():
    """Stage 33 — GNG grown on a ring covers it: its nodes lie on the ring and none in its hole, no point of the circle is
    far from a node, the network is one piece; the node limit it reached is told with when and how often; its
    snapshots replay the growth from two nodes, the error falling."""
    r = _grow({"algorithm": "gng", "shape": {"kind": "ring", "points": 1500, "seed": 0},
               "limits": {"steps": 20000, "max_nodes": 60}})
    W = _np.array(r["network"]["nodes"])
    rad = _np.linalg.norm(W, axis=1)
    a = _np.linspace(0, 2 * _np.pi, 360, endpoint=False)
    gap = float(GC.nearest(W, _np.c_[_np.cos(a), _np.sin(a)])[1].max())
    assert len(W) == 60 and 0.88 < rad.min() and rad.max() < 1.12 and gap < 0.15, (len(W), rad.min(), rad.max(), gap)
    assert r["summary"]["clusters"] == 1 and r["summary"]["qe"] < 0.08 and r["network"]["node_labels"] is None, r["summary"]
    lim = {x["code"]: x for x in r["limits"]}
    assert lim["max_nodes"]["count"] > 0 and lim["max_nodes"]["first"] == 5900, r["limits"]
    assert lim["max_nodes"]["text"] == f"The node limit (60) was reached at step 5,900; insertions skipped: {lim['max_nodes']['count']:,}"
    rules = {x["code"]: x for x in r["rules"]}
    assert rules["insert"]["value"] == 58 and rules["edge_died"]["value"] > 0 and rules["insert"]["params"] == ["lam", "alpha"]
    assert 0 < rules["moved_n"]["value"] < rules["moved_b"]["value"] < 0.1, rules
    hist = r["history"]
    steps = [h["step"] for h in hist]
    assert len(hist) >= 50 and hist[0]["n"] == 2 and hist[-1]["n"] == 60 and steps == sorted(set(steps)), steps[:5]
    assert r["curve"][-1]["qe"] < r["curve"][1]["qe"] / 3 and r["stopped"] == "steps"
    assert r["stopped_text"] == "All 20,000 steps done" and not r["meta"]["projected"] and r["meta"]["classes"] is None
    ru = _grow({"algorithm": "gng", "shape": {"kind": "ring", "points": 1500, "seed": 0},
                "limits": {"steps": 20000, "max_nodes": 60}}, lang="ru")
    text = {x["code"]: x["text"] for x in ru["limits"]}["max_nodes"]
    assert text.startswith("Лимит узлов (60) достигнут на шаге 5\u00a0900; пропущено вставок: "), text
    assert ru["stopped_text"] == "Пройдены все шаги: 20\u00a0000" and _CYR.search(ru["rules"][0]["text"])
    print(f"[stage33] GNG covers a ring: {len(W)} nodes at radius {rad.min():.2f}..{rad.max():.2f}, the circle within "
          f"{gap:.3f} of a node, one piece; the node limit told from step 5,900")


def test_soinn_finds_the_clusters_through_noise():
    """Stage 33 — SOINN on four clusters under 10 % uniform noise finds exactly four clusters, every seed, its nodes'
    labels right on the held-out points, the noise nodes removed and counted; ESOINN keeps four big clusters
    (each over a tenth of the points), none of them mixing two."""
    for seed in range(4):
        r = _grow({"algorithm": "soinn", "seed": seed, "limits": {"steps": 10000, "max_nodes": 300},
                   "shape": {"kind": "blobs", "points": 1000, "noise": 0.1, "clusters": 4, "seed": seed}})
        rules = {x["code"]: x["value"] for x in r["rules"]}
        assert r["summary"]["clusters"] == 4 and r["summary"]["accuracy"] == 1.0, (seed, r["summary"])
        assert rules["noise_removed"] > 0 and rules["insert_new"] > 0, rules
    sizes = []
    for seed in range(4):
        X, y = GC.make_shape("blobs", 1000, noise=0.1, clusters=4, seed=seed)
        r = _grow({"algorithm": "esoinn", "seed": seed, "limits": {"steps": 10000, "max_nodes": 300},
                   "shape": {"kind": "blobs", "points": 1000, "noise": 0.1, "clusters": 4, "seed": seed}})
        W, comp = _np.array(r["network"]["nodes"]), _np.array(r["network"]["components"])
        win, yy = comp[GC.nearest(W, X[y >= 0])[0]], y[y >= 0]
        big = [c for c in range(int(comp.max()) + 1) if (win == c).mean() >= 0.1]
        assert len(big) == 4, (seed, r["summary"], [(win == c).mean() for c in range(int(comp.max()) + 1)])
        for c in big:
            labs = _np.bincount(yy[win == c])
            assert labs.max() / labs.sum() > 0.97, (seed, c, labs)
        sizes.append(r["summary"]["clusters"])
    print(f"[stage33] SOINN finds 4 clusters through 10 % noise on 4 seeds of 4; ESOINN keeps 4 big clean ones ({sizes} in all)")


def test_evolution_improves_its_fitness():
    """Stage 33 — the genetic algorithm: the best fitness never falls (the elite) and ends well above where it began,
    the population's diversity is measured every generation and narrows as it converges, crossover and mutations
    are counted; with labels its nodes become a classifier that gets the held-out points right."""
    r = _grow({"algorithm": "ga", "labels": False, "shape": {"kind": "blobs", "points": 800, "clusters": 4, "seed": 0},
               "limits": {"steps": 60, "max_nodes": 40}})
    gens = r["generations"]
    best = [g["best"] for g in gens]
    assert len(gens) == 61 and all(b >= a - 1e-9 for a, b in zip(best, best[1:])) and best[-1] > best[0] + 0.01, best
    assert gens[-1]["diversity"] < gens[0]["diversity"] and all(g["diversity"] >= 0 for g in gens)
    rules = {x["code"]: x["value"] for x in r["rules"]}
    assert rules["crossover"] > 0 and rules["mut_move"] > 0 and rules["improved"] > 0 and rules["elite"] == 120, rules
    assert r["summary"]["qe"] < 0.15 and r["curve"][-1]["best"] == best[-1] and r["stopped_text"] == "All 60 generations done"
    lab = _grow({"algorithm": "ga", "shape": {"kind": "blobs", "points": 800, "clusters": 4, "seed": 0},
                 "limits": {"steps": 40, "max_nodes": 40}})
    assert lab["summary"]["accuracy"] >= 0.95 and set(lab["network"]["node_labels"]) <= {0, 1, 2, 3}, lab["summary"]
    print(f"[stage33] evolution: the best fitness {best[0]:.3f} -> {best[-1]:.3f}, never falling; diversity "
          f"{gens[0]['diversity']:.2f} -> {gens[-1]['diversity']:.2f}; labelled: {lab['summary']['accuracy']:.0%} held out")


def test_growth_limits_are_told():
    """Stage 33 — every limit, when reached, is told (when first and how often) and the stop rules say why the growth
    stopped; settings out of range, or unknown, are refused in words, in Russian too."""
    sq = {"algorithm": "gng", "shape": {"kind": "square", "points": 800, "seed": 1}}
    told = {}
    r = _grow({**sq, "limits": {"steps": 3000, "max_nodes": 10}})
    told["max_nodes"] = {x["code"]: x for x in r["limits"]}["max_nodes"]
    assert r["summary"]["nodes"] == 10 and told["max_nodes"]["first"] == 900, r["limits"]
    r = _grow({**sq, "limits": {"steps": 3000, "max_edges": 5}})
    told["max_edges"] = {x["code"]: x for x in r["limits"]}["max_edges"]
    assert r["summary"]["edges"] <= 5 and told["max_edges"]["count"] > 0
    r = _grow({**sq, "limits": {"steps": 6000, "min_dist": 0.5}})
    told["min_dist"] = {x["code"]: x for x in r["limits"]}["min_dist"]
    W = _np.array(r["network"]["nodes"])
    gaps = _np.linalg.norm(W[:, None] - W[None], axis=2) + _np.eye(len(W)) * 9
    assert told["min_dist"]["count"] > 0 and len(W) < 40, (len(W), gaps.min())
    r = _grow({"algorithm": "soinn", "shape": {"kind": "blobs", "points": 600, "seed": 0}, "limits": {"steps": 3000, "budget": 2}})
    told["budget"] = {x["code"]: x for x in r["limits"]}["budget"]
    assert told["budget"]["count"] > 0 and "per period" in told["budget"]["text"]
    r = _grow({**sq, "limits": {"steps": 50000, "target_error": 0.2}})
    assert r["stopped"] == "target_error" and r["steps"] < 50000 and r["summary"]["qe"] <= 0.2 and "target error (0.2)" in r["stopped_text"]
    r = _grow({**sq, "limits": {"steps": 50000, "max_nodes": 10, "patience": 1000}})
    assert r["stopped"] == "patience" and r["steps"] == 1800, (r["steps"], r["stopped_text"])  # 10 nodes by step 800
    r = _grow({**sq, "limits": {"steps": 500000, "seconds": 0.5}})
    assert r["stopped"] == "seconds" and r["steps"] < 500000 and "0.5 s" in r["stopped_text"], r["stopped_text"]
    wide = _np.random.default_rng(0).normal(size=(400, 512))
    raw = GC.grow(wide, "gng", limits={"steps": 3000, "memory_mb": 0.05})
    assert raw["limits"]["memory"]["count"] > 0 and len(raw["nodes"]) == 12, (len(raw["nodes"]), raw["limits"])
    for body, words in (({"params": {"eps_b": 2}}, "Winner's step must be from 0 to 1, not 2"),
                        ({"params": {"bogus": 1}}, "Growing neural gas (GNG) has no growth rule 'bogus'"),
                        ({"limits": {"steps": 0}}, "Steps must be from 1 to 500,000, not 0"),
                        ({"source": "project"}, "growing on the project's data needs the project's graph")):
        st, err = _post("/grow", {**sq, **body})
        assert st == 422 and err["detail"] == words, (st, err)
    st, err = _asgi("POST", "/grow", json.dumps({**sq, "params": {"eps_b": 2}}).encode(), extra_headers=[(b"accept-language", b"ru")])
    assert st == 422 and err["detail"] == "Шаг победителя: нужно от 0 до 1, а не 2", err
    print(f"[stage33] every limit told: {sorted(told)} + memory, target error, no growth and time stop the growth; mistakes in words")


def test_growth_replays_streams_and_exports():
    """Stage 33 — the same seed grows the same network; the live stream sends the data's picture, each snapshot as it is
    made and the result — the same as one call; the export (NumPy only) runs on its own and grows the very same
    network again."""
    body = {"algorithm": "soinn", "shape": {"kind": "moons", "points": 600, "seed": 2}, "limits": {"steps": 4000},
            "seed": 2, "snapshots": 20}
    a, b = _grow(body), _grow(body)
    assert a["network"] == b["network"] and a["history"] == b["history"]
    st, text = _post_raw_stream("/grow/stream", body)
    events = [json.loads(line) for line in text.splitlines() if line.strip()]
    assert st == 200 and events[0]["type"] == "start" and events[-1]["type"] == "done", [e["type"] for e in events][:4]
    snaps = []
    for e in events:
        if e["type"] == "snap":
            if snaps and snaps[-1]["step"] == e["snap"]["step"]:
                snaps[-1] = e["snap"]  # the same step again: the newer state (after the final clean-up)
            else:
                snaps.append(e["snap"])
    assert snaps == a["history"] and events[-1]["result"]["network"] == a["network"] and "history" not in events[-1]["result"]
    meta = events[0]["meta"]
    assert len(meta["points"]) == 480 and meta["classes"] == ["upper moon", "lower moon"] and meta["held_out"] == 120, meta["classes"]
    st, ex = _post("/grow/export", body)
    assert st == 200 and ex["filename"] == "growing_soinn_moons.py" and "torch" not in ex["code"], ex.get("filename")
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, ex["filename"])
        with open(path, "w", encoding="utf-8") as f:
            f.write(ex["code"])
        out = subprocess.run([sys.executable, "-I", path], capture_output=True, text=True, timeout=300)
    assert out.returncode == 0 and "the same network as in the app: True" in out.stdout, (out.stdout, out.stderr[-2000:])
    print(f"[stage33] the same seed, the same network; the stream = one call ({len(snaps)} snapshots); "
          f"the export grows it again: {out.stdout.strip()}")


def test_growing_on_project_data():
    """Stage 33 — a growing network learns from the very rows the project trains on: its training part grows it, the
    validation part scores the nodes' majority labels; wide rows are standardized and drawn in their main plane; the
    project file keeps the network."""
    g = {"nodes": [{"id": "in", "type": "Input", "params": {"shape": [8]}}, {"id": "fc", "type": "Linear", "params": {"out_features": 4}},
                   {"id": "out", "type": "Output", "params": {}}],
         "edges": [["in", "fc"], ["fc", "out"]], "train": {"dataset": "blobs", "samples": 800, "num_classes": 4, "seed": 0}}
    r = _grow({"algorithm": "gng", "source": "project", "project": g, "limits": {"steps": 6000, "max_nodes": 40}})
    meta = r["meta"]
    assert meta["dim"] == 8 and meta["projected"] and meta["standardized"] and meta["classes"] == ["0", "1", "2", "3"], meta["classes"]
    assert meta["held_out"] > 0 and meta["rows"] + meta["held_out"] <= 800 and len(r["network"]["nodes"][0]) == 8
    assert r["summary"]["accuracy"] > 0.9 and len(r["network"]["standardize"]["mean"]) == 8, r["summary"]
    with language("ru"):
        assert GR._num(3.92e-05) == "0,0000392" and GR._num(20000) == "20\u00a0000" and GR._num(0.0151) == "0,0151"
    pictures = {**g, "nodes": [{"id": "in", "type": "Input", "params": {"shape": [1, 28, 28]}}, {"id": "fl", "type": "Flatten", "params": {}},
                               {"id": "fc", "type": "Linear", "params": {"out_features": 10}}, {"id": "out", "type": "Output", "params": {}}],
                "edges": [["in", "fl"], ["fl", "fc"], ["fc", "out"]], "train": {"dataset": "mnist", "samples": 300, "seed": 0}}
    prep = GR.prepare(GrowRequest.model_validate({"source": "project", "project": pictures}))
    assert prep.standardize is None and prep.X.shape[1] == 784 and float(prep.X.max()) <= 1.0  # pictures are left as they are
    assert GR.prepare(GrowRequest.model_validate({"source": "project", "project": pictures, "standardize": True})).standardize is not None
    project = _project_from(g, name="Растущая сеть")
    project["growing"] = {"request": {"algorithm": "gng", "source": "project"}, "network": r["network"], "summary": r["summary"]}
    st, norm = _post("/projects/normalize", project)
    assert st == 200 and norm["project"]["growing"]["summary"] == r["summary"], st
    print(f"[stage33] grown on the project's rows (8 numbers, standardized): {r['summary']['nodes']} nodes, "
          f"{r['summary']['accuracy']:.0%} of the validation rows right; kept in the project")


# --------------------------------------------------------------------------- #
# Stage 34 — growing networks in the graph: inputs and outputs, wired to layers
# --------------------------------------------------------------------------- #
from mlconstructor.layers.growing import GRADIENT_OUTPUTS, GrowingModule, GrowingNode, growth_phase  # noqa: E402


def _grow_graph(output="soft", schedule="joint", grow_epochs=1, algorithm="gng", K=32, epochs=6, before=True):
    nodes, edges, last = [("in", "Input", {"shape": [8]})], [], "in"
    if before:
        nodes += [("enc", "Linear", {"out_features": 16}), ("act", "ReLU", {})]
        edges += [["in", "enc"], ["enc", "act"]]
        last = "act"
    nodes += [("grow", "GrowingNet", {"algorithm": algorithm, "max_nodes": K, "output": output, "schedule": schedule,
                                      "grow_epochs": grow_epochs}), ("head", "Linear", {"out_features": 4}), _OUT]
    edges += [[last, "grow"], ["grow", "head"], ["head", "out"]]
    return _g(nodes, edges, train={"dataset": "blobs", "epochs": epochs, "lr": 0.01, "samples": 800, "num_classes": 4,
                                   "seed": 0, "batch_size": 64})


def test_growing_node_outputs():
    """Stage 34 — every output of a growing network node: the shape inferred before building is the shape it gives; its
    numbers — a soft or one-hot assignment summing to one (a node not grown yet answers 0), RBF units in (0, 1], the
    distances to the nearest sorted, the winner's prototype, its cluster, its number; and a gradient flows back to its
    input through a soft assignment, RBF units, distances and the prototype, not through a winner, a cluster, a number."""
    torch.manual_seed(0)
    data = torch.randn(400, 6)
    for output in ("soft", "onehot", "rbf", "distances", "prototype", "cluster", "winner"):
        node = GrowingNode("g", {"output": output, "max_nodes": 16, "k": 3})
        shape = node.out_shape((6,))
        m = node.build((6,))
        assert float(m(torch.randn(2, 6)).abs().sum()) == 0  # nothing grown yet: it answers 0
        m.train()
        m.grow_now = True
        for i in range(0, 400, 50):
            m(data[i:i + 50])
        m.eval()
        x = torch.randn(5, 6, requires_grad=True)
        y = m(x)
        n = int(m.alive.sum())
        W = m.prototypes[:n]
        win = torch.cdist(x.detach(), W).argmin(1)
        assert tuple(y.shape[1:]) == tuple(shape) and n >= 3, (output, tuple(y.shape), shape, n)
        if output in ("soft", "onehot"):
            assert torch.allclose(y.sum(1), torch.ones(5), atol=1e-5) and float(y[:, n:].abs().sum()) == 0, output
        if output == "onehot":
            assert torch.equal(y.argmax(1), win)
        if output == "rbf":
            assert float(y.max()) <= 1.0 and float(y[:, :n].min()) > 0 and float(y[:, n:].abs().sum()) == 0
        if output == "distances":
            assert bool(torch.all(y[:, 1:] >= y[:, :-1])) and torch.allclose(y[:, 0], torch.cdist(x.detach(), W).min(1).values, atol=1e-4)
        if output == "prototype":
            assert torch.allclose(y, W[win], atol=1e-5)
        if output == "cluster":
            assert torch.equal(y.argmax(1), m.cluster[win])
        if output == "winner":
            assert torch.equal(y[:, 0].long(), win)
        if output in GRADIENT_OUTPUTS:
            y.sum().backward()
            assert x.grad is not None and float(x.grad.abs().sum()) > 0, output
            if output == "prototype":
                assert torch.allclose(x.grad, torch.ones_like(x))  # straight through
        else:
            assert not y.requires_grad, output
    for bad, words in (({"algorithm": "ga"}, "genetic algorithm"), ({"output": "teleport"}, "no output"),
                       ({"rules": {"teleport": 1}}, "no growth rule")):
        try:
            GrowingNode("g", bad).out_shape((6,))
            raise AssertionError(bad)
        except GraphError as exc:
            assert exc.code == "param_choice" and words in str(exc), (bad, str(exc))
    try:
        GrowingNode("g", {}).out_shape((1, 28, 28))
        raise AssertionError("an image went in")
    except ShapeError as exc:
        assert exc.code == "wrong_rank" and "Flatten" in str(exc), str(exc)
    print("[stage34] 7 outputs: shapes, numbers and gradients as they should be; wrong settings and a picture in told")


def test_growing_node_phases():
    """Stage 34 — the training order made explicit: «grow first» only grows in its first epochs (the weights stay as they
    are) and is frozen after (its nodes stay, the weights learn); «take turns» grows every other epoch; «together»
    grows and learns on every batch; the result tells how far it grew and what its rules did."""
    for schedule, grow_ep, want in (("grow_first", 2, [(True, False), (True, False), (False, True), (False, True)]),
                                    ("alternate", 1, [(True, False), (False, True), (True, False), (False, True)]),
                                    ("joint", 1, [(True, True)] * 4)):
        assert [GrowingModule(4, schedule=schedule, grow_epochs=grow_ep).phase(e, 4) for e in range(4)] == want, schedule
    spec = _grow_graph(schedule="grow_first", grow_epochs=2, epochs=5)
    model, _ = mlc.build_model(spec, seed=0)
    grow = next(m for m in model.modules() if isinstance(m, GrowingModule))
    enc0 = model._mods["n_enc"].weight.detach().clone()
    nodes, weights, result = [], [], None
    for ev in mlc.train_iter(model, (8,), spec.train):
        if ev["type"] == "epoch":
            nodes.append(grow.prototypes.clone())
            weights.append(model._mods["n_enc"].weight.detach().clone())
        elif ev["type"] == "done":
            result = ev["result"]
    assert torch.equal(weights[0], enc0) and torch.equal(weights[1], enc0) and not torch.equal(weights[4], enc0)
    assert not torch.equal(nodes[0], nodes[1]) and torch.equal(nodes[2], nodes[3]) and torch.equal(nodes[3], nodes[4])
    g = result.growing[0]
    assert g["id"] == "grow" and g["rows"] == 2 * 560 and g["nodes"] == 13 and g["rules"]["edge_new"] > 0, g
    assert len(result.loss_curve) == 5 * 9 and result.final_val_accuracy > 0.85, (len(result.loss_curve), result.final_val_accuracy)
    spec = _grow_graph(schedule="alternate", epochs=5)
    model, _ = mlc.build_model(spec, seed=0)
    assert mlc.train_model(model, (8,), spec.train).growing[0]["rows"] == 3 * 560  # epochs 1, 3 and 5
    spec = _grow_graph(schedule="joint", epochs=3)
    model, _ = mlc.build_model(spec, seed=0)
    assert mlc.train_model(model, (8,), spec.train).growing[0]["rows"] == 3 * 560
    print(f"[stage34] grow first, take turns, together: grows when it should, learns when it should; {g['nodes']} nodes after 2 epochs")


def test_a_missing_input_goes_where_it_fits():
    """08.12 fix-up (the user's graph): a FLUX block whose only connection was an Input "condition" got, from
    "Connect a new Input for condition", a second condition — and stayed broken. Now the connections it has keep
    the inputs their shapes fit, the new Input takes the free one (the connections reordered), and its shape is one
    the whole block takes with its settings (more tokens than the text ones)."""
    small = {"heads": 2, "head_dim": 16, "axes": [4, 6, 6], "txt_len": 8}
    for params, tokens in ((small, "24×64"), ({}, "528×64")):
        for wired in (True, False):
            edges = ([["c", "flux"]] if wired else []) + [["flux", "out"]]
            spec = _g([("c", "Input", {"shape": [1], "name": "condition"}), ("flux", "DoubleStreamBlock", params),
                       ("out", "Output", {"any_shape": True})], edges)
            p = next(p for p in mlc.diagnose(spec).problems if p.code == "ports_count")
            f = p.fixes[0].model_dump()
            assert f"a new Input for “tokens” ({tokens})" in f["label"], f["label"]
            assert ("“c” stays on “condition”" in f["label"]) == wired, f["label"]
            after = mlc.apply_fix(spec, f)
            ins = [s for s, t in after.edges if t == "flux"]
            assert len(ins) == 2 and ins[1] == "c", after.edges
            left = mlc.diagnose(after)
            assert not [q for q in left.problems if q.node_id == "flux"], [(q.code, q.message) for q in left.problems]
    # a condition that fits its input as it is stays there, though a transform could make tokens of it: DiT with a
    # condition vector of 64 numbers — the new Input takes "tokens", "c" is not turned into tokens
    spec = _g([("c", "Input", {"shape": [64], "name": "condition"}), ("dit", "DiTBlock", {}), ("out", "Output", {"any_shape": True})],
              [["c", "dit"], ["dit", "out"]])
    f = next(p for p in mlc.diagnose(spec).problems if p.code == "ports_count").fixes[0].model_dump()
    assert "a new Input for “tokens”" in f["label"] and "“c” stays on “condition”" in f["label"], f["label"]
    after = mlc.apply_fix(spec, f)
    assert [s for s, t in after.edges if t == "dit"][1] == "c" and mlc.diagnose(after).ok, after.edges
    # a loose Input of the right shape is connected (no new one), the lone condition kept second
    spec = _broken("ports_lone_condition")
    f = next(p for p in mlc.diagnose(spec).problems if p.code == "ports_count").fixes[0].model_dump()
    assert [o["op"] for o in f["ops"]] == ["add_edge", "reorder_inputs"], f["ops"]
    after = mlc.apply_fix(spec, f)
    assert [s for s, t in after.edges if t == "dit"] == ["tok", "c"] and mlc.diagnose(after).ok
    # in Russian too
    with language("ru"):
        f = next(p for p in mlc.diagnose(_broken("ports_lone_condition")).problems if p.code == "ports_count").fixes[0]
    assert "остаётся на «condition»" in f.label, f.label


def test_a_free_input_takes_the_networks_own_data():
    """36.3 (the author, 21.12, on the live editor): a cross-attention block and a FLUX block missing their second
    input were offered only "Connect a new Input for “context” (77×768)" — Inputs no data goes into (training fills
    only a diffusion timestep and noise). Now the fixes are several, all from the network's own data: a layer
    nearby, through a converter on the connection (a branch whose output goes nowhere first: the author's MLP beside
    the attention), or the data the first input gets, through a converter and a new Linear; a timestep still gets a
    new Input. Every fix repairs the layer."""
    spec = _g([("in", "Input", {"shape": [3, 32, 32]}), ("cross", "CrossAttentionBlock", {"heads": 8}),
               ("fc1", "Linear", {"out_features": 128}), ("act1", "ReLU", {}), ("drop", "Dropout", {"p": 0.1}),
               ("fc2", "Linear", {"out_features": 64}),
               ("flux", "DoubleStreamBlock", {"heads": 2, "head_dim": 16, "axes": [4, 6, 6], "txt_len": 8}),
               ("out", "Output", {"any_shape": True})],
              [["in", "cross"], ["in", "fc1"], ["fc1", "act1"], ["act1", "drop"], ["drop", "fc2"], ["cross", "flux"],
               ["flux", "out"]])

    def fixes(g, node):
        return [f.model_dump() for p in mlc.diagnose(g).problems if p.code == "ports_count" and p.node_id == node
                for f in p.fixes]

    def repaired(g, f, node):
        return not [q for q in mlc.diagnose(mlc.apply_fix(g, f)).problems if q.node_id == node]

    def new_types(f):
        return [o["type"] for o in f["ops"] if o["op"] == "add_node"]

    cross = fixes(spec, "cross")
    assert [f["label"] for f in cross] == [
        "Connect “fc2” as “context” through “Vector → sequence” (1×64)",  # the branch's end: its output goes nowhere
        "Connect “fc1” as “context” through “Vector → sequence” (1×128)",  # not act1 or drop: the same as fc1
        "Connect “in” as “context” too, through “Read the image as a sequence” and a new Linear (32×96)",
    ], [f["label"] for f in cross]
    assert [new_types(f) for f in cross] == [[], [], ["Linear"]]
    assert {"op": "set_transform", "source": "fc2", "target": "cross", "transform": "to_sequence",
            "params": {"length": 1}} in cross[0]["ops"], cross[0]["ops"]
    assert all(repaired(spec, f, "cross") for f in cross)
    # the FLUX block after the broken one: the layers nearby that fit its condition as they are
    flux = fixes(spec, "flux")
    assert [f["label"] for f in flux] == ["Connect “fc2” as “condition”", "Connect “fc1” as “condition”"], flux
    assert all(repaired(spec, f, "flux") for f in flux)
    # once the cross-attention block works (on the branch's end): the layers nearby again, nearest first, then its
    # tokens too, their mean through a new Linear — and nothing is left unused
    spec2 = mlc.apply_fix(spec, cross[0])
    assert not [w for w in mlc.diagnose(spec2).warnings if w.code == "unused_branch"], mlc.diagnose(spec2).warnings
    flux = fixes(spec2, "flux")
    assert [f["label"] for f in flux[:2]] == ["Connect “fc2” as “condition”", "Connect “fc1” as “condition”"], flux
    assert flux[-1]["label"] == ("Connect “cross” as “condition” too, through “Sequence → one vector” and a new "
                                 "Linear (96)"), flux[-1]["label"]
    assert len(flux) == 3 and all(repaired(spec2, f, "flux") for f in flux) and not any(
        "Input" in new_types(f) for f in flux)
    # a U-Net with its latent only: a new Input for the timestep (training fills it), the context from the latent
    unet = _g([("lat", "Input", {"shape": [4, 8, 8], "name": "latent"}),
               ("unet", "UNet2D", {"block_channels": [32, 64], "layers_per_block": 1, "attention_levels": [0, 1],
                                   "heads": 4, "groups": 8, "out_channels": 4}),
               ("out", "Output", {"any_shape": True})], [["lat", "unet"], ["unet", "out"]])
    f = fixes(unet, "unet")
    assert [x["label"] for x in f] == [
        "Connect a new Input for “timestep” (1), “lat” as “context” too, through “Read the image as a sequence” and a "
        "new Linear (8×32)"], [x["label"] for x in f]
    assert new_types(f[0]) == ["Input", "Linear"] and repaired(unet, f[0], "unet")
    with language("ru"):
        ru = [f.label for p in mlc.diagnose(spec).problems if p.node_id == "cross" for f in p.fixes]
    assert ru[0] == "Подключить “fc2” как «context» через «Вектор → последовательность» (1×64)", ru
    assert ru[2].startswith("Подключить “in” ещё и как «context» — через «Читать картинку как последовательность»"), ru
    print("[stage36] a free input takes the network's own data: " + "; ".join(f["label"] for f in cross))


def test_a_built_in_dataset_copied_as_your_table_and_grown_on_chosen_columns():
    """08.12 fix-ups — "Edit as my dataset": a built-in dataset copied as a table of your own (the rows training sees,
    the very numbers it sees — pictures as their 0…1 brightness —, the label a category of the class names, wired as
    the dataset was), as many rows as a table holds or as asked, and the network trains on the copy exactly as on the
    dataset (a scale column by column made a copy of MNIST learn worse: 47.6 % instead of 63.0 %, found live); nothing
    wider than a table is copied, your own table is not copied again. The growing window's inputs and target: your table's
    columns as chosen (a category labels the nodes by its classes, a number by four ranges of it, none — no labels),
    another dataset's features by number, mistakes in words. A project keeps the windows' settings."""
    from mlconstructor.schema import ProjectFile

    st, c = _post("/data/copy", {"spec": _blobs(classes=3, samples=120)})
    assert st == 200 and c["copied"] == c["total"] == 120 == len(c["table"]["rows"]) and c["note"] is None, (st, c)
    names = [x["name"] for x in c["table"]["columns"]]
    assert names == ["x1", "x2", "x3", "x4", "x5", "x6", "label"] and c["table"]["columns"][-1]["type"] == "category", names
    assert c["mapping"]["target"] == "label" and [m["column"] for m in c["mapping"]["inputs"]] == names[:-1]
    assert c["name"] == "Gaussian blobs — my copy" and {r[-1] for r in c["table"]["rows"]} == {"0", "1", "2"}
    own = {**_blobs(classes=3), "train": {"dataset": "custom", "table": c["table"], "mapping": c["mapping"], "epochs": 8,
                                          "lr": 0.05, "seed": 3}}
    st, run = _post("/train", own)
    assert st == 200 and run["final_accuracy"] > 0.7, (st, run.get("final_accuracy"), run.get("detail"))
    # MNIST: the numbers training sees, as many rows as asked
    st, m = _post("/data/copy", {"spec": _library("cnn", "mnist", samples=200), "rows": 40})
    pixels = [v for r in m["table"]["rows"] for v in r[:-1]]
    assert st == 200 and (m["copied"], m["total"], len(m["table"]["columns"])) == (40, 200, 785), (st, m.get("detail"))
    assert (min(pixels), max(pixels), m["note"]) == (0, 1, "40 of the 200 rows, as asked")
    assert {i["scale"] for i in m["mapping"]["inputs"]} == {"none"} and m["table"]["rows"][0][-1] in [str(d) for d in range(10)]
    # ... and the network learns on the copy exactly as on MNIST itself: the same numbers, the same split
    lib = _library("cnn", "mnist", samples=512, epochs=4)  # trained enough to tell inputs apart
    st, whole = _post("/data/copy", {"spec": lib})
    st1, r1 = _post("/train", lib)
    st2, r2 = _post("/train", {**lib, "train": {**lib["train"], "dataset": "custom", "table": whole["table"], "mapping": whole["mapping"]}})
    assert st == st1 == st2 == 200, (st, st1, st2, r2.get("detail"))
    assert (r2["acc_curve"], r2["val_acc_curve"]) == (r1["acc_curve"], r1["val_acc_curve"]), (r1["val_acc_curve"], r2["val_acc_curve"])
    assert r1["final_val_accuracy"] > 0.3, r1["val_acc_curve"]  # it did learn: the same curves are no coincidence
    # a row wider than a table, a table bigger than a table holds, your own table
    st, err = _post("/data/copy", {"spec": _blobs(k=1001)})
    assert st == 422 and err["detail"] == ("Gaussian blobs has 1,001 numbers in a row, and a table of your own takes at most 1,000 "
                                           "columns: it cannot be copied into one"), err
    big = mlc.dataset_copy(GraphSpec.model_validate(_blobs(k=2, samples=12000)))
    assert big["copied"] == 10000 and big["note"] == "10,000 of the 12,000 rows: a table of your own holds at most 10,000 rows", big["note"]
    wide = mlc.dataset_copy(GraphSpec.model_validate(_blobs(k=900, samples=1200)))
    assert wide["copied"] == 1109 and "holds at most 1,000,000 cells, and a row here has 901" in wide["note"], wide["note"]
    st, err = _post("/data/copy", {"spec": own})
    assert st == 422 and err["detail"] == "Your data is yours already: change it right in its table", err
    with language("ru"):
        assert mlc.dataset_copy(GraphSpec.model_validate(_blobs(samples=120)), 30)["note"] == "30 из 120 строк, как просили"
    # the growing window on your table: the columns chosen, the target chosen (or none)
    table = {"columns": [{"name": "a", "type": "number"}, {"name": "note", "type": "text"}, {"name": "b", "type": "number"},
                         {"name": "size", "type": "number"}, {"name": "kind", "type": "category"}],
             "rows": [[float(i % 7), "x", float(i % 5) * (1 if i % 2 else -1), float(i), "pq"[i % 2]] for i in range(200)]}
    mine = {**_blobs(k=2, classes=2), "train": {"dataset": "custom", "table": table, "seed": 0}}

    def prep(**extra):
        return GR.prepare(GrowRequest.model_validate({"algorithm": "gng", "source": "project", "project": mine,
                                                      "limits": {"steps": 2000}, **extra}))

    p = prep(columns={"inputs": ["a", "b"], "target": "kind"})
    assert p.X.shape[1] == 2 and p.classes == ["p", "q"] and set(p.y.tolist()) == {0, 1}, (p.X.shape, p.classes)
    p = prep(columns={"inputs": ["a", "b"], "target": None})
    assert p.y is None and p.classes is None
    p = prep(columns={"inputs": ["a"], "target": "size"})
    assert len(p.classes) == 4 and p.classes[0].startswith("≤ ") and p.classes[-1].startswith("> "), p.classes
    for cols, words in (({"inputs": ["note"]}, "the column 'note' holds free text"),
                        ({"inputs": ["a"], "target": "a"}, "the column 'a' cannot both grow the network and label its nodes"),
                        ({"inputs": ["zzz"]}, "the column 'zzz' is not in your table")):
        st, err = _post("/grow", {"algorithm": "gng", "source": "project", "project": mine, "columns": cols})
        assert st == 422 and words in err["detail"], (st, err)
    r = _grow({"algorithm": "gng", "source": "project", "project": mine, "columns": {"inputs": ["a", "b"], "target": "kind"},
               "limits": {"steps": 3000}})
    assert r["meta"]["dim"] == 2 and r["meta"]["classes"] == ["p", "q"] and r["network"]["dim"] == 2, r["meta"]
    st, ex = _post("/grow/export", {"algorithm": "gng", "source": "project", "project": mine,
                                    "columns": {"inputs": ["a", "b"], "target": None}, "limits": {"steps": 1000}})
    assert st == 200 and ex["filename"].endswith(".py"), (st, ex.get("detail"))
    # another dataset: its features by number (from 0 here; the window counts from 1)
    p = GR.prepare(GrowRequest.model_validate({"algorithm": "gng", "source": "project", "project": _blobs(k=6), "features": [4, 1]}))
    assert p.X.shape[1] == 2
    st, err = _post("/grow", {"algorithm": "gng", "source": "project", "project": _blobs(k=6), "features": [9]})
    assert st == 422 and err["detail"] == "the rows have 6 features; there is no feature 10", err
    st, err = _post("/grow", {"algorithm": "gng", "source": "project", "project": _blobs(k=6), "columns": {"inputs": ["x1"]}})
    assert st == 422 and err["detail"] == "choosing columns needs your own table as the project's data", err
    # the windows' settings stay with the project (the backend keeps them as they are)
    project = _project_from(CNN_MLP, name="settings")
    project["editor"] = {"view": {"pan_x": 0, "pan_y": 0, "zoom": 1},
                         "settings": {"grow": {"algorithm": "soinn", "params": {"lam": 50}}, "gen": {"prompt": "Once", "top_k": 40}}}
    st, res = _asgi("POST", "/projects/normalize", json.dumps(project).encode())
    assert st == 200 and res["project"]["editor"]["settings"] == project["editor"]["settings"], res
    assert ProjectFile.model_validate(project).editor.settings["gen"]["top_k"] == 40
    print(f"[08.12] blobs copied whole and trained on ({run['final_accuracy']:.2f}); MNIST copied as the numbers training sees and "
          f"learnt on exactly as MNIST (validation {r2['val_acc_curve'][-1]:.3f} both); wide and big copies capped or refused; "
          f"the window's columns, targets and features; settings kept")


def test_an_encoder_a_growing_network_and_a_classifier_train_and_export():
    """Stage 34 — an encoder → a growing network → a classifier trains end to end: through a soft assignment, RBF units
    and the winner's prototype the encoder learns too; what the network grew is in the weights — the exported model.py
    with the run's weights gives the very same outputs, and growth goes on from them; SOINN and ESOINN grow in a graph
    too; a growing network the gradient cannot pass is told, and so is growth that takes every epoch."""
    accs = {}
    for output in ("soft", "rbf", "prototype"):
        spec = _grow_graph(output)
        model, _ = mlc.build_model(spec, seed=0)
        enc0 = model._mods["n_enc"].weight.detach().clone()
        res = mlc.train_model(model, (8,), spec.train)
        accs[output] = res.final_val_accuracy
        assert res.final_val_accuracy > 0.9 and not torch.equal(model._mods["n_enc"].weight.detach(), enc0), (output, res.final_val_accuracy)
    exported, ns = _same_as_exported(spec, model)
    x = torch.randn(7, 8)
    assert torch.allclose(model(x), exported(x), atol=1e-5)
    code = mlc.generate_pytorch(spec, include_training=True)
    assert "class GrowingModule" in code and "gradient = growth_phase(model, epoch, EPOCHS)" in code and code.lstrip().startswith('"""')
    assert "Depends on torch and NumPy" in code and "nothing but torch" not in code
    grow2 = next(m for m in exported.modules() if isinstance(m, ns["GrowingModule"]))
    n = int(grow2.alive.sum())
    grow2.train()
    grow2.grow_now = True
    grow2(torch.randn(300, 16))
    assert int(grow2.alive.sum()) >= n and grow2.summary()["rows"] == 300  # growth goes on from the weights
    for algorithm in ("soinn", "esoinn"):
        spec = _grow_graph("soft", algorithm=algorithm)
        model, _ = mlc.build_model(spec, seed=0)
        res = mlc.train_model(model, (8,), spec.train)
        assert res.growing[0]["algorithm"] == algorithm and res.growing[0]["nodes"] >= 4 and res.final_val_accuracy > 0.85, res.growing[0]
    d = mlc.diagnose(_broken("growing_no_gradient"))
    w = next(p for p in d.warnings if p.code == "growing_no_gradient")
    assert w.node_id == "grow" and "“fc”" in w.message and [f.label for f in w.fixes][0] == "Make its output a soft assignment", w
    d = mlc.diagnose(_broken("growing_order"))
    w = next(p for p in d.warnings if p.code == "growing_order")
    assert "first 5 epochs" in w.message and "has 3" in w.message, w.message
    with language("ru"):
        info = {l.type: l for l in mlc.catalog()}["GrowingNet"]
        out = next(p for p in info.params if p.name == "output")
        assert info.label == "Растущая сеть" and out.choice_labels[0] == "Мягкое назначение" and out.choices[0] == "soft", out
    spec = get_architecture("growing_cnn")  # the library's encoder + growing network + classifier
    model, b = mlc.build_model(spec)
    out = {s.id: s.out_shape for s in b.layers}
    assert out["enc"] == [32] and out["grow"] == [32] and out["head"] == [10] and not mlc.diagnose(spec).warnings, out
    assert "class GrowingModule" in mlc.generate_pytorch(spec, include_training=True)
    print(f"[stage34] encoder → growing network → classifier: {accs} on the validation rows; exported alike; told when the gradient cannot pass")


def test_measuring_reads_the_rows_in_slices():
    """Measuring a network (no gradients) reads at most max(batch, EVAL_MIN_ROWS) rows at once — one pass
    over a whole set made the memory grow with the data — and a set measured in slices scores as in one pass."""
    from mlconstructor.trainer import EVAL_MIN_ROWS, _measure_labels, _outputs

    torch.manual_seed(0)
    ce = torch.nn.CrossEntropyLoss()
    lm = torch.nn.Sequential(torch.nn.Embedding(7, 8), torch.nn.Linear(8, 7)).eval()  # scores every position
    X, y = torch.randint(0, 7, (1300, 5)), torch.randint(0, 7, (1300, 5))
    clf = torch.nn.Linear(5, 3).eval()  # a class per row
    Xf, yc = torch.randn(1300, 5), torch.randint(0, 3, (1300,))
    with torch.no_grad():
        for net, xs, ys, rows in ((lm, X, y, 128), (clf, Xf, yc, 100)):
            one, sliced = _measure_labels(net, xs, ys, ce, 10**9), _measure_labels(net, xs, ys, ce, rows)
            assert abs(one[0] - sliced[0]) < 1e-5 and abs(one[1] - sliced[1]) < 1e-6, (one, sliced)
        assert torch.allclose(_outputs(clf, Xf, 10**9), _outputs(clf, Xf, 100), atol=1e-6)  # a number per row alike
    # training: between epochs and at the end the network is measured slice by slice, never on the whole set
    spec = GraphSpec.model_validate({**CKPT_MLP, "train": {**CKPT_MLP["train"], "samples": 3000, "epochs": 2}})
    model, build = mlc.build_model(spec)
    seen: list[tuple[int, bool]] = []
    model.register_forward_pre_hook(lambda _m, a: seen.append((int(a[0].shape[0]), torch.is_grad_enabled())))
    res = mlc.train_model(model, tuple(build.layers[0].out_shape), spec.train)
    measured = [n for n, grad in seen if not grad and n > 2]  # (2 rows: the probe for the class count)
    assert res.train_samples > EVAL_MIN_ROWS and max(measured) == EVAL_MIN_ROWS, (res.train_samples, sorted(set(measured)))
    assert sum(measured) == 3 * (res.train_samples + res.val_samples), (sum(measured), res.train_samples, res.val_samples)
    # the exported training script measures the same way
    code = mlc.generate_pytorch(spec, include_training=True)
    assert "def _accuracy" in code and "_fit(model(X), y)" not in code
    ns = _exec_exported(code)
    net = ns["Model"]().eval()
    Xe, ye = torch.randn(1500, 12), torch.randint(0, 6, (1500,))
    sizes: list[int] = []
    hook = net.register_forward_pre_hook(lambda _m, a: sizes.append(int(a[0].shape[0])))
    with torch.no_grad():
        acc = ns["_accuracy"](net, Xe, ye)
        hook.remove()
        whole = float((net(Xe).argmax(-1) == ye).float().mean())
    assert abs(acc - whole) < 1e-6 and max(sizes) == 512, (acc, whole, sizes)
    print(f"[measuring] slices of at most {EVAL_MIN_ROWS} rows score as one pass: {res.train_samples} training rows "
          f"read {max(measured)} at a time; the export alike")


from mlconstructor.schema import EvolveRequest  # noqa: E402


def _hybrid_project(**train) -> dict:
    """Stage 35 — a small classifier with a Dropout node, on blobs."""
    ids = ["in", "fc1", "act", "drop", "fc2", "out"]
    return {"nodes": [{"id": "in", "type": "Input", "params": {"shape": [6]}},
                      {"id": "fc1", "type": "Linear", "params": {"out_features": 16}},
                      {"id": "act", "type": "ReLU", "params": {}},
                      {"id": "drop", "type": "Dropout", "params": {"p": 0.3}},
                      {"id": "fc2", "type": "Linear", "params": {"out_features": 4}},
                      {"id": "out", "type": "Output", "params": {}}],
            "edges": [[a, b] for a, b in zip(ids, ids[1:])],
            "train": {"dataset": "blobs", "samples": 400, "seed": 3, "epochs": 2, "lr": 0.01, **train}}


def _journal(res: dict) -> list:
    """A search's journal to compare: every copy, all but the seconds it took."""
    return [{k: v for k, v in c.items() if k != "seconds"} for c in res["copies"]]


def test_hybrids_knobs_and_their_changes():
    """Stage 35 — the knobs come from the project: four settings of training and the share of every Dropout node
    (the network itself is never a knob). A draw stays in the range; a mutation is the small step of the design
    note (a number ×0.5…2, the next power of two, another optimizer, a decay switched off now and then, a share
    ±0.1); a copy is the project with its settings; a range set in the window is checked, in words."""
    import random as _rnd

    from mlconstructor import evolve
    from mlconstructor.schema import EvolveKnob

    spec = GraphSpec.model_validate(_hybrid_project())
    knobs = {k.key: k for k in evolve.knobs_of(spec)}
    assert list(knobs) == ["lr", "batch_size", "optimizer", "weight_decay", "dropout:drop"], list(knobs)
    assert (knobs["lr"].start, knobs["batch_size"].start, knobs["optimizer"].start, knobs["weight_decay"].start,
            knobs["dropout:drop"].start, knobs["dropout:drop"].node) == (0.01, 64, "adam", 0.0, 0.3, "drop")
    assert knobs["batch_size"].options == (16, 32, 64, 128, 256, 512)
    assert {"lbfgs", "rprop"}.isdisjoint(evolve.SEARCHABLE) and set(evolve.OPTIMIZERS) <= set(evolve.SEARCHABLE)
    # 35.2: the window hears how far it may move a range (none for the optimizer)
    assert [(k["min"], k["max"]) for k in (knobs[x].info(True) for x in knobs)] == [
        (1e-6, 10.0), (1, 4096), (None, None), (1e-8, 1.0), (0.0, 0.9)]
    rng = _rnd.Random(5)
    zero_draws = zero_steps = 0
    for _ in range(500):
        lr, b, o = knobs["lr"].sample(rng), knobs["batch_size"].sample(rng), knobs["optimizer"].sample(rng)
        d, s = knobs["weight_decay"].sample(rng), knobs["dropout:drop"].sample(rng)
        assert 1e-4 <= lr <= 0.1 and b in knobs["batch_size"].options and o in evolve.OPTIMIZERS
        assert (d == 0 or 1e-6 <= d <= 1e-2) and 0 <= s <= 0.5 and s == round(s, 2)
        zero_draws += d == 0
        m = knobs["lr"].mutate(rng, lr)
        assert 1e-4 <= m <= 0.1 and (0.495 * lr <= m <= 2.01 * lr), (lr, m)
        assert abs(math.log2(knobs["batch_size"].mutate(rng, b)) - math.log2(b)) == 1
        assert knobs["optimizer"].mutate(rng, o) in set(evolve.OPTIMIZERS) - {o}
        md = knobs["weight_decay"].mutate(rng, d)
        assert (1e-6 <= md <= 1e-2) if d == 0 else (md == 0 or 0.495 * d <= md <= 2.01 * d), (d, md)
        zero_steps += d > 0 and md == 0
        ms = knobs["dropout:drop"].mutate(rng, s)
        assert 0 <= ms <= 0.5 and abs(ms - s) <= 0.1 + 1e-9
        for k, a, c in (("lr", lr, m), ("batch_size", b, 512), ("optimizer", o, "sgd"), ("weight_decay", d, md), ("dropout:drop", s, ms)):
            dist = knobs[k].distance(a, c)
            assert 0 <= dist <= 1 and (dist == 0) == (a == c), (k, a, c, dist)
    assert 50 < zero_draws < 150 and zero_steps > 20, (zero_draws, zero_steps)
    assert knobs["batch_size"].mutate(rng, 100) == 128 and knobs["batch_size"].mutate(rng, 16) == 32  # off the list; at an end
    # a copy is the project with its settings: the same layers and connections, the project's checkpoint untouched
    genome = {"lr": 0.003, "batch_size": 32, "optimizer": "nadam", "weight_decay": 1e-4, "dropout:drop": 0.12}
    copy = evolve.apply_genome(spec.model_copy(update={"train": spec.train.model_copy(update={"checkpoint": True})}),
                               genome, epochs=1)
    t = copy.train
    assert (t.lr, t.batch_size, t.optimizer, t.weight_decay, t.epochs, t.checkpoint, t.resume, t.seed) == \
        (0.003, 32, "nadam", 1e-4, 1, False, False, 3), t
    assert copy.edges == spec.edges and [n.type for n in copy.nodes] == [n.type for n in spec.nodes]
    assert [n.params for n in copy.nodes if n.id != "drop"] == [n.params for n in spec.nodes if n.id != "drop"]
    assert next(n for n in copy.nodes if n.id == "drop").params["p"] == 0.12 and spec.nodes[3].params["p"] == 0.3
    # ranges set in the window
    on, off = evolve.choose(evolve.knobs_of(spec), [EvolveKnob(key="lr", lo=0.001, hi=0.01),
                                                   EvolveKnob(key="batch_size", lo=32, hi=128),
                                                   EvolveKnob(key="optimizer", options=["adam", "sgd"]),
                                                   EvolveKnob(key="weight_decay", on=False)])
    got = {k.key: k for k in on}
    assert [k.key for k in off] == ["weight_decay"] and set(got) == {"lr", "batch_size", "optimizer", "dropout:drop"}
    assert (got["lr"].lo, got["lr"].hi, got["batch_size"].options, got["optimizer"].options) == (0.001, 0.01, (32, 64, 128), ("adam", "sgd"))
    for chosen, words in (
            ([EvolveKnob(key="width")], "this project has no knob 'width' to tune"),
            ([EvolveKnob(key="lr"), EvolveKnob(key="lr", on=False)], "the knob 'lr' is given twice"),
            ([EvolveKnob(key=k.key, on=False) for k in evolve.knobs_of(spec)], "tick at least one knob for the search to change"),
            ([EvolveKnob(key="lr", lo=0.1, hi=0.01)], "Learning rate: the lower bound (0.1) must be below the upper one (0.01)"),
            ([EvolveKnob(key="lr", lo=0.0, hi=0.01)], "Learning rate: the range must stay within 0.000001 … 10"),
            ([EvolveKnob(key="dropout:drop", hi=0.95)], "Dropout: drop probability: the range must stay within 0 … 0.9"),
            ([EvolveKnob(key="batch_size", lo=33, hi=60)], "Batch size: from 33 to 60 there is no power of two to try"),
            ([EvolveKnob(key="optimizer", options=["adam", "bogus"])], "Optimizer: there is no optimizer 'bogus'"),
            ([EvolveKnob(key="optimizer", options=["adam", "lbfgs"])], "Optimizer: L-BFGS takes every row at once, so the search leaves it out"),
            ([EvolveKnob(key="optimizer", options=["adam", "adam"])], "Optimizer: an option is given twice")):
        try:
            evolve.choose(evolve.knobs_of(spec), chosen)
        except ValueError as exc:
            assert str(exc) == words, (str(exc), words)
        else:
            raise AssertionError(f"not refused: {words}")
    print("[stage35] knobs from the project (no layer among them), draws and mutations as the note says, copies keep the "
          "network, every wrong range told")


def test_hybrids_search_journal_lineage_and_repeat():
    """Stage 35 — the search: the project's copy first, shared by the evolution and the random search (it scores what
    the project itself scores with the same budget); each generation keeps the best unchanged and makes the rest
    children of the one before; the random search trains as many copies; every setting says the copy it came from;
    the curves never fall; the same seed gives the same journal to the last digit, another seed another one."""
    req = EvolveRequest(project=_hybrid_project(), population=4, generations=3, seed=7)
    events: list = []
    res = mlc.evolve_run(mlc.evolve_prepare(req), on_event=events.append)
    copies = {c["id"]: c for c in res["copies"]}
    ev = [c for c in res["copies"] if c["search"] in ("evolution", "both")]
    rs = [c for c in res["copies"] if c["search"] in ("random", "both")]
    assert res["planned"] == {"evolution": 8, "random": 8, "total": 15} and len(ev) == len(rs) == 8 and len(copies) == 15
    first = res["copies"][0]
    assert first["id"] == res["project"] == 1 and first["search"] == "both" and first["op"] == "project"
    assert first["genome"] == {"lr": 0.01, "batch_size": 64, "optimizer": "adam", "weight_decay": 0.0, "dropout:drop": 0.3}
    spec = GraphSpec.model_validate(_hybrid_project())
    model, built = mlc.build_model(spec, seed=spec.train.seed)
    plain = mlc.train_model(model, tuple(built.layers[0].out_shape), spec.train)
    assert first["score"] == plain.final_val_accuracy and first["steps"] == plain.steps, (first["score"], plain.final_val_accuracy)
    assert res["split"] == {"train": plain.train_samples, "validation": plain.val_samples, "test": plain.test_samples}
    assert all(c["status"] == "trained" and c["score"] is not None for c in res["copies"]), [c["status"] for c in res["copies"]]
    gens = res["generations"]
    assert [g["generation"] for g in gens] == [0, 1, 2] and [g["trained"] for g in gens] == [3, 2, 2] == [g["random_trained"] for g in gens]
    for prev, cur in zip(gens, gens[1:]):
        elite = sorted((copies[i] for i in prev["population"]), key=lambda c: (-c["score"], c["id"]))[:2]
        assert cur["population"][:2] == [c["id"] for c in elite], (prev, cur)
        for i in cur["population"][2:]:
            assert copies[i]["op"] == "child" and set(copies[i]["parents"]) <= set(prev["population"]), copies[i]
    for c in res["copies"]:
        for k, v in c["genome"].items():
            o = copies[c["origin"][k]]
            assert o["genome"][k] == v and (o["op"] in ("project", "random") or k in o["changed"]), (c, k)
        assert all(c["origin"][k] == c["id"] for k in c["changed"]) and (c["op"] == "child") == bool(c["parents"])
    best = min(ev, key=lambda c: (-c["score"], c["id"]))
    lin = res["lineage"]
    assert res["winner"] == best["id"] == lin["copy"] and [x["key"] for x in lin["knobs"]] == list(first["genome"])
    assert all(x["how"] in ("project", "drawn", "mutated") for x in lin["knobs"]) and set(lin["ancestors"]) <= set(copies)
    for name, own in (("evolution", ev), ("random", rs)):
        cv = res["curves"][name]
        assert len(cv) == 8 and cv[0] == first["score"] and all(b >= a for a, b in zip(cv, cv[1:])) and cv[-1] == max(c["score"] for c in own)
    kinds = [e["type"] for e in events]
    assert kinds[0] == "start" and kinds.count("copy") == kinds.count("training") == 15 and kinds.count("generation") == 3
    assert kinds.index("estimate") == kinds.index("copy") + 1 and events[0]["planned"] == res["planned"]
    # 35.2: the estimate tells the split at once; a copy's training tells where each of its settings came from
    assert next(e for e in events if e["type"] == "estimate")["split"] == res["split"]
    told = {e["copy"]: e for e in events if e["type"] == "training"}
    assert all((told[c["id"]]["origin"], told[c["id"]]["changed"], told[c["id"]]["genome"]) ==
               (c["origin"], c["changed"], c["genome"]) for c in res["copies"])
    again = mlc.evolve_run(mlc.evolve_prepare(req))
    assert _journal(again) == _journal(res) and again["generations"] == res["generations"] and again["lineage"] == res["lineage"]
    assert _journal(mlc.evolve_run(mlc.evolve_prepare(req.model_copy(update={"seed": 8})))) != _journal(res)
    # a knob left off keeps the project's value in every copy
    off = mlc.evolve_run(mlc.evolve_prepare(EvolveRequest(project=_hybrid_project(), population=3, generations=2, seed=1,
                                                          knobs=[{"key": "optimizer", "on": False}])))
    assert all("optimizer" not in c["genome"] for c in off["copies"])
    assert [(k["key"], k["on"]) for k in off["knobs"]][-1] == ("optimizer", False)
    print(f"[stage35] {len(copies)} copies: the project's first and shared, elites kept, children of the generation "
          f"before, the random search as big; winner {res['winner']} ({best['score']:.3f} vs the project's "
          f"{first['score']:.3f}); the same seed, the same journal")


def test_hybrids_never_read_the_test_rows():
    """Stage 35 — the search never reads a test row: with every test row turned into NaN, the journal is the very
    same to the last digit. The check catches a planted leak — the test rows given to training — at once."""
    from mlconstructor import trainer

    req = EvolveRequest(project=_hybrid_project(), population=3, generations=2, seed=1)
    clean = mlc.evolve_run(mlc.evolve_prepare(req))
    made: dict = {}
    real_rows, real_split = trainer.make_rows, trainer.split_for

    def rows(*a, **kw):
        X, y, groups = real_rows(*a, **kw)
        made["X"] = X = X.clone()  # poison a copy: nothing shared is touched
        return X, y, groups

    def poisoned(spec, y, groups):
        tr_rows, va, te = real_split(spec, y, groups)
        made["X"][te] = float("nan")  # a test row read anywhere turns a number into NaN
        made["test"] = int(te.numel())
        return tr_rows, va, te

    def leak(spec, y, groups):  # the planted breakage: the test rows go to training too
        tr_rows, va, te = poisoned(spec, y, groups)
        return torch.cat([tr_rows, te]), va, te

    trainer.make_rows, trainer.split_for = rows, poisoned
    try:
        safe = mlc.evolve_run(mlc.evolve_prepare(req))
        trainer.split_for = leak
        leaked = mlc.evolve_run(mlc.evolve_prepare(req))
    finally:
        trainer.make_rows, trainer.split_for = real_rows, real_split
    assert made["test"] > 0 and _journal(safe) == _journal(clean)
    assert _journal(leaked) != _journal(clean) and any(c["status"] == "broke_down" for c in leaked["copies"])
    print(f"[stage35] {made['test']} test rows turned to NaN change nothing in the search; a leak of them is caught")


def test_hybrids_http_stream_stop_and_mistakes():
    """Stage 35 — over HTTP: the plan (every knob, the copies it will train, what is worth knowing; R² for a network
    that predicts a number), the live search (the stream = one call), a reader that goes away stops it, and the
    mistakes in words (in Russian too)."""
    from mlconstructor import evolve

    st, plan = _post("/evolve/plan", {"project": _hybrid_project()})
    assert st == 200 and [k["key"] for k in plan["knobs"]] == ["lr", "batch_size", "optimizer", "weight_decay", "dropout:drop"], plan
    assert plan["planned"] == {"evolution": 38, "random": 38, "total": 75} and plan["budget"]["population"] == 8
    assert plan["metric"] == "accuracy" and plan["warnings"] == [] and "lbfgs" not in plan["optimizers"]
    st, plan0 = _post("/evolve/plan", {"project": _hybrid_project(test_fraction=0)})
    assert st == 200 and plan0["warnings"] and "Final test" in plan0["warnings"][0], plan0["warnings"]
    st, reg = _post("/evolve/plan", {"project": _wired(_prices(), _PRICE_WIRING, 5, 1, epochs=2), "population": 2, "elite": 1, "generations": 1})
    assert st == 200 and (reg["task"], reg["metric"]) == ("regression", "r2"), reg
    body = {"project": _hybrid_project(), "population": 3, "generations": 2, "seed": 4}
    st, text = _post_raw_stream("/evolve/stream", body)
    events = [json.loads(line) for line in text.splitlines() if line.strip()]
    assert st == 200 and events[0]["type"] == "start" and events[-1]["type"] == "done", [e["type"] for e in events][:4]
    one = mlc.evolve_run(mlc.evolve_prepare(EvolveRequest.model_validate(body)))
    assert _journal(events[-1]["result"]) == _journal(one)
    assert [e["copy"]["id"] for e in events if e["type"] == "copy"] == [c["id"] for c in one["copies"]]
    # 35.2: the project keeps the journal of its last search (the editor writes it, the backend keeps it as it is)
    project = _project_from(_hybrid_project(), name="Гибриды")
    project["hybrids"] = {"copies": one["copies"], "generations": one["generations"], "seed": 4, "finished": True}
    st, norm = _post("/projects/normalize", project)
    assert st == 200 and norm["project"]["hybrids"] == json.loads(json.dumps(project["hybrids"])), st
    st, bare = _post("/projects/normalize", _project_from(_hybrid_project()))
    assert st == 200 and bare["project"]["hybrids"] is None
    # a reader that goes away stops the search in the middle of a copy
    started: list = []
    real = evolve.train_iter

    def counted(*a, **kw):
        started.append(1)
        return real(*a, **kw)

    evolve.train_iter = counted
    try:
        prep = mlc.evolve_prepare(EvolveRequest(project=_hybrid_project(epochs=6, samples=1200), population=6, generations=6, seed=2))
        gen = mlc.evolve_stream(prep)
        for e in gen:
            if e["type"] == "copy":
                break
        gen.close()
        time.sleep(2.0)
        n = len(started)
        time.sleep(2.0)
    finally:
        evolve.train_iter = real
    assert n == len(started) and n < prep.planned()["total"], (n, len(started), prep.planned())
    for change, words in (
            ({"population": 4, "elite": 4}, "the elite (4) must be smaller than the population (4): some of each generation have to be new"),
            ({"project": _hybrid_project(val_fraction=0)}, "the search compares the copies on rows they never trained on: set «Check on new data» above 0 % and start again"),
            ({"knobs": [{"key": "fc1"}]}, "this project has no knob 'fc1' to tune"),
            ({"project": _tiny_vae()}, "Hybrids tune a network that answers with a class or a number; a network that makes pictures (an autoencoder, diffusion) is not supported yet")):
        for path in ("/evolve/plan", "/evolve/stream"):
            st, err = _post(path, {"project": _hybrid_project(), **change})
            assert st == 422 and err["detail"] == words, (path, st, err)
    st, err = _asgi("POST", "/evolve/plan", json.dumps({"project": _hybrid_project(), "population": 3, "elite": 3}).encode(),
                    extra_headers=[(b"accept-language", b"ru")])
    assert st == 422 and err["detail"] == "элита (3) должна быть меньше популяции (3): в каждом поколении нужны новые копии", err
    print(f"[stage35] the plan, the live search (= one call, {len(one['copies'])} copies), stopped after {n} copies when the "
          f"reader left; mistakes told, in Russian too")


_FINAL_EVO = {"lr": 0.05, "batch_size": 16, "optimizer": "sgd", "weight_decay": 0.0, "dropout:drop": 0.1}
_FINAL_RND = {"lr": 0.003, "batch_size": 64, "optimizer": "adamw", "weight_decay": 0.0001, "dropout:drop": 0.4}


def _final_numbers(res: dict) -> list:
    """A final check's numbers to compare: every network, all but the seconds it took."""
    return [{k: v for k, v in r.items() if k != "seconds"} for c in res["contenders"] for r in c["results"]]


def test_hybrids_final_check_trains_anew_on_new_seeds():
    """Stage 35 — the final check: each contestant trains anew with the project's full budget (not the search's
    shorter one) on new seeds, which change the starting weights and the order of the batches — never the rows or
    the split, so the test rows stay unseen. The project's settings come first on every seed; a contestant with the
    very settings of another trains nothing; the same search seed gives the same seeds and the same numbers. After
    «Apply» the project's own settings are the winner's: the journal's copy of the project still trains as the
    project's settings."""
    from mlconstructor import evolve, trainer
    from mlconstructor.schema import EvolveFinalRequest

    project = _hybrid_project()
    res = mlc.evolve_run(mlc.evolve_prepare(EvolveRequest(project=project, population=3, generations=2, epochs=1, seed=1)))
    assert res["data"] and res["budget"]["epochs"] == 1 and _hybrid_project()["train"]["epochs"] == 2
    splits: list = []
    shuffles: list = []
    built: list = []
    real_split, real_train, real_build = trainer.split_for, evolve.train_iter, evolve.build_model

    def recorded(spec, y, groups):
        out = real_split(spec, y, groups)
        splits.append((int(spec.seed), [t.tolist() for t in out]))
        return out

    def counted(*a, **kw):
        shuffles.append(kw.get("shuffle_seed"))
        return real_train(*a, **kw)

    def weights(*a, **kw):  # the seed of the starting weights
        built.append(kw.get("seed"))
        return real_build(*a, **kw)

    trainer.split_for, evolve.train_iter, evolve.build_model = recorded, counted, weights
    try:
        req = EvolveFinalRequest(project=project, evolution=_FINAL_EVO, random=_FINAL_RND, seed=1, data=res["data"])
        events: list = []
        fin = mlc.evolve_final_run(mlc.evolve_final_prepare(req), events.append)
        same = mlc.evolve_final_run(mlc.evolve_final_prepare(req))
        other = mlc.evolve_final_run(mlc.evolve_final_prepare(req.model_copy(update={"seed": 2})))
        twin = mlc.evolve_final_run(mlc.evolve_final_prepare(req.model_copy(update={"evolution": {"lr": 0.01}})))
        # «Apply» put the evolution's settings into the project; the search started from the journal's copy of it
        applied = _hybrid_project(lr=0.05, batch_size=16, optimizer="sgd", weight_decay=0.0)
        applied["nodes"][3]["params"]["p"] = 0.1
        after = mlc.evolve_final_run(mlc.evolve_final_prepare(req.model_copy(update={
            "project": GraphSpec.model_validate(applied), "baseline": res["copies"][0]["genome"]})))
    finally:
        trainer.split_for, evolve.train_iter, evolve.build_model = real_split, real_train, real_build
    seeds = fin["seeds"]
    assert len(set(seeds)) == 3 and 3 not in seeds and same["seeds"] == seeds and other["seeds"] != seeds, (seeds, other["seeds"])
    # seed by seed, the project's settings first: a check stopped halfway still compares on the same seeds
    assert [(e["contender"], e["seed"]) for e in events if e["type"] == "result"] == \
        [(n, s) for s in seeds for n in ("project", "evolution", "random")]
    assert events[0]["type"] == "start" and events[0]["planned"] == 9 and events[0]["epochs"] == 2
    # the full budget: the project's two epochs, twice the steps of the search's one-epoch copy
    proj = fin["contenders"][0]
    assert proj["name"] == "project" and all(r["steps"] == 2 * res["copies"][0]["steps"] for r in proj["results"])
    # the new seeds change the network, never the rows or the split: the search's very split, every time
    assert {sd for sd, _ in splits} == {3} and all(sp == splits[0][1] for _, sp in splits), {sd for sd, _ in splits}
    assert fin["rows"] == res["split"] and fin["rows"]["test"] > 0
    assert len({(r["test"], r["validation"], r["train"]) for r in proj["results"]}) > 1
    assert all(r["status"] == "trained" and None not in (r["test"], r["validation"], r["train"])
               for c in fin["contenders"] for r in c["results"])
    for c in fin["contenders"]:
        tests = [r["test"] for r in c["results"]]
        assert abs(c["mean"] - sum(tests) / 3) < 1e-12 and abs(c["spread"] - (max(tests) - min(tests))) < 1e-12
    assert _final_numbers(same) == _final_numbers(fin) and _final_numbers(other) != _final_numbers(fin)
    assert [(v["a"], v["b"]) for v in fin["verdicts"]] == [("evolution", "project"), ("random", "project"), ("evolution", "random")]
    # the evolution kept the project's settings (its lr is the project's): its numbers are the project's, nothing trains
    by = {c["name"]: c for c in twin["contenders"]}
    assert by["evolution"]["same_as"] == "project" and twin["verdicts"][0]["verdict"] == "same"
    assert [r["test"] for r in by["evolution"]["results"]] == [r["test"] for r in by["project"]["results"]]
    a = {c["name"]: c for c in after["contenders"]}
    assert [c["same_as"] for c in after["contenders"]] == [None, None, None], after["contenders"]
    assert _final_numbers({"contenders": [a["project"]]}) == _final_numbers({"contenders": [proj]})
    assert _final_numbers({"contenders": [a["evolution"]]}) == _final_numbers({"contenders": [fin["contenders"][1]]})
    assert len(shuffles) == 9 + 9 + 9 + 6 + 9 and None not in shuffles and set(shuffles[:9]) == set(seeds)
    # the starting weights come from the new seeds too (each check builds the project once to check it, on its seed 3)
    assert built.count(3) == 5 and set(built) - {3} == set(seeds) | set(other["seeds"]), sorted(set(built))
    assert built[1:10] == shuffles[:9], (built[:10], shuffles[:9])
    # the test score is read on the test rows, and only it: with every test row turned into NaN, validation and
    # training come out the very same, the test score does not
    made: dict = {}
    real_rows = trainer.make_rows

    def rows(*a, **kw):
        X, y, groups = real_rows(*a, **kw)
        made["X"] = X = X.clone()
        return X, y, groups

    def poisoned(spec, y, groups):
        tr_rows, va, te = real_split(spec, y, groups)
        made["X"][te] = float("nan")
        return tr_rows, va, te

    trainer.make_rows, trainer.split_for = rows, poisoned
    try:
        blind = mlc.evolve_final_run(mlc.evolve_final_prepare(req))
    finally:
        trainer.make_rows, trainer.split_for = real_rows, real_split
    clean = [r for c in fin["contenders"] for r in c["results"]]
    dark = [r for c in blind["contenders"] for r in c["results"]]
    assert [(r["validation"], r["train"], r["steps"]) for r in dark] == [(r["validation"], r["train"], r["steps"]) for r in clean]
    assert all(d["test"] != c["test"] for d, c in zip(dark, clean)), [(d["test"], c["test"]) for d, c in zip(dark, clean)]
    print(f"[stage35] final: seeds {seeds}, {fin['rows']['test']} test rows, the project "
          f"{[round(r['test'], 3) for r in proj['results']]}; full budget, the search's split, the same numbers again")


def test_hybrids_final_verdicts():
    """Stage 35 — when one contestant is better than another on the test rows: only when the means (over the seeds
    both finished) differ by more than the spread between the seeds; two seeds at least; the same settings are «the
    same»; a network that failed has no score."""
    from mlconstructor.evolve import final_verdict

    def c(name, tests, same_as=None):
        return {"name": name, "same_as": same_as, "results": [{"seed": s, "test": t} for s, t in tests]}

    p = c("project", [(1, 0.80), (2, 0.82), (3, 0.81)])
    assert final_verdict(c("evolution", [(1, 0.86), (2, 0.87), (3, 0.85)]), p)["verdict"] == "better"
    v = final_verdict(c("evolution", [(1, 0.82), (2, 0.84), (3, 0.80)]), p)
    assert v["verdict"] == "within" and abs(v["gap"] - 0.01) < 1e-9 and abs(v["margin"] - 0.04) < 1e-9, v
    assert final_verdict(c("random", [(1, 0.70), (2, 0.72), (3, 0.71)]), p)["verdict"] == "worse"
    # the wider of the two spreads: a steady contestant against a shaky one is no better by a gap the shaky one's spread covers
    shaky = c("project", [(1, 0.78), (2, 0.84), (3, 0.81)])
    v = final_verdict(c("evolution", [(1, 0.85), (2, 0.85), (3, 0.85)]), shaky)
    assert v["verdict"] == "within" and abs(v["margin"] - 0.06) < 1e-9, v
    v = final_verdict(c("evolution", [(1, 0.90), (2, 0.91)]), p)  # stopped after two seeds: those two compare
    assert (v["verdict"], v["seeds"]) == ("better", 2), v
    assert final_verdict(c("evolution", [(1, 0.95)]), p)["verdict"] == "few_seeds"
    assert final_verdict(c("evolution", [(1, None), (2, 0.9), (3, 0.9)]), p)["seeds"] == 2
    assert final_verdict(c("evolution", [(1, 0.80)], same_as="project"), p)["verdict"] == "same"
    assert final_verdict(c("evolution", [], same_as="project"), c("random", [], same_as="project"))["verdict"] == "same"
    print("[stage35] verdicts: better / within the spread / worse, on the seeds both finished, two at least")


def test_hybrids_final_http_stop_and_mistakes():
    """Stage 35 — the final check over HTTP: the stream (= one call), a reader that goes away stops it, and the
    mistakes in words before a network trains (in Russian too): no test part, another split than the search's, a
    knob the project has not, a value the search could not have tried, a network that makes pictures."""
    from mlconstructor import evolve
    from mlconstructor.schema import EvolveFinalRequest

    search = mlc.evolve_prepare(EvolveRequest(project=_hybrid_project(), population=2, generations=1, elite=1))
    body = {"project": _hybrid_project(), "evolution": _FINAL_EVO, "random": {"lr": 0.003}, "seed": 5, "data": search.data}
    st, text = _post_raw_stream("/evolve/final", body)
    events = [json.loads(line) for line in text.splitlines() if line.strip()]
    assert st == 200 and events[0]["type"] == "start" and events[-1]["type"] == "done", [e["type"] for e in events][:4]
    assert [c["name"] for c in events[0]["contenders"]] == ["project", "evolution", "random"] and events[0]["planned"] == 9
    one = mlc.evolve_final_run(mlc.evolve_final_prepare(EvolveFinalRequest.model_validate(body)))
    assert _final_numbers(events[-1]["result"]) == _final_numbers(one)
    st, plan = _post("/evolve/plan", {"project": _hybrid_project()})
    assert st == 200 and plan["data"] == search.data
    st, health = _asgi("GET", "/health")
    assert st == 200 and health["api"] == mlc.API_LEVEL >= 35, health
    # a reader that goes away stops it in the middle of a network
    started: list = []
    real = evolve.train_iter

    def counted(*a, **kw):
        started.append(1)
        return real(*a, **kw)

    evolve.train_iter = counted
    try:
        prep = mlc.evolve_final_prepare(EvolveFinalRequest(project=_hybrid_project(epochs=6, samples=1200),
                                                           evolution=_FINAL_EVO, seeds=5))
        gen = mlc.evolve_final_stream(prep)
        for e in gen:
            if e["type"] == "result":
                break
        gen.close()
        time.sleep(2.0)
        n = len(started)
        time.sleep(2.0)
    finally:
        evolve.train_iter = real
    assert n == len(started) and n < prep.planned(), (n, len(started), prep.planned())
    for change, words in (
            ({"project": _hybrid_project(test_fraction=0)}, "there is no test part to check on: set «Final test» to 10 % or "
             "more and search again (the search's copies must not have trained on the test rows)"),
            ({"project": _hybrid_project(samples=500)}, "the data or its split changed since the search (the dataset, the "
             "rows, «Check on new data», «Final test» or the seed), so the test rows may have been among the rows the "
             "search chose on: search again, then check"),
            ({"evolution": {"fc1": 3}}, "the evolution's best: this project has no knob 'fc1' to tune"),
            ({"random": {"optimizer": "lbfgs"}}, "the random search's best: Optimizer cannot be 'lbfgs'"),
            ({"evolution": {"batch_size": 48}}, "the evolution's best: Batch size cannot be 48"),
            ({"evolution": {"lr": 50}}, "the evolution's best: Learning rate cannot be 50"),
            ({"random": {"dropout:drop": 0.95}}, "the random search's best: Dropout: drop probability cannot be 0.95"),
            ({"baseline": {"lr": -1}}, "the project's settings: Learning rate cannot be -1"),
            ({"baseline": {"optimizer": "lbfgs"}, "random": {"optimizer": "rprop"}}, "the random search's best: Optimizer cannot be 'rprop'"),
            ({"project": _tiny_vae(), "data": None}, "Hybrids tune a network that answers with a class or a number; a network "
             "that makes pictures (an autoencoder, diffusion) is not supported yet")):
        st, err = _post("/evolve/final", {**body, **change})
        assert st == 422 and err["detail"] == words, (change, st, err)
    # the project's own settings may be any that training takes, and a copy may keep them (it is the project's copy)
    ok = mlc.evolve_final_prepare(EvolveFinalRequest.model_validate(
        {**body, "baseline": {"optimizer": "lbfgs", "lr": 20.0}, "evolution": {"optimizer": "lbfgs"}}))
    assert [c["same_as"] for c in ok.contenders] == [None, "project", None]
    assert ok.contenders[2]["genome"] == {"optimizer": "lbfgs", "lr": 0.003}, ok.contenders[2]
    st, err = _post("/evolve/final", {**body, "project": _hybrid_project(test_fraction=0)})
    assert err["error"]["code"] == "no_test_part", err["error"]
    st, err = _asgi("POST", "/evolve/final", json.dumps({**body, "evolution": {"fc1": 3}}).encode(),
                    extra_headers=[(b"accept-language", b"ru")])
    assert st == 422 and err["detail"] == "лучшая копия эволюции: в этом проекте нет настройки 'fc1'", err
    print(f"[stage35] the final check over HTTP (= one call, {len(one['contenders'])} contestants × 3 seeds), stopped "
          f"after {n} networks when the reader left; mistakes told before training, in Russian too")


# ---------------------------------------------------------------------------
# Stage 36.1 — train in Google Colab: the notebook in colab/ trains a task file
# that the editor's Colab button saves, with this very package (cloned there).
# ---------------------------------------------------------------------------

_BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_COLAB_NB = os.path.join(os.path.dirname(_BACKEND_DIR), "colab", "ml_constructor.ipynb")
_COLAB_GRAPH = {
    "nodes": [
        {"id": "in", "type": "Input", "params": {"shape": [8]}},
        {"id": "fc1", "type": "Linear", "params": {"out_features": 16}},
        {"id": "act", "type": "ReLU", "params": {}},
        {"id": "fc2", "type": "Linear", "params": {"out_features": 3}},
        {"id": "out", "type": "Output", "params": {}},
    ],
    "edges": [["in", "fc1"], ["fc1", "act"], ["act", "fc2"], ["fc2", "out"]],
    "train": {"epochs": 2, "samples": 160, "num_classes": 3, "batch_size": 32, "seed": 1},
}


def _colab_task(lang: str = "ru", **train) -> dict:
    spec = json.loads(json.dumps(_COLAB_GRAPH))
    spec["train"].update(train)
    return {"format": "mlconstructor.colab", "version": 1, "name": "Проверка Colab / check", "lang": lang, "spec": spec}


def _run_colab_notebook(task: dict, cells: int | None = None) -> tuple[dict, str, str]:
    """Run the notebook's code cells in order — what Colab's Run all does — on a task file,
    with this backend instead of a fresh clone and the files written to a throwaway folder."""
    import contextlib

    with open(_COLAB_NB, encoding="utf-8") as f:
        nb = json.load(f)
    sources = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"][:cells]
    tmp = tempfile.mkdtemp(prefix="mlc-colab-")
    path = os.path.join(tmp, "task.colab.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(task, f, ensure_ascii=False)
    keys = ("MLC_COLAB_BACKEND", "MLC_COLAB_TASK", "MLC_COLAB_DEVICE", "MPLBACKEND")
    saved_env, cwd = {k: os.environ.get(k) for k in keys}, os.getcwd()
    # the CPU: in Colab the notebook takes the GPU it is given, here it must not touch this machine's one
    os.environ.update(MLC_COLAB_BACKEND=_BACKEND_DIR, MLC_COLAB_TASK=path, MLC_COLAB_DEVICE="cpu", MPLBACKEND="Agg")
    ns: dict = {"__name__": "__main__"}
    buf = io.StringIO()
    os.chdir(tmp)
    try:
        with contextlib.redirect_stdout(buf):
            for i, src in enumerate(sources, 1):
                exec(compile(src, f"<colab cell {i}>", "exec"), ns)
    finally:
        os.chdir(cwd)
        for k, v in saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    return ns, buf.getvalue(), tmp


def test_colab_notebook_shape():
    with open(_COLAB_NB, encoding="utf-8") as f:
        nb = json.load(f)
    assert nb["nbformat"] == 4 and nb["metadata"]["accelerator"] == "GPU", nb["metadata"]
    kinds = [c["cell_type"] for c in nb["cells"]]
    assert kinds == ["markdown"] + ["code"] * 6, kinds
    code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    assert all(src.startswith("# @title ") for src in code)  # each a titled form cell in Colab
    assert 'REPO = "https://github.com/chaboss-work/ml-constructor"' in code[0]
    assert 'DEVICE = os.environ.get("MLC_COLAB_DEVICE", "auto")' in code[0]  # Colab's GPU by default
    assert '"device": DEVICE' in code[1]
    assert all(c.get("outputs") == [] for c in nb["cells"] if c["cell_type"] == "code")  # shipped clean
    intro = "".join(nb["cells"][0]["source"])
    assert "Выполнить все" in intro and "Run all" in intro and ".colab.json" in intro
    print("[colab] the notebook: an intro and six titled form cells, shipped without outputs")


def test_colab_notebook_trains_a_task_file():
    from mlconstructor.weights import data_key, fit_state_dict, read_weights

    ns, out, tmp = _run_colab_notebook(_colab_task("ru", init_run="0123456789abcdef"))
    assert "Стартовые веса проекта остались на вашем компьютере" in out, out
    assert ns["spec"].train.init_run is None and ns["spec"].train.device == "cpu" and not ns["spec"].train.resume
    assert "эпоха 1/2" in out and "эпоха 2/2" in out and "точность" in out, out
    assert "Итоговый тест: точность" in out and "строках, которых сеть не видела" in out, out
    stem = "Проверка-Colab-check"
    weights, code = os.path.join(tmp, stem + ".weights.pt"), os.path.join(tmp, stem + ".py")
    assert os.path.isfile(weights) and os.path.isfile(code), os.listdir(tmp)
    # the weights load back into the constructor: its own format, the same graph, the same data and split
    with open(weights, "rb") as f:
        payload = read_weights(f.read())
    model, build = mlc.build_model(ns["spec"])
    _mapped, how = fit_state_dict(model, payload["state_dict"])
    assert how == "names", how
    assert payload["data"] == data_key(ns["spec"].train, tuple(build.layers[0].out_shape), 3)
    with open(code, encoding="utf-8") as f:
        src = f.read()
    compile(src, code, "exec")
    assert "mlconstructor" not in src  # plain PyTorch, as the editor's export
    print(f"[colab] a task file trains in the notebook, the weights load back: {out.strip().splitlines()[-1]}")


def test_colab_notebook_speaks_the_task_language_and_refuses_other_files():
    _ns, out, _tmp = _run_colab_notebook(_colab_task("en"))
    assert "epoch 2/2" in out and "Final test: accuracy" in out and "эпоха" not in out, out
    project = {"format": "mlconstructor.project", "version": 3, "graph": _COLAB_GRAPH}
    try:
        _run_colab_notebook(project, cells=2)
        raise AssertionError("a project file passed for a task file")
    except AssertionError:
        raise
    except Exception as exc:  # the notebook's Stop: Colab shows its words, without a traceback
        assert type(exc).__name__ == "Stop", repr(exc)
        assert "Это не файл задания" in str(exc) and "Not a task file" in str(exc), exc
        assert exc._render_traceback_() == [f"⛔ {exc}"]
    print("[colab] English when the editor speaks English; a project file is told apart from a task file")

# --------------------------------------------------------------------------- #
# Stage 36.2 — the editor without a server (the static site on the store)
# --------------------------------------------------------------------------- #
_OFFLINE_SHAPES = ([16], [8, 16], [3, 32, 32], [1, 28, 28], [4, 8, 8, 8])


def _offline_variations() -> list[tuple[str, GraphSpec]]:
    """Graphs with settings off the defaults: strides and paddings, every connection transform, merges, blocks,
    the switches of the LLM layers, a tied head, data and training settings — what the editor's own checks
    must work out exactly as the backend does."""
    I = lambda shape, nid="in": (nid, "Input", {"shape": shape})  # noqa: E731
    out = [("out", "Output", {})]
    chain = lambda *layers: [[a, b] for a, b in zip(["in", *[l[0] for l in layers]], [l[0] for l in layers] + ["out"])]  # noqa: E731
    v: list[tuple[str, GraphSpec]] = []

    def line(name, shape, *layers, train=None, settings=None, any_shape=False):
        o = [("out", "Output", {"any_shape": True})] if any_shape else out
        v.append((name, _g([I(shape), *layers, *o], chain(*layers), train, settings)))

    line("conv_stride_pad", [3, 32, 32], ("c", "Conv2d", {"out_channels": 8, "kernel_size": 5, "stride": 2, "padding": 2}),
         ("p", "MaxPool2d", {"kernel_size": 3, "stride": 1, "padding": 1}), ("f", "Flatten", {}), ("fc", "Linear", {"out_features": 10}))
    line("conv_transpose", [4, 8, 8], ("t", "ConvTranspose2d", {"out_channels": 2, "kernel_size": 3, "stride": 2, "padding": 1}),
         any_shape=True)
    line("pools", [3, 16, 16], ("a", "AvgPool2d", {"kernel_size": 2, "stride": 2}),
         ("g", "AdaptiveAvgPool2d", {"output_size": [2, 3]}), ("fc", "Linear", {"out_features": 10}))
    line("norms", [8, 4, 4], ("gn", "GroupNorm", {"num_groups": 4}), ("bn", "BatchNorm2d", {}),
         ("ln", "LayerNorm", {"eps": 1e-3}), ("fc", "Linear", {"out_features": 10}))
    line("norm_sequence", [8, 16], ("b1", "BatchNorm1d", {}), ("ln", "LayerNorm", {"last_axis": True}),
         ("fc", "Linear", {"out_features": 4, "per_token": True}))
    line("lstm_gru", [12], ("e", "Embedding", {"num_embeddings": 100, "embedding_dim": 24}),
         ("l", "LSTM", {"hidden_size": 32, "num_layers": 2, "return_sequence": True}), ("g", "GRU", {"hidden_size": 16}),
         ("fc", "Linear", {"out_features": 10}))
    line("rnn_relu", [6, 5], ("r", "RNN", {"hidden_size": 7, "nonlinearity": "relu", "num_layers": 3}))
    line("rnn_bad", [6, 5], ("r", "RNN", {"nonlinearity": "sigmoid"}))
    line("attention", [10, 32], ("pe", "PositionalEncoding", {"max_len": 4}), ("m", "MultiheadAttention", {"num_heads": 8}),
         ("t", "TransformerEncoderLayer", {"nhead": 8, "dim_feedforward": 64, "activation": "gelu"}))
    line("attention_heads", [10, 30], ("m", "MultiheadAttention", {"num_heads": 4}))
    line("transformer_bad_act", [10, 32], ("t", "TransformerEncoderLayer", {"activation": "tanh"}))
    line("gqa_switches", [12, 64], ("a", "GQAttention", {"heads": 8, "kv_heads": 2, "qk_norm": True, "bias": True,
                                                          "post_norm": True}), ("m", "GatedMLP", {"hidden": 96, "activation": "gelu", "post_norm": True}),
         any_shape=True)
    line("gqa_head_dim", [12, 60], ("a", "GQAttention", {"heads": 4, "kv_heads": 4, "head_dim": 16}), any_shape=True)
    line("gqa_bad", [12, 60], ("a", "GQAttention", {"heads": 8, "kv_heads": 3}), any_shape=True)
    line("gqa_odd_head", [12, 60], ("a", "GQAttention", {"heads": 4, "kv_heads": 2, "head_dim": 15}), any_shape=True)
    line("mla", [9, 48], ("a", "LatentAttention", {"q_lora_rank": 0, "kv_lora_rank": 12, "qk_rope_dim": 4}), any_shape=True)
    line("mla_odd", [9, 48], ("a", "LatentAttention", {"qk_rope_dim": 5}), any_shape=True)
    line("moe_sigmoid", [9, 48], ("m", "MoE", {"experts": 4, "top_k": 2, "shared_experts": 1, "router": "sigmoid"}),
         any_shape=True)
    line("moe_bad", [9, 48], ("m", "MoE", {"experts": 2, "top_k": 3}), any_shape=True)
    v.append(("tied_head", _g([I([16]), ("e", "Embedding", {"num_embeddings": 50, "embedding_dim": 32}),
                               ("n", "RMSNorm", {}), ("h", "LMHead", {"vocab": 50, "tie_embedding": True}),
                               ("out", "Output", {"per_token": True})],
                              [["in", "e"], ["e", "n"], ["n", "h"], ["h", "out"]], {"dataset": "text", "text": "abc " * 200})))
    v.append(("tied_head_size", _g([I([16]), ("e", "Embedding", {"num_embeddings": 40, "embedding_dim": 32}),
                                    ("h", "LMHead", {"vocab": 50, "tie_embedding": True}), ("out", "Output", {"per_token": True})],
                                   [["in", "e"], ["e", "h"], ["h", "out"]])))
    line("repeat_mlp", [16], ("b", "Repeat", {"repeat": 3, "layers": [{"type": "Linear", "params": {"out_features": 32}},
                                                                         {"type": "ReLU", "params": {}}]}),
         ("fc", "Linear", {"out_features": 10}))
    line("repeat_llm", [8, 32], ("b", "Repeat", {"repeat": 2, "layers": [{"type": "GQAttention", "params": {"heads": 4, "kv_heads": 1}},
                                                                            {"type": "MoE", "params": {"experts": 3, "top_k": 1}}]}),
         any_shape=True)
    line("repeat_inner_error", [8, 30], ("b", "Repeat", {"repeat": 2, "layers": [{"type": "MultiheadAttention", "params": {"num_heads": 4}}]}),
         any_shape=True)
    v.append(("residual_add", _g([I([16]), ("a", "Linear", {"out_features": 16}), ("r", "ReLU", {}), ("s", "Add", {}),
                                  ("fc", "Linear", {"out_features": 10}), *out],
                                 [["in", "a"], ["a", "r"], ["r", "s"], ["in", "s"], ["s", "fc"], ["fc", "out"]])))
    v.append(("add_reshape_project", _g([I([4, 4]), ("a", "Linear", {"out_features": 16}), ("b", "Linear", {"out_features": 8}),
                                         ("s", "Add", {}), ("fc", "Linear", {"out_features": 10}), *out],
                                        [["in", "a"], ["in", "b"], ["a", "s"], ["b", "s"], ["in", "s"], ["s", "fc"], ["fc", "out"]])))
    v.append(("concat_dims", _g([I([4, 6]), ("a", "Linear", {"out_features": 3, "per_token": True}), ("c", "Concat", {"dim": 1}),
                                 ("c0", "Concat", {"dim": 0}), *out],
                                [["in", "a"], ["in", "c"], ["a", "c"], ["c", "c0"], ["in", "c0"], ["c0", "out"]])))
    v.append(("concat_bad_dim", _g([I([4, 6]), ("a", "Linear", {"out_features": 3, "per_token": True}), ("c", "Concat", {"dim": 0}), *out],
                                   [["in", "a"], ["in", "c"], ["a", "c"], ["c", "out"]])))
    for kind, params, shape, nxt in [
        ("flatten", {}, [2, 3, 4], ("fc", "Linear", {"out_features": 5})),
        ("global_pool", {"mode": "max"}, [3, 8, 8], ("fc", "Linear", {"out_features": 5})),
        ("seq_pool", {"mode": "mean"}, [6, 10], ("fc", "Linear", {"out_features": 5})),
        ("to_image", {"channels": 2, "height": 4, "width": 4}, [32], ("c", "Conv2d", {"out_channels": 3})),
        ("to_sequence", {"length": 4}, [32], ("l", "LSTM", {"hidden_size": 6})),
        ("to_sequence", {"length": 3}, [32], ("l", "LSTM", {"hidden_size": 6})),
        ("image_to_sequence", {"mode": "patches", "patch": 4}, [3, 16, 16], ("l", "GRU", {"hidden_size": 6})),
        ("image_to_sequence", {"mode": "columns"}, [3, 16, 12], ("l", "GRU", {"hidden_size": 6})),
        ("reshape", {"shape": [4, 8]}, [32], ("l", "LSTM", {"hidden_size": 6})),
        ("reshape", {"shape": "2x16"}, [32], ("l", "LSTM", {"hidden_size": 6})),
        ("project", {"shape": [12]}, [32], ("fc", "Linear", {"out_features": 5})),
        ("project", {"shape": [6, 5, 5]}, [3, 8, 8], ("c", "Conv2d", {"out_channels": 3})),
        ("project", {"shape": [2, 5]}, [4, 3], ("l", "GRU", {"hidden_size": 6})),
        ("bogus", {}, [32], ("fc", "Linear", {"out_features": 5})),
    ]:
        settings = [{"source": "in", "target": nxt[0], "transform": kind, "params": params}]
        line(f"edge_{kind}_{'x'.join(map(str, shape))}_{len(v)}", shape, nxt, settings=settings)
    line("dropout_high", [16], ("d", "Dropout", {"p": 0.9}), ("fc", "Linear", {"out_features": 10}))
    line("linear_per_token", [8, 16], ("fc", "Linear", {"out_features": 4, "per_token": True, "bias": False}),
         ("s", "Softmax", {"dim": 0}))
    line("mnist_ok", [1, 28, 28], ("c", "Conv2d", {"out_channels": 4}), ("f", "Flatten", {}), ("fc", "Linear", {"out_features": 10}),
         train={"dataset": "mnist", "epochs": 3})
    line("cifar_wrong", [1, 28, 28], ("f", "Flatten", {}), ("fc", "Linear", {"out_features": 10}), train={"dataset": "cifar10"})
    line("custom_rows", [3], ("fc", "Linear", {"out_features": 2}),
         train={"dataset": "custom", "custom_rows": [[0.1, 0.2, 0.3, 0], [1, 2, 3, 1], [0.5, 0.5, 0.5, 1]]})
    line("tokens_ok", [12], ("e", "Embedding", {"num_embeddings": 64, "embedding_dim": 16}), ("f", "Flatten", {}),
         ("fc", "Linear", {"out_features": 64}), train={"dataset": "tokens"})
    line("lr_batch", [16], ("fc", "Linear", {"out_features": 10}),
         train={"lr": 5.0, "batch_size": 512, "samples": 200, "optimizer": "sgd"})
    line("big_model", [4096], ("fc", "Linear", {"out_features": 4096}), ("fc2", "Linear", {"out_features": 4096}),
         ("r", "ReLU", {}), ("fc3", "Linear", {"out_features": 10}))
    line("reconstruction", [1, 8, 8], ("c", "Conv2d", {"out_channels": 1, "padding": 1}), ("s", "Sigmoid", {}), any_shape=True)
    line("formula_weights", [8], ("f", "Formula", {"formula": "tanh(W @ x)", "weights": [{"name": "W", "shape": ["out", "in"]}], "out": 4}),
         ("fc", "Linear", {"out_features": 10}))
    line("formula_dead", [8], ("f", "Formula", {"formula": "step(x)"}), ("fc", "Linear", {"out_features": 10}))
    line("bad_param_text", [16], ("fc", "Linear", {"out_features": "many"}))
    line("input_bad_shape", [0, 4], ("fc", "Linear", {"out_features": 3}))
    # 36.3 — free inputs fed with the network's own data (the author's graph, 21.12), and a U-Net with its latent only
    v.append(("free_inputs_from_data", _g(
        [I([3, 32, 32]), ("cross", "CrossAttentionBlock", {"heads": 8}), ("fc1", "Linear", {"out_features": 128}),
         ("act1", "ReLU", {}), ("drop", "Dropout", {"p": 0.1}), ("fc2", "Linear", {"out_features": 64}),
         ("flux", "DoubleStreamBlock", {"heads": 2, "head_dim": 16, "axes": [4, 6, 6], "txt_len": 8}),
         ("out", "Output", {"any_shape": True})],
        [["in", "cross"], ["in", "fc1"], ["fc1", "act1"], ["act1", "drop"], ["drop", "fc2"], ["cross", "flux"],
         ["flux", "out"]])))
    v.append(("free_inputs_next", _g(
        [I([3, 32, 32]), ("cross", "CrossAttentionBlock", {"heads": 8}), ("fc1", "Linear", {"out_features": 128}),
         ("flux", "DoubleStreamBlock", {"heads": 2, "head_dim": 16, "axes": [4, 6, 6], "txt_len": 8}),
         ("out", "Output", {"any_shape": True})],
        [["in", "cross"], ["in", "fc1"], ["fc1", "cross"], ["cross", "flux"], ["flux", "out"]],
        settings=[{"source": "fc1", "target": "cross", "transform": "to_sequence", "params": {"length": 1}}])))
    v.append(("free_inputs_unet", _g(
        [I([4, 8, 8]), ("unet", "UNet2D", {"block_channels": [32, 64], "layers_per_block": 1, "attention_levels": [0, 1],
                                           "heads": 4, "groups": 8, "out_channels": 4}), ("out", "Output", {"any_shape": True})],
        [["in", "unet"], ["unet", "out"]])))
    return v


def _offline_problem(p) -> dict:
    """A problem as the cases keep it: its title, why and category are the catalogue's (checked apart)."""
    d = p.model_dump(mode="json")
    for k in ("title", "why", "category"):
        d.pop(k, None)
    return d


def _offline_spec(spec: GraphSpec) -> dict:
    """The graph as the editor sends it: nodes, connections and their settings, the training settings that
    differ from the defaults."""
    defaults = TrainSpec().model_dump(mode="json")
    train = {k: v for k, v in spec.train.model_dump(mode="json").items() if defaults.get(k) != v}
    return {"nodes": [n.model_dump(mode="json") for n in spec.nodes], "edges": [list(e) for e in spec.edges],
            "edge_settings": [s.model_dump(mode="json") for s in spec.edge_settings], "train": train}


def _offline_canonical(v):
    """A JSON value written one way by Python and by TypeScript: whole floats as integers (JavaScript has one
    kind of number), then sorted keys, no spaces."""
    if isinstance(v, float) and v.is_integer():
        return int(v)
    if isinstance(v, dict):
        return {k: _offline_canonical(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_offline_canonical(x) for x in v]
    return v


def _offline_digest(answer: dict) -> str:
    """A short fingerprint of an answer (the connection inspector's are long: the cases keep only this)."""
    import hashlib

    text = json.dumps(_offline_canonical(answer), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


def _offline_cases(full: bool = False) -> list[dict]:
    """The cases the editor's own checks (core/offline) are tested against: the library, every layer on five
    inputs, the broken graphs (in both languages) and the variations — with the backend's diagnosis of each,
    its smart adapters and its connection inspector for every edge (``full``: the inspector's whole answers,
    else their fingerprints)."""
    from mlconstructor.i18n import language

    cases: list[dict] = []

    def answer_of(call) -> dict:
        """What a request answers: its result, or the error a 422 (or a 500) would tell."""
        try:
            result = call()
        except Exception as exc:  # noqa: BLE001 - the case keeps what went wrong, the editor's checks must say the same
            return {"error": type(exc).__name__, "message": str(exc)}
        if isinstance(result, list):
            return {"result": [r.model_dump(mode="json") for r in result]}
        return {"result": result.model_dump(mode="json")}

    def add(name: str, spec: GraphSpec, langs=("en",)) -> None:
        for lang in langs:
            with language(lang):
                d = mlc.diagnose(spec)
                # the smart adapters (/suggest) and the connection inspector (/connections/options) of every edge
                suggest = answer_of(lambda: mlc.suggest_for_graph(spec))
                connections = {f"{s}->{t}": answer_of(lambda s=s, t=t: mlc.connection_options(spec, s, t))
                               for s, t in spec.edges}
            if not full:
                connections = {k: _offline_digest(v) for k, v in connections.items()}
            answer = d.model_dump(mode="json")
            answer["problems"] = [_offline_problem(p) for p in d.problems]
            answer["warnings"] = [_offline_problem(p) for p in d.warnings]
            answer["train_issue"] = _offline_problem(d.train_issue) if d.train_issue else None
            cases.append({"name": name, "lang": lang, "spec": _offline_spec(spec), "diagnose": answer,
                          "suggest": suggest, "connections": connections})

    for a in list_architectures():
        add(f"library:{a.id}", get_architecture(a.id))
    for t in mlc.LAYER_REGISTRY:
        if t in ("Input", "Output"):
            continue
        for shape in _OFFLINE_SHAPES:
            add(f"layer:{t}:{'x'.join(map(str, shape))}",
                _g([("in", "Input", {"shape": list(shape)}), ("l", t, {}), ("out", "Output", {})], [["in", "l"], ["l", "out"]]))
    for name in BROKEN_GRAPHS:
        add(f"broken:{name}", _broken(name), langs=("en", "ru"))
    for name, spec in _offline_variations():
        add(f"variation:{name}", spec)
    return cases


def _offline_bake():
    import importlib.util

    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools", "offline_bake.py")
    spec = importlib.util.spec_from_file_location("offline_bake", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_offline_files_are_the_backends():
    """Stage 36.2 — the site on the store has no server: the editor works out shapes, parameter counts and
    problems itself, with the catalogues, the library and the backend's Russian texts baked into JSON
    (tools/offline_bake.py), and is tested against the backend's own answers (offline-cases.json). Both are
    the backend's as it is now: a change here without rewriting them fails."""
    bake = _offline_bake()
    stale = bake.stale()
    assert not stale, f"out of date (python tools/offline_bake.py rewrites them): {stale}"
    with open(bake.CASES_PATH, encoding="utf-8") as f:
        cases = json.load(f)
    names = {c["name"].split(":")[0] for c in cases}
    assert names == {"library", "layer", "broken", "variation"}, names
    assert sum(c["lang"] == "ru" for c in cases) == len(BROKEN_GRAPHS)
    codes = {p["code"] for c in cases for p in c["diagnose"]["problems"] + c["diagnose"]["warnings"]}
    assert len(codes) >= 50, sorted(codes)
    print(f"[stage36] the static editor's files are the backend's ({len(cases)} cases, {len(codes)} codes)")


if __name__ == "__main__":
    test_layer_catalog()
    test_build_summary_shapes()
    test_train_loss_drops()
    test_shape_error_is_clear()
    test_block_repeat()
    test_branch_add_builds_and_trains()
    test_concat_merge()
    test_merge_needs_two_inputs()
    test_layer_without_input_says_how_to_connect()
    test_stage2_layers()
    test_conv_transpose_upsamples()
    test_lstm_sequence_trains()
    test_embedding_lstm_classifier_trains()
    test_gru_return_sequence_then_flatten()
    test_rnn_relu_and_bad_nonlinearity()
    test_embedding_needs_1d_sequence()
    test_multihead_attention_shape()
    test_transformer_encoder_trains()
    test_embedding_transformer_classifier_builds()
    test_attention_head_divisibility()
    test_suggest_flatten_for_conv_to_linear()
    test_apply_adapter_makes_graph_build()
    test_suggest_empty_for_valid_graph()
    test_suggest_flatten_for_sequence_to_linear()
    test_repeat_block_builds_and_trains()
    test_repeat_block_shape_changes_each_stamp()
    test_empty_block_rejected()
    test_block_rejects_inner_io_node()
    test_architecture_catalog()
    test_architecture_nodes_are_editable_layers()
    test_architectures_build_with_expected_shapes()
    test_each_architecture_trains()
    test_dataset_catalog()
    test_datasets_generate_valid_tensors()
    test_trainer_reports_accuracy_curve()
    test_shells_dataset_trains()
    test_data_preview_is_the_training_data()
    test_export_is_standalone_and_equivalent()
    test_export_file_trains_end_to_end()
    test_custom_dataset_in_catalog()
    test_custom_dataset_trains_on_your_rows()
    test_custom_dataset_validation()
    test_custom_data_preview_echoes_your_rows()
    test_export_custom_embeds_your_data()
    test_export_saves_state_dict_and_onnx()
    test_real_datasets_in_catalog()
    test_real_dataset_shape_validation()
    test_train_iter_streams_events()
    test_checkpoint_save_and_resume()
    test_device_default_cpu_and_cuda_optin()
    test_probe_runs_on_the_model_device()
    test_project_round_trip_is_exact()
    test_project_opens_a_bare_graph_spec()
    test_project_warnings_and_repairs()
    test_project_rejects_bad_files()
    test_server_project_store()
    test_project_http_endpoints()
    test_screenshot_graph_builds_and_trains()
    test_connection_auto_choices()
    test_every_transform_matches_its_module()
    test_connection_choice_and_clear_errors()
    test_merge_inputs_are_matched_automatically()
    test_architectures_unchanged_by_connections()
    test_export_reproduces_connections_exactly()
    test_connection_options_for_the_inspector()
    test_project_format_2_keeps_connection_settings()
    test_connection_http_endpoints()
    test_split_is_stratified_deterministic_and_safe()
    test_blobs_generalises_to_held_out_rows()
    test_inseparable_data_keeps_an_error()
    test_overfitting_shows_on_held_out_rows()
    test_validation_off_is_the_original_loop()
    test_tiny_custom_sets_fall_back_clearly()
    test_stream_and_checkpoint_use_validation()
    test_preview_and_export_share_the_split()
    test_stage15_http()
    test_same_seed_same_weights_and_numbers()
    test_three_part_split_keeps_its_guarantees()
    test_weights_download_upload_and_test()
    test_final_test_reports_honestly()
    test_exported_script_runs_app_weights()
    test_uploads_are_checked_and_safe()
    test_training_starts_from_saved_weights()
    test_runs_are_pruned()
    test_stage16_http()
    test_flagship_real_sizes_match_hugging_face()
    test_flagship_minis_train_on_next_token()
    test_flagship_minis_export_exactly()
    test_llm_layers_behave_and_explain()
    test_real_scale_is_inspect_only()
    test_next_token_dataset()
    test_stage17_http()
    test_text_vocab_and_windows()
    test_text_split_keeps_blocks_whole()
    test_your_gpt_learns_and_writes()
    test_text_export_writes_like_the_app()
    test_text_errors_are_clear()
    test_stage18_http()
    test_meta_builds_take_turns()
    test_hidden_gpus_stay_unused_and_never_crash()
    test_vision_real_sizes_match_published()
    test_vision_minis_run_once()
    test_vision_minis_export_exactly()
    test_ported_layers_wire_and_explain()
    test_new_generic_layers()
    test_generative_blocks_behave()
    test_vit_mini_trains()
    test_stage19_http()
    test_task_is_chosen_from_the_graph()
    test_generative_math()
    test_vae_learns_and_draws()
    test_diffusion_learns_and_draws()
    test_generative_export_trains_like_the_app()
    test_mnist_export_reads_the_same_digits()
    test_stage20_http()
    test_every_broken_graph_is_explained_and_repaired()
    test_every_code_is_explained_with_a_fix()
    test_every_error_carries_a_code()
    test_fixes_match_the_editor()
    test_library_is_free_of_problems_and_quick_to_check()
    test_diagnosis_reports_everything_at_once()
    test_stage21_http()
    test_stream_says_how_many_steps()
    test_result_says_how_long_training_took()
    test_every_layer_has_a_family_and_a_colour()
    test_stage22_http()
    test_catalog_names_each_layers_inputs()
    test_switched_off_layer_stays_off_in_a_project()
    test_stage23_http()
    test_russian_table_is_complete()
    test_layer_messages_go_through_the_translation()
    test_backend_speaks_russian()
    test_language_follows_the_request()
    test_numbers_agree_in_russian()
    test_predict_matches_the_offline_result()
    test_pictures_are_made_like_the_training_ones()
    test_predict_explains_what_does_not_fit()
    test_layers_are_watched_while_training()
    test_gradients_that_vanish_or_explode_are_told()
    test_early_stopping_keeps_the_best_epoch()
    test_inspect_tells_what_is_confused()
    test_activations_show_every_convolution()
    test_inside_views_work_for_the_library_on_mnist_and_cifar10()
    test_columns_are_described_by_their_type()
    test_table_cases_match_the_editor()
    test_every_dataset_is_a_table()
    test_table_pages_filters_and_search()
    test_your_data_split_preview()
    test_projects_keep_your_data_as_a_table()
    test_stage27_http()
    test_default_wiring_follows_stage_9()
    test_wiring_makes_numbers_from_the_training_rows()
    test_wiring_mistakes_are_told_with_codes()
    test_a_wired_table_trains_both_ways()
    test_try_and_test_a_wired_run()
    test_live_check_fixes_a_wired_table()
    test_a_number_is_split_by_its_quantiles()
    test_preview_and_export_of_a_wired_table()
    test_stage28_http_and_projects()
    test_bpe_learns_words_and_pieces_from_the_text()
    test_top_k_and_top_p_draw_from_the_likeliest()
    test_text_windows_by_tokens()
    test_your_gpt_reads_and_writes_bpe()
    test_bpe_export_writes_like_the_app()
    test_documents_become_text()
    test_candle_columns_and_moments_are_read_as_exported()
    test_candle_series_sorts_and_leaves_out_what_is_no_candle()
    test_candle_gaps_and_the_windows_across_them()
    test_candle_features_and_labels_never_look_ahead()
    test_candle_split_keeps_time_order_and_purges_the_horizon()
    test_candle_scaling_looks_at_training_windows_only()
    test_candles_train_and_predict_the_held_out_period()
    test_candles_mistakes_are_told()
    test_candles_http_and_projects()
    test_candles_export_builds_the_same_windows()
    test_formula_cases_match_the_editor()
    test_formulas_are_read_never_run()
    test_formula_values_slopes_and_parents()
    test_formula_checks_tell_what_breaks()
    test_a_formula_layer_trains_and_exports()
    test_formula_mistakes_are_told()
    test_formula_http_and_projects()
    test_every_layer_has_a_hint()
    test_every_optimizer_is_its_torch_class_and_descends()
    test_optimizers_train_export_and_are_told()
    test_lbfgs_cannot_train_a_generative_network()
    test_moe_balances_its_experts()
    test_stage39_wiring_checks()
    test_patches_that_are_not_a_square_are_put_together()
    test_no_layer_leaves_you_without_a_button()
    test_a_slope_of_its_own_trains_what_the_true_one_cannot()
    test_a_layer_with_weights_trains_and_exports()
    test_weights_shapes_and_slopes_are_told()
    test_formula_http_stage32()
    test_a_saved_block_comes_back_as_one_layer()
    test_growing_catalog()
    test_gng_covers_a_ring()
    test_soinn_finds_the_clusters_through_noise()
    test_evolution_improves_its_fitness()
    test_growth_limits_are_told()
    test_growth_replays_streams_and_exports()
    test_growing_on_project_data()
    test_growing_node_outputs()
    test_growing_node_phases()
    test_an_encoder_a_growing_network_and_a_classifier_train_and_export()
    test_a_missing_input_goes_where_it_fits()
    test_a_free_input_takes_the_networks_own_data()
    test_a_built_in_dataset_copied_as_your_table_and_grown_on_chosen_columns()
    test_measuring_reads_the_rows_in_slices()
    test_hybrids_knobs_and_their_changes()
    test_hybrids_search_journal_lineage_and_repeat()
    test_hybrids_never_read_the_test_rows()
    test_hybrids_http_stream_stop_and_mistakes()
    test_hybrids_final_check_trains_anew_on_new_seeds()
    test_hybrids_final_verdicts()
    test_hybrids_final_http_stop_and_mistakes()
    test_colab_notebook_shape()
    test_colab_notebook_trains_a_task_file()
    test_colab_notebook_speaks_the_task_language_and_refuses_other_files()
    print(
        "\nALL CHECKS PASSED (v1 + Stage 1 + Stage 2 + Stage 3 + Stage 4 + Stage 5 + Stage 6 "
        "+ Stage 7 + Stage 8 + Stage 9 + Stage 10 offline + Stage 11 + Stage 12 + Stage 13 + Stage 14 "
        "+ Stage 15 + Stage 16 + Stage 17 + Stage 18 + Stage 19 + Stage 20 + Stage 21 + Stage 22 + Stage 23 + Stage 24 + Stage 25 + Stage 26 + Stage 27 + Stage 28 + Stage 29 + Stage 30 + Stage 31 + Stage 32 + Stage 33 + Stage 34 + Stage 35 + Stage 36)"
    )

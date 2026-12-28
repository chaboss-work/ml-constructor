# ML Constructor — Project Description & Roadmap

*A visual IDE for building neural networks — "ComfyUI for neural nets."*

[English](ROADMAP.md) · Русская версия — в конце файла / Russian version at the bottom.

---

## What it is

ML Constructor turns building a neural network into a **node-graph on a canvas**.
You drag layer blocks (Input, Conv2d, Linear, attention, …), wire them into an
architecture, press **Train**, and a **PyTorch backend** assembles the graph into
a real `torch.nn.Module`, trains it, and streams the result back to the page — no
code required.

It is a **standalone, self-hostable, source-available project** (PolyForm
Noncommercial). Anyone can clone it and stand it up from the README.

### Why it exists

Designing and experimenting with architectures usually means writing boilerplate
`nn.Module` code, re-deriving tensor shapes by hand, and restarting on every tweak.
ML Constructor makes the architecture **visual, inspectable and runnable**:

* **See the shapes.** Every connection is validated and tensor shapes are inferred
  and shown on each node *before* training — no more guessing `in_features`.
* **Build, don't boilerplate.** The graph *is* the model; the backend compiles it.
* **Learn by doing.** Great for teaching, prototyping and sharing architectures.

### How it's built

* **Backend** — Python, **FastAPI + PyTorch**. One class per layer, self-registering
  into a catalogue; "mother" classes compose layers into blocks (with repeats); a
  builder compiles the graph spec into an `nn.Module`; a trainer runs it.
* **Frontend** — **Angular 22 + Ionic 9**, a lightweight custom SVG node editor
  (signals, zoneless). The palette is generated from the backend's `/layers`.
* **Contract** — a single JSON graph spec is the whole UI⇄backend API.

### Architecture at a glance

```
 ┌──────────────┐     graph spec (JSON)      ┌─────────────────────────────┐
 │  Node editor │  ───────────────────────▶  │  FastAPI backend (PyTorch)  │
 │ (Angular 22  │   /layers /build /train    │  spec → nn.Module → train   │
 │  / Ionic 9)  │  ◀───────────────────────  │  shape inference, DAG build │
 └──────────────┘   shapes / loss / accuracy └─────────────────────────────┘
```

---

## Development roadmap

Development proceeds in **stages**. Each finished stage is a self-contained,
demoable increment — documented, tested, deployed to the live app, published to
GitHub, and turned into a narrated video on the project's channels.

### Stage 0 — v1 thin slice · **DONE (2026-11-15)**
The whole pipeline end-to-end: node editor → PyTorch → train → result on the page.
9 layers (Input, Conv2d, BatchNorm2d, Flatten, Linear, ReLU, Sigmoid, Tanh, Output),
single linear chain, shape inference, synthetic-data training. Live demo reached
accuracy 1.000. Hosted on the machine and linked from the dashboard.

### Stage 1 — Branching & merges (DAG) · **DONE (2026-11-17)**
Move from a single chain to a **directed acyclic graph**: a node's output can fan
out to several nodes, and **merge nodes** (`Add`, `Concat`) combine several inputs.
Enables skip/residual connections, parallel paths and multi-branch designs. The
editor supports branches and guides merges; the builder compiles arbitrary DAGs
with shape propagation through the merges.

### Stage 2 — Richer layer catalogue · **DONE (2026-11-17)**
Dropout; pooling (MaxPool2d, AvgPool2d, AdaptiveAvgPool2d); more normalization
(BatchNorm1d, LayerNorm, GroupNorm); more activations (GELU, LeakyReLU, Softmax);
`ConvTranspose2d`. Fuller per-layer parameter control.

### Stage 3 — Sequence models · **DONE (2026-11-17)**
`Embedding`, `RNN`, `LSTM`, `GRU` on the `(L, F)` sequence convention
(`batch_first`). Embedding maps `(L,)` token ids to `(L, embedding_dim)`; the
recurrent layers map `(L, input_size)` to the last step `(hidden_size,)` or the
full sequence `(L, hidden_size)`. Build and train a small sequence model in the
editor (e.g. Input → Embedding → LSTM → Linear).

### Stage 4 — Attention & Transformers · **DONE (2026-11-17)**
`MultiheadAttention` (self-attention), `TransformerEncoderLayer`, sinusoidal
`PositionalEncoding` — all shape-preserving over the `(L, E)` convention — plus
`LayerNorm` from Stage 2. Enough to assemble and train a small transformer, e.g.
Input → Embedding → PositionalEncoding → TransformerEncoderLayer → Flatten → Linear.

### Stage 5 — Smart adapters · **DONE (2026-11-17)**
Shape reconciliation on connections: when a source shape doesn't fit the target,
the backend `/suggest` endpoint proposes an adapter node to insert — Flatten is
the first (it collapses a feature map or a sequence to a vector) — and the editor
shows the fix inline and inserts it on one click. Fewer manual Flattens; the
candidate framework is open for reshape / pooling / dtype adapters next.

### Stage 6 — Reusable blocks & repeats · **DONE (2026-11-17)**
A `Repeat` node holds an inner linear chain and stamps it **N×** (reusing the
`Block` mother class), behaving like any single-input layer — its output shape is
the chain applied N times and each stamp gets fresh parameters. The editor adds a
Block node with an inner-chain editor (add / remove / edit inner layers, set N).
"Edit the block once, stamp it many times."

### Stage 7 — Architecture library · **DONE (2026-11-18)**
A library of ready public architectures — **MLP**, **simple CNN**, **ResNet**
(whose skip connections are real `Add` merge nodes) and a **tiny GPT** (token
embedding + sinusoidal positional encoding + an N-deep stack of transformer blocks
expressed with the Stage 6 `Repeat` block) — served from `GET /architectures`. Pick
one and it drops onto the canvas as a full graph of **ordinary, editable nodes**:
every layer, every repeat, every skip is there to re-wire and tune — "start from a
known-good net, then make it your own." Each one builds and trains end to end.

### Stage 8 — Datasets, data preview & export · **DONE (2026-11-18)**
See the data, and take the model with you. A **dataset layer** feeds both the
trainer and a new **data preview** (`/data/preview`): a modal showing the exact
format — input shape, dtype, class count, sample count — and a few **real sample
rows** the model will train on (the headline "data modal"). A **dataset picker**
chooses the synthetic task (`blobs` — separable clusters; `shells` — a non-linear
radial boundary), the result now plots an **accuracy curve** per epoch next to the
loss, and one click **exports standalone PyTorch** (`/export/pytorch`): a real
`nn.Module` reconstructing the whole graph — branches, `Add`/`Concat` merges,
`Repeat` blocks and all — plus an optional training loop, depending on nothing but
torch. Verified end to end: every architecture exports to code that rebuilds to the
same parameters and output.

### Stage 9 — Bring your own data & model export · **DONE (2026-11-19)**
Train on your own data, and take the trained model out. A **custom dataset** lets you
**paste or upload** training rows (each row: its features, then a class label); the
backend parses and validates them against the graph (clear messages on a bad shape or
label), the **Data** modal previews exactly what you gave, and training runs on
precisely those rows. Export grew **more targets**: the generated, dependency-free
script now also saves the trained weights (`torch.save` → `model.pt`) and exports
**ONNX** (`model.onnx`, best-effort). Verified end to end — custom rows train to
accuracy 1.000, bad rows are rejected, and the exported file writes a real `state_dict`
and ONNX graph.

### Stage 10 — Built-in real datasets (MNIST / CIFAR-10) · **DONE (2026-11-19)**
Real datasets behind the same dataset contract, auto-downloaded from their official
sources (no torchvision) and cached locally: **MNIST** (28×28 digits) and
**CIFAR-10** (32×32 colour), each parsed with the standard library, shape/class
validated against the graph (a clear message if your Input doesn't match), previewed
like any dataset and trained on a reproducible subset. Verified end to end — MNIST
reaches ~0.96 accuracy on a small CPU run; CIFAR-10 downloads, parses and trains
(loss drops). The dataset picker lists them and hints the Input shape they need.

### Stage 11 — Live training: streaming curves & checkpoints · **DONE (2026-11-19)**
Training streams its progress live: `POST /train/stream` emits newline-delimited JSON
(`start` → a per-step `step` → a per-epoch `epoch` → `done`), and the editor plots the
loss and accuracy curves as they arrive. **Checkpoints** save the best-accuracy weights
during training (keyed by the architecture) and **resume** from them on the next run —
verified end to end (resuming starts far below a fresh run's loss). The trainer is
**device-aware** (uses CUDA automatically when a CUDA PyTorch build is present); the
bundled backend is CPU-only, so actually running on the GPU is Stage 12.

### Stage 12 — GPU training (explicit opt-in) · **DONE (2026-11-19)**
Training can run on the GPU: the backend runs on a CUDA PyTorch build, and the
trainer takes a `device` — `cpu` (the default, so a shared server never grabs the card
on its own), `cuda`, or `auto`; asking for `cuda` without a CUDA device fails with a
clear message, and after a GPU run the weights and data are handed back to the card.
`GET /health` reports `cuda_available` (without opening a CUDA context), and the editor
shows a **Device** picker only when a GPU is there. Verified on an RTX 3060 Laptop GPU:
a small MNIST CNN trains **~9.7× faster** than on the CPU (0.63 s vs 6.15 s for 3
epochs), and live streaming works on CUDA. This stage also fixes a latent Stage 11 bug
— the class-count probe ran on the CPU while the model sat on the GPU — covered by a
GPU-free regression test.

### Ongoing
Professional OOP and engineering practices, tests, documentation, performance, and
accessibility — maintained across every stage.

---

## Phase 2 — from a builder to a workbench · *in progress*

Phase 1 (Stages 0–12) built the core: draw a network, train it, export it. Phase 2
turns the builder into a workbench you can live in — work you can save, connections
that adapt by themselves and errors in plain words, today's **flagship architectures**
(Qwen, DeepSeek, Stable Diffusion…) and training that generates, a polished
interactive editor, a real **data workbench** (tables, parsers, a column mapper with
warnings), a look **inside** the trained model, **your own layers** with your own
math, and **growing networks** that build themselves. The rule stays the same: every stage is a self-contained increment — tested,
deployed to the live app, published on GitHub and turned into a narrated video on the
project channels.

The stages come in eight blocks, ordered by dependency (Stages 14 and 17–20 were added
on 2026-11-25 and Stages 15–16 on 2026-11-26, at the user's request, before the rest —
the original later stages moved up by seven; the same day the flagships and your own GPT,
17–20, moved ahead of clear errors, now 21; block G was added on 2026-12-03 and block H
on 2026-12-18, at the user's request):

- **A · Foundation** (13–16) — save your work, connections that adapt by themselves,
  honest accuracy on held-out data, repeatable runs with saved weights and a final test.
- **B · Flagship architectures** (17–20) — today's language models, your own GPT taught
  your own text, the models behind images, 3D, sound and vision, and training that
  generates.
- **C · Clarity, look & feel** (21–24) — errors in plain words with one-click fixes, a new
  look, a truly interactive editor, a Russian interface.
- **D · The model in action** (25–26) — try the trained model on your own input and
  see what happens inside it.
- **E · Data workbench** (27–30) — datasets as tables, a universal column → input
  mapper with warnings, and parsers that build datasets from raw material (text for
  language models, exported price candles for time series).
- **F · Custom layers** (31–32) — your own activation formulas, gradients and weighted
  layers, saved under your own names.
- **G · Growing networks** (33–35) — networks that grow from the data themselves (GNG,
  SOINN, ESOINN, evolution) with their growth rules, limits and metrics in plain sight;
  then as nodes of the graph, wired to ordinary layers; then hybrids: evolution tunes how
  an ordinary network is trained, against a random search of the same size — a
  collaboration for research and for viewers alike.
- **H · Training in the cloud** (36) — the network built in the editor trains in the
  user's own Google Colab, on Google's GPU: a public editor never trains anyone's network
  on its own server.

| Stage | Block | In one line | Video |
|---|---|---|---|
| 13 | A | Projects: save, open, autosave — **done** | Close the tab, come back — it's all there |
| 14 | A | Smart connections: wires that adapt the data, with settings — **done** | Plug anything into anything |
| 15 | A | Honest accuracy: held-out data, training vs new-data curves, a verdict — **done** | Learning or memorising? |
| 16 | A | The same seed, the same numbers; save / load weights; a final test — **done** | Train, check, test — and keep it |
| 17 | B | Flagship language models: Qwen3, DeepSeek-V3, Llama, Mistral, Gemma — **done** | Qwen and DeepSeek from the inside |
| 18 | B | Your text → your GPT: train it on your own text, then let it write — **done** | Make your own GPT |
| 19 | B | Flagships for images, 3D, sound, vision: Stable Diffusion, DiT, ViT, Whisper — **done** | What is inside Stable Diffusion |
| 20 | B | Teach it to generate: autoencoder, VAE, diffusion — **done** | A network draws digits |
| 21 | C | Clear errors: plain words, why, what to do, one-click fixes — **done** | Errors you understand without a degree |
| 22 | C | A new look: design system, themes, live training on the canvas — **done** | Before / after |
| 23 | C | Interactive editor: drag & drop, multi-select, undo / redo, mini-map — **done** | A ResNet in under a minute |
| 24 | C | Russian interface (EN / RU) — **done** | The app in Russian |
| 25 | D | Try the model: draw a digit, see the prediction — **done** | Draw a digit — it guesses |
| 26 | D | Inside the model: confusion matrix, activations, early stopping — **done** | What is inside a neural network |
| 27 | E | Datasets as tables: browse, statistics, edit, import — **done** | Fix your data like a spreadsheet |
| 28 | E | Column → input mapper with warnings; regression — **done** | Plug any table into a network |
| 29 | E | Bigger texts: a BPE vocabulary, pdf / docx, tokens in colour — **done** | Feed it a book |
| 30 | E | Time series from exported candles (e.g. SOLUSDT) — **done** | A network on SOLUSDT candles |
| 31 | F | Your own activations: a formula editor — **done** | Invent an activation function |
| 32 | F | Your own gradients and weighted layers — **done** | A layer from scratch |
| 33 | G | Growing networks: GNG, SOINN, ESOINN, evolution — growth rules and limits exposed — **done** | Networks that grow themselves |
| 34 | G | Growing networks in the graph: inputs and outputs, wired to layers — **done** | An encoder, a growing network, a classifier |
| 35 | G | Hybrids: evolution tunes how a network is trained — built; the acceptance not met | Evolution tunes a neural network |
| 36 | H | Train in Google Colab: a task file, the notebook, your own GPU in the cloud — 36.1, 36.2 **done** | — |

Cross-cutting rules for Phase 2: user formulas are read by a **safe math parser** and
are never executed as code; file parsers have size limits; project files carry a format
version, so older files keep opening; from Stage 24 on, every new string ships in
English and Russian.

### Stage 13 — Projects: save, open, autosave · **DONE (2026-11-25)**
Your work stops disappearing on a page refresh.
- A versioned project file (`.mlc.json`): the graph with node positions, training
  settings, the chosen dataset (including pasted custom rows) and metadata (name,
  description, dates).
- **Save** to a file, **open** from a file, **autosave** in the browser with restore
  after a reload, **recent projects**, new / save as / rename / duplicate.
- Optional **server-side projects** for a self-hosted instance (open the same project
  from another device).
- Format migrations, so files from older versions keep opening.
- *Done when:* save → open reproduces the graph exactly (tested), autosave survives a
  reload, and an older-format file opens.
- *Video:* build a network, close the tab, come back — everything is there; send the
  file to a friend.
- **Shipped:** the versioned `.mlc.json` format (format 1; a bare graph spec opens as
  format 0 and is upgraded). Migrations live in the backend — `POST /projects/normalize`
  opens any supported version and reports unknown layers, dropped broken edges and
  missing positions. The draft autosaves in the browser and comes back after a reload;
  **Save** (Ctrl+S) keeps projects in the browser (the list doubles as recent projects),
  with save as copy, rename / description and delete; **Download** a file and **open**
  one (or drop it onto the canvas); optional server-side projects
  (`GET/POST/PUT/DELETE /projects`, strict names, size and count limits,
  `MLC_SERVER_PROJECTS=0` to switch off, `MLC_PROJECTS_DIR` to move). A template from the
  library now starts a new project. Tested: save → open is exact for a CNN, a GPT with a
  nested Repeat block and pasted custom rows, and the reopened graphs build identically
  (6 backend tests + 16 front-end unit tests); checked live in the browser — the
  autosave survives a reload and an old-format file opens.

### Stage 14 — Smart connections · **DONE (2026-11-25)**
Connect any layer to any other — the connection adapts the data by itself.
- A connection is an object of its own: click a wire to select it, set it up in the
  inspector, delete it (a button or the Delete key).
- Every connection carries a **transform**. *Auto* (the default) picks the simplest
  change that lets the target take what the source sends — nothing at all when the
  shapes already fit: flatten an image for a dense layer, fold a vector into a C×H×W
  picture for a convolution, read an image row by row (or by columns, pixels, patches)
  as a sequence, keep the last step / the mean / the max of a sequence, match the
  inputs of Add and Concat.
- Where there are several sensible choices, a **selector** with parameters and presets
  (e.g. 2×8×8 or 8×4×4); options that do not fit are shown with the reason.
- The transform's label sits right on the wire; the shapes on nodes and wires update
  after every edit, without pressing Build; when the graph does not build yet, a gentle
  note says where (the node / wire lights up) and what to do.
- Transforms are plain torch modules, so training and the PyTorch export use exactly
  what the editor shows. Project files move to format 2 (connection settings); format-1
  files are upgraded on opening.
- *Done when:* the graph from the user's screenshot (an MLP with a Conv2d and an LSTM
  wired onto a dense layer) builds and trains with no manual fix, and every automatic
  transform is visible and can be changed.
- *Video:* plug anything into anything — the network adapts.
- **Shipped:** nine transforms (direct, flatten, pool each channel, sequence → vector,
  fold into an image, vector → sequence, read the image as a sequence, reshape, a
  learnable projection) with automatic resolution for single inputs and for Add /
  Concat; `POST /connections/options` for the inspector; a structured 422 (`error`:
  node, connection, hint); the Output takes class scores (a sequence or an image is
  flattened into it automatically); a layer with no input now says how to connect it.
  Tested: the screenshot graph builds by itself (→ 2×8×8, rows) and trains to accuracy
  1.000; auto picks the expected transform in 11 situations; 24 transform settings
  match their modules; the PyTorch export reproduces the connections exactly (identical
  outputs with the same weights); every library architecture is untouched; format-2
  projects keep the settings (11 new backend tests + 17 front-end unit tests); checked
  live in the browser.

### Stage 15 — Honest accuracy: held-out validation data · **DONE (2026-11-26)**
Is the network learning the rule, or just memorising its rows?
- Before training, a share of the rows (20 % by default; off / 10 / 20 / 30 / 50 % in the
  training panel's **Check on new data**) is **held out**: the network never trains on
  them. The split is deterministic for a seed and stratified (every class keeps its share
  in both parts); on tiny sets every class keeps a row to train on, and when nothing can
  be held out the result says so instead of failing.
- The result leads with the accuracy **on new data**, next to the accuracy on the
  training rows, both losses and the row counts; the accuracy curve shows both per epoch
  (live while training streams). A plain-words **verdict** — generalises, overfitting,
  not learned yet — and a warning instead when the held-out part is too small for one.
- The data window marks the held-out rows; the checkpoint keeps the weights that do best
  on new data; the PyTorch export splits exactly like the app (it embeds the same split
  function) and prints both accuracies.
- *Why:* on the separable synthetic sets the old full-set accuracy was always ~100 % — it
  measured memorising, not learning.
- *Done when:* on blobs both accuracies are high; on a set no network can fit (the same
  inputs with different labels) both errors stay above zero; `val_fraction = 0`
  reproduces the old loop exactly.
- *Video:* learning or memorising?
- **Shipped:** `train.val_fraction` (0–0.5, default 0.2) in the graph spec and in project
  files (no format change: older files get the default); `TrainResult` gains
  `val_acc_curve`, `val_loss_curve`, `final_val_accuracy`, `final_val_loss`,
  `train_samples` / `val_samples`, `fit` / `fit_note` and `warnings`; streamed epochs carry
  `val_acc` / `val_loss`; `/data/preview` marks each row's part; `/health` reports API 15.
  **Behaviour change:** training uses 80 % of the rows by default, so an epoch takes fewer
  steps, and `final_accuracy` / `acc_curve` / `final_loss` now describe the training rows.
  Tested on real runs: blobs — training 1.000, new data 1.000 (generalises); concentric
  shells — training 0.98, new data 0.75 (overfitting the old number hid); a 500-row set
  with a 20 % error floor — 0.80 / 0.80, the error never reaches 0; the split keeps its
  guarantees on 1000 random label sets; `val_fraction = 0` matches the pre-Stage-15 loop
  byte for byte; every library architecture still trains (9 new backend tests, the
  front-end project tests cover the new setting; the tests caught all 10 bugs planted on
  purpose in a copy of the code); checked live in the browser.

### Stage 16 — The same seed, the same numbers; saved weights; a final test · **DONE (2026-11-26)**
Train, check on new data, test once at the end — and keep what you trained.
- **Repeatable runs:** the starting weights now come from the run's seed too, so Train
  with the same settings gives the same numbers every time (before, the weights depended
  on whatever the server had done earlier). The global random state is left alone and
  CUDA is never touched.
- **A test part:** besides validation, a share of the rows (10 % by default; off / 10 /
  20 / 30 % in **Final test**) is kept for one final check — used neither for training
  nor for judging epochs. **Test** measures the weights on it once you are done tuning,
  next to their validation accuracy, and says whether it is a fair check: weights trained
  on another split (some test rows were training rows) or of unknown origin are flagged.
- **Saved weights:** every training run keeps its weights on the server; **Save weights**
  downloads them (`.pt`), **Load weights** brings a file back into the same graph — by
  name, or by position for files saved by the exported script — to test it or to train
  on from it. Files are read with `weights_only=True`: plain tensors only, nothing in a
  file ever runs. The exported `model.py` gains `load_weights()`, so the trained network
  runs anywhere.
- *Done when:* two runs with the same settings match number for number; Test reports the
  test rows honestly; a downloaded file loads back (and into `model.py`) and gives the
  same answers; a file that tries to run code is refused before it runs.
- *Video:* train, check, test — and keep the weights.
- **Shipped:** `build_model(spec, seed=…)` (the app passes the run's seed);
  `datasets.split_parts` (train / validation / test; with no test part it is exactly
  Stage 15's split); `train.test_fraction` (0–0.5, default 0.1; validation + test may hold
  out at most 70 %) and `train.init_run`; `TrainResult.test_samples` / `run_id`;
  `POST /test`, `GET /runs/{id}/weights`, `POST /weights/upload` (64 MB at most; the last
  30 runs are kept); a weights file records which data and split it was trained on;
  `/health` reports API 16. **Behaviour change:** by default training uses 70 % of the
  rows (20 % validation, 10 % test). Tested: the same seed gives the same weights, curves
  and test; the split keeps its guarantees on 400 random label sets; downloaded weights
  equal the trained ones and load back to the same test; the exported `model.py` loads
  them for an MLP, a CNN with BatchNorm, the GPT with a Repeat block and the screenshot
  graph; a resized layer is named, a renamed one matched by position, another network
  refused, a code-running file refused before it runs, an id is never a path (9 new
  backend tests; the tests caught all 14 bugs planted on purpose in a copy of the code;
  front-end project tests 17/17); checked live in the browser — train, test, save, load,
  train on from the loaded weights.

### Stage 17 — Flagship language models · **DONE (2026-11-26)**
The architectures behind today's chatbots, as editable graphs.
- New layers: RMSNorm, a SwiGLU feed-forward, rotary position embedding (RoPE),
  grouped-query attention (GQA) with a causal mask, a mixture of experts (MoE) with a
  router and shared experts, multi-head latent attention (MLA).
- Library entries: **Qwen3** (dense and MoE), **DeepSeek-V3 / R1**, **Llama 3**,
  **Mistral / Mixtral**, **Gemma 3**, **Phi-4** — each in two scales: a **mini** one that
  trains here, and the **real** one built from its published `config.json` (Hugging
  Face) on PyTorch's memory-free "meta" device, with the true parameter count and every
  shape; a link to the model card.
- *Done when:* each real-scale model's parameter count matches the official figure
  (within 1 %), and each mini model trains.
- *Video:* Qwen and DeepSeek from the inside.
- **Shipped:** six new layers — RMSNorm; attention with rotary positions and grouped
  key/value heads (GQA, with query/key norms, a sliding window, Gemma's post-norm, q/k/v
  bias); DeepSeek's multi-head latent attention (MLA); the gated MLP (SwiGLU / GeGLU); a
  mixture of experts (softmax or sigmoid routing with a balancing bias, shared experts);
  the vocabulary head, optionally tied to the embedding. Each attention and feed-forward
  block carries its pre-norm and residual, so a decoder is one Repeat of two nodes. Eight
  flagships in the library — Qwen3, Qwen3-MoE, DeepSeek-V3 / R1, Llama 3, Mistral, Mixtral,
  Gemma 3, Phi-4 — each a **mini** model (100–230 thousand parameters) that learns the new
  **Next token** task here in 15–45 s (about 0.9 on new data; Gemma 3 0.99), and its
  **real** size from the published config.json, built on the meta device: Qwen3-8B
  8,190,735,360, Qwen3-30B-A3B 30,532,122,624, Llama-3.1-8B 8,030,261,248, Mistral-7B-v0.3
  7,248,023,552, Mixtral-8x7B 46,702,792,704, Gemma-3-1B 999,885,952, Phi-4 14,659,507,200
  — the Hub's count to the parameter — and DeepSeek-V3 671,026,419,200 (the model card's
  671B; the Hub's 684.5B adds the multi-token-prediction module). A real-size model builds,
  previews and exports but never trains (more than 25 million parameters is refused with
  an explanation); `/build` now always sizes on the meta device. The export copies the LLM
  blocks verbatim. A clash in a layer's own settings (e.g. 4 query heads over 3 key/value
  groups) is now reported as such, not as a connection problem. Tested: 7 new backend tests
  (real sizes, minis learn, exact export, causal and sliding-window attention, tied heads,
  clear errors, inspect-only real sizes, the next-token data); the tests caught all 10 bugs
  planted on purpose in a copy of the code; checked live in the browser.

### Stage 18 — Your text → your GPT · **DONE (2026-11-26)**
Make your own GPT: teach it your own text, then let it write.
- **Your text** — a new dataset: paste or upload a text (or take the example story), and
  a language model learns to continue it, one character at a time (every character is a
  token, most frequent first). The data window shows the text's length and characters,
  the windows as text with the character that follows, and a **Fit vocabulary** button
  that gives every character a token of its own.
- **Trained like a real GPT:** a new "Every position" switch on the Output lets the model
  guess the next character at all positions at once — 64 labels per window instead of
  one — so it learns in about a minute on a laptop CPU.
- **Honest numbers:** windows are cut inside blocks of the text and every block goes
  whole to training, validation or the final test, so no held-out window has a
  near-copy among the training rows.
- **Write with your model:** after training, type a prompt and the model continues it
  (length, boldness = temperature). The weights are kept (Stage 16), so you can save,
  load and write again.
- **Your GPT** in the library: a small Llama-style model (64 characters of context, three
  decoder layers) that comes with an example story, so it trains out of the box.
- *Video:* make your own GPT.
- **Shipped:** the `text` dataset and `train.text` (up to 1,000,000 characters, saved
  with the project); `datasets.split_rows` (rows that overlap are split whole groups at a
  time); `Output(per_token)` and labels at every position in the trainer, the final test
  and the export; `POST /generate`, `GET /text/example`; the export embeds the text (or
  reads `text.txt` beyond 100,000 characters), builds the same windows and writes with
  `write()`. Tested on real runs: the example trains in about 70 s to 0.96 on its
  training windows and 0.49 on unseen blocks (the example is short, so the verdict says
  overfitting) and writes text in its style; one label per window reached only 0.44 /
  0.30 in the same time. 6 new backend tests (vocabulary and windows, blocks kept whole,
  your GPT learns and writes, the export writes exactly like the app, clear errors,
  HTTP); the tests caught all 8 bugs planted on purpose in a copy of the code; checked
  live in the browser.

### Stage 19 — Flagships for images, 3D, sound and vision · **DONE (2026-11-26)**
The models behind images, 3D, speech and vision — as plain, editable graphs.
- **Seven flagships** in the library, each a **mini** model that runs here and its
  **real** size from the published configuration, built on the meta device: **ViT**-B/16
  86,567,656 · **CLIP** ViT-L/14 427,616,513 · **Stable Diffusion 1.5** 1,066,235,307
  (U-Net 859,520,964 + text encoder 123,060,480 + VAE 83,653,863) · **DiT**-XL/2
  675,129,632 · **FLUX.1** [schnell] 11,891,178,560 ([dev], with its guidance input,
  11,901,408,320) · **TripoSR** 418,685,036 · **Whisper** large-v3 1,543,490,560 — the
  Hub's counts to the parameter (DiT: the paper's 675M; TripoSR has no published count,
  and the size of its checkpoint agrees).
- **Several inputs:** a graph may have more than one Input — Stable Diffusion takes a
  picture, noise, a timestep and a text; CLIP an image and a text; Whisper the audio and
  the text so far. Layers that read several inputs (the U-Net, cross-attention, the DiT
  and FLUX blocks, adding noise…) take them in the order they were connected, and every
  wire into them is labelled with the input it feeds ("timestep", "text"). A Repeat block
  whose layers read a condition takes it once and hands it to every layer.
- **26 new layers:** patch embedding and unpatchify, position embeddings (learned or
  fixed), attention / cross-attention / MLP blocks with their pre-norm and residual,
  timestep embedding, adaptive LayerNorm, the DiT block, FLUX's double- and single-stream
  blocks, Stable Diffusion's U-Net, VAE encoder and decoder, add noise and predict the
  clean latent, CLIP's similarity, TripoSR's triplane (tokens, transformer, upsampling,
  sampling at 3-D points), Conv1d, Conv3d, Upsample, SiLU, Transpose and Slice tokens. A
  Linear and a LayerNorm can now work on every token, and an Output can be any shape (a
  picture, points).
- **Run once:** one forward pass on random inputs — token ids, diffusion steps or noise,
  by what each input feeds — shows the output's shape, its numbers and the time it took.
- The ViT mini learns MNIST here (0.90–0.93 on new digits in about 17 s); the others
  build, run and export — teaching them to generate is the next stage. A several-input
  graph exports as `forward(self, image, noise, timestep, text)` with a `main()` that
  runs it once.
- *Video:* what is inside Stable Diffusion.
- **Shipped:** `gen_modules.py` (self-contained, copied verbatim by the export) and
  `layers/gen.py`; ports (`input_ports`, `check_port`, `out_shape_ports`, `build_ports`)
  in the builder, the connection inspector, `Block` / `Repeat` and the export (`Chain`);
  `BuildResult.inputs`, `runnable`, `train_note` and `EdgeSummary.port`; `POST /run`;
  training and the test refuse a several-input network or a picture-shaped output with a
  reason in plain words; API level 19. Tested: 8 new backend tests (real sizes, the minis
  run, exact export, several-input wiring and its errors, the new layers and the old
  meanings unchanged, how the blocks behave, the ViT trains, HTTP); the tests caught all
  18 bugs planted on purpose in a copy of the code (two of them only after the tests were
  sharpened); checked live in the browser.

### Stage 20 — Teach it to generate · **DONE (2026-11-27)**
Training beyond classification: networks that give back what they see, and networks that draw.
- **The task comes from the graph** (`train.task = "auto"`): one input and class scores —
  classification, as before; one input and an output of its shape — **reconstruction** (an
  autoencoder; with the new **VAE sampling** layer a VAE, whose codes a KL term keeps near
  N(0, I), so random codes become new pictures); a noisy picture, a timestep and maybe a
  class in, a picture of the same shape out — **diffusion** (the network learns to see the
  noise that was added, as DDPM does). Anything else is explained in plain words.
- **Diffusion done properly:** a DDPM noise schedule; a DDIM sampler (50 steps by default);
  the class dropped one time in ten, so the same network also draws without one, which
  gives **classifier-free guidance** (how strongly the class steers the picture); averaged
  weights (EMA) to draw with; a learning rate that falls along a cosine.
- **A gallery that fills in as training goes:** after every epoch the stream sends
  pictures — one digit of each class, or originals over their reconstructions and new
  pictures from a VAE.
- **Draw:** after training, ask for a digit (or one of each), how many, the sampler's
  steps and the guidance; a VAE decodes random codes.
- Two library entries: **Digit VAE** (220 thousand parameters; learns MNIST in about 2 minutes on a laptop CPU: its reconstructions are close to the originals and most new digits read) and **Digit
  diffusion** (a 369-thousand-parameter U-Net that gets the digit as a vector, together with the timestep;
  after 16 epochs — about a quarter of an hour on a laptop CPU, a minute an epoch — it draws digits you can recognize; 8 epochs give rougher ones. At this size guidance adds little, so it starts at 1).
- The final test of a generative network measures its error on pictures it never saw.
- The export trains a VAE or a diffusion model exactly like the app — the same losses,
  epoch by epoch — then draws `samples.png`; exported MNIST models read the very digits the
  app trains on (downloaded once from the official source).
- *Video:* a network draws digits.
- **Shipped:** `generative.py` (the task from the graph; the self-contained schedule,
  sampler, guidance, losses, averaged weights and learning-rate curve, copied verbatim by
  the export); the `Reparameterize` layer ("VAE sampling"); `TrainSpec.task`,
  `diffusion_steps`, `sample_steps`, `guidance`, `recon_loss`; `TrainResult.task`,
  `loss_name`, `final_recon`, `final_kl`, `gallery`, `draw_classes`, `draw_free`; the
  stream's `samples` event; `POST /generate/images`; `BuildResult.task`; the U-Net's third
  input is now "context" (a text or a class); API level 20. Tested: 7 new backend tests
  (the task from the graph; the math — a perfect noise predictor gives the picture back;
  a VAE learns and draws; a diffusion model learns and draws the class it is asked for; the
  export trains exactly like the app; an exported MNIST model reads the same digits; HTTP);
  the tests caught all 16 bugs planted on purpose in a copy of the code; checked live
  in the browser.

### Stage 21 — Clear errors with fixes · **DONE (2026-11-27)**
Every message says what happened, why, and what to do — in plain words.
- **A catalogue of every error and warning** the editor can meet — 63 errors and 9
  warnings, across connections, shapes, settings, data and training. Each has a stable
  code, a short title in plain words, a "why" with a small glossary (27 words: C×H×W, a
  vector, a sequence, an embedding, a kernel, a head…, each explained on a click) and
  "what to do". Every error the backend raises names its code — a test reads the source
  to make sure.
- **One-click fixes** next to the message: set a transform on the connection, change a
  setting (the nearest head count that divides the width, padding that lets a kernel fit,
  the Input's shape a dataset needs…), insert a layer (a ReLU between two Linears, Add or
  Concat to join branches), reconnect (a skip connection, a several-input layer's inputs
  in the right order), remove what is left over — or open Data, the library, Run once.
  Each fix is tried on a copy of the graph before it is offered, and the ones that leave
  no problem at all come first.
- **Every problem at once, as you edit:** the live check after each edit (`POST /diagnose`)
  reports all of them, not just the first, and also asks whether the chosen data would
  refuse the network — before Build or Train. The culprit node or connection glows red
  (yellow for a warning), "Show" brings it into view, and a failed Build jumps to it;
  shapes worked out before a problem stay on the nodes.
- **Warnings** for graphs that build but are probably wrong: a dropout of 0.9, a hidden
  layer narrower than the classes, a branch that leads nowhere, layers after the Output, a
  Softmax before the loss, two Linear layers in a row, no Output node, an extreme learning
  rate, a batch bigger than the data.
- The library's 37 templates — the real-size flagships too — check clean. The live check
  of a real-size flagship is now near-instant: FLUX.1 took 7.8 s, it takes 0.04 s (the
  picture foldings of Stage 14 are only worked out when needed).
- *Video:* errors you understand without a degree.
- **Shipped:** `error_codes.py` (the catalogue and the glossary), `fixes.py` (the edits
  and how they apply), `diagnostics.py` (every problem, the fixers, the warnings, the
  checks against the data); `GraphError` with `code` and `fixes`; `POST /diagnose`,
  `GET /errors`; every 422 (and the 404 of weights that are gone) carries the explanation
  in `error`; the editor's Problems panel, highlights, jumps and `core/fixes.ts`; API
  level 21. Tested: 7 new backend tests — the test set of 49 broken graphs, each reported
  where it is and repaired by a newcomer who presses only the offered buttons (at most 3
  clicks); every code explained with a fix; every error raised with its code; the library
  clean; HTTP — and the editor's unit tests on 70 cases written by the backend (the editor
  makes exactly the backend's graph); the tests caught all 20 bugs planted on purpose in a
  copy of the code; checked live in the browser.

### Stage 22 — A new look · **DONE (2026-11-28)**
An editor that is attractive at first sight — in a dark and a light theme.
- **A design system:** every colour, font size, spacing, radius, shadow and motion of the
  app is a token in one file (`src/theme/tokens.css`), in a light and a dark theme, with a
  switch in the top bar — light, dark or as the system says — remembered per browser and
  painted before the first frame (no flash). Buttons, fields, switches, segmented
  controls, sliders, badges and notes are shared components on the tokens.
- **Nodes by family:** 17 families (input / output, dense, convolution, pooling,
  activation, normalization, regularization, reshape, sequence, attention, merge, block,
  language model, generative, vision, 3D), each with its colour, its icon and a coloured
  top edge; ports and wires take the colour of the layer they leave; a small legend names
  the families on the canvas. A **compact** view (the layer, its id, its output shape) and
  a **detailed** one (its key settings, its parameter count, the shape on every wire).
- **Wires:** smooth curves; hovering a node or a wire lights its wires and shows the data
  flowing along them; the tensor shape sits right on the wire.
- **Live training on the canvas:** a wave runs down the graph as a batch passes (the
  forward pass, blue) and back up (the backward pass — the gradients, orange); the Output
  node shows a progress ring and the accuracy after each epoch, then the final accuracy
  (green when it generalises); the Train button fills up; the step and the epoch in the
  corner.
- **A cleaner inspector:** collapsible sections; a layer's settings grouped — settings,
  switches, and the rarely touched ones (eps, RoPE base…) folded under "Advanced", for a
  block's inner layers too; sliders where a setting has a range, switches for yes / no,
  segments for short choices, the layer's description on a click; the training schedule
  on sliders that move along round values (epochs, learning rate, batch, samples).
- **Micro-interactions:** hover and press states, nodes, cards and sheets appearing, the
  colours fading over when the theme changes; "animations off" on the canvas and the
  system's "reduce motion" are respected.
- **The animation does not slow training down — measured.** The browser shares the
  processor with training, so the page draws as little as it can: the stream is read
  without drawing, the steps are taken 20 times a second (not at the screen's 144–300 Hz),
  the loss curve redraws 220 points (not thousands), and no CSS animation runs while a
  run streams — the wave is two glow elements per node whose opacity is set 20 times a
  second (0.02 ms a tick, where a CSS variable on the canvas cost ~4 ms). The same run, 8
  alternating pairs with the animation on and off: +0.025 s on a 2.3-s run (≈ 1 %, once,
  at the start); the first version cost 0.5 s of 12 s.
- *Video:* before / after.
- **Shipped:** `src/theme/tokens.css` and the components in `src/styles.scss`;
  `core/theme.ts` (theme, node view, animations — remembered per browser),
  `core/families.ts` + `families.json` (families, icons, the detailed line, the inspector's
  groups, the wave's order), `core/live.ts` (the frame batcher, the step count, the
  sliders' ladders, the wave); the editor's template and styles rebuilt on the design
  system (no Ionic widgets left in it: the start bundle went from 710 to 474 kB, and the
  build has no warnings); the stream's first event says `total_steps` and `epochs`, a
  run's result says `seconds`; API level 22. Tested: the editor's unit tests — every
  colour on every screen comes from a token, every colour token exists in both themes,
  text contrast (WCAG AA) on every surface in both themes, every icon exists, the first
  paint agrees with the app, the frame batcher (10 000 steps in one hand-over, about 20
  hand-overs a second on a 144 Hz screen, nothing lost), the wave; 4 new backend tests
  (the step count = the steps streamed, for classification and generation; `seconds`
  counts a slow reader; every layer category has a family and a colour in both themes;
  HTTP); the tests caught all 23 bugs planted on purpose in the code; checked live in the
  browser in both themes.

### Stage 23 — An interactive editor · **DONE (2026-12-01)**
Editing that feels like a real tool.
- **Drag & drop:** a layer is dragged from the palette onto the canvas and lands where it
  is dropped, on the grid (a click still adds it where you are looking). A wire is
  **dragged from a layer's output port to another layer**: while it is dragged, the layers
  it can go to are lit and the rest dimmed, and hovering one says what happens to the
  data there — it fits as it is, it adapts by itself (flattened, folded into a picture…)
  or why it cannot, from the Stage 14 smart connections. A full input says so (a ReLU
  takes one input: merge branches with Add or Concat), and a several-input layer (CLIP's
  Similarity, a UNet) takes as many wires as it has inputs. A click on a port, then on
  another layer, connects too.
- **Selecting several:** Shift- or Ctrl-click adds and removes a layer, Shift-drag on the
  canvas draws a box; the chosen layers move and delete together, the arrows nudge them
  (Shift: by 1 px).
- **Copy, cut, paste, duplicate** (Ctrl+C / X / V / D): the connections between the copied
  layers come along; each paste lands a little further; ids are renamed only where taken.
  The copy also goes to the system clipboard, so Ctrl+V pastes it in another tab — and
  the latest copy wins.
- **Undo / redo** (Ctrl+Z, Ctrl+Shift+Z or Ctrl+Y, and two buttons in the top bar) for
  every change of the work — the graph, a connection's settings, a block's inner layers,
  the training setup: each action is a step of its own, typing in a field becomes one
  step when it pauses, a drag is one step; 100 steps back. In a text field Ctrl+Z stays
  the field's own. Clear asks no more: Ctrl+Z brings everything back.
- **The view:** a mini-map (click or drag on it to look elsewhere), fit to the screen (F),
  arrange neatly on demand (L — animated, one undo step), snap to a 22-px grid, aligning
  and evenly spacing several layers (left, centre, top, middle, a row, a column), zoom
  around the cursor; the snap and the mini-map are switches remembered per browser.
- **A right-click menu:** on a layer — insert a layer after it (from a searchable list),
  wrap in a Repeat block, switch off / on, duplicate, copy, cut, delete; on a connection —
  insert a layer into it, delete it; on the canvas — add a layer there, paste there,
  select everything, fit, arrange.
- **Switching a layer off** (Ctrl+B): a layer with one input steps aside without being
  deleted — its input goes straight on to what it fed (the backend builds the graph
  without it); it stays on the canvas, dashed, and the project file keeps it off.
- **Wrapping in a Repeat block** (Ctrl+G): layers that run in one line become a block in
  their place, keeping their connections; what cannot go inside is refused with the
  reason (an Input, a merge, a branch out of the middle, a switched-off layer…).
- **The keyboard:** every shortcut lives in one table that the editor obeys and the cheat
  sheet (?) lists; letters go by the physical key, so they work in any layout — a Russian
  one too. **Find on the canvas** (Ctrl+F or /) by id, type or name; Enter jumps to the
  next match.
- *Video:* building a ResNet in under a minute with drag & drop and shortcuts.
- **Shipped:** `core/history.ts` (undo / redo over snapshots of the work, keyed by its
  serialization), `core/graph-edit.ts` (fragments to copy and paste, delete, snap, box
  selection, fit, align, auto-layout, why a wire is refused, wrapping in Repeat, inserting
  after a layer, switching off and the graph the backend sees, the mini-map),
  `core/shortcuts.ts` (the shortcuts and the cheat sheet); the editor page with the dragged
  wire, the selection, the menu, the mini-map, find and the cheat sheet
  (`editor/interact.scss`); the layer catalogue names a several-input layer's inputs
  (`LayerInfo.inputs`), a project's node may carry `disabled: true`; API level 23.
  Tested: the editor's end-to-end tests (`ng test`, 35 on the real page in a simulated
  browser: dragging from the palette, connecting by dragging — the lit targets, the hover
  note, the refusals, a several-input layer —, click-and-click, copy and paste in another
  layout and from another tab, undoing and redoing 15 kinds of edit, step by step from
  the top bar, quick actions kept apart, Ctrl+Z in a field, the menu, box selection and
  moving a group, find, the cheat sheet), unit tests of the history, the graph edits and
  the shortcuts, 3 new backend tests (every several-input layer names its inputs; a
  switched-off layer survives save and open while other files stay as they were; HTTP);
  the tests caught all 39 bugs planted on purpose in the code; checked live in the
  browser.

### Stage 24 — Russian interface (EN / RU) · **DONE (2026-12-01)**
- **A language switch** in the top bar (EN / RU), remembered per browser; a first visit
  follows the browser's language. Everything changes at once, with no reload.
- **The whole editor in Russian:** every button, label, tooltip, menu, notice and hint,
  the cheat sheet, the layer families; numbers and dates as the language writes them
  (1 234,5 · 3 дек. 2026 г.); Russian nouns agree with their numbers (1 слой, 2 слоя,
  5 слоёв).
- **The backend speaks the editor's language:** every request says it
  (`Accept-Language`), and the answer comes back in it — the layers' descriptions and
  settings, the 72 errors with their explanations, glossary and one-click fixes, the
  library, the datasets, the connection transforms, the training verdicts. Codes stay
  codes: an error's `code`, a layer's `type`, a dataset's `id` never change with the
  language, so nothing in the editor depends on the words (the final test's verdict is a
  flag now, `confirmed`, not the first word of a sentence).
- **Nothing left untranslated, checked:** the dictionaries are typed, so a key missing from
  the Russian one fails the build; a test finds any word written straight into the page's
  template; a test checks that all 965 texts the backend shows have a Russian translation
  (with the same placeholders and glossary words) and that the table holds nothing else;
  the 50 broken graphs of Stage 21 are explained and repaired in Russian with no English
  word left.
- From this stage on, every new string ships in both languages.
- Found on the way: 43 layer descriptions in the palette stopped mid-sentence (the
  catalogue took a docstring's first line only); they are whole sentences now.
- *Video:* a chapter of compilation 1 (stages 23–27).
- **Shipped:** `core/i18n.ts` with `core/i18n/en.ts`, `ru.ts`, `lang.ts`, `plural.ts` and
  the request interceptor; the language switch; `mlconstructor/i18n.py` (`tr`, the
  request's language, Russian nouns after numbers) and the Russian table in
  `mlconstructor/locale/ru/*.json`; API level 24. Tested: the dictionaries (the same keys,
  nothing untranslated, number agreement), the template holds no words of its own,
  switching the language live (the page, the stored choice, the backend's words fetched
  again, the request header) — 182 unit and 39 end-to-end tests in all; 4 new backend
  tests (133 in all: the table complete and clean, the backend in Russian, the language
  of the request over HTTP, Russian numbers); the tests caught all 28 bugs planted on
  purpose in the code; checked live in the browser in both languages.

### Stage 25 — Try the model · **DONE (2026-12-01)**
Use the network you have just trained.
- **`POST /predict`:** a run's weights on one input — every class's probability (the
  softmax of its scores), the top 3, the guess and how sure it is. The input is a row of
  numbers in the Input's shape, or a picture to bring to that shape first.
- **A drawing made the way MNIST's digits were:** white strokes on black, the digit cut
  out, scaled to fit 20×20 keeping its proportions and centred by its centre of mass in
  28×28 — the backend does it (and turns dark ink on light paper around), so the page and
  an offline check see the very same picture. Any other picture Input (CIFAR-10's
  3×32×32…) gets the picture resized to its size; CIFAR-10's classes are named, in both
  languages.
- **A Try it panel** under the result of a trained classifier: for a picture network a
  **drawing canvas** (the network guesses as you lift the pen) and a photo upload, with
  the 28×28 the network actually saw shown next to it; for a vector network a row typed
  in. Bars for every class, the top 3 marked, the guess and its confidence.
- **Compare two runs on the same input:** the runs trained in the session are kept, each
  with the graph it was trained as, so an earlier run can be asked too — even after the
  graph changed — and its bars stand next to this run's.
- Explained when it does not fit: a row of the wrong length, a picture for a vector
  network, a network that draws or writes instead of classifying (two new error codes,
  `predict_input` and `predict_needs_classifier`, in both languages).
- *Video:* a chapter of compilation 1 (stages 23–27).
- **Shipped:** `mlconstructor/predict.py` (`predict`, `mnist_like`, `fit_picture`,
  CIFAR-10's class names), `POST /predict` with `PredictRequest` / `PredictResult`; the
  editor's `core/predict.ts` (canvas pixels to rows, rows typed by hand, the classes'
  order, the preview) and the Try it panel (`editor/try.scss`); API level 25. Tested:
  /predict gives exactly the offline result of the run's weights for rows, a picture and a
  drawn digit made MNIST-like; the drawing's preprocessing (20×20, centred by mass, dark
  on light turned around, a tiny drawing enlarged, nothing drawn = empty); refusals over
  HTTP, in Russian too; the panel end to end (a row, every class with the top 3 and the
  guess, a word refused before asking, two runs compared with the graphs they were trained
  as, the canvas for a picture network, no panel for a network that draws or writes, in
  Russian) — 189 unit and 44 end-to-end tests, 136 backend tests; the tests caught
  all 24 bugs planted on purpose in the code. Checked live in the browser: a small CNN
  trained on MNIST in the app (0.931 on new data) read a 1 drawn on the canvas as 1, 88.9
  % sure — and the backend, given the same request offline, gave the same ten
  probabilities to the last digit.

### Stage 26 — Inside the model · **DONE (2026-12-01)**
See what the network has learned — and where it struggles.
- **Early stopping** (`train.early_stop`: the patience, 0 = off; Training → Checks):
  training stops once the loss on the held-out rows has not improved for that many epochs
  in a row, and the weights of its best epoch are the ones kept, measured and saved. It
  needs the validation part (said so when there is none); a network that generates says it
  runs every epoch. The result says where it stopped and which epoch it kept.
- **A run that breaks down stops cleanly:** when the loss or a gradient stops being a number
  (a learning rate far too big), training stops before that step, keeps the last working
  weights and says so (`diverged_step`); the stream and `/train` never send NaN.
- **Every layer's weights and gradients over training** come with the result (`layers`):
  before the first step and after every epoch (every few in a long run), a histogram of
  each layer's weights, a histogram of its gradients' sizes in orders of magnitude, and
  the gradients' typical size. **Warnings in plain words** (`grad_warnings`, both
  languages): gradients that fade on the way back to the input (a deep stack of Sigmoids:
  the first layer's are millions of times smaller than the head's) or explode.
- **`POST /inspect`:** a run's weights on the held-out rows — the **confusion matrix**
  (rows: the right class, columns: the answer), each class's accuracy, precision and what
  it is most often taken for, and the **surest mistakes** with their pictures; one cell's
  mistakes on request (`pair`).
- **`POST /activations`:** what every convolution sees in one example — a held-out row, or a
  drawing made as Try it makes it: the maps of its most active channels and the first
  convolution's **filters** (a ViT's patch filters too).
- **The editor's Inside the model panel** under the result: Mistakes (the matrix — click a
  cell for its mistakes — each class, the gallery; a mistake opens its activations),
  Activations (step through the examples, or look at your Try it drawing), Weights (a
  slider over the epochs, each layer's histograms and its gradients' line, the layers a
  warning names marked). Even rare mistakes show: they are coloured against the most
  frequent one.
- *Video:* a chapter of compilation 1 (stages 23–27).
- **Shipped:** `mlconstructor/watch.py` (`LayerWatch`), `mlconstructor/inside.py`
  (`inspect_run`, `run_activations`), early stopping and the clean stop in the trainer,
  `POST /inspect` and `POST /activations`, a new error code `inside_needs_classifier`; the
  editor's `core/inside.ts` and the panel (`editor/inside.scss`); API level 26. Tested:
  every layer followed with histograms that hold every weight and gradient, a long run
  keeps a snapshot every few epochs; vanishing and exploding gradients told (a run with a
  learning rate of 10 000 stops with working weights and a stream of plain JSON); early
  stopping stops, keeps and measures the best epoch; the confusion matrix agrees with the
  run's validation accuracy, a cell's mistakes, a mistake leads Activations to the same
  row; the most active maps match a hook's, a drawing answered as /predict does; **done
  when:** every view works for the library's CNN, ResNet and mini ViT on MNIST and on
  CIFAR-10 — 199 unit and 51 end-to-end tests, 142 backend tests; the tests caught all 38
  bugs planted on purpose in the code. Checked live in the browser: the library CNN on
  MNIST stopped early after epoch 7 and kept epoch 4 (0.956 on new data); the matrix, a
  cell's mistakes, a mistake's activations, a drawn 7, every layer's weights over the
  epochs, in Russian; on the server, CIFAR-10's class names and colour filters, the deep
  stack of Sigmoids told, a learning rate of 10 000 stopped at step 3 with a stream of
  plain JSON.

### Stage 27 — Datasets as tables · **DONE (2026-12-02)**
A real view of the data instead of a few preview rows.
- **One table model for every dataset:** typed columns — number, category, text, picture,
  time — and rows. `POST /data/table` shows any built-in dataset that way, a page at a
  time: the very rows training sees for the network, in its split; MNIST and CIFAR-10 as
  pictures, Your text as its windows, the classes by name (CIFAR-10's in Russian too).
- **Your data is a table**, saved with the project (`data`, project format 3; an older
  project's rows open as columns `x1 … xk` and `label`). It is read from **CSV, TSV or
  JSON** — a file, or pasted straight from a spreadsheet: the separator, the header, decimal
  commas, quotes, "NA"-like empty cells and every column's type are found out — and saved
  back as CSV or JSON.
- **Edited like a spreadsheet:** a double-click edits a cell (read by its column's type);
  rows and columns are added and deleted, columns renamed, moved and retyped (nothing is
  lost: cells that do not fit are kept and marked); every edit can be undone. **Find** in
  any cell, **filter** by a column (=, ≠, <, >, contains, empty, filled), **sort** by any
  column (empty cells last, either way).
- **Views:** the table draws only the rows in view, so ten thousand rows scroll at the
  screen's rate; pictures as a thumbnail grid; numbers over time as a chart; **Columns** —
  each column's values, empty and misfit cells, different values, min / max / mean / σ and a
  histogram, a category's class balance. The editor counts your columns exactly as the
  backend counts the built-in ones: both are tested on the same cases.
- **The split, previewed:** every row's part (training / new data / final test), the
  shares, and each class in each part.
- **Training on your table** follows Stage 9's rule: every column but the last gives the
  features (numbers), the last one the class — whole numbers as they are, names numbered in
  order (setosa → 0, versicolor → 1 …). The window says what training takes, or which cell
  it cannot take (Show leads to it), and so does the live check.
- *Video:* a chapter of compilation 1 (stages 23–27).
- **Shipped:** `mlconstructor/tables.py` (`column_stats`, `dataset_table`, `time_value`,
  `table_from_rows`), `POST /data/table`, every row's part of your data in `/data/preview`,
  project format 3 with its migration; the editor's `core/table.ts` (reading, statistics,
  edits, finding and filtering, the rows training takes, the scrolling window, charts) and
  the Data window's table (`editor/data-sheet.ts`, pictures painted straight on canvases);
  API level 27. Tested: a column's statistics on the backend's own cases
  (`table-cases.json`, dates included), every kind of dataset as a table (the rows, split
  and classes training uses), pages, filters and search, format 3 and its migration;
  reading CSV / TSV / JSON, edits, finding, sorting, the rows training takes; the window end
  to end — import, edit, undo, the split, save and reopen, ten thousand rows, a built-in
  dataset page by page, in Russian — 223 unit and 60 end-to-end tests, 149 backend
  tests; the tests caught all 56 bugs planted on purpose in the code. **Done when**,
  checked live in the browser: a real CSV (semicolons, decimal commas, Cyrillic names, a
  blank cell and a typo) read as 150 rows × 5 columns, the blank and the typo found with Show
  and fixed in their cells, trained (93.3 % on new data), saved on the server (format 3,
  10 KB) and opened back; ten thousand rows scroll at the screen's rate (a typical frame
  13 ms, 95 % within 20 ms, even flung 30 rows a frame), and so do all 60 000 MNIST pictures.

### Stage 28 — Your table wired to the network · **DONE (2026-12-02)**
Any table plugged into a network — and checked before it trains.
- **The Wiring view** (Data → Wiring): the table's columns on one side, the network's Input
  and the **target** on the other; a column is dragged where it goes — or sent with its
  buttons — and the Input takes its columns in order. It starts from Stage 9's rule: the
  last column is the target, the number and category columns before it feed the Input. A
  new table with other columns starts the wiring over; one with the same columns keeps it.
- **The task follows the target:** a category trains **classes** (names numbered in order,
  whole numbers as they are); a number trains **regression** — with the squared (MSE) or the
  absolute (MAE) error, on the target scaled by the training rows — and the result tells R²
  (1 = every value right, 0 = no better than the mean) and the average error in the
  target's own units; so do the Output's badge and the final test. Try it takes a row of
  the table's values ("60; 2; Центр; 10; 2010; 8") and gives the number.
- **How each column becomes numbers:** as it is, 0…1 (min-max) or z-score; a category as
  one-hot flags or as a number; empty cells refused, or filled with the mean, the median,
  the most frequent value or zero, or their rows dropped; log(1 + x). Everything learned
  from the data — scales, fill values, the target's scale — comes from the training rows
  only.
- **The checks** before anything trains — errors (training would refuse), warnings and
  notes, most with a one-click fix: no target, no inputs, a wired column that is gone, the
  target among the inputs, free text, empty cells, a logarithm of a negative number; the
  inputs' width against the Input, more classes than the network gives scores, more than
  one output for a number (these fix the network itself — the Input's shape, the last
  layer's outputs — and Ctrl+Z undoes them); a constant column, a column wired twice, two
  identical columns; an input too much like the target (leakage) or one that matches a
  later row's target (peeking into the future); numbers of very different sizes (years
  around 2000 next to a count of rooms or one-hot flags); imbalanced classes, classes with
  few rows, rows that do not train. The live check says the same from the backend
  (`mapping_*` codes), and Train refuses while an error stands.
- The wiring is saved with the project (`train.mapping`); a renamed column stays wired.
- *Video:* a chapter of compilation 2 (stages 28–32).
- **Shipped:** `mlconstructor/mapping.py` (`wire`, `fit_of`, `row_features`) and
  `cells.py`; regression in the trainer (R², the average error, a split by the target's
  quantiles), `/predict` (`row` → `value`), `/test`, `/data/preview` (the task, the
  features, the classes) and the export; 8 new error codes (83 in all); API level 28. The
  editor's `core/mapping.ts` (the wiring, its checks and fixes, the network as they see it)
  and the Wiring view (`editor/data-sheet.ts`). Tested: the backend's wiring cases the
  editor agrees with (`table-cases.json`), fits from the training rows only, every mistake
  with its code, both tasks trained end to end, tried and tested, the live check's fixes,
  the quantile split, preview, export and projects; every check triggered and every fix
  applied; the window end to end — dragging, each column's settings, the fixes of the
  network, a new table, regression's results and Try it, in Russian — 244 unit and 66
  end-to-end tests, 158 backend tests; the tests caught all 70 bugs planted on purpose in
  the code (the first pass caught 50 of 60, and the tests were strengthened). **Done
  when**, checked live in the browser: two CSV files as Excel saves them (semicolons,
  decimal commas, Russian names) trained end to end — 400 customers (will they leave: two
  classes) to 83.7 % on new data, and 300 flats (the price: regression, 8 empty cells) to
  R² 0.956 on new data and 0.945 on the final test, off by 378 (thousand ₽) on average;
  four fixes, one click each; the wiring dragged with the mouse, saved on the server and
  opened back. The live data also taught the size check: the customers' numbers as they
  were (up to ~66, next to one-hot flags) trained to 61.3 %, the flats' (years around
  2000) to R² 0.65 — so it compares magnitudes now, not spreads, and warns from 10 times
  apart.

### Stage 29 — Bigger texts: a BPE vocabulary, PDF / DOCX · **DONE (2026-12-03)**
Your text (Stage 18) at book scale.
- **Open a book:** Your text reads a PDF or a DOCX as well as a .txt (`POST /text/extract`;
  a PDF through `pypdf`, a DOCX with the standard library). A book is put back together the
  way it was written: a line that goes on joins the next, a word hyphenated across a line
  becomes whole, ligatures become letters again. A scan without text, a password, a
  damaged or foreign file, one too large — each is told with its code; the first 1,000,000
  characters are kept.
- **A BPE vocabulary learned from the text itself** (no outside service): the characters
  first, then — inside a word, never across words — the most frequent pair of neighbouring
  tokens becomes a new token, again and again, up to the chosen size (256 … 4,096). Words
  with the space before them and pieces of words become tokens, so a window of 64 tokens
  holds several times more text; the text comes back exactly, and the same text always
  gives the same vocabulary. On a book of 1,000,000 characters the learning takes about a
  second.
- **The preview shows the cut:** the text's first 400 tokens, each in its own colour; the
  text's length in tokens and how many characters a token holds; how many tokens the BPE
  learned against how many the network scores — a vocabulary too large for the model is
  told, and Fit vocabulary gives the Embedding and the LM head all of them; a window
  longer than the text is told in tokens.
- **Generation:** top-k and top-p next to the temperature (boldness).
- The tokenizer and its size are saved with the project; the export learns the same BPE,
  cuts the same windows and writes the same text.
- *Video:* a chapter of compilation 2 (stages 28–32).
- **Shipped:** `text.py` (`bpe_learn`, `text_tokens`, `text_ids`, `pick_token`, windows by
  tokens), `documents.py`, `train.tokenizer` / `train.bpe_vocab`, `/generate` with `top_k` /
  `top_p`, `POST /text/extract`, the preview's tokens, 5 new error codes (88 in all),
  `pypdf` in the requirements; API level 29. Tested: words and pieces learned inside words
  only, the text back exactly, the same vocabulary every time, a vocabulary cut to the
  network, very long pieces; windows of tokens in whole blocks, a short text told in tokens;
  top-k and top-p drawing from the likeliest; Your GPT trained on BPE and writing (top-k 1
  is the likeliest token); the export writing like the app; PDF and DOCX read — lines
  joined, hyphens mended, scans, passwords, broken, foreign and too large files told, over
  HTTP too; the editor end to end — characters or BPE in colour, Fit vocabulary to the BPE,
  a PDF opened, top-k and top-p sent, in Russian — 244 unit and 70 end-to-end tests, 164
  backend tests; the tests caught all 27 bugs planted on purpose in the code. **Done
  when**, checked live in the browser: a fairy tale typeset as a book (Chrome's PDF:
  justified, hyphenated, 3 pages) read back identical to its source, and as a DOCX too;
  with BPE (512 asked, 434 tokens learned) and Fit vocabulary a token holds 2.8 characters
  instead of one — « маленьком», « фонарщике», « Тимофей»; Your GPT trained in 9 s and
  writes in the tale's style with top-k 20 and top-p 0.9 (a text this short is mostly
  learned by heart: 98 % on its training windows, 8 % on unseen ones, and the verdict says
  so); the project saved on the server with its tokenizer and opened back.

### Stage 30 — Time series: price candles · **DONE (2026-12-03)**
Your table (Stage 27) read as price candles — a learning and research example.
- **Open an exported file:** the "Candles" dataset takes the same table as Your data — a
  CSV of candles as an exchange or a trading terminal exports it. The columns are found by
  name (Binance's `Open time`, Yahoo's `Date`, Finam's `<DATE>` `<TIME>` — a date and a time
  of day in two columns —, MetaTrader, MOEX's `begin`, Russian names) or chosen by hand; a
  moment is read from epoch seconds / ms / µs, ISO, 05.01.2024, 2024.01.05 or 20240105. The
  candles are taken in time order; repeated moments and rows with no time or price are left
  out and counted; gaps in time are found (a step 3.5 times the usual one — a weekend
  between daily candles is none).
- **Windows and the label:** a window holds the last `lookback` candles, each with the
  features you tick — return, log price, volume, range, body, against SMA / EMA, RSI,
  volatility over a period — and is labelled by what the price does `horizon` candles
  later: its direction (down / up, or down / flat / up by a threshold — classes) or its
  return in % (a number, learned by MSE or MAE). The Input takes a window flat or as a
  sequence (either way round: a Conv1d reads the features first); a window or outputs the
  network does not fit are fixed with one click.
- **Nothing leaks from the future:** a candle's features come from it and the candles
  before it; a window across a gap in time — or whose label is — is left out (unless you
  keep them: an exchange with sessions has a gap every night, and is told so); the split
  keeps time order — training, then validation, then the test — with `horizon` windows left
  out before each held-out part, so no training label reaches into it; the features are
  scaled by the training windows alone. Told before training: gaps, repeated moments,
  prices drifting out of the training range (a log price learns levels that do not come
  back), classes leaning one way — and the score to beat.
- **The chart:** the candles, the parts of the split behind them, every window's label, the
  window under the pointer with the candle its label looks at; after training, "Predict the
  held-out period" marks where the network was right and wrong over the test period, next
  to the baseline it has to beat (always the training part's most frequent direction, or
  always its mean return), with the matrix "happened → said". Try it stays off: a window of
  scaled candles is no row to type in.
- The candle settings are saved with the project; the export embeds the candles and builds
  the very same windows, labels and split.
- Honest framing everywhere: a learning and research example — not a trading system and
  not financial advice; nothing places orders or touches a wallet.
- *Video:* a chapter of compilation 2 (stages 28–32).
- **Shipped:** `series.py` (columns, moments, candles in time order, gaps, causal features,
  labels, windows, the split in time with a purge, scaling by the training windows), the
  `candles` dataset with `train.candles`, `candles` in `/data/preview`, `POST
  /candles/predict`, 3 new error codes (91 in all), the run's data key covering the
  candles; API level 30; the editor's candle panel and chart (`core/candles.ts`,
  `editor/candle-panel`). Tested: the columns found by name in exports of Binance, Yahoo, Finam, MetaTrader and MOEX, moments and times of day as exported; candles in time order, repeats and rows with no time or price left out; gaps found (a weekend is none) and the windows across them left out; the leakage checks — features and labels never look ahead, the split in time purges the horizon before each held-out part on real candle windows, the scaling looks at the training windows alone; from training to the period's predictions (the very test part of the final test, the baseline from the training part, a gap within chance told as such), a return in % (R² and the error as the final test gives them), three classes, a sequence Input either way round; the mistakes with codes and fixes (an exchange with sessions told what to untick); HTTP, a project, the export building the same windows; the editor end to end — the columns and the window sent, the chart, the window under the pointer, one-click fits, the predictions marked, in Russian — 254 unit and 74 end-to-end tests, 174 backend tests; the tests caught all 52 bugs planted on
  purpose in the code. **Done when**, checked live in the browser: a file laid out like Binance's archive (2,000 hourly candles, `Open time` in microseconds, 12 columns; made here: a real SOLUSDT export waits for a download to be allowed) read in one go — every column found and the chart at once, even before the network fits a window (the fit line offers Input 128 or [32, 4], one click). With all 1,954 windows (1,366 / 391 / 195, 2 left out) a 3-layer MLP trained in 1.5 s: 81 % on its own windows, 52 % on new ones, and the verdict says it learned them by heart; over the test period 52 % against 51 % for always «up» — told as within chance (±7 points over 195 windows), in yellow, not as a success. A return: R² −0.11 against the training mean, the sign right 53 %, «no better». A file laid out like Finam's (`<DATE>` `<TIME>`, trading hours only): 166 nights and weekends left no window of 32 candles and the message said what to untick; then 1,454 windows. The export (95 KB) carries the candles and the same windows; the project saved on the server (101 KB) and opened back with every setting; in English and in Russian. Found and fixed on the way: the preview failed until the network fitted a window (the candles now come first); after a one-click fix of the Input the facts stayed the old network's (the preview now follows the Input and the outputs); a gap within chance was coloured as a success; «1,954» read as a fraction in Russian; an hourly file with sessions gave no window and no hint.

### Stage 31 — Your own activations: a formula editor · **DONE (2026-12-03)**
Layers with your own math, kept under your own names.
- **A layer of your own:** "A layer of your own…" at the top of the palette, or "Create a layer
  from ReLU" (LeakyReLU, GELU, SiLU, Sigmoid, Tanh) in the inspector of a built-in activation —
  it opens as the formula it is in math (`max(x, a * x)` with that LeakyReLU's own slope), to
  change.
- **f(x; a, b, …):** a formula of `x` and coefficients, each with a value, a range it is kept in,
  and fixed or **learned** with the weights. An allow-list parser of its own reads it — numbers,
  x, the coefficients, pi and e, `+ - * / ^`, comparisons, 23 functions — and it is **never run
  as code**: an attribute, a string, a bracket, `eval`, `__import__` are errors at their place,
  and the place is marked. The backend computes it with torch operations; the editor reads the
  same grammar itself, so f(x) and its slope f'(x) are redrawn on every keystroke and every
  slider — and the backend's own cases keep the two in step: the same errors at the same
  places, the same values and slopes as torch's autograd, kinks included.
- **Checks:** not a number or infinite somewhere (a log or a square root of a negative number, a
  division by zero), a slope of zero on most of x from -10 to 10 (a dead function), explosive
  growth (above 10,000), no x — in the editor and, for the layers in the graph, in the Problems
  panel, with a fix that opens the formula editor.
- **My layers:** saved with a name, a description and a family; at the top of the palette, into
  the graph with a click, kept with the project and in this browser, changed or removed. In the
  graph a formula layer goes by its name and shows its formula; the inspector edits it in place
  or in the editor (one undo step).
- **Export:** a class per formula — learned coefficients as `nn.Parameter`, fixed ones as
  buffers, the range kept by clamp — giving the very outputs of the app; the exported model.py
  trains on its own.
- *Video:* a chapter of compilation 2 (stages 28–32).
- **Shipped:** `formula.py` (the parser, the torch evaluation, the checks, the export code, the
  built-in activations as formulas), the `Formula` layer, `POST /formula/check`, `formula` in
  `/layers`, `layers` in projects, 10 new error codes (101 in all), API level 31; the editor's
  reader (`core/formula.ts`) with the shared cases, the formula editor, My layers. Tested: the
  parser refusing anything outside the allow-list (attributes, strings, brackets, eval,
  `__import__`, unknown names, Unicode lookalikes) with a code and its place, nothing in the
  module running text as code, the export writing torch code from the tree; values by torch and
  slopes by autograd, the six built-in activations as formulas giving their very values, ranges
  keeping the coefficients; the checks; a network with a learned and a fixed coefficient
  training and exporting to the very same outputs, one class per formula; mistakes told at their
  node with a fix, warnings in the Problems panel; HTTP, the palette's formulas, My layers in a
  project; the editor's reader against the backend's 42 mistakes, 41 formulas at 10 points and
  12 checks; the editor end to end — a layer written, the plot, a mistake at its place,
  coefficients by name, My layers, the inspector, one undo step, a layer from ReLU, a project's
  layers, in Russian — 264 unit and 79 end-to-end tests, 181 backend tests; the tests caught all
  28 bugs planted on purpose in the code. **Done when**, checked live in the browser: a project
  Input → Linear → Formula → Linear → Output opened; the layer's editor drew max(x, 0) and its
  slope with nothing to warn about; `x * __import__(x)` refused with its place marked, `exp(x)`
  warned (22,030 at x = 10); Swish-β — x · sigmoid(b·x), b learned within 0.1…5 — applied to
  the layer and kept among My layers (the palette, this browser, the project on the server); the
  network trained in 1.7 s: 96.6 % on new data, 98.0 % on its own — «generalizes»; the export
  carries the class Swish_7f15e4 with the formula; `x * eval(x)` typed in the inspector was told
  there, and the Problems panel's «Open the formula editor» opened it at the mistake; «Create a
  layer from LeakyReLU» opened max(x, a * x) with a = 0.01 in 0…1; the exported model.py ran on
  its own — 4 epochs, 96.1 % on the final test, model.pt and model.onnx written; in Russian and
  in English.
- **Added at the user's request — the optimizers and hints on hover:** the training settings
  choose among all 16 optimizers torch has for this loop — SGD (plain, with momentum, with
  Nesterov), Adam, AdamW, AMSGrad, NAdam, RAdam, Adamax, RMSprop, Adagrad, Adadelta, Adafactor,
  ASGD, Rprop and L-BFGS (SparseAdam is left out: no layer here makes sparse gradients) — in a
  list by family. On hover each one shows what it does, its strengths, the tasks it suits, what
  to watch out for and the learning rate it usually starts well with, which one click sets when
  the one set is more than ten times away; weight decay is a setting of its own (AdamW's 0.01
  unless set). L-BFGS evaluates the batch again through a closure — a loss that stops being a number
  makes its line search step back, and a step that still breaks the weights is not taken; small
  batches are warned about; a generative network is refused with a code and a one-click fix
  (AdamW), told under the training settings before training — the live check runs again when the
  optimizer changes. The learning rate is judged against the optimizer's own (1 is right for Adadelta and
  L-BFGS). The export trains with the same optimizer and settings (`OPTIMIZER_KW`). Every layer
  of the palette — and every one of My layers — shows a card on hover: what it does, its
  strengths, when to take it; the inspector says the same under the layer's description.
  `GET /optimizers`, `pros` and `use` in `/layers`, one new error code (102 in all). Tested:
  each optimizer is the torch class it names with its settings and lowers the loss from the same
  start, AdamW's decay of 0 is passed as 0, a broken L-BFGS step leaves the weights as they were;
  through the app AdamW and L-BFGS train, the export trains with L-BFGS, the refusal for a
  generative network at training, over HTTP and in the editor's check; every layer has a hint,
  in Russian too; the editor end to end — the list by family, the card, the choice sent and kept
  with the project, the weight decay, the usual learning rate in one click, the refusal told before
  training and its fix, the layer's card after a rest and at once for the keyboard, the inspector,
  in Russian — 272 unit and 83 end-to-end tests, 185 backend tests; the tests caught all 36
  bugs planted on purpose in the code. Checked live: a network Input → Linear → Swish-β → Linear → Output on blobs trained with AdamW in 1.7 s —
  97 % on new data, 98 % on its own, «generalizes»; its export names `torch.optim.AdamW` with
  `{'weight_decay': 0.01}` and steps through the closure; with L-BFGS picked the weight decay field
  went, and «It usually starts well at a learning rate of 1 · Set 1» set it in a click; on batches
  of 64 it trained to 97.6 % with the warning about noisy steps, on all 717 rows at once in 5 steps
  and 0.13 s — 100 % on its own rows, 97.1 % on new ones (a loss of 3.05 on new rows against 0:
  it errs very confidently); a VAE with L-BFGS was told under the training settings «L-BFGS cannot
  train a generative network…» with «Train with AdamW», which chose AdamW (its decay 0.01) and the
  notice went; the VAE then trained with AdamW — 2 epochs, 220 steps, 12.5 s, an error of 0.2012
  on new pictures against 0.2015; the card on hover beside Linear, Swish-β (f(x) = x * sigmoid(b *
  x)), AdamW and Adafactor — left of the panel where the right has no room, growing upwards near the
  screen's foot; with Adam at the default 0.01 no advice shows; in Russian and in English.

### Stage 32 — Your own gradients & weighted layers · **DONE (2026-12-04)**
A layer from scratch: its formula, its weights, its gradient.
- **A slope of its own** (a surrogate gradient): a second formula s(x) of x and the coefficients —
  written, or ready-made (a fast sigmoid's, a sigmoid's slope, a box, straight through) — that
  training uses in place of f'(x): for a step, a threshold, a quantizer or a spike, whose true slope
  is zero almost everywhere. The forward pass still gives f(x); the gradient that flows back is s(x)
  (not a number there counts as none), and the coefficients keep learning by the true slope of f. The
  editor draws s(x) beside the true f'(x) and says how much of x each leaves without a gradient; the
  checks look at the slope training uses (a step with a slope of its own is not dead).
- **Layers with weights**: a formula over the features and tensors of its own — a vector [n] or a
  matrix [n, m], each size a number, `in` (the input's features) or `out` (the layer's output size),
  starting random, at zeros or at ones, learned or fixed — with `@` (a weight matrix times a vector
  of features: `W @ x`) and `mean sum var norm` over the features: your Linear (`relu(W @ x + b)`),
  a gate (`x * sigmoid(W @ x + b)`), a polynomial layer (`W1 @ x + W2 @ x^2 + b`), your own
  normalization (`(x - mean(x)) / sqrt(var(x) + 1e-5) * g + b` — the very LayerNorm). Its sizes are
  inferred and checked — numbers combine number by number when their sizes agree, a matrix
  multiplies a vector of its width — and told where they do not fit ("9 features and 16 features");
  instead of a plot the editor shows each weight's size, the output's and the numbers in them. A
  coefficient becomes a weight in one click.
- **Save a chain as a layer**: the chosen layers, one after another, into My layers as one block —
  under a name, with a description — and, if you like, in the graph as one block in their place
  (one undo step); from My layers it goes in as one Repeat node with its name and the chain inside.
- **My layers as a file**: to a file with its format and version, and back — a file from a newer
  version is refused with what to do, a layer whose formula cannot be read or whose layers this app
  does not have is left out saying why, one already there is not doubled, another with a taken key
  gets a key of its own.
- *Video:* a chapter of compilation 2 (stages 28–32).
- **Shipped:** a slope of its own and weights in `formula.py` (the grammar's `@` and reductions,
  `read_weights`, `shape_of`, `parse_grad`, the forward pass with s(x) as the gradient, the torch code
  for the export, the checks on random inputs for a layer with weights), the Formula layer's `grad`,
  `weights` and `out` (its output size inferred, a class per formula with its weights and its slope in
  the export), a block's `name`, `/formula/check` with a slope of its own and weights, layers of yours
  with a slope, weights or a chain in projects, 3 new error codes (105 in all); the editor's reader
  with the same grammar and shapes (the backend's cases: 61 mistakes, 21 sizes, 7 slopes of their own,
  7 slope mistakes), the formula editor's slope of its own and weights, "Save as a layer…", My layers
  to and from a file. Tested: a step that barely learns learning with a slope of its own (40 % → 94 %
  on new data), the export's backward giving the same slope; a linear layer, a gate, a polynomial
  layer and a normalization of your own training and exporting to the very same outputs, the
  normalization being LayerNorm's; weights, sizes and slopes of their own told at their node with
  their part and a fix; HTTP; a saved chain building with the chain's parameters, training and
  exporting as one block, a reset keeping a block's name; the editor's reader against the backend's
  cases; the editor end to end — a slope ready-made and written, drawn and compared, kept and given to
  the node; a layer with weights from a ready-made one, its sizes, sizes that do not fit, a coefficient
  made a weight; a chain saved as a layer in place of the chain (one undo step), from My layers again,
  renamed; My layers to a file and back with a newer version refused — in Russian too — 279 unit and
  88 end-to-end tests, 190 backend tests; the tests caught all 41 bugs planted on purpose in the
  code. **Done when**, checked live in the browser: a project Input → Linear 2 → «Spike» (step(x) with its own slope, the fast sigmoid's,
  k = 4) → Linear 4 → Output trained to 94.1 % on new data (96.4 % on its own rows, 2.4 s); with
  the slope of its own wiped in the inspector the very same network got 40.2 % (47.6 %) — «not
  learned yet» — and the Problems panel told the dead activation, offering a slope of its own;
  its «Open the formula editor» opened the node's formula: the ready-made fast sigmoid drew a
  green s(x) beside the true f'(x) along zero, «the true slope is zero on 100 % of x, your own on
  0 %», nothing left to warn about; a layer with weights from «Your Linear»: W 16 × 8, b 16,
  «Output: 16 features (from 8)», 144 numbers, no plot; a network Linear 12 → MyNorm (your
  normalization, 24 parameters) → MyLinear (relu(W @ x + b), out 16, 208 parameters) → Linear 4
  trained to 98.0 % on new data (99.2 %, 0.29 s), its export writing the classes MyLinear_… and
  MyNorm_… with their weights; Linear and MyNorm chosen, «Save as a layer…» named «My pair»
  turned into one block of 132 parameters that trained alike (98 %), one undo step put the chain
  back, and from My layers the block went in again with its card («a block of 2 layers: Linear →
  MyNorm»); My layers went to a file (format mlc-my-layers, version 1) and back: «added 1 layer,
  2 already there, left out: Broken (its formula cannot be read)», a file of format 2 refused; in
  Russian and in English.

### Stage 33 — Growing networks: GNG, SOINN, ESOINN, evolution · **DONE (2026-12-04)**
Networks whose size is not drawn but grows from the data — as a structure of their own
first, with every rule of their growth in plain sight.
- **A growing network** is its own kind of model (not a layer of a torch graph): nodes —
  prototypes in the input space — joined by edges that age. Its **growth rules** are
  parameters you see and change: when a node is added (every λ steps, or when an error /
  similarity threshold says so), how far the winner and its neighbours move (ε_b, ε_n),
  when an edge grows too old and dies (a_max), how errors decay (α, β), when a node is
  noise and goes (SOINN / ESOINN: similarity thresholds, density, joining subclasses).
- **Algorithms:** GNG (growing neural gas), SOINN and ESOINN (self-organising incremental
  networks: they learn online, need no fixed number of nodes and shrug off noise), and an
  **evolutionary** engine — a population of genomes, selection, crossover and mutation,
  evolving weights or whole topologies (NEAT-like). Others (GWR, growing self-organising
  maps) on the same structure.
- **Limits of expansion:** at most N nodes / edges, a node budget per step, a minimum
  distance between nodes, a stop rule (the error below a target, no growth for N steps),
  time and memory caps — reached limits are told, not silently cut.
- **Metrics to tune by:** quantization error, nodes and edges over time, clusters
  (connected components), node density and utility, the growth curve; for evolution —
  fitness and diversity per generation.
- **To watch:** the network drawn growing over the data (a 2D projection for wider
  inputs), a slider that replays the growth step by step, presets per algorithm.
- Learns from the library's datasets and your tables — without labels (clusters) and with
  them (nodes labelled by majority: a classifier); saved with the project; exported as
  standalone Python.
- *Done when:* GNG, SOINN, ESOINN and a genetic algorithm grow live in the app on 2D shapes
  and a real dataset, their growth replayable, every rule and limit shown with its effect,
  and each is tested against known behaviour (GNG covering a ring; SOINN finding the right
  number of clusters through noise; evolution improving its fitness).
- *Video:* networks that grow themselves — GNG, SOINN and evolution side by side (a chapter of compilation 3).
- **Shipped:** the growing itself in `growing_core.py`, plain NumPy — one structure (nodes joined by edges that age)
  and four sets of rules: GNG (Fritzke's: a node every λ steps where the error is largest), SOINN (one layer: an
  input beyond the winner's or the second's similarity threshold becomes a node, noise goes every λ steps), ESOINN
  (node density, subclasses by peaks of density, the paper's merge rule — the density counted in mean edge lengths
  with a contrast k of its own, as the paper's units blurred our shapes' densities together; a node newer than a
  period that bridges two others is not taken for noise) and a genetic algorithm (a genome a set of nodes;
  tournaments, an elite, crossover by a random cut, nodes moved, added or removed; fitness the cover in units of the
  data's spread — or the labels' accuracy — minus a cost per node; diversity by fingerprints). Every rule counts
  what it did, every limit — nodes, edges, a budget per period, a minimum distance, memory, time, the target error,
  no growth — says when it was first reached and how often. The app's side (`growing.py`): the catalogue (24 growth
  rules, 9 limits, 7 shapes, 6 presets — in Russian too), `GET /growing`, `POST /grow`, `/grow/stream` (the
  snapshots live, grown in a thread of its own in the request's language; a reader gone stops it) and `/grow/export`
  (the core copied whole, so the script grows the same network); the project's rows (the training part grows it,
  the validation part scores its majority labels; wide rows drawn in their main plane; tables standardized by
  default, pictures not); a grown network kept with the project (`growing`). The editor's «Growing network» window:
  the algorithm, presets, the data, every rule and limit with what it does and, after a growth, what it did — in the
  page's language and numbers, a kept network's too; the network grown live over the data, a slider and «Play» to
  replay it, its numbers per snapshot and their curves (for evolution the fitness and the diversity per generation);
  «Keep in the project», «Python». Tested: GNG covering a ring (60 nodes at radius 0.93–1.07, no point of the circle
  further than 0.097 from a node, one piece), SOINN finding 4 clusters through 10 % noise on 4 seeds of 4 with every
  held-out point right, ESOINN keeping 4 big clean clusters, evolution improving its fitness (−0.244 → −0.206, never
  falling, the diversity 0.62 → 0.23), every limit told, the same seed growing the same network, the stream the same
  as one call, the export grown again in a process of its own, pictures left as they are; the editor's words and
  numbers for every effect, the window end to end — growing live, replaying, ranges kept, algorithms and presets, the
  project's rows, kept and opened again, the export, a refusal told, in Russian — 292 unit and 92 end-to-end tests,
  197 backend tests; the tests caught all 41 bugs planted on purpose in the code (39 at first: one turned out to
  equal the working code and was replaced, one slipped past a test that did not redraw the page — the test is
  fixed). Told as it is: on our
  shapes ESOINN does not part two overlapping clusters reliably — its density contrast k is a rule shown with its
  effect, not a promise. **Done when**, checked live in the browser: «GNG covers a ring» grew live over 1,500
  points — the window caught it at step 14,718 of 20,000 with «Stop» — into 60 nodes on the ring, 88 edges, one
  cluster, the quantization error 0.0543, in 1.5 s; under λ «nodes inserted every λ steps: 58», the node limit lit
  up: «the node limit (60) was reached at step 5,900; insertions skipped: 142»; «Play» replayed it snapshot by
  snapshot, a marker moving along the curves; SOINN on four clusters under 10 % noise: 59 nodes, 4 clusters, 100 %
  of the held-out points right, «nodes removed as noise: 3,215», its node count a saw-tooth; ESOINN: 4 clusters, 4
  subclasses; on overlapping clusters with k = 5 it cut 25 edges between subclasses yet stayed one cluster (98 % by
  its labels); evolution without labels: the best fitness rose in 18 generations of 60 (−0.2056 at the end), the
  mean following it, the diversity falling, in 0.8 s; GNG on two moons, nodes labelled: 80 nodes, the moons two
  clusters, 100 %; on a real dataset — the project's MNIST rows (2,800 pictures of 784 numbers to grow on, 800 held
  out): 100 nodes in 4.5 s, 83 % of the held-out pictures right by their nearest node as they are, 75.4 %
  standardized — so pictures are no longer standardized by default; kept in the project (552 KB on the server) and
  shown again when the project opened; the export grew the ring again in a process of its own — «the same network
  as in the app: True»; in Russian and in English.

### Stage 34 — Growing networks in the graph: inputs and outputs · **DONE (2026-12-08)**
- A growing network becomes a **node on the canvas**: its input is a vector — raw features
  or another layer's output (an encoder's embedding); its output is chosen — the winner's
  id, distances to the nearest nodes, a one-hot or soft assignment, the winner's prototype
  (a quantized vector), a cluster label.
- Wired both ways: an ML encoder feeding a growing network (CNN features → SOINN
  clusters), a growing network feeding an ML head (prototypes → a Linear classifier, RBF
  units); shapes inferred, the live check knows them.
- The training order made explicit: growth phases and gradient phases — frozen,
  alternating or joint — and what each one sees.
- *Done when:* an encoder → growing network → classifier graph trains end to end in the
  live app and exports, and every output mode is tested.
- *Video:* an encoder, a growing network and a classifier in one graph.
- **Shipped:** a growing network as a node of the graph — `GrowingNet` (`layers/growing.py`, the family «growing
  networks»): its input a vector (a wider input is flattened), its nodes kept in the model's own buffers — the
  prototypes, which of them are alive, their clusters and edges, the input's scale — so they are saved with the run's
  weights and in the export. It grows with Stage 33's code, now streaming batch after batch (`growing_core.Stream`:
  GNG, SOINN or ESOINN; the first rows become its first nodes; a network loaded from its weights grows on; the
  genetic algorithm grows only outside the graph). Seven outputs: a soft assignment (a softmax of minus the squared
  distance, its width counted in mean edge lengths), the one-hot winner, RBF units, the distances to the k nearest
  nodes, the winner's prototype (the gradient passes straight through to the layers before it), the winner's cluster
  and its number; the last three give no gradient, and the live check says so (`growing_no_gradient`, its fix an
  output that does). The training order is a setting: grow and learn together (every batch a growth step and a
  gradient step), grow first (the first epochs only grow, then the network stays as it is while the head learns),
  take turns; the trainer runs a growth phase without a gradient step, and an order where growth takes every epoch
  is told (`growing_order`). The growth rules are Stage 33's, set in the node, each in its range, the choices named
  in the page's language; after training the inspector tells what grew — nodes, edges, clusters, rows grown on, what
  every rule did, every limit reached. The export writes the growing code into the script (then it needs torch and
  NumPy), phases and all. In the library, «Encoder + growing network» (`growing_cnn`): a small CNN turns every digit
  into 32 numbers, GNG grows up to 64 prototypes among them and puts the nearest one in each vector's place, a Linear
  reads it — 93.3 % on MNIST in 4 epochs on the CPU; with a soft assignment instead it stays at 23–37 %, told as it
  is. Tested: every output's shape, numbers and gradient, wrong settings and a picture told; every order grows and
  learns when it should; encoder → growing network → classifier on clouds trains end to end — 95 % with a soft
  assignment, 96.9 % with RBF units, 98.1 % with the prototype on the validation rows — and its export trains alike;
  two new codes (107 in all), every fix checked against the editor (75 cases).
- **Fix-ups asked on 2026-12-08** (the user's screenshot and words): «Connect a new Input for “condition”» on a FLUX
  block whose only connection was its condition gave it a second condition, and the error stayed — now the
  connections a layer of several inputs has keep the inputs their shapes fit (a lone condition stays the condition),
  a loose Input or a new one takes each free input, the new Input's shape is one the whole layer takes with its
  settings (528×64 tokens for FLUX), the connections are put in the inputs' order, and a new node never lands on one
  already there. The growing window grows on the columns of your table you choose — inputs ticked, the target
  picked: a category labels the nodes by its classes, a number by four ranges cut at its quartiles, or no target —
  or, on another dataset, on the features listed by number («1-4, 7»). «Edit as my dataset»: a built-in dataset
  copied into a table of your own — the very numbers training sees, the label a category, wired as the dataset was,
  as many rows as a table holds (`POST /data/copy`) — while the built-in dataset stays as it is. Settings are saved
  as they change — the growing window's and text generation's with the project too (`editor.settings`, written only
  when there are some) — and each part has «Defaults»: the growing window and generation with «Undo the reset»,
  training (epochs, optimizer, learning rate, batch, samples, checks, early stop, device, checkpoints — the data
  stays) and a layer (a block keeps its inner layers) as one undo step (Ctrl+Z). Found while checking live, and
  fixed: a copy of MNIST learnt worse than MNIST itself (47.6 % instead of 63.0 % on its training rows) — its 0…255
  pixels were scaled column by column, so a border pixel rarely lit was stretched like a central one; now the copy
  holds the numbers training sees and learns exactly as the dataset does (the same curves to the last digit). Tests:
  305 unit and 100 end-to-end, 202 backend tests; the tests caught all 38 bugs planted on purpose in the code (37 at first: a connection that fits its input as it is could be moved onto another one through a transform — a test for it is added).
- **Done when**, checked live in the browser: «Encoder + growing network» trained on MNIST in 6.3 s (176 steps) —
  93.3 % on the rows it never saw, 93.4 % on its training rows; the inspector told what grew: 64 nodes, 264 edges,
  one cluster, 11,200 rows grown on, 62 nodes inserted by «every λ steps», «the node limit (64) was reached at step
  6,300; insertions skipped: 50»; its export (1,567 lines, the growing code inside, torch and NumPy) compiles. The
  fix-ups: the user's FLUX graph — «Connect a new Input for “tokens” (528×64) (“input_2” stays on “condition”)», then
  «No problems», the new Input beside the old one; MNIST copied as your own table (512 rows, 784 features →
  «label») and learnt on exactly as MNIST — 54.9 % on new data and 63.0 % on training rows both times, the same
  losses 1.4434 / 1.3739 — with a question before your table was replaced; the growing window on a table of your
  own: x1, x2, x3 without «id», the nodes labelled by «label» — 3 numbers a row, 60 nodes, 84.5 % of the held-out
  rows right; the number x3 as the target — taken out of the inputs, four ranges, 25 % (x3 cannot be told from x1
  and x2 in that table, and the window says it as it is); the settings kept when the window closed and in the
  project on the server (`editor.settings.grow`: the columns, λ = 250), «Defaults» and «Undo the reset»; training's
  «Defaults» and Ctrl+Z (9 epochs back); a layer's «Defaults» (a Linear 128 → 64, the shapes after it redrawn) and
  Ctrl+Z; in Russian.

### Stage 35 — Hybrids: evolution tunes how a network is trained · *research* · built 2026-12-18, the acceptance not met
A research stage: thought through and agreed in a design note before it was built.
- **The hybrid: evolution tunes the training of the project's network** — a genetic
  algorithm searches the learning rate, the batch size, the optimizer, weight decay and
  each Dropout's share; the network itself — its layers and their widths — stays as it is.
- **A control of the same size:** a random search with as many copies, shown beside the
  evolution whatever it finds.
- **An experiment journal:** every copy with its settings, its honest score on the
  validation part (never the test part), its cost and its lineage — where each setting
  came from; the same seed gives the same journal, and the search can be replayed.
- **The final check, once, at the end:** the project's settings, the evolution's best and
  the random search's best trained anew on three new seeds with the project's full
  budget and measured on the test part the search never read — the mean, the spread, and
  «better» only when the gap is wider than the spread.
- *Done when:* the evolution beats the project's settings on the test part, on average
  over three seeds and by more than the spread (MNIST, 4,000 rows), in the live app; the
  comparison with the random search is shown whatever it is; the search replays.
- *Video:* evolution tunes a neural network.
- **Built:** the Hybrids window (a button on the top bar, beside «Growing network») and `evolve.py` on the
  server. What evolution may change is what the project's training already has — the learning rate (on a log
  scale), the batch size (powers of two), the optimizer (eight by default; any that trains in batches can be
  ticked), weight decay and the share of every Dropout — each shown with the project's value and its range; the
  network itself is never changed. A genetic algorithm — the project's own settings as the first copy, tournament
  selection, crossover and mutation, the best copies carried over (8 × 6 by default: 38 copies trained) — and a
  random search of the same size run side by side: every copy trains on the project's rows with the project's
  seed and is scored on the validation part; the test rows are never read during the search (a test turns them
  into NaN and the search's numbers stay the same). The journal keeps every copy with its settings, score, time
  and lineage — where each setting came from; the same seed gives the same journal, «Replay the search» plays it
  copy by copy, «Apply» puts a copy's settings into the project (Ctrl+Z takes them back). The final check, once,
  at the end: the project's settings as the search found them, the evolution's best and the random search's best,
  each trained anew with the project's full budget on three new seeds (new starting weights and a new order of
  batches; the same rows and the same split) and measured on the test part — a table with the mean and the spread,
  and verdicts in words, «better» only by more than the spread between the seeds. It refuses in words when there is
  no test part, when the rows or their split changed since the search, for a knob the project has not or a value
  the search could not have tried. «Export .py» writes the network with a copy's settings. **The acceptance** (a separate stand of the live app, Chrome,
  2026-12-18, on the CPU): MNIST, 4,000 rows (2,800 training, 800 validation, 400 test) with the settings a new project
  starts with (3 epochs, learning rate 0.01, batch 64, Adam, Dropout 0.5). The search 8 × 6 — 75 networks trained in
  43 s (50 s on a repeat), the backend's peak memory 626 MB; on validation the project 90.5 %, the evolution's best
  (#64: 0.0125 · batch 32 · RAdam · decay 0.00109 · Dropout 0.4) 91.9 %, the random search's best (#11) 92.1 %. The
  final check — 9 networks in 8.7 s — on the test: the project 90.8 % (the spread between the seeds 0.5 points), the
  evolution's best 90.0 % (1.2), the random search's best 90.4 % (3.0); every gap within the spread: here the evolution
  does **not** beat the defaults — the 1.4 points it gained on validation did not carry over to the test (the winner's
  curse the final check is there for). The same seed gave the same journal, all 75 copies, and the same final check to
  the last digit; «Replay the search» plays it. With weaker settings — 1 epoch, learning rate 0.001, Dropout 0.3 (the
  project of the video): the search 26 s, the final check 5 s; on the test the project 78.4 % (spread 1.3), the
  evolution's best 85.1 % (+6.7 points, more than its spread of 5.8), the random search's best 86.7 % (+8.3, more than
  3.2); the evolution and the random search within the spread of each other.

### Stage 36 — Train in Google Colab · 36.1 **DONE (2026-12-18)** · 36.2 **DONE (2026-12-21)**
The network built in the editor trains in the user's own Google Colab, on Google's GPU, so an
editor open to everyone never trains on its own server. Colab's rules allow a notebook the user
runs, not a web app served from it — so the editor hands Colab a task, and a notebook trains it.
- **36.1 — the Colab button and the notebook** · **done (2026-12-18).** The **Colab** button
  beside **Train** saves a *task file* (`<project>.colab.json`: the graph and its training setup
  exactly as Train sends them, the project's name, the editor's language) and opens
  [`colab/ml_constructor.ipynb`](colab/ml_constructor.ipynb) from this repository in Colab. The
  notebook clones the repository and trains with the backend's own code, prepared as the server
  prepares `/train` (`device: auto` — the GPU when Colab gives one; a run's starting weights and
  its checkpoint stay with the backend that kept them, so in Colab the network learns from
  scratch): the epochs as they finish, the curves, the final test on the held-out rows, and the
  weights (`.weights.pt`) downloaded, to load back with **Load weights**; the PyTorch code
  (`.py`) waits in Colab's Files panel. It speaks the editor's language; a file that is not a
  task, or a graph that cannot train, is refused in words, without a traceback. Before anything
  leaves the editor, the button asks for the same data Train asks for; when the browser blocks
  the new tab, the notebook's link is given in words; the steps stay on screen until closed.
  **Checked in Colab** (a free T4, 2026-12-18) with the task of the project «Гибриды: MNIST с
  Dropout» (4,000 rows, 1 epoch): trained on the GPU in 8.6 s with the MNIST download, 80.8 % on
  validation, 77.5 % on the 400 test rows.
- **36.2 — the editor as a static site** · **done (2026-12-21).** `ng build --configuration static`
  makes the editor a site with no backend at all: the shapes, the parameter counts, the problems and
  their one-click fixes, the connection inspector, the smart adapters and opening a project file are
  worked out in the browser by a TypeScript port of the backend's own code
  (`frontend/src/app/core/offline/`) — the same texts in English and in Russian; the catalogues, the
  library and the backend's Russian texts are baked into JSON by `backend/tools/offline_bake.py`.
  Networks train only in Colab: **Train in Colab** is the main button, and Train, Run once, Export,
  Growing networks, Hybrids and Load weights wait in the full version the page links to on GitHub,
  as do PDF and DOCX, the rows of a built-in dataset and the BPE vocabulary hint. **Checked**: the
  port gives the backend's very answers on 507 cases (the library, every layer on five shapes, the
  broken graphs in both languages, 58 variations — the diagnosis, the adapters and the inspector of
  every edge) and on 72 project files (old formats, broken ones, your own layers); in Chrome the
  static build opens the templates, builds, repairs, opens a flagship at its real size and a project
  file, in English and in Russian, without a single request to a server. A project file is checked
  more lightly than by the backend's model (a hand-broken one may be refused in other words); every
  new layer and every change of the diagnosis is now written twice — a backend test fails until the
  baked files and the cases are rewritten.
- **Fix-ups asked on 2026-12-21** (the user's screenshot and words): a cross-attention block and a
  FLUX block missing their second input were offered only «Connect a new Input for “context”
  (77×768)» — an Input no data goes into (training fills only a diffusion's timestep and noise). Now
  a layer missing an input gets several fixes, all from the network's own data: a layer nearby
  through a converter on the connection (as it is, a sequence's mean, a vector as a sequence, an
  image read as a sequence, each channel's mean, flattened) — the end of a branch whose output goes
  nowhere first, then the nearest — or the data its first input gets, through a converter and a new
  Linear; a new Input only for what training fills itself, or when nothing in the network fits. The
  user's graph: three fixes for the cross-attention block, three for the FLUX block after it, and
  after two clicks the network builds with no warning left; the editor applies every fix as the
  backend does (76 cases), and the static site offers the same.
- **36.3 — one click** *(next)*: the task reaches Colab through the user's Google Drive instead
  of a download.

### Stage 37 — The manual: a tab of its own and a «?» at every field · **DONE (2026-12-23)**
Asked on 2026-12-22: detailed documentation of the whole constructor in a tab of its own, and a
question mark at every field that leads to the very place in it that is about that component; each
description says what it is, why it is needed, how to use it, its limits, how it works in detail,
and ends with two examples, a simple one and an advanced one.
- **The Manual tab** beside **Editor** (the editor stays as it was: hidden, not closed, with a
  window open in it put aside too and back on return; its keys do not act on the hidden canvas,
  Ctrl+S still saves): a search over every word (all the words must be found; ё = е), the contents
  by group — getting started, the canvas, the layers by the palette's families, connections,
  checking the network, training, optimizers, data, results, growing networks, the windows —, the
  path, **Back**, the parts of a topic as chips, its settings as links, **Previous** / **Next**. The
  text is loaded only when the tab opens, one chunk per language.
- **147 topics in each language**: the 66 layers of the palette, the 11 conversions a connection
  can make and the diagnosis, every training setting, the 16 optimizers, the 8 datasets, the
  results, the growing networks with their rules and limits, the windows (Data, Candles, your own
  layer, My layers, Hybrids, Growing network) and five guides (what it is, the first network, the
  screen, data shapes, the online version). Every component answers the six questions; 269 example
  networks, the same in both languages, open with **Open in editor** as a new project — a new
  project's training settings with the example's own on top (asked first when the project has
  unsaved changes).
- **The «?»** stands next to every field, switch and title of the editor and of its windows (121
  places in the templates, the title of each window among them; the layer's settings, the
  connection's, the dataset and the optimizer chosen, a growth rule are followed as they change). It
  opens the topic at that very setting and highlights it; Ctrl+click opens it in a new browser tab
  (`?doc=topic#anchor`). The layer's «What does this layer do?» got **More in the manual**.
- **Written as Markdown** (`docs/manual/{en,ru}/…/*.md`: a front matter and the six parts, the
  examples as `mlc-graph` blocks with the numbers their text gives), baked into
  `frontend/src/app/core/manual/manual.{en,ru}.json` by `node tools/build-manual.ts`.
- **Checked**: the .json is what the Markdown gives; both languages have the same topics, anchors and
  example graphs; every layer of the palette and every one of its settings has its place, and both
  examples of a layer use it (on the canvas or inside a block); every link leads to a topic and an
  anchor that exist; every example network builds with the offline engine of 36.2 — with the
  parameter count and the output shape its text gives; every «?» of the editor and its windows, for
  every layer, connection, dataset, optimizer, growth rule and knob it can show, leads to a topic
  and to a place in it, in both languages; the search; and end to end, in the editor: a «?» opens the
  manual at its setting and leaves Ctrl+click to the browser, an example opens as a project with its
  own settings, a window's «?» puts the window aside with the editor, the editor's keys leave the
  hidden canvas alone, the manual speaks Russian.

### Stage 38 — Loose ends the manual turned up · **DONE (2026-12-23)**
Writing the manual (stage 37) turned up 22 places where the constructor did not do what its text
had to say; asked on 2026-12-23 to fix them.
- **Every message in the language of the screen.** The last English texts of the server (the
  diffusion, language-model and sequence layers; a triplane that gets the wrong number of planes)
  and of the editor (a project's copy, "Downloaded", a block with no name — «Блок ×N»), and a test
  that fails when a layer's message skips the translation. In Russian a number is written the
  Russian way — 0,5 and 1 234 — in the messages, in the fixes («Задать p = 0,5»), on the Output
  badges, in the probabilities of «Попробовать» and «Внутри модели» and in the samples; a
  connection's presets say «1 шаг» / «24 шага».
- **The training fields keep their limits** (epochs 1–100, learning rate 0.000001–10, batch
  1–4 096, rows 16–100 000, pictures to draw 1–64 and their steps 1–1 000, text to write 1–2 000):
  a number outside them is not taken while it is typed, and leaving the field puts the value back
  into its range; a project file's numbers are brought into it too.
- **A layer's settings are checked when the network is built.** A number outside its limits — a
  stride of 0, a padding of −1, a KL weight below 0, a β of 1, a latent scale of 0, a growth rule
  outside its range — stops the build with a message that names the setting and offers its default
  and the nearest limit; so do a pooling's padding over half its window and an adaptive pooling to
  0×0. Before, some of them answered «Internal Server Error», others built a network that failed
  once it ran.
- **Batches.** The training rows are counted the way training splits them (359 of 512, not 358).
  Rprop and L-BFGS, which take every step on all the data, no longer hear that the batch is bigger
  than the data; they are warned when it is smaller, with two fixes: one batch of all the rows, or
  Adam. L-BFGS with Dropout is warned too (it measures the loss several times per step, and the
  dropout switches off other numbers each time). A last batch of one row joins the batch before
  it, so BatchNorm no longer fails on it (70 rows at a batch of 69: one step) — in the editor and
  in the exported script alike.
- **Smaller ones.** FLUX's double-stream block takes txt_len 0; the Colab tip of the online version
  says the weights are loaded in the full version; removing a layer from My layers asks first;
  «Попробовать» counts all the numbers of the Input's shape (6 for [2, 3]); a generative network
  exported on data the script does not carry says so in a comment; requirements.txt asks for torch
  2.5 (Adafactor; RMSNorm needs 2.4).
- **Checked**: the backend's 216 tests — among them the 55 broken graphs, the two new ones each
  explained and repaired by its first button; the editor without a server answers as the backend
  on all 511 cases and applies its 80 fixes the same way (these cases found that copying a fix
  turned Python's floats into objects in the static editor, so its switch to Adam was dropped);
  the manual's 147 topics in both languages with their 269 example networks; the editor's tests;
  and in the browser, on the static site: the training fields keep their limits, Rprop with a
  batch of 32 gets its warning and its first button sets 700, the presets say «1 шаг» / «24 шага»,
  My layers asks before removing, the Colab tip names the full version, and a GRU with a hidden
  size of 0 is stopped with its three fixes.
- **Left as tasks of their own** (they change how models learn): the MoE router's bias, which gets
  no gradient, and top_k 1 with renormalisation; PredictClean before Output in a network being
  trained; AdaLayerNorm on a picture C×H×W; «Переподключить входы» by the meaning of the ports.

### Stage 39 — The four loose ends that change how models learn · **DONE (2026-12-24)**
The four places stage 38 left as tasks of their own; asked on 2026-12-24 to take them on.
- **MoE balances its experts.** The sigmoid router's balancing bias got no gradient, and nothing
  else moved it. It now follows DeepSeek-V3's rule, with no extra loss: after every training step
  an expert that got fewer tokens of the batch than the average has its bias raised by the new
  "Balancing speed" setting (0.001 by default, 0 turns it off), and one that got more has it
  lowered — once per step, L-BFGS included. The optimizer leaves the bias alone, and evaluation
  does not move it. The exported script does the same: `balance_experts(model)` after every step
  when a sigmoid router is there. One expert per token with renormalisation (its weight is then
  always the same, so the router learns nothing) is warned about, on the canvas and inside a
  Repeat block, with two fixes: renormalisation off, or two experts per token.
- **PredictClean before the Output** of a network that learns by diffusion is no longer trained:
  training would fit a clean picture to the noise. The reason names the layer, and its fix takes
  the layer out and connects the predicted noise to the Output in its place, keeping that
  connection's transform (the 784 → 1×28×28 fold).
- **AdaLayerNorm on a picture C×H×W** used to build and then fail on its first run. Auto now
  flattens the picture into a vector; Direct stops the build with an error that offers Auto,
  "Flatten to a vector", a pooling or reading the picture as a sequence.
- **«Переподключить входы» by the meaning of the ports.** The fix used to take the first order in
  which the shapes fit. It now takes the order whose inputs look most like their ports — by the
  nodes' names (an Input's own name too) and by the layers they come from (Add noise gives the
  noisy latent, a U-Net the predicted noise, a VAE encoder a clean latent, a Timestep embedding a
  condition) — with each connection keeping its own transform; two equally good orders are both
  offered. When the shapes fit but the names say otherwise, a new warning says so. A port is named
  in the screen's language («AdaLayerNorm, вход «tokens»»).
- **Checked**: the backend's 218 tests — among them the 59 broken graphs, the four new ones each
  explained and repaired by its first button, and two new tests; the editor without a server
  answers as the backend on all 519 cases and applies its 86 fixes the same way; the manual's 147
  topics in both languages with their 269 example networks (MoE, PredictClean, AdaLayerNorm, Add
  noise, Input, suggestions and training updated); the editor's tests; and in the browser, on the
  static site: the MoE warning and its first button, "Balancing speed" under "Advanced",
  PredictClean before the Output and its fix (training becomes available, the fold is kept), an
  AdaLayerNorm on a picture with Direct and its fixes, and inputs in the wrong order reconnected.
- **Fix-up of 2026-12-24** (found while checking this stage in the browser; fixed at the user's
  go-ahead): a greyed-out "Train in Colab" ("Colab" in the full version) named no reason — its hint
  spoke of Colab in general, and why training was off was written only in the Result section. Its
  hint now says what Train's says: the reason itself (a PredictClean right before the Output,
  several inputs…), or, for a network over the 25 million parameters training allows, "Too big to
  train in Colab: over 25 million parameters…" with what to do instead. The manual's page on Colab
  says so too.
- **Fix-up of 2026-12-27** (the user's screenshot of a network that would not build: "something does
  not add up"). A 32×96 sequence went into a Patch embedding; "auto" folded it into a 1×32×96
  picture, which makes 2×6 patches, and the Unpatchify after it took a square number of patches only
  — with no fix offered. Now:
  - Unpatchify has "Rows of patches" (0 = a square, as before): the patches of a picture that is not
    square go back together as a rectangle, in the exported script too;
  - the problem says how many patches it takes ("12 patches do not form a square: that takes 9 or
    16") and offers several ways out, each tried on a copy of the network first: put the patches
    together the way the Patch embedding cut them (2×6), fold the sequence into another picture on
    the connection above (3×32×32), or put a learnable projection on the connection;
  - the connections say on the canvas what they do ("→ 1×32×96") when the network does not build too;
  - "auto" on a sequence tries every picture its numbers make, as it did on a vector, not only the
    first one;
  - the same dead end is gone elsewhere: a head count that does not divide the token (Attention
    block, Cross-attention block, DiT block, GQA), a picture whose sides a VAE encoder cannot halve,
    an odd first axis before VAE sampling, a whole picture or a vector into an Unpatchify. A test
    goes over the palette with 13 kinds of data and fails if a layer's problem comes without a button
    (the exceptions are layers whose data has to be made for them: Conv3d, Timestep embedding and
    the triplane layers);
  - a button with a count that fits calls the setting what its field calls it: "Set “Heads” to 7
    (28 ÷ 7 = 4 numbers per head)", not "Set heads to 7".

---

## Как это работает (кратко, по-русски)

ML Constructor — визуальная IDE для сборки нейросетей, «ComfyUI для нейросетей»:
перетаскиваешь блоки-слои на холст, соединяешь в архитектуру, жмёшь **Train** —
Python-бэкенд на **PyTorch** собирает граф в настоящий `nn.Module`, обучает его и
возвращает результат на страницу, без единой строки кода. Самостоятельный
опенсорс-проект (PolyForm Noncommercial), поднимается по README.

### Этапы развития
Разработка идёт **этапами**; каждый завершённый этап — самостоятельный демо-инкремент:
документируется, тестируется, деплоится в живое приложение, публикуется на GitHub и
превращается в озвученное видео на каналах проекта.

* **Этап 0 — v1, сквозной срез · ГОТОВО (15.11):** редактор → PyTorch → обучение →
  результат; 9 слоёв, одна цепочка, вывод форм, accuracy 1.0 в живом демо.
* **Этап 1 — Ветвление и слияния (DAG) · ГОТОВО (17.11):** от цепочки к направленному
  графу; ноды-слияния `Add`/`Concat`, ветки, skip/residual-связи, параллельные пути.
* **Этап 2 — Богаче каталог слоёв · ГОТОВО (17.11):** Dropout, пулинг, доп. нормализации
  и активации, `ConvTranspose2d`.
* **Этап 3 — Последовательности · ГОТОВО (17.11):** `Embedding`, `RNN`/`LSTM`/`GRU` на
  соглашении `(L, F)` (`batch_first`); выход — последний шаг `(hidden,)` или вся
  последовательность `(L, hidden)`.
* **Этап 4 — Внимание и трансформеры · ГОТОВО (17.11):** `MultiheadAttention`
  (self-attention), `TransformerEncoderLayer`, синусоидальное `PositionalEncoding`
  — всё сохраняет форму `(L, E)`; собирается и обучается небольшой трансформер.
* **Этап 5 — Умные адаптеры · ГОТОВО (17.11):** согласование форм на стыках — бэкенд
  `/suggest` предлагает ноду-адаптер (первый — Flatten), редактор показывает подсказку
  и вставляет её в один клик; каркас открыт для reshape/пулинг/dtype-адаптеров.
* **Этап 6 — Блоки и повторы · ГОТОВО (17.11):** нода `Repeat` держит внутреннюю
  линейную цепочку и штампует её **N×** (переиспользует материнский класс `Block`),
  ведёт себя как обычный слой; в редакторе — нода Block с редактором внутренней
  цепочки (добавить / убрать / править слои, задать N).
* **Этап 7 — Библиотека архитектур · ГОТОВО (18.11):** готовые **MLP**, **CNN**,
  **ResNet** (skip-связи — настоящие ноды-слияния `Add`) и **мини-GPT** (эмбеддинг
  + позиционное кодирование + стопка трансформер-блоков через `Repeat` из Этапа 6),
  отдаются по `GET /architectures`; выбираешь — и архитектура ложится на холст
  обычными **редактируемыми нодами**: каждый слой, каждый повтор, каждый skip можно
  перенастроить. Каждая собирается и обучается от начала до конца.
* **Этап 8 — Датасеты, превью данных и экспорт · ГОТОВО (18.11):** увидеть данные и
  забрать модель с собой. Слой датасетов кормит и тренер, и новое **превью данных**
  (`/data/preview`): модалка с точным форматом (форма входа, dtype, число классов и
  примеров) и несколькими **настоящими строками** выборки, на которых учится сеть.
  **Выбор датасета** (`blobs` — разделимые кластеры; `shells` — нелинейная радиальная
  граница), результат рисует **кривую точности** по эпохам рядом с loss, и в один клик —
  **экспорт автономного PyTorch** (`/export/pytorch`): настоящий `nn.Module`, собирающий
  весь граф (ветки, слияния `Add`/`Concat`, блоки `Repeat`), плюс цикл обучения — без
  зависимостей, кроме torch. Проверено сквозными тестами: каждая архитектура
  экспортируется в код, который собирается в ту же модель.
* **Этап 9 — Свои данные и экспорт модели · ГОТОВО (19.11):** обучай на своих данных и
  забирай обученную модель. **Кастомный датасет**: вставь или загрузи строки (в каждой —
  признаки, затем метка класса); бэкенд парсит и проверяет их по графу (понятные ошибки при
  неверной форме/метке), модалка **Data** показывает ровно то, что ты дал, и обучение идёт
  именно на этих строках. Экспорт получил **новые форматы**: сгенерированный скрипт без
  зависимостей теперь ещё и сохраняет веса (`torch.save` → `model.pt`) и экспортирует **ONNX**
  (`model.onnx`, best-effort). Проверено сквозными тестами: свои строки обучаются до acc 1.000,
  плохие строки отклоняются, экспортированный файл пишет настоящий `state_dict` и ONNX-граф.
* **Этап 10 — Встроенные реальные датасеты (MNIST / CIFAR-10) · ГОТОВО (19.11):** реальные
  датасеты за тем же контрактом, авто-скачиваемые с официальных источников (без torchvision) и
  кэшируемые локально: **MNIST** (цифры 28×28) и **CIFAR-10** (цвет 32×32), парсинг стандартной
  библиотекой, проверка формы/классов по графу (понятное сообщение, если Input не совпал),
  превью как у любого датасета и обучение на воспроизводимом подмножестве. Проверено сквозь:
  MNIST ~0.96 на небольшом CPU-прогоне; CIFAR-10 скачивается, парсится и обучается (loss падает).
  Пикер показывает их и подсказывает нужную форму Input.
* **Этап 11 — Живое обучение: потоковые кривые и чекпоинты · ГОТОВО (19.11):** обучение стримит
  прогресс вживую — `POST /train/stream` шлёт NDJSON (`start` → по-шагово `step` → по-эпохно
  `epoch` → `done`), редактор рисует кривые loss/accuracy по мере поступления. **Чекпоинты**
  сохраняют лучшие по точности веса (ключ — по архитектуре) и **возобновляют** из них в следующем
  запуске — проверено сквозь (возобновление стартует намного ниже loss свежего запуска). Тренер
  **device-aware** (берёт CUDA автоматически, если стоит CUDA-сборка PyTorch); встроенный бэкенд
  CPU-only, поэтому реальный прогон на GPU — Этап 12.
* **Этап 12 — Обучение на GPU (явный opt-in) · ГОТОВО (19.11):** обучение может идти на
  видеокарте: бэкенд на CUDA-сборке PyTorch, а тренер принимает `device` — `cpu` (по
  умолчанию, чтобы общий сервер сам не занимал карту), `cuda` или `auto`; `cuda` без
  CUDA-устройства — понятная ошибка, после GPU-прогона веса и данные отдаются карте обратно.
  `GET /health` сообщает `cuda_available` (не открывая CUDA-контекст), редактор показывает
  выбор **Device** только при наличии GPU. Проверено на RTX 3060 Laptop GPU: небольшая CNN на
  MNIST учится **в ~9.7 раза быстрее**, чем на CPU (0.63 с против 6.15 с за 3 эпохи), живой
  стрим на CUDA работает. Заодно исправлен скрытый баг Этапа 11 — проба числа классов шла на
  CPU, когда модель уже на GPU, — с регрессионным тестом без GPU.
* **Постоянно:** высокий уровень ООП, тесты, документация, производительность.

### Фаза 2 — от конструктора к мастерской (идёт)

Фаза 1 (Этапы 0–12) построила ядро: нарисовать сеть, обучить, экспортировать. Фаза 2
превращает конструктор в мастерскую, в которой удобно жить: сохранение работы,
соединения, которые подстраиваются сами, и ошибки простыми словами, **флагманские
архитектуры** наших дней (Qwen, DeepSeek, Stable Diffusion…) и обучение генерации,
красивый интерактивный редактор, полноценный **цех данных** (таблицы, парсеры, редактор
«колонки → входы» с предупреждениями), взгляд **внутрь** обученной модели, **свои слои**
со своей математикой и **растущие сети**, которые строят себя сами. Правило прежнее: каждый этап — самостоятельный инкремент: тесты,
деплой в живое приложение, GitHub и озвученный ролик в каналах проекта.

Восемь блоков, по порядку зависимостей (Этапы 14 и 17–20 добавлены 25.11, Этапы 15–16 —
26.11, всё по просьбе пользователя, и идут раньше остальных — прежние последующие этапы
сдвинулись на семь; в тот же день флагманы и свой GPT, 17–20, встали раньше понятных ошибок,
теперь 21; блок G добавлен 03.12.2026, блок H — 18.12.2026, оба по просьбе пользователя):

- **A · Фундамент** (13–16) — сохранение работы, соединения, которые подстраиваются сами,
  честная точность на отложенных данных, повторяемые запуски с сохранением весов и
  финальным тестом.
- **B · Флагманские архитектуры** (17–20) — языковые модели наших дней, свой GPT на своём
  тексте, модели для картинок, 3D, звука и зрения и обучение, которое генерирует.
- **C · Понятность, облик и удобство** (21–24) — ошибки простыми словами с исправлением в
  один клик, новый облик, по-настоящему интерактивный редактор, русский интерфейс.
- **D · Модель в деле** (25–26) — проверить обученную сеть на своём примере и заглянуть
  внутрь.
- **E · Цех данных** (27–30) — датасеты как таблицы, универсальный редактор «колонки →
  входы» с предупреждениями и парсеры, которые собирают датасет из сырого материала
  (текст для языковых моделей, выгруженные свечи для временных рядов).
- **F · Свои слои** (31–32) — свои формулы активации, градиенты и слои с весами — под
  своими названиями.
- **G · Растущие сети** (33–35) — сети, которые сами растут из данных (GNG, SOINN,
  ESOINN, эволюция), с правилами роста, лимитами и метриками на виду; затем — как ноды
  графа, соединённые с обычными слоями; затем — гибриды: эволюция настраивает обучение
  обычной сети, рядом — случайный перебор того же размера; коллаборация и для
  исследования, и для зрителей.
- **H · Обучение в облаке** (36) — сеть, собранная в редакторе, учится в собственном
  Google Colab пользователя, на видеокарте Google: открытый для всех редактор никогда не
  обучает чужие сети на своём сервере.

| Этап | Блок | Коротко | Ролик |
|---|---|---|---|
| 13 | A | Проекты: сохранить, открыть, автосохранение — **готово** | Закрыл вкладку, вернулся — всё на месте |
| 14 | A | Умные соединения: связи, которые сами подгоняют данные, с настройками — **готово** | Соединяй что угодно с чем угодно |
| 15 | A | Честная точность: отложенная выборка, кривые «обучение / новые данные», вердикт — **готово** | Учится или зубрит? |
| 16 | A | Один seed — одни цифры; сохранить / загрузить веса; финальный тест — **готово** | Обучили, проверили, протестировали — и сохранили |
| 17 | B | Флагманские языковые модели: Qwen3, DeepSeek-V3, Llama, Mistral, Gemma — **готово** | Qwen и DeepSeek изнутри |
| 18 | B | Свой текст → свой GPT: учим на своём тексте и даём писать — **готово** | Сделай свой GPT |
| 19 | B | Флагманы для картинок, 3D, звука и зрения: Stable Diffusion, DiT, ViT, Whisper — **готово** | Что внутри у Stable Diffusion |
| 20 | B | Учим генерировать: автоэнкодер, VAE, диффузия — **готово** | Нейросеть рисует цифры |
| 21 | C | Понятные ошибки: простыми словами, почему, что делать, исправление в один клик — **готово** | Ошибки, понятные без диплома |
| 22 | C | Новый облик: дизайн-система, темы, живое обучение на холсте — **готово** | Было / стало |
| 23 | C | Интерактивный редактор: перетаскивание, мультивыделение, отмена, мини-карта — **готово** | ResNet меньше чем за минуту |
| 24 | C | Русский интерфейс (EN / RU) — **готово** | Приложение на русском |
| 25 | D | Проверка модели: нарисуй цифру — увидишь предсказание — **готово** | Нарисовал цифру — сеть угадала |
| 26 | D | Внутри модели: матрица ошибок, активации, ранняя остановка — **готово** | Что внутри у нейросети |
| 27 | E | Датасеты как таблицы: просмотр, статистика, правка, импорт — **готово** | Правим данные, как в таблице |
| 28 | E | Редактор «колонки → входы» с предупреждениями; регрессия — **готово** | Подключаем любую таблицу к сети |
| 29 | E | Большие тексты: словарь BPE, pdf / docx, токены цветом — **готово** | Скормили книгу |
| 30 | E | Временные ряды из выгруженных свечей (например, SOLUSDT) — **готово** | Нейросеть на свечах SOLUSDT |
| 31 | F | Свои функции активации: редактор формул — **готово** | Придумали свою активацию |
| 32 | F | Свои градиенты и слои с весами — **готово** | Слой с нуля |
| 33 | G | Растущие сети: GNG, SOINN, ESOINN, эволюция — правила роста и лимиты на виду — **готово** | Сети, которые растут сами |
| 34 | G | Растущие сети в графе: входы и выходы, связь со слоями — **готово** | Энкодер, растущая сеть и классификатор |
| 35 | G | Гибриды: эволюция настраивает обучение сети — построен; приёмка не пройдена | Эволюция настраивает нейросеть |
| 36 | H | Обучение в Google Colab: файл задания, блокнот, своя видеокарта в облаке — 36.1, 36.2 **готово** | — |

Сквозные правила фазы 2: пользовательские формулы разбирает **безопасный математический
парсер** — они никогда не исполняются как код; у парсеров файлов есть лимиты размера; у
файлов проектов есть версия формата, поэтому старые файлы продолжают открываться; с
Этапа 24 каждая новая строка интерфейса — сразу на английском и русском.

#### Этап 13 — Проекты: сохранить, открыть, автосохранение · ГОТОВО (25.11)
Работа больше не пропадает при обновлении страницы.
- Файл проекта с версией формата (`.mlc.json`): граф с позициями нод, настройки обучения,
  выбранный датасет (включая вставленные свои строки) и метаданные (название, описание,
  даты).
- **Сохранить** в файл, **открыть** из файла, **автосохранение** в браузере с
  восстановлением после перезагрузки, **недавние проекты**, новый / сохранить как /
  переименовать / дублировать.
- По желанию — **проекты на сервере** для своей установки (открыть тот же проект с
  другого устройства).
- Миграции формата: файлы старых версий продолжают открываться.
- *Готово, когда:* «сохранить → открыть» воспроизводит граф один в один (проверено
  тестами), автосохранение переживает перезагрузку, файл старого формата открывается.
- *Ролик:* собрал сеть, закрыл вкладку, вернулся — всё на месте; отправил файл другу.
- **Сделано:** формат `.mlc.json` с версией (формат 1; «голая» спецификация графа
  открывается как формат 0 и обновляется). Миграции живут в бэкенде —
  `POST /projects/normalize` открывает любую поддерживаемую версию и сообщает о
  неизвестных слоях, удалённых битых связях и нодах без позиций. Черновик автоматически
  сохраняется в браузере и возвращается после перезагрузки; **Save** (Ctrl+S) хранит
  проекты в браузере (этот список и есть недавние проекты), есть «сохранить копию»,
  переименование / описание и удаление; **скачать** файл и **открыть** его (или бросить
  на холст); по желанию — проекты на сервере (`GET/POST/PUT/DELETE /projects`, строгие
  имена, лимиты размера и количества, `MLC_SERVER_PROJECTS=0` выключает,
  `MLC_PROJECTS_DIR` переносит). Шаблон из библиотеки теперь начинает новый проект.
  Проверено: «сохранить → открыть» точно для CNN, GPT со вложенным блоком Repeat и
  вставленных своих строк, открытые графы собираются в те же модели (6 тестов бэкенда +
  16 юнит-тестов фронта); вживую в браузере — автосохранение переживает перезагрузку,
  файл старого формата открывается.

#### Этап 14 — Умные соединения · ГОТОВО (25.11)
Соединяй любой слой с любым — соединение само подгоняет данные.
- Соединение — самостоятельный объект: кликни по линии, чтобы выбрать её, настрой в
  инспекторе, удали (кнопкой или клавишей Delete).
- На каждом соединении есть **преобразование**. *Авто* (по умолчанию) подбирает
  простейшую замену, при которой слой-получатель примет то, что отправляет источник, —
  ничего не делает, если формы уже совпадают: развернуть картинку в вектор для полносвязного
  слоя, свернуть вектор в картинку C×H×W для свёртки, прочитать картинку построчно (или по
  столбцам, пикселям, патчам) как последовательность, взять у последовательности последний
  шаг / среднее / максимум, подогнать входы Add и Concat.
- Если разумных вариантов несколько — **селектор** с параметрами и пресетами (например,
  2×8×8 или 8×4×4); неподходящие варианты видны вместе с причиной.
- Подпись преобразования — прямо на линии; формы на нодах и линиях пересчитываются после
  каждой правки, без кнопки Build; если граф пока не собирается, мягкая подсказка говорит,
  где (нода / линия подсвечивается) и что сделать.
- Преобразования — обычные модули torch, поэтому обучение и экспорт в PyTorch используют
  ровно то, что показывает редактор. Файлы проектов переходят на формат 2 (настройки
  соединений); файлы формата 1 обновляются при открытии.
- *Готово, когда:* граф со скриншота пользователя (MLP, к которому подключены Conv2d и
  LSTM) собирается и обучается без единой ручной правки, а каждое автоматическое
  преобразование видно и меняется.
- *Ролик:* соединяй что угодно с чем угодно — сеть подстроится.
- **Сделано:** девять преобразований (без изменений, развернуть в вектор, свести каждый
  канал к числу, последовательность → вектор, свернуть в картинку, вектор →
  последовательность, прочитать картинку как последовательность, изменить форму,
  обучаемая проекция) с автоматическим выбором для обычных входов и для Add / Concat;
  `POST /connections/options` для инспектора; структурированный ответ 422 (`error`: нода,
  соединение, подсказка); Output принимает оценки классов (последовательность или картинка
  разворачиваются перед ним автоматически); слой без входа теперь подсказывает, как его
  подключить. Проверено: граф со скриншота собирается сам (→ 2×8×8, построчно) и обучается
  до точности 1.000; «авто» выбирает ожидаемое преобразование в 11 ситуациях; 24 настройки
  преобразований совпадают со своими модулями; экспорт в PyTorch воспроизводит соединения
  в точности (одинаковые выходы при одинаковых весах); все архитектуры библиотеки не
  затронуты; проекты формата 2 хранят настройки (11 новых тестов бэкенда + 17 юнит-тестов
  фронта); вживую в браузере.

#### Этап 15 — Честная точность: отложенная выборка · ГОТОВО (26.11)
Сеть выучила правило или просто зазубрила свои строки?
- Перед обучением часть строк (по умолчанию 20 %; в панели обучения **Check on new data**:
  выкл. / 10 / 20 / 30 / 50 %) **откладывается**: на них сеть никогда не учится. Разбиение
  одинаково при одном seed и стратифицировано (у каждого класса своя доля в обеих частях);
  на крошечных наборах у каждого класса остаётся строка для обучения, а если отложить
  нечего, результат прямо об этом говорит, а не падает.
- Результат начинается с точности **на новых данных**, рядом — точность на обучающих
  строках, обе потери и число строк; кривая точности показывает обе по эпохам (вживую, пока
  идёт обучение). **Вердикт** простыми словами — обобщает, переобучение, ещё не выучила, —
  а если отложенных строк слишком мало для вердикта, вместо него предупреждение.
- Окно данных помечает отложенные строки; чекпоинт хранит веса, лучшие на новых данных;
  экспорт в PyTorch делит строки ровно как приложение (в него встроена та же функция
  разбиения) и печатает обе точности.
- *Зачем:* на разделимых синтетических наборах прежняя точность «на всём наборе» всегда была
  ~100 % — она мерила зубрёжку, а не обучение.
- *Готово, когда:* на blobs обе точности высокие; на наборе, который не подогнать никакой
  сетью (одинаковые входы с разными метками), обе ошибки остаются выше нуля;
  `val_fraction = 0` в точности повторяет прежний цикл.
- *Ролик:* учится или зубрит?
- **Сделано:** `train.val_fraction` (0–0.5, по умолчанию 0.2) в спецификации графа и в
  файлах проектов (формат не меняется: старые файлы получают значение по умолчанию); в
  `TrainResult` появились `val_acc_curve`, `val_loss_curve`, `final_val_accuracy`,
  `final_val_loss`, `train_samples` / `val_samples`, `fit` / `fit_note` и `warnings`;
  события эпох в потоке несут `val_acc` / `val_loss`; `/data/preview` помечает часть каждой
  строки; `/health` сообщает API 15. **Изменение поведения:** по умолчанию обучение идёт на
  80 % строк, поэтому в эпохе меньше шагов, а `final_accuracy` / `acc_curve` / `final_loss`
  теперь относятся к обучающим строкам. Проверено настоящими прогонами: blobs — обучение
  1.000, новые данные 1.000 (обобщает); концентрические оболочки — обучение 0.98, новые
  данные 0.75 (переобучение, которое прятала прежняя цифра); набор из 500 строк с полом
  ошибки 20 % — 0.80 / 0.80, ошибка не доходит до нуля; разбиение держит гарантии на 1000
  случайных наборов меток; `val_fraction = 0` совпадает с прежним циклом байт в байт; все
  архитектуры библиотеки обучаются (9 новых тестов бэкенда, тесты проектов во фронте
  покрывают новую настройку; тесты поймали все 10 ошибок, нарочно внесённых в копию кода);
  вживую в браузере.

#### Этап 16 — Один seed — одни цифры; сохранённые веса; финальный тест · ГОТОВО (26.11)
Обучили, проверили на новых данных, один раз протестировали в конце — и сохранили результат.
- **Повторяемые запуски:** начальные веса теперь тоже берутся из seed запуска, поэтому Train
  с теми же настройками каждый раз даёт те же цифры (раньше веса зависели от того, что
  сервер делал до этого). Общее состояние генератора не меняется, CUDA не задействуется.
- **Тестовая часть:** кроме валидации, часть строк (по умолчанию 10 %; в **Final test**:
  выкл. / 10 / 20 / 30 %) откладывается для одной финальной проверки — не для обучения и не
  для оценки эпох. **Test** меряет на ней веса, когда настройка закончена, рядом с их
  точностью на валидации, и говорит, честная ли это проверка: веса, обученные на другом
  разбиении (часть тестовых строк была в обучении) или неизвестного происхождения,
  помечаются.
- **Сохранение весов:** каждый запуск хранит свои веса на сервере; **Save weights** скачивает
  их (`.pt`), **Load weights** возвращает файл в тот же граф — по именам или, для файлов из
  экспортированного скрипта, по позиции, — чтобы протестировать или продолжить обучение.
  Файлы читаются с `weights_only=True`: только тензоры, ничего из файла не исполняется. В
  экспортированном `model.py` появилась `load_weights()`, так что обученная сеть работает
  где угодно.
- *Готово, когда:* два запуска с одинаковыми настройками совпадают цифра в цифру; Test честно
  сообщает о тестовых строках; скачанный файл загружается обратно (и в `model.py`) и даёт те
  же ответы; файл, пытающийся выполнить код, отклоняется до выполнения.
- *Ролик:* обучили, проверили, протестировали — и сохранили веса.
- **Сделано:** `build_model(spec, seed=…)` (приложение передаёт seed запуска);
  `datasets.split_parts` (обучение / валидация / тест; без тестовой части — ровно разбиение
  Этапа 15); `train.test_fraction` (0–0.5, по умолчанию 0.1; валидация + тест — не больше
  70 % строк) и `train.init_run`; `TrainResult.test_samples` / `run_id`; `POST /test`,
  `GET /runs/{id}/weights`, `POST /weights/upload` (до 64 МБ; хранятся последние 30
  запусков); файл весов помнит, на каких данных и разбиении обучен; `/health` сообщает
  API 16. **Изменение поведения:** по умолчанию обучение идёт на 70 % строк (20 % —
  валидация, 10 % — тест). Проверено: одинаковый seed даёт одинаковые веса, кривые и тест;
  разбиение держит гарантии на 400 случайных наборах меток; скачанные веса равны обученным
  и после загрузки дают тот же тест; экспортированный `model.py` загружает их для MLP, CNN с
  BatchNorm, GPT с блоком Repeat и графа со скриншота; изменённый размер слоя называется по
  имени, переименованный слой сопоставляется по позиции, чужая сеть отклоняется, файл с
  попыткой выполнить код отклоняется до выполнения, id никогда не бывает путём (9 новых
  тестов бэкенда; тесты поймали все 14 ошибок, нарочно внесённых в копию кода; тесты
  проектов во фронте 17/17); вживую в браузере — обучить, протестировать, сохранить,
  загрузить, продолжить обучение с загруженных весов.

#### Этап 17 — Флагманские языковые модели · ГОТОВО (26.11)
Архитектуры, на которых работают современные чат-боты, — как редактируемые графы.
- Новые слои: RMSNorm, SwiGLU-блок, вращающиеся позиционные эмбеддинги (RoPE),
  внимание с группами запросов (GQA) и казуальной маской, смесь экспертов (MoE) с
  роутером и общими экспертами, латентное внимание (MLA).
- В библиотеке: **Qwen3** (плотная и MoE), **DeepSeek-V3 / R1**, **Llama 3**,
  **Mistral / Mixtral**, **Gemma 3**, **Phi-4** — каждая в двух масштабах: **мини**, которая
  обучается прямо здесь, и **настоящая**, собранная по опубликованному `config.json`
  (Hugging Face) на «meta»-устройстве PyTorch без расхода памяти — с настоящим числом
  параметров и всеми формами; ссылка на карточку модели.
- *Готово, когда:* число параметров у каждой модели настоящего масштаба совпадает с
  официальным (в пределах 1 %), а каждая мини-модель обучается.
- *Ролик:* Qwen и DeepSeek изнутри.
- **Сделано:** шесть новых слоёв — RMSNorm; внимание с поворотными позициями и группами
  ключей/значений (GQA: нормы запросов и ключей, скользящее окно, пост-норма Gemma, смещения
  q/k/v); латентное внимание DeepSeek (MLA); вентильный MLP (SwiGLU / GeGLU); смесь экспертов
  (маршрутизация softmax или sigmoid с балансирующим смещением, общие эксперты); выходной
  слой словаря, по желанию связанный с эмбеддингом. Блоки внимания и прямого прохода несут
  свою пре-норму и остаточную связь, поэтому декодер — один Repeat из двух узлов. Восемь
  флагманов в библиотеке — Qwen3, Qwen3-MoE, DeepSeek-V3 / R1, Llama 3, Mistral, Mixtral,
  Gemma 3, Phi-4: у каждого **мини**-модель (100–230 тысяч параметров), которая учит новую
  задачу **Next token** прямо здесь за 15–45 с (около 0.9 на новых данных; Gemma 3 — 0.99), и
  **настоящий** размер по опубликованному config.json, собранный на meta-устройстве:
  Qwen3-8B 8 190 735 360, Qwen3-30B-A3B 30 532 122 624, Llama-3.1-8B 8 030 261 248,
  Mistral-7B-v0.3 7 248 023 552, Mixtral-8x7B 46 702 792 704, Gemma-3-1B 999 885 952,
  Phi-4 14 659 507 200 — до параметра как на Hub, — и DeepSeek-V3 671 026 419 200 (671 млрд
  по карточке модели; 684,5 млрд на Hub включают модуль предсказания нескольких токенов).
  Модель настоящего размера собирается, показывает данные и экспортируется, но не обучается
  (больше 25 млн параметров — отказ с объяснением); `/build` теперь всегда считает на
  meta-устройстве. Экспорт копирует блоки LLM дословно. Противоречие в собственных
  настройках слоя (например, 4 головы запросов на 3 группы ключей/значений) теперь так и
  называется, а не выдаётся за проблему соединения. Проверено: 7 новых тестов бэкенда
  (настоящие размеры, мини учатся, точный экспорт, причинное внимание и скользящее окно,
  связанный выходной слой, понятные ошибки, настоящий размер — только просмотр, данные
  «следующий токен»); тесты поймали все 10 ошибок, нарочно внесённых в копию кода; вживую в
  браузере.

#### Этап 18 — Свой текст → свой GPT · ГОТОВО (26.11)
Сделай свой GPT: научи его своему тексту и дай ему писать.
- **Your text** — новый датасет: вставьте или загрузите текст (или возьмите пример —
  рассказ), и языковая модель учится его продолжать, по символу (каждый символ — токен, по
  частоте). Окно данных показывает длину текста и число символов, окна — текстом вместе со
  следующим символом, и кнопку **Fit vocabulary**, которая даёт каждому символу свой токен.
- **Учится как настоящий GPT:** новый переключатель «Every position» у Output — модель
  угадывает следующий символ сразу на всех позициях, 64 метки на окно вместо одной, — и
  учится примерно за минуту на процессоре ноутбука.
- **Честные цифры:** окна режутся внутри блоков текста, и каждый блок целиком уходит в
  обучение, проверку или финальный тест — у отложенного окна нет почти копии среди
  обучающих.
- **Пишите вместе с моделью:** после обучения введите подсказку, модель её продолжит
  (длина, смелость = температура). Веса сохраняются (Этап 16): можно сохранить, загрузить и
  писать снова.
- **Your GPT** в библиотеке: маленькая модель в стиле Llama (контекст 64 символа, три слоя
  декодера) с рассказом-примером — обучается сразу.
- *Ролик:* сделай свой GPT.
- **Сделано:** датасет `text` и `train.text` (до 1 000 000 символов, сохраняется в
  проекте); `datasets.split_rows` (перекрывающиеся строки делятся целыми группами);
  `Output(per_token)` и метки на каждой позиции в тренере, финальном тесте и экспорте;
  `POST /generate`, `GET /text/example`; экспорт встраивает текст (или читает `text.txt`
  после 100 000 символов), строит те же окна и пишет функцией `write()`. Проверено
  настоящими прогонами: пример обучается примерно за 70 с до 0.96 на своих окнах и 0.49 на
  невиданных блоках (пример короткий — вердикт «переобучение») и пишет текст в его стиле;
  одна метка на окно за то же время давала лишь 0.44 / 0.30. 6 новых тестов бэкенда
  (словарь и окна, блоки целиком, свой GPT учится и пишет, экспорт пишет ровно как
  приложение, понятные ошибки, HTTP); тесты поймали все 8 ошибок, нарочно внесённых в копию
  кода; вживую в браузере.

#### Этап 19 — Флагманы для картинок, 3D, звука и зрения · ГОТОВО (26.11)
Модели, стоящие за картинками, 3D, речью и зрением, — обычными редактируемыми графами.
- **Семь флагманов** в библиотеке: у каждого **мини**-модель, которая работает здесь, и
  **настоящий** размер по опубликованной конфигурации, собранный на meta-устройстве:
  **ViT**-B/16 86 567 656 · **CLIP** ViT-L/14 427 616 513 · **Stable Diffusion 1.5**
  1 066 235 307 (U-Net 859 520 964 + текстовый энкодер 123 060 480 + VAE 83 653 863) ·
  **DiT**-XL/2 675 129 632 · **FLUX.1** [schnell] 11 891 178 560 ([dev] со своим входом
  guidance — 11 901 408 320) · **TripoSR** 418 685 036 · **Whisper** large-v3
  1 543 490 560 — до параметра как на Hugging Face (у DiT — 675M из статьи; у TripoSR
  опубликованного числа нет, и с ним сходится размер его чекпоинта).
- **Несколько входов:** в графе может быть больше одного Input — Stable Diffusion
  принимает картинку, шум, шаг и текст; CLIP — картинку и текст; Whisper — звук и уже
  написанный текст. Слои с несколькими входами (U-Net, перекрёстное внимание, блоки DiT и
  FLUX, добавление шума…) берут их в порядке подключения, а на каждом проводе к ним
  подписано, какой вход он питает («timestep», «text»). Блок Repeat, внутренние слои
  которого читают условие, получает его один раз и раздаёт всем слоям.
- **26 новых слоёв:** нарезка на патчи и обратная сборка, позиционные таблицы (обучаемые и
  фиксированные), блоки внимания / перекрёстного внимания / MLP с пре-нормой и residual,
  эмбеддинг шага диффузии, адаптивная LayerNorm, блок DiT, двух- и однопоточные блоки
  FLUX, U-Net, энкодер и декодер VAE от Stable Diffusion, добавление шума и предсказание
  чистого латента, сходство CLIP, триплан TripoSR (токены, трансформер, повышение
  разрешения, выборка в 3D-точках), Conv1d, Conv3d, Upsample, SiLU, Transpose и Slice
  tokens. Linear и LayerNorm теперь умеют работать на каждом токене, а Output может быть
  любой формы (картинка, точки).
- **Run once:** один прямой проход на случайных входах — номера токенов, шаги диффузии
  или шум, по тому, что питает вход, — показывает форму выхода, его числа и время.
- ViT-мини учится здесь на MNIST (0,90–0,93 на новых цифрах примерно за 17 с); остальные
  собираются, работают и экспортируются — учить их генерировать будем на следующем этапе.
  Граф с несколькими входами экспортируется как `forward(self, image, noise, timestep,
  text)` с `main()`, который прогоняет его один раз.
- *Ролик:* что внутри у Stable Diffusion.
- **Сделано:** `gen_modules.py` (самодостаточный, экспорт копирует его дословно) и
  `layers/gen.py`; порты (`input_ports`, `check_port`, `out_shape_ports`, `build_ports`) в
  сборщике, инспекторе соединений, `Block` / `Repeat` и экспорте (`Chain`);
  `BuildResult.inputs`, `runnable`, `train_note` и `EdgeSummary.port`; `POST /run`; обучение
  и тест отказывают сети с несколькими входами или с выходом-картинкой и объясняют причину
  простыми словами; уровень API 19. Проверено: 8 новых тестов бэкенда (настоящие размеры,
  мини-модели работают, точный экспорт, проводка нескольких входов и её ошибки, новые слои
  и прежний смысл старых, поведение блоков, ViT учится, HTTP); тесты поймали все 18 ошибок,
  нарочно внесённых в копию кода (две — лишь после того, как тесты стали строже); вживую в
  браузере.

#### Этап 20 — Учим генерировать · ГОТОВО (27.11)
Обучение не только классификации: сети, которые возвращают увиденное, и сети, которые рисуют.
- **Задача берётся из графа** (`train.task = "auto"`): один вход и оценки классов —
  классификация, как раньше; один вход и выход его формы — **восстановление** (автоэнкодер;
  с новым слоем **VAE sampling** — VAE: член KL держит его коды около N(0, I), и случайные
  коды становятся новыми картинками); на входе зашумлённая картинка, шаг и, если нужно,
  класс, на выходе картинка той же формы — **диффузия** (сеть учится видеть добавленный шум,
  как DDPM). Всё остальное объясняется простыми словами.
- **Диффузия как положено:** расписание шума DDPM; сэмплер DDIM (по умолчанию 50 шагов);
  класс выбрасывается в одном случае из десяти, поэтому та же сеть рисует и без него, а
  это даёт **classifier-free guidance** (насколько сильно класс ведёт картинку);
  рисование усреднёнными весами (EMA); скорость обучения, падающая по косинусу.
- **Галерея пополняется по ходу обучения:** после каждой эпохи поток присылает картинки —
  по цифре каждого класса или оригиналы над восстановлениями и новые картинки VAE.
- **Draw:** после обучения можно попросить цифру (или по одной каждой), сколько штук, число
  шагов сэмплера и силу guidance; VAE рисует из случайных кодов.
- В библиотеке два шаблона: **Digit VAE** (220 тыс. параметров; учится на MNIST примерно за 2 минуты на процессоре ноутбука: восстановления близки к оригиналам, большинство новых цифр читается) и **Digit
  diffusion** (U-Net на 369 тыс. параметров, которому цифра приходит вектором вместе с шагом;
  за 16 эпох — около четверти часа на процессоре ноутбука, примерно минута на эпоху — рисует узнаваемые цифры; 8 эпох дают более корявые. При таком размере guidance почти ничего не добавляет, поэтому по умолчанию она 1).
- Финальный тест генеративной сети меряет её ошибку на картинках, которых она не видела.
- Экспорт учит VAE или диффузионную модель ровно как приложение — те же потери, эпоха за
  эпохой, — и рисует `samples.png`; экспортированные модели на MNIST читают те же самые
  цифры, что и приложение (скачиваются один раз с официального источника).
- *Ролик:* нейросеть рисует цифры.
- **Сделано:** `generative.py` (задача из графа; самодостаточные расписание, сэмплер,
  guidance, потери, усреднённые веса и кривая скорости обучения — экспорт копирует их
  дословно); слой `Reparameterize` («VAE sampling»); `TrainSpec.task`, `diffusion_steps`,
  `sample_steps`, `guidance`, `recon_loss`; `TrainResult.task`, `loss_name`, `final_recon`,
  `final_kl`, `gallery`, `draw_classes`, `draw_free`; событие потока `samples`;
  `POST /generate/images`; `BuildResult.task`; третий вход U-Net теперь «context» (текст или
  класс); уровень API 20. Проверено: 7 новых тестов бэкенда (задача из графа; математика —
  идеальный предсказатель шума возвращает картинку; VAE учится и рисует; диффузионная модель
  учится и рисует нужный класс; экспорт учится ровно как приложение; экспортированный MNIST
  читает те же цифры; HTTP); тесты поймали все 16 ошибок, нарочно внесённых в копию
  кода; вживую в браузере.

#### Этап 21 — Понятные ошибки с исправлениями · ГОТОВО (27.11)
Каждое сообщение говорит, что случилось, почему и что сделать — простыми словами.
- **Каталог всех ошибок и предупреждений**, которые встречаются в редакторе, — 63 ошибки и
  9 предупреждений: связи, формы, настройки, данные, обучение. У каждой — стабильный код,
  короткий заголовок простыми словами, «почему» с маленьким словарём (27 слов: C×H×W,
  вектор, последовательность, эмбеддинг, ядро, голова…, каждое объясняется по клику) и
  «что сделать». Каждая ошибка бэкенда называет свой код — тест проверяет это по исходникам.
- **Исправление в один клик** рядом с сообщением: поставить преобразование на соединение,
  поменять настройку (ближайшее число голов, делящее ширину; отступ, с которым помещается
  ядро; форма Input, которую требует набор данных…), вставить слой (ReLU между двумя
  Linear, Add или Concat, чтобы соединить ветви), переподключить (обходная связь, входы
  многовходового слоя в правильном порядке), убрать лишнее — или открыть Data, библиотеку,
  Run once. Каждое исправление пробуется на копии графа, прежде чем его предложить, а те,
  после которых не остаётся ни одной проблемы, идут первыми.
- **Все проблемы сразу, прямо во время правки:** живая проверка после каждой правки
  (`POST /diagnose`) сообщает обо всех, а не только о первой, и заодно спрашивает, не
  откажется ли выбранный набор данных от этой сети, — ещё до Build или Train. Виноватая
  нода или соединение светится красным (предупреждение — жёлтым), «Show» показывает её на
  холсте, а неудачный Build сам переходит к ней; формы, посчитанные до проблемы, остаются
  на нодах.
- **Предупреждения** для графов, которые собираются, но скорее всего ошибочны: dropout 0,9,
  скрытый слой уже числа классов, ветка, которая никуда не ведёт, слои после Output,
  Softmax перед потерей, два Linear подряд, нет ноды Output, крайняя скорость обучения,
  батч больше данных.
- Все 37 шаблонов библиотеки — и флагманы настоящего размера — проверяются без замечаний.
  Живая проверка флагмана настоящего размера стала почти мгновенной: FLUX.1 занимал 7,8 с,
  теперь 0,04 с (разложения картинки из Этапа 14 считаются, только когда нужны).
- *Ролик:* ошибки, понятные без диплома.
- **Сделано:** `error_codes.py` (каталог и словарь), `fixes.py` (правки и их применение),
  `diagnostics.py` (все проблемы, подбор исправлений, предупреждения, проверка данных);
  `GraphError` с `code` и `fixes`; `POST /diagnose`, `GET /errors`; каждый ответ 422 (и 404
  для удалённых весов) несёт объяснение в поле `error`; панель проблем в редакторе,
  подсветка, переходы и `core/fixes.ts`; уровень API 21. Проверено: 7 новых тестов бэкенда —
  тестовый набор из 49 сломанных графов, каждый указан на своём месте и починен новичком,
  который жмёт только предложенные кнопки (не больше 3 нажатий); у каждого кода объяснение
  и исправление; каждая ошибка поднимается со своим кодом; библиотека чистая; HTTP — и
  юнит-тесты редактора на 70 случаях, записанных бэкендом (редактор строит ровно тот же
  граф); тесты поймали все 20 ошибок, нарочно внесённых в копию кода; вживую в браузере.

#### Этап 22 — Новый облик · ГОТОВО (28.11)
Редактор, который цепляет с первого взгляда, — в тёмной и в светлой теме.
- **Дизайн-система:** каждый цвет, размер шрифта, отступ, скругление, тень и движение
  приложения — токен в одном файле (`src/theme/tokens.css`), в светлой и тёмной теме, с
  переключателем на верхней панели — светлая, тёмная или как в системе; выбор запоминается
  в браузере и применяется до первой отрисовки (без мигания). Кнопки, поля, переключатели,
  сегменты, слайдеры, бейджи и заметки — общие компоненты на токенах.
- **Ноды по семействам:** 17 семейств (вход / выход, плотные, свёртки, пулинг, активации,
  нормализация, регуляризация, изменение формы, последовательности, внимание, слияния,
  блоки, языковые модели, генеративные, зрение, 3D) — у каждого свой цвет, иконка и цветная
  верхняя кромка ноды; порты и провода окрашены в цвет слоя, из которого выходят; маленькая
  легенда называет семейства на холсте. **Компактный** вид (слой, его имя, форма выхода) и
  **подробный** (ключевые настройки, число параметров, форма на каждом проводе).
- **Провода:** плавные кривые; при наведении на ноду или провод её провода подсвечиваются и
  по ним бегут данные; форма тензора — прямо на проводе.
- **Живое обучение на холсте:** волна идёт по графу вниз, когда проходит батч (прямой
  проход, синий), и обратно вверх (обратный проход — градиенты, оранжевый); нода Output
  показывает кольцо прогресса и точность после каждой эпохи, затем итоговую (зелёную, если
  сеть обобщает); кнопка Train заполняется; шаг и эпоха — в углу.
- **Аккуратный инспектор:** сворачиваемые разделы; настройки слоя сгруппированы —
  основные, переключатели и редкие (eps, база RoPE…) свёрнуты в «Advanced», и у внутренних
  слоёв блока тоже; слайдеры там, где у настройки есть диапазон, переключатели для да / нет,
  сегменты для коротких выборов, описание слоя по клику; расписание обучения — на
  слайдерах, которые ходят по круглым значениям (эпохи, скорость обучения, батч, строки).
- **Микроанимации:** наведение и нажатие, появление нод, карточек и окон, плавная смена
  цветов при смене темы; учитываются «анимации выкл.» на холсте и системное «меньше
  движения».
- **Анимация не замедляет обучение — измерено.** Браузер делит процессор с обучением,
  поэтому страница рисует как можно меньше: поток читается без отрисовки, шаги
  принимаются 20 раз в секунду (а не с частотой экрана 144–300 Гц), кривая потерь
  перерисовывает 220 точек (а не тысячи), а пока идёт обучение, не работает ни одна
  CSS-анимация — волна — это два элемента свечения в каждой ноде, которым 20 раз в секунду
  задаётся прозрачность (0,02 мс на такт; CSS-переменная на холсте стоила ~4 мс). Один и
  тот же прогон, 8 пар с анимацией и без вперемешку: +0,025 с на прогоне 2,3 с (≈ 1 %,
  один раз, на старте); первая версия стоила 0,5 с из 12 с.
- *Ролик:* было / стало.
- **Сделано:** `src/theme/tokens.css` и компоненты в `src/styles.scss`; `core/theme.ts`
  (тема, вид нод, анимации — запоминаются в браузере), `core/families.ts` + `families.json`
  (семейства, иконки, строка подробного вида, группы инспектора, порядок волны),
  `core/live.ts` (пакетная доставка шагов, число шагов, лестницы слайдеров, волна); шаблон
  и стили редактора перестроены на дизайн-системе (виджетов Ionic в нём не осталось:
  стартовый бандл 710 → 474 кБ, сборка без предупреждений); первое событие потока сообщает
  `total_steps` и `epochs`, результат обучения — `seconds`; уровень API 22. Проверено:
  юнит-тесты редактора — каждый цвет на каждом экране из токена, каждый цветовой токен есть
  в обеих темах, контраст текста (WCAG AA) на каждой поверхности в обеих темах, каждая
  иконка на месте, первая отрисовка согласна с приложением, пакетная доставка (10 000
  шагов одной порцией, около 20 порций в секунду на экране 144 Гц, ничего не теряется),
  волна; 4 новых теста бэкенда (число шагов = присланные шаги, для классификации и
  генерации; `seconds` учитывает медленного читателя; у каждой категории слоёв есть
  семейство и цвет в обеих темах; HTTP); тесты поймали все 23 ошибки, нарочно внесённые в
  код; вживую в браузере в обеих темах.

#### Этап 23 — Интерактивный редактор · ГОТОВО (01.12)
Редактирование, как в настоящем инструменте.
- **Перетаскивание:** слой тянется из палитры на холст и встаёт туда, где его отпустили, по
  сетке (клик, как и раньше, добавляет его туда, куда вы смотрите). Связь **протягивается
  от выходного порта слоя к другому слою**: пока её тянут, слои, куда она может пойти,
  подсвечены, остальные приглушены, а при наведении видно, что станет с данными —
  подходят как есть, подстраиваются сами (развернуть в вектор, свернуть в картинку…) или
  почему нельзя, на основе умных соединений Этапа 14. Занятый вход так и говорит (ReLU
  берёт один вход: ветки сливают Add или Concat), а слой с несколькими входами (Similarity
  у CLIP, UNet) принимает столько связей, сколько у него входов. Клик по порту, затем по
  другому слою — тоже соединяет.
- **Мультивыделение:** Shift- или Ctrl-клик добавляет и убирает слой, Shift-протяжка по
  холсту рисует рамку; выбранные слои переносятся и удаляются вместе, стрелки сдвигают их
  (с Shift — на 1 px).
- **Копировать, вырезать, вставить, дублировать** (Ctrl+C / X / V / D): связи между
  скопированными слоями едут вместе с ними; каждая вставка ложится чуть дальше; имена
  меняются, только если заняты. Копия попадает и в системный буфер, поэтому Ctrl+V
  вставляет её в другой вкладке — и побеждает последняя копия.
- **Отменить / повторить** (Ctrl+Z, Ctrl+Shift+Z или Ctrl+Y и две кнопки на верхней
  панели) — для любой правки работы: граф, настройки связи, внутренние слои блока,
  настройки обучения. Каждое действие — свой шаг, набор в поле становится шагом, когда вы
  остановились, перетаскивание — один шаг; 100 шагов назад. В текстовом поле Ctrl+Z
  остаётся отменой самого поля. Clear больше не переспрашивает: Ctrl+Z всё вернёт.
- **Вид:** мини-карта (клик или протяжка по ней — посмотреть в другое место), «вписать в
  экран» (F), аккуратная раскладка по кнопке (L — с анимацией, один шаг отмены), привязка
  к сетке 22 px, выравнивание и равные промежутки для нескольких слоёв (влево, по центру,
  вверх, по середине, в ряд, в столбец), масштаб вокруг курсора; привязка и мини-карта —
  переключатели, которые запоминаются в браузере.
- **Контекстное меню:** на слое — вставить слой после него (из списка с поиском), обернуть
  в блок Repeat, выключить / включить, дублировать, копировать, вырезать, удалить; на
  связи — вставить в неё слой, удалить её; на холсте — добавить слой сюда, вставить сюда,
  выделить всё, вписать, разложить.
- **Выключение слоя** (Ctrl+B): слой с одним входом отходит в сторону, не удаляясь, — его
  вход идёт прямо туда, куда шёл его выход (бэкенд строит граф без него); на холсте он
  остаётся, пунктиром, а файл проекта помнит, что слой выключен.
- **Обёртка в блок Repeat** (Ctrl+G): слои, идущие одной цепочкой, становятся блоком на их
  месте, со своими связями; то, что не может быть внутри блока, отклоняется с причиной
  (Input, слияние, ветка из середины, выключенный слой…).
- **Клавиатура:** все горячие клавиши — в одной таблице, которой слушается редактор и
  которую показывает шпаргалка (?); буквы определяются по физической клавише, поэтому
  работают в любой раскладке, и в русской тоже. **Поиск по холсту** (Ctrl+F или /) — по
  имени, типу или названию слоя; Enter — к следующему найденному.
- *Ролик:* собираем ResNet меньше чем за минуту мышкой и горячими клавишами.
- **Сделано:** `core/history.ts` (отмена / повтор по снимкам работы, ключ — её
  сериализация), `core/graph-edit.ts` (фрагменты для копирования и вставки, удаление,
  привязка, выделение рамкой, «вписать», выравнивание, авто-раскладка, почему связь
  нельзя провести, обёртка в Repeat, вставка после слоя, выключение и граф, который видит
  бэкенд, мини-карта), `core/shortcuts.ts` (горячие клавиши и шпаргалка); страница
  редактора — протягиваемая связь, выделение, меню, мини-карта, поиск и шпаргалка
  (`editor/interact.scss`); каталог слоёв называет входы многовходового слоя
  (`LayerInfo.inputs`), у ноды проекта может быть `disabled: true`; уровень API 23.
  Проверено: сквозные тесты редактора (`ng test`, 35 на настоящей странице в
  имитированном браузере: перетаскивание из палитры, соединение протягиванием —
  подсветка целей, подсказка при наведении, отказы, многовходовый слой, — клик-клик,
  копирование и вставка в другой раскладке и из другой вкладки, отмена и повтор 15 видов
  правок, пошагово кнопками верхней панели, быстрые действия порознь, Ctrl+Z в поле,
  меню, рамка и перенос группы, поиск, шпаргалка), юнит-тесты истории, правок графа и
  горячих клавиш, 3 новых теста бэкенда (каждый многовходовый слой называет свои входы;
  выключенный слой переживает сохранение и открытие, а остальные файлы остаются как
  были; HTTP); тесты поймали все 39 ошибок, нарочно внесённых в код; вживую в браузере.

#### Этап 24 — Русский интерфейс (EN / RU) · ГОТОВО (01.12)
- **Переключатель языка** на верхней панели (EN / RU) запоминается в браузере; при первом
  заходе язык берётся из браузера. Всё меняется сразу, без перезагрузки.
- **Весь редактор по-русски:** каждая кнопка, подпись, подсказка, меню, уведомление,
  шпаргалка, семейства слоёв; числа и даты — так, как пишут на этом языке (1 234,5 ·
  3 дек. 2026 г.); существительные согласуются с числами (1 слой, 2 слоя, 5 слоёв).
- **Бэкенд говорит на языке редактора:** каждый запрос сообщает язык (`Accept-Language`), и
  ответ приходит на нём — описания и настройки слоёв, 72 ошибки с объяснениями, словарём и
  исправлениями в один щелчок, библиотека, датасеты, преобразования связей, вердикты
  обучения. Коды остаются кодами: `code` ошибки, `type` слоя, `id` датасета не меняются с
  языком, поэтому ничто в редакторе не зависит от слов (вердикт финального теста теперь —
  флаг `confirmed`, а не первое слово фразы).
- **Ничего непереведённого — с проверкой:** словари типизированы, и пропущенный в русском
  ключ роняет сборку; тест находит любое слово, написанное прямо в шаблоне страницы; тест
  проверяет, что у всех 965 текстов бэкенда есть русский перевод (с теми же
  плейсхолдерами и словарными словами) и что в таблице нет лишнего; 50 сломанных графов
  Этапа 21 объясняются и чинятся по-русски без единого английского слова.
- С этого этапа каждая новая строка — сразу на двух языках.
- Найдено по пути: 43 описания слоёв в палитре обрывались на полуслове (каталог брал только
  первую строку docstring) — теперь это целые предложения.
- *Ролик:* глава сборника 1 (этапы 23–27).
- **Сделано:** `core/i18n.ts` с `core/i18n/en.ts`, `ru.ts`, `lang.ts`, `plural.ts` и
  перехватчиком запросов; переключатель языка; `mlconstructor/i18n.py` (`tr`, язык запроса,
  согласование русских существительных с числами) и русская таблица
  `mlconstructor/locale/ru/*.json`; уровень API 24. Проверено: словари (те же ключи, ничего
  непереведённого, согласование с числами), в шаблоне нет своих слов, переключение языка
  вживую (страница, запомненный выбор, повторный запрос слов бэкенда, заголовок запроса) —
  всего 182 юнит-тестов и 39 сквозных; 4 новых теста бэкенда (всего 133: таблица
  полная и без лишнего, бэкенд по-русски, язык запроса по HTTP, русские числа); тесты
  поймали все 28 ошибок, нарочно внесённых в код; вживую в браузере на обоих
  языках.

#### Этап 25 — Проверка модели · ГОТОВО (01.12)
Применить только что обученную сеть.
- **`POST /predict`:** веса запуска на одном примере — вероятность каждого класса
  (softmax оценок), топ-3, ответ и уверенность. На вход — строка чисел в форме Input или
  картинка, которую сначала приводят к этой форме.
- **Рисунок приводится к виду цифр MNIST:** белое на чёрном, цифра вырезается,
  вписывается в 20×20 с сохранением пропорций и ставится центром масс в середину поля
  28×28 — это делает бэкенд (и переворачивает тёмное на светлом), поэтому страница и
  офлайн-проверка видят одну и ту же картинку. Для другого Input-картинки (3×32×32 у
  CIFAR-10…) картинка приводится к его размеру; классы CIFAR-10 названы на обоих языках.
- **Панель «Попробовать»** под результатом обученного классификатора: для сети,
  читающей картинки, — **холст для рисования** (сеть угадывает, когда отпускаете кнопку
  мыши) и загрузка фото, рядом — те 28×28, которые сеть на самом деле видит; для сети,
  читающей векторы, — ввод строки. Полоски по всем классам, отмечен топ-3, ответ и
  уверенность.
- **Сравнение двух запусков на одном примере:** запуски этой сессии хранятся вместе с
  графом, на котором их обучали, поэтому можно спросить и прежний запуск — даже после
  правки графа, — и его полоски встают рядом.
- Объясняется, когда не подходит: строка не той длины, картинка для сети с вектором на
  входе, сеть, которая рисует или пишет, а не классифицирует (два новых кода ошибок,
  `predict_input` и `predict_needs_classifier`, на обоих языках).
- *Ролик:* глава сборника 1 (этапы 23–27).
- **Сделано:** `mlconstructor/predict.py` (`predict`, `mnist_like`, `fit_picture`, имена
  классов CIFAR-10), `POST /predict` с `PredictRequest` / `PredictResult`; в редакторе
  `core/predict.ts` (пиксели холста в строки, строка вручную, порядок классов, просмотр) и
  панель «Попробовать» (`editor/try.scss`); уровень API 25. Проверено: /predict даёт ровно
  офлайн-результат весов запуска для строки, картинки и нарисованной цифры, приведённой к
  виду MNIST; предобработка рисунка (20×20, центр масс, тёмное на светлом, крошечный
  рисунок увеличивается, пустой холст — пустая картинка); отказы по HTTP, и по-русски;
  панель сквозными тестами (строка, все классы с топ-3 и ответом, слово отклоняется до
  запроса, сравнение двух запусков с их графами, холст для сети с картинками, нет панели
  для сети, которая рисует или пишет, по-русски) — всего 189 юнит-тестов и 44
  сквозных, 136 тестов бэкенда; тесты поймали все 24 ошибки, нарочно
  внесённых в код. Проверено вживую в браузере: небольшая CNN, обученная на MNIST прямо в
  приложении (0,931 на новых данных), прочла нарисованную на холсте единицу как 1 с
  уверенностью 88,9 % — а бэкенд на тот же запрос офлайн дал те же десять вероятностей до
  последнего знака.

#### Этап 26 — Внутри модели · ГОТОВО (01.12)
Увидеть, что выучила сеть и где она ошибается.
- **Ранняя остановка** (`train.early_stop`: терпение, 0 — выкл.; «Обучение» → «Проверки»):
  обучение останавливается, когда потеря на отложенных строках не улучшается столько эпох
  подряд, и остаются веса лучшей эпохи — их и меряют, и сохраняют. Ей нужна проверочная
  часть (если её нет, об этом сказано); сеть, которая рисует, проходит все эпохи и тоже об
  этом говорит. Результат говорит, где обучение остановилось и какую эпоху оставило.
- **Сломавшийся запуск останавливается аккуратно:** когда потеря или градиент перестают быть
  числом (слишком большая скорость обучения), обучение останавливается до этого шага,
  оставляет последние рабочие веса и говорит об этом (`diverged_step`); поток и `/train`
  никогда не шлют NaN.
- **Веса и градиенты каждого слоя по ходу обучения** приходят с результатом (`layers`): до
  первого шага и после каждой эпохи (в длинном запуске — через несколько) — гистограмма
  весов слоя, гистограмма размеров его градиентов по порядкам величины и типичный размер
  градиента. **Предупреждения простыми словами** (`grad_warnings`, на обоих языках):
  градиенты затухают на обратном пути ко входу (глубокая стопка Sigmoid: у первого слоя
  они в миллионы раз меньше, чем у последнего) или взрываются.
- **`POST /inspect`:** веса запуска на отложенных строках — **матрица ошибок** (строки —
  правильный класс, столбцы — ответ), точность и точность ответа по каждому классу и с чем
  его чаще всего путают, **самые уверенные ошибки** с картинками; ошибки одной клетки — по
  запросу (`pair`).
- **`POST /activations`:** что видит каждая свёртка в одном примере — в отложенной строке
  или в рисунке, приведённом так же, как в «Попробовать»: карты самых активных каналов и
  **фильтры** первой свёртки (у ViT — фильтры патчей).
- **Панель «Внутри модели»** под результатом: «Ошибки» (матрица — нажмите клетку, чтобы
  увидеть её ошибки, — классы, галерея; ошибка открывает свои активации), «Активации»
  (перелистывание примеров или ваш рисунок из «Попробовать»), «Веса» (ползунок по эпохам,
  гистограммы каждого слоя и линия его градиентов, слои из предупреждений отмечены). Даже
  редкие ошибки видны: их цвет — по сравнению с самой частой путаницей.
- *Ролик:* глава сборника 1 (этапы 23–27).
- **Сделано:** `mlconstructor/watch.py` (`LayerWatch`), `mlconstructor/inside.py`
  (`inspect_run`, `run_activations`), ранняя остановка и аккуратная остановка в тренере,
  `POST /inspect` и `POST /activations`, новый код ошибки `inside_needs_classifier`; в
  редакторе `core/inside.ts` и панель (`editor/inside.scss`); уровень API 26. Проверено:
  каждый слой прослежен, гистограммы вмещают каждый вес и градиент, длинный запуск снимает
  их через несколько эпох; затухание и взрыв градиентов объяснены (запуск со скоростью 10
  000 останавливается с рабочими весами, а поток остаётся чистым JSON); ранняя остановка
  останавливает, оставляет и меряет лучшую эпоху; матрица ошибок сходится с точностью
  запуска на проверке, ошибки клетки, ошибка ведёт «Активации» к той же строке; самые
  активные карты совпадают с посчитанными через перехват, рисунок получает тот же ответ,
  что в /predict; **готово, когда:** все виды работают для CNN, ResNet и мини-ViT из
  библиотеки на MNIST и на CIFAR-10 — всего 199 юнит-тестов и 51 сквозных, 142 тестов
  бэкенда; тесты поймали все 38 ошибок, нарочно внесённых в код. Проверено вживую в
  браузере: CNN из библиотеки на MNIST остановилась раньше, после эпохи 7, и оставила
  эпоху 4 (0,956 на новых данных); матрица, ошибки клетки, активации ошибки, нарисованная
  «7», веса всех слоёв по эпохам — по-русски; на сервере — имена классов CIFAR-10 и
  цветные фильтры, затухание у глубокой сигмоидной сети, скорость обучения 10 000
  остановлена на шаге 3, а поток остался чистым JSON.

#### Этап 27 — Датасеты как таблицы · ГОТОВО (02.12)
Настоящий просмотр данных вместо пары строк превью.
- **Единая табличная модель для любого датасета:** колонки с типами — число, категория,
  текст, картинка, время — и строки. `POST /data/table` показывает так любой встроенный
  датасет, страница за страницей: те самые строки, которые видит обучение для этой сети, в
  её разбиении; MNIST и CIFAR-10 — картинками, «Ваш текст» — его окнами, классы — по именам
  (у CIFAR-10 — и по-русски).
- **Ваши данные — таблица**, она хранится вместе с проектом (`data`, формат проекта 3;
  строки старого проекта открываются колонками `x1 … xk` и `label`). Таблица читается из
  **CSV, TSV или JSON** — из файла или вставкой прямо из электронной таблицы: разделитель,
  заголовок, десятичная запятая, кавычки, пустые ячейки вроде «NA» и тип каждой колонки
  определяются сами — и сохраняется обратно в CSV или JSON.
- **Правка, как в электронной таблице:** двойной щелчок правит ячейку (значение читается по
  типу колонки); строки и колонки добавляются и удаляются, колонки переименовываются,
  передвигаются и меняют тип (ничего не теряется: неподходящие ячейки остаются и
  отмечаются); любую правку можно отменить. **Поиск** по любой ячейке, **фильтры** по
  колонке (=, ≠, <, >, содержит, пусто, заполнено), **сортировка** по любой колонке (пустые
  ячейки — в конце, в обе стороны).
- **Виды:** таблица рисует только видимые строки, поэтому десять тысяч строк листаются с
  частотой экрана; картинки — сеткой миниатюр; числа во времени — графиком; **«Колонки»** —
  у каждой колонки значения, пустые и неподходящие ячейки, разные значения, минимум /
  максимум / среднее / σ и гистограмма, у категории — баланс классов. Редактор считает ваши
  колонки ровно так же, как бэкенд — встроенные: обе стороны проверены на одних и тех же
  случаях.
- **Предпросмотр разбиения:** часть каждой строки (обучение / новые данные / финальный
  тест), доли и каждый класс в каждой части.
- **Обучение на вашей таблице** идёт по правилу Этапа 9: все колонки, кроме последней, —
  признаки (числа), последняя — класс; целые числа берутся как есть, имена нумеруются по
  порядку (setosa → 0, versicolor → 1 …). Окно говорит, что возьмёт обучение или какую
  ячейку оно взять не может («Показать» ведёт к ней), и живая проверка говорит то же.
- *Ролик:* глава сборника 1 (этапы 23–27).
- **Сделано:** `mlconstructor/tables.py` (`column_stats`, `dataset_table`, `time_value`,
  `table_from_rows`), `POST /data/table`, часть каждой строки ваших данных в
  `/data/preview`, формат проекта 3 с миграцией; в редакторе — `core/table.ts` (чтение,
  статистика, правки, поиск и фильтры, строки для обучения, окно прокрутки, графики) и
  таблица окна «Данные» (`editor/data-sheet.ts`, картинки рисуются прямо на холсте); уровень
  API 27. Проверено: статистика колонок на случаях самого бэкенда (`table-cases.json`,
  включая даты), любой вид датасета таблицей (строки, разбиение и классы, как у обучения),
  страницы, фильтры и поиск, формат 3 и миграция; чтение CSV / TSV / JSON, правки, поиск,
  сортировка, строки для обучения; окно целиком — импорт, правка, отмена, разбиение,
  сохранение и открытие, десять тысяч строк, встроенный датасет страницами, по-русски —
  всего 223 юнит-тестов и 60 сквозных, 149 тестов бэкенда; тесты поймали все 56
  ошибок, нарочно внесённых в код. **Готово, когда** — проверено вживую в браузере:
  настоящий CSV (точка с запятой, десятичная запятая, русские имена колонок, пустая ячейка
  и опечатка) прочитан как 150 строк × 5 колонок, пропуск и опечатка найдены кнопкой
  «Показать» и исправлены в своих ячейках, сеть обучилась (93,3 % на новых данных), проект
  сохранён на сервере (формат 3, 10 КБ) и открыт обратно; десять тысяч строк листаются с
  частотой экрана (обычный кадр 13 мс, 95 % — до 20 мс, даже рывками по 30 строк за кадр),
  и все 60 000 картинок MNIST — тоже.

#### Этап 28 — Таблица, подключённая к сети · **ГОТОВО (2026-12-02)**
Любая таблица подключается к сети — и проверяется ещё до обучения.
- **Вид «Связи»** («Данные» → «Связи»): колонки таблицы — с одной стороны, вход сети и
  **цель** — с другой; колонка перетаскивается куда нужно — или отправляется своими
  кнопками, — и вход берёт колонки по порядку. Начальные связи — по правилу Этапа 9:
  последняя колонка — цель, числовые и категориальные колонки перед ней — на вход. Новая
  таблица с другими колонками начинает связи заново, с теми же колонками — сохраняет их.
- **Задача следует из цели:** категория учит **классы** (имена нумеруются по порядку, целые
  числа берутся как есть), число учит **регрессию** — с квадратичной (MSE) или абсолютной
  (MAE) ошибкой, на цели, масштабированной по строкам обучения, — и результат показывает R²
  (1 — каждое значение верно, 0 — не лучше среднего) и среднюю ошибку в единицах самой
  цели; так же — значок на выходе и финальный тест. «Попробовать» принимает строку значений
  таблицы («60; 2; Центр; 10; 2010; 8») и отвечает числом.
- **Как каждая колонка становится числами:** как есть, 0…1 (мин-макс) или z-оценка;
  категория — флажками (one-hot) или номером; пустые ячейки запрещены, заполняются средним,
  медианой, самым частым значением или нулём, либо такие строки убираются; log(1 + x). Всё,
  что берётся из данных, — масштабы, заполнители, масштаб цели — считается только по
  строкам обучения.
- **Проверки** до обучения — ошибки (обучение откажет), предупреждения и заметки, у
  большинства — исправление в один клик: нет цели, нет входов, подключённой колонки больше
  нет, цель среди входов, свободный текст, пустые ячейки, логарифм отрицательного числа;
  ширина входов против Input, классов больше, чем оценок у сети, больше одного выхода для
  числа (эти исправляют саму сеть — форму Input, выходы последнего слоя — и отменяются
  Ctrl+Z); константная колонка, колонка подключена дважды, две одинаковые колонки; вход
  подозрительно похож на цель (утечка) или совпадает с целью следующих строк (подглядывает
  в будущее); числа очень разной величины (годы около 2000 рядом с числом комнат или
  флажками); дисбаланс классов, мало строк на класс, строки, которые не учатся. Живая
  проверка говорит то же со стороны бэкенда (коды `mapping_*`), а «Обучить» отказывает,
  пока есть ошибка.
- Связи сохраняются с проектом (`train.mapping`); переименованная колонка остаётся
  подключённой.
- *Ролик:* глава сборника 2 (этапы 28–32).
- **Сделано:** `mlconstructor/mapping.py` (`wire`, `fit_of`, `row_features`) и `cells.py`;
  регрессия в тренере (R², средняя ошибка, разбиение по квантилям цели), `/predict`
  (`row` → `value`), `/test`, `/data/preview` (задача, признаки, классы) и экспорт; 8 новых
  кодов ошибок (всего 83); уровень API 28. В редакторе — `core/mapping.ts` (связи, их
  проверки и исправления, сеть, как её видят проверки) и вид «Связи»
  (`editor/data-sheet.ts`). Проверено: случаи связей самого бэкенда, с которыми редактор
  совпадает (`table-cases.json`), подгонка только по строкам обучения, каждая ошибка со
  своим кодом, обе задачи обучены от начала до конца, «Попробовать» и тест, исправления
  живой проверки, разбиение по квантилям, предпросмотр, экспорт и проекты; каждая проверка
  вызвана и каждое исправление применено; окно целиком — перетаскивание, настройки колонок,
  исправления сети, новая таблица, результаты регрессии и «Попробовать», по-русски — всего
  244 юнит-теста и 66 сквозных, 158 тестов бэкенда; тесты поймали все 70 ошибок, нарочно
  внесённых в код (первый проход — 50 из 60, тесты усилены). **Готово, когда** —
  проверено вживую в браузере: два CSV, как их сохраняет Excel (точка с запятой, десятичная
  запятая, русские имена), обучились от начала до конца — 400 клиентов (уйдёт ли: два
  класса) до 83,7 % на новых данных и 300 квартир (цена: регрессия, 8 пустых ячеек) до R²
  0,956 на новых данных и 0,945 на финальном тесте при средней ошибке 378 тыс. ₽; четыре
  исправления — по клику каждое; связи перетащены мышью, сохранены на сервере и открыты
  обратно. Живые данные научили и проверку величин: числа клиентов как есть (до ~66 рядом
  с флажками) дали 61,3 %, квартир (годы около 2000) — R² 0,65, поэтому она сравнивает
  теперь величины, а не разбросы, и предупреждает с различия в 10 раз.

#### Этап 29 — Большие тексты: словарь BPE, PDF / DOCX · **ГОТОВО (2026-12-03)**
Свой текст (Этап 18) в масштабе книги.
- **Открыть книгу:** «Свой текст» читает не только .txt, но и PDF и DOCX (`POST
  /text/extract`; PDF — через `pypdf`, DOCX — стандартной библиотекой Python). Книга снова
  собирается такой, какой её написали: строка, которая продолжается, склеивается со
  следующей, слово с переносом снова целое, лигатуры снова буквы. Скан без текста,
  пароль, повреждённый или чужой файл, слишком большой файл — каждый случай назван своим
  кодом; берутся первые 1 000 000 символов.
- **Словарь BPE, выученный на самом тексте** (без внешних сервисов): сначала символы,
  затем — внутри слова, никогда через границу слов — самая частая пара соседних токенов
  становится новым токеном, снова и снова, до выбранного размера (256 … 4 096). Токенами
  становятся слова со своим пробелом и части слов, поэтому в окно из 64 токенов помещается
  в несколько раз больше текста; текст восстанавливается в точности, и один и тот же текст
  всегда даёт один и тот же словарь. На книге в 1 000 000 символов обучение занимает около
  секунды.
- **Предпросмотр показывает нарезку:** первые 400 токенов текста, каждый своим цветом;
  длина текста в токенах и сколько символов приходится на токен; сколько токенов выучил
  BPE и сколько различает сеть — слишком большой для модели словарь назван, и «Подогнать
  словарь» даёт Embedding и LM head их все; окно длиннее текста названо в токенах.
- **Генерация:** топ-k и топ-p рядом с температурой («смелостью»).
- Токенизатор и его размер сохраняются в проекте; экспорт учит тот же BPE, режет те же
  окна и пишет тот же текст.
- *Ролик:* глава сборника 2 (этапы 28–32).
- **Сделано:** `text.py` (`bpe_learn`, `text_tokens`, `text_ids`, `pick_token`, окна по
  токенам), `documents.py`, `train.tokenizer` / `train.bpe_vocab`, `/generate` с `top_k` /
  `top_p`, `POST /text/extract`, токены в предпросмотре, 5 новых кодов ошибок (всего 88),
  `pypdf` в зависимостях; уровень API 29. Проверено: слова и части слов учатся только
  внутри слов, текст восстанавливается в точности, словарь всегда один и тот же, словарь
  обрезается под сеть, очень длинные куски; окна из токенов целыми блоками, короткий
  текст назван в токенах; топ-k и топ-p выбирают из самых вероятных; Your GPT учится на BPE
  и пишет (топ-k 1 — самый вероятный токен); экспорт пишет как приложение; PDF и DOCX
  читаются — строки склеены, переносы исправлены, сканы, пароли, повреждённые, чужие и
  слишком большие файлы названы, и по HTTP тоже; редактор целиком — символы или BPE в
  цвете, подгонка словаря под BPE, открытие PDF, отправка топ-k и топ-p, по-русски — всего
  244 юнит-теста и 70 сквозных, 164 теста бэкенда; тесты поймали все 27 ошибок, нарочно
  внесённых в код. **Готово, когда** — проверено вживую в браузере: сказка, свёрстанная
  как книга (PDF из Chrome: выравнивание по ширине, переносы, 3 страницы), прочитана
  обратно один в один с исходником, и из DOCX тоже; с BPE (запрошено 512, выучено 434
  токена) и подогнанным словарём на токен приходится 2,8 символа вместо одного —
  «␣маленьком», «␣фонарщике», «␣Тимофей»; Your GPT обучился за 9 с и пишет в стиле сказки с
  топ-k 20 и топ-p 0,9 (такой короткий текст в основном заучивается: 98 % на обучающих
  окнах, 8 % на невиданных — и вердикт это говорит); проект сохранён на сервере вместе с
  токенизатором и открыт обратно.

#### Этап 30 — Временные ряды: свечи · **ГОТОВО (2026-12-03)**
Ваша таблица (Этап 27), прочитанная как ценовые свечи, — учебный и исследовательский пример.
- **Открыть выгрузку:** датасет «Свечи» берёт ту же таблицу, что и «Ваши данные», — CSV со
  свечами, как его выгружает биржа или торговый терминал. Столбцы находятся по названиям
  (`Open time` у Binance, `Date` у Yahoo, `<DATE>` `<TIME>` у «Финама» — дата и время суток
  в двух столбцах, — MetaTrader, `begin` у MOEX, русские названия) или выбираются вручную;
  момент читается из секунд / мс / мкс эпохи, ISO, 05.01.2024, 2024.01.05 или 20240105.
  Свечи берутся по порядку времени; повторы моментов и строки без времени или цены не
  берутся и считаются; пропуски во времени находятся (шаг в 3,5 раза больше обычного —
  выходные между дневными свечами не пропуск).
- **Окна и метка:** окно — последние `lookback` свечей, у каждой отмеченные признаки:
  доходность, логарифм цены, объём, размах, тело, отношение к SMA / EMA, RSI,
  волатильность за период; метка — что цена делает через `horizon` свечей: направление
  (вниз / вверх или вниз / вбок / вверх по порогу — классы) или доходность в % (число,
  учится по MSE или MAE). Вход принимает окно строкой или последовательностью (в любом
  порядке: Conv1d читает сначала признаки); окно или выходы, которые не подходят сети,
  исправляются одним щелчком.
- **Будущее не просачивается:** признаки свечи — из неё и свечей до неё; окно через пропуск
  во времени (или с меткой через него) не берётся (если не оставить такие окна: у биржи с
  сессиями пропуск каждую ночь, и это сказано); разбиение — по порядку времени: обучение,
  затем проверка, затем тест, и перед каждой отложенной частью не берётся `horizon` окон,
  чтобы ни одна метка обучения не заходила в неё; масштаб признаков — только по обучающим
  окнам. До обучения сказано: пропуски, повторы моментов, цены, ушедшие за пределы
  обучающих (логарифм цены запоминает уровни, которые не вернутся), перекос классов — и
  результат, который нужно обойти.
- **График:** свечи, части разбиения за ними, метка каждого окна, окно под курсором и
  свеча, на которую смотрит его метка; после обучения «Предсказать отложенный период»
  отмечает, где сеть права и где ошибается на тестовом периоде, рядом с ориентиром,
  который нужно обойти (всегда самое частое направление обучающей части или всегда её
  средняя доходность), и матрица «было → сказала». «Попробуй» выключено: окно
  масштабированных свечей — не строка для ввода.
- Настройки свечей сохраняются в проекте; экспорт встраивает свечи и строит те же окна,
  метки и разбиение.
- Честная подача везде: учебный и исследовательский пример — не торговая система и не
  финансовый совет; ничто не выставляет заявок и не касается кошельков.
- *Ролик:* глава сборника 2 (этапы 28–32).
- **Сделано:** `series.py` (столбцы, моменты, свечи по порядку времени, пропуски,
  причинные признаки, метки, окна, разбиение по времени с вырезом, масштаб по обучающим
  окнам), датасет `candles` с `train.candles`, `candles` в `/data/preview`, `POST
  /candles/predict`, 3 новых кода ошибок (всего 91), ключ данных прогона учитывает свечи;
  уровень API 30; панель свечей и график в редакторе (`core/candles.ts`,
  `editor/candle-panel`). Проверено: столбцы находятся по названиям в выгрузках Binance, Yahoo, «Финама», MetaTrader и MOEX, моменты и время суток — как в выгрузках; свечи по порядку времени, повторы и строки без времени или цены не берутся; пропуски находятся (выходные — не пропуск), окна через них не берутся; проверки утечки — признаки и метки не заглядывают вперёд, разбиение по времени вырезает горизонт перед каждой отложенной частью на окнах настоящих свечей, масштаб — только по обучающим окнам; от обучения до предсказаний периода (та же тестовая часть, что у финального теста, ориентир — по обучающей части, разница в пределах случайности так и названа), доходность в % (R² и ошибка — как у финального теста), три класса, вход-последовательность в любом порядке; ошибки с кодами и исправлениями (бирже с сессиями сказано, что снять); HTTP, проект, экспорт с теми же окнами; редактор целиком — столбцы и окно уходят на бэкенд, график, окно под курсором, подгонка одним щелчком, отметки предсказаний, по-русски — 254 юнит-теста и 74 сквозных, 174 теста бэкенда; тесты поймали все 52 ошибок, нарочно
  внесённых в код. **Готово, когда** — проверено вживую в браузере: файл в раскладке архива Binance (2 000 часовых свечей, `Open time` в микросекундах, 12 столбцов; сделан здесь: проверка на настоящей выгрузке SOLUSDT ждёт разрешения на скачивание) прочитан сразу — все столбцы найдены, график виден ещё до того, как сеть подходит окну (строка подгонки предлагает «Вход 128» или «Вход [32, 4]», один щелчок). На всех 1 954 окнах (1 366 / 391 / 195, 2 вырезаны) трёхслойный MLP обучился за 1,5 с: 81 % на своих окнах, 52 % на новых, и вердикт говорит, что он их зазубрил; на тестовом периоде 52 % против 51 % у «всегда вверх» — сказано «в пределах случайности» (±7 п. п. на 195 окнах), жёлтым, а не как успех. Доходность: R² −0,11 против средней обучения, знак угадан в 53 %, «не лучше». Файл в раскладке «Финама» (`<DATE>` `<TIME>`, только торговые часы): 166 ночей и выходных не оставили ни одного окна по 32 свечи, и сообщение сказало, что снять; затем 1 454 окна. Экспорт (95 КБ) несёт свечи и те же окна; проект сохранён на сервере (101 КБ) и открыт обратно со всеми настройками; по-английски и по-русски. Найдено и исправлено по ходу: превью падало, пока сеть не подходила окну (теперь сначала свечи); после подгонки входа одним щелчком сведения оставались от старой сети (превью теперь следует за входом и выходами); разница в пределах случайности подсвечивалась как успех; «1,954» по-русски читалось как дробь; часовой файл с сессиями не давал окон и подсказки.

#### Этап 31 — Свои функции активации: редактор формул · **ГОТОВО (2026-12-03)**
Слои со своей математикой под своими названиями.
- **Свой слой:** «Свой слой…» вверху палитры или «Создать слой из ReLU» (LeakyReLU, GELU, SiLU,
  Sigmoid, Tanh) в инспекторе встроенной активации — она открывается формулой, как её пишут в
  математике (`max(x, a * x)` с наклоном именно этого LeakyReLU), чтобы её изменить.
- **f(x; a, b, …):** формула от `x` и коэффициентов, у каждого значение, диапазон, в котором
  он держится, и признак — постоянный или **обучаемый** вместе с весами. Её читает свой
  разборщик по белому списку — числа, x, коэффициенты, pi и e, `+ - * / ^`, сравнения,
  23 функции, — и она **никогда не выполняется как код**: атрибут, строка, квадратная скобка,
  `eval`, `__import__` — ошибки в своём месте, и место подсвечено. Бэкенд считает формулу
  операциями torch; редактор читает ту же грамматику сам, поэтому f(x) и её наклон f'(x)
  перерисовываются на каждое нажатие и каждый ползунок, а общие случаи бэкенда держат обе
  стороны вместе: те же ошибки в тех же местах, те же значения и наклоны, что у autograd torch,
  изломы тоже.
- **Проверки:** не число или бесконечность где-то (логарифм или корень из отрицательного
  числа, деление на ноль), нулевой наклон почти на всём x от -10 до 10 («мёртвая» функция),
  взрывной рост (больше 10 000), нет x — в редакторе и, для слоёв графа, в панели проблем с
  исправлением, которое открывает редактор формулы.
- **«Мои слои»:** сохраняются с названием, описанием и семейством; вверху палитры, в граф —
  одним щелчком, хранятся в проекте и в этом браузере, меняются и убираются. В графе слой-
  формула называется своим именем и показывает формулу; инспектор правит её на месте или в
  редакторе (один шаг отмены).
- **Экспорт:** класс на формулу — обучаемые коэффициенты как `nn.Parameter`, постоянные как
  буферы, диапазон держит clamp, — дающий в точности выход приложения; выгруженный model.py
  учится сам.
- *Ролик:* глава сборника 2 (этапы 28–32).
- **Сделано:** `formula.py` (разборщик, вычисление torch, проверки, код для экспорта,
  встроенные активации формулами), слой `Formula`, `POST /formula/check`, `formula` в
  `/layers`, `layers` в проекте, 10 новых кодов ошибок (всего 101), уровень API 31; свой
  разборщик редактора (`core/formula.ts`) с общими случаями, редактор формулы, «Мои слои».
  Проверено: разборщик отклоняет всё вне белого списка (атрибуты, строки, скобки, eval,
  `__import__`, незнакомые имена, похожие символы Юникода) с кодом и местом, в модуле ничто не
  выполняет текст как код, экспорт пишет torch-код из дерева; значения — torch, наклоны —
  autograd, шесть встроенных активаций формулами дают в точности свои значения, диапазоны держат
  коэффициенты; проверки; сеть с обучаемым и постоянным коэффициентом учится и экспортируется в
  тот же выход, по классу на формулу; ошибки — у своего узла с исправлением, предупреждения — в
  панели проблем; HTTP, формулы в палитре, «Мои слои» в проекте; разборщик редактора — против
  42 ошибок, 41 формулы в 10 точках и 12 проверок бэкенда; редактор целиком — свой слой,
  график, ошибка в своём месте, коэффициенты по именам, «Мои слои», инспектор, один шаг отмены,
  слой из ReLU, слои проекта, по-русски — 264 юнит-теста и 79 сквозных, 181 тест бэкенда;
  тесты поймали все 28 ошибок, нарочно внесённых в код. **Готово, когда** — проверено вживую
  в браузере: открыт проект Input → Linear → Formula → Linear → Output; редактор слоя нарисовал
  max(x, 0) и её наклон, предупреждать не о чем; `x * __import__(x)` отклонено с подсветкой
  места, `exp(x)` — предупреждение (22 030 при x = 10); Swish-β — x · sigmoid(b·x), b учится
  в пределах 0,1…5 — применена к слою и сохранена в «Мои слои» (палитра, этот браузер, проект
  на сервере); сеть обучилась за 1,7 с: 96,6 % на новых данных, 98,0 % на своих — «Обобщает»;
  экспорт несёт класс Swish_7f15e4 с формулой; `x * eval(x)`, вписанное в инспектор, названо
  там же, а «Открыть редактор формулы» из панели проблем открыло его на ошибке; «Создать слой
  из LeakyReLU» открыл max(x, a * x) с a = 0,01 в пределах 0…1; выгруженный model.py сам
  отработал — 4 эпохи, 96,1 % на финальном тесте, записаны model.pt и model.onnx; по-русски и
  по-английски.
- **Добавлено по просьбе пользователя — оптимизаторы и подсказки при наведении:** в настройках
  обучения выбирается любой из 16 оптимизаторов torch, которые подходят этому циклу, — SGD
  (обычный, с импульсом, с Нестеровым), Adam, AdamW, AMSGrad, NAdam, RAdam, Adamax, RMSprop,
  Adagrad, Adadelta, Adafactor, ASGD, Rprop и L-BFGS (SparseAdam не предлагается: ни один слой
  здесь не даёт разреженных градиентов) — в списке по семействам. При наведении каждый
  показывает, что он делает, свои плюсы, для каких задач он хорош, на что смотреть и с какой
  скорости обучения обычно хорошо стартует; если заданная отличается больше чем в 10 раз, её
  ставит один щелчок. Затухание весов — отдельная настройка (у AdamW по умолчанию 0,01).
  L-BFGS пересчитывает батч через closure: потеря «не число» заставляет поиск шага отступить, а
  шаг, который всё же ломает веса, не принимается; о маленьких батчах предупреждение;
  генеративной сети он не даётся — с кодом ошибки и исправлением в один щелчок (AdamW); об
  этом сказано под настройками обучения ещё до обучения — живая проверка перезапускается при смене
  оптимизатора.
  Скорость обучения оценивается по меркам выбранного оптимизатора (1 — нормально для Adadelta и
  L-BFGS). Экспорт учит тем же оптимизатором с теми же настройками (`OPTIMIZER_KW`). Каждый слой
  палитры — и каждый из «Моих слоёв» — показывает карточку при наведении: что делает, плюсы,
  когда брать; инспектор говорит то же под описанием слоя. `GET /optimizers`, `pros` и `use` в
  `/layers`, один новый код ошибки (всего 102). Проверено: каждый оптимизатор — тот класс torch,
  который назван, со своими настройками, и снижает потерю из одной и той же точки; затухание 0
  у AdamW передаётся как 0; сломанный шаг L-BFGS оставляет веса как были; через приложение
  AdamW и L-BFGS учат, экспорт учит с L-BFGS, отказ генеративной сети — при обучении, по HTTP и
  в проверке редактора; подсказка есть у каждого слоя, и по-русски тоже; редактор целиком —
  список по семействам, карточка, выбор уходит в обучение и хранится в проекте, затухание весов,
  обычная скорость одним щелчком, отказ до обучения и его исправление, карточка слоя после паузы
  и сразу с клавиатуры, инспектор, по-русски — 272 юнит-тестов и 83 сквозных, 185 тестов
  бэкенда; тесты поймали все 36 ошибок, нарочно внесённых в код. Проверено вживую: сеть Input → Linear → Swish-β → Linear → Output на гауссовых облаках обучилась с AdamW за
  1,7 с — 97 % на новых данных, 98 % на своих, «Обобщает»; экспорт называет `torch.optim.AdamW` с
  `{'weight_decay': 0.01}` и шагает через closure; с L-BFGS поле затухания пропало, а «Обычно
  хорошо стартует со скоростью обучения 1 · Поставить 1» поставило её одним щелчком; на батчах по
  64 — 97,6 % и предупреждение о шумных шагах, на всех 717 строках сразу — 5 шагов за 0,13 с,
  100 % на своих строках и 97,1 % на новых (потеря на новых 3,05 против 0: ошибается очень
  уверенно); у VAE с L-BFGS под настройками обучения сказано «L-BFGS не может обучать генеративную
  сеть…» с кнопкой «Учить с AdamW» — она выбрала AdamW (затухание 0,01), и предупреждение ушло;
  затем VAE обучился с AdamW — 2 эпохи, 220 шагов, 12,5 с, ошибка 0,2012 на новых картинках против
  0,2015; карточка при наведении у Linear, Swish-β (f(x) = x * sigmoid(b * x)), AdamW и Adafactor —
  слева от панели, где справа нет места, и вверх у нижнего края экрана; с Adam при стандартных
  0,01 совет не появляется; по-русски и по-английски.

#### Этап 32 — Свои градиенты и слои с весами · **ГОТОВО (2026-12-04)**
Слой с нуля: формула, веса и градиент.
- **Свой наклон** (surrogate-градиент): вторая формула s(x) от x и коэффициентов — своя или
  готовая (быстрая сигмоида, наклон сигмоиды, прямоугольник, сквозной), — которую обучение берёт
  вместо f'(x): для ступеньки, порога, квантования или спайка, у которых настоящий наклон почти
  везде нулевой. Прямой ход по-прежнему даёт f(x), обратно идёт градиент s(x) (не число там —
  считается нулём), а коэффициенты учатся по настоящему наклону f. Редактор рисует s(x) рядом с
  настоящей f'(x) и говорит, на какой доле отрезка каждый оставляет сеть без градиента; проверки
  смотрят на тот наклон, который берёт обучение (ступенька со своим наклоном не «мёртвая»).
- **Слои с весами:** формула над признаками и собственными тензорами — вектор [n] или матрица
  [n, m], каждый размер — число, `in` (признаки входа) или `out` (размер выхода слоя), начало —
  случайное, нули или единицы, учится или постоянный, — с `@` (матрица весов на вектор признаков:
  `W @ x`) и `mean sum var norm` по признакам: свой Linear (`relu(W @ x + b)`), затвор
  (`x * sigmoid(W @ x + b)`), полиномиальный слой (`W1 @ x + W2 @ x^2 + b`), своя нормализация
  (`(x - mean(x)) / sqrt(var(x) + 1e-5) * g + b` — в точности LayerNorm). Размеры выводятся и
  проверяются — числа соединяются поэлементно, когда размеры совпадают, матрица умножается на
  вектор своей ширины, — а где не сходятся, это сказано («9 признаков и 16 признаков»); вместо
  графика редактор показывает размеры каждого веса, выхода и число чисел в весах. Коэффициент
  становится весом одним щелчком.
- **Сохранить цепочку как слой:** выбранные слои, идущие один за другим, — в «Мои слои» одним
  блоком, с названием и описанием, и по желанию в граф одним блоком вместо них (один шаг отмены);
  из «Моих слоёв» он ставится одним узлом Repeat со своим именем и цепочкой внутри.
- **«Мои слои» файлом:** в файл с форматом и версией и обратно — файл из более новой версии
  отклоняется с подсказкой, что делать, слой, чья формула не читается или чьих слоёв в приложении
  нет, пропускается с причиной, уже имеющийся не удваивается, другой с занятым ключом получает свой.
- *Ролик:* глава сборника 2 (этапы 28–32).
- **Сделано:** свой наклон и веса в `formula.py` (`@` и редукции в грамматике, `read_weights`,
  `shape_of`, `parse_grad`, прямой ход с s(x) в качестве градиента, torch-код для экспорта,
  проверки слоя с весами на случайных входах), у слоя Formula — `grad`, `weights` и `out` (размер
  выхода выводится, в экспорте — класс на формулу с весами и своим наклоном), `name` у блока,
  `/formula/check` со своим наклоном и весами, свои слои со своим наклоном, весами или цепочкой — в
  проекте, 3 новых кода ошибок (всего 105); разборщик редактора с той же грамматикой и формами
  (общие случаи бэкенда: 61 ошибка, 21 случай размеров, 7 своих наклонов, 7 ошибок наклона), свой
  наклон и веса в редакторе формулы, «Сохранить как слой…», «Мои слои» в файл и из файла.
  Проверено: ступенька, которая почти не учится, учится со своим наклоном (40 % → 94 % на новых
  данных), обратный ход экспорта даёт тот же наклон; свой Linear, затвор, полиномиальный слой и своя
  нормализация учатся и экспортируются в тот же выход, нормализация совпадает с LayerNorm; веса,
  размеры и свои наклоны названы у своего узла с частью и исправлением; HTTP; сохранённая цепочка
  строится с параметрами цепочки, учится и экспортируется одним блоком, сброс настроек оставляет
  имя блока; разборщик редактора — против общих случаев бэкенда; редактор целиком — свой наклон
  готовый и свой, нарисован и сравнён, сохранён и отдан узлу; слой с весами из готового, его
  размеры, несходящиеся размеры, коэффициент → вес; цепочка сохранена слоем вместо цепочки (один
  шаг отмены), снова из «Моих слоёв», переименована; «Мои слои» в файл и обратно, более новая
  версия отклонена — и по-русски — 279 юнит-тестов и 88 сквозных, 190 тестов бэкенда; тесты
  поймали все 41 ошибок, нарочно внесённых в код. **Готово, когда** — проверено вживую в
  браузере: проект Input → Linear 2 → «Спайк» (step(x) со своим наклоном — быстрая сигмоида, k = 4) →
  Linear 4 → Output обучился до 94,1 % на новых данных (96,4 % на своих строках, 2,4 с); со
  стёртым в инспекторе своим наклоном та же сеть дала 40,2 % (47,6 %) — «Пока не выучила», — а
  панель проблем назвала мёртвую активацию и предложила свой наклон; её «Открыть редактор
  формулы» открыл формулу узла: готовая быстрая сигмоида нарисовала зелёную s(x) рядом с
  настоящей f'(x) по нулю, «настоящий наклон нулевой на 100 %, свой — на 0 %», предупреждать не о
  чем; слой с весами из «Своего Linear»: W 16 × 8, b 16, «На выходе: 16 признаков (на входе 8)»,
  144 числа, без графика; сеть Linear 12 → MyNorm (своя нормализация, 24 параметра) → MyLinear
  (relu(W @ x + b), out 16, 208 параметров) → Linear 4 обучилась до 98,0 % на новых данных
  (99,2 %, 0,29 с), а экспорт записал классы MyLinear_… и MyNorm_… с их весами; Linear и MyNorm
  выделены, «Сохранить как слой…» с названием «Моя пара» превратил их в один блок на 132
  параметра, который учится так же (98 %), один шаг отмены вернул цепочку, а из «Моих слоёв»
  блок встал снова, с карточкой («Блок из 2 слоёв: Linear → MyNorm»); «Мои слои» ушли в файл
  (формат mlc-my-layers, версия 1) и вернулись: «Добавлено: 1 слой; уже были: 2. Пропущены:
  Сломанный (формула не читается)», файл формата 2 отклонён; по-русски и по-английски.

#### Этап 33 — Растущие сети: GNG, SOINN, ESOINN, эволюция · **ГОТОВО (2026-12-04)**
Сети, размер которых не рисуют, а он вырастает из данных, — сначала как отдельная
структура, где каждое правило роста на виду.
- **Растущая сеть** — свой вид модели (не слой графа torch): узлы — прототипы в
  пространстве входов — соединены рёбрами, у которых есть возраст. **Правила роста** —
  параметры, которые видно и можно менять: когда добавляется узел (каждые λ шагов или
  когда так говорит порог ошибки / сходства), насколько сдвигаются победитель и соседи
  (ε_b, ε_n), когда ребро стареет и умирает (a_max), как затухают ошибки (α, β), когда
  узел — шум и удаляется (SOINN / ESOINN: пороги сходства, плотность, слияние подклассов).
- **Алгоритмы:** GNG (растущий нейронный газ), SOINN и ESOINN (самоорганизующиеся
  инкрементные сети: учатся на лету, не требуют заданного числа узлов, устойчивы к шуму)
  и **эволюционный** движок — популяция геномов, отбор, скрещивание и мутации, эволюция
  весов или целых топологий (в духе NEAT). Другие (GWR, растущие самоорганизующиеся карты)
  — на той же структуре.
- **Лимиты расширения:** не больше N узлов / рёбер, бюджет узлов на шаг, минимальное
  расстояние между узлами, правило остановки (ошибка ниже цели, нет роста N шагов),
  лимиты времени и памяти — достигнутый лимит называется, а не обрезается молча.
- **Метрики для настройки:** ошибка квантования, узлы и рёбра во времени, кластеры
  (компоненты связности), плотность и полезность узлов, кривая роста; для эволюции —
  приспособленность и разнообразие по поколениям.
- **Наглядность:** сеть рисуется прямо поверх данных по мере роста (для широких входов —
  проекция на плоскость), ползунок проигрывает рост шаг за шагом, у каждого алгоритма
  есть готовые настройки.
- Учится на датасетах библиотеки и ваших таблицах — без меток (кластеры) и с метками
  (узлы получают метку большинства: классификатор); хранится с проектом;
  экспортируется в самостоятельный Python.
- *Готово, когда:* GNG, SOINN, ESOINN и генетический алгоритм растут вживую в приложении
  на плоских фигурах и настоящем датасете, рост можно проиграть заново, каждое правило и
  лимит показаны вместе с их действием, и каждый алгоритм проверен на известном
  поведении (GNG покрывает кольцо; SOINN находит верное число кластеров сквозь шум;
  эволюция повышает приспособленность).
- *Ролик:* сети, которые растут сами, — GNG, SOINN и эволюция рядом (глава сборника 3).
- **Сделано:** сам рост — `growing_core.py` на чистом NumPy: одна структура (узлы, соединённые рёбрами, у которых
  есть возраст) и четыре набора правил: GNG (по Фрицке: узел каждые λ шагов там, где ошибка больше всего), SOINN
  (однослойный: вход за порогом сходства победителя или второго становится узлом, шум уходит каждые λ шагов),
  ESOINN (плотность узлов, подклассы по пикам плотности, правило объединения из статьи — плотность считается в
  средних длинах ребра со своим контрастом k, потому что в единицах статьи плотности наших фигур сливались; узел
  моложе периода, соединяющий два других, не принимается за шум) и генетический алгоритм (геном — набор узлов;
  турниры, элита, скрещивание по случайному разрезу, сдвиг, добавление и удаление узлов; приспособленность —
  покрытие в единицах разброса данных, или точность меток, минус цена за узел; разнообразие по «отпечаткам»).
  Каждое правило считает, что сделало, каждый лимит — узлы, рёбра, бюджет за период, минимальное расстояние,
  память, время, целевая ошибка, стоп без роста — говорит, когда сработал впервые и сколько раз. Сторона
  приложения (`growing.py`): каталог (24 правила роста, 9 лимитов, 7 фигур, 6 готовых настроек — и по-русски),
  `GET /growing`, `POST /grow`, `/grow/stream` (снимки вживую; рост в своём потоке на языке запроса, ушедший
  читатель его останавливает) и `/grow/export` (ядро копируется целиком, поэтому скрипт выращивает ту же сеть);
  данные проекта (обучающая часть растит сеть, проверочная проверяет метки большинства; широкие строки рисуются в
  плоскости наибольшего разброса; таблицы по умолчанию нормируются, картинки — нет); выращенная сеть хранится с
  проектом (`growing`). Окно «Растущая сеть» в редакторе: алгоритм, готовые настройки, данные, каждое правило и
  лимит с тем, что они делают, а после роста — что сделали, на языке и в числах страницы (и у сохранённой сети);
  сеть растёт вживую поверх данных, ползунок и «Проиграть» повторяют рост, числа каждого снимка и их графики (у
  эволюции — приспособленность и разнообразие по поколениям); «Сохранить в проект», «В Python». Проверено: GNG
  покрывает кольцо (60 узлов на радиусе 0,93–1,07, ни одна точка окружности не дальше 0,097 от узла, одна
  компонента), SOINN находит 4 кластера сквозь 10 % шума на 4 зёрнах из 4, все отложенные точки верны, ESOINN
  держит 4 крупных чистых кластера, эволюция повышает приспособленность (−0,244 → −0,206, никогда не падая,
  разнообразие 0,62 → 0,23), каждый лимит назван, то же зерно растит ту же сеть, поток совпадает с одним вызовом,
  экспорт выращивает сеть заново в отдельном процессе, картинки остаются как есть; слова и числа редактора для
  каждого действия, окно целиком — рост вживую, повтор, диапазоны, алгоритмы и готовые настройки, данные проекта,
  сохранение и повторное открытие, экспорт, отказ словами — и по-русски — 292 юнит-теста и 92 сквозных, 197 тестов
  бэкенда; тесты поймали все 41 ошибку, нарочно внесённую в код (сначала 39: одна оказалась равносильной исправному
  коду и заменена, одну пропускал тест, не перерисовывавший страницу, — тест исправлен). Как есть: на наших фигурах
  ESOINN не делит
  надёжно два перекрывающихся кластера — контраст плотности k показан как правило с его действием, а не обещан.
  **Готово, когда** — проверено вживую в браузере: «GNG покрывает кольцо» вырос вживую поверх 1 500 точек (окно
  застало шаг 14 718 из 20 000 с кнопкой «Стоп») — 60 узлов на кольце, 88 рёбер, один кластер, ошибка квантования
  0,0543, за 1,5 с; под λ — «Узлов вставлено по правилу «каждые λ шагов»: 58», лимит узлов подсвечен: «Лимит узлов
  (60) достигнут на шаге 5 900; пропущено вставок: 142»; «Проиграть» повторил рост снимок за снимком, маркер
  двигался по графикам; SOINN на четырёх кластерах под 10 % шума: 59 узлов, 4 кластера, 100 % отложенных точек,
  «Узлов удалено как шум: 3 215», число узлов — пилой; ESOINN: 4 кластера, 4 подкласса; на перекрывающихся
  кластерах с k = 5 разрезал 25 рёбер между подклассами, но остался одним кластером (98 % по меткам); эволюция без
  меток: лучшая приспособленность росла в 18 поколениях из 60 (в конце −0,2056), средняя — следом, разнообразие
  падало, за 0,8 с; GNG на двух лунах с метками: 80 узлов, луны — два кластера, 100 %; на настоящем датасете —
  строках MNIST из проекта (2 800 картинок по 784 числа для роста, 800 отложено): 100 узлов за 4,5 с, ближайший
  узел верен для 83 % отложенных картинок как есть и для 75,4 % после нормировки — поэтому картинки больше не
  нормируются по умолчанию; сеть сохранена в проекте (552 КБ на сервере) и показана снова при открытии проекта;
  экспорт вырастил кольцо заново в отдельном процессе — «the same network as in the app: True»; по-русски и
  по-английски.

#### Этап 34 — Растущие сети в графе: входы и выходы · **ГОТОВО (2026-12-08)**
- Растущая сеть становится **нодой на холсте**: на входе — вектор (сырые признаки или
  выход другого слоя, например эмбеддинг энкодера), выход выбирается — номер
  победителя, расстояния до ближайших узлов, one-hot или мягкая принадлежность, прототип
  победителя (квантованный вектор), метка кластера.
- Связь в обе стороны: ML-энкодер питает растущую сеть (признаки CNN → кластеры SOINN),
  растущая сеть питает ML-голову (прототипы → линейный классификатор, RBF-нейроны);
  формы выводятся, живая проверка их знает.
- Порядок обучения явный: фазы роста и фазы градиента — замороженные, поочерёдные или
  совместные — и что видит каждая.
- *Готово, когда:* граф «энкодер → растущая сеть → классификатор» обучается от начала до
  конца в живом приложении и экспортируется, а каждый режим выхода покрыт тестами.
- *Ролик:* энкодер, растущая сеть и классификатор в одном графе.
- **Сделано:** растущая сеть — нода графа: `GrowingNet` (`layers/growing.py`, семейство «растущие сети»). На входе
  вектор (более широкий вход вытягивается в строку), узлы хранятся в собственных буферах модели — прототипы, какие
  из них живы, их кластеры и рёбра, масштаб входа, — поэтому сохраняются вместе с весами прогона и в экспорте.
  Растёт кодом этапа 33, теперь потоком, батч за батчем (`growing_core.Stream`: GNG, SOINN или ESOINN; первые строки
  становятся первыми узлами; сеть, загруженная из весов, растёт дальше; генетический алгоритм растит сеть только вне
  графа). Семь выходов: мягкое назначение (softmax минус квадрата расстояния, ширина — в средних длинах ребра),
  победитель one-hot, RBF-нейроны, расстояния до k ближайших узлов, прототип победителя (градиент идёт к слоям перед
  сетью насквозь), кластер победителя и его номер; последние три градиента не дают, и живая проверка об этом говорит
  (`growing_no_gradient`, исправление — выход, который даёт). Порядок обучения — настройка: расти и учиться вместе
  (каждый батч — шаг роста и шаг градиента), сначала рост (первые эпохи сеть только растёт, потом остаётся как есть,
  а голова учится), по очереди; тренер проводит фазу роста без шага градиента, а порядок, при котором рост занимает
  все эпохи, назван (`growing_order`). Правила роста — из этапа 33, задаются в ноде, каждое в своём диапазоне,
  варианты названы на языке страницы; после обучения инспектор говорит, что выросло: узлы, рёбра, кластеры, строки
  роста, что сделало каждое правило, каждый достигнутый лимит. Экспорт записывает код роста в скрипт (тогда ему
  нужны torch и NumPy) вместе с фазами. В библиотеке — «Энкодер + растущая сеть» (`growing_cnn`): маленькая CNN
  превращает каждую цифру в 32 числа, GNG выращивает среди них до 64 прототипов и ставит на место каждого вектора
  ближайший, Linear его читает — 93,3 % на MNIST за 4 эпохи на CPU; с мягким назначением вместо прототипа — 23–37 %,
  как есть. Проверено: форма, числа и градиент каждого выхода, неверные настройки и картинка на входе названы;
  каждый порядок растит и учит, когда должен; энкодер → растущая сеть → классификатор на облаках учится от начала до
  конца — 95 % с мягким назначением, 96,9 % с RBF-нейронами, 98,1 % с прототипом на проверочных строках, — и экспорт
  учится так же; два новых кода (всего 107), каждое исправление сверено с редактором (75 случаев).
- **Правки по просьбе 2026-12-08** (скриншот и слова пользователя): «Подключить новый Input для «condition»» у блока
  FLUX, к которому было подключено только условие, давало ему второе условие, и ошибка оставалась. Теперь
  подключённые связи слоя с несколькими входами остаются на входах, которым подходят их формы (одинокое условие
  остаётся условием), свободный вход занимает незанятый Input или новый, форма нового Input такая, какую весь слой
  принимает со своими настройками (528×64 токенов у FLUX), связи ставятся в порядке входов, а новая нода никогда не
  ложится поверх старой. Окно растущей сети растит сеть на выбранных колонках своей таблицы — входы отмечаются
  галочками, цель выбирается: категория подписывает узлы своими классами, число — четырьмя диапазонами по
  квартилям, можно и без цели, — а на другом датасете — на признаках, перечисленных номерами («1-4, 7»). «Изменить
  как свой датасет»: встроенный датасет копируется в свою таблицу — ровно те числа, которые видит обучение, метка —
  категорией, связи как у датасета, строк столько, сколько вмещает таблица (`POST /data/copy`), — а сам встроенный
  датасет не меняется. Настройки сохраняются при каждом изменении — окна растущей сети и генерации текста теперь и в
  проекте (`editor.settings`, пишется, только когда есть что писать), — и у каждой части есть «По умолчанию»: у окна
  роста и генерации — с «Вернуть как было», у обучения (эпохи, оптимизатор, скорость обучения, батч, примеры,
  проверки, ранняя остановка, устройство, чекпойнты; данные не меняются) и у слоя (блок сохраняет свои внутренние
  слои) — одним шагом отмены (Ctrl+Z). Найдено при живой проверке и исправлено: копия MNIST училась хуже самого
  MNIST (47,6 % вместо 63,0 % на строках обучения) — её пиксели 0…255 масштабировались колонка за колонкой, и редко
  загоравшийся пиксель у края растягивался, как центральный; теперь в копии те самые числа, которые видит обучение,
  и она учится в точности как датасет (те же кривые до последней цифры). Тесты: 305 юнит-тестов и 100 сквозных,
  202 теста бэкенда; тесты поймали все 38 ошибок, нарочно внесённых в код (сначала 37: связь, которая подходит к своему входу как есть, могла через преобразование уехать на другой вход, — на это добавлен тест).
- **Готово, когда** — проверено вживую в браузере: «Энкодер + растущая сеть» обучилась на MNIST за 6,3 с (176
  шагов) — 93,3 % на строках, которых не видела, 93,4 % на строках обучения; инспектор рассказал, что выросло: 64
  узла, 264 ребра, один кластер, 11 200 строк роста, 62 узла по правилу «каждые λ шагов», «Лимит узлов (64)
  достигнут на шаге 6 300; пропущено вставок: 50»; экспорт (1 567 строк, код роста внутри, torch и NumPy)
  компилируется. Правки: граф пользователя с FLUX — «Подключить новый Input для «tokens» (528×64) (“input_2”
  остаётся на «condition»)», затем «Проблем нет», новый Input — рядом со старым; MNIST скопирован в свою таблицу
  (512 строк, 784 признака → «label») и учится в точности как MNIST — 54,9 % на новых данных и 63,0 % на строках
  обучения оба раза, те же потери 1,4434 / 1,3739, — а перед заменой своей таблицы окно спросило; окно роста на своей
  таблице: x1, x2, x3 без «id», узлы подписаны «label» — 3 числа в строке, 60 узлов, 84,5 % отложенных строк верно;
  число x3 как цель — ушло из входов, четыре диапазона, 25 % (x3 по x1 и x2 в этой таблице не угадывается, и окно
  говорит это как есть); настройки сохранились при закрытии окна и в проекте на сервере (`editor.settings.grow`:
  колонки, λ = 250), «По умолчанию» и «Вернуть как было»; «По умолчанию» у обучения и Ctrl+Z (вернулись 9 эпох);
  «По умолчанию» у слоя (Linear 128 → 64, формы ниже перерисованы) и Ctrl+Z; по-русски.

#### Этап 35 — Гибриды: эволюция настраивает обучение сети (исследование) · построен 2026-12-18, приёмка не пройдена
Этап-исследование: сначала продуман и согласован в проектной записке, потом построен.
- **Гибрид: эволюция настраивает обучение сети проекта** — генетический алгоритм
  подбирает скорость обучения, размер батча, оптимизатор, затухание весов и долю
  каждого Dropout; сама сеть — её слои и их ширины — остаётся как есть.
- **Контроль того же размера:** случайный перебор с тем же числом копий — показывается
  рядом с эволюцией, что бы он ни нашёл.
- **Журнал эксперимента:** каждая копия с настройками, честной оценкой на проверочной
  части (никогда не на тестовой), ценой и родословной — откуда взялась каждая
  настройка; то же зерно — тот же журнал, поиск можно проиграть заново.
- **Финальная проверка — один раз, в конце:** настройки проекта, лучшая копия эволюции и
  лучшая копия перебора учатся заново на трёх новых зёрнах с полным бюджетом проекта и
  меряются на тестовой части, которую поиск не читал: среднее, разброс и «лучше» — только
  когда разница больше разброса.
- *Готово, когда:* эволюция обходит настройки проекта на тестовой части — в среднем по
  трём зёрнам и больше разброса (MNIST, 4 000 строк) — в живом приложении; сравнение со
  случайным перебором показано, каким бы ни вышло; поиск проигрывается заново.
- *Ролик:* эволюция настраивает нейросеть.
- **Построено:** окно «Гибриды» (кнопка в верхней панели, рядом с «Растущей сетью») и `evolve.py` на сервере.
  Эволюция меняет только то, что уже есть в обучении проекта, — скорость обучения (в логарифмической шкале), размер
  батча (степени двойки), оптимизатор (восемь по умолчанию; можно отметить любой, что учится батчами), затухание
  весов и долю каждого Dropout — у каждой настройки видны значение в проекте и пределы; сама сеть не меняется
  никогда. Генетический алгоритм — первая копия с настройками проекта, турнирный отбор, скрещивание и мутации,
  лучшие копии переходят дальше (8 × 6 по умолчанию: обучаются 38 копий) — и случайный перебор того же размера
  идут рядом: каждая копия учится на строках проекта с его зерном и оценивается на проверочной части; тестовые
  строки за весь поиск не читаются (тест превращает их в NaN, а числа поиска не меняются). Журнал хранит каждую
  копию с настройками, оценкой, временем и родословной — откуда взялась каждая настройка; то же зерно даёт тот же
  журнал, «Проиграть поиск» показывает его копия за копией, «Применить» переносит настройки копии в проект (Ctrl+Z
  возвращает). Финальная проверка — один раз, в конце: настройки проекта на момент поиска, лучшая копия эволюции и
  лучшая копия перебора учатся заново с полным бюджетом проекта на трёх новых зёрнах (новые начальные веса и
  порядок батчей; строки и деление те же) и меряются на тестовой части — таблица со средним и разбросом и выводы
  словами, «лучше» — только когда разница больше разброса между зёрнами. Отказ — словами: нет тестовой части,
  строки или их деление изменились после поиска, настройка, которой нет в проекте, значение, которое поиск не мог
  попробовать. «Экспорт .py» пишет сеть с настройками копии. **Приёмка** (отдельный стенд живого приложения, Chrome, 2026-12-18,
  на процессоре): MNIST, 4 000 строк (обучение 2 800, проверка 800, тест 400) с настройками нового проекта (3 эпохи,
  скорость 0,01, батч 64, Adam, Dropout 0,5). Поиск 8 × 6 — 75 обучений за 43 с (50 с при повторе), пик памяти бэкенда
  626 МБ; на проверочной части проект 90,5 %, лучшая копия эволюции (№64: 0,0125 · батч 32 · RAdam · затухание 0,00109 ·
  Dropout 0,4) 91,9 %, лучшая копия перебора (№11) 92,1 %. Финальная проверка — 9 сетей за 8,7 с — на тесте: проект
  90,8 % (разброс между зёрнами 0,5 пункта), эволюция 90,0 % (1,2), перебор 90,4 % (3,0); все разницы в пределах
  разброса: здесь эволюция настройки по умолчанию **не** обходит — 1,4 пункта, выигранные на проверочной части, до теста
  не дошли («проклятие победителя», ради которого и нужна финальная проверка). То же зерно дало тот же журнал — все 75
  копий — и ту же финальную проверку до последней цифры; «Проиграть поиск» работает. С настройками слабее — 1 эпоха,
  скорость 0,001, Dropout 0,3 (проект ролика): поиск 26 с, проверка 5 с; на тесте проект 78,4 % (разброс 1,3), эволюция
  85,1 % (+6,7 пункта, больше её разброса 5,8), перебор 86,7 % (+8,3, больше 3,2); эволюция и перебор — в пределах
  разброса друг от друга.

#### Этап 36 — Обучение в Google Colab · 36.1 ГОТОВО (2026-12-18) · 36.2 ГОТОВО (2026-12-21)
Сеть, собранная в редакторе, учится в собственном Google Colab пользователя, на видеокарте
Google, — поэтому открытый для всех редактор никогда не обучает на своём сервере. Правила Colab
разрешают блокнот, который запускает сам пользователь, но не веб-приложение, раздаваемое из
Colab, — поэтому редактор передаёт Colab задание, а обучает его блокнот.
- **36.1 — кнопка «Colab» и блокнот** · **готово (18.12.2026).** Кнопка **Colab** рядом с
  **«Обучить»** сохраняет *файл задания* (`<проект>.colab.json`: граф и настройки обучения ровно в
  том виде, в каком их отправляет «Обучить», имя проекта и язык редактора) и открывает в Colab
  [`colab/ml_constructor.ipynb`](colab/ml_constructor.ipynb) из этого репозитория. Блокнот
  клонирует репозиторий и учит сеть кодом самого бэкенда, подготовленной так же, как сервер
  готовит `/train` (`device: auto` — видеокарта, если Colab её дал; стартовые веса запуска и его
  контрольная точка остаются у бэкенда, который их хранит, поэтому в Colab сеть учится с нуля):
  эпохи по мере готовности, кривые, итоговый тест на отложенных строках и скачанные веса
  (`.weights.pt`) — они загружаются обратно кнопкой «Загрузить веса»; код PyTorch (`.py`) ждёт в
  панели «Файлы» Colab. Блокнот говорит на языке редактора; файл, который не задание, и граф,
  который не обучается, — отказ словами, без трассировки. Прежде чем что-то покинет редактор,
  кнопка просит те же данные, что и «Обучить»; если браузер не открыл новую вкладку, ссылка на
  блокнот дана словами; шаги остаются на экране, пока их не закроют. **Проверено в Colab**
  (бесплатная T4, 18.12.2026) на задании проекта «Гибриды: MNIST с Dropout» (4 000 строк, 1 эпоха):
  обучение на видеокарте за 8,6 с вместе со скачиванием MNIST, на проверочной части 80,8 %,
  на 400 тестовых строках 77,5 %.
- **36.2 — редактор как статический сайт** · **готово (21.12.2026).** `ng build --configuration
  static` делает редактор сайтом совсем без бэкенда: формы, число параметров, проблемы и их
  исправления в один клик, инспектор связей, умные переходники и открытие файла проекта считаются
  в браузере — переносом собственного кода бэкенда на TypeScript (`frontend/src/app/core/offline/`),
  с теми же текстами по-английски и по-русски; каталоги, библиотека и русские тексты бэкенда
  запечены в JSON скриптом `backend/tools/offline_bake.py`. Сети учатся только в Colab: главная
  кнопка — **«Обучить в Colab»**, а «Обучить», «Прогнать», «Экспорт», «Растущие сети», «Гибриды»
  и «Загрузить веса» ждут в полной версии, на которую страница ссылается на GitHub, — как и PDF
  и DOCX, строки встроенного набора и подсказка словаря BPE. **Проверено**: перенос даёт ровно
  ответы бэкенда на 507 случаях (библиотека, каждый слой на пяти формах, сломанные графы на обоих
  языках, 58 вариаций — диагноз, переходники и инспектор каждой связи) и на 72 файлах проектов
  (старые форматы, испорченные, свои слои); в Chrome статическая сборка открывает шаблоны, собирает,
  чинит, открывает флагман в настоящем размере и файл проекта, по-английски и по-русски, без единого
  запроса к серверу. Файл проекта проверяется мягче, чем моделью бэкенда (испорченный вручную может
  получить отказ другими словами); каждый новый слой и каждая правка диагноза теперь пишутся
  дважды — тест бэкенда падает, пока запечённые файлы и случаи не переписаны.
- **Правки по просьбе 2026-12-21** (скриншот и слова пользователя): блоку перекрёстного внимания и
  блоку FLUX без второго входа предлагалось только «Подключить новый Input для «context» (77×768)»
  — вход, в который не придут данные (обучение заполняет только шаг диффузии и шум). Теперь слою,
  которому не хватает входа, предлагается несколько исправлений, и все — из данных самой сети:
  слой поблизости через преобразование на связи (напрямую, среднее последовательности, вектор как
  последовательность, картинка как последовательность, среднее каждого канала, развёртка) —
  сначала конец ветки, чей выход никуда не идёт, затем ближайшие, — или данные первого входа через
  преобразование и новый Linear; новый Input — только для того, что обучение заполняет само, или
  когда в сети нет подходящих данных. Граф пользователя: три исправления для блока перекрёстного
  внимания, три — для блока FLUX после него, и после двух нажатий сеть собирается без единого
  предупреждения; редактор применяет каждое исправление так же, как бэкенд (76 случаев), и
  статический сайт предлагает то же самое.
- **36.3 — один клик** *(дальше)*: задание попадает в Colab через Google Диск пользователя, а не
  через скачанный файл.

#### Этап 37 — Документация: своя вкладка и «?» у каждого поля · ГОТОВО (2026-12-23)
Просьба 2026-12-22: подробная документация по всему конструктору отдельной вкладкой и значок
вопроса у каждого поля, который ведёт в то место документации, где говорится именно об этом
компоненте; в каждом описании — что это, зачем это нужно, как это использовать, какие пределы, как
это работает (подробно), а в конце два примера, простой и сложный.
- **Вкладка «Документация»** рядом с **«Редактор»** (редактор остаётся как был: скрыт, а не закрыт;
  открытое в нём окно прячется вместе с ним и возвращается; клавиши редактора не действуют на
  скрытый холст, Ctrl+S по-прежнему сохраняет): поиск по всем словам (должны найтись все слова;
  ё = е), содержание по группам — начало, холст, слои по семействам палитры, связи, проверка сети,
  обучение, оптимизаторы, данные, результаты, растущие сети, окна, — путь, **«Назад»**, части
  раздела кнопками, его настройки ссылками, **«Предыдущая»** / **«Следующая»**. Текст загружается
  только при открытии вкладки, отдельным куском на каждый язык.
- **147 разделов на каждом языке**: 66 слоёв палитры, 11 преобразований на связи и диагноз сети,
  каждая настройка обучения, 16 оптимизаторов, 8 наборов данных, результаты, растущие сети с их
  правилами и пределами, окна («Данные», «Свечи», свой слой, «Мои слои», «Гибриды», «Растущая
  сеть») и пять руководств (что это, первая сеть, экран, формы данных, онлайн-версия). Каждый
  компонент отвечает на шесть вопросов; 269 сетей-примеров, одинаковых на обоих языках, открываются
  кнопкой **«Открыть в редакторе»** новым проектом — с настройками обучения нового проекта и
  собственными настройками примера поверх них (если в проекте есть несохранённые изменения,
  редактор сначала спросит).
- **«?»** стоит у каждого поля, переключателя и заголовка редактора и его окон (121 место в
  шаблонах, среди них заголовок каждого окна; настройки выбранного слоя, связи, выбранный набор
  данных и оптимизатор, правило роста меняются вместе с тем, что показано). Он открывает раздел
  ровно на этой настройке и подсвечивает её; Ctrl+щелчок открывает его в новой вкладке браузера
  (`?doc=раздел#якорь`). У «Что делает этот слой?» появилась ссылка **«Подробнее в документации»**.
- **Пишется в Markdown** (`docs/manual/{en,ru}/…/*.md`: шапка и шесть частей, примеры — блоки
  `mlc-graph` с числами, которые называет их текст) и запекается в
  `frontend/src/app/core/manual/manual.{en,ru}.json` командой `node tools/build-manual.ts`.
- **Проверено**: .json — ровно то, что даёт Markdown; у обоих языков одни и те же разделы, якоря и
  графы примеров; у каждого слоя палитры и каждой его настройки есть своё место, и оба примера слоя
  его используют (на холсте или внутри блока); каждая ссылка ведёт в существующий раздел и якорь;
  каждая сеть-пример собирается офлайн-движком этапа 36.2 — с тем числом параметров и той формой
  выхода, что названы в тексте; каждый «?» редактора и окон — для каждого слоя, связи, набора
  данных, оптимизатора, правила роста и ручки, которые он может показать, — ведёт в раздел и в место
  в нём, на обоих языках; поиск; и сквозь редактор: «?» открывает документацию на своей настройке и
  оставляет Ctrl+щелчок браузеру, пример открывается проектом со своими настройками, «?» в окне прячет
  окно вместе с редактором, клавиши редактора не трогают скрытый холст, документация говорит
  по-русски.

#### Этап 38 — мелочи, найденные при работе над документацией · ГОТОВО (2026-12-23)
Когда писалась документация (этап 37), нашлось 22 места, где конструктор делал не то, что
пришлось бы написать в тексте; просьба 2026-12-23 — исправить их.
- **Все сообщения — на языке интерфейса.** Последние английские тексты сервера (слои диффузии,
  языковых моделей и последовательностей; триплан, которому пришло не три плоскости) и редактора
  (копия проекта, «Downloaded», блок без имени — «Блок ×N»), и тест, который падает, если
  сообщение слоя идёт мимо перевода. По-русски числа пишутся по-русски — 0,5 и 1 234 — в
  сообщениях, в исправлениях («Задать p = 0,5»), на значках Output, в вероятностях «Попробовать»
  и «Внутри модели» и в образцах; заготовки связи — «1 шаг» / «24 шага».
- **Поля обучения держат свои пределы** (эпохи 1–100, скорость обучения 0,000001–10, батч
  1–4 096, строки 16–100 000, картинок нарисовать 1–64 и их шагов 1–1 000, текста написать
  1–2 000): число вне пределов при наборе не принимается, а при выходе из поля значение
  возвращается в пределы; числа из файла проекта — тоже.
- **Настройки слоя проверяются при сборке сети.** Число вне пределов — шаг 0, дополнение −1, вес
  KL меньше 0, β = 1, масштаб латента 0, правило роста вне своих пределов — останавливает сборку
  сообщением, которое называет настройку, и предлагает её значение по умолчанию и ближайшую
  границу; так же — дополнение пулинга больше половины окна и адаптивный пулинг в 0×0. Раньше
  одни из них давали «Internal Server Error», другие собирали сеть, которая падала при запуске.
- **Батчи.** Строки обучения считаются так, как их делит обучение (359 из 512, а не 358). Rprop и
  L-BFGS, которые делают каждый шаг по всем данным, больше не слышат, что батч больше данных;
  их предупреждают, когда он меньше, с двумя исправлениями: один батч из всех строк или Adam.
  L-BFGS с Dropout тоже получает предупреждение (он меряет потерю несколько раз за шаг, а dropout
  каждый раз выключает другие числа). Последний батч из одной строки присоединяется к предыдущему,
  и BatchNorm на нём больше не падает (70 строк при батче 69 — один шаг) — и в редакторе, и в
  экспортированном скрипте.
- **Мелочи.** Двухпоточный блок FLUX принимает txt_len 0; подсказка Colab в онлайн-версии говорит,
  что веса загружаются в полной версии; «Мои слои» спрашивают перед удалением слоя;
  «Попробовать» считает все числа формы Input (6 для [2, 3]); генеративная сеть, экспортированная
  на данных, которых в скрипте нет, говорит об этом в комментарии; requirements.txt требует
  torch 2.5 (Adafactor; RMSNorm нужен 2.4).
- **Проверено**: 216 тестов бэкенда — среди них 55 сломанных графов, оба новых объясняются и
  чинятся первой кнопкой; редактор без сервера отвечает как бэкенд на всех 511 случаях и
  применяет его 80 исправлений так же (эти случаи нашли, что копия исправления в статическом
  редакторе превращала дробные числа Python в объекты и теряла переход на Adam); 147 разделов
  документации на обоих языках и их 269 сетей-примеров; тесты редактора; и в браузере, на
  статическом сайте: поля обучения держат пределы, Rprop с батчем 32 получает предупреждение и
  первая кнопка ставит 700, заготовки — «1 шаг» / «24 шага», «Мои слои» спрашивают перед
  удалением, подсказка Colab называет полную версию, а GRU со скрытым размером 0 останавливается
  с тремя исправлениями.
- **Оставлено отдельными задачами** (они меняют то, как учатся модели): смещение маршрутизатора
  MoE, до которого не доходит градиент, и top_k 1 с перенормировкой; PredictClean перед Output в
  обучаемой сети; AdaLayerNorm на картинке C×H×W; «Переподключить входы» по смыслу портов.

#### Этап 39 — четыре пункта, которые меняют то, как учатся модели · ГОТОВО (2026-12-24)
Четыре места, которые этап 38 оставил отдельными задачами; просьба 2026-12-24 — взяться за них.
- **MoE выравнивает нагрузку экспертов.** До балансирующего смещения sigmoid-маршрутизатора не
  доходил градиент, и ничто другое его не меняло. Теперь оно следует правилу DeepSeek-V3 без
  дополнительной потери: после каждого шага обучения эксперту, которому досталось меньше токенов
  батча, чем в среднем, смещение поднимается на новую настройку «Скорость балансировки» (0,001 по
  умолчанию, 0 — без балансировки), а тому, кому больше, — опускается; один раз за шаг, и у L-BFGS
  тоже. Оптимизатор смещение не трогает, проверка его не сдвигает. Экспортированный скрипт делает
  то же: `balance_experts(model)` после каждого шага, если в сети есть sigmoid-маршрутизатор. Один
  эксперт на токен с перенормировкой (вес тогда всегда один и тот же, и маршрутизатор ничему не
  учится) получает предупреждение — и на холсте, и внутри блока Repeat — с двумя исправлениями:
  выключить перенормировку или отправлять каждый токен двум экспертам.
- **PredictClean перед Output** в сети, которая учится диффузии, больше не обучается: обучение
  подгоняло бы чистую картинку под шум. Причина называет слой, а исправление убирает его и ведёт к
  Output угаданный шум, сохраняя преобразование связи (складывание 784 → 1×28×28).
- **AdaLayerNorm на картинке C×H×W** раньше собиралась и падала при первом запуске. Теперь «Авто»
  вытягивает картинку в вектор, а «Напрямую» останавливает сборку ошибкой с исправлениями: «Авто»,
  «Развернуть в вектор», пулинг или чтение картинки как последовательности.
- **«Переподключить входы» по смыслу портов.** Раньше исправление брало первый порядок, при
  котором сходятся формы. Теперь — порядок, в котором входы больше всего похожи на свои порты: по
  именам узлов (и имени Input) и по слоям, от которых идут связи (Добавление шума даёт зашумлённый
  латент, U-Net — угаданный шум, VAE-кодировщик — чистый латент, Timestep embedding — условие);
  каждая связь сохраняет своё преобразование, а два одинаково хороших порядка предлагаются оба.
  Если формы сходятся, а имена говорят другое, об этом говорит новое предупреждение. Порт
  называется на языке интерфейса («AdaLayerNorm, вход «tokens»»).
- **Проверено**: 218 тестов бэкенда — среди них 59 сломанных графов, все четыре новых объясняются
  и чинятся первой кнопкой, и два новых теста; редактор без сервера отвечает как бэкенд на всех
  519 случаях и применяет его 86 исправлений так же; 147 разделов документации на обоих языках и их
  269 сетей-примеров (обновлены MoE, PredictClean, AdaLayerNorm, Добавление шума, Input, подсказки и
  обучение); тесты редактора; и в браузере, на статическом сайте: предупреждение MoE и его первая
  кнопка, «Скорость балансировки» в «Дополнительно», PredictClean перед Output и его исправление
  (обучение становится доступным, складывание сохраняется), AdaLayerNorm на картинке с «Напрямую»
  и её исправления, переподключение перепутанных входов.
- **Правка 2026-12-24** (найдено при проверке этапа в браузере, исправлено по «да» пользователя): у
  серой кнопки «Обучить в Colab» (в полной версии — «Colab») подсказка была общей, про Colab, а
  почему обучение недоступно, было написано только в секции «Результат». Теперь подсказка говорит
  то же, что у «Обучить»: саму причину (PredictClean прямо перед Output, несколько входов…) или, у
  сети больше предела обучения в 25 миллионов параметров, «Слишком большая для обучения в Colab:
  больше 25 миллионов параметров…» и что делать вместо этого. Об этом говорит и страница справки о
  Colab.
- **Правка 2026-12-27** (скриншот пользователя с сетью, которая не собирается: «что-то не сходится»).
  Последовательность 32×96 шла в Patch embedding; «Авто» сложило её в картинку 1×32×96, это 2×6
  патчей, а Unpatchify после него брал только квадратное число патчей — и не предлагал ни одного
  исправления. Теперь:
  - у Unpatchify есть «Рядов патчей» (0 — квадрат, как раньше): патчи вытянутой картинки собираются
    обратно прямоугольником, в экспортированном скрипте тоже;
  - ошибка говорит, сколько патчей нужно («патчи не складываются в квадрат: их 12, а нужно 9 или
    16»), и предлагает несколько выходов, каждый сначала проверен на копии сети: собрать патчи так,
    как их порезал Patch embedding (2×6), сложить последовательность в другую картинку на связи выше
    (3×32×32) или поставить на связь обучаемую проекцию;
  - связи пишут на холсте, что они делают («→ 1×32×96»), и тогда, когда сеть не собирается;
  - «Авто» на последовательности пробует все картинки, которые складываются из её чисел, как и на
    векторе, а не только первую;
  - такой же тупик убран в других местах: число голов, на которое токен не делится (блок внимания,
    блок перекрёстного внимания, DiT, GQA), картинка, стороны которой энкодер VAE не может уменьшить
    вдвое, нечётная первая ось перед сэмплированием VAE, целая картинка или вектор перед Unpatchify.
    Тест обходит всю палитру с 13 видами данных и падает, если ошибка слоя пришла без кнопки
    (исключения — слои, чьи данные надо готовить отдельно: Conv3d, Timestep embedding и слои
    триплана);
  - кнопка с подходящим числом называет настройку так же, как её поле: «Задать «Головы внимания» = 7
    (28 ÷ 7 = 4 числа на голову)», а не «Задать heads = 7».

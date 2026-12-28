# ML Constructor

**English** · [Русский](README.ru.md)

A visual IDE for building neural networks — *"ComfyUI for neural nets"*. Drag
layer blocks onto a canvas, connect them into an architecture, press **Train**, and
a PyTorch backend assembles the graph into an `nn.Module`, trains it, and streams
the result back to the UI.

> **Status: v1 complete.** The whole pipeline works end-to-end — build a network in
> the visual node editor, press **Train**, and the PyTorch backend trains it and
> returns loss + accuracy, shown on the page. Proven live in the browser (see the
> [demo](#demo)). Next up: more layers, real datasets, GPU — see the [roadmap](#roadmap).

This is a standalone, self-hostable project. The whole pipeline runs locally from
the instructions below — no account, no cloud, no dataset download for the v1 demo.

## Demo

![ML Constructor node editor](docs/editor-stage22.jpg)

*The MLP from the library while it trains (dark theme, detailed nodes): a wave runs down
the graph as a batch passes and back up with the gradients, the Output node shows the
progress ring and the accuracy, the inspector the live curves. Every layer family has its
colour and icon; the shape of the data sits on every wire.*

<details>
<summary>v1, for comparison</summary>

![ML Constructor v1 node editor](docs/v1-editor-demo.jpg)

*The seeded example (Input → Flatten → Linear → ReLU → Linear → Output) after
**Build** (inferred shapes on every node, 50,890 parameters) and **Train**
(accuracy 1.000 on the synthetic demo task, loss → 0, loss curve) — all in the browser.*

</details>

---

## How it works

```
 ┌──────────────┐     graph spec (JSON)      ┌─────────────────────────────┐
 │  Node editor │  ───────────────────────▶  │  FastAPI backend (PyTorch)  │
 │ (Angular 22  │                            │                             │
 │  / Ionic 9)  │  ◀───────────────────────  │  spec → nn.Module → train   │
 └──────────────┘   summary / loss / acc     └─────────────────────────────┘
```

The core is deliberately OOP:

* **One class per layer** (`Input`, `Conv2d`, `Linear`, `ReLU`, `BatchNorm2d`,
  `Flatten`, …), each self-registering into a layer **registry**. Adding a layer
  is dropping a file in `backend/mlconstructor/layers/` — no central list to edit.
* **Shape inference runs before building**, so every connection is validated and
  dimensions are auto-filled (a `Linear` infers its `in_features` from upstream).
  Invalid graphs are rejected with a clear, node-pointed error instead of a deep
  torch crash — the seed of the planned "smart adapters".
* **Mother modules** compose layers: `NeuralNetwork` (the assembled graph) and
  `Block` (a reusable group you can repeat *N×*, à la "N× transformer blocks").
* The **node editor** is a lightweight custom SVG/Angular layer (no heavy graph
  dependency), driven entirely by Angular signals.
* Its **look** is a small design system (`frontend/src/theme/tokens.css`): every colour,
  size and motion is a token, in a light and a dark theme (a switch in the top bar).
  Layers are coloured and iconed by family, and training plays on the canvas — a wave
  runs down the graph as a batch passes and back up with the gradients — without slowing
  training down (measured).

## Repository layout

```
05-ml-constructor/
├─ backend/                     Python: FastAPI + PyTorch
│  ├─ mlconstructor/
│  │  ├─ layers/                one class per layer (self-registering)
│  │  ├─ registry.py           the layer catalogue
│  │  ├─ assembly.py           shape propagation + module build (shared)
│  │  ├─ blocks.py             NeuralNetwork, Block (repeatable)
│  │  ├─ builder.py            graph spec → NeuralNetwork
│  │  ├─ trainer.py            tiny synthetic-data training loop
│  │  ├─ projects.py           project files: format, migrations, server store
│  │  └─ schema.py             the UI⇄backend contract (pydantic)
│  ├─ app.py                   FastAPI entry point
│  ├─ tests/test_end_to_end.py the M1 proof
│  └─ requirements.txt
├─ colab/ml_constructor.ipynb  trains a task file in Google Colab (the Colab button)
├─ docs/manual/{en,ru}/        the manual: one Markdown file per topic (the Manual tab)
└─ frontend/                    Angular 22 + Ionic 9 node editor
   └─ src/app/
      ├─ editor/                the node-editor page (canvas, palette, inspector)
      └─ core/                  api.service.ts, graph.models.ts (contract mirror),
                                project.ts (save / open / autosave)
```

## Quickstart — backend

Requires **Python 3.12**.

```bash
cd backend
python -m venv .venv
#   Windows (PowerShell):  .venv\Scripts\Activate.ps1
#   Linux / macOS:         source .venv/bin/activate

pip install fastapi "uvicorn[standard]" pydantic numpy pypdf   # pypdf: books in PDF (Stage 29)
pip install torch --index-url https://download.pytorch.org/whl/cpu
#   CUDA build instead: --index-url https://download.pytorch.org/whl/cu126
#   (GPU training is optional: pick Device -> GPU in the editor; the default is the CPU)

python tests/test_end_to_end.py           # prove the pipeline (build + train)
python -m uvicorn app:app --port 8050     # run the API
```

## Quickstart — frontend

Requires **Node 18+** (developed on Node 24) and the backend running (above).

```bash
cd frontend
npm install
npm start          # dev server on http://localhost:4200 (calls the backend on :8050, CORS open)

npm test -- --watch=false                                  # the editor's end-to-end tests
npx vitest run src/app/core --globals --environment node  # the unit tests of the editor's core
```

Or a production build served as static files:

```bash
npm run build      # outputs dist/mlconstructor/browser
npx http-server dist/mlconstructor/browser -p 4200
#   (or: python -m http.server 4200 -d dist/mlconstructor/browser)
```

Open **http://localhost:4200** — the editor loads with an example MLP. Press
**Build** to see inferred shapes and parameter counts, then **Train ▶** to train it
and watch the loss curve. On Windows, `run-dev.ps1` in the repo root launches the
backend and the built frontend together.

Editing: drag layers from the palette, connect by dragging from a port to a layer, select
several with Shift (click, or drag a box), copy / paste / duplicate, undo / redo
(Ctrl+Z / Ctrl+Shift+Z), switch a layer off (Ctrl+B), wrap layers in a Repeat block
(Ctrl+G), right-click for a menu — and press **?** for every shortcut. The editor speaks
English or Russian (EN / RU in the top bar).

## The graph spec

A model is a JSON graph of `nodes` + directed `edges` + a `train` block:

```jsonc
{
  "nodes": [
    { "id": "in",   "type": "Input",   "params": { "shape": [1, 28, 28] } },
    { "id": "conv", "type": "Conv2d",  "params": { "out_channels": 8, "kernel_size": 3 } },
    { "id": "act",  "type": "ReLU",    "params": {} },
    { "id": "flat", "type": "Flatten", "params": {} },
    { "id": "fc",   "type": "Linear",  "params": { "out_features": 10 } },
    { "id": "out",  "type": "Output",  "params": {} }
  ],
  "edges": [ ["in","conv"], ["conv","act"], ["act","flat"], ["flat","fc"], ["fc","out"] ],
  "train": { "dataset": "synthetic", "epochs": 1, "lr": 0.01, "batch_size": 64 }
}
```

* `POST /build` → per-layer shapes + parameter counts (or a `422` with the reason).
* `POST /train` → `{ loss_curve, final_loss, final_accuracy, final_val_accuracy, fit, steps, ... }`.
* `train.val_fraction` (default `0.2`) → the share of rows held out for validation: the
  network never trains on them, so `final_val_accuracy` / `val_acc_curve` show how it
  does on new data and `fit` gives a plain-words verdict (`0` = train and measure on
  every row).
* `train.test_fraction` (default `0.1`) → rows kept for a final test; `POST /test`
  (`{spec, run_id}`) measures a run's weights on them and says whether that is a fair
  check. The same `seed` gives the same numbers: it sets the starting weights too.
* Every training run keeps its weights (`run_id` in the result): `GET /runs/{run_id}/weights`
  downloads them (`.pt`), `POST /weights/upload` loads a file back (read with
  `weights_only=True`, tensors only), `train.init_run` trains on from them, and the
  exported `model.py` has `load_weights()`.
* Flagship language models — Qwen3, DeepSeek-V3, Llama 3, Mistral / Mixtral, Gemma 3,
  Phi-4 — are in the library as mini graphs that train here on the `tokens` ("next token")
  dataset, and at their real size (`GET /architectures/{id}_real`), sized on PyTorch's
  "meta" device with the exact parameter count. `/build` reports `trainable: false` above
  25 million parameters; such a model is inspected, never trained.
* Your own GPT: the `text` dataset (`train.text`) teaches a language model your own text,
  one token at a time; with the Output's `per_token` on it learns at every position,
  like a real GPT. A token is a character, or — `train.tokenizer = "bpe"` — a word or a
  piece of one from a BPE vocabulary learned from the text itself (`train.bpe_vocab`
  tokens; the network takes as many as it scores), so a window holds several times more
  text. `POST /generate` (`{spec, run_id, prompt, length, temperature, top_k, top_p}`)
  continues a prompt with the trained weights, drawing among the top k tokens and the
  likeliest that make up p of the chances. `POST /text/extract` (`{name, data}` — a PDF
  or DOCX, base64) gives a document's text: a book's lines and hyphenated words put back
  together.
* Flagships for images, 3D, sound and vision — ViT, CLIP, Stable Diffusion, DiT, FLUX.1,
  TripoSR, Whisper — mini graphs that run here and their real sizes, to the parameter. A
  graph can have several Input nodes (an image, a text, a timestep…); a layer that takes
  several inputs gets them in connection order, and `/build` names each wire's input
  (`edges[].port`) and lists the inputs (`inputs`). `POST /run` runs the network once on
  random inputs; `/build` says whether it can run here (`runnable`) and, when it cannot
  be trained here yet, why (`train_note`).
* Teach it to generate: `train.task` (default `auto`) picks classification, reconstruction
  (an autoencoder; a VAE with the `Reparameterize` layer) or diffusion (a noisy picture, a
  timestep and an optional class in, the noise out) from the graph. `/train/stream` sends
  a `samples` event with pictures after every epoch; `POST /generate/images`
  (`{spec, run_id, count, label, steps, guidance}`) draws with the trained weights.
* Clear errors with fixes: `POST /diagnose` (what the editor calls after every edit)
  reports every problem of a graph at once — and warnings for graphs that build but are
  probably wrong — each with a stable `code`, a title in plain words, why it happens (with
  a small glossary), what to do, where it is (`node_id` / `edge`) and one-click `fixes`:
  short lists of graph edits, each tried on a copy of the graph before it is offered.
  `GET /errors` lists all 107 codes and the glossary; every 422 (and the 404 of weights
  that are gone) carries the same explanation in `error`.
* Live training on the canvas: the stream's first event says how many steps the run takes
  (`total_steps`, `epochs`), and every training result says how long it took on the server
  (`seconds`).
* `GET /layers` → the palette the editor renders; a layer that takes several inputs lists
  them (`inputs`), so the editor can show where a dragged wire may go.
* Try the model: `POST /predict` (`{spec, run_id, input}` — a row in the Input's shape —
  or `{spec, run_id, image}` — a picture as rows of brightness, made MNIST-like for an MNIST
  network) gives every class's probability, the top 3, the guess and its confidence.
* Inside the model: `POST /inspect` (`{spec, run_id, pair?}`) gives a run's confusion matrix
  on the held-out rows, each class's numbers and its surest mistakes (with pictures);
  `POST /activations` (`{spec, run_id, index}` — a held-out row — or `image` / `input`) what
  every convolution sees in it and the first layer's filters. Every training result carries
  each layer's weights and gradients over the epochs (`layers`) and warnings about vanishing
  or exploding gradients (`grad_warnings`); `train.early_stop` stops training once the
  held-out loss stops improving and keeps the best epoch.
* Datasets as tables: `POST /data/table` (`{spec, offset, limit, part?, label?, search?,
  stats?}`) shows any dataset as a table for this network — typed columns with their
  statistics over all the rows, a page of the rows training sees (pictures for MNIST and
  CIFAR-10), the split; `POST /data/preview` gives every row's part of your data. Your data
  is a table saved with the project (`data`, project format 3): the editor reads CSV, TSV
  and JSON, edits, finds, filters, sorts and describes it. `POST /data/copy` (`{spec, rows?}`)
  copies a built-in dataset into a table of your own — the very numbers training sees, wired as
  the dataset was, so the copy trains exactly as the dataset does (`table`, `mapping`, `copied` of
  `total`, a `note` when rows were left out); the built-in dataset is never changed.
* Your table wired to the network: `train.table` with `train.mapping` —
  `{inputs: [{column, scale, encode, fill, log}], target, task, loss}` — says which columns
  feed the Input, in order, how each becomes numbers (min-max / z-score, one-hot / a number
  for a category, empty cells filled with the mean, median, most frequent value or zero — or
  their rows dropped, log(1 + x)) and which column is the target. Everything learned from the
  data (scales, fills) comes from the training rows only. A category target trains classes; a
  number target trains **regression** (MSE or MAE): the accuracy fields then hold R²
  (`metric: "r2"`) and the average error is in the target's units (`final_mae`,
  `final_val_mae`; `/test` gives `mae`). `POST /predict` takes `row` — one value per input
  column, as in the table — and gives a number's `value`. Without a mapping, Stage 9's rule
  holds: the last column is the target, the numbers and categories before it the inputs.
  The editor's Data → Wiring view connects columns by dragging and checks the wiring before
  training — errors, warnings and notes, most with a one-click fix.
* Price candles: the `candles` dataset reads `train.table` as price candles. `train.candles`
  says how — the columns (found by name when not given: Binance's `Open time`, Yahoo's `Date`,
  Finam's `<DATE>` `<TIME>`, MetaTrader, MOEX's `begin`; epoch s / ms / µs, 20240105,
  2024.01.05), `lookback` candles a window, every candle's `features` (return, log price,
  volume, range, body, against SMA / EMA, RSI, volatility over `period` candles), the
  `horizon` and the `target`: the direction (down / flat / up by `threshold` %, else down /
  up) or the return in %, learned by MSE or MAE. Everything is causal: a candle's features
  come from it and the candles before it; a window across a gap in time is left out
  (`skip_gaps`); the split keeps time order and leaves `horizon` windows out before
  validation and the test, so no label reaches across; the features are scaled by the
  training windows alone. `POST /data/preview` gives the candles, the gaps, every window's
  part and label and what is worth knowing (gaps, repeated moments, drifting prices, classes
  leaning one way); `POST /candles/predict` (`{spec, run_id}`) gives what a run says over the
  test period, window by window, next to what happened and the baseline it has to beat —
  always the training part's most frequent direction, or its mean return. The exported
  `model.py` embeds the candles and builds the very same windows. A learning and research
  example: not a trading system and not financial advice — nothing places orders or touches
  a wallet.
* Every optimizer: `train.optimizer` is one of `sgd momentum nesterov adam adamw amsgrad nadam radam
  adamax rmsprop adagrad adadelta adafactor asgd rprop lbfgs` (default `adam`), `train.weight_decay`
  its weight decay (null: the optimizer's own — 0.01 for AdamW, else 0). `GET /optimizers` gives
  each with what it does, its strengths, the tasks it suits, what to watch out for and a learning
  rate it usually starts well with, in the request's language. L-BFGS re-evaluates the batch
  through a closure and cannot train a generative network (`optimizer_full_loss`). `/layers` gives
  every layer a hint: `pros` (its strengths) and `use` (when to take it).
* Your own activations: the `Formula` layer applies f(x) to every number — `params.formula`
  (the formula as text) with `params.coeffs` (`[{name, value, trainable, min, max}]`). The
  formula is read by an allow-list parser of its own and never run as code: numbers, `x`, the
  coefficients, `pi`, `e`, `+ - * / ^`, comparisons, `exp log sqrt abs sin cos tan tanh sinh
  cosh atan asinh sigmoid relu softplus erf sign step min max pow clamp where`; anything else
  is an error at its place. A learned coefficient trains with the weights, a range keeps it
  inside. `POST /formula/check` (`{formula, coeffs, lo, hi, points}`) reads a formula and gives
  f and f' (autograd) over x and what is worth knowing — not a number somewhere, a dead
  function, explosive growth, no x; `/layers` gives the built-in activations as formulas
  (`formula`: ReLU, LeakyReLU, GELU, SiLU, Sigmoid, Tanh) — what "create a layer from…"
  starts with. The export writes a class per formula. Your layers ("My layers") are kept with
  the project (`layers`) and in the browser; the editor draws f and f' as you type, from a
  reader of its own that the backend's cases keep in step.
* Your own gradients and layers with weights: `params.grad` is a slope of its own, s(x) of x and the
  coefficients, that training uses in place of f'(x) (a surrogate gradient: the forward pass gives
  f(x), the gradient flowing back is s(x)). `params.weights` (`[{name, shape, init, trainable}]`,
  each size a number, `"in"` or `"out"`, with `params.out` the output size) are tensors the layer
  learns, used with `@` (`W @ x`) and `mean sum var norm` over the features; the output's size is
  inferred and the sizes checked (`formula_shape`). `/formula/check` takes `grad`, `weights`,
  `in_dim` and `out` (and gives `auto_dy`, `elementwise`, `out_dim`). A chain of layers saved as a
  layer of yours is a block (`kind: "block"`, `layers`) that goes in as one Repeat node with its
  `name`; My layers go to a file (`format: "mlc-my-layers"`, `version: 1`) and back.
* Growing networks: `GET /growing` lists the four algorithms — GNG, SOINN, ESOINN and a genetic
  algorithm — with every growth rule (`params`: its symbol, range and starting value, what it does
  and the counted rule it moves), the limits and stop rules (`limits`), the 2D shapes and the
  presets. `POST /grow` grows one on a shape (`source: "shape"`) or on the rows the project trains
  on (`source: "project"` with `project`, its graph: the training part grows it, the validation part
  scores the nodes' majority labels; wide rows are standardized and drawn in their main plane), and
  gives its snapshots to replay (`history`), the numbers over the steps (`curve`, `generations`),
  what every rule did (`rules`), every limit reached — when first and how often (`limits`) —, why it
  stopped and the network itself. `POST /grow/stream` sends the snapshots live; `POST /grow/export`
  gives a standalone script that needs only NumPy: the growing code itself
  (`backend/mlconstructor/growing_core.py`) copied whole, so it grows the same network from the same
  data and seed. A project keeps its grown network (`growing`). On your table `POST /grow` takes the
  columns to grow on and the one that labels the nodes (`columns: {inputs, target}` — a category labels
  them by its classes, a number by four ranges at its quartiles, `null` by none); on another dataset,
  the features to grow on (`features`, numbers from 0).
* Growing networks in the graph: `GrowingNet` is a layer of its own — its input a vector, its nodes
  grown during training (GNG, SOINN or ESOINN, `max_nodes`, the growth rules in `rules`) and kept in
  the model's buffers, so the run's weights and the export carry them. Its output is chosen
  (`output`: `soft`, `onehot`, `rbf`, `distances` with `k`, `prototype`, `cluster`, `winner` — the
  first four pass the gradient back, the live check tells when none does), and so is the training
  order (`schedule`: `joint`, `grow_first` with `grow_epochs`, `alternate`). The run's result tells
  what grew (`growing`: nodes, edges, clusters, rows, what every rule did, the limits reached); the
  export writes the growing code into the script. In the library: «Encoder + growing network».
* Hybrids: evolution tunes how the project's network is trained — the learning rate, the batch
  size, the optimizer, weight decay and each Dropout's share; the network itself stays as it is.
  `POST /evolve/plan` tells what can be tuned (`knobs`: the project's value and the range of each),
  how the rows are split, how many copies the budget trains and the key of the rows (`data`);
  `POST /evolve/stream` runs the search live — a genetic algorithm (`population` × `generations`,
  `elite`, `tournament`, `crossover`, `mutation`) and, as its control, a random search of the same
  size; every copy trains with the project's seed and is scored on the validation part, never on
  the test part, with its lineage; the same `seed` gives the same journal. `POST /evolve/final` is
  the one look at the test part: the project's settings, the evolution's best and the random
  search's best trained anew with the project's full budget on three new seeds — the mean and the
  spread on the test rows, and a verdict for each pair, better or worse only by more than the
  spread. A project keeps its last search and its final check (`hybrids`).
* Every answer comes in the language the request asks for: `Accept-Language: ru` gives
  Russian (layer descriptions, errors and fixes, the library, datasets, training notes),
  anything else English; codes (`code`, `type`, `id`) stay the same in both. The Russian
  texts live in `backend/mlconstructor/locale/ru/`, the editor's words in
  `frontend/src/app/core/i18n/` — a new text ships in both languages (the tests insist).
* `edge_settings` (optional) → how a connection reshapes its data; without it every
  connection adapts by itself (flatten, fold into an image, read an image as a
  sequence, …). `POST /connections/options` lists the choices for one connection.

> **v1 scope:** a single linear chain (one `Input` → one `Output`). Branch/merge
> nodes (Add, Concat, residuals) and real datasets are planned — see below.

## Projects (`.mlc.json`)

Your work is kept: the editor autosaves a draft in the browser and brings it back after
a reload. **Save** (Ctrl+S) keeps a project in the browser, **Download** writes a
`.mlc.json` file that opens on any ML Constructor (pick it, or drop it onto the
canvas), and a self-hosted instance can keep projects on the server too. A project
file holds the graph with node positions, the training setup (pasted rows included)
and a format version — older files, and a bare graph spec like the one above, are
upgraded when opened. A switched-off layer keeps `"disabled": true` in the file (the
backend builds the graph without it); a file with every layer on is written as before.
The editor's windows keep their settings in the project as they change (`editor.settings`:
the growing network's window, text generation, Hybrids), written only when there are some.

* `POST /projects/normalize` → any supported file version → the current format + warnings.
* `GET /projects`, `POST /projects`, `GET | PUT | DELETE /projects/{name}` → the optional
  server store (`MLC_SERVER_PROJECTS=0` switches it off, `MLC_PROJECTS_DIR` moves it).

## Train in Google Colab

No GPU at hand, or an editor on a server that should not train anyone's networks? The
**Colab** button beside **Train** saves a *task file* (`<project>.colab.json`: the graph and
its training setup, exactly as Train sends them) and opens
[`colab/ml_constructor.ipynb`](colab/ml_constructor.ipynb) in Google Colab. There, in your
own Colab: **Runtime → Run all** (Colab warns that the notebook is not authored by Google —
**Run anyway**), and pick the task file when **Choose files** appears. The notebook clones
this repository and trains the network with the same backend code — on a free T4 GPU when
Colab gives one; it prints the epochs, draws the curves, runs the final test on the held-out
rows and downloads the weights (`.weights.pt`), which load back into the editor with
**Load weights**. The PyTorch code (`.py`) is beside them in Colab's Files panel.

A task file does not carry a run kept by your own backend (`init_run`) or its checkpoint: in
Colab the network learns from scratch. Colab's own limits apply.

## The manual

The **Manual** tab beside **Editor** documents the whole constructor: 147 topics, in English and in
Russian — every layer, connection, training setting, optimizer, dataset, result, growing network and
window. Each says what it is, why it is needed, how to use it, its limits and how it works, and ends
with a simple and an advanced example that **Open in editor** opens as a project. The **?** next to
a field opens the manual at that very setting (Ctrl+click: in a new tab; a link like
`?doc=layer/Linear#out_features` opens the editor there).

The topics are Markdown files in [`docs/manual/`](docs/manual) (`en/` and `ru/`, the same files in
both), baked for the editor by:

```bash
cd frontend
node tools/build-manual.ts   # Node 23+: docs/manual → src/app/core/manual/manual.{en,ru}.json
```

The manual's tests (`src/app/core/manual/*.spec.ts`) fail until the .json is rebuilt. They check
that both languages agree, that every layer and every one of its settings has its place, that every
link and every **?** leads somewhere, and that every example network builds, with the numbers its
text gives.

## Roadmap

**v1 — end-to-end thin slice** *(complete)*

* **M1 — backend core** ✓: layer classes + registry, graph→`nn.Module` builder,
  FastAPI (`/health`, `/layers`, `/build`, `/train`), proven by the test.
* **M2 — node editor** ✓: Angular/Ionic canvas, palette from `/layers`, add nodes,
  connect, edit params, Build/Train.
* **M3 — wired up** ✓: build a net in the browser → train → see the result.

**Beyond v1**

* Full layer families (CNN, RNN/LSTM, Transformer/attention, norm variants) with
  automatic shape/type adaptation on connections ("smart adapters").
* A library of ready public architectures (ResNet, GPT-style LLMs, …), deeply editable.
* Fine-grained control: custom blocks with repeat counts, per-layer settings.
* Real datasets and GPU training; migrate the editor to a richer engine
  (e.g. `@comfyorg/litegraph`) as it grows.

## License

A non-commercial source-available license — **PolyForm Noncommercial 1.0.0**
(see [LICENSE](LICENSE)). A non-commercial restriction makes this *source-available*,
not OSI-"open source".

**Commercial use?** A commercial license for one organization is available:
[https://3d-room.exz.info/p/ml-constructor-commercial-license](https://3d-room.exz.info/p/ml-constructor-commercial-license?utm_source=github&utm_medium=readme&utm_campaign=ml-constructor)

## Links

Part of a small network of experiments. Project channels (YouTube / Telegram) and
the GitHub repository will be linked here once published. Russian version:
[README.ru.md](README.ru.md).

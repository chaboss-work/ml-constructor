/**
 * TypeScript mirror of the backend contract (mlconstructor/schema.py).
 * Keep these in sync with the FastAPI models.
 */

/** Stage 31 — "formula": f(x) as text; "coeffs": its coefficients (FormulaCoeff[]); Stage 32 — "weights": its weights
 * (FormulaWeight[]). */
export type ParamType = 'int' | 'float' | 'bool' | 'str' | 'intlist' | 'formula' | 'coeffs' | 'weights' | 'growrules';

export interface ParamDef {
  name: string;
  type: ParamType;
  default: unknown;
  label?: string | null;
  min?: number | null;
  max?: number | null;
  help?: string | null;
  /** Stage 14 — a fixed set of allowed values (rendered as a selector). */
  choices?: string[] | null;
  /** Stage 34 — what each of the choices is called (the backend's words; none: the values themselves) */
  choice_labels?: string[] | null;
}

export interface LayerInfo {
  type: string;
  category: string;
  label: string;
  doc: string;
  params: ParamDef[];
  /** Stage 23 — the names of a several-input layer's inputs (empty: one input; a merge takes any number). */
  inputs?: string[];
  /** Stage 31 — an activation as a formula: what "create a layer from…" starts with */
  formula?: FormulaSpec | null;
  /** Stage 31 (addition) — the hint on hover: what the layer is good at, and when to take it */
  pros?: string;
  use?: string;
}

/** Stage 31 (addition) — the optimizers' families: SGD and momentum, the Adam family, adaptive steps, and the
 * methods that learn from all the rows at once (Rprop, L-BFGS). */
export type OptimizerFamily = 'sgd' | 'adam' | 'adaptive' | 'full';

/** Stage 31 (addition) — an optimizer for the training settings (mirrors schema.OptimizerInfo): the torch class, a
 * learning rate it usually starts well with, its default weight decay, and what it does, its strengths, the tasks
 * it suits and what to watch out for, in the page's language. */
export interface OptimizerInfo {
  id: string;
  name: string;
  torch: string;
  family: OptimizerFamily;
  lr: number;
  decay: number;
  takes_decay: boolean;
  summary: string;
  pros: string;
  best_for: string;
  watch: string;
}

/** Stage 31 — a coefficient of your formula: its value (a learned one starts there), learned with the network or
 * fixed, and the range it is kept in (null: no bound). */
export interface FormulaCoeff {
  name: string;
  value: number;
  trainable: boolean;
  min: number | null;
  max: number | null;
}

/** Stage 31 — f(x) and its coefficients. */
export interface FormulaSpec {
  formula: string;
  coeffs: FormulaCoeff[];
}

/** Stage 31 — a layer of yours ("My layers"): a formula with its coefficients, under a name, with a description and a
 * family, and the activation it started from (null: from scratch). Kept with the project and in this browser. */
export interface CustomLayer {
  key: string;
  name: string;
  description: string;
  family: string;
  parent: string | null;
  formula: string;
  coeffs: FormulaCoeff[];
  /** Stage 32 — a slope of its own (empty: the true one), weights and the output size they call out */
  grad?: string;
  weights?: FormulaWeight[];
  out?: number;
  /** Stage 32 — a block: a chain of layers saved from the graph, put in as one Repeat node */
  kind?: 'formula' | 'block';
  layers?: { type: string; params: Record<string, unknown> }[];
}

/** Stage 32 — a weight of your formula (mirrors schema.FormulaWeight): a vector [n] or a matrix [n, m] — each size a
 * number, 'in' (the input's features) or 'out' (the layer's output size) —, how it starts, learned or fixed. */
export interface FormulaWeight {
  name: string;
  shape: (number | 'in' | 'out')[];
  init: 'normal' | 'zeros' | 'ones';
  trainable: boolean;
}

/** A node as held by the editor (adds canvas position). */
export interface EditorNode {
  id: string;
  type: string;
  x: number;
  y: number;
  params: Record<string, unknown>;
  /** Stage 23 — switched off (bypassed): the backend never sees it, its input passes straight through. */
  disabled?: boolean;
}

export interface EditorEdge {
  source: string;
  target: string;
  /** Stage 14 — how this connection reshapes its data: "auto" (default), "none" or a transform. */
  transform?: string;
  params?: Record<string, unknown>;
}

/** Stage 14 — a connection's transform, as sent to the backend (edges without one use "auto"). */
export interface EdgeSetting {
  source: string;
  target: string;
  transform: string;
  params: Record<string, unknown>;
}

/** Stage 14 — what one connection does in the built model. */
export interface EdgeSummary {
  source: string;
  target: string;
  /** the transform in use ("none" = passed through unchanged) */
  transform: string;
  /** true when "auto" picked it */
  auto: boolean;
  /** short text for the wire ("" = nothing to show) */
  label: string;
  params: Record<string, unknown>;
  in_shape: number[];
  out_shape: number[];
  num_params: number;
  /** Stage 19 — the input of a several-input layer this connection feeds (e.g. "timestep"). */
  port?: string | null;
}

/** Stage 19 — one Input node of the model (a model can take several). */
export interface InputSummary {
  id: string;
  name: string;
  shape: number[];
}

/** Stage 19 — one input of a forward pass on random data. */
export interface RunInputInfo {
  id: string;
  name: string;
  shape: number[];
  /** "tokens" (random token ids), "timestep" (random diffusion steps) or "noise" (random numbers) */
  kind: string;
}

/** Stage 19 — one forward pass on random inputs (POST /run). */
export interface RunResult {
  ok: boolean;
  inputs: RunInputInfo[];
  output_shape: number[];
  mean: number;
  std: number;
  min: number;
  max: number;
  sample: number[];
  finite: boolean;
  ms: number;
  total_params: number;
}

/** Stage 14 — one choice in a connection's transform selector. */
export interface ConnectionOption {
  transform: string;
  label: string;
  description: string;
  learnable: boolean;
  params: ParamDef[];
  /** suggested parameter sets, best first */
  presets: Record<string, unknown>[];
  /** whether the target accepts the result (with the first preset) */
  fits: boolean;
  out_shape: number[] | null;
  note: string | null;
}

/** Stage 14 — everything the connection inspector shows for one edge. */
export interface ConnectionOptions {
  source: string;
  target: string;
  in_shape: number[] | null;
  current: string;
  current_params: Record<string, unknown>;
  auto_transform: string | null;
  auto_params: Record<string, unknown>;
  auto_out_shape: number[] | null;
  problem: string | null;
  options: ConnectionOption[];
}

/** Stage 14 — the structured part of a 422 response: where the problem is and what to do. */
export interface GraphErrorInfo {
  message: string;
  node_id: string | null;
  edge: string[] | null;
  hint: string | null;
  /** Stage 21 — the error explained (absent from older backends): its catalogue code, words and fixes. */
  code?: string;
  severity?: 'error' | 'warning';
  category?: string;
  title?: string;
  why?: string;
  todo?: string;
  terms?: Record<string, string>;
  inner?: number | null;
  param?: string | null;
  fixes?: FixInfo[];
}

/** Stage 21 — one small graph edit of a fix (see backend mlconstructor/fixes.py for every op). */
export interface FixOp {
  op: string;
  [key: string]: unknown;
}

/** Stage 21 — a one-click fix: what the button says, and the edits it makes. */
export interface FixInfo {
  label: string;
  ops: FixOp[];
}

/** Stage 21 — one error or warning, explained, with fixes checked on a copy of the graph. */
export interface Problem {
  code: string;
  severity: 'error' | 'warning';
  category: string;
  title: string;
  message: string;
  why: string;
  todo: string;
  terms: Record<string, string>;
  node_id: string | null;
  edge: string[] | null;
  inner: number | null;
  param: string | null;
  fixes: FixInfo[];
}

/** Stage 21 — POST /diagnose: every problem at once, warnings, the build when there is one. */
export interface Diagnosis {
  ok: boolean;
  problems: Problem[];
  warnings: Problem[];
  build: BuildResult | null;
  train_issue: Problem | null;
  /** every node's output shape the graph could work out (upstream of a problem too) */
  shapes: Record<string, number[]>;
  /** 27.12 — what each connection does, as far as the graph could be worked out, when there is no build to tell it
   * (none from an older backend) */
  edges?: EdgeSummary[];
}

export interface TrainCfg {
  dataset: string;
  epochs: number;
  lr: number;
  batch_size: number;
  samples: number;
  seed: number;
  /** Stage 9 — rows for the "custom" dataset: each is [f1, …, fk, label]. */
  custom_rows?: number[][];
  /** Stage 11 — save best weights during training / resume from the last checkpoint. */
  checkpoint?: boolean;
  resume?: boolean;
  /** Stage 12 — where to train; the backend defaults to "cpu" (GPU is opt-in). */
  device?: 'cpu' | 'cuda' | 'auto';
  /** Stage 15 — share of rows held out for validation (0 = off; the backend defaults to 0.2). */
  val_fraction?: number;
  /** Stage 16 — share of rows kept for the final test (0 = none; the backend defaults to 0.1). */
  test_fraction?: number;
  /** Stage 16 — start from the weights of an earlier run (a finished training or loaded file). */
  init_run?: string | null;
  /** Stage 18 — the text for the "text" dataset (Your text). */
  text?: string | null;
  /** Stage 29 — how Your text becomes tokens: a character each, or BPE — words and pieces of words learned
   * from the text; and how many tokens the BPE learns (the network takes as many as it scores). */
  tokenizer?: 'char' | 'bpe';
  bpe_vocab?: number;
  /** Stage 26 — early stopping: stop when the held-out loss has not improved for this many epochs (0 = off). */
  early_stop?: number;
  /** Stage 31 (addition) — the optimizer (see GET /optimizers; the backend's default is "adam") and its weight
   * decay (null: the optimizer's own — 0.01 for AdamW, else 0). */
  optimizer?: string;
  weight_decay?: number | null;
  /** Stage 28 — your data as a table, and which of its columns feed the Input and which is the target. */
  table?: DataTable | null;
  mapping?: ColumnMapping | null;
  /** Stage 30 — the "candles" dataset reads `table` as price candles, this way. */
  candles?: CandleSettings | null;
}

/** Stage 30 — a candle's features (mirrors schema.CandleFeature): its log return, log price, log(1 + volume),
 * (high − low) / close, (close − open) / open, the close against its SMA / EMA, RSI, the returns' spread. */
export type CandleFeature = 'ret' | 'logp' | 'vol' | 'range' | 'body' | 'sma' | 'ema' | 'rsi' | 'volat';

/** Stage 30 — your table read as price candles (mirrors schema.CandleSettings): the columns (null: found by
 * name), the features, how many candles a window looks back and what it learns about the candle `horizon`
 * steps ahead — its direction (down / flat / up by `threshold` %, else down / up) or its return in %. */
export interface CandleSettings {
  time?: string | null;
  clock?: string | null;
  open?: string | null;
  high?: string | null;
  low?: string | null;
  close?: string | null;
  volume?: string | null;
  lookback: number;
  features: CandleFeature[];
  period: number;
  horizon: number;
  target: 'direction' | 'return';
  threshold: number;
  skip_gaps: boolean;
  loss: 'mse' | 'mae';
}

/** Stage 30 — what the "candles" dataset makes of your table (mirrors schema.CandleInfo). Per candle, in time
 * order: its table row, its label (null: the future is not known), its part as a window's end (0 training,
 * 1 validation, 2 test, 3 left out between the parts, -1 no window ends there), and the candle itself. */
export interface CandleInfo {
  columns: Record<string, string | null>;
  candles: number;
  bad: number;
  dupes: number;
  unsorted: boolean;
  step_ms: number;
  gaps: number;
  longest_gap: number;
  gap_list: number[][];
  order: number[];
  targets: (number | null)[];
  window_parts: number[];
  windows: number;
  used: number;
  gap_windows: number;
  purged: number;
  features: string[];
  classes: string[] | null;
  class_counts: number[][];
  part_times: (number[] | null)[];
  warnings: string[];
  t: number[];
  o: number[];
  h: number[];
  l: number[];
  c: number[];
}

/** Stage 30 — what a run says about the held-out period, window by window, next to what happened (POST
 * /candles/predict): a direction — its share right and the baseline's (always the training part's most
 * frequent class); a return — R², the sign right, the average error in %. */
export interface CandlePredictions {
  ok: boolean;
  run_id: string;
  part: 'test' | 'validation';
  ends: number[];
  actual: number[];
  predicted: number[];
  confidence?: number[] | null;
  classes?: string[] | null;
  accuracy?: number | null;
  baseline?: number | null;
  baseline_class?: string | null;
  r2?: number | null;
  mae?: number | null;
  sign_right?: number | null;
  note?: string | null;
  warnings: string[];
  /** against the baseline: beats it, within chance of it, or no better */
  verdict?: 'beats' | 'chance' | 'worse' | null;
}

/** Stage 28 — a column feeding the network's Input, and how it becomes numbers (mirrors schema.MappedColumn):
 * scaled (min-max, z-score — from the training rows), a category one-hot or as its number, empty cells filled
 * (the training rows' mean / median / most frequent value, zero) or their rows dropped, log(1 + x) first. */
export interface MappedColumn {
  column: string;
  scale?: 'none' | 'minmax' | 'zscore';
  encode?: 'auto' | 'onehot' | 'label';
  fill?: 'none' | 'mean' | 'median' | 'mode' | 'zero' | 'drop';
  log?: boolean;
}

/** Stage 28 — which columns of your table feed the network's Input (in this order) and which one it learns to
 * give (the target): a category gives classes, a number a value to predict (regression). */
export interface ColumnMapping {
  inputs: MappedColumn[];
  target: string | null;
  task?: 'auto' | 'classification' | 'regression';
  loss?: 'mse' | 'mae';
}

/** Stage 18 — your GPT writes: a prompt and its continuation. */
export interface GenerateResult {
  ok: boolean;
  run_id: string;
  prompt: string;
  text: string;
  unknown: number;
  vocab_size: number;
  context: number;
}

/** Stage 29 — the text a PDF or DOCX holds (POST /text/extract). */
export interface TextExtractResult {
  ok: boolean;
  format: 'pdf' | 'docx';
  text: string;
  /** the text's length in characters, before any cut */
  chars: number;
  pages: number | null;
  /** longer than Your text takes: its first 1,000,000 characters */
  truncated: boolean;
}

/** Stage 11 — one streamed progress event from POST /train/stream. */
export interface TrainEvent {
  type: 'start' | 'step' | 'epoch' | 'done' | 'error' | 'samples' | 'stopped';
  /** Stage 26 — why training stopped before its last epoch ("early" stopping, or "diverged"). */
  reason?: 'early' | 'diverged';
  best_epoch?: number | null;
  /** Stage 20 — the gallery after an epoch (generative training). */
  images?: GalleryImage[];
  recon?: number | null;
  kl?: number | null;
  task?: string;
  step?: number;
  loss?: number;
  epoch?: number;
  acc?: number;
  /** Stage 15 — loss and accuracy on the held-out rows after an epoch (null when none). */
  val_acc?: number | null;
  val_loss?: number | null;
  device?: string;
  resumed?: boolean;
  total_params?: number;
  /** Stage 22 — the start event says how many steps the run takes (the canvas's progress ring). */
  total_steps?: number;
  epochs?: number;
  samples?: number;
  /** Stage 15 — how the rows split: trained on vs held out. */
  train_samples?: number;
  val_samples?: number;
  /** Stage 16 — rows kept for the final test. */
  test_samples?: number;
  num_classes?: number;
  result?: TrainResult;
  detail?: string;
  /** Stage 21 — a training-time error, explained (with fixes). */
  error?: GraphErrorInfo;
}

/** The payload sent to /build and /train. */
export interface GraphSpec {
  nodes: { id: string; type: string; params: Record<string, unknown> }[];
  edges: string[][];
  train: Partial<TrainCfg>;
  /** Stage 14 — per-connection transforms; edges not listed use "auto". */
  edge_settings?: EdgeSetting[];
}

export interface LayerSummary {
  id: string;
  type: string;
  in_shape: number[] | null;
  out_shape: number[] | null;
  num_params: number;
}

export interface BuildResult {
  ok: boolean;
  order: string[];
  layers: LayerSummary[];
  total_params: number;
  /** Stage 14 — every connection with its transform. Optional: older backends omit it. */
  edges?: EdgeSummary[];
  /** Stage 17 — small enough to train here (a real-scale flagship is built to inspect only). */
  trainable?: boolean;
  max_train_params?: number | null;
  /** Stage 19 — every Input node, in the order the model takes them. */
  inputs?: InputSummary[];
  /** Stage 19 — small enough to build here and run once on random inputs. */
  runnable?: boolean;
  /** Stage 19 — why it cannot be trained here yet (several inputs, a picture as output…). */
  train_note?: string | null;
  /** Stage 20 — what training will teach it (null: nothing yet). */
  task?: string | null;
}

export interface TrainResult {
  ok: boolean;
  loss_curve: number[];
  /** Accuracy on the training rows after each epoch (Stage 8). Optional: older backends omit it. */
  acc_curve?: number[];
  /** Loss and accuracy on the training rows at the end (Stage 26: the loss is null for a run that broke down). */
  final_loss: number | null;
  final_accuracy: number;
  steps: number;
  device: string;
  total_params: number;
  /** Stage 22 — how long training took on the server, in seconds. Optional: older backends omit it. */
  seconds?: number | null;
  /** Stage 11 — saved checkpoint key (or null), best accuracy (held-out when there is a
   * validation part), resumed flag. */
  checkpoint?: string | null;
  best_accuracy?: number | null;
  resumed?: boolean;
  /** Stage 15 — the held-out validation part (rows the network never trained on). */
  val_acc_curve?: number[];
  val_loss_curve?: number[];
  final_val_accuracy?: number | null;
  final_val_loss?: number | null;
  train_samples?: number | null;
  val_samples?: number;
  /** "generalises" | "overfits" | "underfits" | "unknown", and why in plain words. */
  fit?: string | null;
  fit_note?: string | null;
  warnings?: string[];
  /** Stage 16 — rows kept for the final test, and the id the trained weights are kept under. */
  test_samples?: number;
  run_id?: string | null;
  /** Stage 20 — what was learned; for reconstruction / diffusion the loss tells the story. */
  task?: string;
  loss_name?: string | null;
  final_recon?: number | null;
  final_kl?: number | null;
  gallery?: GalleryImage[];
  draw_classes?: number;
  draw_free?: boolean;
  /** Stage 26 — early stopping: its patience (0 = off), the epoch whose weights were kept, the epoch it stopped after. */
  early_stop?: number;
  best_epoch?: number | null;
  stopped_epoch?: number | null;
  /** the step training broke down at (it stopped there, keeping the weights of the step before) */
  diverged_step?: number | null;
  /** Stage 26 — every layer's weights and gradients over training, and what the gradients say. */
  layers?: LayerTrace[];
  layers_total?: number;
  grad_warnings?: GradWarning[];
  /** Stage 28 — what the accuracy fields hold: "accuracy", or "r2" for a number to predict (then the average
   * error is in `final_mae` / `final_val_mae`, in the target's units); your table's target and classes. */
  metric?: 'accuracy' | 'r2';
  final_mae?: number | null;
  final_val_mae?: number | null;
  target?: string | null;
  classes?: string[] | null;
  /** Stage 34 — every growing network of the graph after training */
  growing?: GrowNodeSummary[];
}

/** Stage 26 — a histogram: counts in equal bins from lo to hi (gradients: log10 of their size; zeros apart). */
export interface Hist {
  lo: number;
  hi: number;
  counts: number[];
  zeros?: number;
}

/** Stage 26 — one layer over training: a snapshot before it (epoch 0) and after every epoch. */
export interface LayerTrace {
  id: string;
  type: string;
  params: number;
  epochs: number[];
  weights: Hist[];
  grads: (Hist | null)[];
  /** a gradient value's typical size (root mean square), averaged over the steps since the last snapshot */
  grad_rms: (number | null)[];
  weight_rms: number[];
  broken: boolean[];
}

/** Stage 26 — gradients that vanish on the way back to the input, or explode. */
export interface GradWarning {
  kind: 'vanishing' | 'exploding';
  ids: string[];
  epoch: number;
  value?: number | null;
  text: string;
}

/** Stage 20 — one picture of the gallery: pixels as base64 bytes (channels last). */
export interface GalleryImage {
  label: string;
  w: number;
  h: number;
  c: number;
  data: string;
}

/** Stage 20 — pictures drawn with a run's weights (POST /generate/images). */
export interface DrawResult {
  ok: boolean;
  run_id: string;
  task: string;
  images: GalleryImage[];
  ms: number;
  note?: string | null;
}

/** Stage 25 — try a trained run on one input: a row / a picture's values (`input`), or a picture to make
 * like the training ones first (`image`: brightness 0…255 as rows, or three colour planes). */
export interface PredictRequest {
  spec: GraphSpec;
  run_id: string;
  input?: unknown[];
  image?: unknown[];
  /** Stage 28 — your table: one value per input column, as in the table */
  row?: (number | string | null)[];
  invert?: 'auto' | 'yes' | 'no';
}

export interface PredictClass {
  index: number;
  label: string;
  prob: number;
}

/** Stage 25 — every class's probability, the three most likely, the guess and how sure it is. */
export interface PredictResult {
  ok: boolean;
  run_id: string;
  probs: number[];
  labels: string[];
  top: PredictClass[];
  prediction: number;
  confidence: number;
  /** the input as the network saw it (a drawing made MNIST-like, a photo resized) */
  input_used?: unknown[] | null;
  note?: string | null;
  /** Stage 28 — a number to predict: the network's value, in the target's units */
  task?: string;
  value?: number | null;
  target?: string | null;
}

/** Stage 26 — what a run gets right and wrong on the held-out rows (`pair`: [right, answer] — one cell's mistakes). */
export interface InspectRequest {
  spec: GraphSpec;
  run_id: string;
  pair?: number[] | null;
  limit?: number;
}

export interface ClassStat {
  index: number;
  label: string;
  count: number;
  correct: number;
  accuracy: number | null;
  precision: number | null;
  confused_with: number | null;
  confused_count: number;
}

export interface Mistake {
  /** its place among the measured rows (Activations takes it) */
  index: number;
  true: number;
  answer: number;
  prob: number;
  true_prob: number;
  image?: GalleryImage | null;
}

/** Stage 26 — the confusion matrix (rows: the right class; columns: the answer), each class, the surest mistakes. */
export interface InspectResult {
  ok: boolean;
  run_id: string;
  part: 'validation' | 'training';
  samples: number;
  accuracy: number;
  labels: string[];
  confusion: number[][];
  classes: ClassStat[];
  mistakes: Mistake[];
  mistakes_total: number;
  pair?: number[] | null;
  same_split?: boolean | null;
  note?: string | null;
  warnings?: string[];
}

/** Stage 26 — what the convolutions see in one example: a held-out row (`index`) or an input of your own. */
export interface ActivationsRequest {
  spec: GraphSpec;
  run_id: string;
  index?: number | null;
  input?: unknown[];
  image?: unknown[];
  invert?: 'auto' | 'yes' | 'no';
  channels?: number;
}

export interface FeatureMaps {
  id: string;
  type: string;
  shape: number[];
  channels: number[];
  maps: GalleryImage[];
  total: number;
}

export interface FilterSet {
  id: string;
  shape: number[];
  images: GalleryImage[];
  total: number;
}

export interface ActivationsResult {
  ok: boolean;
  run_id: string;
  index?: number | null;
  true?: number | null;
  label?: string | null;
  prediction: number;
  answer: string;
  confidence: number;
  input?: GalleryImage | null;
  layers: FeatureMaps[];
  filters?: FilterSet | null;
  note?: string | null;
  samples: number;
}

/** Stage 16 — the final test: a run's weights on the rows used for nothing else. */
export interface TestResult {
  ok: boolean;
  run_id: string;
  accuracy: number;
  loss: number;
  samples: number;
  val_accuracy?: number | null;
  train_accuracy?: number | null;
  val_samples?: number;
  train_samples?: number;
  /** true: trained on this very split; false: on other data / another split; null: unknown. */
  same_split?: boolean | null;
  note?: string | null;
  /** Stage 24 — the test agrees with validation (the note says it in words) */
  confirmed?: boolean;
  warnings?: string[];
  /** Stage 20 — a generative network is tested by its error, not accuracy. */
  task?: string;
  val_loss?: number | null;
  train_loss?: number | null;
  /** Stage 28 — a number to predict: the accuracy fields hold R², the average errors are here */
  metric?: 'accuracy' | 'r2';
  mae?: number | null;
  val_mae?: number | null;
  train_mae?: number | null;
}

/** Stage 16 — a weights file loaded into the graph (kept on the server as a run). */
export interface WeightsInfo {
  ok: boolean;
  run_id: string;
  tensors: number;
  params: number;
  matched: 'names' | 'order' | string;
  data_known?: boolean;
  same_split?: boolean | null;
  metrics?: Record<string, unknown>;
  note?: string | null;
}

/** Smart adapters (Stage 5): a node to insert so a connection's shapes line up. */
export interface AdapterProposal {
  source_id: string;
  target_id: string;
  adapter_type: string;
  params: Record<string, unknown>;
  reason: string;
  in_shape: number[];
  out_shape: number[];
}

export interface SuggestResult {
  ok: boolean;
  proposals: AdapterProposal[];
}

/** Architecture library (Stage 7): a ready public net the editor can drop onto
 * the canvas as a full, editable graph. The graph itself comes from
 * GET /architectures/{id} (a plain GraphSpec). */
export interface ArchitectureInfo {
  id: string;
  name: string;
  description: string;
  category: string;
  tags: string[];
  input_shape: number[];
  node_count: number;
  /** Stage 17 — flagships: "mini" (trains here) or "real" (the published model: inspect only). */
  scale?: 'mini' | 'real' | null;
  real_id?: string | null;
  real_name?: string | null;
  /** The real model's parameter count (Hugging Face; DeepSeek-V3: the model card). */
  real_params?: number | null;
  hf_url?: string | null;
}

/** Datasets & data preview (Stage 8). */
export interface DatasetInfo {
  id: string;
  name: string;
  description: string;
  kind: string;
  /** Fixed input shape a real dataset needs (MNIST [1,28,28]); null = adaptive. */
  input_shape?: number[] | null;
}

export interface DataSampleRow {
  label: number;
  values: number[];
  truncated: boolean;
  total: number;
  /** Stage 15 — "train", "validation" (held out) or "test" (kept for the final test, Stage 16). */
  split?: string;
  /** Stage 18 — Your text: the window as text and the character that follows. */
  text?: string | null;
  label_text?: string | null;
}

export interface DataPreview {
  dataset: string;
  dataset_name: string;
  description: string;
  input_shape: number[];
  dtype: string;
  num_classes: number;
  num_samples: number;
  feature_count: number;
  rows: DataSampleRow[];
  /** Stage 15 — rows trained on vs held out for validation (+ the final test, Stage 16). */
  train_samples?: number | null;
  val_samples?: number;
  test_samples?: number;
  /** Stage 18 — Your text: its length, its different characters, the tokens the network scores. */
  text_chars?: number | null;
  distinct_chars?: number | null;
  vocab_size?: number | null;
  /** Stage 29 — the tokenizer, the text's length in tokens, how many tokens the BPE learned (all of them,
   * whatever the network scores) and the text's first tokens as cut */
  tokenizer?: 'char' | 'bpe' | null;
  text_tokens?: number | null;
  bpe_size?: number | null;
  token_pieces?: string[] | null;
  /** Stage 27 — your data: every row's part, in order (0 training, 1 validation, 2 test; -1: it does not train). */
  parts?: number[] | null;
  /** Stage 28 — your table as wired: the task, the input features, the target, the classes, rows left out */
  task?: string | null;
  features?: string[] | null;
  target?: string | null;
  classes?: string[] | null;
  dropped?: number;
  /** Stage 30 — your table as price candles */
  candles?: CandleInfo | null;
}

/** Stage 27 — what a column holds: numbers, categories (a few values, like classes), text,
 * pictures or points in time. */
export type ColumnType = 'number' | 'category' | 'text' | 'image' | 'time';

/** One value of a column and how many rows have it. */
export interface CategoryCount {
  value: number | string;
  count: number;
}

/** Stage 27 — what one column holds (mirrors schema.ColumnStats): values that fit its type,
 * empty cells, cells of another type, different values; minimum … histogram of the numbers
 * (text: lengths; time: milliseconds since 1970; pictures: mean brightness); a category's
 * most frequent values; a picture's channels × height × width. */
export interface ColumnStats {
  count: number;
  missing: number;
  invalid: number;
  unique: number;
  min: number | null;
  max: number | null;
  mean: number | null;
  std: number | null;
  hist: Hist | null;
  top: CategoryCount[];
  others: number;
  shape: number[] | null;
}

/** Stage 27 — a column of a table: its name and its type. */
export interface TableColumn {
  name: string;
  type: ColumnType;
}

/** A cell of your table: a number, a text, or nothing. */
export type TableCell = number | string | null;

/** Stage 27 — your data as a table, saved with the project (``data``). */
export interface DataTable {
  columns: TableColumn[];
  rows: TableCell[][];
}

/** 08.12 — a built-in dataset copied as your own table (POST /data/copy): the table, how its columns feed the
 * network, what it is called, how many of the dataset's rows it holds (``note``: why not all of them). */
export interface DataCopyResult {
  ok: boolean;
  dataset: string;
  name: string;
  table: DataTable;
  mapping: ColumnMapping;
  total: number;
  copied: number;
  note: string | null;
}

/** A column of a dataset's table, with its statistics over all the rows. */
export interface TableColumnInfo {
  name: string;
  type: ColumnType;
  stats: ColumnStats | null;
  /** the column of classes: each class's name, in the order of its number */
  classes: string[] | null;
}

/** One row of a dataset's table: its number, its part (0 training, 1 validation, 2 test),
 * its cells — a picture comes as one. */
export interface TableRowOut {
  index: number;
  part: number;
  cells: (number | string | GalleryImage | null)[];
}

export interface TableRequest {
  spec: GraphSpec;
  offset?: number;
  limit?: number;
  part?: number | null;
  label?: number | null;
  search?: string;
  stats?: boolean;
}

/** Stage 27 — a dataset as a table (POST /data/table): its columns, one page of the rows
 * that pass the filters (`matched` of `total`), rows per part, and per part rows per class. */
export interface TableView {
  ok: boolean;
  dataset: string;
  dataset_name: string;
  description: string;
  columns: TableColumnInfo[];
  label_column: number | null;
  total: number;
  matched: number;
  offset: number;
  rows: TableRowOut[];
  parts: number[];
  part_classes: number[][] | null;
}

/** Export (Stage 8): standalone PyTorch source for the current graph. */
export interface ExportResult {
  ok: boolean;
  language: string;
  filename: string;
  code: string;
}

/** Projects (Stage 13): the versioned `.mlc.json` file — the graph with node
 * positions, the training setup and metadata. Mirrors schema.ProjectFile. */
export interface ProjectNode {
  id: string;
  type: string;
  params: Record<string, unknown>;
  /** Where the node sits on the canvas; null/absent = lay it out automatically. */
  position?: { x: number; y: number } | null;
  /** Stage 23 — switched off in the editor (bypassed). */
  disabled?: boolean;
}

export interface ProjectView {
  pan_x: number;
  pan_y: number;
  zoom: number;
}

/** Stage 34 — a growing network of the graph after training: how far it grew, what its rules did, the limits it reached. */
export interface GrowNodeSummary {
  id: string;
  module: string;
  algorithm: string;
  output: string;
  schedule: string;
  max_nodes: number;
  nodes: number;
  edges: number;
  clusters: number;
  rows: number;
  rules: Record<string, number>;
  limits: Record<string, { first: number; count: number; last?: number }>;
}

export interface ProjectFile {
  format: 'mlconstructor.project';
  version: number;
  name: string;
  description?: string;
  created_at?: string | null;
  updated_at?: string | null;
  graph: { nodes: ProjectNode[]; edges: string[][]; edge_settings?: EdgeSetting[] };
  train: Partial<TrainCfg> & Record<string, unknown>;
  editor?: { custom_text?: string; view?: ProjectView; settings?: Record<string, unknown> };
  /** Stage 27 — your data as a table (format 3). */
  data?: DataTable | null;
  /** Stage 31 — your own layers ("My layers") kept with the project. */
  layers?: CustomLayer[];
  /** Stage 33 — the growing network kept with the project (read through growing.readSaved) */
  growing?: unknown;
  /** Stage 35 — the journal of the project's last search in «Hybrids» (read through hybrids.readJournal) */
  hybrids?: unknown;
}

/** Something worth telling the user when a project opens (it still opens). */
export interface ProjectWarning {
  code: string;
  message: string;
  node_id?: string | null;
}

export interface ProjectLoadResult {
  ok: boolean;
  project: ProjectFile;
  /** The format version the file was upgraded from (null = it already was current). */
  migrated_from?: number | null;
  warnings: ProjectWarning[];
}

/** A project in the optional server-side store. */
export interface ProjectSummary {
  slug: string;
  name: string;
  updated_at?: string | null;
  node_count: number;
}

export interface ProjectSaveResult {
  ok: boolean;
  slug: string;
  updated_at: string;
}

/** GET /health. `server_projects` (Stage 13) is absent on older backends. */
export interface HealthInfo {
  status: string;
  version: string;
  layers: number;
  cuda_available?: boolean;
  server_projects?: boolean;
  /** Stage 14 — the latest stage whose API this backend serves (absent on older ones). */
  api?: number;
  /** Stage 36.2 — the static site: no server, the editor's own checks answer (training goes to Google Colab). */
  offline?: boolean;
}

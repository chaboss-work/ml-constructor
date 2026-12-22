/**
 * Stage 36.2 — would training on the chosen data refuse this network? (mlconstructor/datasets.py's
 * check_dataset and its helpers, mapping.py's wired_task.)
 *
 * The same checks the backend runs on every edit, with nothing generated or downloaded. Two kinds of data are
 * checked only where they are made: your table as it is wired, and your candles — the Data panel runs its own
 * checks on them (core/mapping.ts, core/candles.ts), and training in Colab says the rest.
 */
import { defaultMapping, targetTask } from '../mapping';
import type { ColumnMapping, DataTable } from '../graph.models';
import { engineData, type DatasetInfo } from './catalog';
import { tr } from './i18n';
import { f, float, int, sorted } from './py';
import { GraphError, numel, type Shape } from './shapes';
import type { TrainSpec } from './spec';

export interface DatasetDef extends DatasetInfo {
  id: string;
}

const MAX_CUSTOM_ROWS = 10000;

export function canonicalDatasetId(name: string): string {
  return engineData().engine.dataset_aliases[name] ?? name;
}

export function getDataset(name: string): DatasetDef {
  const key = canonicalDatasetId(name);
  const all = engineData().engine.datasets;
  const d = Object.prototype.hasOwnProperty.call(all, key) ? all[key] : undefined;
  if (!d)
    throw new GraphError(
      tr("unknown dataset {name!r}; known: {known} (alias 'synthetic' = blobs)", { name, known: sorted(Object.keys(all)).join(', ') }),
      { code: 'unknown_dataset' },
    );
  return { id: key, ...d };
}

const pyLen = (text: string): number => [...text].length;

function checkTokens(inShape: Shape): number {
  if (inShape.length !== 1)
    throw new GraphError(
      tr(
        "the 'next token' dataset needs an Input of token ids, shape [L]; your graph's input is {in_shape} — put an Embedding after a 1-D Input",
        { in_shape: [...inShape] },
      ),
      { code: 'dataset_needs_tokens', facts: { dataset: 'tokens' } },
    );
  const length = int(inShape[0]);
  if (length < 3)
    throw new GraphError(tr("the 'next token' dataset needs sequences of at least 3 tokens (Input [L] with L >= 3)"), {
      code: 'tokens_too_short',
      facts: { length },
    });
  return length;
}

function checkText(inShape: Shape, spec: TrainSpec): number {
  const text = spec.text || '';
  if (inShape.length !== 1)
    throw new GraphError(
      tr(
        "'Your text' needs an Input of token ids, shape [L]; your graph's input is {in_shape}. Take a language model from the library (e.g. Your GPT, or a flagship's mini version)",
        { in_shape: [...inShape] },
      ),
      { code: 'dataset_needs_tokens', facts: { dataset: 'text' } },
    );
  const length = int(inShape[0]);
  if (!text.trim())
    throw new GraphError(tr("'Your text' has no text yet: open Data, paste or upload a text (or use the example), Apply"), {
      code: 'text_missing',
    });
  const need = 8 * (length + 1);
  const chars = pyLen(text);
  if (chars < need)
    throw new GraphError(
      tr(
        'the text is too short: {text2:,} characters, and windows of {length} need at least {need:,}. Paste more text, or make the Input shorter',
        { text2: chars, length, need },
      ),
      { code: 'text_too_short', facts: { chars, length } },
    );
  return length;
}

function whole(v: unknown): number | null {
  const x = typeof v === 'number' ? v : typeof v === 'boolean' ? Number(v) : NaN;
  return Number.isFinite(x) && Math.trunc(x) === x ? x : null;
}

function checkCustom(inShape: Shape, numClasses: number, spec: TrainSpec): void {
  if (spec.table !== null && spec.table !== undefined) return; // wired: checked by the Data panel and by training
  const rows = (spec.custom_rows ?? []) as number[][];
  if (!rows.length)
    throw new GraphError(
      tr(
        "the 'custom' dataset needs rows — paste or upload training examples (each row = the features, then a whole-number class label)",
      ),
      { code: 'custom_missing' },
    );
  if (rows.length > MAX_CUSTOM_ROWS)
    throw new GraphError(tr('too many custom rows ({rows}); the limit is {MAX_CUSTOM_ROWS}', { rows: rows.length, MAX_CUSTOM_ROWS }), {
      code: 'custom_too_many',
    });
  const feat = numel(inShape);
  rows.forEach((row, i) => {
    if (row.length !== feat + 1) {
      const lengths = new Set(rows.map((r) => r.length));
      throw new GraphError(
        tr('custom row {v}: expected {feat} feature(s) + 1 label = {v2} values, got {row}', { v: i + 1, feat, v2: feat + 1, row: row.length }),
        {
          code: 'custom_row_length',
          facts: { row: i + 1, features: feat, row_features: lengths.size === 1 ? [...lengths][0] - 1 : null },
        },
      );
    }
    if (row.some((v) => !Number.isFinite(float(v))))
      throw new GraphError(tr('custom row {v}: contains a non-finite value (NaN/inf)', { v: i + 1 }), { code: 'custom_value', facts: { row: i + 1 } });
    const last = row[row.length - 1];
    if (Math.trunc(last) !== last)
      throw new GraphError(tr('custom row {v}: label {row} must be a whole number', { v: i + 1, row: f(last) }), {
        code: 'custom_label',
        facts: { row: i + 1 },
      });
    const label = Math.trunc(last);
    if (!(label >= 0 && label < numClasses)) {
      const labels = rows.filter((r) => r.length === feat + 1).map((r) => whole(r[r.length - 1]));
      const known = labels.filter((v): v is number => v !== null);
      const top = Math.max(...(known.length ? known : [label]));
      throw new GraphError(
        tr("custom row {v}: label {label} out of range [0, {num_classes}) — the network's output layer has {num_classes} classes", {
          v: i + 1,
          label,
          num_classes: numClasses,
        }),
        { code: 'custom_label_range', facts: { row: i + 1, classes: numClasses, needed: top + 1 } },
      );
    }
  });
}

function checkFixed(name: string, want: readonly number[], inShape: Shape, numClasses: number): void {
  const got = inShape.map((x) => int(x));
  if (got.length !== want.length || got.some((d, i) => d !== want[i]))
    throw new GraphError(
      tr("{name} needs an Input of shape {want}; your graph's input is {in_shape}", { name, want: [...want], in_shape: [...inShape] }),
      { code: 'dataset_shape', facts: { want: [...want], dataset: name } },
    );
  if (numClasses < 10)
    throw new GraphError(
      tr('{name} has 10 classes; your network outputs {num_classes} — make the last layer output at least 10', { name, num_classes: numClasses }),
      { code: 'dataset_classes', facts: { classes: 10, got: numClasses } },
    );
}

/** check_dataset: raises the GraphError training on `name` would (your table and candles: see above). */
export function checkDataset(name: string, inShape: Shape, numClasses: number, spec: TrainSpec): void {
  const d = getDataset(name);
  if (d.id === 'tokens') checkTokens(inShape);
  else if (d.id === 'text') checkText(inShape, spec);
  else if (d.id === 'custom') checkCustom(inShape, numClasses, spec);
  else if (d.id === 'mnist') checkFixed('MNIST', [1, 28, 28], inShape, numClasses);
  else if (d.id === 'cifar10') checkFixed('CIFAR-10', [3, 32, 32], inShape, numClasses);
}

/** candle_task: the task the candles ask for — classes for a direction, a number for a return. */
export function candleTask(spec: TrainSpec): string | null {
  if (canonicalDatasetId(spec.dataset) !== 'candles') return null;
  const target = (spec.candles as { target?: string } | null)?.target ?? 'direction';
  return target === 'return' ? 'regression' : 'classification';
}

/** mapping.wired_task: the task your table asks for, if training is on your table. */
export function wiredTask(spec: TrainSpec): string | null {
  if (spec.dataset !== 'custom' || spec.table === null || spec.table === undefined) return null;
  const table = spec.table as DataTable;
  const mapping = (spec.mapping as ColumnMapping | null) ?? defaultMapping(table);
  return targetTask(table, mapping);
}

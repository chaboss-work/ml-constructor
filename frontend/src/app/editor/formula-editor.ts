/**
 * Stage 31 — the formula editor: write f(x; a, b, …) — from scratch or from an activation it starts from —, give
 * each coefficient a value, a range and whether the network learns it, and see f(x) and its slope f'(x) redrawn on
 * every keystroke and every slider (the editor's own reader, in step with the backend's: core/formula.ts), with what
 * is worth knowing — where it breaks, a dead function, explosive growth. Then keep it among My layers, put it into the
 * graph, or give it to the node it came from.
 *
 * Stage 32 — a slope of its own (a surrogate gradient s(x): the plot shows it beside the true f'(x), with how much of
 * x each leaves without a gradient) and weights (vectors and matrices whose sizes are numbers, in or out): a formula
 * with weights works on all the features at once, so instead of a plot the editor shows the sizes — of each weight and
 * of the output — or why they do not fit.
 */
import { DecimalPipe } from '@angular/common';
import { Component, computed, effect, input, output, signal, untracked } from '@angular/core';

import {
  CHECK_HI,
  CHECK_LO,
  CHECK_POINTS,
  DEAD_GRAD,
  FormulaParseError,
  MAX_WEIGHTS,
  checksOf,
  coeffsFor,
  envOf,
  evalAt,
  isElementwise,
  linspace,
  readFormula,
  shapeOf,
  slopeAt,
  usesX,
  weightDims,
  type FormulaCheck,
  type FormulaIssue,
  type Kind,
} from '../core/formula';
import type { FormulaCoeff, FormulaWeight, LayerInfo } from '../core/graph.models';
import type { Dict } from '../core/i18n';
import { HelpLink } from './help-link';

/** What the editor opens with, and what it gives back. */
export interface FormulaDraft {
  /** a new layer of yours; the formula of a node in the graph; a layer of yours, edited */
  mode: 'new' | 'node' | 'layer';
  nodeId?: string | null;
  key?: string | null;
  name: string;
  description: string;
  family: string;
  parent: string | null;
  formula: string;
  coeffs: FormulaCoeff[];
  /** Stage 32 — a slope of its own (empty: the true one), the weights and the output size they call out */
  grad: string;
  weights: FormulaWeight[];
  out: number;
  /** Stage 32 — the input's features where the node stands (null: not in a graph — the sizes are checked on 8) */
  inDim?: number | null;
}

const W = 520;
const H = 220;
const POINTS = 241;
export const RANGES = [2, 5, 10, 20];
/** Stage 32 — the input the sizes are checked on when the layer stands nowhere yet */
export const CHECK_IN = 8;

/** Stage 32 — ready-made slopes of their own (k: how sharp, a coefficient of the formula) */
export const GRAD_PRESETS: readonly { key: 'fast' | 'sigmoid' | 'box' | 'ste'; grad: string; k: boolean }[] = [
  { key: 'fast', grad: '1 / (1 + abs(k * x))^2', k: true },
  { key: 'sigmoid', grad: 'sigmoid(k * x) * (1 - sigmoid(k * x)) * k', k: true },
  { key: 'box', grad: '(abs(x) < 0.5) * 1', k: false },
  { key: 'ste', grad: '1', k: false },
];

/** Stage 32 — ready-made layers with weights */
export const WEIGHT_PRESETS: readonly { key: 'linear' | 'gate' | 'poly' | 'norm'; formula: string; weights: FormulaWeight[]; out: number }[] = [
  {
    key: 'linear', formula: 'relu(W @ x + b)', out: 16,
    weights: [{ name: 'W', shape: ['out', 'in'], init: 'normal', trainable: true }, { name: 'b', shape: ['out'], init: 'zeros', trainable: true }],
  },
  {
    key: 'gate', formula: 'x * sigmoid(W @ x + b)', out: 0,
    weights: [{ name: 'W', shape: ['in', 'in'], init: 'normal', trainable: true }, { name: 'b', shape: ['in'], init: 'zeros', trainable: true }],
  },
  {
    key: 'poly', formula: 'W1 @ x + W2 @ x^2 + b', out: 16,
    weights: [
      { name: 'W1', shape: ['out', 'in'], init: 'normal', trainable: true },
      { name: 'W2', shape: ['out', 'in'], init: 'normal', trainable: true },
      { name: 'b', shape: ['out'], init: 'zeros', trainable: true },
    ],
  },
  {
    key: 'norm', formula: '(x - mean(x)) / sqrt(var(x) + 1e-5) * g + b', out: 0,
    weights: [{ name: 'g', shape: ['in'], init: 'ones', trainable: true }, { name: 'b', shape: ['in'], init: 'zeros', trainable: true }],
  },
];

@Component({
  selector: 'mlc-formula-editor',
  standalone: true,
  imports: [DecimalPipe, HelpLink],
  templateUrl: './formula-editor.html',
  styleUrls: ['./formula-editor.scss'],
})
export class FormulaEditor {
  readonly T = input.required<Dict>();
  readonly lang = input<string>('en');
  readonly draft = input.required<FormulaDraft>();
  /** the activations that have a formula: what "start from" offers */
  readonly parents = input<LayerInfo[]>([]);
  /** the families a layer of yours can be in, with their names */
  readonly families = input<{ key: string; name: string }[]>([]);
  readonly saved = output<FormulaDraft>();
  readonly applied = output<FormulaDraft>();
  readonly closed = output<void>();

  readonly W = W;
  readonly H = H;
  readonly RANGES = RANGES;
  readonly GRAD_PRESETS = GRAD_PRESETS;
  readonly WEIGHT_PRESETS = WEIGHT_PRESETS;
  readonly MAX_WEIGHTS = MAX_WEIGHTS;
  readonly loc = computed(() => (this.lang() === 'ru' ? 'ru' : 'en-US'));

  readonly name = signal('');
  readonly description = signal('');
  readonly family = signal('activation');
  readonly parent = signal<string | null>(null);
  readonly formula = signal('');
  readonly coeffs = signal<FormulaCoeff[]>([]);
  readonly grad = signal('');
  readonly weights = signal<FormulaWeight[]>([]);
  readonly out = signal(0);
  /** the input's features the sizes are checked on */
  readonly inDim = signal(CHECK_IN);
  /** whether the input's size is the node's own (then it is not asked) */
  readonly fromNode = signal(false);
  /** half the plot's width: x runs from -span to span */
  readonly span = signal(5);
  /** coefficients taken out of the formula while typing — they come back as they were */
  private readonly put = new Map<string, FormulaCoeff>();

  constructor() {
    effect(() => {
      const d = this.draft();
      untracked(() => {
        this.name.set(d.name);
        this.description.set(d.description);
        this.family.set(d.family || 'activation');
        this.parent.set(d.parent);
        this.formula.set(d.formula);
        this.coeffs.set(d.coeffs.map((c) => ({ ...c })));
        this.grad.set(d.grad ?? '');
        this.weights.set((d.weights ?? []).map((w) => ({ ...w, shape: [...w.shape] })));
        this.out.set(d.out ?? 0);
        this.inDim.set(d.inDim && d.inDim > 0 ? d.inDim : CHECK_IN);
        this.fromNode.set(!!(d.inDim && d.inDim > 0));
        this.put.clear();
      });
    });
  }

  // ------------------------------------------------------------ reading
  readonly read = computed(() => readFormula(this.formula(), this.coeffs(), this.weights(), this.grad()));
  readonly tree = computed(() => {
    const r = this.read();
    return 'tree' in r ? r.tree : null;
  });
  readonly gradTree = computed(() => {
    const r = this.read();
    return 'tree' in r ? r.grad : null;
  });
  /** Stage 32 — every number on its own (an f(x) to draw); a formula with weights works on all the features */
  readonly elementwise = computed(() => {
    const t = this.tree();
    return t ? isElementwise(t) : !this.weights().length;
  });
  /** Stage 32 — what the formula gives for one example, or why its sizes do not fit */
  readonly shape = computed<{ kind: Kind } | { issue: FormulaIssue } | null>(() => {
    const t = this.tree();
    if (!t || this.elementwise()) return null;
    const r = this.read();
    if (!('tree' in r)) return null;
    try {
      return { kind: shapeOf(t, this.inDim(), this.out() || this.inDim(), r.weights) };
    } catch (e) {
      if (e instanceof FormulaParseError) return { issue: { ...e.issue, field: 'formula' } };
      throw e;
    }
  });
  readonly issue = computed<FormulaIssue | null>(() => {
    const r = this.read();
    if ('issue' in r) return r.issue;
    const s = this.shape();
    return s && 'issue' in s ? s.issue : null;
  });
  readonly issueText = computed(() => {
    const i = this.issue();
    return i ? issueWords(this.T(), i) : '';
  });
  /** the formula (or its slope of its own) around the place it goes wrong: before, at, after */
  readonly where = computed(() => {
    const i = this.issue();
    if (!i || i.pos === null || (i.field !== 'formula' && i.field !== 'grad')) return null;
    const text = i.field === 'grad' ? this.grad() : this.formula();
    const p = Math.min(i.pos, text.length);
    return { before: text.slice(0, p), at: text.slice(p, p + 1) || ' ', after: text.slice(p + 1) };
  });
  readonly checks = computed<FormulaCheck[]>(() => {
    const t = this.tree();
    return t && this.elementwise() ? checksOf(t, this.coeffs(), this.gradTree()) : [];
  });
  readonly checkTexts = computed(() => this.checks().map((c) => checkWords(this.T(), c, this.loc())));
  readonly unused = computed(() => {
    const r = this.read();
    return 'tree' in r ? r.unused : [];
  });
  /** it can go into the graph: read, with x in it, its sizes fitting */
  readonly canApply = computed(() => {
    const t = this.tree();
    return !!t && usesX(t) && !this.issue();
  });
  readonly canSave = computed(() => this.canApply() && !!this.name().trim());

  /** Stage 32 — under a slope of its own: how much of x from -10 to 10 the true slope and yours leave without a gradient */
  readonly compare = computed(() => {
    const t = this.tree();
    const g = this.gradTree();
    if (!t || !g) return null;
    const env = envOf(this.coeffs());
    let auto = 0;
    let own = 0;
    let n = 0;
    for (const x of linspace(CHECK_LO, CHECK_HI, CHECK_POINTS)) {
      const r = evalAt(t, x, env);
      const s = slopeAt(g, x, env);
      if (!Number.isFinite(r.y) || !Number.isFinite(r.dy) || !Number.isFinite(s)) continue;
      n++;
      if (Math.abs(r.dy) < DEAD_GRAD) auto++;
      if (Math.abs(s) < DEAD_GRAD) own++;
    }
    return n ? { auto: Math.round((100 * auto) / n), own: Math.round((100 * own) / n) } : null;
  });

  /** Stage 32 — each weight's sizes, with in and out put in, and how many numbers they hold */
  readonly weightSizes = computed(() => {
    const inDim = this.inDim();
    const outDim = this.out() || inDim;
    const rows = this.weights().map((w) => ({ name: w.name, dims: weightDims(w, inDim, outDim) }));
    return { rows, numbers: rows.reduce((s, r) => s + r.dims.reduce((p, d) => p * d, 1), 0) };
  });

  // ------------------------------------------------------------ the plot
  readonly plot = computed(() => {
    const t = this.tree();
    const span = this.span();
    if (!t || !this.elementwise()) return null;
    const g = this.gradTree();
    const env = envOf(this.coeffs());
    const xs = linspace(-span, span, POINTS);
    const ys: number[] = [];
    const dys: number[] = [];
    const ss: number[] = [];
    for (const x of xs) {
      const r = evalAt(t, x, env);
      ys.push(r.y);
      dys.push(r.dy);
      if (g) ss.push(slopeAt(g, x, env));
    }
    const finite = [...ys, ...dys, ...ss].filter(Number.isFinite).sort((a, b) => a - b);
    let lo = finite.length ? finite[Math.floor(finite.length * 0.01)] : -1;
    let hi = finite.length ? finite[Math.ceil(finite.length * 0.99) - 1] : 1;
    lo = Math.min(lo, 0);
    hi = Math.max(hi, 0);
    if (hi - lo < 1e-9) {
      lo -= 1;
      hi += 1;
    }
    const pad = (hi - lo) * 0.08;
    lo -= pad;
    hi += pad;
    const px = (x: number) => ((x + span) / (2 * span)) * W;
    const py = (y: number) => H - ((y - lo) / (hi - lo)) * H;
    const lines = (vals: number[]) => {
      const out: string[] = [];
      let cur: string[] = [];
      vals.forEach((v, i) => {
        if (Number.isFinite(v)) cur.push(`${px(xs[i]).toFixed(1)},${py(Math.max(lo - (hi - lo), Math.min(hi + (hi - lo), v))).toFixed(1)}`);
        else if (cur.length) {
          out.push(cur.join(' '));
          cur = [];
        }
      });
      if (cur.length) out.push(cur.join(' '));
      return out;
    };
    return { f: lines(ys), df: lines(dys), s: g ? lines(ss) : [], x0: px(0), y0: py(0), lo, hi, span };
  });

  // ------------------------------------------------------------ editing
  private weightNames(): string[] {
    return this.weights().map((w) => w.name);
  }

  /** the coefficients the formula and the slope of its own ask for, those set keeping their values */
  private refreshCoeffs(): void {
    const have = [...this.coeffs(), ...this.put.values()];
    const next = coeffsFor(this.formula(), have, this.weightNames(), this.grad());
    for (const c of this.coeffs()) if (!next.some((n) => n.name === c.name)) this.put.set(c.name, c);
    this.coeffs.set(next);
  }

  setFormula(text: string): void {
    this.formula.set(text);
    this.refreshCoeffs();
  }

  setGrad(text: string): void {
    this.grad.set(text);
    this.refreshCoeffs();
  }

  /** Stage 32 — a ready-made slope of its own; its sharpness k a coefficient (4 to start with) */
  useGradPreset(key: string): void {
    const p = GRAD_PRESETS.find((g) => g.key === key);
    if (!p) return;
    this.grad.set(p.grad);
    if (p.k && !this.coeffs().some((c) => c.name === 'k')) this.put.set('k', { name: 'k', value: 4, trainable: false, min: 0.1, max: 50 });
    this.refreshCoeffs();
  }

  /** Stage 32 — start from a layer with weights: its formula, its weights and its output size replace the ones here */
  useWeightPreset(key: string): void {
    const p = WEIGHT_PRESETS.find((w) => w.key === key);
    if (!p) return;
    this.parent.set(null);
    this.weights.set(p.weights.map((w) => ({ ...w, shape: [...w.shape] })));
    this.out.set(p.out);
    this.grad.set('');
    this.formula.set(p.formula);
    this.put.clear();
    this.coeffs.set([]);
    this.refreshCoeffs();
  }

  setCoeff(name: string, change: Partial<FormulaCoeff>): void {
    this.coeffs.update((cs) => cs.map((c) => (c.name === name ? { ...c, ...change } : c)));
  }

  /** a number from a field (empty: no bound) */
  bound(name: string, key: 'min' | 'max', raw: string): void {
    const v = raw.trim() === '' ? null : Number(raw.replace(',', '.'));
    if (v === null || Number.isFinite(v)) this.setCoeff(name, { [key]: v });
  }

  value(name: string, raw: string): void {
    const v = Number(String(raw).replace(',', '.'));
    if (Number.isFinite(v)) this.setCoeff(name, { value: v });
  }

  /** a slider's ends: the coefficient's range, else -10 … 10 */
  sliderMin(c: FormulaCoeff): number {
    return c.min ?? Math.min(-10, c.value);
  }

  sliderMax(c: FormulaCoeff): number {
    return c.max ?? Math.max(10, c.value);
  }

  sliderStep(c: FormulaCoeff): number {
    return (this.sliderMax(c) - this.sliderMin(c)) / 200 || 0.01;
  }

  // ---- Stage 32: weights
  /** a coefficient becomes a weight — a matrix out × in to start with — and stops being a coefficient */
  toWeight(name: string): void {
    if (this.weights().length >= MAX_WEIGHTS || this.weights().some((w) => w.name === name)) return;
    this.weights.update((ws) => [...ws, { name, shape: ['out', 'in'], init: 'normal', trainable: true }]);
    this.put.delete(name);
    this.refreshCoeffs();
  }

  addWeight(): void {
    if (this.weights().length >= MAX_WEIGHTS) return;
    const taken = new Set([...this.weightNames(), ...this.coeffs().map((c) => c.name)]);
    let name = 'W';
    for (let i = 2; taken.has(name); i++) name = `W${i}`;
    this.weights.update((ws) => [...ws, { name, shape: ['out', 'in'], init: 'normal', trainable: true }]);
    this.refreshCoeffs();
  }

  removeWeight(i: number): void {
    this.weights.update((ws) => ws.filter((_, j) => j !== i));
    this.refreshCoeffs();
  }

  setWeight(i: number, change: Partial<FormulaWeight>): void {
    this.weights.update((ws) => ws.map((w, j) => (j === i ? { ...w, ...change } : w)));
    if (change.name !== undefined) this.refreshCoeffs();
  }

  /** one size of a weight: in, out or a number (from its field) */
  setDim(i: number, j: number, raw: string): void {
    const v = raw === 'in' || raw === 'out' ? raw : Math.round(Number(raw));
    if (v !== 'in' && v !== 'out' && !(Number.isFinite(v) && v >= 1)) return;
    this.weights.update((ws) =>
      ws.map((w, k) => {
        if (k !== i) return w;
        const shape = [...w.shape];
        shape[j] = v;
        return { ...w, shape };
      }),
    );
  }

  /** a vector becomes a matrix (one more size: in) and back */
  setMatrix(i: number, matrix: boolean): void {
    this.weights.update((ws) => ws.map((w, k) => (k !== i ? w : { ...w, shape: matrix ? [w.shape[0], 'in'] : [w.shape[0]] })));
  }

  /** what a size field shows: in, out, or the number */
  dimKind(d: number | 'in' | 'out'): string {
    return typeof d === 'number' ? 'n' : d;
  }

  setOut(raw: string): void {
    const v = Math.round(Number(raw));
    if (Number.isFinite(v) && v >= 0) this.out.set(v);
  }

  setInDim(raw: string): void {
    const v = Math.round(Number(raw));
    if (Number.isFinite(v) && v >= 1) this.inDim.set(v);
  }

  /** Start from an activation: its formula and coefficients replace the ones here. */
  useParent(type: string): void {
    const p = this.parents().find((l) => l.type === type);
    if (!p?.formula) return;
    this.parent.set(type);
    this.formula.set(p.formula.formula);
    this.coeffs.set(p.formula.coeffs.map((c) => ({ ...c })));
    this.weights.set([]);
    this.out.set(0);
    this.put.clear();
  }

  private result(): FormulaDraft {
    return {
      ...this.draft(),
      name: this.name().trim(),
      description: this.description().trim(),
      family: this.family(),
      parent: this.parent(),
      formula: this.formula().trim(),
      coeffs: this.coeffs().map((c) => ({ ...c })),
      grad: this.elementwise() ? this.grad().trim() : '',
      weights: this.weights().map((w) => ({ ...w, shape: [...w.shape] })),
      out: this.weights().length ? this.out() : 0,
    };
  }

  save(): void {
    if (this.canSave()) this.saved.emit(this.result());
  }

  apply(): void {
    if (this.canApply()) this.applied.emit(this.result());
  }
}

/** Stage 32 — a size in words: a single number, n features, an n × m matrix. */
export function kindWords(T: Dict, k: Kind | undefined): string {
  const F = T.formula;
  if (!k) return '';
  return k.k === 's' ? F.kindNumber : k.k === 'v' ? F.kindFeatures(k.n) : F.kindMatrix(k.n, k.m);
}

/** What is wrong, in words (the place counted from 1). */
export function issueWords(T: Dict, i: FormulaIssue): string {
  const F = T.formula;
  const at = (i.pos ?? 0) + 1;
  const a = kindWords(T, i.a);
  const b = kindWords(T, i.b);
  switch (i.kind) {
    case 'char':
      return F.isChar(i.what ?? '', at);
    case 'expected':
      return F.isExpected(i.want ?? '', i.what ?? '', at);
    case 'continue':
      return F.isContinue(i.what ?? '', at);
    case 'times':
      return F.isTimes(i.what ?? '', at);
    case 'compare':
      return F.isCompare(at);
    case 'empty':
      return F.isEmpty;
    case 'number':
      return F.isNumber(i.what ?? '', at);
    case 'atom':
      return F.isAtom(i.what ?? '', at);
    case 'notAllowed':
      return F.isNotAllowed(i.what ?? '', at);
    case 'isFunction':
      return F.isFunction(i.what ?? '', at);
    case 'arity':
      return F.isArity(i.what ?? '', i.n ?? 0, i.got ?? 0, at);
    case 'unknown':
      return F.isUnknown(i.what ?? '', at);
    case 'long':
      return F.isLong(i.n ?? 0);
    case 'deep':
      return F.isDeep(i.n ?? 0);
    case 'many':
      return F.isMany(i.n ?? 0);
    case 'badName':
      return F.isBadName(i.what ?? '');
    case 'twice':
      return F.isTwice(i.what ?? '');
    case 'notNumber':
      return F.isNotNumber(i.what ?? '');
    case 'range':
      return F.isRange(i.what ?? '');
    // Stage 32 — weights, sizes, a slope of its own
    case 'wNotList':
      return F.wNotList;
    case 'wMany':
      return F.wMany(i.n ?? 0);
    case 'wNotObject':
      return F.wNotObject;
    case 'wBadName':
      return F.wBadName(i.what ?? '');
    case 'wTaken':
      return F.wTaken(i.what ?? '');
    case 'wShape':
      return F.wShape(i.what ?? '');
    case 'wSize':
      return F.wSize(i.what ?? '', i.n ?? 0);
    case 'wInit':
      return F.wInit(i.what ?? '');
    case 'matmul':
      return F.shapeMatmul(a, b);
    case 'mix':
      return F.shapeMix(a, b);
    case 'sizes':
      return F.shapeSizes(a, b);
    case 'reduce':
      return F.shapeReduce(i.what ?? '', a);
    case 'fnMatrix':
      return F.shapeFnMatrix(i.what ?? '', a);
    case 'outMatrix':
      return F.shapeOutMatrix(a);
    case 'gradMixes':
      return F.gradMixes;
    case 'gradNotFlat':
      return F.gradNotFlat;
    default:
      return F.isNotList;
  }
}

/** What a check found, in words. */
export function checkWords(T: Dict, c: FormulaCheck, locale: string): string {
  const F = T.formula;
  const n = (v: number) => v.toLocaleString(locale, { maximumSignificantDigits: 4 });
  switch (c.code) {
    case 'formula_no_x':
      return F.noX;
    case 'formula_nan':
      return F.nanAt(n(c.at));
    case 'formula_dead':
      return F.dead(c.share);
    case 'formula_explodes':
      return F.explodes(n(c.value), n(c.at));
  }
}

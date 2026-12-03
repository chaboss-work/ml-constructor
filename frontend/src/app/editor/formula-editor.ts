/**
 * Stage 31 — the formula editor: write f(x; a, b, …) — from scratch or from an activation it starts from —, give
 * each coefficient a value, a range and whether the network learns it, and see f(x) and its slope f'(x) redrawn on
 * every keystroke and every slider (the editor's own reader, in step with the backend's: core/formula.ts), with what
 * is worth knowing — where it breaks, a dead function, explosive growth. Then keep it among My layers, put it into the
 * graph, or give it to the node it came from.
 */
import { DecimalPipe } from '@angular/common';
import { Component, computed, effect, input, output, signal, untracked } from '@angular/core';

import {
  checksOf,
  coeffsFor,
  envOf,
  evalAt,
  linspace,
  readFormula,
  usesX,
  type FormulaCheck,
  type FormulaIssue,
} from '../core/formula';
import type { FormulaCoeff, LayerInfo } from '../core/graph.models';
import type { Dict } from '../core/i18n';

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
}

const W = 520;
const H = 220;
const POINTS = 241;
export const RANGES = [2, 5, 10, 20];

@Component({
  selector: 'mlc-formula-editor',
  standalone: true,
  imports: [DecimalPipe],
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
  readonly loc = computed(() => (this.lang() === 'ru' ? 'ru' : 'en-US'));

  readonly name = signal('');
  readonly description = signal('');
  readonly family = signal('activation');
  readonly parent = signal<string | null>(null);
  readonly formula = signal('');
  readonly coeffs = signal<FormulaCoeff[]>([]);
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
        this.put.clear();
      });
    });
  }

  // ------------------------------------------------------------ reading
  readonly read = computed(() => readFormula(this.formula(), this.coeffs()));
  readonly issue = computed<FormulaIssue | null>(() => {
    const r = this.read();
    return 'issue' in r ? r.issue : null;
  });
  readonly tree = computed(() => {
    const r = this.read();
    return 'tree' in r ? r.tree : null;
  });
  readonly issueText = computed(() => {
    const i = this.issue();
    return i ? issueWords(this.T(), i) : '';
  });
  /** the formula around the place it goes wrong: before, at, after */
  readonly where = computed(() => {
    const i = this.issue();
    const text = this.formula();
    if (!i || i.pos === null || i.code === 'formula_coeff') return null;
    const p = Math.min(i.pos, text.length);
    return { before: text.slice(0, p), at: text.slice(p, p + 1) || ' ', after: text.slice(p + 1) };
  });
  readonly checks = computed<FormulaCheck[]>(() => {
    const t = this.tree();
    return t ? checksOf(t, this.coeffs()) : [];
  });
  readonly checkTexts = computed(() => this.checks().map((c) => checkWords(this.T(), c, this.loc())));
  readonly unused = computed(() => {
    const r = this.read();
    return 'tree' in r ? r.unused : [];
  });
  /** it can go into the graph: read, and with x in it */
  readonly canApply = computed(() => {
    const t = this.tree();
    return !!t && usesX(t);
  });
  readonly canSave = computed(() => this.canApply() && !!this.name().trim());

  // ------------------------------------------------------------ the plot
  readonly plot = computed(() => {
    const t = this.tree();
    const span = this.span();
    if (!t) return null;
    const env = envOf(this.coeffs());
    const xs = linspace(-span, span, POINTS);
    const ys: number[] = [];
    const dys: number[] = [];
    for (const x of xs) {
      const r = evalAt(t, x, env);
      ys.push(r.y);
      dys.push(r.dy);
    }
    const finite = [...ys, ...dys].filter(Number.isFinite).sort((a, b) => a - b);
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
    return { f: lines(ys), df: lines(dys), x0: px(0), y0: py(0), lo, hi, span };
  });

  // ------------------------------------------------------------ editing
  setFormula(text: string): void {
    this.formula.set(text);
    const have = [...this.coeffs(), ...this.put.values()];
    const next = coeffsFor(text, have);
    for (const c of this.coeffs()) if (!next.some((n) => n.name === c.name)) this.put.set(c.name, c);
    this.coeffs.set(next);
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

  /** Start from an activation: its formula and coefficients replace the ones here. */
  useParent(type: string): void {
    const p = this.parents().find((l) => l.type === type);
    if (!p?.formula) return;
    this.parent.set(type);
    this.formula.set(p.formula.formula);
    this.coeffs.set(p.formula.coeffs.map((c) => ({ ...c })));
    this.put.clear();
  }

  private out(): FormulaDraft {
    return {
      ...this.draft(),
      name: this.name().trim(),
      description: this.description().trim(),
      family: this.family(),
      parent: this.parent(),
      formula: this.formula().trim(),
      coeffs: this.coeffs().map((c) => ({ ...c })),
    };
  }

  save(): void {
    if (this.canSave()) this.saved.emit(this.out());
  }

  apply(): void {
    if (this.canApply()) this.applied.emit(this.out());
  }
}

/** What is wrong, in words (the place counted from 1). */
export function issueWords(T: Dict, i: FormulaIssue): string {
  const F = T.formula;
  const at = (i.pos ?? 0) + 1;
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

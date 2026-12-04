/**
 * Stage 31 — your own activation, as the editor reads it: the same grammar as the backend's
 * (`mlconstructor/formula.py`) — numbers, x, your coefficients, pi and e, + - * / ^ (and **), the
 * comparisons < <= > >= (1 where true), parentheses and an allow-list of functions — read into a tree,
 * never run as code. f(x) and f'(x) are computed together (dual numbers, the derivative rules of torch's
 * autograd), so the plot and the checks follow every keystroke and every slider; the cases the backend
 * writes (formula-cases.json) keep the two readers in step: the same errors at the same places, the same
 * values and slopes.
 *
 * Stage 32 — a slope of its own (a surrogate gradient: s(x), which training uses in place of f'(x)) and
 * weights (vectors and matrices whose sizes are numbers, in or out, used with @ and mean / sum / var / norm
 * over the features); a formula with weights has no f(x) to draw, so its shapes are checked instead —
 * the same rules as the backend's, the same cases. And My layers: blocks saved from the graph, and the
 * library as a file to share.
 */
import type { CustomLayer, FormulaCoeff, FormulaWeight } from './graph.models';

export const MAX_FORMULA = 400;
export const MAX_DEPTH = 40;
export const MAX_COEFFS = 8;
export const MAX_WEIGHTS = 6;
export const MAX_WEIGHT_SIZE = 4096;
export const CHECK_LO = -10;
export const CHECK_HI = 10;
export const CHECK_POINTS = 2001;
export const DEAD_GRAD = 1e-6;
export const DEAD_SHARE = 0.9;
export const EXPLODES = 1e4;

export const CONSTS: Readonly<Record<string, number>> = { pi: Math.PI, e: Math.E };
/** the allowed functions and how many arguments each takes (the backend's FUNCTIONS) */
export const FUNCTIONS: Readonly<Record<string, number>> = {
  exp: 1, log: 1, sqrt: 1, abs: 1, sin: 1, cos: 1, tan: 1, tanh: 1, sinh: 1, cosh: 1,
  atan: 1, asinh: 1, sigmoid: 1, relu: 1, softplus: 1, erf: 1, sign: 1, step: 1,
  mean: 1, sum: 1, var: 1, norm: 1,
  min: 2, max: 2, pow: 2,
  clamp: 3, where: 3,
};
/** Stage 32 — the functions over the features (the last axis): one number per example */
export const REDUCTIONS: ReadonlySet<string> = new Set(['mean', 'sum', 'var', 'norm']);
/** Stage 32 — how a weight starts */
export const INITS = ['normal', 'zeros', 'ones'] as const;
const PY_KEYWORDS = [
  'False', 'None', 'True', 'and', 'as', 'assert', 'async', 'await', 'break', 'class', 'continue', 'def', 'del', 'elif',
  'else', 'except', 'finally', 'for', 'from', 'global', 'if', 'import', 'in', 'is', 'lambda', 'nonlocal', 'not', 'or',
  'pass', 'raise', 'return', 'try', 'while', 'with', 'yield', '_', 'case', 'match', 'type',
];
/** names a coefficient or a weight may not have (the backend's RESERVED) */
export const RESERVED: ReadonlySet<string> = new Set([
  'x', 'self', 'torch', 'nn', 'math', 'F', ...Object.keys(CONSTS), ...Object.keys(FUNCTIONS), ...PY_KEYWORDS,
]);
export const COEFF_NAME = /^[A-Za-z][A-Za-z0-9_]{0,15}$/;

export type FNode =
  | { k: 'num'; v: number }
  | { k: 'x' }
  | { k: 'const'; name: string }
  | { k: 'coef'; name: string }
  | { k: 'w'; name: string }
  | { k: 'neg'; a: FNode }
  | { k: 'op'; op: '+' | '-' | '*' | '/' | '^' | '@'; a: FNode; b: FNode }
  | { k: 'cmp'; op: '<' | '<=' | '>' | '>='; a: FNode; b: FNode }
  | { k: 'call'; f: string; args: FNode[] };

/** What is wrong with a formula: the backend's code, the place (from 0), and what the words need. */
export interface FormulaIssue {
  code:
    | 'formula_syntax' | 'formula_name' | 'formula_function' | 'formula_arity' | 'formula_size' | 'formula_coeff'
    | 'formula_weight' | 'formula_shape' | 'formula_grad_weights';
  /** which message: char, expected, continue, compare, empty, number, notAllowed, isFunction, arity, unknown, long,
   * deep, many, badName, twice, notNumber, range; Stage 32 — wNotList, wMany, wNotObject, wBadName, wTaken, wShape,
   * wSize, wInit; shapes: matmul, mix, sizes, reduce, fnMatrix, outMatrix; slopes: gradMixes, gradNotFlat */
  kind: string;
  pos: number | null;
  /** the character, token, name or function at fault; what was expected; counts */
  what?: string;
  want?: string;
  n?: number;
  got?: number;
  /** Stage 32 — the two things whose sizes do not fit */
  a?: Kind;
  b?: Kind;
  /** Stage 32 — which part: the formula, the slope of its own, the coefficients, the weights */
  field?: 'formula' | 'grad' | 'coeffs' | 'weights';
}

/** Stage 32 — what a formula gives for one example: a single number, n features, an n × m matrix (a weight) */
export type Kind = { k: 's' } | { k: 'v'; n: number } | { k: 'm'; n: number; m: number };

export class FormulaParseError extends Error {
  constructor(readonly issue: FormulaIssue) {
    super(`${issue.code}:${issue.kind}`);
  }
}

type Tok = { kind: 'num' | 'name' | 'op'; v: string; pos: number };
const TOKEN = /[ \t\r\n]*(?:((?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?)|([A-Za-z_][A-Za-z0-9_]*)|(\*\*|<=|>=|[-+*/^(),<>@]))/y;
const SPACE = /^[ \t\r\n]*$/;
const CMP = new Set(['<', '<=', '>', '>=']);

function tokens(text: string): Tok[] {
  const out: Tok[] = [];
  let i = 0;
  while (i < text.length) {
    if (SPACE.test(text.slice(i))) break;
    TOKEN.lastIndex = i;
    const m = TOKEN.exec(text);
    if (!m) {
      let j = i;
      while (j < text.length && ' \t\r\n'.includes(text[j])) j++;
      throw new FormulaParseError({ code: 'formula_syntax', kind: 'char', pos: j, what: String.fromCodePoint(text.codePointAt(j)!) });
    }
    const v = m[1] ?? m[2] ?? m[3];
    const kind = m[1] !== undefined ? 'num' : m[2] !== undefined ? 'name' : 'op';
    out.push({ kind, v, pos: m.index + m[0].length - v.length });
    i = TOKEN.lastIndex;
  }
  return out;
}

class Parser {
  private i = 0;
  private depth = 0;
  readonly used: string[] = [];
  private readonly toks: Tok[];

  constructor(
    private readonly text: string,
    private readonly coeffs: ReadonlySet<string>,
    private readonly weights: ReadonlySet<string> = new Set(),
  ) {
    this.toks = tokens(text);
  }

  private peek(): Tok | null {
    return this.i < this.toks.length ? this.toks[this.i] : null;
  }

  private at(): number {
    const t = this.peek();
    return t ? t.pos : this.text.replace(/[ \t\r\n]+$/, '').length;
  }

  private take(value?: string): Tok {
    const t = this.peek();
    if (t === null || (value !== undefined && t.v !== value)) {
      throw new FormulaParseError({ code: 'formula_syntax', kind: 'expected', pos: this.at(), what: t?.v, want: value });
    }
    this.i++;
    return t;
  }

  private deeper(): void {
    if (++this.depth > MAX_DEPTH) throw new FormulaParseError({ code: 'formula_size', kind: 'deep', pos: this.at(), n: MAX_DEPTH });
  }

  parse(): FNode {
    if (!this.toks.length) throw new FormulaParseError({ code: 'formula_syntax', kind: 'empty', pos: 0 });
    const node = this.expr();
    const t = this.peek();
    if (t !== null) {
      const prev = this.i ? this.toks[this.i - 1] : null;
      throw new FormulaParseError({
        code: 'formula_syntax', kind: t.kind === 'name' && prev?.kind === 'num' ? 'times' : 'continue', pos: t.pos, what: t.v,
      });
    }
    return node;
  }

  private expr(): FNode {
    this.deeper();
    let a = this.sum();
    const t = this.peek();
    if (t && CMP.has(t.v)) {
      this.i++;
      const b = this.sum();
      const nt = this.peek();
      if (nt && CMP.has(nt.v)) throw new FormulaParseError({ code: 'formula_syntax', kind: 'compare', pos: nt.pos });
      a = { k: 'cmp', op: t.v as '<' | '<=' | '>' | '>=', a, b };
    }
    this.depth--;
    return a;
  }

  private sum(): FNode {
    let a = this.product();
    for (let t = this.peek(); t && (t.v === '+' || t.v === '-'); t = this.peek()) {
      this.i++;
      a = { k: 'op', op: t.v, a, b: this.product() };
    }
    return a;
  }

  private product(): FNode {
    let a = this.unary();
    for (let t = this.peek(); t && (t.v === '*' || t.v === '/' || t.v === '@'); t = this.peek()) {
      this.i++;
      a = { k: 'op', op: t.v, a, b: this.unary() };
    }
    return a;
  }

  private unary(): FNode {
    const t = this.peek();
    if (t && (t.v === '-' || t.v === '+')) {
      this.i++;
      this.deeper();
      const a = this.unary();
      this.depth--;
      return t.v === '-' ? { k: 'neg', a } : a;
    }
    return this.power();
  }

  private power(): FNode {
    const a = this.atom();
    const t = this.peek();
    if (t && (t.v === '^' || t.v === '**')) {
      this.i++;
      this.deeper();
      const b = this.unary();
      this.depth--;
      return { k: 'op', op: '^', a, b };
    }
    return a;
  }

  private atom(): FNode {
    const t = this.take();
    if (t.kind === 'num') {
      const v = Number(t.v);
      if (!Number.isFinite(v)) throw new FormulaParseError({ code: 'formula_syntax', kind: 'number', pos: t.pos, what: t.v });
      return { k: 'num', v };
    }
    if (t.v === '(') {
      const node = this.expr();
      this.take(')');
      return node;
    }
    if (t.kind !== 'name') throw new FormulaParseError({ code: 'formula_syntax', kind: 'atom', pos: t.pos, what: t.v });
    const nxt = this.peek();
    if (nxt && nxt.v === '(') {
      if (!(t.v in FUNCTIONS)) throw new FormulaParseError({ code: 'formula_function', kind: 'notAllowed', pos: t.pos, what: t.v });
      this.i++;
      const args: FNode[] = [];
      if (this.peek() && this.peek()!.v !== ')') {
        args.push(this.expr());
        while (this.peek() && this.peek()!.v === ',') {
          this.i++;
          args.push(this.expr());
        }
      }
      this.take(')');
      if (args.length !== FUNCTIONS[t.v]) {
        throw new FormulaParseError({ code: 'formula_arity', kind: 'arity', pos: t.pos, what: t.v, n: FUNCTIONS[t.v], got: args.length });
      }
      return { k: 'call', f: t.v, args };
    }
    if (t.v === 'x') return { k: 'x' };
    if (t.v in CONSTS) return { k: 'const', name: t.v };
    if (t.v in FUNCTIONS) throw new FormulaParseError({ code: 'formula_function', kind: 'isFunction', pos: t.pos, what: t.v });
    if (this.coeffs.has(t.v) || this.weights.has(t.v)) {
      if (!this.used.includes(t.v)) this.used.push(t.v);
      return this.coeffs.has(t.v) ? { k: 'coef', name: t.v } : { k: 'w', name: t.v };
    }
    throw new FormulaParseError({ code: 'formula_name', kind: 'unknown', pos: t.pos, what: t.v });
  }
}

/** The names in a formula that are not x, pi, e or a function — the coefficients (and weights) it asks for, in order. */
export function namesIn(text: string): string[] {
  const out: string[] = [];
  let toks: Tok[];
  try {
    toks = tokens(text);
  } catch {
    return out;
  }
  toks.forEach((t, i) => {
    const call = toks[i + 1]?.v === '(';
    if (t.kind === 'name' && !call && t.v !== 'x' && !(t.v in CONSTS) && !(t.v in FUNCTIONS) && !out.includes(t.v)) out.push(t.v);
  });
  return out;
}

/** The coefficients as a layer keeps them, checked like the backend's read_coeffs. */
export function readCoeffs(raw: unknown): FormulaCoeff[] {
  if (raw === null || raw === undefined) return [];
  if (!Array.isArray(raw)) throw new FormulaParseError({ code: 'formula_coeff', kind: 'notList', pos: null });
  if (raw.length > MAX_COEFFS) throw new FormulaParseError({ code: 'formula_size', kind: 'many', pos: null, n: MAX_COEFFS });
  const seen = new Set<string>();
  return raw.map((c) => {
    const r = (c && typeof c === 'object' ? c : {}) as Record<string, unknown>;
    const name = String(r['name'] ?? '');
    if (!COEFF_NAME.test(name) || RESERVED.has(name)) throw new FormulaParseError({ code: 'formula_coeff', kind: 'badName', pos: null, what: name });
    if (seen.has(name)) throw new FormulaParseError({ code: 'formula_coeff', kind: 'twice', pos: null, what: name });
    seen.add(name);
    const num = (key: string, dflt: number | null): number | null => {
      const v = r[key] ?? dflt;
      if (v === null || v === undefined) return null;
      if (typeof v !== 'number' || !Number.isFinite(v)) {
        throw new FormulaParseError({ code: 'formula_coeff', kind: 'notNumber', pos: null, what: name, want: key });
      }
      return v;
    };
    const value = num('value', 0)!;
    const min = num('min', null);
    const max = num('max', null);
    if (min !== null && max !== null && min > max) throw new FormulaParseError({ code: 'formula_coeff', kind: 'range', pos: null, what: name });
    return { name, value, trainable: !!r['trainable'], min, max };
  });
}

/** Stage 32 — the weights as a layer keeps them, checked like the backend's read_weights. */
export function readWeights(raw: unknown, coeffs: readonly FormulaCoeff[] = []): FormulaWeight[] {
  if (raw === null || raw === undefined) return [];
  if (!Array.isArray(raw)) throw new FormulaParseError({ code: 'formula_weight', kind: 'wNotList', pos: null });
  if (raw.length > MAX_WEIGHTS) throw new FormulaParseError({ code: 'formula_size', kind: 'wMany', pos: null, n: MAX_WEIGHTS });
  const taken = new Set(coeffs.map((c) => c.name));
  return raw.map((w) => {
    if (!w || typeof w !== 'object' || Array.isArray(w)) throw new FormulaParseError({ code: 'formula_weight', kind: 'wNotObject', pos: null });
    const r = w as Record<string, unknown>;
    const name = String(r['name'] ?? '');
    if (!COEFF_NAME.test(name) || RESERVED.has(name)) throw new FormulaParseError({ code: 'formula_weight', kind: 'wBadName', pos: null, what: name });
    if (taken.has(name)) throw new FormulaParseError({ code: 'formula_weight', kind: 'wTaken', pos: null, what: name });
    taken.add(name);
    const shape = r['shape'];
    if (!Array.isArray(shape) || shape.length < 1 || shape.length > 2) {
      throw new FormulaParseError({ code: 'formula_weight', kind: 'wShape', pos: null, what: name });
    }
    const dims = shape.map((d) => {
      if (d === 'in' || d === 'out') return d;
      if (typeof d === 'number' && Number.isInteger(d) && d >= 1 && d <= MAX_WEIGHT_SIZE) return d;
      throw new FormulaParseError({ code: 'formula_weight', kind: 'wSize', pos: null, what: name, n: MAX_WEIGHT_SIZE });
    });
    const init = String(r['init'] ?? 'normal');
    if (!(INITS as readonly string[]).includes(init)) throw new FormulaParseError({ code: 'formula_weight', kind: 'wInit', pos: null, what: name });
    return { name, shape: dims as FormulaWeight['shape'], init: init as FormulaWeight['init'], trainable: r['trainable'] === undefined ? true : !!r['trainable'] };
  });
}

/** The formula's tree and the names it uses — coefficients and weights — in order of first use. */
export function parseFormula(
  text: string,
  coeffs: readonly FormulaCoeff[] = [],
  weights: readonly FormulaWeight[] = [],
): { tree: FNode; used: string[] } {
  if (text.length > MAX_FORMULA) throw new FormulaParseError({ code: 'formula_size', kind: 'long', pos: MAX_FORMULA, n: MAX_FORMULA });
  const p = new Parser(text, new Set(coeffs.map((c) => c.name)), new Set(weights.map((w) => w.name)));
  const tree = p.parse();
  return { tree, used: p.used };
}

export function usesX(n: FNode): boolean {
  switch (n.k) {
    case 'x':
      return true;
    case 'num':
    case 'const':
    case 'coef':
    case 'w':
      return false;
    case 'neg':
      return usesX(n.a);
    case 'op':
    case 'cmp':
      return usesX(n.a) || usesX(n.b);
    case 'call':
      return n.args.some(usesX);
  }
}

/** Stage 32 — every number on its own: no weight, no @, no mean / sum / var / norm. Only then is there an f(x) to draw
 * and a slope that a slope of its own can replace. */
export function isElementwise(n: FNode): boolean {
  switch (n.k) {
    case 'w':
      return false;
    case 'num':
    case 'const':
    case 'coef':
    case 'x':
      return true;
    case 'neg':
      return isElementwise(n.a);
    case 'op':
      return n.op !== '@' && isElementwise(n.a) && isElementwise(n.b);
    case 'cmp':
      return isElementwise(n.a) && isElementwise(n.b);
    case 'call':
      return !REDUCTIONS.has(n.f) && n.args.every(isElementwise);
  }
}

/** Stage 32 — a slope of its own: its tree (null: none, the true slope), like the backend's parse_grad. */
export function parseGrad(text: string, coeffs: readonly FormulaCoeff[], tree: FNode): FNode | null {
  if (!text.trim()) return null;
  if (!isElementwise(tree)) throw new FormulaParseError({ code: 'formula_grad_weights', kind: 'gradMixes', pos: null, field: 'grad' });
  const grad = parseFormula(text, coeffs).tree;
  if (!isElementwise(grad)) throw new FormulaParseError({ code: 'formula_grad_weights', kind: 'gradNotFlat', pos: null, field: 'grad' });
  return grad;
}

/** Stage 32 — a weight's sizes, with in and out put in. */
export function weightDims(w: FormulaWeight, inDim: number, outDim: number): number[] {
  return w.shape.map((d) => (d === 'in' ? inDim : d === 'out' ? outDim : d));
}

/** Stage 32 — what the formula gives for one example, by the backend's rules (shape_of): numbers combine element by
 * element when their sizes agree (or one is a single number, or one feature), a weight matrix multiplies a vector of
 * its width, a reduction gives one feature. Throws a formula_shape issue when they do not fit. */
export function shapeOf(tree: FNode, inDim: number, outDim: number, weights: readonly FormulaWeight[]): Kind {
  const byName = new Map(weights.map((w) => [w.name, w]));
  const fail = (kind: string, a?: Kind, b?: Kind, what?: string): never => {
    throw new FormulaParseError({ code: 'formula_shape', kind, pos: null, a, b, what });
  };
  const both = (a: Kind, b: Kind): Kind => {
    if (a.k === 'm' || b.k === 'm') return fail('mix', a, b);
    if (a.k === 's') return b;
    if (b.k === 's' || a.n === b.n || b.n === 1) return a;
    if (a.n === 1) return b;
    return fail('sizes', a, b);
  };
  const go = (n: FNode): Kind => {
    switch (n.k) {
      case 'num':
      case 'const':
      case 'coef':
        return { k: 's' };
      case 'x':
        return { k: 'v', n: inDim };
      case 'w': {
        const d = weightDims(byName.get(n.name)!, inDim, outDim);
        return d.length === 1 ? { k: 'v', n: d[0] } : { k: 'm', n: d[0], m: d[1] };
      }
      case 'neg':
        return go(n.a);
      case 'op':
        if (n.op === '@') {
          const a = go(n.a);
          const b = go(n.b);
          if (a.k === 'm' && b.k === 'v' && a.m === b.n && n.a.k === 'w') return { k: 'v', n: a.n };
          if (a.k === 'v' && b.k === 'm' && a.n === b.n && n.b.k === 'w') return { k: 'v', n: b.m };
          return fail('matmul', a, b);
        }
        return both(go(n.a), go(n.b));
      case 'cmp':
        return both(go(n.a), go(n.b));
      case 'call': {
        const args = n.args.map(go);
        if (REDUCTIONS.has(n.f)) {
          if (args[0].k !== 'v') return fail('reduce', args[0], undefined, n.f);
          return { k: 'v', n: 1 };
        }
        let out = args[0];
        for (const a of args.slice(1)) out = both(out, a);
        if (out.k === 'm') return fail('fnMatrix', out, undefined, n.f);
        return out;
      }
    }
  };
  const out = go(tree);
  if (out.k === 'm') return fail('outMatrix', out);
  return out;
}

/** a coefficient's value as the formula sees it: kept within its range */
export function effective(c: FormulaCoeff): number {
  let v = c.value;
  if (c.min !== null && c.min !== undefined) v = Math.max(v, c.min);
  if (c.max !== null && c.max !== undefined) v = Math.min(v, c.max);
  return v;
}

// ------------------------------------------------------------------ f and f' together (dual numbers)
/** f, its slope f', and whether it depends on x at all (torch only sends a gradient along such a path) */
interface Dual {
  v: number;
  d: number;
  dep: boolean;
}
const C = (v: number): Dual => ({ v, d: 0, dep: false });
/** an x-dependent result: each operand's slope times its local factor (multiplied always — 0 · NaN is NaN, as in
 * torch's backward); an operand that does not depend on x adds nothing */
function chain(v: number, parts: [Dual, number][]): Dual {
  let d = 0;
  let dep = false;
  for (const [a, f] of parts) {
    if (!a.dep) continue;
    d += a.d * f;
    dep = true;
  }
  return { v, d, dep };
}

/** erf to double precision: its series near 0, the continued fraction of erfc beyond (no Math.erf in JS) */
export function erf(x: number): number {
  if (Number.isNaN(x)) return NaN;
  const ax = Math.abs(x);
  if (ax < 2.5) {
    let term = x;
    let sum = x;
    const x2 = x * x;
    for (let n = 1; n < 200; n++) {
      term *= -x2 / n;
      const add = term / (2 * n + 1);
      sum += add;
      if (Math.abs(add) < 1e-17 * Math.abs(sum)) break;
    }
    return (2 / Math.sqrt(Math.PI)) * sum;
  }
  if (ax > 6) return Math.sign(x);
  // erfc(a) = exp(-a²) / √π · 1 / (a + (1/2) / (a + 1 / (a + (3/2) / (a + 2 / (a + …)))))
  let f = ax;
  for (let k = 60; k >= 1; k--) f = ax + k / 2 / f;
  const erfc = Math.exp(-ax * ax) / Math.sqrt(Math.PI) / f;
  return Math.sign(x) * (1 - erfc);
}

function sgn(v: number): number {
  return v > 0 ? 1 : v < 0 ? -1 : v === 0 ? 0 : NaN;
}

function powDual(a: Dual, b: Dual): Dual {
  const v = Math.pow(a.v, b.v);
  // torch: d/da = b · a^(b-1), 0 where b == 0; d/db = a^b · log a, 0 where a == 0 and b >= 0
  const fa = b.v === 0 ? 0 : b.v * Math.pow(a.v, b.v - 1);
  const fb = a.v === 0 && b.v >= 0 ? 0 : v * Math.log(a.v);
  return chain(v, [
    [a, fa],
    [b, fb],
  ]);
}

function minmax(a: Dual, b: Dual, max: boolean): Dual {
  const v = max ? Math.max(a.v, b.v) : Math.min(a.v, b.v);
  // torch.maximum / minimum: the gradient goes to the larger (smaller) one, half each when they are equal
  const winA = max ? a.v > b.v : a.v < b.v;
  const winB = max ? b.v > a.v : b.v < a.v;
  const fa = a.v === b.v ? 0.5 : winA ? 1 : 0;
  const fb = a.v === b.v ? 0.5 : winB ? 1 : 0;
  return chain(Number.isNaN(a.v) || Number.isNaN(b.v) ? NaN : v, [
    [a, fa],
    [b, fb],
  ]);
}

function callDual(f: string, args: Dual[]): Dual {
  const [a, b, c] = args;
  switch (f) {
    case 'exp': {
      const v = Math.exp(a.v);
      return chain(v, [[a, v]]);
    }
    case 'log':
      return chain(Math.log(a.v), [[a, 1 / a.v]]);
    case 'sqrt': {
      const v = Math.sqrt(a.v);
      return chain(v, [[a, 1 / (2 * v)]]);
    }
    case 'abs':
      return chain(Math.abs(a.v), [[a, sgn(a.v)]]);
    case 'sin':
      return chain(Math.sin(a.v), [[a, Math.cos(a.v)]]);
    case 'cos':
      return chain(Math.cos(a.v), [[a, -Math.sin(a.v)]]);
    case 'tan': {
      const v = Math.tan(a.v);
      return chain(v, [[a, 1 + v * v]]);
    }
    case 'tanh': {
      const v = Math.tanh(a.v);
      return chain(v, [[a, 1 - v * v]]);
    }
    case 'sinh':
      return chain(Math.sinh(a.v), [[a, Math.cosh(a.v)]]);
    case 'cosh':
      return chain(Math.cosh(a.v), [[a, Math.sinh(a.v)]]);
    case 'atan':
      return chain(Math.atan(a.v), [[a, 1 / (1 + a.v * a.v)]]);
    case 'asinh':
      return chain(Math.asinh(a.v), [[a, 1 / Math.sqrt(a.v * a.v + 1)]]);
    case 'sigmoid': {
      const v = 1 / (1 + Math.exp(-a.v));
      return chain(v, [[a, (1 - v) * v]]);
    }
    case 'relu':
      return chain(a.v > 0 ? a.v : Number.isNaN(a.v) ? NaN : 0, [[a, a.v > 0 ? 1 : 0]]);
    case 'softplus': {
      // torch's softplus (beta 1, threshold 20): x itself above 20
      if (a.v > 20) return chain(a.v, [[a, 1]]);
      const z = Math.exp(a.v);
      return chain(Math.log1p(z), [[a, z / (z + 1)]]);
    }
    case 'erf':
      return chain(erf(a.v), [[a, (2 / Math.sqrt(Math.PI)) * Math.exp(-a.v * a.v)]]);
    case 'sign':
      return C(sgn(a.v));
    case 'step':
      return C(a.v > 0 ? 1 : 0);
    case 'min':
      return minmax(a, b, false);
    case 'max':
      return minmax(a, b, true);
    case 'pow':
      return powDual(a, b);
    case 'clamp':
      return minmax(minmax(a, c, false), b, true); // torch.maximum(torch.minimum(x, high), low)
    case 'where': {
      const pick = a.v > 0;
      return chain(pick ? b.v : c.v, [
        [b, pick ? 1 : 0],
        [c, pick ? 0 : 1],
      ]);
    }
  }
  throw new Error(`not a function of one number: ${f}`);
}

function evalDual(n: FNode, x: number, env: Readonly<Record<string, number>>): Dual {
  switch (n.k) {
    case 'num':
      return C(n.v);
    case 'x':
      return { v: x, d: 1, dep: true };
    case 'const':
      return C(CONSTS[n.name]);
    case 'coef':
      return C(env[n.name]);
    case 'neg': {
      const a = evalDual(n.a, x, env);
      return chain(-a.v, [[a, -1]]);
    }
    case 'op': {
      const a = evalDual(n.a, x, env);
      const b = evalDual(n.b, x, env);
      switch (n.op) {
        case '+':
          return chain(a.v + b.v, [[a, 1], [b, 1]]);
        case '-':
          return chain(a.v - b.v, [[a, 1], [b, -1]]);
        case '*':
          return chain(a.v * b.v, [[a, b.v], [b, a.v]]);
        case '/':
          return chain(a.v / b.v, [[a, 1 / b.v], [b, -a.v / (b.v * b.v)]]);
        case '^':
          return powDual(a, b);
      }
      break;
    }
    case 'cmp': {
      const a = evalDual(n.a, x, env).v;
      const b = evalDual(n.b, x, env).v;
      const r = n.op === '<' ? a < b : n.op === '<=' ? a <= b : n.op === '>' ? a > b : a >= b;
      return C(r ? 1 : 0);
    }
    case 'call':
      return callDual(n.f, n.args.map((a) => evalDual(a, x, env)));
  }
  throw new Error('not a formula of one number'); // weights, @, reductions: no f(x) to draw
}

/** The coefficients' values the formula sees (each kept within its range). */
export function envOf(coeffs: readonly FormulaCoeff[]): Record<string, number> {
  return Object.fromEntries(coeffs.map((c) => [c.name, effective(c)]));
}

/** f(x) and f'(x) at one point. */
export function evalAt(tree: FNode, x: number, env: Readonly<Record<string, number>>): { y: number; dy: number } {
  const r = evalDual(tree, x, env);
  return { y: r.v, dy: r.d };
}

/** Stage 32 — a slope of its own at one point, as it is (not a number stays not a number: for the plot and the checks). */
export function slopeAt(grad: FNode, x: number, env: Readonly<Record<string, number>>): number {
  return evalDual(grad, x, env).v;
}

/** Stage 32 — the slope training gets from a slope of its own: not a number, or infinite, is no slope (torch.nan_to_num). */
export function trainSlope(s: number): number {
  return Number.isFinite(s) ? s : 0;
}

/** The grid torch.linspace makes: from both ends towards the middle. */
export function linspace(lo: number, hi: number, n: number): number[] {
  const step = (hi - lo) / (n - 1);
  const half = Math.floor(n / 2);
  return Array.from({ length: n }, (_, i) => (i < half ? lo + i * step : hi - (n - 1 - i) * step));
}

/** f and its slope over a grid — the true slope f', or s(x) under a slope of its own. */
export function curve(tree: FNode, coeffs: readonly FormulaCoeff[], lo = CHECK_LO, hi = CHECK_HI, n = CHECK_POINTS, grad: FNode | null = null) {
  const env = envOf(coeffs);
  const xs = linspace(lo, hi, n);
  const ys: number[] = [];
  const dys: number[] = [];
  for (const x of xs) {
    const r = evalDual(tree, x, env);
    ys.push(r.v);
    dys.push(grad ? slopeAt(grad, x, env) : r.d);
  }
  return { xs, ys, dys };
}

export type FormulaCheck =
  | { code: 'formula_no_x' }
  | { code: 'formula_nan'; at: number }
  | { code: 'formula_dead'; share: number }
  | { code: 'formula_explodes'; at: number; value: number };

const round4 = (v: number) => Math.round(v * 1e4) / 1e4;

/** What is worth knowing over x from -10 to 10, as the backend's checks: not a number or infinite somewhere, a
 * slope that vanishes over most of the range (a dead function), explosive growth — and no x at all. Under a slope of
 * its own, the slope looked at is s(x): the one training uses. */
export function checksOf(tree: FNode, coeffs: readonly FormulaCoeff[], grad: FNode | null = null): FormulaCheck[] {
  const out: FormulaCheck[] = [];
  if (!usesX(tree)) out.push({ code: 'formula_no_x' });
  const { xs, ys, dys } = curve(tree, coeffs, CHECK_LO, CHECK_HI, CHECK_POINTS, grad);
  let firstBad = -1;
  let ok = 0;
  let flat = 0;
  let big = -1;
  let bigAbs = 0;
  for (let i = 0; i < xs.length; i++) {
    const good = Number.isFinite(ys[i]) && Number.isFinite(dys[i]);
    if (!good) {
      if (firstBad < 0) firstBad = i;
      continue;
    }
    ok++;
    if (Math.abs(dys[i]) < DEAD_GRAD) flat++;
    if (Math.abs(ys[i]) > bigAbs) {
      bigAbs = Math.abs(ys[i]);
      big = i;
    }
  }
  if (firstBad >= 0) out.push({ code: 'formula_nan', at: round4(xs[firstBad]) });
  if (ok && flat / ok >= DEAD_SHARE) out.push({ code: 'formula_dead', share: Math.round((100 * flat) / ok) });
  if (big >= 0 && bigAbs > EXPLODES) out.push({ code: 'formula_explodes', at: round4(xs[big]), value: ys[big] });
  return out;
}

/** A formula read whole: its tree, the coefficients and weights, the slope of its own (null: none), the names it uses
 * and leaves unused — or what is wrong, and in which part. */
export function readFormula(
  text: string,
  coeffs: unknown,
  weights: unknown = [],
  gradText = '',
):
  | { tree: FNode; coeffs: FormulaCoeff[]; weights: FormulaWeight[]; grad: FNode | null; used: string[]; unused: string[] }
  | { issue: FormulaIssue } {
  let field: FormulaIssue['field'] = 'coeffs';
  try {
    const cs = readCoeffs(coeffs);
    field = 'weights';
    const ws = readWeights(weights, cs);
    field = 'formula';
    const { tree, used } = parseFormula(text, cs, ws);
    field = 'grad';
    const grad = parseGrad(gradText, cs, tree);
    const all = grad ? [...used, ...parseFormula(gradText, cs).used.filter((n) => !used.includes(n))] : used; // its slope's names too
    const names = [...cs.map((c) => c.name), ...ws.map((w) => w.name)];
    return { tree, coeffs: cs, weights: ws, grad, used: all, unused: names.filter((n) => !all.includes(n)) };
  } catch (e) {
    if (e instanceof FormulaParseError) return { issue: { ...e.issue, field: e.issue.field ?? field } };
    throw e;
  }
}

/** The coefficients a formula (and its slope of its own) asks for: the names they use that are not weights, those
 * already set keeping their values, new ones at 1. */
export function coeffsFor(text: string, have: readonly FormulaCoeff[], weightNames: readonly string[] = [], gradText = ''): FormulaCoeff[] {
  const all = [...namesIn(text), ...namesIn(gradText)].filter((n, i, a) => a.indexOf(n) === i);
  const names = all.filter((n) => COEFF_NAME.test(n) && !RESERVED.has(n) && !weightNames.includes(n)).slice(0, MAX_COEFFS);
  return names.map((n) => have.find((c) => c.name === n) ?? { name: n, value: 1, trainable: false, min: null, max: null });
}

// ------------------------------------------------------------------ My layers
const LIBRARY_KEY = 'mlc.myLayers';

/** Your layers kept in this browser (a blocked or damaged storage is an empty library, never an error). */
export function loadLibrary(storage: Pick<Storage, 'getItem'> | null = globalThis.localStorage ?? null): CustomLayer[] {
  try {
    const raw = storage?.getItem(LIBRARY_KEY);
    const list = raw ? (JSON.parse(raw) as unknown) : [];
    return Array.isArray(list) ? list.filter(isLayer) : [];
  } catch {
    return [];
  }
}

export function saveLibrary(layers: readonly CustomLayer[], storage: Pick<Storage, 'setItem'> | null = globalThis.localStorage ?? null): void {
  try {
    storage?.setItem(LIBRARY_KEY, JSON.stringify(layers));
  } catch {
    /* a full or blocked storage: the project still keeps them */
  }
}

/** A layer of yours: a formula (with its coefficients) or, Stage 32, a block — a chain of layers saved from the graph. */
export function isLayer(v: unknown): v is CustomLayer {
  const r = v as Record<string, unknown> | null;
  if (!r || typeof r['key'] !== 'string' || typeof r['name'] !== 'string') return false;
  if (r['kind'] === 'block') {
    return Array.isArray(r['layers']) && r['layers'].length > 0 && r['layers'].every((l) => !!l && typeof (l as { type?: unknown }).type === 'string');
  }
  return (r['kind'] === undefined || r['kind'] === 'formula') && typeof r['formula'] === 'string' && Array.isArray(r['coeffs']);
}

/** Two lists of layers as one: by key, the second one's version of a layer winning. */
export function mergeLayers(a: readonly CustomLayer[], b: readonly CustomLayer[]): CustomLayer[] {
  const out = new Map<string, CustomLayer>();
  for (const l of [...a, ...b]) out.set(l.key, l);
  return [...out.values()];
}

/** A key for a new layer of yours. */
export function newLayerKey(name: string, taken: ReadonlySet<string>): string {
  const base = (name.normalize('NFKD').replace(/[^A-Za-z0-9]+/g, '-').replace(/^-+|-+$/g, '').toLowerCase() || 'layer').slice(0, 30);
  let key = base;
  for (let i = 2; taken.has(key); i++) key = `${base}-${i}`;
  return key;
}

/** The node params a formula layer of yours gives a Formula node (Stage 32: with its slope, weights and output size). */
export function formulaParams(
  l: Pick<CustomLayer, 'name' | 'formula' | 'coeffs'> & Partial<Pick<CustomLayer, 'grad' | 'weights' | 'out'>>,
): Record<string, unknown> {
  const p: Record<string, unknown> = { name: l.name, formula: l.formula, coeffs: l.coeffs.map((c) => ({ ...c })) };
  if (l.grad?.trim()) p['grad'] = l.grad.trim();
  if (l.weights?.length) p['weights'] = l.weights.map((w) => ({ ...w, shape: [...w.shape] }));
  if (l.out) p['out'] = l.out;
  return p;
}

/** Stage 32 — the node params a block of yours gives a Repeat node: the chain once, under its name. */
export function blockParams(l: Pick<CustomLayer, 'name' | 'layers'>): Record<string, unknown> {
  return { repeat: 1, name: l.name, layers: (l.layers ?? []).map((x) => ({ type: x.type, params: structuredClone(x.params ?? {}) })) };
}

// ------------------------------------------------------------------ the library as a file (Stage 32)
export const LIBRARY_FORMAT = 'mlc-my-layers';
export const LIBRARY_VERSION = 1;

/** Your layers as a file to share: what it is, its version, the layers. */
export function libraryFile(layers: readonly CustomLayer[]): string {
  return JSON.stringify({ format: LIBRARY_FORMAT, version: LIBRARY_VERSION, layers }, null, 1);
}

/** Why a layer from a file was left out. */
export type SkipWhy = 'notLayer' | 'formula' | 'unknownType';

/** A library file read: its layers that can be used — a formula that reads, a block of known layer types — and the ones
 * left out with why; or why the file cannot be read at all (not JSON, not a library, made by a newer version). */
export function readLibraryFile(
  text: string,
  knownTypes: ReadonlySet<string>,
): { layers: CustomLayer[]; skipped: { name: string; why: SkipWhy }[] } | { error: 'notJson' | 'notLibrary' | 'newer'; version?: number } {
  let data: unknown;
  try {
    data = JSON.parse(text);
  } catch {
    return { error: 'notJson' };
  }
  const r = data as Record<string, unknown> | null;
  if (!r || typeof r !== 'object' || r['format'] !== LIBRARY_FORMAT || !Array.isArray(r['layers'])) return { error: 'notLibrary' };
  const version = Number(r['version']);
  if (!Number.isInteger(version) || version < 1) return { error: 'notLibrary' };
  if (version > LIBRARY_VERSION) return { error: 'newer', version };
  const layers: CustomLayer[] = [];
  const skipped: { name: string; why: SkipWhy }[] = [];
  for (const raw of r['layers'] as unknown[]) {
    const name = String((raw as Record<string, unknown> | null)?.['name'] ?? '?');
    if (!isLayer(raw)) {
      skipped.push({ name, why: 'notLayer' });
      continue;
    }
    if (raw.kind === 'block') {
      if (raw.layers!.some((l) => !knownTypes.has(l.type))) skipped.push({ name, why: 'unknownType' });
      else layers.push(raw);
      continue;
    }
    if ('issue' in readFormula(raw.formula, raw.coeffs, raw.weights ?? [], raw.grad ?? '')) skipped.push({ name, why: 'formula' });
    else layers.push(raw);
  }
  return { layers, skipped };
}

/** Layers from a file added to yours: one already there unchanged is not doubled; one whose key is taken by another
 * layer gets a key of its own. */
export function addLayers(have: readonly CustomLayer[], incoming: readonly CustomLayer[]): { layers: CustomLayer[]; added: number; same: number } {
  const out = [...have];
  const keys = new Set(have.map((l) => l.key));
  let added = 0;
  let same = 0;
  for (const l of incoming) {
    const twin = out.find((x) => x.key === l.key);
    if (twin && JSON.stringify(twin) === JSON.stringify(l)) {
      same++;
      continue;
    }
    const key = keys.has(l.key) ? newLayerKey(l.name, keys) : l.key;
    keys.add(key);
    out.push({ ...l, key });
    added++;
  }
  return { layers: out, added, same };
}

/**
 * Stage 36.2 — your own activation's formula, as the backend reads and checks it (mlconstructor/formula.py), for
 * the editor's own checks: the same grammar, the same errors (texts, codes, places, facts), the same shapes and the
 * same warnings — f(x) and its slope over x from -10 to 10 (the slope by the backward rules of torch's autograd), and
 * for a layer with weights the probe on random inputs, drawn as torch draws them (its CPU generator, mt19937).
 *
 * The editor's own reader (core/formula.ts, for the plot and the formula editor) has texts of its own; this one has
 * the backend's, word for word, in English and in Russian.
 */
import * as fx from './fx';
import { N_, plural, tr } from './i18n';
import { PyError, PyFloat, PyTuple, f, fixed, str, truthy, type PyVal } from './py';
import { GraphError, type GraphErrorInit, type Shape } from './shapes';
import type { Params } from './spec';

/** the longest formula, the deepest nesting, the most coefficients and weights */
export const MAX_FORMULA = 400;
export const MAX_DEPTH = 40;
export const MAX_COEFFS = 8;
export const MAX_WEIGHTS = 6;
/** a weight's sizes (each) and its numbers (all of them) */
export const MAX_WEIGHT_SIZE = 4096;
export const MAX_WEIGHT_NUMBERS = 1_000_000;
/** where the checks look at f: x from -10 to 10 */
export const CHECK_LO = -10.0;
export const CHECK_HI = 10.0;
export const CHECK_POINTS = 2001;
/** |f'| below this counts as no gradient; this share of the range without one is a dead function */
export const DEAD_GRAD = 1e-6;
export const DEAD_SHARE = 0.9;
/** |f| above this within the range is explosive growth */
export const EXPLODES = 1e4;

/** what a new formula layer starts as (layers/formula.py): swish with a learned sharpness */
export const DEFAULT_FORMULA = 'x * sigmoid(b * x)';
export const DEFAULT_COEFFS: readonly PyVal[] = [{ name: 'b', value: 1.0, trainable: true, min: 0.1, max: 5.0 }];

export const CONSTS: ReadonlyMap<string, number> = new Map([
  ['pi', Math.PI],
  ['e', Math.E],
]);
/** the allowed functions and how many arguments each takes (in the backend's order: its error lists them) */
export const FUNCTIONS: ReadonlyMap<string, number> = new Map([
  ['exp', 1], ['log', 1], ['sqrt', 1], ['abs', 1], ['sin', 1], ['cos', 1], ['tan', 1], ['tanh', 1], ['sinh', 1], ['cosh', 1],
  ['atan', 1], ['asinh', 1], ['sigmoid', 1], ['relu', 1], ['softplus', 1], ['erf', 1], ['sign', 1], ['step', 1],
  ['mean', 1], ['sum', 1], ['var', 1], ['norm', 1],
  ['min', 2], ['max', 2], ['pow', 2],
  ['clamp', 3], ['where', 3],
]);
/** Stage 32 — the functions over a vector of features (the last axis), each giving one number per example */
export const REDUCTIONS: ReadonlySet<string> = new Set(['mean', 'sum', 'var', 'norm']);
/** Stage 32 — how a weight starts */
export const INITS: readonly string[] = ['normal', 'zeros', 'ones'];
/** Python 3.12's keyword.kwlist and keyword.softkwlist (the backend's) */
const PY_KEYWORDS = [
  'False', 'None', 'True', 'and', 'as', 'assert', 'async', 'await', 'break', 'class', 'continue', 'def', 'del', 'elif',
  'else', 'except', 'finally', 'for', 'from', 'global', 'if', 'import', 'in', 'is', 'lambda', 'nonlocal', 'not', 'or',
  'pass', 'raise', 'return', 'try', 'while', 'with', 'yield', '_', 'case', 'match', 'type',
];
/** names a coefficient or a weight may not have */
export const RESERVED: ReadonlySet<string> = new Set([
  'x', 'self', 'torch', 'nn', 'math', 'F', ...CONSTS.keys(), ...FUNCTIONS.keys(), ...PY_KEYWORDS,
]);
export const NAME = /^[A-Za-z][A-Za-z0-9_]{0,15}$/;
const SPACE = ' \t\r\n';

/** A formula that cannot be read or used, with the place (`pos`, from 0) where it goes wrong. A GraphError — not a
 * ShapeError: no transform of a connection mends it. */
export class FormulaError extends GraphError {
  pos: number | null;

  constructor(message: string, code: string, pos: number | null = null, o: Omit<GraphErrorInit, 'code'> = {}) {
    const facts: { [k: string]: PyVal } = { ...(o.facts ?? {}) };
    if (pos !== null) facts['pos'] = pos;
    super(message, { ...o, code, facts });
    this.pos = pos;
  }
}

/** A coefficient: its value (fixed, or a start when learned) and the range it is kept in (null: no bound). */
export interface Coeff {
  readonly name: string;
  /** null only when the node gives "value": null (the backend keeps None, and torch refuses it later) */
  readonly value: number | null;
  readonly trainable: boolean;
  readonly min: number | null;
  readonly max: number | null;
}

/** Stage 32 — a weight: a vector [n] or a matrix [n, m], each size a number, in or out, and how it starts. */
export type Dim = number | 'in' | 'out';
export interface Weight {
  readonly name: string;
  readonly shape: readonly Dim[];
  readonly init: string;
  readonly trainable: boolean;
}

export function weightDims(w: Weight, inDim: number, outDim: number): number[] {
  return w.shape.map((d) => (d === 'in' ? inDim : d === 'out' ? outDim : d));
}

/** The formula's tree (the backend's tuples: ("num", v), ("x",), ("op", "+", a, b), ("call", "exp", (a,))…). */
export type FNode =
  | { readonly k: 'num'; readonly v: number }
  | { readonly k: 'x' }
  | { readonly k: 'const'; readonly name: string }
  | { readonly k: 'coef'; readonly name: string }
  | { readonly k: 'w'; readonly name: string }
  | { readonly k: 'neg'; readonly a: FNode }
  | { readonly k: 'op'; readonly op: string; readonly a: FNode; readonly b: FNode }
  | { readonly k: 'cmp'; readonly op: string; readonly a: FNode; readonly b: FNode }
  | { readonly k: 'call'; readonly f: string; readonly args: readonly FNode[] };

// --------------------------------------------------------------------------- //
// Reading (positions count characters as Python does: code points)
// --------------------------------------------------------------------------- //
interface Tok {
  kind: 'num' | 'name' | 'op';
  v: string;
  pos: number;
}

const isDigit = (c: string | undefined): boolean => c !== undefined && c.length === 1 && c >= '0' && c <= '9';
const isAlpha = (c: string | undefined): boolean =>
  c !== undefined && c.length === 1 && ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z'));
const isSpace = (c: string | undefined): boolean => c !== undefined && c.length === 1 && SPACE.includes(c);
const OPS1 = '-+*/^(),<>@';

function tokens(cps: readonly string[]): Tok[] {
  const out: Tok[] = [];
  const n = cps.length;
  let i = 0;
  while (i < n) {
    let j = i;
    while (j < n && isSpace(cps[j])) j++;
    if (j >= n) break; // only spaces are left
    const start = j;
    let kind: Tok['kind'];
    if (isDigit(cps[j]) || (cps[j] === '.' && isDigit(cps[j + 1]))) {
      if (isDigit(cps[j])) {
        while (isDigit(cps[j])) j++;
        if (cps[j] === '.') {
          j++;
          while (isDigit(cps[j])) j++;
        }
      } else {
        j++;
        while (isDigit(cps[j])) j++;
      }
      if (cps[j] === 'e' || cps[j] === 'E') {
        let k = j + 1;
        if (cps[k] === '+' || cps[k] === '-') k++;
        if (isDigit(cps[k])) {
          while (isDigit(cps[k])) k++;
          j = k;
        }
      }
      kind = 'num';
    } else if (isAlpha(cps[j]) || cps[j] === '_') {
      j++;
      while (isAlpha(cps[j]) || isDigit(cps[j]) || cps[j] === '_') j++;
      kind = 'name';
    } else if ((cps[j] === '*' && cps[j + 1] === '*') || ((cps[j] === '<' || cps[j] === '>') && cps[j + 1] === '=')) {
      j += 2;
      kind = 'op';
    } else if (cps[j].length === 1 && OPS1.includes(cps[j])) {
      j++;
      kind = 'op';
    } else {
      throw new FormulaError(tr('«{c}» cannot be in a formula (at {pos})', { c: cps[start], pos: start + 1 }), 'formula_syntax', start);
    }
    out.push({ kind, v: cps.slice(start, j).join(''), pos: start });
    i = j;
  }
  return out;
}

const CMP = new Set(['<', '<=', '>', '>=']);

class Parser {
  private i = 0;
  private depth = 0;
  readonly used: string[] = [];
  private readonly cps: string[];
  private readonly toks: Tok[];

  constructor(
    text: string,
    private readonly coeffs: ReadonlySet<string>,
    private readonly weights: ReadonlySet<string>,
  ) {
    this.cps = Array.from(text);
    this.toks = tokens(this.cps);
  }

  private peek(): Tok | null {
    return this.i < this.toks.length ? this.toks[this.i] : null;
  }

  private at(): number {
    const t = this.peek();
    if (t) return t.pos;
    let n = this.cps.length;
    while (n > 0 && isSpace(this.cps[n - 1])) n--;
    return n;
  }

  private take(value: string | null = null): Tok {
    const t = this.peek();
    if (t === null || (value !== null && t.v !== value)) {
      const what = t === null ? tr('the end') : `«${t.v}»`;
      const want = value ? `«${value}»` : tr('a number, x, a coefficient or a function');
      throw new FormulaError(tr('expected {want}, found {what} (at {pos})', { want, what, pos: this.at() + 1 }), 'formula_syntax', this.at());
    }
    this.i += 1;
    return t;
  }

  private deeper(): void {
    this.depth += 1;
    if (this.depth > MAX_DEPTH) throw new FormulaError(tr('the formula nests deeper than {n} levels', { n: MAX_DEPTH }), 'formula_size', this.at());
  }

  parse(): FNode {
    if (!this.toks.length) throw new FormulaError(tr('the formula is empty: write f(x), e.g. x * sigmoid(x)'), 'formula_syntax', 0);
    const node = this.expr();
    const t = this.peek();
    if (t !== null) {
      const hint = t.kind === 'name' && this.i && this.toks[this.i - 1].kind === 'num' ? tr(': write 2 * x, not 2x') : '';
      throw new FormulaError(tr('«{t}» does not continue the formula (at {pos}){hint}', { t: t.v, pos: t.pos + 1, hint }), 'formula_syntax', t.pos);
    }
    return node;
  }

  private expr(): FNode {
    this.deeper();
    let a = this.sum();
    const t = this.peek();
    if (t && CMP.has(t.v)) {
      this.i += 1;
      const b = this.sum();
      const nt = this.peek();
      if (nt && CMP.has(nt.v))
        throw new FormulaError(
          tr('one comparison at a time (at {pos}): write where(x > a, …) or (x > a) * (x < b)', { pos: nt.pos + 1 }),
          'formula_syntax',
          nt.pos,
        );
      a = { k: 'cmp', op: t.v, a, b };
    }
    this.depth -= 1;
    return a;
  }

  private sum(): FNode {
    let a = this.product();
    for (let t = this.peek(); t && (t.v === '+' || t.v === '-'); t = this.peek()) {
      this.i += 1;
      a = { k: 'op', op: t.v, a, b: this.product() };
    }
    return a;
  }

  private product(): FNode {
    let a = this.unary();
    for (let t = this.peek(); t && (t.v === '*' || t.v === '/' || t.v === '@'); t = this.peek()) {
      this.i += 1;
      a = { k: 'op', op: t.v, a, b: this.unary() };
    }
    return a;
  }

  private unary(): FNode {
    const t = this.peek();
    if (t && (t.v === '-' || t.v === '+')) {
      this.i += 1;
      this.deeper();
      const a = this.unary();
      this.depth -= 1;
      return t.v === '-' ? { k: 'neg', a } : a;
    }
    return this.power();
  }

  private power(): FNode {
    const a = this.atom();
    const t = this.peek();
    if (t && (t.v === '^' || t.v === '**')) {
      this.i += 1;
      this.deeper();
      const b = this.unary(); // right to left: 2^3^2 = 2^9; -x^2 = -(x^2); 2^-x
      this.depth -= 1;
      return { k: 'op', op: '^', a, b };
    }
    return a;
  }

  private atom(): FNode {
    const { kind, v: value, pos } = this.take();
    if (kind === 'num') {
      const v = Number(value);
      if (!Number.isFinite(v)) throw new FormulaError(tr('the number {v} is too large (at {pos})', { v: value, pos: pos + 1 }), 'formula_syntax', pos);
      return { k: 'num', v };
    }
    if (value === '(') {
      const node = this.expr();
      this.take(')');
      return node;
    }
    if (kind !== 'name')
      throw new FormulaError(
        tr('expected a number, x, a coefficient or a function, found «{t}» (at {pos})', { t: value, pos: pos + 1 }),
        'formula_syntax',
        pos,
      );
    const nxt = this.peek();
    if (nxt && nxt.v === '(') {
      const arity = FUNCTIONS.get(value);
      if (arity === undefined)
        throw new FormulaError(
          tr('«{f}» is not an allowed function (at {pos}); allowed: {allowed}', { f: value, pos: pos + 1, allowed: [...FUNCTIONS.keys()].join(', ') }),
          'formula_function',
          pos,
        );
      this.i += 1;
      const args: FNode[] = [];
      if (this.peek() && this.peek()!.v !== ')') {
        args.push(this.expr());
        while (this.peek() && this.peek()!.v === ',') {
          this.i += 1;
          args.push(this.expr());
        }
      }
      this.take(')');
      if (args.length !== arity)
        throw new FormulaError(
          tr('{f} takes {n} (at {pos}), not {got}', { f: value, n: argsText(arity), pos: pos + 1, got: args.length }),
          'formula_arity',
          pos,
        );
      return { k: 'call', f: value, args };
    }
    if (value === 'x') return { k: 'x' };
    if (CONSTS.has(value)) return { k: 'const', name: value };
    if (FUNCTIONS.has(value)) throw new FormulaError(tr('{f} is a function (at {pos}): write {f}(…)', { f: value, pos: pos + 1 }), 'formula_function', pos);
    if (this.coeffs.has(value) || this.weights.has(value)) {
      if (!this.used.includes(value)) this.used.push(value);
      return this.coeffs.has(value) ? { k: 'coef', name: value } : { k: 'w', name: value };
    }
    throw new FormulaError(
      tr('unknown name «{n}» (at {pos}): use x, a coefficient you add, pi or e', { n: value, pos: pos + 1 }),
      'formula_name',
      pos,
      { facts: { name: value } },
    );
  }
}

function argsText(n: number): string {
  const words: Record<number, string> = { 1: tr('one argument'), 2: tr('two arguments'), 3: tr('three arguments') };
  return words[n];
}

const WHAT: Readonly<Record<string, string>> = { value: N_('value'), min: N_('lower bound'), max: N_('upper bound') };

/** a dict, as JSON gives one (not a list, not a value) */
function isDict(v: PyVal): v is { readonly [k: string]: PyVal } {
  return v !== null && typeof v === 'object' && !Array.isArray(v) && !(v instanceof PyFloat) && !(v instanceof PyTuple);
}

/** dict.get(key, default): a key given as null stays null */
function get(d: { readonly [k: string]: PyVal }, key: string, def: PyVal): PyVal {
  return Object.prototype.hasOwnProperty.call(d, key) ? d[key] : def;
}

/** isinstance(v, (int, float)) and not a bool */
function isNumber(v: PyVal): boolean {
  return typeof v === 'number' || v instanceof PyFloat;
}

/** isinstance(v, int) and not a bool (JSON's whole numbers) */
function isInt(v: PyVal): v is number {
  return typeof v === 'number' && Number.isInteger(v);
}

const numberOf = (v: PyVal): number => (v instanceof PyFloat ? v.v : (v as number));

/** The coefficients as a formula node keeps them (a list of dicts), checked. */
export function readCoeffs(raw: PyVal): Coeff[] {
  if (raw === null || raw === undefined) return [];
  if (!Array.isArray(raw)) throw new FormulaError(tr('the coefficients must be a list'), 'formula_coeff');
  const items = raw as readonly PyVal[];
  if (items.length > MAX_COEFFS) throw new FormulaError(tr('at most {n} coefficients', { n: MAX_COEFFS }), 'formula_size');
  const out: Coeff[] = [];
  const seen = new Set<string>();
  for (const c of items) {
    if (!isDict(c)) throw new FormulaError(tr('a coefficient is a name with a value'), 'formula_coeff');
    const name = str(get(c, 'name', ''));
    if (!NAME.test(name) || RESERVED.has(name))
      throw new FormulaError(
        tr(
          '«{n}» cannot name a coefficient: a letter, then letters, digits or _, up to 16, and not x, pi, e, a function or a reserved word',
          { n: name },
        ),
        'formula_coeff',
        null,
        { facts: { name } },
      );
    if (seen.has(name)) throw new FormulaError(tr('the coefficient «{n}» is there twice', { n: name }), 'formula_coeff', null, { facts: { name } });
    seen.add(name);
    const num = (key: string, def: number | null): number | null => {
      const v = get(c, key, def);
      if (v === null || v === undefined) return null;
      if (typeof v === 'boolean' || !isNumber(v) || !Number.isFinite(numberOf(v)))
        throw new FormulaError(tr('the {what} of «{n}» must be a number', { what: tr(WHAT[key]), n: name }), 'formula_coeff', null, {
          facts: { name },
        });
      return numberOf(v);
    };
    const value = num('value', 0.0);
    const lo = num('min', null);
    const hi = num('max', null);
    if (lo !== null && hi !== null && lo > hi)
      throw new FormulaError(tr('the range of «{n}» runs from {lo} down to {hi}: swap them', { n: name, lo: f(lo), hi: f(hi) }), 'formula_coeff', null, {
        facts: { name },
      });
    out.push({ name, value, trainable: truthy(get(c, 'trainable', false)), min: lo, max: hi });
  }
  return out;
}

/** Stage 32 — the weights as a formula node keeps them (a list of dicts), checked: a name of its own, a vector or a
 * matrix whose sizes are numbers, in or out, and a start. */
export function readWeights(raw: PyVal, coeffs: readonly Coeff[] | null = null): Weight[] {
  if (raw === null || raw === undefined) return [];
  if (!Array.isArray(raw)) throw new FormulaError(tr('the weights must be a list'), 'formula_weight');
  const items = raw as readonly PyVal[];
  if (items.length > MAX_WEIGHTS) throw new FormulaError(tr('at most {n} weights', { n: MAX_WEIGHTS }), 'formula_size');
  const taken = new Set((coeffs ?? []).map((c) => c.name));
  const out: Weight[] = [];
  for (const w of items) {
    if (!isDict(w)) throw new FormulaError(tr('a weight is a name with a shape'), 'formula_weight');
    const name = str(get(w, 'name', ''));
    if (!NAME.test(name) || RESERVED.has(name))
      throw new FormulaError(
        tr('«{n}» cannot name a weight: a letter, then letters, digits or _, up to 16, and not x, pi, e, a function or a reserved word', { n: name }),
        'formula_weight',
        null,
        { facts: { name } },
      );
    if (taken.has(name))
      throw new FormulaError(tr('«{n}» is already a coefficient or a weight: give the weight a name of its own', { n: name }), 'formula_weight', null, {
        facts: { name },
      });
    taken.add(name);
    const shape = get(w, 'shape', null);
    const dimsIn = Array.isArray(shape) ? (shape as readonly PyVal[]) : shape instanceof PyTuple ? shape.items : null;
    if (dimsIn === null || (dimsIn.length !== 1 && dimsIn.length !== 2))
      throw new FormulaError(tr('the weight «{n}» is a vector [n] or a matrix [n, m]', { n: name }), 'formula_weight', null, { facts: { name } });
    const dims: Dim[] = [];
    for (const d of dimsIn) {
      if (d === 'in' || d === 'out') dims.push(d);
      else if (isInt(d) && d >= 1 && d <= MAX_WEIGHT_SIZE) dims.push(d);
      else
        throw new FormulaError(
          tr("a size of the weight «{n}» is a whole number from 1 to {m}, in (the input's features) or out (the layer's output)", {
            n: name,
            m: MAX_WEIGHT_SIZE,
          }),
          'formula_weight',
          null,
          { facts: { name } },
        );
    }
    const init = str(get(w, 'init', 'normal'));
    if (!INITS.includes(init))
      throw new FormulaError(tr('the weight «{n}» starts random (normal), at zeros or at ones', { n: name }), 'formula_weight', null, {
        facts: { name },
      });
    out.push({ name, shape: dims, init, trainable: truthy(get(w, 'trainable', true)) });
  }
  return out;
}

/** The formula's tree and the names it uses — coefficients and weights — in order of first use. */
export function parse(text: PyVal, coeffs: readonly Coeff[] | null = null, weights: readonly Weight[] | null = null): { tree: FNode; used: string[] } {
  if (typeof text !== 'string') throw new FormulaError(tr('the formula must be text'), 'formula_syntax', 0);
  if (Array.from(text).length > MAX_FORMULA)
    throw new FormulaError(tr('the formula is longer than {n} characters', { n: MAX_FORMULA }), 'formula_size', MAX_FORMULA);
  const p = new Parser(text, new Set((coeffs ?? []).map((c) => c.name)), new Set((weights ?? []).map((w) => w.name)));
  const tree = p.parse();
  return { tree, used: p.used };
}

export function usesX(node: FNode): boolean {
  switch (node.k) {
    case 'x':
      return true;
    case 'num':
    case 'const':
    case 'coef':
    case 'w':
      return false;
    case 'neg':
      return usesX(node.a);
    case 'op':
    case 'cmp':
      return usesX(node.a) || usesX(node.b);
    case 'call':
      return node.args.some(usesX);
  }
}

/** Stage 32 — the formula works on every number alone: no weight, no @, no mean/sum/var/norm. */
export function isElementwise(node: FNode): boolean {
  switch (node.k) {
    case 'w':
      return false;
    case 'num':
    case 'const':
    case 'coef':
    case 'x':
      return true;
    case 'neg':
      return isElementwise(node.a);
    case 'op':
    case 'cmp':
      return node.op !== '@' && isElementwise(node.a) && isElementwise(node.b);
    case 'call':
      return !REDUCTIONS.has(node.f) && node.args.every(isElementwise);
  }
}

/** Python's str.isspace() characters: what str.strip() takes away */
const PY_BLANK = /^[\t\n\x0b\x0c\r\x1c-\x1f \x85\xa0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000]*$/;

/** Stage 32 — a slope of its own: s(x) of x and the same coefficients, element by element (null: none — the true
 * slope). Only an element-wise f has one slope per number to replace. */
export function parseGrad(text: PyVal, coeffs: readonly Coeff[], tree: FNode): FNode | null {
  if (text === null || text === undefined || (typeof text === 'string' && PY_BLANK.test(text))) return null;
  if (!isElementwise(tree))
    throw new FormulaError(
      tr(
        "a slope of its own replaces f'(x) number by number; this formula mixes the numbers (weights, @, mean, sum, var, norm), so it has none to replace",
      ),
      'formula_grad_weights',
    );
  const grad = parse(text, coeffs).tree;
  if (!isElementwise(grad))
    throw new FormulaError(
      tr('a slope of its own is a formula of x and the coefficients, number by number: no weights, @, mean, sum, var or norm'),
      'formula_grad_weights',
    );
  return grad;
}

// --------------------------------------------------------------------------- //
// Shapes (Stage 32)
// --------------------------------------------------------------------------- //
/** What a formula gives for one example: a single number, n features (the last axis) or a matrix (a weight). */
export type Kind = { readonly k: 's' } | { readonly k: 'v'; readonly n: number } | { readonly k: 'm'; readonly n: number; readonly m: number };

function desc(k: Kind): string {
  if (k.k === 's') return tr('a single number');
  if (k.k === 'v') return plural(Math.trunc(k.n), 'feature');
  return tr('a {n} × {m} matrix', { n: k.n, m: k.m });
}

/** shape_of: numbers combine element by element when their sizes agree (or one is a single number, or one feature),
 * a weight matrix multiplies a vector of its width, the reductions give one feature. */
export function shapeOf(node: FNode, inDim: number, outDim: number, weights: readonly Weight[]): Kind {
  const byName = new Map(weights.map((w) => [w.name, w]));
  const both = (a: Kind, b: Kind): Kind => {
    if (a.k === 'm' || b.k === 'm')
      throw new FormulaError(
        tr('a matrix only multiplies a vector, with @ — {a} and {b} cannot combine number by number', { a: desc(a), b: desc(b) }),
        'formula_shape',
      );
    if (a.k === 's') return b;
    if (b.k === 's' || a.n === b.n || b.n === 1) return a;
    if (a.n === 1) return b;
    throw new FormulaError(
      tr('the sizes do not fit: {a} and {b} combine number by number only when they agree', { a: desc(a), b: desc(b) }),
      'formula_shape',
    );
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
      case 'cmp': {
        if (n.k === 'op' && n.op === '@') {
          const a = go(n.a);
          const b = go(n.b);
          if (a.k === 'm' && b.k === 'v' && a.m === b.n && n.a.k === 'w') return { k: 'v', n: a.n };
          if (a.k === 'v' && b.k === 'm' && a.n === b.n && n.b.k === 'w') return { k: 'v', n: b.m };
          throw new FormulaError(
            tr('@ multiplies a weight matrix and a vector of its width (W @ x); {a} @ {b} do not fit', { a: desc(a), b: desc(b) }),
            'formula_shape',
          );
        }
        const a = go(n.a);
        return both(a, go(n.b));
      }
      case 'call': {
        const args = n.args.map(go);
        if (REDUCTIONS.has(n.f)) {
          if (args[0].k !== 'v')
            throw new FormulaError(tr('{f}(…) runs over the features of a vector, not over {a}', { f: n.f, a: desc(args[0]) }), 'formula_shape');
          return { k: 'v', n: 1 };
        }
        let out = args[0];
        for (const a of args.slice(1)) out = both(out, a);
        if (out.k === 'm')
          throw new FormulaError(tr('a matrix only multiplies a vector, with @ — {f}(…) cannot take {a}', { f: n.f, a: desc(out) }), 'formula_shape');
        return out;
      }
    }
  };
  const out = go(node);
  if (out.k === 'm')
    throw new FormulaError(tr('the formula gives {a}: a layer gives features — multiply the matrix by a vector, W @ x', { a: desc(out) }), 'formula_shape');
  return out;
}

export function weightNumbers(weights: readonly Weight[], inDim: number, outDim: number): number {
  return weights.reduce((s, w) => s + weightDims(w, inDim, outDim).reduce((a, b) => a * b, 1), 0);
}

// --------------------------------------------------------------------------- //
// The numbers, as torch computes them in float64
// --------------------------------------------------------------------------- //
/** std::pow's special cases (pow(1, y) = 1, pow(-1, ±inf) = 1, pow(x, 0) = 1), where Math.pow differs */
function cpow(a: number, b: number): number {
  if (a === 1 || b === 0) return 1;
  if (a === -1 && (b === Infinity || b === -Infinity)) return 1;
  return Math.pow(a, b);
}
/** torch.maximum / minimum: not a number when either is */
const tmax = (a: number, b: number): number => (Number.isNaN(a) || Number.isNaN(b) ? NaN : a < b ? b : a);
const tmin = (a: number, b: number): number => (Number.isNaN(a) || Number.isNaN(b) ? NaN : b < a ? b : a);
/** torch.sign (0 for not a number) */
const tsign = (a: number): number => (a > 0 ? 1 : a < 0 ? -1 : 0);

const F64 = new Float64Array(1);
const U32 = new Uint32Array(F64.buffer);
const LITTLE = new Uint8Array(new Uint16Array([1]).buffer)[0] === 1;
const HI = LITTLE ? 1 : 0;
const LO = LITTLE ? 0 : 1;
function highWord(x: number): number {
  F64[0] = x;
  return U32[HI] | 0;
}
function withLowWordZero(x: number): number {
  F64[0] = x;
  U32[LO] = 0;
  return F64[0];
}

/** erf to the last bit, as the C library computes it (fdlibm's s_erf.c) */
export function erf(x: number): number {
  const hx = highWord(x);
  const ix = hx & 0x7fffffff;
  if (ix >= 0x7ff00000) return Number.isNaN(x) ? NaN : x > 0 ? 1 : -1;
  if (ix < 0x3feb0000) {
    // |x| < 0.84375
    if (ix < 0x3e300000) {
      if (ix < 0x00800000) return 0.125 * (8.0 * x + 1.02703333676410069053e00 * x);
      return x + 1.28379167095512586316e-1 * x;
    }
    const z = x * x;
    const r = 1.28379167095512558561e-1 + z * (-3.25042107247001499370e-1 + z * (-2.84817495755985104766e-2 + z * (-5.77027029648944159157e-3 + z * -2.37630166566501626084e-5)));
    const s = 1 + z * (3.97917223959155352819e-1 + z * (6.50222499887672944485e-2 + z * (5.08130628187576562776e-3 + z * (1.32494738004321644526e-4 + z * -3.96022827877536812320e-6))));
    return x + x * (r / s);
  }
  if (ix < 0x3ff40000) {
    // 0.84375 <= |x| < 1.25
    const s = Math.abs(x) - 1;
    const P = -2.36211856075265944077e-3 + s * (4.14856118683748331666e-1 + s * (-3.72207876035701323847e-1 + s * (3.18346619901161753674e-1 + s * (-1.10894694282396677476e-1 + s * (3.54783043256182359371e-2 + s * -2.16637559486879084300e-3)))));
    const Q = 1 + s * (1.06420880400844228286e-1 + s * (5.40397917702171048937e-1 + s * (7.18286544141962662868e-2 + s * (1.26171219808761642112e-1 + s * (1.36370839120290507362e-2 + s * 1.19844998467991074170e-2)))));
    const erx = 8.45062911510467529297e-1;
    return hx >= 0 ? erx + P / Q : -erx - P / Q;
  }
  if (ix >= 0x40180000) return hx >= 0 ? 1 - 1e-300 : 1e-300 - 1; // |x| >= 6
  const ax = Math.abs(x);
  const s = 1 / (ax * ax);
  let R: number;
  let S: number;
  if (ix < 0x4006db6e) {
    // |x| < 1/0.35
    R = -9.86494403484714822705e-3 + s * (-6.93858572707181764372e-1 + s * (-1.05586262253232909814e1 + s * (-6.23753324503260060396e1 + s * (-1.62396669462573470355e2 + s * (-1.84605092906711035994e2 + s * (-8.12874355063065934246e1 + s * -9.81432934416914548592e0))))));
    S = 1 + s * (1.96512716674392571292e1 + s * (1.37657754143519042600e2 + s * (4.34565877475229228821e2 + s * (6.45387271733267880336e2 + s * (4.29008140027567833386e2 + s * (1.08635005541779435134e2 + s * (6.57024977031928170135e0 + s * -6.04244152148580987438e-2)))))));
  } else {
    R = -9.86494292470009928597e-3 + s * (-7.99283237680523006574e-1 + s * (-1.77579549177547519889e1 + s * (-1.60636384855821916062e2 + s * (-6.37566443368389627722e2 + s * (-1.02509513161107724954e3 + s * -4.83519191608651397019e2)))));
    S = 1 + s * (3.03380607434824582924e1 + s * (3.25792512996573918826e2 + s * (1.53672958608443695994e3 + s * (3.19985821950859553908e3 + s * (2.55305040643316442583e3 + s * (4.74528541206955367215e2 + s * -2.24409524465858183362e1))))));
  }
  const z = withLowWordZero(ax);
  const r = Math.exp(-z * z - 0.5625) * Math.exp((z - ax) * (z + ax) + R / S);
  return hx >= 0 ? 1 - r / ax : r / ax - 1;
}

/** One of the allowed functions of one number, as torch computes it. */
function unary(fn: string, a: number): number {
  switch (fn) {
    case 'exp':
      return Math.exp(a);
    case 'log':
      return Math.log(a);
    case 'sqrt':
      return Math.sqrt(a);
    case 'abs':
      return Math.abs(a);
    case 'sin':
      return Math.sin(a);
    case 'cos':
      return Math.cos(a);
    case 'tan':
      return Math.tan(a);
    case 'tanh':
      return Math.tanh(a);
    case 'sinh':
      return Math.sinh(a);
    case 'cosh':
      return Math.cosh(a);
    case 'atan':
      return Math.atan(a);
    case 'asinh':
      return Math.asinh(a);
    case 'sigmoid':
      return 1 / (1 + Math.exp(-a));
    case 'relu':
      return Number.isNaN(a) ? NaN : a > 0 ? a : 0;
    case 'softplus':
      return a > 20 ? a : Math.log1p(Math.exp(a)); // beta 1, threshold 20
    case 'erf':
      return erf(a);
    case 'sign':
      return tsign(a);
    case 'step':
      return a > 0 ? 1 : 0;
  }
  throw new PyError('KeyError', str(fn));
}

function binary(op: string, a: number, b: number): number {
  switch (op) {
    case '+':
      return a + b;
    case '-':
      return a - b;
    case '*':
      return a * b;
    case '/':
      return a / b;
    case '^':
    case 'pow':
      return cpow(a, b);
    case '<':
      return a < b ? 1 : 0;
    case '<=':
      return a <= b ? 1 : 0;
    case '>':
      return a > b ? 1 : 0;
    case '>=':
      return a >= b ? 1 : 0;
    case 'min':
      return tmin(a, b);
    case 'max':
      return tmax(a, b);
  }
  throw new PyError('KeyError', str(op));
}

/** A coefficient's value as the formula sees it (kept in its range), as a float64 tensor holds it. */
function effective(c: Coeff): number {
  let v: number | null = c.value;
  if (c.min !== null) {
    if (v === null) throw new PyError('TypeError', "'>' not supported between instances of 'float' and 'NoneType'");
    v = c.min > v ? c.min : v;
  }
  if (c.max !== null) {
    if (v === null) throw new PyError('TypeError', "'<' not supported between instances of 'float' and 'NoneType'");
    v = c.max < v ? c.max : v;
  }
  if (v === null) throw new PyError('TypeError', 'must be real number, not NoneType');
  return v;
}

function envOf(coeffs: readonly Coeff[]): Map<string, number> {
  return new Map(coeffs.map((c) => [c.name, effective(c)]));
}

// --------------------------------------------------------------------------- //
// f and its slope over the grid: values, and the backward pass as torch's autograd runs it
// --------------------------------------------------------------------------- //
/** torch.linspace(lo, hi, n, dtype=float64) on the CPU, to the last bit (checked against torch 2.6: all 2001 points
 * of the checks' grid): from both ends towards the middle. */
export function linspace(lo: number, hi: number, n: number): Float64Array {
  const out = new Float64Array(n);
  if (n === 1) {
    out[0] = lo;
    return out;
  }
  const step = (hi - lo) / (n - 1);
  const half = Math.floor(n / 2);
  for (let i = 0; i < n; i++) out[i] = i < half ? lo + step * i : hi - step * (n - i - 1);
  return out;
}

type Val = number | Float64Array;
const at = (v: Val, i: number): number => (typeof v === 'number' ? v : v[i]);

/** a value of the forward pass: whether it needs a gradient, and the edges back to its inputs that do */
interface GNode {
  v: Val;
  rg: boolean;
  isX: boolean;
  edges: { to: GNode; grad: (g: Float64Array) => Float64Array }[];
}

class Grid {
  constructor(
    readonly xs: Float64Array,
    readonly env: ReadonlyMap<string, number>,
  ) {}

  private map(fn: (i: number) => number): Float64Array {
    const n = this.xs.length;
    const o = new Float64Array(n);
    for (let i = 0; i < n; i++) o[i] = fn(i);
    return o;
  }

  private lift(args: readonly Val[], fn: (...v: number[]) => number): Val {
    if (args.every((a) => typeof a === 'number')) return fn(...(args as number[]));
    return this.map((i) => fn(...args.map((a) => at(a, i))));
  }

  private node(v: Val, inputs: readonly GNode[], grads: readonly ((g: Float64Array) => Float64Array)[], differentiable = true): GNode {
    const edges: GNode['edges'] = [];
    if (differentiable) inputs.forEach((inp, i) => inp.rg && edges.push({ to: inp, grad: grads[i] }));
    return { v, rg: edges.length > 0, isX: false, edges };
  }

  /** the tree on the grid: its values, and the backward edges of every value that depends on x (as autograd records
   * them; a slope of its own only reads the values) */
  run(n: FNode): GNode {
    const C = (v: number): GNode => ({ v, rg: false, isX: false, edges: [] });
    switch (n.k) {
      case 'num':
        return C(n.v);
      case 'x':
        return { v: this.xs, rg: true, isX: true, edges: [] };
      case 'const':
        return C(CONSTS.get(n.name)!);
      case 'coef': {
        const v = this.env.get(n.name);
        if (v === undefined) throw new PyError('KeyError', str(n.name));
        return C(v);
      }
      case 'w':
        throw new PyError('KeyError', str(n.name)); // only an element-wise formula comes here
      case 'neg': {
        const a = this.run(n.a);
        return this.node(this.lift([a.v], (u) => -u), [a], [(g) => this.map((i) => -g[i])]);
      }
      case 'op': {
        const a = this.run(n.a);
        const b = this.run(n.b);
        const av = a.v;
        const bv = b.v;
        switch (n.op) {
          case '+':
            return this.node(this.lift([av, bv], (u, w) => u + w), [a, b], [(g) => g, (g) => g]);
          case '-':
            return this.node(this.lift([av, bv], (u, w) => u - w), [a, b], [(g) => g, (g) => this.map((i) => -g[i])]);
          case '*':
            return this.node(this.lift([av, bv], (u, w) => u * w), [a, b], [(g) => this.map((i) => g[i] * at(bv, i)), (g) => this.map((i) => g[i] * at(av, i))]);
          case '/':
            return this.node(this.lift([av, bv], (u, w) => u / w), [a, b], [
              (g) => this.map((i) => g[i] / at(bv, i)),
              (g) => this.map((i) => -g[i] * (at(av, i) / at(bv, i) / at(bv, i))),
            ]);
          case '^':
            return this.pow(a, b);
        }
        throw new PyError('RuntimeError', `${n.op} is not an element-wise operation`);
      }
      case 'cmp': {
        const a = this.run(n.a);
        const b = this.run(n.b);
        return this.node(this.lift([a.v, b.v], (u, w) => binary(n.op, u, w)), [], [], false);
      }
      case 'call':
        return this.call(n.f, n.args.map((x) => this.run(x)));
    }
  }

  /** torch.pow(a, b): d/da = b·a^(b-1), 0 where b == 0; d/db = a^b·log a, 0 where a == 0 and b >= 0 */
  private pow(a: GNode, b: GNode): GNode {
    const av = a.v;
    const bv = b.v;
    const y = this.lift([av, bv], cpow);
    return this.node(y, [a, b], [
      (g) => this.map((i) => (at(bv, i) === 0 ? 0 : g[i] * (at(bv, i) * cpow(at(av, i), at(bv, i) - 1)))),
      (g) => this.map((i) => g[i] * (at(av, i) === 0 && at(bv, i) >= 0 ? 0 : at(y, i) * Math.log(at(av, i)))),
    ]);
  }

  /** torch.maximum / minimum: the gradient to the larger (smaller) one, half each where they are equal */
  private minmax(a: GNode, b: GNode, max: boolean): GNode {
    const av = a.v;
    const bv = b.v;
    const share = (g: Float64Array, i: number, lose: boolean) => {
      const u = at(av, i);
      const w = at(bv, i);
      return lose ? 0 : u === w ? g[i] / 2 : g[i];
    };
    return this.node(this.lift([av, bv], max ? tmax : tmin), [a, b], [
      (g) => this.map((i) => share(g, i, max ? at(av, i) < at(bv, i) : at(av, i) > at(bv, i))),
      (g) => this.map((i) => share(g, i, max ? at(av, i) > at(bv, i) : at(av, i) < at(bv, i))),
    ]);
  }

  private call(fn: string, args: GNode[]): GNode {
    const [a, b, c] = args;
    const av = a.v;
    switch (fn) {
      case 'min':
        return this.minmax(a, b, false);
      case 'max':
        return this.minmax(a, b, true);
      case 'pow':
        return this.pow(a, b);
      case 'clamp':
        return this.minmax(this.minmax(a, c, false), b, true); // torch.maximum(torch.minimum(x, high), low)
      case 'where': {
        const cond = this.lift([av], (u) => (u > 0 ? 1 : 0));
        const bv = b.v;
        const cv = c.v;
        return this.node(this.lift([cond, bv, cv], (k, u, w) => (k ? u : w)), [b, c], [
          (g) => this.map((i) => (at(cond, i) ? g[i] : 0)),
          (g) => this.map((i) => (at(cond, i) ? 0 : g[i])),
        ]);
      }
      case 'step':
        return this.node(this.lift([av], (u) => (u > 0 ? 1 : 0)), [], [], false);
    }
    const y = this.lift([av], (u) => unary(fn, u));
    const local = (i: number, g: number): number => {
      const u = at(av, i);
      const r = at(y, i);
      switch (fn) {
        case 'exp':
          return g * r;
        case 'log':
          return g / u;
        case 'sqrt':
          return g / (2 * r);
        case 'abs':
          return g * tsign(u);
        case 'sin':
          return g * Math.cos(u);
        case 'cos':
          return g * -Math.sin(u);
        case 'tan':
          return g * (1 + r * r);
        case 'tanh':
          return g * (1 - r * r);
        case 'sinh':
          return g * Math.cosh(u);
        case 'cosh':
          return g * Math.sinh(u);
        case 'atan':
          return g / (u * u + 1);
        case 'asinh':
          return g * (1 / Math.sqrt(u * u + 1));
        case 'sigmoid':
          return g * (1 - r) * r;
        case 'relu':
          return r <= 0 ? 0 : g; // threshold_backward on the result
        case 'softplus': {
          const z = Math.exp(u);
          return u > 20 ? g : (g * z) / (z + 1);
        }
        case 'erf':
          return ((2.0 / Math.sqrt(Math.PI)) * Math.exp(-(u * u))) * g;
        case 'sign':
          return 0; // zeros_like(grad)
      }
      throw new PyError('KeyError', str(fn));
    };
    return this.node(y, [a], [(g) => this.map((i) => local(i, g[i]))]);
  }
}

/** The gradient torch's engine leaves at x for y.sum(): each node's inputs in order, x's share added as it arrives,
 * the inputs' own branches last created first (the engine runs the latest node first). */
function backward(root: GNode, n: number): Float64Array {
  let acc: Float64Array | null = null;
  const add = (g: Float64Array) => {
    if (acc === null) acc = Float64Array.from(g);
    else for (let i = 0; i < n; i++) acc[i] = acc[i] + g[i];
  };
  const go = (node: GNode, g: Float64Array): void => {
    const grads = node.edges.map((e) => e.grad(g));
    node.edges.forEach((e, i) => e.to.isX && add(grads[i]));
    for (let i = node.edges.length - 1; i >= 0; i--) if (!node.edges[i].to.isX) go(node.edges[i].to, grads[i]);
  };
  const ones = new Float64Array(n).fill(1);
  if (root.isX) add(ones);
  else go(root, ones);
  return acc ?? new Float64Array(n);
}

/** _fit: a single number spread over the grid */
function fit(v: Val, n: number): Float64Array {
  return typeof v === 'number' ? new Float64Array(n).fill(v) : v;
}

/** f and the slope training uses over the grid (s(x) under a slope of its own, else f' by autograd), and the true
 * slope f' — curve() / _curve() of the backend, in float64 as there. */
export function curve(
  node: FNode,
  coeffs: readonly Coeff[],
  lo = CHECK_LO,
  hi = CHECK_HI,
  points = CHECK_POINTS,
  grad: FNode | null = null,
): { xs: Float64Array; ys: Float64Array; dys: Float64Array; auto: Float64Array } {
  const xs = linspace(lo, hi, points);
  const grid = new Grid(xs, envOf(coeffs));
  const y = grid.run(node);
  const auto = y.rg ? backward(y, points) : new Float64Array(points);
  const used = grad === null ? auto : fit(grid.run(grad).v, points);
  return { xs, ys: fit(y.v, points), dys: used, auto };
}

/** Python's round(x, 4) of a grid point */
const round4 = (x: number): number => Number(fixed(x, 4));

/** Python's round(x): the nearest whole number, an exact half to the even one */
function roundHalfEven(x: number): number {
  const fl = Math.floor(x);
  const d = x - fl;
  if (d > 0.5) return fl + 1;
  if (d < 0.5) return fl;
  return fl % 2 === 0 ? fl : fl + 1;
}

/** What a check found: its code and what its words need (Python's ("formula_dead", {"share": 100})). */
export interface Found {
  code: string;
  probe?: boolean;
  at?: number;
  share?: number;
  value?: number;
}

/** checks(): what is worth knowing about f over x from -10 to 10 — not a number or infinite somewhere, a gradient that
 * vanishes over most of the range (a dead function), explosive growth. Under a slope of its own the slope looked at
 * is s(x). Only for an element-wise formula. */
export function checks(node: FNode, coeffs: readonly Coeff[], grad: FNode | null = null): Found[] {
  const { xs, ys, dys } = curve(node, coeffs, CHECK_LO, CHECK_HI, CHECK_POINTS, grad);
  const n = xs.length;
  const out: Found[] = [];
  const bad = new Uint8Array(n);
  let firstBad = -1;
  for (let i = 0; i < n; i++) {
    if (!(Number.isFinite(ys[i]) && Number.isFinite(dys[i]))) {
      bad[i] = 1;
      if (firstBad < 0) firstBad = i;
    }
  }
  if (firstBad >= 0) out.push({ code: 'formula_nan', at: round4(xs[firstBad]) });
  let ok = 0;
  let flat = 0;
  for (let i = 0; i < n; i++) {
    if (bad[i]) continue;
    ok++;
    if (Math.abs(dys[i]) < DEAD_GRAD) flat++;
  }
  if (ok) {
    const dead = flat / ok;
    if (dead >= DEAD_SHARE) out.push({ code: 'formula_dead', share: roundHalfEven(100 * dead) });
    let best = 0;
    for (let i = 1; i < n; i++) if ((bad[i] ? 0 : Math.abs(ys[i])) > (bad[best] ? 0 : Math.abs(ys[best]))) best = i;
    const mag = bad[best] ? 0 : Math.abs(ys[best]);
    if (mag > EXPLODES) out.push({ code: 'formula_explodes', at: round4(xs[best]), value: ys[best] });
  }
  return out;
}

// --------------------------------------------------------------------------- //
// The probe (Stage 32): a layer that mixes its features, on random inputs drawn as torch draws them
// --------------------------------------------------------------------------- //
/** torch's CPU generator: mt19937 (at::mt19937, seeded as torch.manual_seed seeds it) */
class MT19937 {
  private readonly s = new Uint32Array(624);
  private left = 1;
  private next = 0;

  constructor(seed: number) {
    this.s[0] = seed >>> 0;
    for (let j = 1; j < 624; j++) {
      const p = this.s[j - 1] ^ (this.s[j - 1] >>> 30);
      this.s[j] = (Math.imul(1812433253, p) + j) >>> 0;
    }
  }

  private twist(u: number, v: number): number {
    return ((((u & 0x80000000) | (v & 0x7fffffff)) >>> 1) ^ (v & 1 ? 0x9908b0df : 0)) >>> 0;
  }

  private nextState(): void {
    const s = this.s;
    this.left = 624;
    this.next = 0;
    let p = 0;
    for (let j = 624 - 397 + 1; --j; p++) s[p] = s[p + 397] ^ this.twist(s[p], s[p + 1]);
    for (let j = 397; --j; p++) s[p] = s[p + 397 - 624] ^ this.twist(s[p], s[p + 1]);
    s[p] = s[p + 397 - 624] ^ this.twist(s[p], s[0]);
  }

  u32(): number {
    if (--this.left === 0) this.nextState();
    let y = this.s[this.next++];
    y ^= y >>> 11;
    y ^= (y << 7) & 0x9d2c5680;
    y ^= (y << 15) & 0xefc60000;
    y ^= y >>> 18;
    return y >>> 0;
  }
}

// float32 arithmetic of torch's AVX2 normal_ (aten/src/ATen/native/cpu/avx_mathfun.h: Cephes' log and sincos)
const fr = Math.fround;
const F32 = new Float32Array(1);
const I32 = new Int32Array(F32.buffer);
function bitsOf(x: number): number {
  F32[0] = x;
  return I32[0];
}
function fromBits(b: number): number {
  I32[0] = b;
  return F32[0];
}
const MIN_NORM_POS = fromBits(0x00800000);
const HALF_BITS = bitsOf(0.5);
const SQRTHF = fr(0.707106781186547524);
const LOG_P = [7.0376836292e-2, -1.1514610310e-1, 1.1676998740e-1, -1.2420140846e-1, 1.4249322787e-1, -1.6668057665e-1, 2.0000714765e-1, -2.4999993993e-1, 3.3333331174e-1].map(fr);
const LOG_Q1 = fr(-2.12194440e-4);
const LOG_Q2 = fr(0.693359375);
const FOPI = fr(1.27323954473516);
const MINUS_DP = [-0.78515625, -2.4187564849853515625e-4, -3.77489497744594108e-8].map(fr);
const SIN_P = [-1.9515295891e-4, 8.3321608736e-3, -1.6666654611e-1].map(fr);
const COS_P = [2.443315711809948e-5, -1.388731625493765e-3, 4.166664568298827e-2].map(fr);
const TWO_PI_F = fr(2.0 * Math.PI);

/** log256_ps for one float (NaN for x <= 0) */
function logAvx(x0: number): number {
  const invalid = x0 <= 0;
  let x = x0 > MIN_NORM_POS ? x0 : MIN_NORM_POS;
  const imm0 = (bitsOf(x) >>> 23) - 0x7f;
  x = fromBits((bitsOf(x) & ~0x7f800000) | HALF_BITS);
  let e = fr(imm0 + 1);
  const mask = x < SQRTHF;
  const tmp = mask ? x : 0;
  x = fr(x - 1);
  e = fr(e - (mask ? 1 : 0));
  x = fr(x + tmp);
  const z = fr(x * x);
  let y = LOG_P[0];
  for (let k = 1; k < LOG_P.length; k++) y = fr(fr(y * x) + LOG_P[k]);
  y = fr(y * x);
  y = fr(y * z);
  y = fr(y + fr(e * LOG_Q1));
  y = fr(y - fr(z * 0.5));
  x = fr(x + y);
  x = fr(x + fr(e * LOG_Q2));
  return invalid ? NaN : x;
}

/** sincos256_ps for one float: [sin, cos] */
function sincosAvx(x0: number): [number, number] {
  const signSin0 = bitsOf(x0) & 0x80000000;
  let x = Math.abs(x0);
  let j = Math.trunc(fr(x * FOPI)) | 0;
  j = (j + 1) & ~1;
  const y = fr(j);
  const swapSin = (j & 4) << 29;
  const polyMask = (j & 2) === 0;
  x = fr(x + fr(y * MINUS_DP[0]));
  x = fr(x + fr(y * MINUS_DP[1]));
  x = fr(x + fr(y * MINUS_DP[2]));
  const signCos = (~(j - 2) & 4) << 29;
  const signSin = signSin0 ^ swapSin;
  const z = fr(x * x);
  let yc = COS_P[0];
  yc = fr(fr(yc * z) + COS_P[1]);
  yc = fr(fr(yc * z) + COS_P[2]);
  yc = fr(yc * z);
  yc = fr(yc * z);
  yc = fr(yc - fr(z * 0.5));
  yc = fr(yc + 1);
  let ys = SIN_P[0];
  ys = fr(fr(ys * z) + SIN_P[1]);
  ys = fr(fr(ys * z) + SIN_P[2]);
  ys = fr(ys * z);
  ys = fr(ys * x);
  ys = fr(ys + x);
  const s = polyMask ? ys : yc;
  const c = polyMask ? yc : ys;
  return [fromBits(bitsOf(s) ^ signSin), fromBits(bitsOf(c) ^ signCos)];
}

/** torch.Generator().manual_seed(seed) / torch.manual_seed(seed): the engine and its cached second normal sample */
export class TorchGenerator {
  private readonly mt: MT19937;
  private nextNormal: number | null = null;

  constructor(seed: number) {
    this.mt = new MT19937(seed);
  }

  /** uniform_real_distribution<double>(0, 1): 53 bits of random64() */
  uniform64(): number {
    const hi = this.mt.u32();
    const lo = this.mt.u32();
    return ((hi & 0x1fffff) * 4294967296 + lo) / 9007199254740992;
  }

  /** uniform_real_distribution<float>(0, 1): 24 bits of random() */
  uniform32(): number {
    return (this.mt.u32() & 0xffffff) / 16777216;
  }

  /** normal_distribution<double>(0, 1): Box–Muller, its second sample kept for the next call */
  normal(): number {
    if (this.nextNormal !== null) {
      const r = this.nextNormal;
      this.nextNormal = null;
      return r;
    }
    const u1 = this.uniform64();
    const u2 = this.uniform64();
    const r = Math.sqrt(-2.0 * Math.log1p(-u2));
    const theta = 2.0 * Math.PI * u1;
    this.nextNormal = r * Math.sin(theta);
    return r * Math.cos(theta);
  }

  /** torch.randn(size, dtype=float64): uniforms first, then Box–Muller over 16 at a time (the last 16 drawn anew) */
  randn64(size: number): Float64Array {
    if (size < 16) return Float64Array.from({ length: size }, () => this.normal());
    const d = new Float64Array(size);
    for (let i = 0; i < size; i++) d[i] = this.uniform64();
    const fill16 = (o: number) => {
      for (let j = 0; j < 8; j++) {
        const u1 = 1 - d[o + j];
        const u2 = d[o + j + 8];
        const radius = Math.sqrt(-2 * Math.log(u1));
        const theta = 2.0 * Math.PI * u2;
        d[o + j] = radius * Math.cos(theta);
        d[o + j + 8] = radius * Math.sin(theta);
      }
    };
    for (let i = 0; i < size - 15; i += 16) fill16(i);
    if (size % 16 !== 0) {
      for (let i = 0; i < 16; i++) d[size - 16 + i] = this.uniform64();
      fill16(size - 16);
    }
    return d;
  }

  /** torch.randn(size) in float32 (the default dtype): below 16 numbers one by one in double, else the AVX2 kernel
   * (normal_fill_16_AVX2: uniforms first, Box–Muller in float over 16 at a time, Cephes' log and sincos) */
  randn32(size: number): Float64Array {
    if (size < 16) return Float64Array.from({ length: size }, () => fr(this.normal()));
    const d = new Float64Array(size);
    for (let i = 0; i < size; i++) d[i] = this.uniform32();
    const fill16 = (o: number) => {
      for (let j = 0; j < 8; j++) {
        const u1 = fr(1 - d[o + j]);
        const u2 = d[o + j + 8];
        const radius = fr(Math.sqrt(fr(-2 * logAvx(u1))));
        const [s, c] = sincosAvx(fr(TWO_PI_F * u2));
        d[o + j] = fr(radius * c);
        d[o + j + 8] = fr(radius * s);
      }
    };
    for (let i = 0; i < size - 15; i += 16) fill16(i);
    if (size % 16 !== 0) {
      for (let i = 0; i < 16; i++) d[size - 16 + i] = this.uniform32();
      fill16(size - 16);
    }
    return d;
  }
}

/** A tensor of the probe: a single number, a vector or a matrix (row by row) */
interface Tn {
  shape: number[];
  data: Float64Array;
}

const scalarTn = (v: number): Tn => ({ shape: [], data: Float64Array.of(v) });

function broadcastShapes(shapes: readonly number[][]): number[] {
  const n = Math.max(...shapes.map((s) => s.length));
  const out: number[] = [];
  for (let k = 0; k < n; k++) {
    let d = 1;
    for (const s of shapes) {
      const i = s.length - n + k;
      const v = i >= 0 ? s[i] : 1;
      if (v === 1) continue;
      if (d === 1) d = v;
      else if (d !== v)
        throw new PyError('RuntimeError', `The size of tensor a (${d}) must match the size of tensor b (${v}) at non-singleton dimension ${k}`);
    }
    out.push(d);
  }
  return out;
}

/** the element of `t` that lands at flat index `i` of `shape` (broadcast) */
function reader(t: Tn, shape: readonly number[]): (i: number) => number {
  if (t.shape.length === 0) return () => t.data[0];
  const r = shape.length;
  const cols = r === 2 ? shape[1] : 1;
  const tRows = t.shape.length === 2 ? t.shape[0] : 1;
  const tCols = t.shape[t.shape.length - 1];
  return (i) => {
    const row = r === 2 ? Math.floor(i / cols) : 0;
    const col = r === 2 ? i % cols : i;
    const tr_ = tRows === 1 ? 0 : row;
    const tc = tCols === 1 ? 0 : col;
    return t.data[tr_ * tCols + tc];
  };
}

function elementwise(args: readonly Tn[], fn: (...v: number[]) => number): Tn {
  const shape = broadcastShapes(args.map((a) => a.shape));
  const size = shape.reduce((a, b) => a * b, 1);
  const rd = args.map((a) => reader(a, shape));
  const data = new Float64Array(size);
  for (let i = 0; i < size; i++) data[i] = fn(...rd.map((r) => r(i)));
  return { shape, data };
}

function transpose(t: Tn): Tn {
  const [p, q] = t.shape;
  const data = new Float64Array(p * q);
  for (let i = 0; i < p; i++) for (let j = 0; j < q; j++) data[j * p + i] = t.data[i * q + j];
  return { shape: [q, p], data };
}

/** torch.matmul for vectors and matrices */
function matmul(a: Tn, b: Tn): Tn {
  const ra = a.shape.length;
  const rb = b.shape.length;
  if (ra === 0 || rb === 0)
    throw new PyError('RuntimeError', `both arguments to matmul need to be at least 1D, but they are ${ra}D and ${rb}D`);
  const A = ra === 1 ? { rows: 1, k: a.shape[0] } : { rows: a.shape[0], k: a.shape[1] };
  const B = rb === 1 ? { k: b.shape[0], cols: 1 } : { k: b.shape[0], cols: b.shape[1] };
  if (A.k !== B.k) {
    if (ra === 1 && rb === 1)
      throw new PyError(
        'RuntimeError',
        `inconsistent tensor size, expected tensor [${A.k}] and src [${B.k}] to have the same number of elements, but got ${A.k} and ${B.k} elements respectively`,
      );
    throw new PyError('RuntimeError', `mat1 and mat2 shapes cannot be multiplied (${A.rows}x${A.k} and ${B.k}x${B.cols})`);
  }
  const data = new Float64Array(A.rows * B.cols);
  for (let i = 0; i < A.rows; i++)
    for (let j = 0; j < B.cols; j++) {
      let s = 0;
      for (let k = 0; k < A.k; k++) s += a.data[i * A.k + k] * b.data[k * B.cols + j];
      data[i * B.cols + j] = s;
    }
  const shape = ra === 1 && rb === 1 ? [] : ra === 1 ? [B.cols] : rb === 1 ? [A.rows] : [A.rows, B.cols];
  return { shape, data };
}

/** mean / sum / var / norm over the last axis, keepdim (a single number stays one) */
function reduce(fn: string, t: Tn): Tn {
  if (t.shape.length === 0) {
    const v = t.data[0];
    return scalarTn(fn === 'var' ? 0 : fn === 'norm' ? Math.abs(v) : v);
  }
  const cols = t.shape[t.shape.length - 1];
  const rows = t.shape.length === 2 ? t.shape[0] : 1;
  const data = new Float64Array(rows);
  for (let r = 0; r < rows; r++) {
    const row = t.data.subarray(r * cols, (r + 1) * cols);
    let s = 0;
    for (const v of row) s += fn === 'norm' ? v * v : v;
    if (fn === 'sum') data[r] = s;
    else if (fn === 'mean') data[r] = s / cols;
    else if (fn === 'norm') data[r] = Math.sqrt(s);
    else {
      const m = s / cols;
      let q = 0;
      for (const v of row) q += (v - m) * (v - m);
      data[r] = q / cols;
    }
  }
  return { shape: t.shape.length === 2 ? [rows, 1] : [1], data };
}

/** _ev on tensors (the probe: no gradient), with torch's broadcasting and matmul */
function evTensor(node: FNode, x: Tn, env: ReadonlyMap<string, Tn>): Tn {
  const ev = (n: FNode): Tn => {
    switch (n.k) {
      case 'num':
        return scalarTn(n.v);
      case 'x':
        return x;
      case 'const':
        return scalarTn(CONSTS.get(n.name)!);
      case 'coef':
      case 'w': {
        const v = env.get(n.name);
        if (v === undefined) throw new PyError('KeyError', str(n.name));
        return v;
      }
      case 'neg':
        return elementwise([ev(n.a)], (u) => -u);
      case 'op': {
        const a = ev(n.a);
        const b = ev(n.b);
        if (n.op === '@') return n.a.k === 'w' && a.shape.length === 2 ? matmul(b, transpose(a)) : matmul(a, b);
        return elementwise([a, b], (u, w) => binary(n.op, u, w));
      }
      case 'cmp': {
        const a = ev(n.a);
        const b = ev(n.b);
        return elementwise([a, b], (u, w) => binary(n.op, u, w));
      }
      case 'call': {
        const args = n.args.map(ev);
        const [a, b, c] = args;
        switch (n.f) {
          case 'min':
          case 'max':
          case 'pow':
            return elementwise([a, b], (u, w) => binary(n.f, u, w));
          case 'clamp':
            return elementwise([elementwise([a, c], tmin), b], tmax);
          case 'where':
            return elementwise([elementwise([a], (u) => (u > 0 ? 1 : 0)), b, c], (k, u, w) => (k ? u : w));
          case 'mean':
          case 'sum':
          case 'var':
          case 'norm':
            return reduce(n.f, a);
        }
        return elementwise([a], (u) => unary(n.f, u));
      }
    }
  };
  return ev(node);
}

/** probe(): on random inputs (and its weights as they start), an output that is not a number or that grows
 * explosively — for a layer that mixes its features. The inputs and the weights are torch's own random numbers:
 * torch.randn(16, in, generator seeded 32, float64), the weights by torch.manual_seed(32) in float32. */
export function probe(node: FNode, coeffs: readonly Coeff[], weights: readonly Weight[], inDim: number, outDim: number): Found[] {
  if (inDim < 0) throw new PyError('RuntimeError', `Trying to create tensor with negative dimension ${inDim}: [16, ${inDim}]`);
  const x: Tn = { shape: [16, inDim], data: new TorchGenerator(32).randn64(16 * inDim) };
  const env = new Map<string, Tn>();
  for (const [k, v] of envOf(coeffs)) env.set(k, scalarTn(v));
  const gen = new TorchGenerator(32);
  for (const w of weights) {
    const dims = weightDims(w, inDim, outDim);
    const bad = dims.find((d) => d < 0);
    if (bad !== undefined) throw new PyError('RuntimeError', `Trying to create tensor with negative dimension ${bad}: [${dims.join(', ')}]`);
    const size = dims.reduce((a, b) => a * b, 1);
    let data: Float64Array;
    if (w.init === 'zeros') data = new Float64Array(size);
    else if (w.init === 'ones') data = new Float64Array(size).fill(1);
    else {
      const div = Math.fround(Math.sqrt(dims[dims.length - 1]));
      data = gen.randn32(size).map((v) => Math.fround(v / div));
    }
    env.set(w.name, { shape: dims, data });
  }
  const y = evTensor(node, x, env);
  const out: Found[] = [];
  if (!y.data.every((v) => Number.isFinite(v))) out.push({ code: 'formula_nan', probe: true });
  else {
    let big = 0;
    for (const v of y.data) big = Math.max(big, Math.abs(v));
    if (big > EXPLODES) out.push({ code: 'formula_explodes', probe: true, value: big });
  }
  return out;
}

/** The checks in words: [code, message]. */
export function checkMessages(found: readonly Found[]): [string, string][] {
  const out: [string, string][] = [];
  for (const fd of found) {
    const code = fd.code;
    if (fd.probe) {
      if (code === 'formula_nan')
        out.push([
          code,
          tr(
            'On random inputs the layer gives numbers that are not numbers or infinite: a log or a square root of a negative number, or a division by zero. Training would break there.',
          ),
        ]);
      else
        out.push([
          code,
          tr('On random inputs the layer reaches {value:.3g}: numbers this big make training unstable (explosive growth).', { value: f(fd.value!) }),
        ]);
    } else if (code === 'formula_nan')
      out.push([
        code,
        tr(
          'f(x) or its slope is not a number or infinite at x = {at}: a log or a square root of a negative number, or a division by zero. Training would break there.',
          { at: f(fd.at!) },
        ),
      ]);
    else if (code === 'formula_dead')
      out.push([
        code,
        tr('The slope is zero on {share}% of x from -10 to 10: there the network gets no gradient and stops learning (a dead function).', {
          share: fd.share!,
        }),
      ]);
    else
      out.push([
        code,
        tr('f(x) reaches {value:.3g} at x = {at}: numbers this big make training unstable (explosive growth).', { value: f(fd.value!), at: f(fd.at!) }),
      ]);
  }
  return out;
}

// --------------------------------------------------------------------------- //
// For the diagnosis: the warnings of one Formula node (diagnostics.py, _lint, Stage 31/32)
// --------------------------------------------------------------------------- //
/** What the lint finds about one Formula node, in words: [code, message] pairs. `predShape` is the output shape of
 * the node's only input (plan.out_shapes of its single predecessor; null when it has none, several, or no shape): a
 * layer with weights is probed only when it is known. A formula that cannot be read finds nothing here (the build
 * tells it as an error); a TypeError (a coefficient whose value is null) is thrown, as the backend's is. */
export function formulaFindings(params: Params, predShape: Shape | null | undefined): [string, string][] {
  const p = (name: string, def: PyVal): PyVal => (Object.prototype.hasOwnProperty.call(params, name) ? params[name] : def);
  let found: Found[];
  try {
    const coeffs = readCoeffs(p('coeffs', DEFAULT_COEFFS));
    const weights = readWeights(p('weights', []), coeffs);
    const { tree } = parse(p('formula', DEFAULT_FORMULA), coeffs, weights);
    const grad = parseGrad(p('grad', ''), coeffs, tree);
    if (isElementwise(tree)) found = checks(tree, coeffs, grad);
    else {
      if (!predShape || !predShape.length) return [];
      const size = p('out', 0);
      const inDim = Math.trunc(predShape[predShape.length - 1]);
      const outDim = isInt(size) && size > 0 ? size : inDim;
      found = probe(tree, coeffs, weights, inDim, outDim);
    }
  } catch (e) {
    if (e instanceof GraphError) return [];
    if (e instanceof PyError && ['KeyError', 'IndexError', 'ValueError', 'RuntimeError'].includes(e.pyType)) return [];
    throw e;
  }
  return checkMessages(found);
}

/** The lint's warnings for one Formula node, as _lint's warn() makes them: “id”: message, at the node, on its
 * formula, with the fix that opens the formula editor. */
export function formulaWarnings(nodeId: string, params: Params, predShape: Shape | null | undefined): GraphError[] {
  return formulaFindings(params, predShape).map(
    ([code, message]) =>
      new GraphError(`“${nodeId}”: ` + message, {
        code,
        node_id: nodeId,
        param: 'formula',
        fixes: [fx.ui('edit_formula', tr('Open the formula editor'))],
      }),
  );
}

/**
 * Stage 36.2 — Python's way of writing values, for the editor's own checks (core/offline).
 *
 * The site on the store has no server: the editor works out shapes and problems itself, and its texts must
 * be the backend's, word for word (the Russian table is the backend's, keyed by the English text). The
 * backend writes values with Python's str(), repr() and format(); this file does the same for the values the
 * checks meet: whole numbers and floats (Python tells 1 from 1.0, JavaScript does not: a float that must be
 * written as one is wrapped in {@link PyFloat}), strings, lists, tuples, dicts, None and booleans. The errors
 * Python's int() and float() raise on a bad setting are written as Python writes them too.
 */

/** A float whose value happens to be whole (Python writes 2.0, not 2). Other numbers tell their kind by value. */
export class PyFloat {
  constructor(readonly v: number) {}
}

/** A tuple (Python writes (1, 2), and (1,) for one item). */
export class PyTuple {
  constructor(readonly items: readonly PyVal[]) {}
}

export type PyVal =
  | number
  | string
  | boolean
  | null
  | undefined
  | PyFloat
  | PyTuple
  | readonly PyVal[]
  | { readonly [k: string]: PyVal };

export const f = (v: number): PyFloat => new PyFloat(v);
export const tuple = (items: readonly PyVal[]): PyTuple => new PyTuple(items);

/** The number inside a value, whatever its kind (a PyFloat, a number or a boolean). */
export function num(v: PyVal): number {
  if (v instanceof PyFloat) return v.v;
  if (typeof v === 'boolean') return v ? 1 : 0;
  return v as number;
}

/** An error as Python raises it: its type (ValueError, TypeError, KeyError…) and its message. */
export class PyError extends Error {
  constructor(
    readonly pyType: string,
    message: string,
  ) {
    super(message);
  }
}

// --------------------------------------------------------------------------- //
// repr and str
// --------------------------------------------------------------------------- //
function isFloat(v: PyVal): boolean {
  return v instanceof PyFloat || (typeof v === 'number' && !Number.isInteger(v));
}

/** Python's repr of a float: the shortest digits that read back the same, fixed from 1e-4 to below 1e16. */
export function floatRepr(x: number): string {
  if (Number.isNaN(x)) return 'nan';
  if (!Number.isFinite(x)) return x > 0 ? 'inf' : '-inf';
  if (x === 0) return Object.is(x, -0) ? '-0.0' : '0.0';
  const sign = x < 0 ? '-' : '';
  const [mant, e] = Math.abs(x).toExponential().split('e');
  const exp = Number(e);
  const digits = mant.replace('.', '');
  if (exp >= -4 && exp < 16) return sign + fixedFromDigits(digits, exp, true);
  const m = digits.length > 1 ? `${digits[0]}.${digits.slice(1)}` : digits;
  return `${sign}${m}e${exp < 0 ? '-' : '+'}${String(Math.abs(exp)).padStart(2, '0')}`;
}

/** Digits d1d2d3… with the first at 10^exp, written without an exponent ("1.0" when keepPoint and whole). */
function fixedFromDigits(digits: string, exp: number, keepPoint: boolean): string {
  let int: string;
  let frac: string;
  if (exp >= 0) {
    const padded = digits.length <= exp + 1 ? digits + '0'.repeat(exp + 1 - digits.length) : digits;
    int = padded.slice(0, exp + 1);
    frac = padded.slice(exp + 1);
  } else {
    int = '0';
    frac = '0'.repeat(-exp - 1) + digits;
  }
  frac = frac.replace(/0+$/, '');
  if (!frac) return keepPoint ? `${int}.0` : int;
  return `${int}.${frac}`;
}

const PRINTABLE_NOT = /[\p{C}\p{Z}]/u;

/** Python's repr of a string: single quotes (double when it holds a single quote and no double one). */
export function strRepr(s: string): string {
  const q = s.includes("'") && !s.includes('"') ? '"' : "'";
  let out = q;
  for (const ch of s) {
    if (ch === '\\') out += '\\\\';
    else if (ch === q) out += '\\' + q;
    else if (ch === '\n') out += '\\n';
    else if (ch === '\r') out += '\\r';
    else if (ch === '\t') out += '\\t';
    else if (ch !== ' ' && PRINTABLE_NOT.test(ch)) {
      const c = ch.codePointAt(0)!;
      if (c < 0x100) out += '\\x' + c.toString(16).padStart(2, '0');
      else if (c < 0x10000) out += '\\u' + c.toString(16).padStart(4, '0');
      else out += '\\U' + c.toString(16).padStart(8, '0');
    } else out += ch;
  }
  return out + q;
}

export function repr(v: PyVal): string {
  if (v === null || v === undefined) return 'None';
  if (typeof v === 'boolean') return v ? 'True' : 'False';
  if (v instanceof PyFloat) return floatRepr(v.v);
  if (typeof v === 'number') return Number.isInteger(v) ? intText(v) : floatRepr(v);
  if (typeof v === 'string') return strRepr(v);
  if (v instanceof PyTuple) {
    const items = v.items.map(repr);
    return items.length === 1 ? `(${items[0]},)` : `(${items.join(', ')})`;
  }
  if (Array.isArray(v)) return `[${(v as readonly PyVal[]).map(repr).join(', ')}]`;
  const o = v as { readonly [k: string]: PyVal };
  return `{${Object.keys(o)
    .map((k) => `${strRepr(k)}: ${repr(o[k])}`)
    .join(', ')}}`;
}

function intText(v: number): string {
  return Math.abs(v) < 1e21 ? v.toFixed(0) : BigInt(v).toString();
}

export function str(v: PyVal): string {
  return typeof v === 'string' ? v : repr(v);
}

// --------------------------------------------------------------------------- //
// format(value, spec): the specs the backend's texts use — "", ",", "g", ".3g", ".4f", ".0%", "d"
// --------------------------------------------------------------------------- //
function group(int: string): string {
  const neg = int.startsWith('-');
  const d = neg ? int.slice(1) : int;
  const out = d.replace(/\B(?=(\d{3})+(?!\d))/g, ',');
  return neg ? '-' + out : out;
}

/** x with n digits after the point, rounded as Python rounds (an exact half goes to the even digit). */
export function fixed(x: number, n: number): string {
  if (Number.isNaN(x)) return 'nan';
  if (!Number.isFinite(x)) return x > 0 ? 'inf' : '-inf';
  if (Math.abs(x) >= 1e21) return BigInt(x).toString() + (n > 0 ? '.' + '0'.repeat(n) : ''); // whole at this size
  if (Object.is(x, -0)) return '-' + (0).toFixed(n);
  let s = x.toFixed(n);
  const scaled = x * 10 ** n;
  if (Math.abs(scaled) < 2 ** 52 && !Number.isInteger(scaled) && Number.isInteger(scaled * 2)) {
    // an exact half: JavaScript rounds it away from zero, Python to the even neighbour
    const down = Math.trunc(scaled);
    const even = down % 2 === 0 ? down : down + Math.sign(scaled);
    s = (even / 10 ** n).toFixed(n);
    if (even === 0 && x < 0) s = '-' + s.replace(/^-/, '');
  }
  return s;
}

/** Python's general format with p significant digits (trailing zeros dropped). */
export function general(x: number, p: number): string {
  if (Number.isNaN(x)) return 'nan';
  if (!Number.isFinite(x)) return x > 0 ? 'inf' : '-inf';
  if (p === 0) p = 1;
  if (x === 0) return Object.is(x, -0) ? '-0' : '0';
  const sign = x < 0 ? '-' : '';
  const [mant, e] = Math.abs(x).toExponential(p - 1).split('e');
  const exp = Number(e);
  const digits = mant.replace('.', '');
  if (exp >= -4 && exp < p) return sign + fixedFromDigits(digits, exp, false);
  const rest = digits.slice(1).replace(/0+$/, '');
  return `${sign}${digits[0]}${rest ? '.' + rest : ''}e${exp < 0 ? '-' : '+'}${String(Math.abs(exp)).padStart(2, '0')}`;
}

export function format(v: PyVal, spec: string): string {
  if (!spec) return str(v);
  const m = /^(,)?(?:\.(\d+))?([gfd%s]?)$/.exec(spec);
  if (!m) throw new PyError('ValueError', `unsupported format spec ${strRepr(spec)}`);
  const [, comma, precText, type] = m;
  const prec = precText === undefined ? null : Number(precText);
  if (typeof v === 'string') {
    if (comma || (type && type !== 's')) throw new PyError('ValueError', `Unknown format code '${type || ','}' for object of type 'str'`);
    return prec === null ? v : v.slice(0, prec);
  }
  const x = num(v);
  if (type === 'd') return comma ? group(intText(x)) : intText(x);
  if (type === 'f') return fixed(x, prec ?? 6);
  if (type === '%') return fixed(x * 100, prec ?? 6) + '%';
  if (type === 'g') return general(x, prec ?? 6);
  // "," alone: the value as str() writes it, its whole part in groups of three
  const text = isFloat(v) ? floatRepr(x) : intText(x);
  if (!comma) return text;
  if (/e/.test(text)) return text;
  const [int, frac] = text.split('.');
  return group(int) + (frac !== undefined ? '.' + frac : '');
}

/** A number written the English way (1,234.5) written the Russian way (1 234,5 — a no-break space): i18n.py's ru_number. */
export function ruNumber(text: string): string {
  return text.replace(/,/g, '\u00a0').replace(/\./g, ',');
}

/** Python's str.format(**values) for the templates the backend uses: {name}, {name!r}, {name:spec}, {{ and }}.
 * `russian`: its numbers as Russian writes them (i18n.py's _RussianNumbers): 0,001 and 1 234. */
export function formatTemplate(template: string, values: { readonly [k: string]: PyVal }, russian = false): string {
  let out = '';
  let i = 0;
  while (i < template.length) {
    const ch = template[i];
    if (ch === '{') {
      if (template[i + 1] === '{') {
        out += '{';
        i += 2;
        continue;
      }
      const end = template.indexOf('}', i);
      if (end < 0) throw new PyError('ValueError', "Single '{' encountered in format string");
      const field = template.slice(i + 1, end);
      const m = /^([A-Za-z_][A-Za-z0-9_]*)(?:!([rsa]))?(?::(.*))?$/.exec(field);
      if (!m) throw new PyError('ValueError', `unsupported field ${strRepr(field)}`);
      const [, name, conv, spec] = m;
      if (!(name in values)) throw new PyError('KeyError', strRepr(name));
      let v: PyVal = values[name];
      if (conv === 'r' || conv === 'a') v = repr(v);
      else if (conv === 's') v = str(v);
      const text = format(v, spec ?? '');
      out += russian && (typeof v === 'number' || v instanceof PyFloat) ? ruNumber(text) : text;
      i = end + 1;
      continue;
    }
    if (ch === '}') {
      if (template[i + 1] === '}') {
        out += '}';
        i += 2;
        continue;
      }
      throw new PyError('ValueError', "Single '}' encountered in format string");
    }
    out += ch;
    i += 1;
  }
  return out;
}

// --------------------------------------------------------------------------- //
// int(), float(), bool() and friends — with Python's errors
// --------------------------------------------------------------------------- //
function typeName(v: PyVal): string {
  if (v === null || v === undefined) return 'NoneType';
  if (typeof v === 'boolean') return 'bool';
  if (typeof v === 'string') return 'str';
  if (v instanceof PyFloat) return 'float';
  if (typeof v === 'number') return Number.isInteger(v) ? 'int' : 'float';
  if (v instanceof PyTuple) return 'tuple';
  if (Array.isArray(v)) return 'list';
  return 'dict';
}

export { typeName as pyTypeName };

const INT_TEXT = /^\s*[-+]?(\d(_?\d)*)\s*$/;
const FLOAT_TEXT = /^\s*[-+]?((\d(_?\d)*)?\.?\d(_?\d)*([eE][-+]?\d(_?\d)*)?|(\d(_?\d)*)\.([eE][-+]?\d(_?\d)*)?|inf(inity)?|nan)\s*$/i;

/** Python's int(v): a whole number, a float cut towards zero, a bool, or a string of digits. */
export function int(v: PyVal): number {
  if (typeof v === 'boolean') return v ? 1 : 0;
  if (v instanceof PyFloat || typeof v === 'number') {
    const x = num(v);
    if (Number.isNaN(x)) throw new PyError('ValueError', 'cannot convert float NaN to integer');
    if (!Number.isFinite(x)) throw new PyError('OverflowError', 'cannot convert float infinity to integer');
    return Math.trunc(x) + 0;
  }
  if (typeof v === 'string') {
    if (INT_TEXT.test(v)) return Number(v.replace(/_/g, '').trim());
    throw new PyError('ValueError', `invalid literal for int() with base 10: ${strRepr(v)}`);
  }
  throw new PyError('TypeError', `int() argument must be a string, a bytes-like object or a real number, not '${typeName(v)}'`);
}

/** Python's float(v). */
export function float(v: PyVal): number {
  if (typeof v === 'boolean') return v ? 1 : 0;
  if (v instanceof PyFloat || typeof v === 'number') return num(v);
  if (typeof v === 'string') {
    if (FLOAT_TEXT.test(v)) {
      const t = v.replace(/_/g, '').trim().toLowerCase();
      if (/inf/.test(t)) return t.startsWith('-') ? -Infinity : Infinity;
      if (/nan/.test(t)) return NaN;
      return Number(t);
    }
    throw new PyError('ValueError', `could not convert string to float: ${strRepr(v)}`);
  }
  throw new PyError('TypeError', `float() argument must be a string or a real number, not '${typeName(v)}'`);
}

/** Python's truth of a value: 0, "", [], {}, None and False are false. */
export function truthy(v: PyVal): boolean {
  if (v === null || v === undefined) return false;
  if (typeof v === 'boolean') return v;
  if (v instanceof PyFloat) return v.v !== 0;
  if (typeof v === 'number') return v !== 0;
  if (typeof v === 'string') return v.length > 0;
  if (v instanceof PyTuple) return v.items.length > 0;
  if (Array.isArray(v)) return v.length > 0;
  return Object.keys(v).length > 0;
}

/** Python's == between two plain values (1 == 1.0 == True; lists and dicts item by item). */
export function eq(a: PyVal, b: PyVal): boolean {
  const scalar = (v: PyVal) => typeof v === 'number' || typeof v === 'boolean' || v instanceof PyFloat;
  if (scalar(a) && scalar(b)) return num(a) === num(b);
  if ((a === null || a === undefined) && (b === null || b === undefined)) return true;
  if (typeof a === 'string' || typeof b === 'string') return a === b;
  const items = (v: PyVal) => (v instanceof PyTuple ? v.items : Array.isArray(v) ? (v as readonly PyVal[]) : null);
  const ia = items(a);
  const ib = items(b);
  if (ia && ib) {
    if (a instanceof PyTuple !== b instanceof PyTuple) return false;
    return ia.length === ib.length && ia.every((x, i) => eq(x, ib[i]));
  }
  if (ia || ib || a === null || b === null || a === undefined || b === undefined) return false;
  if (typeof a === 'object' && typeof b === 'object' && !(a instanceof PyFloat) && !(b instanceof PyFloat)) {
    const ka = Object.keys(a);
    const kb = Object.keys(b);
    const oa = a as { readonly [k: string]: PyVal };
    const ob = b as { readonly [k: string]: PyVal };
    return ka.length === kb.length && ka.every((k) => k in ob && eq(oa[k], ob[k]));
  }
  return false;
}

/** Python's floor division of whole numbers (rounds towards minus infinity). */
/** Python's round(x) to a whole number: a half goes to the even neighbour (round(2.5) is 2, round(3.5) is 4). */
export function pyRound(x: number): number {
  const fl = Math.floor(x);
  const d = x - fl;
  if (d !== 0.5) return d < 0.5 ? fl : fl + 1;
  return fl % 2 === 0 ? fl : fl + 1;
}

export function floordiv(a: number, b: number): number {
  if (b === 0) throw new PyError('ZeroDivisionError', 'integer division or modulo by zero');
  return Math.floor(a / b);
}

/** Python's a % b (the sign of b). */
export function mod(a: number, b: number): number {
  if (b === 0) throw new PyError('ZeroDivisionError', 'integer modulo by zero');
  return ((a % b) + b) % b;
}

/** Python's product of a shape (1 for an empty one). */
export function prod(xs: readonly number[]): number {
  return xs.reduce((a, b) => a * b, 1);
}

/** Python's sorted() of numbers or of strings (strings by code point, as Python compares them). */
export function sorted<T extends number | string>(xs: Iterable<T>): T[] {
  return [...xs].sort((a, b) => (a < b ? -1 : a > b ? 1 : 0));
}

/** Python's iteration over a value: a list's or tuple's items, a string's characters, a dict's keys. */
export function iter(v: PyVal): PyVal[] {
  if (v instanceof PyTuple) return [...v.items];
  if (Array.isArray(v)) return [...(v as readonly PyVal[])];
  if (typeof v === 'string') return [...v];
  if (v !== null && v !== undefined && typeof v === 'object' && !(v instanceof PyFloat)) return Object.keys(v);
  throw new PyError('TypeError', `'${typeName(v)}' object is not iterable`);
}

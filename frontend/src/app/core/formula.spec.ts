// Stage 31 — your own activation, as the editor reads it: the backend's own cases (formula-cases.json — the same
// errors at the same places, the same values and slopes as torch's autograd, the same checks, the same reserved
// names), and the helpers of the formula editor and of My layers.
// Run alone:  node node_modules/vitest/vitest.mjs run src/app/core/formula.spec.ts --globals --environment node
import { describe, expect, it } from 'vitest';

import cases from './formula-cases.json';
import {
  FUNCTIONS,
  RESERVED,
  checksOf,
  coeffsFor,
  effective,
  erf,
  evalAt,
  envOf,
  formulaParams,
  linspace,
  loadLibrary,
  mergeLayers,
  namesIn,
  newLayerKey,
  readFormula,
  saveLibrary,
  type FormulaCheck,
} from './formula';
import type { CustomLayer } from './graph.models';

type Num = number | string;
const num = (v: Num): number => (v === 'nan' ? NaN : v === 'inf' ? Infinity : v === '-inf' ? -Infinity : (v as number));

/** the same number: both not a number, the same infinity, or within 1e-12 (relative above 1) */
function same(got: number, want: number): boolean {
  if (Number.isNaN(want)) return Number.isNaN(got);
  if (!Number.isFinite(want)) return got === want;
  return Math.abs(got - want) <= 1e-12 * Math.max(1, Math.abs(want));
}

describe('the backend\'s cases', () => {
  it('know the same functions and the same reserved names', () => {
    expect(FUNCTIONS).toEqual(cases.functions);
    expect([...RESERVED].sort()).toEqual([...cases.reserved].sort());
  });

  it('refuse the same formulas, with the same code at the same place', () => {
    for (const c of cases.errors) {
      const r = readFormula(c.formula, c.coeffs);
      expect('issue' in r, c.formula).toBe(true);
      if ('issue' in r) {
        expect(r.issue.code, c.formula).toBe(c.code);
        expect(r.issue.pos, c.formula).toBe(c.pos);
      }
    }
  });

  it("give torch's values and autograd's slopes, kinks included", () => {
    for (const c of cases.values) {
      const r = readFormula(c.formula, c.coeffs);
      expect('tree' in r, c.formula).toBe(true);
      if (!('tree' in r)) continue;
      const env = envOf(r.coeffs);
      c.x.forEach((x, i) => {
        const { y, dy } = evalAt(r.tree, x, env);
        expect(same(y, num(c.y[i] as Num)), `${c.formula} at ${x}: ${y} vs ${c.y[i]}`).toBe(true);
        expect(same(dy, num(c.dy[i] as Num)), `${c.formula}' at ${x}: ${dy} vs ${c.dy[i]}`).toBe(true);
      });
    }
  });

  it('see the same things worth knowing: not a number, dead, explosive, no x', () => {
    for (const c of cases.checks) {
      const r = readFormula(c.formula, c.coeffs);
      if (!('tree' in r)) throw new Error(c.formula);
      const found = checksOf(r.tree, r.coeffs);
      expect(found.map((f) => f.code), c.formula).toEqual(c.codes);
      const facts = found.filter((f) => f.code !== 'formula_no_x') as Exclude<FormulaCheck, { code: 'formula_no_x' }>[];
      facts.forEach((f, i) => {
        const want = c.facts[i] as Record<string, Num>;
        if (f.code === 'formula_nan') expect(f.at, c.formula).toBe(num(want['at']));
        if (f.code === 'formula_dead') expect(f.share, c.formula).toBe(num(want['share']));
        if (f.code === 'formula_explodes') {
          expect(f.at, c.formula).toBe(num(want['at']));
          expect(same(f.value, num(want['value'])), c.formula).toBe(true);
        }
      });
    }
  });
});

describe('the reader', () => {
  it('computes erf to double precision', () => {
    expect(erf(0)).toBe(0);
    expect(Math.abs(erf(0.5) - 0.5204998778130465)).toBeLessThan(1e-15);
    expect(Math.abs(erf(-1) + 0.8427007929497149)).toBeLessThan(1e-15);
    expect(Math.abs(erf(2.5) - 0.9995930479825550)).toBeLessThan(1e-15);
    expect(Math.abs(erf(4) - 0.9999999845827421)).toBeLessThan(1e-15);
    expect(erf(7)).toBe(1);
    expect(Number.isNaN(erf(NaN))).toBe(true);
  });

  it('makes the grid as torch.linspace does', () => {
    expect(linspace(-1, 1, 5)).toEqual([-1, -0.5, 0, 0.5, 1]);
    const g = linspace(-10, 10, 2001);
    expect([g[0], g[1000], g[2000]]).toEqual([-10, 0, 10]);
  });

  it('keeps a coefficient within its range, and finds the coefficients a formula asks for', () => {
    expect(effective({ name: 'b', value: 9, trainable: true, min: 0.1, max: 5 })).toBe(5);
    expect(effective({ name: 'b', value: -1, trainable: false, min: 0, max: null })).toBe(0);
    expect(namesIn('a * x + max(x, b) - exp(c) + pi * e + lambda')).toEqual(['a', 'b', 'c', 'lambda']);
    expect(namesIn('x.__class__')).toEqual([]); // not even read
    const have = [{ name: 'b', value: 2.5, trainable: true, min: 0, max: 5 }];
    expect(coeffsFor('a * x * sigmoid(b * x) + lambda', have)).toEqual([
      { name: 'a', value: 1, trainable: false, min: null, max: null },
      { name: 'b', value: 2.5, trainable: true, min: 0, max: 5 },
    ]);
  });

  it('tells what it reads: the coefficients used and unused', () => {
    const r = readFormula('a * x', [
      { name: 'a', value: 1 },
      { name: 'k', value: 2 },
    ]);
    expect('tree' in r && [r.used, r.unused]).toEqual([['a'], ['k']]);
  });
});

describe('My layers', () => {
  const mine = (key: string, name = key): CustomLayer => ({
    key, name, description: '', family: 'activation', parent: null, formula: 'x', coeffs: [],
  });

  it('are kept in this browser — a blocked or damaged storage is an empty library', () => {
    const store = new Map<string, string>();
    const storage = { getItem: (k: string) => store.get(k) ?? null, setItem: (k: string, v: string) => void store.set(k, v) };
    saveLibrary([mine('a'), mine('b')], storage);
    expect(loadLibrary(storage).map((l) => l.key)).toEqual(['a', 'b']);
    store.set('mlc.myLayers', '{not json');
    expect(loadLibrary(storage)).toEqual([]);
    store.set('mlc.myLayers', JSON.stringify([mine('ok'), { key: 1 }, null]));
    expect(loadLibrary(storage).map((l) => l.key)).toEqual(['ok']);
    expect(loadLibrary({ getItem: () => { throw new Error('blocked'); } })).toEqual([]);
    expect(() => saveLibrary([mine('a')], { setItem: () => { throw new Error('full'); } })).not.toThrow();
  });

  it('merge by key, the later version winning; get keys of their own; give a node its params', () => {
    expect(mergeLayers([mine('a', 'old'), mine('b')], [mine('a', 'new')]).map((l) => `${l.key}:${l.name}`)).toEqual(['a:new', 'b:b']);
    expect(newLayerKey('Swish-β 2', new Set())).toBe('swish-2');
    expect(newLayerKey('Моя активация', new Set(['layer']))).toBe('layer-2');
    expect(newLayerKey('Swish', new Set(['swish', 'swish-2']))).toBe('swish-3');
    const coeffs = [{ name: 'b', value: 1, trainable: true, min: 0.1, max: 5 }];
    const p = formulaParams({ name: 'Swish-β', formula: 'x * sigmoid(b * x)', coeffs });
    expect(p).toEqual({ name: 'Swish-β', formula: 'x * sigmoid(b * x)', coeffs });
    expect((p['coeffs'] as unknown[])[0]).not.toBe(coeffs[0]); // a copy: editing the node leaves the layer as it is
  });
});

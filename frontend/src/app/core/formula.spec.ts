// Stage 31 — your own activation, as the editor reads it: the backend's own cases (formula-cases.json — the same
// errors at the same places, the same values and slopes as torch's autograd, the same checks, the same reserved
// names), and the helpers of the formula editor and of My layers.
// Run alone:  node node_modules/vitest/vitest.mjs run src/app/core/formula.spec.ts --globals --environment node
import { describe, expect, it } from 'vitest';

import cases from './formula-cases.json';
import {
  FUNCTIONS,
  LIBRARY_FORMAT,
  RESERVED,
  addLayers,
  blockParams,
  checksOf,
  coeffsFor,
  effective,
  erf,
  evalAt,
  envOf,
  formulaParams,
  isElementwise,
  isLayer,
  libraryFile,
  linspace,
  loadLibrary,
  mergeLayers,
  namesIn,
  newLayerKey,
  readFormula,
  readLibraryFile,
  saveLibrary,
  shapeOf,
  slopeAt,
  trainSlope,
  type FormulaCheck,
} from './formula';
import type { CustomLayer, FormulaWeight } from './graph.models';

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
      const r = readFormula(c.formula, c.coeffs, c.weights);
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
      const r = readFormula(c.formula, c.coeffs, [], c.grad);
      if (!('tree' in r)) throw new Error(c.formula);
      const found = checksOf(r.tree, r.coeffs, r.grad);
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

  it('give the same sizes for a formula with weights, and refuse the same ones that do not fit (Stage 32)', () => {
    for (const c of cases.shapes) {
      const r = readFormula(c.formula, [], c.weights);
      if (!('tree' in r)) throw new Error(c.formula);
      let size: number | null = null;
      let code: string | null = null;
      try {
        const k = shapeOf(r.tree, c.in, c.out || c.in, r.weights);
        size = k.k === 'v' ? k.n : 1;
      } catch (e) {
        code = (e as { issue: { code: string } }).issue.code;
      }
      expect([size, code], c.formula).toEqual([c.size, c.code]);
    }
  });

  it('give f as it is and the slope training gets from a slope of its own (Stage 32)', () => {
    for (const c of cases.grads) {
      const r = readFormula(c.formula, c.coeffs, [], c.grad);
      if (!('tree' in r) || !r.grad) throw new Error(c.formula);
      const env = envOf(r.coeffs);
      c.x.forEach((x, i) => {
        const { y } = evalAt(r.tree, x, env);
        expect(same(y, num(c.y[i] as Num)), `${c.formula} at ${x}`).toBe(true);
        expect(same(trainSlope(slopeAt(r.grad!, x, env)), num(c.dy[i] as Num)), `${c.grad} at ${x}`).toBe(true);
      });
    }
  });

  it('refuse the same slopes of their own, in the slope (Stage 32)', () => {
    for (const c of cases.grad_errors) {
      const r = readFormula(c.formula, [], c.weights, c.grad);
      expect('issue' in r, c.grad).toBe(true);
      if ('issue' in r) {
        expect([r.issue.code, r.issue.pos, r.issue.field], c.grad).toEqual([c.code, c.pos, 'grad']);
      }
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

  it('reads weights and a slope of its own: what mixes the numbers, the part a mistake is in (Stage 32)', () => {
    const W: FormulaWeight[] = [
      { name: 'W', shape: ['out', 'in'], init: 'normal', trainable: true },
      { name: 'b', shape: ['out'], init: 'zeros', trainable: true },
      { name: 'V', shape: [3], init: 'ones', trainable: false },
    ];
    const r = readFormula('relu(W @ x + b)', [], W);
    expect('tree' in r && [r.used, r.unused, isElementwise(r.tree), r.grad]).toEqual([['W', 'b'], ['V'], false, null]);
    const s = readFormula('step(x)', [], [], ' 1 / (1 + abs(4 * x))^2 ');
    expect('tree' in s && s.grad !== null && isElementwise(s.tree)).toBe(true);
    const bad = readFormula('x', [{ name: 'a', value: 1 }], [{ name: 'a', shape: [2] }]);
    expect('issue' in bad && [bad.issue.code, bad.issue.kind, bad.issue.field]).toEqual(['formula_weight', 'wTaken', 'weights']);
    const badC = readFormula('x', 'no list', []);
    expect('issue' in badC && badC.issue.field).toBe('coeffs');
    expect(isElementwise(readFormula('mean(x) * x', []).tree as never)).toBe(false);
    expect(trainSlope(Infinity)).toBe(0);
    expect(trainSlope(NaN)).toBe(0);
    expect(trainSlope(-0.5)).toBe(-0.5);
    // a coefficient its slope of its own uses is used, not "not in the formula"
    const k = readFormula('step(x)', [{ name: 'k', value: 4 }], [], '1 / (1 + abs(k * x))^2');
    expect('tree' in k && [k.used, k.unused]).toEqual([['k'], []]);
    // the names a slope of its own uses are coefficients too; a weight's name is not
    const have = [{ name: 'k', value: 4, trainable: false, min: null, max: null }];
    expect(coeffsFor('W @ x + c', have, ['W'], 'k * x').map((c) => c.name)).toEqual(['c', 'k']);
    expect(coeffsFor('W @ x + c', have, ['W'], 'k * x')[1]).toBe(have[0]);
  });

  it('tells the sizes that do not fit, with what they are (Stage 32)', () => {
    const W: FormulaWeight[] = [{ name: 'W', shape: [16, 8], init: 'normal', trainable: true }];
    const r = readFormula('W @ x', [], W);
    if (!('tree' in r)) throw new Error('read');
    expect(() => shapeOf(r.tree, 10, 10, r.weights)).toThrow();
    try {
      shapeOf(r.tree, 10, 10, r.weights);
    } catch (e) {
      const i = (e as { issue: { kind: string; a: unknown; b: unknown } }).issue;
      expect([i.kind, i.a, i.b]).toEqual(['matmul', { k: 'm', n: 16, m: 8 }, { k: 'v', n: 10 }]);
    }
    expect(shapeOf(r.tree, 8, 8, r.weights)).toEqual({ k: 'v', n: 16 });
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
    // Stage 32 — a slope of its own, weights and the output size go to the node too
    const w: FormulaWeight[] = [{ name: 'W', shape: ['out', 'in'], init: 'normal', trainable: true }];
    const q = formulaParams({ name: 'Mine', formula: 'W @ x', coeffs: [], grad: '', weights: w, out: 16 });
    expect(q).toEqual({ name: 'Mine', formula: 'W @ x', coeffs: [], weights: w, out: 16 });
    expect((q['weights'] as FormulaWeight[])[0].shape).not.toBe(w[0].shape);
    expect(formulaParams({ name: 'S', formula: 'step(x)', coeffs: [], grad: ' 1 ' })['grad']).toBe('1');
  });

  it('a block saved from the graph is a layer of yours, and gives a Repeat node the chain once (Stage 32)', () => {
    const chain = [{ type: 'Linear', params: { out_features: 16 } }, { type: 'ReLU', params: {} }];
    const block: CustomLayer = { key: 'mlp', name: 'MLP', description: '', family: 'block', parent: null, formula: '', coeffs: [], kind: 'block', layers: chain };
    expect(isLayer(block)).toBe(true);
    expect(isLayer({ ...block, layers: [] })).toBe(false);
    expect(isLayer({ ...block, layers: [{ params: {} }] })).toBe(false);
    expect(isLayer({ ...block, kind: 'other' })).toBe(false);
    const p = blockParams(block);
    expect(p).toEqual({ repeat: 1, name: 'MLP', layers: chain });
    expect((p['layers'] as { params: unknown }[])[0].params).not.toBe(chain[0].params);
  });

  it('go to a file and come back: its version checked, a layer that cannot be used left out with why (Stage 32)', () => {
    const known = new Set(['Linear', 'ReLU']);
    const block: CustomLayer = { ...mine('mlp', 'MLP'), kind: 'block', formula: '', layers: [{ type: 'Linear', params: { out_features: 4 } }] };
    const file = libraryFile([mine('a'), block]);
    expect(JSON.parse(file).format).toBe(LIBRARY_FORMAT);
    const back = readLibraryFile(file, known);
    expect('layers' in back && back.layers.map((l) => l.key)).toEqual(['a', 'mlp']);
    expect(readLibraryFile('{nope', known)).toEqual({ error: 'notJson' });
    expect(readLibraryFile(JSON.stringify({ layers: [] }), known)).toEqual({ error: 'notLibrary' });
    expect(readLibraryFile(JSON.stringify({ format: LIBRARY_FORMAT, version: 9, layers: [] }), known)).toEqual({ error: 'newer', version: 9 });
    const mixed = JSON.stringify({ format: LIBRARY_FORMAT, version: 1, layers: [
      mine('ok'), { ...mine('bad'), formula: 'x.__class__' }, { key: 1 }, { ...block, key: 'alien', layers: [{ type: 'Teleport', params: {} }] },
    ] });
    const r = readLibraryFile(mixed, known);
    expect('layers' in r && [r.layers.map((l) => l.key), r.skipped]).toEqual([
      ['ok'], [{ name: 'bad', why: 'formula' }, { name: '?', why: 'notLayer' }, { name: 'MLP', why: 'unknownType' }],
    ]);
    // added to yours: the same layer is not doubled, another one with a taken key gets a key of its own
    const merged = addLayers([mine('a'), mine('b')], [mine('a'), { ...mine('b'), name: 'other b' }, mine('c')]);
    expect([merged.added, merged.same, merged.layers.map((l) => l.key)]).toEqual([2, 1, ['a', 'b', 'other-b', 'c']]);
  });
});

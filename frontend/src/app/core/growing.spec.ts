// Stage 33 — growing networks in the editor: the settings an algorithm or a preset starts with, the request, the
// snapshots as they stream in, the plane they are drawn in, the curves, the effects shown by each setting, and what a
// project keeps of a grown network.
import { describe, expect, it } from 'vitest';

import {
  COLOURS,
  DEFAULT_SHAPE,
  boxOf,
  clampTo,
  colourOf,
  dotsPath,
  edgesPath,
  effectNumber,
  hitWords,
  limitOf,
  mergeSnap,
  openSaved,
  place,
  polyline,
  presetSettings,
  radiusOf,
  readSaved,
  requestOf,
  ruleOf,
  ruleWords,
  savedOf,
  settingsFor,
  stoppedWords,
  type EffectWords,
  type GrowCatalog,
  type GrowMeta,
  type GrowResult,
  type GrowSetting,
  type GrowSnap,
} from './growing';
import type { GraphSpec } from './graph.models';
import { EN } from './i18n/en';
import { RU } from './i18n/ru';

const S = (key: string, value: number, lo = 0, hi = 1, integer = false, rule: string | null = null): GrowSetting => ({
  key, symbol: key, label: key, help: `${key} — what it does`, lo, hi, integer, rule, value,
});
const CAT: GrowCatalog = {
  algorithms: [
    { id: 'gng', name: 'GNG', summary: 'grows', params: [S('lam', 100, 1, 100000, true, 'insert'), S('eps_b', 0.2, 0, 1, false, 'moved_b')],
      limits: { steps: 20000, max_nodes: 100 }, rules: ['insert', 'moved_b'] },
    { id: 'ga', name: 'GA', summary: 'evolves', params: [S('population', 30, 2, 200, true)], limits: { steps: 60, max_nodes: 40 }, rules: ['elite'] },
  ],
  limits: [S('steps', 20000, 1, 500000, true), S('max_nodes', 100, 2, 2000, true), S('min_dist', 0, 0, 1e6)],
  shapes: [{ id: 'ring', name: 'Ring', labelled: false }, { id: 'blobs', name: 'Clusters', labelled: true }],
  presets: [{ id: 'ga-clusters', name: 'Evolution', algorithm: 'ga', shape: { kind: 'blobs', points: 800 }, params: { population: 20 }, limits: { steps: 30 } }],
  max_rows: 10000,
  max_features: 4096,
};
const snap = (step: number, n: number, extra: Partial<GrowSnap> = {}): GrowSnap => ({
  step, n, m: n - 1, clusters: 1, qe: 1 / (step + 1), acc: null, comp: Array(n).fill(0), size: Array(n).fill(0.5), labels: null,
  nodes: Array.from({ length: n }, (_, i) => [i, i ? -i : 0]), edges: Array.from({ length: Math.max(0, n - 1) }, (_, i) => [i, i + 1]), ...extra,
});

describe('the settings', () => {
  it('start from an algorithm: its rules and limits; the data kept as it was', () => {
    const s = settingsFor(CAT, 'gng');
    expect(s.params).toEqual({ lam: 100, eps_b: 0.2 });
    expect(s.limits).toEqual({ steps: 20000, max_nodes: 100, min_dist: 0 });
    expect([s.source, s.shape, s.labels, s.standardize, s.seed]).toEqual(['shape', DEFAULT_SHAPE, true, null, 0]);
    const ga = settingsFor(CAT, 'ga', { ...s, seed: 7, shape: { ...s.shape, kind: 'blobs' } });
    expect([ga.algorithm, ga.params, ga.limits['steps'], ga.limits['max_nodes'], ga.seed, ga.shape.kind]).toEqual(['ga', { population: 30 }, 60, 40, 7, 'blobs']);
  });

  it('take a preset: its algorithm, shape, rules and limits, on a shape — labelled as it says, else as they were', () => {
    const s = presetSettings(CAT, CAT.presets[0], { ...settingsFor(CAT, 'gng'), source: 'project', seed: 3 });
    expect([s.algorithm, s.source, s.shape.kind, s.shape.points, s.shape.noise, s.params['population'], s.limits['steps'], s.seed])
      .toEqual(['ga', 'shape', 'blobs', 800, 0, 20, 30, 3]);
    expect(s.labels).toBe(true);
    expect(presetSettings(CAT, { ...CAT.presets[0], labels: false }).labels).toBe(false);
  });

  it('keep a typed value in range, whole where it counts', () => {
    const lam = CAT.algorithms[0].params[0];
    expect([clampTo(lam, 0), clampTo(lam, 250.6), clampTo(lam, 1e9), clampTo(lam, NaN)]).toEqual([1, 251, 100000, 100]);
    expect(clampTo(CAT.algorithms[0].params[1], 0.0523)).toBe(0.0523);
  });

  it('make the request: the graph only for the project rows', () => {
    const spec = { nodes: [], edges: [], train: {} } as unknown as GraphSpec;
    const s = settingsFor(CAT, 'gng');
    expect(requestOf(s, spec).project).toBeNull();
    const r = requestOf({ ...s, source: 'project' }, spec);
    expect([r.project, r.algorithm, r.params, r.snapshots]).toEqual([spec, 'gng', { lam: 100, eps_b: 0.2 }, 60]);
    r.params['lam'] = 5;
    expect(s.params['lam']).toBe(100); // a copy
  });
});

describe('a growth on show', () => {
  it('adds the snapshots as they stream in; the same step again replaces the last (the final clean-up)', () => {
    let h: GrowSnap[] = [];
    h = mergeSnap(h, snap(0, 2));
    h = mergeSnap(h, snap(100, 5));
    h = mergeSnap(h, snap(100, 4));
    expect(h.map((s) => [s.step, s.n])).toEqual([[0, 2], [100, 4]]);
  });

  it('draws the whole growth in one square: the points and every snapshot, padded, y up', () => {
    const b = boxOf([[0, 0], [2, 1]], [snap(1, 1, { nodes: [[-1, 3]] })]);
    expect(b.x1 - b.x0).toBeCloseTo(b.y1 - b.y0);
    expect(b.x0 < -1 && b.x1 > 2 && b.y0 < 0 && b.y1 > 3).toBe(true);
    const at = place({ x0: 0, y0: 0, x1: 10, y1: 10 }, 100);
    expect([at([0, 0]), at([10, 10]), at([5, 2])]).toEqual([[0, 100], [100, 0], [50, 80]]);
    expect(boxOf([], [])).toEqual({ x0: -1, y0: -1, x1: 1, y1: 1 });
  });

  it('turns dots and edges into paths; nodes take their cluster or their label', () => {
    expect(dotsPath([[10, 20]], 2)).toBe('M8 20a2 2 0 1 0 4 0a2 2 0 1 0 -4 0');
    expect(edgesPath([[0, 0], [5, 5], [9, 1]], [[0, 1], [1, 2], [0, 7]])).toBe('M0 0L5 5M5 5L9 1');
    const s = snap(3, 3, { comp: [0, 1, 9], labels: [2, -1, 11] });
    expect(colourOf(s, 'cluster')).toEqual([0, 1, 9 % COLOURS]);
    expect(colourOf(s, 'label')).toEqual([2, -1, 11 % COLOURS]);
    expect(colourOf({ ...s, labels: null }, 'label')).toEqual([0, 1, 1]);
    expect(radiusOf(0) < radiusOf(0.25) && radiusOf(0.25) < radiusOf(1) && radiusOf(5) === radiusOf(1)).toBe(true);
  });

  it('draws a curve over the steps, skipping what is missing', () => {
    expect(polyline([0, 5, 10], 100, 10)).toBe('0,10 50,5 100,0');
    expect(polyline([1, null, 3], 100, 10, 0, 4)).toBe('0,7.5 100,2.5');
    expect(polyline([null, undefined], 10, 10)).toBe('');
  });

  it("shows each setting's effect: the rule it moves, the limit it sets", () => {
    const r = {
      rules: [{ code: 'insert', value: 58, text: 'Nodes inserted every λ steps: 58', params: ['lam', 'alpha'] }],
      limits: [{ code: 'memory', first: 300, count: 2, limit: 1, text: 'The memory cap (1 MB) was reached at step 300' },
        { code: 'max_nodes', first: 5900, count: 142, limit: 60, text: 'The node limit (60) was reached at step 5,900' }],
    };
    expect(ruleOf(r, 'alpha')?.value).toBe(58);
    expect(ruleOf(r, 'eps_b')).toBeNull();
    expect(limitOf(r, 'memory_mb')?.first).toBe(300);
    expect(limitOf(r, 'max_nodes')?.count).toBe(142);
    expect(limitOf(null, 'max_nodes')).toBeNull();
  });
});

describe("what the rules and limits did, in the page's words", () => {
  const W = EN.grow as unknown as EffectWords;
  const R = RU.grow as unknown as EffectWords;

  it('writes numbers in the page language: grouped, small ones as decimals, never with an exponent', () => {
    expect([effectNumber(20000, 'en-US'), effectNumber(0.0151, 'en-US'), effectNumber(3.92e-5, 'en-US'), effectNumber(3.787, 'en-US')])
      .toEqual(['20,000', '0.0151', '0.0000392', '3.79']);
    expect([effectNumber(20000, 'ru'), effectNumber(0.0151, 'ru'), effectNumber(64, 'ru')]).toEqual(['20\u00a0000', '0,0151', '64']);
  });

  it("tells a rule's effect, a limit reached and why it stopped — evolution in generations; an unknown code in the backend's words", () => {
    expect(ruleWords(W, { code: 'insert', value: 58, text: 'x', params: [] }, 'en-US')).toBe('Nodes inserted every λ steps: 58');
    expect(ruleWords(R, { code: 'moved_n', value: 4.37e-5, text: 'x', params: [] }, 'ru')).toBe('Средний шаг соседа: 0,0000437');
    expect(ruleWords(W, { code: 'teleport', value: 1, text: 'Teleported: 1', params: [] }, 'en-US')).toBe('Teleported: 1');
    const hit = { code: 'max_nodes', first: 5900, count: 142, limit: 60, text: 'x' };
    expect(hitWords(W, hit, false, 'en-US')).toBe('The node limit (60) was reached at step 5,900; insertions skipped: 142');
    expect(hitWords(R, hit, false, 'ru')).toBe('Лимит узлов (60) достигнут на шаге 5\u00a0900; пропущено вставок: 142');
    const patience = { code: 'patience', first: 12, count: 1, limit: 5, text: 'x' };
    expect(hitWords(W, patience, true, 'en-US')).toBe('The best fitness did not improve for 5 generations: stopped at generation 12');
    expect(stoppedWords(W, { stopped: 'steps', steps: 60, limits: [], stopped_text: '' }, true, 'en-US')).toBe('All 60 generations done');
    expect(stoppedWords(R, { stopped: 'steps', steps: 20000, limits: [], stopped_text: '' }, false, 'ru')).toBe('Пройдены все шаги: 20\u00a0000');
    expect(stoppedWords(W, { stopped: 'patience', steps: 1800, limits: [{ ...patience, first: 1800, limit: 1000 }], stopped_text: '' }, false, 'en-US'))
      .toBe('No growth for 1,000 steps: the growth stopped at step 1,800');
    expect(Object.keys(W.rule).length).toBe(18);
  });
});

describe('a project keeps a grown network', () => {
  const meta: GrowMeta = {
    algorithm: 'gng', name: 'GNG', rows: 1200, total_rows: 1500, held_out: 300, dim: 2, projected: false, standardized: false,
    classes: null, points: [[0, 1]], point_labels: null, params: { lam: 100 }, limits: { steps: 20000 }, seed: 0,
  };
  const result: GrowResult = {
    algorithm: 'gng', steps: 20000, seconds: 1.1, stopped: 'steps', stopped_text: 'All 20,000 steps done',
    rules: [{ code: 'insert', value: 58, text: 'Nodes inserted: 58', params: ['lam'] }], limits: [], curve: [], generations: [],
    summary: { nodes: 60, edges: 92, clusters: 1, qe: 0.055, accuracy: null },
    network: { nodes: [[1, 0]], edges: [], node_labels: null, components: [0], size: [1], dim: 2, classes: null, standardize: null },
    too_big: false, numbers: 120,
  };

  it('keeps the settings it grew with, the network, its last picture and what its rules did — and reads it back', () => {
    const s = settingsFor(CAT, 'gng');
    const kept = savedOf(s, result, snap(20000, 3), meta);
    expect(kept.picture).toEqual({ name: 'GNG', rows: 1200, total_rows: 1500, held_out: 300, dim: 2, projected: false, standardized: false,
      classes: null, points: [[0, 1]], point_labels: null });
    expect(readSaved(JSON.parse(JSON.stringify(kept)))).toEqual(kept);
    kept.settings.params['lam'] = 1;
    expect(s.params['lam']).toBe(100); // a copy
    const open = openSaved(kept);
    expect([open.history.length, open.result.steps, open.result.rules[0].value, open.meta.seed, open.meta.dim, open.result.too_big, open.result.stopped])
      .toEqual([1, 20000, 58, 0, 2, false, 'steps']);
  });

  it('refuses anything that is not a kept network', () => {
    const ok = savedOf(settingsFor(CAT, 'gng'), result, snap(1, 2), meta);
    for (const bad of [null, 3, [], { ...ok, version: 2 }, { ...ok, settings: { ...ok.settings, algorithm: 'som' } }, { ...ok, snap: { nodes: 'x' } },
      { ...ok, picture: undefined }, { ...ok, rules: null }]) {
      expect(readSaved(bad)).toBeNull();
    }
  });
});

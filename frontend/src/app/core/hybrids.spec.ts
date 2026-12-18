// Stage 35 — Hybrids in the editor: the window's settings and the request they make, the journal as the search's events
// build it (and as a project keeps it), any moment of it — the generation on show, the best so far, the curves —, the
// lineage of a copy, what "Apply" changes, the journal as CSV; the final check on the test rows as its events build it,
// what it asks for, how a project keeps it; the network with a copy's settings, for "Export .py".
import { describe, expect, it } from 'vitest';

import type { GraphSpec } from './graph.models';
import {
  DEFAULT_HYBRIDS,
  FINAL_SEEDS,
  applyEvent,
  applyFinalEvent,
  bestOf,
  csvOf,
  curvePoints,
  curvesOf,
  eliteOf,
  finalRequestOf,
  knobView,
  knobsOn,
  lineageOf,
  patchOf,
  plannedOf,
  populationAt,
  powersIn,
  readFinal,
  readHybridSettings,
  readJournal,
  requestOf,
  specWith,
  stoppedJournal,
  summed,
  withBudget,
  withKnob,
  type CsvWords,
  type FinalState,
  type HybridJournal,
  type HybridState,
} from './hybrids';
import {
  T_COPIES, T_DATA, T_FINAL_CONTENDERS, T_FINAL_RESULTS, T_GENERATIONS, T_GENOMES, T_KNOBS, T_RESULT, T_SEEDS, T_SPLIT, T_VERDICTS, finalEvents,
  searchEvents,
} from './hybrids.testing';
import { EN } from './i18n/en';
import { RU } from './i18n/ru';

const K = (key: string) => T_KNOBS.find((k) => k.key === key)!;
const SPEC = { nodes: [{ id: 'in', type: 'Input', params: { shape: [6] } }], edges: [], train: { dataset: 'blobs' } } as unknown as GraphSpec;

/** the journal after every event of the search (up to a copy, if given) */
function run(upTo: number | null = null): HybridState {
  return searchEvents(upTo).reduce<HybridState>((st, e) => applyEvent(st, e), { journal: null, live: null });
}

describe('the settings of a search', () => {
  it('counts the copies the way the backend does: 8 × 6 with 2 going on is 38 + 38, the project’s copy shared', () => {
    expect(plannedOf(DEFAULT_HYBRIDS)).toEqual({ evolution: 38, random: 38, total: 75 });
    expect(plannedOf({ population: 3, generations: 2, elite: 1 })).toEqual({ evolution: 5, random: 5, total: 9 });
    expect(plannedOf({ population: 2, generations: 1, elite: 0 })).toEqual({ evolution: 2, random: 2, total: 3 });
  });

  it('keeps every number in its range: the elite below the population, a tournament within it', () => {
    let s = withBudget(DEFAULT_HYBRIDS, 'population', 40);
    expect(s.population).toBe(32);
    s = withBudget(s, 'population', 3);
    expect([s.population, s.elite, s.tournament]).toEqual([3, 2, 3]);
    s = withBudget(s, 'elite', 9);
    expect(s.elite).toBe(2);
    s = withBudget(s, 'crossover', 1.5);
    expect(s.crossover).toBe(1);
    s = withBudget(s, 'mutation', 0.333);
    expect(s.mutation).toBe(0.33);
    s = withBudget(s, 'epochs', 0);
    expect(s.epochs).toBe(1);
    s = withBudget(s, 'epochs', null);
    expect(s.epochs).toBeNull(); // the project's own
    expect(withBudget(s, 'seed', -5).seed).toBe(0);
    expect(withBudget(s, 'generations', 2.6).generations).toBe(3);
    expect(withBudget(DEFAULT_HYBRIDS, 'population', 2)).toMatchObject({ population: 2, elite: 1, tournament: 2 });
    expect(DEFAULT_HYBRIDS.population).toBe(8); // the defaults are never changed in place
  });

  it('writes down only what the window changed in a knob: off, a range, the optimizers tried', () => {
    const lr = K('lr');
    let s = withKnob(DEFAULT_HYBRIDS, lr, { on: false });
    expect(s.knobs).toEqual({ lr: { on: false } });
    s = withKnob(s, lr, { on: true });
    expect(s.knobs).toEqual({}); // back to the default: nothing to keep
    s = withKnob(s, lr, { lo: 1e-9 }); // below how far it may go: kept at the edge
    expect(s.knobs['lr']).toEqual({ lo: 0.000001 });
    s = withKnob(s, lr, { hi: 20 });
    expect(knobView(lr, s.knobs['lr'])).toEqual({ on: true, lo: 0.000001, hi: 10, options: [] });
    s = withKnob(DEFAULT_HYBRIDS, lr, { lo: 0.5 }); // above the upper bound: the two swap
    expect(knobView(lr, s.knobs['lr'])).toMatchObject({ lo: 0.1, hi: 0.5 });
    const opt = K('optimizer');
    s = withKnob(DEFAULT_HYBRIDS, opt, { options: ['adam', 'sgd', 'adam'] });
    expect(s.knobs['optimizer']).toEqual({ options: ['adam', 'sgd'] });
    s = withKnob(s, opt, { options: [...opt.options.map(String)] });
    expect(s.knobs).toEqual({}); // the default list again
    expect(knobsOn(withKnob(DEFAULT_HYBRIDS, opt, { on: false }), T_KNOBS).map((k) => k.key)).toEqual(['lr', 'batch_size', 'weight_decay', 'dropout:drop']);
    expect(powersIn(16, 512)).toEqual([16, 32, 64, 128, 256, 512]);
    expect(powersIn(600, 1000)).toEqual([]);
    expect(powersIn(1, 4096).length).toBe(13);
  });

  it('asks for the project’s knobs only, each with what the window changed, and the search’s numbers', () => {
    let s = withKnob(DEFAULT_HYBRIDS, K('optimizer'), { on: false });
    s = withKnob(s, K('lr'), { hi: 0.05 });
    s = withKnob(s, K('optimizer'), { options: ['sgd', 'adam'] });
    s = { ...s, knobs: { ...s.knobs, 'dropout:gone': { on: false } } }; // a Dropout no longer in the graph
    s = withBudget(withBudget(s, 'population', 3), 'generations', 2);
    const req = requestOf(s, SPEC, T_KNOBS);
    expect(req.knobs).toEqual([{ key: 'lr', on: true, hi: 0.05 }, { key: 'optimizer', on: false, options: ['sgd', 'adam'] }]);
    expect(req).toMatchObject({ population: 3, generations: 2, elite: 2, tournament: 3, crossover: 0.7, mutation: 0.3, epochs: null, steps: null, seed: 0 });
    expect(req.project).toBe(SPEC);
  });

  it('reads the settings back from a project file, each number in its range; anything else is left out', () => {
    expect(readHybridSettings(null)).toBeNull();
    expect(readHybridSettings([1, 2])).toBeNull();
    const s = readHybridSettings({
      population: 99, generations: 4, elite: 50, seed: 7, epochs: 3, steps: 'many', crossover: 0.5,
      knobs: { lr: { on: false, lo: 0.001 }, batch_size: 'big', optimizer: { options: ['adam', 3] }, x: { hi: 2 } },
    })!;
    expect([s.population, s.generations, s.elite, s.seed, s.epochs, s.steps, s.crossover]).toEqual([32, 4, 31, 7, 3, null, 0.5]);
    expect(s.knobs).toEqual({ lr: { on: false, lo: 0.001 }, x: { hi: 2 } });
    expect(readHybridSettings({})).toEqual(DEFAULT_HYBRIDS);
  });
});

describe('the journal', () => {
  it('grows with the events: the copies, the split and the estimate, the copy in training, the generations, the end', () => {
    let st: HybridState = { journal: null, live: null };
    const events = searchEvents();
    st = applyEvent(st, events[0]);
    expect(st.journal).toMatchObject({ planned: { evolution: 5, random: 5, total: 9 }, copies: [], finished: false, split: null, data: T_DATA, final: null });
    st = applyEvent(st, events[1]); // the project's copy starts training
    expect(st.live).toMatchObject({ copy: 0, op: 'project', step: 0, total: null });
    st = applyEvent(st, events[2]);
    expect(st.live).toMatchObject({ step: 20, total: 40 });
    st = applyEvent(st, { type: 'tick', copy: 3, step: 30, total: 40 }); // another copy's tick changes nothing
    expect(st.live?.step).toBe(20);
    st = applyEvent(applyEvent(st, events[3]), events[4]);
    expect([st.live, st.journal!.copies.length, st.journal!.estimate, st.journal!.split]).toEqual([null, 1, 0.9, T_SPLIT]);
    const all = run();
    expect(all.journal!.copies.map((c) => c.id)).toEqual([0, 1, 2, 3, 4, 5, 6, 7, 8]);
    expect(all.journal!.generations).toEqual(T_GENERATIONS);
    expect([all.journal!.finished, all.journal!.seconds, all.live, all.journal!.data]).toEqual([true, 1.2, null, T_DATA]);
    expect(stoppedJournal(all)).toBe(all.journal); // a search that ended: nothing to add
  });

  it('keeps a stopped search: the copy in training goes in as stopped, with no score', () => {
    const st = run(5);
    expect(st.live).toMatchObject({ copy: 5, generation: 1, step: 20 });
    const j = stoppedJournal(st)!;
    expect(j.copies.map((c) => [c.id, c.status])).toEqual([[0, 'trained'], [1, 'trained'], [2, 'trained'], [3, 'trained'], [4, 'trained'], [5, 'stopped']]);
    expect(j.copies[5]).toMatchObject({ score: null, steps: 20, parents: [1, 0], origin: T_COPIES[5].origin });
    expect(j.finished).toBe(false);
    expect(bestOf(j.copies, 'evolution')!.id).toBe(1); // a stopped copy is never the best
    expect(curvesOf(j.copies).evolution).toEqual([0.8, 0.85, 0.85]);
  });

  it('reads back what a project keeps — and nothing broken', () => {
    const j = run().journal!;
    const back = readJournal(JSON.parse(JSON.stringify(j)));
    expect(back).toEqual(j);
    expect(readJournal(null)).toBeNull();
    expect(readJournal({ ...j, copies: [{ id: 'x' }] })).toBeNull();
    expect(readJournal({ ...j, copies: [{ ...j.copies[0], search: 'both ways' }] })).toBeNull();
    expect(readJournal({ ...j, knobs: [{ key: 'lr' }] })).toBeNull();
    expect(readJournal({ ...j, copies: Array(4001).fill(j.copies[0]) })).toBeNull();
    const old = readJournal({ ...j, copies: [{ ...j.copies[0], status: 'odd', note: 3 }], split: { train: 1 } })!;
    expect([old.copies[0].status, old.copies[0].note, old.split]).toEqual(['trained', null, null]);
    // a journal of 35.2 (no key of the split, no final check) reads as it was
    const { data: _d, final: _f, ...before } = j;
    expect(readJournal(JSON.parse(JSON.stringify(before)))).toEqual({ ...j, data: null, final: null });
    expect(readJournal({ ...j, data: 'x'.repeat(65) })!.data).toBeNull();
  });
});

/** the final check after every event (up to a network, if given) */
function check(upTo: number | null = null): FinalState {
  return finalEvents(upTo).reduce<FinalState>((st, e) => applyFinalEvent(st, e, { evolution: 5, random: 8 }), { final: null, live: null });
}

describe('the final check', () => {
  it('asks for the project’s settings as the search started from them, the best copy of each search, the search’s seed and split', () => {
    const j = run().journal!;
    const req = finalRequestOf(j, SPEC)!;
    expect(req.copies).toEqual({ evolution: 5, random: 8 });
    expect(req.body).toEqual({
      project: SPEC, baseline: T_COPIES[0].genome, evolution: T_COPIES[5].genome, random: T_COPIES[8].genome, seeds: FINAL_SEEDS, seed: 0,
      data: T_DATA,
    });
    expect(req.body.evolution).not.toBe(T_COPIES[5].genome); // a copy: the journal stays as it is
    // a copy that broke down is never checked: the next best is
    const broke = { ...j, copies: j.copies.map((c) => (c.id === 5 ? { ...c, status: 'broke_down' as const } : c)) };
    expect(finalRequestOf(broke, SPEC)!.copies).toEqual({ evolution: 1, random: 8 });
    // a search stopped before a copy trained: nothing to check
    expect(finalRequestOf(stoppedJournal(run(0))!, SPEC)).toBeNull();
  });

  it('grows with the events: the network in training, the scores seed by seed, the mean and the spread, the verdicts at the end', () => {
    const events = finalEvents();
    let st: FinalState = applyFinalEvent({ final: null, live: null }, events[0], { evolution: 5, random: 8 });
    expect(st.final).toMatchObject({ seeds: T_SEEDS, planned: 9, epochs: 2, copies: { evolution: 5, random: 8 }, finished: false, verdicts: [] });
    expect(st.final!.contenders.map((c) => [c.name, c.results.length, c.mean])).toEqual([['project', 0, null], ['evolution', 0, null], ['random', 0, null]]);
    st = applyFinalEvent(applyFinalEvent(st, events[1]), events[2]);
    expect(st.live).toEqual({ contender: 'project', seed: 11, step: 40, total: 80 });
    st = applyFinalEvent(st, { type: 'tick', contender: 'random', seed: 11, step: 70, total: 80 }); // another network's tick
    expect(st.live!.step).toBe(40);
    const part = check(4); // the evolution on the second seed is training
    expect(part.live).toEqual({ contender: 'evolution', seed: 22, step: 40, total: 80 });
    expect(part.final!.contenders.map((c) => c.results.map((r) => r.seed))).toEqual([[11, 22], [11], [11]]);
    expect(part.final!.contenders[0].mean).toBeCloseTo(0.81, 12);
    expect(part.final!.contenders[0].spread).toBeCloseTo(0.02, 12);
    expect(part.final!.contenders[1].spread).toBe(0); // one seed: no spread yet
    const all = check();
    expect([all.live, all.final!.finished, all.final!.seconds, all.final!.rows]).toEqual([null, true, 1.8, T_SPLIT]);
    expect(all.final!.verdicts).toEqual(T_VERDICTS);
    expect(all.final!.contenders.map((c) => c.results.length)).toEqual([3, 3, 3]);
    expect(all.final!.contenders[1].mean).toBeCloseTo(0.86, 12);
    expect(all.final!.copies).toEqual({ evolution: 5, random: 8 }); // the end keeps which copies were checked
  });

  it('counts the mean and the spread over the seeds a contestant finished: a network that did not train has no score', () => {
    const c = summed({ ...T_FINAL_CONTENDERS[0], results: [T_FINAL_RESULTS[0], { ...T_FINAL_RESULTS[3], test: null, status: 'failed' }], mean: 9, spread: 9 });
    expect([c.mean, c.spread]).toEqual([0.8, 0]);
    expect(summed({ ...c, results: [] })).toMatchObject({ mean: null, spread: null });
  });

  it('is kept in the journal: read back the same, the means recounted, anything broken left out', () => {
    const j: HybridJournal = { ...run().journal!, final: check().final };
    const back = readJournal(JSON.parse(JSON.stringify(j)))!;
    expect(back.final).toEqual(j.final);
    const f = JSON.parse(JSON.stringify(j.final));
    expect(readFinal({ ...f, contenders: f.contenders.map((c: object) => ({ ...c, mean: 0.99 })) })!.contenders[0].mean).toBeCloseTo(0.81, 12);
    expect(readFinal(null)).toBeNull();
    expect(readFinal({ ...f, contenders: [...f.contenders, f.contenders[0]] })).toBeNull();
    expect(readFinal({ ...f, contenders: [{ ...f.contenders[0], name: 'winner' }] })).toBeNull();
    expect(readFinal({ ...f, verdicts: [{ ...f.verdicts[0], verdict: 'great' }] })).toBeNull();
    expect(readFinal({ ...f, seeds: [1.5] })).toBeNull();
    expect(readJournal({ ...j, final: { broken: true } })!.final).toBeNull(); // the search stays, its check is left out
    const stopped = readFinal({ ...f, finished: false, verdicts: [], copies: { evolution: 'x' } })!;
    expect([stopped.finished, stopped.verdicts, stopped.copies]).toEqual([false, [], { evolution: null, random: null }]);
  });
});

describe('any moment of a search', () => {
  const j = run().journal!;

  it('picks the best by score, of two equal the one trained earlier; the project’s copy counts for both searches', () => {
    expect(bestOf(j.copies, 'evolution')!.id).toBe(5);
    expect(bestOf(j.copies, 'random')!.id).toBe(8);
    expect(bestOf(j.copies.slice(0, 1), 'random')!.id).toBe(0);
    const tie = [{ ...j.copies[0], id: 3, score: 0.9 }, { ...j.copies[0], id: 2, score: 0.9 }, { ...j.copies[0], id: 1, score: null }];
    expect(bestOf(tie, 'evolution')!.id).toBe(2);
    expect(bestOf([], 'random')).toBeNull();
  });

  it('draws the best so far of each search — the backend’s curves', () => {
    expect(curvesOf(j.copies)).toEqual(T_RESULT.curves);
    expect(curvePoints([0, 0.5, 1], 3, 100, 50, 0, 1)).toBe('0,50 50,25 100,0');
    expect(curvePoints([0.5, null, 2], 5, 100, 50, 0, 1)).toBe('0,25 50,0'); // a gap; above the range: at the top
    expect(curvePoints([], 5, 100, 50, 0, 1)).toBe('');
  });

  it('shows the generation of the moment: its copies so far, the best that went on first, the random search’s', () => {
    expect(populationAt(j, 0)).toEqual({ generation: 0, ids: [], random: [] });
    expect(populationAt(j, 1)).toEqual({ generation: 0, ids: [0], random: [] });
    expect(populationAt(j, 3)).toEqual({ generation: 0, ids: [0, 1, 2], random: [] });
    expect(populationAt(j, 5)).toEqual({ generation: 0, ids: [0, 1, 2], random: [3, 4] });
    expect(populationAt(j, 6)).toEqual({ generation: 1, ids: [1, 5], random: [] }); // #1 went on unchanged
    expect(populationAt(j, 9)).toEqual({ generation: 1, ids: [1, 5, 6], random: [7, 8] });
    // live: the second generation is not complete yet — its elite is worked out from the first
    const live = { ...j, generations: [j.generations[0]] };
    expect(populationAt(live, 7)).toEqual({ generation: 1, ids: [1, 5, 6], random: [] });
    expect(eliteOf(j, j.generations[0])).toEqual([1]);
    expect(eliteOf({ ...j, budget: { ...j.budget, elite: 2 } }, j.generations[0])).toEqual([1, 0]);
  });

  it('tells where each setting of a copy came from, and its ancestors by generation', () => {
    const l = lineageOf(j, 5)!;
    expect(l.knobs).toEqual([
      { key: 'lr', value: 0.006, from: 5, how: 'mutated' },
      { key: 'batch_size', value: 32, from: 1, how: 'drawn' },
      { key: 'optimizer', value: 'adam', from: 0, how: 'project' },
      { key: 'weight_decay', value: 0.0001, from: 1, how: 'drawn' },
      { key: 'dropout:drop', value: 0.1, from: 1, how: 'drawn' },
    ]);
    expect(l.ancestors).toEqual([{ generation: 0, ids: [0, 1] }]);
    expect(lineageOf(j, 0)).toMatchObject({ ancestors: [], knobs: [{ key: 'lr', from: 0, how: 'project' }, {}, {}, {}, {}] });
    expect(lineageOf(j, 42)).toBeNull();
    // a grandchild: its ancestors reach back through its parent
    const more = { ...j, copies: [...j.copies, { ...j.copies[6], id: 9, generation: 2, parents: [6], origin: { ...j.copies[6].origin } }] };
    expect(lineageOf(more, 9)!.ancestors).toEqual([{ generation: 0, ids: [1] }, { generation: 1, ids: [6] }]);
  });
});

describe('apply and export', () => {
  it('writes the network with a copy’s settings as the backend trains it, the project left as it is', () => {
    const spec = {
      nodes: [{ id: 'in', type: 'Input', params: { shape: [6] } }, { id: 'drop', type: 'Dropout', params: { p: 0.3 } }, { id: 'constructor', type: 'Dropout', params: { p: 0.2 } }],
      edges: [], train: { dataset: 'blobs', lr: 0.01, batch_size: 64, optimizer: 'adam', epochs: 2 },
    } as unknown as GraphSpec;
    const out = specWith(spec, patchOf({ genome: T_GENOMES.evolution }));
    expect(out.train).toEqual({ dataset: 'blobs', lr: 0.006, batch_size: 32, optimizer: 'adam', weight_decay: 0.0001, epochs: 2 });
    expect(out.nodes.map((n) => n.params['p'])).toEqual([undefined, 0.1, 0.2]); // a node named like a property of objects is not touched
    expect([spec.train.lr, spec.nodes[1].params['p']]).toEqual([0.01, 0.3]);
    expect(specWith(spec, { dropout: {} })).toEqual(spec);
  });

  const j = run().journal!;

  it('applies the settings a copy trained with: training, and the Dropout by its node', () => {
    expect(patchOf(j.copies[5])).toEqual({ lr: 0.006, batch_size: 32, optimizer: 'adam', weight_decay: 0.0001, dropout: { drop: 0.1 } });
    expect(patchOf({ genome: { lr: 0.02 } })).toEqual({ lr: 0.02, dropout: {} }); // the knobs left off are not touched
  });

  it('writes the journal as CSV: a row a copy, the knobs by name, the generations from 1, quotes where needed', () => {
    const w: CsvWords = { head: EN.hybrids.head, search: EN.hybrids.search, op: EN.hybrids.op, status: EN.hybrids.status };
    const lines = csvOf(j, w).trimEnd().split('\n');
    expect(lines.length).toBe(10);
    expect(lines[0]).toBe('#,Search,Generation,How,Parents,Learning rate,Batch size,Optimizer,Weight decay,Dropout: drop probability,Validation,Training,Validation loss,Steps,Seconds,Status,Note');
    expect(lines[6]).toBe('5,evolution,2,child,1 0,0.006,32,adam,0.0001,0.1,0.88,0.93,0.12,40,0.15,trained,');
    const odd = csvOf({ ...j, copies: [{ ...j.copies[0], note: 'a "quoted", note' }] }, w).split('\n')[1];
    expect(odd.endsWith(',"a ""quoted"", note"')).toBe(true);
    const ru = csvOf(j, { head: RU.hybrids.head, search: RU.hybrids.search, op: RU.hybrids.op, status: RU.hybrids.status }).split('\n');
    expect(ru[0].startsWith('№,Поиск,Поколение,Откуда,Родители,')).toBe(true);
    expect(ru[1]).toContain(',оба,1,настройки проекта,');
  });

  it('has every word in both languages (the dictionaries have the same keys)', () => {
    const keys = (o: object): string[] => Object.entries(o).flatMap(([k, v]) => (v && typeof v === 'object' ? keys(v).map((x) => `${k}.${x}`) : [k])).sort();
    expect(keys(RU.hybrids)).toEqual(keys(EN.hybrids));
    expect(RU.hybrids.plannedLine('38', '38', '75')).toBe('Обучится копий: у эволюции 38, у случайного перебора 38, всего 75 (копия с настройками проекта общая).');
  });
});

describe('a journal kept by the project', () => {
  it('is what the project file carries: read back the same', () => {
    const j: HybridJournal = run().journal!;
    expect(readJournal(structuredClone(j))!.copies[5].origin).toEqual(T_COPIES[5].origin);
  });
});

// Stage 35 — a small search for the tests (hybrids.spec.ts, editor.page.spec.ts), shaped as the backend gives it:
// 3 copies a generation, 2 generations, the best goes on unchanged — the evolution trains 5 copies, the random search
// 5, 9 in all (the copy with the project's settings is shared). The winner, #5, is a child of #1 and #0: its learning
// rate changed by a mutation, the batch size, the weight decay and the Dropout from #1, the optimizer from the project.
// Then the final check: the project's settings (#0), the evolution's best (#5) and the random search's best (#8), each on
// three new seeds — the evolution beats the project by more than the spread between the seeds, the random search is
// within the spread of both.
import type {
  EvolveEvent, EvolveResult, FinalContender, FinalEvent, FinalName, FinalResult, FinalVerdict, HybridBudget, HybridCopy, HybridGeneration,
  HybridKnob, HybridPlan, KnobValue,
} from './hybrids';

export const T_KNOBS: HybridKnob[] = [
  { key: 'lr', kind: 'log', label: 'Learning rate', start: 0.01, lo: 0.0001, hi: 0.1, min: 0.000001, max: 10, options: [], node: null, on: true },
  {
    key: 'batch_size', kind: 'pow2', label: 'Batch size', start: 64, lo: 16, hi: 512, min: 1, max: 4096,
    options: [16, 32, 64, 128, 256, 512], node: null, on: true,
  },
  {
    key: 'optimizer', kind: 'choice', label: 'Optimizer', start: 'adam', lo: 0, hi: 0, min: null, max: null,
    options: ['sgd', 'momentum', 'nesterov', 'adam', 'adamw', 'nadam', 'radam', 'rmsprop'], node: null, on: true,
  },
  { key: 'weight_decay', kind: 'decay', label: 'Weight decay', start: 0, lo: 0.000001, hi: 0.01, min: 1e-8, max: 1, options: [], node: null, on: true },
  { key: 'dropout:drop', kind: 'share', label: 'Dropout: drop probability', start: 0.3, lo: 0, hi: 0.5, min: 0, max: 0.9, options: [], node: 'drop', on: true },
];

export const T_SEARCHABLE = ['sgd', 'momentum', 'nesterov', 'adam', 'adamw', 'nadam', 'radam', 'rmsprop', 'adagrad', 'adadelta'];

export const T_PLAN: HybridPlan = {
  knobs: T_KNOBS,
  budget: { population: 8, generations: 6, elite: 2, tournament: 3, crossover: 0.7, mutation: 0.3, epochs: 2, steps: null },
  planned: { evolution: 38, random: 38, total: 75 },
  seed: 0,
  task: 'classification',
  metric: 'accuracy',
  total_params: 210,
  fractions: { validation: 0.2, test: 0.1 },
  optimizers: T_SEARCHABLE,
  warnings: [],
};

export const T_BUDGET: HybridBudget = { population: 3, generations: 2, elite: 1, tournament: 3, crossover: 0.7, mutation: 0.3, epochs: 2, steps: null };

const G = (lr: number, b: number, o: string, d: number, p: number): Record<string, KnobValue> => ({
  lr, batch_size: b, optimizer: o, weight_decay: d, 'dropout:drop': p,
});
const own = (id: number) => ({ lr: id, batch_size: id, optimizer: id, weight_decay: id, 'dropout:drop': id });
const copy = (id: number, search: HybridCopy['search'], generation: number, op: HybridCopy['op'], genome: Record<string, KnobValue>, score: number,
  extra: Partial<HybridCopy> = {}): HybridCopy => ({
  id, search, generation, op, parents: [], genome, origin: own(id), changed: [], score, train_score: Math.round((score + 0.05) * 1000) / 1000,
  val_loss: Math.round((1 - score) * 1000) / 1000, steps: 40, seconds: Math.round((0.1 + id / 100) * 1000) / 1000, status: 'trained', note: null, ...extra,
});

export const T_COPIES: HybridCopy[] = [
  copy(0, 'both', 0, 'project', G(0.01, 64, 'adam', 0, 0.3), 0.8),
  copy(1, 'evolution', 0, 'random', G(0.003, 32, 'sgd', 0.0001, 0.1), 0.85),
  copy(2, 'evolution', 0, 'random', G(0.05, 256, 'rmsprop', 0, 0.45), 0.7),
  copy(3, 'random', 0, 'random', G(0.0002, 16, 'nadam', 0.002, 0.2), 0.78),
  copy(4, 'random', 0, 'random', G(0.02, 128, 'adamw', 0, 0.05), 0.83),
  copy(5, 'evolution', 1, 'child', G(0.006, 32, 'adam', 0.0001, 0.1), 0.88, {
    parents: [1, 0], origin: { lr: 5, batch_size: 1, optimizer: 0, weight_decay: 1, 'dropout:drop': 1 }, changed: ['lr'],
  }),
  copy(6, 'evolution', 1, 'child', G(0.003, 64, 'sgd', 0.0001, 0.1), 0.84, {
    parents: [1], origin: { lr: 1, batch_size: 6, optimizer: 1, weight_decay: 1, 'dropout:drop': 1 }, changed: ['batch_size'],
  }),
  copy(7, 'random', 1, 'random', G(0.001, 512, 'momentum', 0.0005, 0.35), 0.81),
  copy(8, 'random', 1, 'random', G(0.008, 64, 'radam', 0, 0.15), 0.86),
];

export const T_GENERATIONS: HybridGeneration[] = [
  {
    generation: 0, population: [0, 1, 2], best: 1, best_score: 0.85, mean_score: (0.8 + 0.85 + 0.7) / 3, diversity: 0.5, best_ever: 1,
    best_ever_score: 0.85, random_best: 4, random_best_score: 0.83, trained: 2, random_trained: 2,
  },
  {
    generation: 1, population: [1, 5, 6], best: 5, best_score: 0.88, mean_score: (0.85 + 0.88 + 0.84) / 3, diversity: 0.3, best_ever: 5,
    best_ever_score: 0.88, random_best: 8, random_best_score: 0.86, trained: 2, random_trained: 2,
  },
];

export const T_SPLIT = { train: 280, validation: 80, test: 40 };
/** the key of the rows and their split (the backend's) */
export const T_DATA = '03545d9325ddc7e3';

export const T_RESULT: EvolveResult = {
  task: 'classification', metric: 'accuracy', seed: 0, knobs: T_KNOBS, budget: T_BUDGET, planned: { evolution: 5, random: 5, total: 9 },
  split: T_SPLIT, total_params: 210, copies: T_COPIES, generations: T_GENERATIONS,
  curves: { evolution: [0.8, 0.85, 0.85, 0.88, 0.88], random: [0.8, 0.8, 0.83, 0.83, 0.86] }, project: 0, winner: 5, random_best: 8,
  seconds: 1.2, data: T_DATA, warnings: [],
};

/** The events of the search, as POST /evolve/stream sends them; `upTo`: stop before the copy with this id is done
 * (its `training` and a `tick` already sent). */
export function searchEvents(upTo: number | null = null): EvolveEvent[] {
  const out: EvolveEvent[] = [
    { type: 'start', knobs: T_KNOBS, budget: T_BUDGET, planned: { evolution: 5, random: 5, total: 9 }, seed: 0, task: 'classification',
      metric: 'accuracy', total_params: 210, data: T_DATA, warnings: [] },
  ];
  for (const c of T_COPIES) {
    out.push({ type: 'training', copy: c.id, search: c.search, generation: c.generation, op: c.op, parents: c.parents, genome: c.genome,
      origin: c.origin, changed: c.changed });
    out.push({ type: 'tick', copy: c.id, step: 20, total: 40 });
    if (c.id === upTo) return out;
    out.push({ type: 'copy', copy: structuredClone(c), trained: c.id + 1, planned: 9 });
    if (c.id === 0) out.push({ type: 'estimate', seconds_per_copy: 0.1, copies: 9, seconds: 0.9, split: T_SPLIT });
    if (c.id === 4) out.push({ type: 'generation', ...T_GENERATIONS[0] });
    if (c.id === 8) out.push({ type: 'generation', ...T_GENERATIONS[1] });
  }
  out.push({ type: 'done', result: structuredClone(T_RESULT) });
  return out;
}

// ------------------------------------------------------------------------------------------------ the final check
export const T_SEEDS = [11, 22, 33];
export const T_NAMES: FinalName[] = ['project', 'evolution', 'random'];
/** the test scores by seed */
export const T_TESTS: Record<FinalName, number[]> = { project: [0.8, 0.82, 0.81], evolution: [0.86, 0.87, 0.85], random: [0.83, 0.85, 0.82] };
export const T_GENOMES: Record<FinalName, Record<string, KnobValue>> = { project: T_COPIES[0].genome, evolution: T_COPIES[5].genome, random: T_COPIES[8].genome };

const fr = (contender: FinalName, seed: number, test: number): FinalResult => ({
  contender, seed, test, validation: Math.round((test - 0.01) * 1000) / 1000, train: Math.round((test + 0.05) * 1000) / 1000, steps: 80,
  seconds: 0.2, status: 'trained', note: null, same_as: null,
});

/** seed by seed, the project's settings first — the backend's order */
export const T_FINAL_RESULTS: FinalResult[] = T_SEEDS.flatMap((s, i) => T_NAMES.map((n) => fr(n, s, T_TESTS[n][i])));

export const T_VERDICTS: FinalVerdict[] = [
  { a: 'evolution', b: 'project', seeds: 3, gap: 0.86 - 0.81, margin: 0.02, verdict: 'better' },
  { a: 'random', b: 'project', seeds: 3, gap: 2.5 / 3 - 0.81, margin: 0.03, verdict: 'within' },
  { a: 'evolution', b: 'random', seeds: 3, gap: 0.86 - 2.5 / 3, margin: 0.03, verdict: 'within' },
];

const tests = (n: FinalName) => T_TESTS[n];
export const T_FINAL_CONTENDERS: FinalContender[] = T_NAMES.map((name) => ({
  name, genome: T_GENOMES[name], same_as: null, results: T_FINAL_RESULTS.filter((r) => r.contender === name),
  mean: tests(name).reduce((a, b) => a + b, 0) / 3, spread: Math.max(...tests(name)) - Math.min(...tests(name)),
}));

/** The events of the final check, as POST /evolve/final sends them; `upTo`: stop before the network with this index is
 * done (its `training` and a `tick` already sent). */
export function finalEvents(upTo: number | null = null): FinalEvent[] {
  const out: FinalEvent[] = [{
    type: 'start', contenders: T_NAMES.map((name) => ({ name, genome: T_GENOMES[name], same_as: null })), seeds: T_SEEDS, planned: 9, seed: 0,
    task: 'classification', metric: 'accuracy', epochs: 2, steps: null,
  }];
  for (const [i, r] of T_FINAL_RESULTS.entries()) {
    out.push({ type: 'training', contender: r.contender, seed: r.seed });
    out.push({ type: 'tick', contender: r.contender, seed: r.seed, step: 40, total: 80 });
    if (i === upTo) return out;
    out.push({ type: 'result', ...structuredClone(r) });
  }
  out.push({
    type: 'done',
    result: { metric: 'accuracy', seeds: T_SEEDS, rows: T_SPLIT, epochs: 2, steps: null, contenders: structuredClone(T_FINAL_CONTENDERS), verdicts: T_VERDICTS, seconds: 1.8 },
  });
  return out;
}

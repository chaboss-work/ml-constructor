/**
 * Stage 36.2 — a growing network as a node of the graph (mlconstructor/layers/growing.py).
 *
 * Its input is a vector; its output is chosen (an assignment to the nodes, RBF units, distances, the winner's
 * prototype, cluster or number). What it grows lives in buffers, so its module holds no weights: the summary
 * counts none. The growth rules each algorithm knows are mlconstructor/growing_core.py's DEFAULTS.
 */
import { growRules } from '../catalog';
import * as fx from '../fx';
import { N_, tr } from '../i18n';
import { PyFloat, PyTuple, float, int, str, truthy, type PyVal } from '../py';
import { GraphError, type Shape } from '../shapes';
import { LayerNode, type Built } from './base';
import { register } from './registry';

export const ALGORITHMS = ['gng', 'soinn', 'esoinn'] as const;
export const OUTPUTS = ['soft', 'onehot', 'rbf', 'distances', 'prototype', 'cluster', 'winner'] as const;
export const SCHEDULES = ['joint', 'grow_first', 'alternate'] as const;
/** The outputs a gradient flows back through, to the layers before the growing network. */
export const GRADIENT_OUTPUTS = ['soft', 'rbf', 'distances', 'prototype'] as const;
export const OUTPUT_LABELS: Readonly<Record<string, string>> = {
  soft: N_('Soft assignment'),
  onehot: N_('One-hot winner'),
  rbf: N_('RBF units'),
  distances: N_('Distances to the nearest'),
  prototype: N_("The winner's prototype"),
  cluster: N_("The winner's cluster"),
  winner: N_("The winner's number"),
};
export const SCHEDULE_LABELS: Readonly<Record<string, string>> = {
  joint: N_('Grow and learn together'),
  grow_first: N_('Grow first, then learn'),
  alternate: N_('Take turns'),
};
/** The layer families whose layers learn (a guess for the warnings when no build is at hand). */
export const LEARNING_FAMILIES = ['dense', 'conv', 'sequence', 'attention', 'norm', 'llm', 'diffusion', 'vision', '3d'] as const;
export const MAX_NODES = 512;

/** growing_core.DEFAULTS: the growth rules of each algorithm the graph grows with. */
const RULES: Readonly<Record<string, readonly string[]>> = {
  gng: ['lam', 'eps_b', 'eps_n', 'max_age', 'alpha', 'beta'],
  soinn: ['lam', 'max_age', 'c'],
  esoinn: ['lam', 'max_age', 'c1', 'c2', 'k'],
};

const TEXTS: Readonly<Record<string, string>> = {
  algorithm: N_(
    'growing network “{id}”: it grows with GNG, SOINN or ESOINN inside the graph, not {value!r} ' +
      '(the genetic algorithm grows in the Growing network window)',
  ),
  output: N_('growing network “{id}”: there is no output {value!r}'),
  schedule: N_('growing network “{id}”: there is no training order {value!r}'),
  rules: N_('growing network “{id}”: its growth rules are a list of names and numbers, not {value!r}'),
  rule: N_('growing network “{id}”: its algorithm has no growth rule {value!r}'),
};

interface GrowingSettings {
  algorithm: string;
  max_nodes: number;
  output: string;
  k: number;
  width: number;
  schedule: string;
  grow_epochs: number;
  rules: Record<string, number>;
}

/** isinstance(v, dict) for a value read from the graph. */
function isDict(v: PyVal): v is { readonly [k: string]: PyVal } {
  return v !== null && typeof v === 'object' && !Array.isArray(v) && !(v instanceof PyFloat) && !(v instanceof PyTuple);
}

export class GrowingNode extends LayerNode {
  settings(): GrowingSettings {
    const algorithm = str(this.p('algorithm', 'gng'));
    const output = str(this.p('output', 'soft'));
    const schedule = str(this.p('schedule', 'joint'));
    if (!(ALGORITHMS as readonly string[]).includes(algorithm)) throw this.wrong('algorithm', algorithm, 'algorithm');
    if (!(OUTPUTS as readonly string[]).includes(output)) throw this.wrong('output', output, 'output');
    if (!(SCHEDULES as readonly string[]).includes(schedule)) throw this.wrong('schedule', schedule, 'schedule');
    let rules = this.p('rules', {});
    if (!truthy(rules)) rules = {};
    if (!isDict(rules) || !Object.values(rules).every((v) => typeof v === 'number' || v instanceof PyFloat))
      throw this.wrong('rules', rules, 'rules');
    const bad = Object.keys(rules).filter((k) => !RULES[algorithm].includes(k));
    if (bad.length) throw this.wrong('rule', bad[0], 'rules');
    this.rulesInRange(algorithm, rules as Record<string, PyVal>);
    return {
      algorithm,
      max_nodes: Math.max(2, Math.min(MAX_NODES, int(this.p('max_nodes', 32)))),
      output,
      k: Math.max(1, Math.min(64, int(this.p('k', 4)))),
      width: Math.max(0.01, float(this.p('width', 1.0))),
      schedule,
      grow_epochs: Math.max(1, int(this.p('grow_epochs', 1))),
      rules: Object.fromEntries(Object.entries(rules).map(([k, v]) => [k, float(v)])),
    };
  }

  /** Stage 38 — a growth rule outside the range its field keeps, named, with a fix that gives it its starting value back. */
  rulesInRange(algorithm: string, rules: Record<string, PyVal>): void {
    for (const d of growRules(algorithm)) {
      if (!Object.prototype.hasOwnProperty.call(rules, d.key)) continue;
      const v = float(rules[d.key]);
      if (d.lo <= v && v <= d.hi) continue;
      const label = tr(d.label);
      const rule = tr('{name} must be from {lo} to {hi}, not {value}', { name: label, lo: d.lo, hi: d.hi, value: v });
      const rest = Object.fromEntries(Object.entries(rules).filter(([k]) => k !== d.key));
      throw new GraphError(tr('growing network “{id}”: {rule}', { id: this.id, rule }), {
        code: 'param_range',
        node_id: this.id,
        param: 'rules',
        fixes: [fx.setParam(this.id, 'rules', rest, tr('Set “{label}” to {value} (the default)', { label, value: d.value }))],
      });
    }
  }

  wrong(what: string, value: PyVal, param: string): GraphError {
    return new GraphError(tr(TEXTS[what], { id: this.id, value }), { code: 'param_choice', node_id: this.id, param });
  }

  outShape(inShape: Shape | null): Shape {
    const shape = this.requireShape(inShape, 1, N_('(a vector: put Flatten before it)'));
    const s = this.settings();
    if (s.output === 'distances') return [s.k];
    if (s.output === 'prototype') return [int(shape[0])];
    if (s.output === 'winner') return [1];
    return [s.max_nodes];
  }

  build(inShape: Shape | null): Built {
    this.requireShape(inShape, 1, N_('(a vector: put Flatten before it)'));
    this.settings();
    return { params: 0 }; // its nodes, edges and clusters are buffers
  }
}
register('GrowingNet', GrowingNode, { category: 'growing', label: 'Growing network' });

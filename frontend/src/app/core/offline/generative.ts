/**
 * Stage 36.2 — what training does with a graph, or why it cannot (mlconstructor/generative.py's resolve_task and
 * input_roles): classification or regression for one input, reconstruction for one input and an output of its
 * shape, diffusion for a noisy picture + a timestep (+ a class).
 */
import type { BuildResult } from './builder';
import { candleTask, wiredTask } from './datasets';
import { tr } from './i18n';
import { float, int, prod, truthy, type PyVal } from './py';
import type { GraphSpec, Params } from './spec';
import { getLayerCls } from './layers/registry';

export const TASKS = ['classification', 'reconstruction', 'diffusion', 'regression'] as const;

export interface TaskPlan {
  task: string | null;
  reason: string | null;
  code: string | null;
  image_input: string | null;
  timestep_input: string | null;
  class_input: string | null;
  class_rows: number;
  out_shape: number[];
  in_shapes: Record<string, number[]>;
  vae: boolean;
  sigmoid_out: boolean;
  /** Stage 39 — the layer `reason` is about (a PredictClean before the Output) */
  node: string | null;
}

export type InputRole = readonly [string, number];

const get = (params: Params, name: string, def: PyVal): PyVal =>
  Object.prototype.hasOwnProperty.call(params, name) ? params[name] : def;

/** What each Input feeds: ("tokens", vocab), ("timestep", top) or ("noise", 0). */
export function inputRoles(spec: GraphSpec, build: BuildResult): Map<string, InputRole> {
  const nodes = new Map(spec.nodes.map((n) => [n.id, n]));
  const roles = new Map<string, InputRole>();
  for (const inp of build.inputs) {
    let role: InputRole = ['noise', 0];
    for (const [src, dst] of spec.edges) {
      if (src !== inp.id || !nodes.has(dst)) continue;
      const node = nodes.get(dst)!;
      if (node.type === 'Embedding') {
        role = ['tokens', int(get(node.params, 'num_embeddings', 2))];
        break;
      }
      if (node.type === 'TimestepEmbedding') {
        role = ['timestep', float(get(node.params, 'time_factor', 1.0)) >= 100 ? 1 : 1000];
        break;
      }
      const layer = new (getLayerCls(node.type))(node.id, node.params);
      const ports = layer.inputPorts();
      const preds = spec.edges.filter(([, d]) => d === dst).map(([s]) => s);
      if (ports.length && preds.length === ports.length && ports[preds.indexOf(src)] === 'timestep') {
        role = ['timestep', int(get(node.params, 'steps', 1000))];
        break;
      }
    }
    roles.set(inp.id, role);
  }
  return roles;
}

const shapeText = (shape: readonly number[]): string => (shape.length ? shape.map((d) => String(int(d))).join('×') : '()');
const same = (a: readonly number[] | undefined, b: readonly number[]): boolean =>
  a !== undefined && a.length === b.length && a.every((d, i) => d === b[i]);

function hasSampler(spec: GraphSpec): boolean {
  for (const n of spec.nodes) {
    if (n.type === 'Reparameterize') return true;
    if (n.type === 'Repeat') {
      const layers = get(n.params, 'layers', []);
      const list = truthy(layers) && Array.isArray(layers) ? (layers as PyVal[]) : [];
      if (list.some((l) => l && typeof l === 'object' && !Array.isArray(l) && (l as Params)['type'] === 'Reparameterize')) return true;
    }
  }
  return false;
}

/** resolve_task: train.task when given, else the one the graph's shape asks for. */
/** Stage 39 — the PredictClean nearest the Output on its way back, if there is one. */
function cleanerBefore(spec: GraphSpec, outId: string): string | null {
  const seen = new Set([outId]);
  const types = new Map(spec.nodes.map((n) => [n.id, n.type]));
  let todo = [outId];
  while (todo.length) {
    const nxt: string[] = [];
    for (const d of todo)
      for (const [s, dd] of spec.edges)
        if (dd === d && !seen.has(s)) {
          if (types.get(s) === 'PredictClean') return s;
          seen.add(s);
          nxt.push(s);
        }
    todo = nxt;
  }
  return null;
}

export function resolveTask(spec: GraphSpec, build: BuildResult): TaskPlan {
  let want = (spec.train.task as string) || 'auto';
  if (want === 'auto') want = wiredTask(spec.train) || candleTask(spec.train) || 'auto';
  const inputs = build.inputs ?? [];
  const inShapes: Record<string, number[]> = {};
  for (const i of inputs) inShapes[i.id] = i.shape.map((d) => int(d));
  const outNode = spec.nodes.find((n) => n.type === 'Output') ?? null;
  const anyShape = outNode !== null && truthy(get(outNode.params, 'any_shape', false));
  const outLayer = outNode !== null ? build.layers.find((s) => s.id === outNode.id) : undefined;
  const outShape = outLayer && outLayer.out_shape ? [...outLayer.out_shape] : [];
  const beforeOut = outNode !== null ? spec.edges.filter(([, d]) => d === outNode.id).map(([s]) => s) : [];
  const sigmoidOut = beforeOut.length > 0 && (spec.nodes.find((n) => n.id === beforeOut[0])?.type ?? '') === 'Sigmoid';
  const names = inputs.map((i) => i.name || i.id).join(', ');
  const plan = (o: Partial<TaskPlan>): TaskPlan => ({
    task: null,
    reason: null,
    code: null,
    image_input: null,
    timestep_input: null,
    class_input: null,
    class_rows: 0,
    vae: false,
    out_shape: outShape,
    in_shapes: inShapes,
    sigmoid_out: sigmoidOut,
    node: null,
    ...o,
  });

  if (inputs.length === 1 && want === 'regression' && !anyShape) return plan({ task: 'regression', image_input: inputs[0].id });
  if (inputs.length === 1 && (want === 'auto' || want === 'classification') && !anyShape)
    return plan({ task: 'classification', image_input: inputs[0].id });
  if (inputs.length === 1 && (want === 'auto' || want === 'reconstruction') && anyShape) {
    if (same(inShapes[inputs[0].id], outShape))
      return plan({ task: 'reconstruction', image_input: inputs[0].id, vae: hasSampler(spec) });
    return plan({
      code: 'task_output_shape',
      reason: tr(
        "This network's output is {out_shape} — a picture, a latent or points, not one score per class. To learn to reconstruct its input, the output must have the input's shape ({shape}). As it is, it builds, runs once on random inputs (Run once) and exports.",
        { out_shape: shapeText(outShape), shape: shapeText(inShapes[inputs[0].id]) },
      ),
    });
  }
  if (inputs.length === 1) {
    if (want === 'reconstruction')
      return plan({
        code: 'task_needs_any_shape',
        reason: tr("To learn to reconstruct its input, set the Output to “Any shape” and give it the input's shape."),
      });
    return plan({
      code: 'task_any_shape_on',
      reason: tr(
        "Classification needs one score per class: switch the Output's “Any shape” off (or let the task be chosen automatically).",
      ),
    });
  }

  // several inputs: diffusion is the only way to train them here
  const roles = inputRoles(spec, build);
  const times = inputs.filter((i) => roles.get(i.id)![0] === 'timestep');
  const classes = inputs.filter((i) => roles.get(i.id)![0] === 'tokens' && prod(inShapes[i.id]) === 1);
  const isTime = (i: { id: string }) => times.some((t) => t.id === i.id);
  const isClass = (i: { id: string }) => classes.some((t) => t.id === i.id);
  const images = inputs.filter((i) => same(inShapes[i.id], outShape) && !isTime(i) && !isClass(i));
  let problem: string | null = null;
  if (want !== 'auto' && want !== 'diffusion') problem = tr('the task is set to {want}, which takes one input', { want });
  else if (!anyShape) problem = tr('its Output is not “Any shape” (it should give a picture: the noise it sees)');
  else if (times.length !== 1)
    problem = !times.length
      ? tr('none of its inputs is a timestep (an Input [1] into a Timestep embedding or a U-Net\'s “timestep”)')
      : tr('it has more than one timestep input');
  else if (!images.length)
    problem = tr("none of its inputs has the output's shape {out_shape} (the noisy picture)", { out_shape: shapeText(outShape) });
  else if (classes.length > 1) problem = tr('it has more than one class input');
  else {
    const others = inputs.filter((i) => i.id !== images[0].id && !isTime(i) && !isClass(i));
    if (others.length)
      problem = tr('it also takes {v}, which diffusion training here cannot fill', { v: others.map((i) => i.name || i.id).join(', ') });
  }
  if (problem === null) {
    const cleaner = cleanerBefore(spec, outNode!.id);
    if (cleaner !== null)
      // Stage 39: the output would be a clean picture, compared with the noise
      return plan({
        code: 'task_predict_clean',
        node: cleaner,
        reason: tr(
          'This network would learn by diffusion: training shows it a noisy picture and compares its output with the noise in it. But its output comes through “{id}” (PredictClean), which turns the predicted noise into a clean picture, so training would fit that picture to the noise. Connect the denoiser straight to the Output: drawing in the editor works out the clean picture itself. As it is, it builds, runs once on random inputs (Run once) and exports.',
          { id: cleaner },
        ),
      });
    let rows = 0;
    if (classes.length) {
      let emb = null;
      outer: for (const [s, d] of spec.edges) {
        if (s !== classes[0].id) continue;
        for (const n of spec.nodes)
          if (n.id === d && n.type === 'Embedding') {
            emb = n;
            break outer;
          }
      }
      rows = emb !== null ? int(get(emb.params, 'num_embeddings', 0)) : 0;
    }
    return plan({
      task: 'diffusion',
      image_input: images[0].id,
      timestep_input: times[0].id,
      class_input: classes.length ? classes[0].id : null,
      class_rows: rows,
    });
  }
  return plan({
    code: 'task_inputs',
    reason: tr(
      'This network takes {inputs} inputs ({names}). Training here learns from one input (to classify it or to reconstruct it), or learns to generate by diffusion — a noisy picture, a timestep and maybe a class in, a picture of the same shape out — but {problem}. It builds, runs once on random inputs (Run once) and exports.',
      { inputs: inputs.length, names, problem },
    ),
  });
}

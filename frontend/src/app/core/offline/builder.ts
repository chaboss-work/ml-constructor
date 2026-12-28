/**
 * Stage 36.2 — the graph's shapes, connections and weights, worked out in the editor (mlconstructor/builder.py).
 *
 * plan() propagates the shapes and resolves every connection's transform (tolerantly: every problem is
 * collected, nodes below a broken one get no shape); build() adds what making the modules would tell — the
 * weights of each layer and connection, a tied head's sizes — without making any.
 */
import * as fx from './fx';
import { plural, tr, trOpt } from './i18n';
import { PyError, eq, prod, str, type PyVal } from './py';
import { AUTO, TRANSFORMS, projectionParams, resolveMerge, resolveSingle, type ParamDefInfo, type Resolved, type Target } from './connections';
import { GraphError, ShapeError, sameShape, type Shape } from './shapes';
import type { GraphSpec, Params } from './spec';
import { LayerNode, type Built } from './layers/base';
import { getLayerCls } from './layers/registry';

class UnknownNode extends LayerNode {
  static override typeName = 'Unknown';
  constructor(
    id: string,
    params: Params | null,
    readonly wanted: string,
  ) {
    super(id, params);
  }
  unknown(): never {
    throw new GraphError(
      tr('“{id}” is a layer of type {wanted!r}, which this version of the app does not have', { id: this.id, wanted: this.wanted }),
      {
        code: 'unknown_layer',
        node_id: this.id,
        fixes: [fx.fix(tr('Delete “{id}” (keep its connections flowing)', { id: this.id }), fx.opRemoveNode(this.id, true))],
      },
    );
  }
  outShape(): Shape {
    this.unknown();
  }
  build(): Built | null {
    this.unknown();
  }
}

export function isUnknown(node: LayerNode): boolean {
  return node instanceof UnknownNode;
}

function nodeFromSpec(n: { id: string; type: string; params: Params }, tolerant: boolean): LayerNode {
  try {
    const cls = getLayerCls(n.type);
    return new cls(n.id, n.params);
  } catch (e) {
    if (!(e instanceof PyError) || e.pyType !== 'KeyError') throw e;
    const node = new UnknownNode(n.id, n.params, n.type);
    if (tolerant) return node;
    return node.unknown();
  }
}

function findCycle(ids: string[], succ: Map<string, string[]>, left: Set<string>): [string, string][] {
  const colour = new Map<string, number>();
  const stack: string[] = [];
  const visit = (n: string): [string, string][] | null => {
    colour.set(n, 1);
    stack.push(n);
    for (const m of succ.get(n)!) {
      if (!left.has(m)) continue;
      if (colour.get(m) === 1) {
        const loop = [...stack.slice(stack.indexOf(m)), m];
        return loop.slice(0, -1).map((a, i) => [a, loop[i + 1]] as [string, string]);
      }
      if (!colour.has(m)) {
        const found = visit(m);
        if (found) return found;
      }
    }
    stack.pop();
    colour.set(n, 2);
    return null;
  };
  for (const n of ids)
    if (left.has(n) && !colour.has(n)) {
      const found = visit(n);
      if (found) return found;
    }
  return [];
}

export interface Topology {
  order: string[];
  preds: Map<string, string[]>;
  succ: Map<string, string[]>;
}

export function topology(spec: GraphSpec): Topology {
  const ids = spec.nodes.map((n) => n.id);
  const idset = new Set(ids);
  if (idset.size !== ids.length) {
    const seen = new Set<string>();
    const dup = ids.find((i) => (seen.has(i) ? true : (seen.add(i), false)))!;
    const dupType = spec.nodes.filter((n) => n.id === dup).slice(-1)[0].type;
    const newId = fx.freshId(ids, dupType);
    throw new GraphError(tr('two nodes are called “{dup}”', { dup }), {
      code: 'duplicate_id',
      node_id: dup,
      fixes: [fx.fix(tr('Rename the second “{dup}” to “{new_id}”', { dup, new_id: newId }), fx.opRenameNode(dup, 1, newId))],
    });
  }
  const indeg = new Map(ids.map((i) => [i, 0]));
  const succ = new Map(ids.map((i) => [i, [] as string[]]));
  const preds = new Map(ids.map((i) => [i, [] as string[]]));
  for (const [src, dst] of spec.edges) {
    if (!idset.has(src) || !idset.has(dst)) {
      const missing = !idset.has(src) ? src : dst;
      throw new GraphError(
        tr('the connection {src} → {dst} leads to “{missing}”, which is not in the graph', { src, dst, missing }),
        {
          code: 'unknown_node',
          edge: [src, dst],
          node_id: idset.has(dst) ? dst : idset.has(src) ? src : null,
          fixes: [fx.fix(tr('Remove the connection {src} → {dst}', { src, dst }), fx.opRemoveEdge(src, dst))],
        },
      );
    }
    succ.get(src)!.push(dst);
    preds.get(dst)!.push(src);
    indeg.set(dst, indeg.get(dst)! + 1);
  }
  const queue = ids.filter((i) => indeg.get(i) === 0);
  const order: string[] = [];
  const deg = new Map(indeg);
  while (queue.length) {
    const n = queue.shift()!;
    order.push(n);
    for (const m of succ.get(n)!) {
      deg.set(m, deg.get(m)! - 1);
      if (deg.get(m) === 0) queue.push(m);
    }
  }
  if (order.length !== ids.length) {
    const placed = new Set(order);
    const loop = findCycle(ids, succ, new Set(ids.filter((i) => !placed.has(i))));
    const names = loop.length ? [...loop.map(([s]) => s), loop[0][0]].join(' → ') : '';
    const [s, d] = loop.length ? loop[loop.length - 1] : [null, null];
    throw new GraphError(names ? tr('the connections go round in a circle: {names}', { names }) : tr('the graph has a cycle'), {
      code: 'cycle',
      edge: loop.length ? [s!, d!] : null,
      node_id: d,
      fixes: loop.length ? [fx.fix(tr('Remove the connection {s} → {d}', { s, d }), fx.opRemoveEdge(s!, d!))] : [],
    });
  }
  return { order, preds, succ };
}

const ekey = (s: string, t: string) => `${s}\u0000${t}`;

export function edgeSettingsMap(spec: GraphSpec): Map<string, [string, Params]> {
  return new Map(spec.edge_settings.map((s) => [ekey(s.source, s.target), [s.transform || AUTO, { ...s.params }]]));
}

export interface GraphPlan {
  nodes: Map<string, LayerNode>;
  order: string[];
  preds: Map<string, string[]>;
  succ: Map<string, string[]>;
  input_id: string | null;
  output_id: string | null;
  input_ids: string[];
  port_in: Map<string, Shape[]>;
  node_in: Map<string, Shape | null>;
  out_shapes: Map<string, Shape>;
  edges: Map<string, Resolved>;
  errors: GraphError[];
}

function at(exc: GraphError, nid: string): GraphError {
  if (exc.node_id === null) exc.node_id = nid;
  return exc;
}

/** One input of a several-input layer, as its connection sees it. */
export class PortTarget implements Target {
  readonly typeName: string;
  constructor(
    readonly node: LayerNode,
    readonly index: number,
  ) {
    this.typeName = tr('{type}, input “{port}”', { type: node.typeName, port: node.inputPorts()[index] }); // Stage 39: in the screen's language
  }
  outShape(shape: Shape): Shape {
    return this.node.checkPort(this.index, shape);
  }
}

const portsText = (ports: readonly string[]) => ports.map((p) => `“${p}”`).join(', ');

export function planGraph(spec: GraphSpec, tolerant = false): GraphPlan {
  const nodes = new Map<string, LayerNode>();
  for (const n of spec.nodes) nodes.set(n.id, nodeFromSpec(n, tolerant));
  // a duplicate id keeps the last node of that id, as the backend's dict does; topology() then refuses it
  const { order, preds, succ } = topology(spec);
  const plan: GraphPlan = {
    nodes,
    order,
    preds,
    succ,
    input_id: null,
    output_id: null,
    input_ids: [],
    port_in: new Map(),
    node_in: new Map(),
    out_shapes: new Map(),
    edges: new Map(),
    errors: [],
  };
  const settings = edgeSettingsMap(spec);
  const setting = (p: string, nid: string): [string, Params] => settings.get(ekey(p, nid)) ?? [AUTO, {}];
  const fail = (exc: GraphError) => {
    if (!tolerant) throw exc;
    plan.errors.push(exc);
  };
  const sourceIds = [...nodes.keys()].filter((i) => !nodes.get(i)!.needsInput);
  plan.input_ids = sourceIds;
  if (sourceIds.length) plan.input_id = sourceIds[0];
  else
    fail(
      new ShapeError(tr('the graph has no Input node'), {
        code: 'no_input',
        hint: tr('Add an Input node — it declares the shape of one example.'),
      }),
    );
  const sinks = [...nodes.keys()].filter((i) => succ.get(i)!.length === 0);
  const outs = sinks.filter((i) => nodes.get(i)!.typeName === 'Output');
  const outputs = outs.length ? outs : sinks;
  if (outputs.length === 1) plan.output_id = outputs[0];
  else {
    const ends = outputs.map((i) => `“${i}”`).join(', ');
    fail(
      new ShapeError(
        outputs.length
          ? tr('the graph must end in one Output, but it has {outputs} ends: {ends}', { outputs: outputs.length, ends })
          : tr('the graph has no end'),
        {
          code: 'several_outputs',
          node_id: outputs.length ? outputs[outputs.length - 1] : null,
          hint: tr('Connect every branch onward so that the graph ends in a single Output node.'),
          facts: { ends: outputs },
        },
      ),
    );
  }
  for (const nid of order) {
    const node = nodes.get(nid)!;
    const ps = preds.get(nid)!;
    try {
      if (node instanceof UnknownNode) node.unknown();
      node.checkSettings(); // Stage 38: a setting outside its field's range, before anything reads it
      if (!node.needsInput) {
        if (ps.length)
          throw new ShapeError(
            ps.length === 1
              ? tr('“{nid}” is an {type_name} — where the data enters — but {n} connection goes into it', {
                  nid,
                  type_name: node.typeName,
                  n: ps.length,
                })
              : tr('“{nid}” is an {type_name} — where the data enters — but {connections} go into it', {
                  nid,
                  type_name: node.typeName,
                  connections: plural(ps.length, 'connection'),
                }),
            {
              code: 'input_has_input',
              fixes: [
                fx.fix(
                  ps.length === 1 ? tr('Remove the connection into the Input') : tr('Remove the connections into the Input'),
                  ...ps.map((p) => fx.opRemoveEdge(p, nid)),
                ),
              ],
            },
          );
        plan.out_shapes.set(nid, node.outShape(null));
        plan.node_in.set(nid, null);
      } else if (node.inputPorts().length) {
        const ports = node.inputPorts();
        if (ps.length !== ports.length)
          throw new ShapeError(
            ps.length === 1
              ? tr('{nid} ({type_name}) takes {inputs} — {names} — but {ps} is connected', {
                  nid,
                  type_name: node.typeName,
                  inputs: plural(ports.length, 'input'),
                  names: portsText(ports),
                  ps: ps.length,
                })
              : tr('{nid} ({type_name}) takes {inputs} — {names} — but {ps} are connected', {
                  nid,
                  type_name: node.typeName,
                  inputs: plural(ports.length, 'input'),
                  names: portsText(ports),
                  ps: ps.length,
                }),
            {
              code: node.typeName === 'Repeat' ? 'block_needs_input' : 'ports_count',
              hint: tr('Connect them in this order: {ports} (the first connection feeds “{ports2}”).', {
                ports: ports.join(' → '),
                ports2: ports[0],
              }),
              facts: { ports: [...ports], connected: [...ps] },
            },
          );
        if (ps.some((p) => !plan.out_shapes.has(p))) continue;
        const resolved = ps.map((p, i) => {
          const [kind, params] = setting(p, nid);
          return resolveSingle(kind, params, plan.out_shapes.get(p)!, new PortTarget(node, i), [p, nid]);
        });
        const shapesIn = resolved.map((r) => r.out_shape);
        const out = node.outShapePorts(shapesIn);
        ps.forEach((p, i) => plan.edges.set(ekey(p, nid), resolved[i]));
        plan.port_in.set(nid, shapesIn);
        plan.node_in.set(nid, shapesIn[0]);
        plan.out_shapes.set(nid, out);
      } else if (node.isMerge) {
        if (ps.length < 2)
          throw new ShapeError(
            ps.length === 1
              ? tr('{nid} ({type_name}) combines several branches, but only {ps} is connected', { nid, type_name: node.typeName, ps: ps.length })
              : tr('{nid} ({type_name}) combines several branches, but only {ps} are connected', { nid, type_name: node.typeName, ps: ps.length }),
            { code: 'merge_needs_two', hint: tr('Connect at least two branches into it.') },
          );
        if (ps.some((p) => !plan.out_shapes.has(p))) continue;
        const resolved = resolveMerge(
          ps.map((p) => setting(p, nid)),
          ps.map((p) => plan.out_shapes.get(p)!),
          node,
          ps,
        );
        ps.forEach((p, i) => plan.edges.set(ekey(p, nid), resolved[i]));
        plan.out_shapes.set(nid, node.outShapeMerge(resolved.map((r) => r.out_shape)));
        plan.node_in.set(nid, null);
      } else {
        if (!ps.length)
          throw new ShapeError(tr('{nid} ({type_name}) has no input', { nid, type_name: node.typeName }), {
            code: 'no_connection',
            hint: tr("Connect a layer to it: click that layer's bottom port, then this layer's top port."),
          });
        if (ps.length > 1)
          throw new ShapeError(tr('{nid} ({type_name}) takes one input, but {ps} are connected', { nid, type_name: node.typeName, ps: ps.length }), {
            code: 'too_many_inputs',
            hint: tr('To combine branches, connect them into an Add or Concat node, and that node into this layer.'),
          });
        if (!plan.out_shapes.has(ps[0])) continue;
        const [kind, params] = setting(ps[0], nid);
        const r = resolveSingle(kind, params, plan.out_shapes.get(ps[0])!, node, [ps[0], nid]);
        plan.edges.set(ekey(ps[0], nid), r);
        plan.node_in.set(nid, r.out_shape);
        plan.out_shapes.set(nid, node.outShape(r.out_shape));
      }
    } catch (e) {
      if (e instanceof GraphError) fail(at(e, nid));
      else if (e instanceof PyError && (e.pyType === 'ValueError' || e.pyType === 'TypeError'))
        fail(
          new GraphError(tr('{nid} ({type_name}): a setting is not valid — {exc}', { nid, type_name: node.typeName, exc: e.message }), {
            code: 'param_range',
            node_id: nid,
          }),
        );
      else throw e;
    }
  }
  return plan;
}

// --------------------------------------------------------------------------- //
// The summary: every layer's and connection's weights (no module is made)
// --------------------------------------------------------------------------- //
export interface LayerSummary {
  id: string;
  type: string;
  in_shape: number[] | null;
  out_shape: number[] | null;
  num_params: number;
}

export interface EdgeSummary {
  source: string;
  target: string;
  transform: string;
  auto: boolean;
  label: string;
  params: Params;
  in_shape: number[];
  out_shape: number[];
  num_params: number;
  port: string | null;
}

export interface InputSummary {
  id: string;
  name: string;
  shape: number[];
}

export interface BuildResult {
  ok: boolean;
  order: string[];
  layers: LayerSummary[];
  total_params: number;
  edges: EdgeSummary[];
  trainable: boolean;
  max_train_params: number | null;
  inputs: InputSummary[];
  runnable: boolean;
  train_note: string | null;
  task: string | null;
}

function tieHeads(plan: GraphPlan, built: Map<string, Built | null>, summaries: LayerSummary[]): void {
  const heads = plan.order.filter((nid) => plan.nodes.get(nid)!.typeName === 'LMHead' && plan.nodes.get(nid)!.pBool('tie_embedding', false));
  if (!heads.length) return;
  const embId = plan.order.find((nid) => plan.nodes.get(nid)!.typeName === 'Embedding') ?? null;
  for (const nid of heads) {
    const untie = fx.setParam(nid, 'tie_embedding', false, tr('Switch off “Tie to the Embedding”'));
    if (embId === null)
      throw new ShapeError(tr('LM head {nid!r} is tied to the Embedding, but the graph has no Embedding', { nid }), {
        code: 'tie_no_embedding',
        param: 'tie_embedding',
        fixes: [untie],
        node_id: nid,
        hint: tr('Add an Embedding at the start of the network, or switch off "Tie to the Embedding".'),
      });
    const table = built.get(embId)!.table!;
    const head = built.get(nid)!.weight!;
    if (!sameShape(table, head)) {
      const fixes = [untie];
      if (table[1] === head[1])
        fixes.unshift(fx.setParam(nid, 'vocab', table[0], tr("Set the head's vocabulary to {int}, as the embedding's", { int: table[0] })));
      throw new ShapeError(
        tr(
          "LM head {nid!r} is tied to the Embedding {emb_id!r}, but their sizes differ: the embedding is {v} x {v2} (vocabulary x size) and the head needs {v3} x {v4}",
          { nid, emb_id: embId, v: table[0], v2: table[1], v3: head[0], v4: head[1] },
        ),
        { code: 'tie_size', param: 'vocab', fixes, node_id: nid, hint: tr("Give the head the embedding's vocabulary size, or untie it.") },
      );
    }
    for (const s of summaries) if (s.id === nid) s.num_params = 0;
  }
}

/** What the connection src -> dst does, for the editor; null when the plan could not work it out. `nparams`: its weights
 * as built (none given: counted from the shapes). */
export function edgeSummary(plan: GraphPlan, src: string, dst: string, nparams: number | null = null): EdgeSummary | null {
  const r = plan.edges.get(ekey(src, dst));
  if (!r) return null;
  const port = plan.port_in.has(dst) ? plan.nodes.get(dst)!.inputPorts()[plan.preds.get(dst)!.indexOf(src)] : null;
  const badge = r.transform.badge(r.in_shape);
  return {
    source: src,
    target: dst,
    transform: r.transform.kind,
    auto: r.auto,
    label: port ? (badge ? `${badge} · ${port}` : port) : badge,
    port,
    params: r.transform.resolvedParams(r.in_shape),
    in_shape: [...r.in_shape],
    out_shape: [...r.out_shape],
    num_params: nparams ?? (r.transform.kind === 'project' ? projectionParams(r.in_shape, r.out_shape) : 0),
  };
}

/** What build_model tells: every layer's and connection's weights, the inputs — raising what making the modules would. */
export function buildModel(spec: GraphSpec, given: GraphPlan | null = null): BuildResult {
  const plan = given === null || given.errors.length ? planGraph(spec) : given;
  const built = new Map<string, Built | null>();
  const summaries: LayerSummary[] = [];
  for (const nid of plan.order) {
    const node = plan.nodes.get(nid)!;
    let mod: Built | null = null;
    if (!node.isMerge) {
      try {
        mod = plan.port_in.has(nid) ? node.buildPorts(plan.port_in.get(nid)!) : node.build(plan.node_in.get(nid) ?? null);
      } catch (e) {
        if (e instanceof GraphError) throw at(e, nid);
        throw e;
      }
    }
    built.set(nid, mod);
    const inShape = plan.node_in.get(nid);
    const outShape = plan.out_shapes.get(nid);
    summaries.push({
      id: nid,
      type: node.typeName,
      in_shape: inShape ? [...inShape] : null,
      out_shape: outShape ? [...outShape] : null,
      num_params: mod ? mod.params : 0,
    });
  }
  tieHeads(plan, built, summaries);
  const edgeSummaries: EdgeSummary[] = [];
  for (const [src, dst] of spec.edges) {
    const r = plan.edges.get(ekey(src, dst));
    if (!r) continue;
    edgeSummaries.push(edgeSummary(plan, src, dst, r.transform.build(r.in_shape) ?? 0)!);
  }
  const total = summaries.reduce((a, s) => a + s.num_params, 0) + edgeSummaries.reduce((a, e) => a + e.num_params, 0);
  const inputs = plan.input_ids.map((i) => ({ id: i, name: str(plan.nodes.get(i)!.p('name', '') || ''), shape: [...plan.out_shapes.get(i)!] }));
  return {
    ok: true,
    order: [...plan.order],
    layers: summaries,
    total_params: total,
    edges: edgeSummaries,
    trainable: true,
    max_train_params: null,
    inputs,
    runnable: true,
    train_note: null,
    task: null,
  };
}

// --------------------------------------------------------------------------- //
// The connection inspector: every way one edge could reshape its data
// --------------------------------------------------------------------------- //
export interface ConnectionOption {
  transform: string;
  label: string;
  description: string;
  learnable: boolean;
  params: ParamDefInfo[];
  presets: Params[];
  fits: boolean;
  out_shape: number[] | null;
  note: string | null;
}

export interface ConnectionOptions {
  source: string;
  target: string;
  in_shape: number[] | null;
  current: string;
  current_params: Params;
  auto_transform: string | null;
  auto_params: Params;
  auto_out_shape: number[] | null;
  problem: string | null;
  options: ConnectionOption[];
}

/** LayerNode.nearShapes, or nothing when the layer's own settings cannot be read. */
function nearShapes(node: LayerNode, shape: Shape): Shape[] {
  try {
    return node.nearShapes([...shape]);
  } catch (e) {
    if (e instanceof GraphError || (e instanceof PyError && (e.pyType === 'ValueError' || e.pyType === 'TypeError'))) return [];
    throw e;
  }
}

export function connectionOptions(spec: GraphSpec, source: string, target: string): ConnectionOptions {
  if (!spec.edges.some((e) => e[0] === source && e[1] === target))
    throw new PyError('ValueError', tr('there is no connection {source} → {target} in this graph', { source, target }));
  const plan = planGraph(spec, true);
  const settings = edgeSettingsMap(spec);
  const [kind, params] = settings.get(ekey(source, target)) ?? [AUTO, {}];
  const res: ConnectionOptions = {
    source,
    target,
    in_shape: null,
    current: kind,
    current_params: params,
    auto_transform: null,
    auto_params: {},
    auto_out_shape: null,
    problem: null,
    options: [],
  };
  const problems = plan.errors.filter(
    (e) => (e.edge !== null && e.edge[0] === source && e.edge[1] === target) || (e.edge === null && e.node_id === target),
  );
  res.problem = problems.length ? problems[0].message : null;
  const inShape = plan.out_shapes.get(source);
  if (inShape === undefined) {
    res.problem = res.problem || tr('the shape arriving here is unknown until the layers before it work');
    return res;
  }
  res.in_shape = [...inShape];
  const node = plan.nodes.get(target)!;
  const preds = plan.preds.get(target)!;
  const ported = node.inputPorts().length > 0 && preds.length === node.inputPorts().length;
  const single: Target = ported ? new PortTarget(node, preds.indexOf(source)) : node;
  const otherInputs = (): (Shape | null)[] | null => {
    const shapes: (Shape | null)[] = [];
    for (const p of preds) {
      if (p === source) shapes.push(null);
      else if (plan.edges.has(ekey(p, target))) shapes.push(plan.edges.get(ekey(p, target))!.out_shape);
      else if (plan.out_shapes.has(p)) shapes.push(plan.out_shapes.get(p)!);
      else return null;
    }
    return shapes;
  };
  const fits = (adapted: Shape): [boolean, string | null] => {
    try {
      if (node.isMerge) {
        const shapes = otherInputs();
        if (shapes === null) return [true, null];
        node.outShapeMerge(shapes.map((s) => (s === null ? adapted : s)));
      } else single.outShape(adapted);
      return [true, null];
    } catch (e) {
      if (e instanceof GraphError) return [false, e.message];
      throw e;
    }
  };
  let ref: Shape | null = null;
  try {
    if (node.isMerge) {
      const shapesIn = preds.map((p) => plan.out_shapes.get(p) ?? null);
      if (shapesIn.every((s) => s !== null)) {
        const chosen = preds.map((p) => (p !== source ? (settings.get(ekey(p, target)) ?? [AUTO, {}]) : [AUTO, {}]) as [string, Params]);
        const resolved = resolveMerge(chosen, shapesIn as Shape[], node, preds);
        const mine = resolved[preds.indexOf(source)];
        res.auto_transform = mine.transform.kind;
        res.auto_params = mine.transform.resolvedParams(mine.in_shape);
        res.auto_out_shape = [...mine.out_shape];
        const others = resolved.filter((_, i) => preds[i] !== source).map((r) => r.out_shape);
        ref = others.length ? others[0] : null;
      }
    } else {
      const mine = resolveSingle(AUTO, {}, inShape, single, [source, target]);
      res.auto_transform = mine.transform.kind;
      res.auto_params = mine.transform.resolvedParams(inShape);
      res.auto_out_shape = [...mine.out_shape];
      ref = mine.out_shape;
    }
  } catch (e) {
    if (e instanceof GraphError) res.problem = res.problem || e.message;
    else throw e;
  }
  for (const cls of TRANSFORMS.values()) {
    if (!cls.accepts(inShape)) continue;
    let presets = cls.presets(inShape);
    if ((cls.kind === 'project' || cls.kind === 'reshape') && ref !== null) {
      const r = [...ref];
      presets = [{ shape: r }, ...presets.filter((p) => !eq(p['shape'] ?? null, r as PyVal))];
    } else if ((cls.kind === 'project' || cls.kind === 'reshape') && !node.isMerge && !ported) {
      // 27.12: nothing simpler fits — aim at what the layer takes (the same numbers in its shape: no weights)
      const near = nearShapes(node, inShape).filter((s) => cls.kind === 'project' || prod(s) === prod(inShape));
      presets = [...near.map((s) => ({ shape: [...s] })), ...presets];
    }
    let best: [Params, number[] | null, boolean, string | null] | null = null;
    for (const preset of presets.length ? presets : [{}]) {
      let out: Shape | null;
      let ok: boolean;
      let note: string | null;
      try {
        out = new cls(preset).outShape(inShape);
        [ok, note] = fits(out);
      } catch (e) {
        if (!(e instanceof GraphError)) throw e;
        [out, ok, note] = [null, false, e.message];
      }
      if (best === null || (ok && !best[2])) best = [preset, out !== null ? [...out] : null, ok, note];
      if (ok) break;
    }
    const [preset, out, ok, note] = best!;
    const ordered = [preset, ...presets.filter((p) => !eq(p, preset))];
    res.options.push({
      transform: cls.kind,
      label: tr(cls.label),
      description: tr(cls.description),
      learnable: cls.learnable,
      params: cls.paramDefs(inShape).map((p) => ({ ...p, label: trOpt(p.label) ?? null, help: trOpt(p.help ?? null) ?? null })),
      presets: ordered,
      fits: ok,
      out_shape: out,
      note,
    });
  }
  return res;
}

export { ekey };

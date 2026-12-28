/**
 * Stage 36.2 — one-click fixes, as the backend makes and applies them (mlconstructor/fixes.py).
 *
 * A fix is a label plus small graph edits; the diagnosis only offers a fix after applying it to a copy of the
 * graph and seeing the problem go, so the edits are applied here exactly as the backend applies them.
 */
import { noun, tr } from './i18n';
import { PyError, PyFloat, PyTuple, repr, str, type PyVal } from './py';
import type { Fix, Op } from './shapes';
import type { GraphSpec, NodeSpec, Params } from './spec';

export function fix(label: string, ...ops: Op[]): Fix {
  return { label, ops: ops.map((o) => ({ ...o })) };
}

function show(value: PyVal): PyVal {
  if (typeof value === 'boolean') return value ? tr('on') : tr('off');
  if (Array.isArray(value)) return (value as PyVal[]).map((v) => str(v)).join('×');
  if (typeof value === 'number' || value instanceof PyFloat) return value; // Stage 38: a number stays one, so Russian writes it 0,5
  return str(value);
}

// --- single edits -------------------------------------------------------------- //
export const opSetParam = (node: string, name: string, value: PyVal): Op => ({ op: 'set_param', node, name, value });
export const opSetInnerParam = (node: string, index: number, name: string, value: PyVal): Op => ({
  op: 'set_inner_param',
  node,
  index,
  name,
  value,
});
export const opAddInner = (node: string, type: string, params: Params = {}, index: number | null = null): Op => ({
  op: 'add_inner',
  node,
  type,
  params: { ...params },
  index,
});
export const opRemoveInner = (node: string, index: number): Op => ({ op: 'remove_inner', node, index });
export const opSetTransform = (source: string, target: string, transform: string, params: Params = {}): Op => ({
  op: 'set_transform',
  source,
  target,
  transform,
  params: { ...params },
});
export const opInsertNode = (source: string, target: string, id: string, type: string, params: Params = {}): Op => ({
  op: 'insert_node',
  source,
  target,
  id,
  type,
  params: { ...params },
});
export const opAddNode = (id: string, type: string, params: Params = {}, near: string | null = null): Op => ({
  op: 'add_node',
  id,
  type,
  params: { ...params },
  near,
});
export const opRemoveNode = (node: string, bridge = false): Op => ({ op: 'remove_node', node, bridge });
export const opAddEdge = (source: string, target: string): Op => ({ op: 'add_edge', source, target });
export const opRemoveEdge = (source: string, target: string): Op => ({ op: 'remove_edge', source, target });
export const opReorderInputs = (node: string, sources: string[]): Op => ({ op: 'reorder_inputs', node, sources: [...sources] });
export const opRenameNode = (node: string, occurrence: number, new_id: string): Op => ({
  op: 'rename_node',
  node,
  occurrence,
  new_id,
});
export const opSetTrain = (name: string, value: PyVal): Op => ({ op: 'set_train', name, value });
export const opUi = (action: string): Op => ({ op: 'ui', action });

// --- common fixes -------------------------------------------------------------- //
export function setParam(node: string, name: string, value: PyVal, label?: string | null): Fix {
  return fix(label || tr('Set {name} to {value}', { name, value: show(value) }), opSetParam(node, name, value));
}

export function setInnerParam(node: string, index: number, name: string, value: PyVal, label?: string | null): Fix {
  return fix(
    label || tr('Set {name} to {value} (layer {n} of the block)', { name, value: show(value), n: index + 1 }),
    opSetInnerParam(node, index, name, value),
  );
}

export const setTrain = (name: string, value: PyVal, label: string): Fix => fix(label, opSetTrain(name, value));
export const ui = (action: string, label: string): Fix => fix(label, opUi(action));

/** Divisors of n (and of `also`) closest to k — the nearest below and above, k itself left out — closest first. */
export function nearestDivisors(n: number, k: number, also: number | null = null): number[] {
  const divs: number[] = [];
  for (let d = 1; d <= n; d++) if (n % d === 0 && d !== k && (also === null || also % d === 0)) divs.push(d);
  const below = divs.filter((d) => d < k);
  const above = divs.filter((d) => d > k);
  const out = [...(below.length ? [below[below.length - 1]] : []), ...(above.length ? [above[0]] : [])];
  return out.sort((a, b) => Math.abs(a - k) - Math.abs(b - k) || b - a);
}

function singular(what: string): string {
  const words = what.split(' ');
  for (let i = 0; i < words.length; i++) {
    const w = words[i];
    if (w.endsWith('es') && /(ch|sh|x)$/.test(w.slice(0, -2))) {
      words[i] = w.slice(0, -2);
      break;
    }
    if (w.endsWith('s') && w.length > 2) {
      words[i] = w.slice(0, -1);
      break;
    }
  }
  return words.join(' ');
}

/** "6 numbers per head": `what` is (the noun, the rest) — the noun takes the number's form. */
export function countText(q: number, what: readonly [string, string] | string): string {
  if (Array.isArray(what)) {
    const [word, tail] = what as readonly [string, string];
    return `${q} ${noun(q, word)}${tr(tail)}`;
  }
  const w = what as string;
  return w ? `${q}${q !== 1 ? w : singular(w)}` : String(q);
}

/** "Set “Heads” to 5 (30 ÷ 5 = 6 numbers per head)" — the nearest values of the layer `node`'s setting `param` that
 * divide n, named as its field names it. */
export function divisorFixes(
  node: { readonly id: string; paramLabel(name: string): string },
  param: string,
  n: number,
  k: number,
  what: readonly [string, string] | string = '',
  also: number | null = null,
): Fix[] {
  const label = node.paramLabel(param);
  return nearestDivisors(n, k, also).map((d) => {
    const q = Math.floor(n / d);
    return setParam(node.id, param, d, tr('Set “{label}” to {d} ({n} ÷ {d} = {count})', { label, d, n, count: countText(q, what) }));
  });
}

/** A free node id, as the editor makes them: flatten_1, flatten_2… */
export function freshId(existing: Iterable<string>, typeName: string): string {
  const taken = new Set(existing);
  const base = typeName.toLowerCase();
  let k = 1;
  while (taken.has(`${base}_${k}`)) k += 1;
  return `${base}_${k}`;
}

// --- applying a fix to a graph -------------------------------------------------- //
/** A deep copy, as Python's deepcopy: a float stays a float (PyFloat) and a tuple a tuple — a JSON round trip
 * turned them into plain objects, and a fix setting 0.001 left the check a learning rate it could not read. */
function copy<T>(v: T): T {
  if (v === undefined || v === null || typeof v !== 'object' || v instanceof PyFloat || v instanceof PyTuple) return v;
  if (Array.isArray(v)) return v.map((x) => (x === undefined ? null : copy(x))) as T;
  const o: Record<string, unknown> = {};
  for (const [k, x] of Object.entries(v as Record<string, unknown>)) if (x !== undefined) o[k] = copy(x);
  return o as T;
}

/** A new graph with the fix's edits applied ("ui" edits change nothing); `spec` is not modified. */
export function applyFix(spec: GraphSpec, f: Fix): GraphSpec {
  return applyOps(spec, f.ops ?? []);
}

export function applyOps(spec: GraphSpec, ops: readonly Op[]): GraphSpec {
  let nodes: NodeSpec[] = spec.nodes.map((n) => ({ id: n.id, type: n.type, params: copy(n.params) }));
  let edges: [string, string][] = spec.edges.map((e) => [e[0], e[1]]);
  const key = (s: string, t: string) => `${s}\u0000${t}`;
  let settings = new Map<string, [string, string, string, Params]>(
    spec.edge_settings.map((s) => [key(s.source, s.target), [s.source, s.target, s.transform, copy(s.params)]]),
  );
  const train = copy(spec.train);
  const node = (nid: PyVal): NodeSpec => {
    const n = nodes.find((x) => x.id === nid);
    if (!n) throw new PyError('ValueError', tr('the fix names a node that is not in the graph: {nid!r}', { nid }));
    return n;
  };
  const innerLayers = (nid: PyVal): Params[] => {
    const n = node(nid);
    const layers = (((n.params['layers'] as Params[] | undefined) ?? []) as Params[]).map((l) => ({ ...l }));
    n.params['layers'] = layers;
    return layers;
  };
  const index = (v: PyVal, len: number): number => {
    const i = Number(v);
    const at = i < 0 ? len + i : i;
    if (!Number.isInteger(i) || at < 0 || at >= len) throw new PyError('IndexError', 'list index out of range');
    return at;
  };
  const has = (s: string, t: string) => edges.some((e) => e[0] === s && e[1] === t);
  for (const o of ops) {
    const kind = o['op'];
    if (kind === 'set_param') {
      node(o['node']).params[String(o['name'])] = copy(o['value']);
    } else if (kind === 'set_inner_param') {
      const layers = innerLayers(o['node']);
      const layer = layers[index(o['index'], layers.length)];
      layer['params'] = { ...((layer['params'] as Params) ?? {}), [String(o['name'])]: copy(o['value']) };
    } else if (kind === 'add_inner') {
      const layers = innerLayers(o['node']);
      const raw = o['index'];
      let at = raw === null || raw === undefined ? layers.length : Number(raw);
      if (at < 0) at = Math.max(0, layers.length + at);
      layers.splice(Math.min(at, layers.length), 0, { type: o['type'], params: copy((o['params'] as Params) ?? {}) });
    } else if (kind === 'remove_inner') {
      const layers = innerLayers(o['node']);
      layers.splice(index(o['index'], layers.length), 1);
    } else if (kind === 'set_transform') {
      const k = key(String(o['source']), String(o['target']));
      const t = o['transform'] === undefined ? 'auto' : String(o['transform']);
      if (t === 'auto') settings.delete(k);
      else settings.set(k, [String(o['source']), String(o['target']), t, copy((o['params'] as Params) ?? {})]);
    } else if (kind === 'insert_node') {
      const s = String(o['source']);
      const t = String(o['target']);
      const nw = String(o['id']);
      if (nodes.some((n) => n.id === nw)) throw new PyError('ValueError', tr('the fix adds a node whose id is taken: {new!r}', { new: nw }));
      nodes.push({ id: nw, type: String(o['type']), params: copy((o['params'] as Params) ?? {}) });
      const at = edges.findIndex((e) => e[0] === s && e[1] === t);
      if (at < 0) throw new PyError('ValueError', `${repr([s, t])} is not in list`);
      edges.splice(at, 1, [s, nw], [nw, t]);
      settings.delete(key(s, t));
    } else if (kind === 'add_node') {
      const id = String(o['id']);
      if (nodes.some((n) => n.id === id)) throw new PyError('ValueError', tr('the fix adds a node whose id is taken: {o!r}', { o: id }));
      nodes.push({ id, type: String(o['type']), params: copy((o['params'] as Params) ?? {}) });
    } else if (kind === 'remove_node') {
      const nid = String(o['node']);
      node(nid);
      const ins = edges.filter((e) => e[1] === nid).map((e) => e[0]);
      const next: [string, string][] = [];
      for (const [s, d] of edges) {
        if (d === nid) continue;
        if (s === nid) {
          if (o['bridge'] && ins.length === 1 && !next.some((e) => e[0] === ins[0] && e[1] === d) && !has(ins[0], d))
            next.push([ins[0], d]);
          continue;
        }
        next.push([s, d]);
      }
      edges = next;
      nodes = nodes.filter((n) => n.id !== nid);
      settings = new Map([...settings].filter(([, v]) => v[0] !== nid && v[1] !== nid));
    } else if (kind === 'add_edge') {
      const s = String(o['source']);
      const t = String(o['target']);
      if (!has(s, t)) edges.push([s, t]);
    } else if (kind === 'remove_edge') {
      const s = String(o['source']);
      const t = String(o['target']);
      edges = edges.filter((e) => !(e[0] === s && e[1] === t));
      settings.delete(key(s, t));
    } else if (kind === 'reorder_inputs') {
      const nid = String(o['node']);
      const order = ((o['sources'] as string[]) ?? []).map(String);
      const current = edges.filter((e) => e[1] === nid).map((e) => e[0]);
      if ([...current].sort().join('\u0000') !== [...order].sort().join('\u0000'))
        throw new PyError('ValueError', tr('the fix reorders inputs {nid!r} does not have: {order}', { nid, order }));
      let i = 0;
      edges = edges.map(([s, d]) => (d === nid ? [order[i++], d] : [s, d]));
    } else if (kind === 'rename_node') {
      let seen = 0;
      const occurrence = o['occurrence'] === undefined ? 1 : Number(o['occurrence']);
      for (const n of nodes) {
        if (n.id === o['node']) {
          if (seen === occurrence) {
            n.id = String(o['new_id']);
            break;
          }
          seen += 1;
        }
      }
    } else if (kind === 'set_train') {
      (train as Record<string, unknown>)[String(o['name'])] = copy(o['value']);
    } else if (kind === 'ui') {
      // only the editor does it
    } else {
      throw new PyError('ValueError', tr('unknown fix edit {kind!r}', { kind: kind ?? null }));
    }
  }
  return {
    nodes,
    edges,
    train,
    edge_settings: [...settings.values()].map(([source, target, transform, params]) => ({ source, target, transform, params })),
  };
}

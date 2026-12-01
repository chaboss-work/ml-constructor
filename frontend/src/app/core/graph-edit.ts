/**
 * Stage 23 — editing the graph the way a real tool does: copy / paste, delete, move and
 * snap to the grid, select with a box, align, fit the view, connect (and say why a
 * connection is refused), wrap a chain of layers in a Repeat block, insert a layer,
 * switch a layer off, and the mini-map's geometry.
 *
 * Pure functions on the editor's nodes and edges: the state passed in is never modified,
 * so every result can go straight into the undo history. No Angular here.
 */
import { freshNodeId } from './fixes';
import { EditorEdge, EditorNode } from './graph.models';
import { layoutGraph } from './project';

/** The canvas grid (its dots): nodes snap to it. */
export const GRID = 22;
export const FRAGMENT_FORMAT = 'mlconstructor.fragment';
/** The most nodes one paste brings (a fragment is copied text: it could be anything). */
export const MAX_FRAGMENT_NODES = 500;

export interface Rect {
  x: number;
  y: number;
  w: number;
  h: number;
}

/** Copied nodes and the connections between them, as the clipboard carries them. */
export interface Fragment {
  format: typeof FRAGMENT_FORMAT;
  version: 1;
  nodes: EditorNode[];
  edges: EditorEdge[];
}

function clone<T>(v: T): T {
  return v === undefined ? v : (JSON.parse(JSON.stringify(v)) as T);
}

// ---------------------------------------------------------------- copy / paste
/** The chosen nodes and the connections among them (null when none is chosen). */
export function copyFragment(
  nodes: readonly EditorNode[],
  edges: readonly EditorEdge[],
  ids: Iterable<string>,
): Fragment | null {
  const keep = new Set(ids);
  const chosen = nodes.filter((n) => keep.has(n.id));
  if (!chosen.length) return null;
  return {
    format: FRAGMENT_FORMAT,
    version: 1,
    nodes: clone(chosen),
    edges: clone(edges.filter((e) => keep.has(e.source) && keep.has(e.target))),
  };
}

/** Read a fragment from clipboard text; anything else (or anything malformed) is null. */
export function parseFragment(text: string): Fragment | null {
  let f: Partial<Fragment> & Record<string, unknown>;
  try {
    f = JSON.parse(text);
  } catch {
    return null;
  }
  if (!f || f.format !== FRAGMENT_FORMAT || f.version !== 1 || !Array.isArray(f.nodes) || !Array.isArray(f.edges)) {
    return null;
  }
  if (!f.nodes.length || f.nodes.length > MAX_FRAGMENT_NODES) return null;
  const nodesOk = f.nodes.every(
    (n) =>
      !!n &&
      typeof n.id === 'string' &&
      typeof n.type === 'string' &&
      Number.isFinite(n.x) &&
      Number.isFinite(n.y) &&
      !!n.params &&
      typeof n.params === 'object',
  );
  const edgesOk = f.edges.every((e) => !!e && typeof e.source === 'string' && typeof e.target === 'string');
  return nodesOk && edgesOk ? (f as Fragment) : null;
}

/**
 * Paste a fragment: its nodes keep their ids when free, else get fresh ones (and the
 * connections follow the new names); everything moves by (dx, dy).
 */
export function pasteFragment(
  f: Fragment,
  taken: Iterable<string>,
  dx: number,
  dy: number,
): { nodes: EditorNode[]; edges: EditorEdge[]; ids: string[] } {
  const used = new Set(taken);
  const rename = new Map<string, string>();
  const nodes = f.nodes.map((n) => {
    const id = used.has(n.id) ? freshNodeId(used, n.type) : n.id;
    used.add(id);
    rename.set(n.id, id);
    return { ...clone(n), id, x: Math.round(n.x + dx), y: Math.round(n.y + dy) };
  });
  const edges = f.edges
    .filter((e) => rename.has(e.source) && rename.has(e.target))
    .map((e) => ({ ...clone(e), source: rename.get(e.source)!, target: rename.get(e.target)! }));
  return { nodes, edges, ids: nodes.map((n) => n.id) };
}

/** Remove nodes and every connection touching them. */
export function deleteNodes(
  nodes: readonly EditorNode[],
  edges: readonly EditorEdge[],
  ids: Iterable<string>,
): { nodes: EditorNode[]; edges: EditorEdge[] } {
  const gone = new Set(ids);
  return {
    nodes: nodes.filter((n) => !gone.has(n.id)),
    edges: edges.filter((e) => !gone.has(e.source) && !gone.has(e.target)),
  };
}

// ------------------------------------------------------------ moving, snapping
export function snap(v: number, grid = GRID): number {
  return Math.round(v / grid) * grid;
}

/** Move some nodes by (dx, dy). */
export function moveNodes(nodes: readonly EditorNode[], ids: Iterable<string>, dx: number, dy: number): EditorNode[] {
  const move = new Set(ids);
  return nodes.map((n) => (move.has(n.id) ? { ...n, x: n.x + dx, y: n.y + dy } : n));
}

/** A rectangle from two corners, in any order. */
export function rectOf(x1: number, y1: number, x2: number, y2: number): Rect {
  return { x: Math.min(x1, x2), y: Math.min(y1, y2), w: Math.abs(x2 - x1), h: Math.abs(y2 - y1) };
}

/** The nodes a selection box touches. */
export function nodesInRect(nodes: readonly EditorNode[], r: Rect, nodeW: number, nodeH: number): string[] {
  return nodes
    .filter((n) => n.x < r.x + r.w && n.x + nodeW > r.x && n.y < r.y + r.h && n.y + nodeH > r.y)
    .map((n) => n.id);
}

/** The box around some nodes (null for none). */
export function boundsOf(nodes: readonly EditorNode[], nodeW: number, nodeH: number): Rect | null {
  if (!nodes.length) return null;
  const x = Math.min(...nodes.map((n) => n.x));
  const y = Math.min(...nodes.map((n) => n.y));
  const r = Math.max(...nodes.map((n) => n.x + nodeW));
  const b = Math.max(...nodes.map((n) => n.y + nodeH));
  return { x, y, w: r - x, h: b - y };
}

/** The pan and zoom that show a box whole, centred, with a margin. */
export function fitView(
  bounds: Rect,
  viewport: { w: number; h: number },
  pad = 56,
  minZoom = 0.3,
  maxZoom = 1.2,
): { pan: { x: number; y: number }; zoom: number } {
  const zx = (viewport.w - 2 * pad) / Math.max(bounds.w, 1);
  const zy = (viewport.h - 2 * pad) / Math.max(bounds.h, 1);
  const zoom = Math.min(maxZoom, Math.max(minZoom, Math.min(zx, zy)));
  return {
    zoom: Math.round(zoom * 1000) / 1000,
    pan: {
      x: Math.round(viewport.w / 2 - (bounds.x + bounds.w / 2) * zoom),
      y: Math.round(viewport.h / 2 - (bounds.y + bounds.h / 2) * zoom),
    },
  };
}

export type AlignMode = 'left' | 'center' | 'top' | 'middle' | 'row' | 'column';

/**
 * Line up the chosen nodes: their left edges, centres (one column), top edges, middles
 * (one row) — or space them evenly in a column / a row, in their current order.
 */
export function alignNodes(
  nodes: readonly EditorNode[],
  ids: Iterable<string>,
  mode: AlignMode,
  nodeW: number,
  nodeH: number,
): EditorNode[] {
  const chosen = new Set(ids);
  const sel = nodes.filter((n) => chosen.has(n.id));
  if (sel.length < 2) return [...nodes];
  const b = boundsOf(sel, nodeW, nodeH)!;
  const pos = new Map<string, { x: number; y: number }>();
  if (mode === 'left') for (const n of sel) pos.set(n.id, { x: b.x, y: n.y });
  if (mode === 'center') for (const n of sel) pos.set(n.id, { x: Math.round(b.x + (b.w - nodeW) / 2), y: n.y });
  if (mode === 'top') for (const n of sel) pos.set(n.id, { x: n.x, y: b.y });
  if (mode === 'middle') for (const n of sel) pos.set(n.id, { x: n.x, y: Math.round(b.y + (b.h - nodeH) / 2) });
  if (mode === 'column' || mode === 'row') {
    const vertical = mode === 'column';
    const ordered = [...sel].sort((a, c) => (vertical ? a.y - c.y || a.x - c.x : a.x - c.x || a.y - c.y));
    const first = vertical ? ordered[0].y : ordered[0].x;
    const last = vertical ? ordered[ordered.length - 1].y : ordered[ordered.length - 1].x;
    const minStep = vertical ? nodeH + 2 * GRID : nodeW + 2 * GRID;
    const step = Math.max(minStep, (last - first) / (ordered.length - 1));
    ordered.forEach((n, i) => {
      const v = Math.round(first + i * step);
      pos.set(n.id, vertical ? { x: ordered[0].x, y: v } : { x: v, y: ordered[0].y });
    });
  }
  return nodes.map((n) => (pos.has(n.id) ? { ...n, ...pos.get(n.id)! } : n));
}

/**
 * Arrange the graph neatly: rows by depth (the flow runs top to bottom), each row centred
 * under the widest one — and the whole picture stays where it was on the canvas.
 */
export function autoLayout(nodes: readonly EditorNode[], edges: readonly EditorEdge[], nodeW: number, nodeH: number): EditorNode[] {
  if (!nodes.length) return [];
  const laid = layoutGraph(
    nodes.map((n) => ({ id: n.id, type: n.type })),
    edges.map((e) => [e.source, e.target]),
  );
  const byRow = new Map<number, number>();
  for (const l of laid) byRow.set(l.y, (byRow.get(l.y) ?? 0) + 1);
  const widest = Math.max(...byRow.values());
  const hStep = 212; // layoutGraph's column step
  const centred = laid.map((l) => ({ ...l, x: l.x + ((widest - byRow.get(l.y)!) * hStep) / 2 }));
  // keep the picture's top-left corner where the graph's was
  const before = boundsOf(nodes, nodeW, nodeH)!;
  const after = boundsOf(centred as EditorNode[], nodeW, nodeH)!;
  const at = new Map(centred.map((l) => [l.id, l]));
  return nodes.map((n) => {
    const l = at.get(n.id)!;
    return { ...n, x: Math.round(l.x - after.x + before.x), y: Math.round(l.y - after.y + before.y) };
  });
}

// ------------------------------------------------------------------- connecting
/**
 * Why a connection cannot be made (null when it can). `maxInputs` says how many inputs
 * a layer takes: 1 for most, its port count for a several-input layer, Infinity for a merge.
 */
export function connectRefusal(
  nodes: readonly EditorNode[],
  edges: readonly EditorEdge[],
  source: string,
  target: string,
  maxInputs: (n: EditorNode) => number,
): string | null {
  const s = nodes.find((n) => n.id === source);
  const t = nodes.find((n) => n.id === target);
  if (!s || !t) return 'That layer is gone.';
  if (source === target) return 'A layer cannot feed itself.';
  if (t.type === 'Input') return 'An Input takes no connection: it is where the data comes in.';
  if (edges.some((e) => e.source === source && e.target === target)) return 'These two are already connected.';
  const max = maxInputs(t);
  const has = edges.filter((e) => e.target === target).length;
  if (has >= max) {
    return max === 1
      ? `${t.type} takes one input. To combine branches, use a merge layer (Add or Concat).`
      : `${t.type} takes ${max} inputs and has them all.`;
  }
  // a loop: the target already reaches the source
  const succ = new Map<string, string[]>();
  for (const e of edges) succ.set(e.source, [...(succ.get(e.source) ?? []), e.target]);
  const seen = new Set<string>([target]);
  const stack = [target];
  while (stack.length) {
    const n = stack.pop()!;
    if (n === source) return 'That would make a loop: the data has to flow one way.';
    for (const m of succ.get(n) ?? []) {
      if (!seen.has(m)) {
        seen.add(m);
        stack.push(m);
      }
    }
  }
  return null;
}

/** The inputs a block (Repeat) takes: one, plus each extra input its inner layers read. */
export function blockInputs(inner: readonly { type: string }[], portsOf: (type: string) => readonly string[]): number {
  const extra = new Set<string>();
  for (const l of inner) for (const p of portsOf(l.type).slice(1)) extra.add(p);
  return 1 + extra.size;
}

// --------------------------------------------------------- wrap in a Repeat block
/** Layer kinds a block cannot hold: inputs / outputs, merges, blocks. */
export function wrappable(type: string, category: string | undefined): boolean {
  return category !== 'io' && category !== 'merge' && type !== 'Repeat';
}

/**
 * Wrap a chain of layers in a Repeat block (stamped once; raise "repeat" to stack more).
 * The chain must run in one line — each layer feeding the next — with the outside world
 * only at its two ends. Returns the new graph, or the reason it cannot be done.
 */
export function wrapInRepeat(
  nodes: readonly EditorNode[],
  edges: readonly EditorEdge[],
  ids: Iterable<string>,
  categoryOf: (type: string) => string | undefined,
): { nodes: EditorNode[]; edges: EditorEdge[]; block: string } | { reason: string } {
  const chosen = new Set(ids);
  const sel = nodes.filter((n) => chosen.has(n.id));
  if (!sel.length) return { reason: 'Choose the layers to wrap first.' };
  for (const n of sel) {
    if (!wrappable(n.type, categoryOf(n.type))) {
      return { reason: `${n.type} cannot go inside a block (no inputs, outputs, merges or blocks there).` };
    }
    if (n.disabled) return { reason: `${n.id} is switched off — switch it on first.` };
  }
  const inside = edges.filter((e) => chosen.has(e.source) && chosen.has(e.target));
  if (inside.some((e) => e.transform && e.transform !== 'auto')) {
    return { reason: 'A connection inside has a transform of its own; a block joins its layers directly.' };
  }
  const nextOf = new Map(inside.map((e) => [e.source, e.target]));
  const heads = sel.filter((n) => !inside.some((e) => e.target === n.id));
  const branching = sel.some(
    (n) => inside.filter((e) => e.source === n.id).length > 1 || inside.filter((e) => e.target === n.id).length > 1,
  );
  if (heads.length !== 1 || branching) return { reason: 'The layers must run in one line, each feeding the next.' };
  const order: string[] = [heads[0].id];
  while (nextOf.has(order[order.length - 1]) && order.length <= sel.length) order.push(nextOf.get(order[order.length - 1])!);
  if (order.length !== sel.length) return { reason: 'The layers must run in one line, each feeding the next.' };
  const head = order[0];
  const tail = order[order.length - 1];
  const intoChain = edges.filter((e) => chosen.has(e.target) && !chosen.has(e.source));
  const outOfChain = edges.filter((e) => chosen.has(e.source) && !chosen.has(e.target));
  if (intoChain.some((e) => e.target !== head) || intoChain.length > 1) {
    return { reason: 'Only the first layer of the chain may take a connection from outside.' };
  }
  if (outOfChain.some((e) => e.source !== tail)) {
    return { reason: 'Only the last layer of the chain may send its output outside.' };
  }
  const byId = new Map(nodes.map((n) => [n.id, n]));
  const block = freshNodeId(new Set(nodes.map((n) => n.id)), 'Repeat');
  const first = byId.get(head)!;
  const blockNode: EditorNode = {
    id: block,
    type: 'Repeat',
    x: first.x,
    y: first.y,
    params: { repeat: 1, layers: order.map((id) => ({ type: byId.get(id)!.type, params: clone(byId.get(id)!.params) })) },
  };
  const outEdges: EditorEdge[] = [];
  for (const e of edges) {
    if (chosen.has(e.source) && chosen.has(e.target)) continue; // inside: now the block's own chain
    if (chosen.has(e.target)) outEdges.push({ ...e, target: block }); // into the head, in its place
    else if (chosen.has(e.source)) outEdges.push({ ...e, source: block }); // out of the tail
    else outEdges.push(e);
  }
  const outNodes: EditorNode[] = [];
  for (const n of nodes) {
    if (n.id === head) outNodes.push(blockNode);
    else if (!chosen.has(n.id)) outNodes.push(n);
  }
  return { nodes: outNodes, edges: outEdges, block };
}

// ------------------------------------------------------------- insert a layer
/**
 * Put a new layer right after a node: it takes over the node's outputs and the node feeds
 * it. Placed between the node and what follows (or under the node when nothing does).
 */
export function insertAfter(
  nodes: readonly EditorNode[],
  edges: readonly EditorEdge[],
  after: string,
  layer: { type: string; params: Record<string, unknown> },
  rowStep = 112,
): { nodes: EditorNode[]; edges: EditorEdge[]; id: string } {
  const a = nodes.find((n) => n.id === after);
  if (!a) throw new Error(`no node ${after}`);
  const id = freshNodeId(new Set(nodes.map((n) => n.id)), layer.type);
  const next = edges.filter((e) => e.source === after).map((e) => nodes.find((n) => n.id === e.target)!);
  const below = next.length ? next[0] : null;
  const y = below && below.y > a.y + rowStep / 2 ? Math.round((a.y + below.y) / 2) : a.y + rowStep;
  const node: EditorNode = { id, type: layer.type, x: a.x, y, params: clone(layer.params) };
  const out = edges.map((e) => (e.source === after ? { ...e, source: id } : e));
  // the new connection goes where the node's first output was (its target keeps its input order)
  const firstOut = edges.findIndex((e) => e.source === after);
  const link: EditorEdge = { source: after, target: id };
  if (firstOut >= 0) out.splice(firstOut, 0, link);
  else out.push(link);
  return { nodes: [...nodes, node], edges: out, id };
}

// ---------------------------------------------------------- switch a layer off
/** Why a layer cannot be switched off (null when it can). */
export function disableRefusal(node: EditorNode, edges: readonly EditorEdge[]): string | null {
  if (node.type === 'Input' || node.type === 'Output') return 'Inputs and outputs stay on.';
  const inputs = edges.filter((e) => e.target === node.id).length;
  if (inputs !== 1) return 'Only a layer with one input can be switched off: its input then passes straight through.';
  return null;
}

/**
 * The graph the backend builds: switched-off layers leave it, and their one input goes
 * straight on to whatever they fed (in their place, so a target keeps its input order).
 */
export function activeGraph(
  nodes: readonly EditorNode[],
  edges: readonly EditorEdge[],
): { nodes: EditorNode[]; edges: EditorEdge[] } {
  const off = new Set(nodes.filter((n) => n.disabled).map((n) => n.id));
  if (!off.size) return { nodes: [...nodes], edges: [...edges] };
  const upstream = (id: string): string | null => {
    let cur = id;
    for (let i = 0; off.has(cur) && i <= nodes.length; i++) {
      const ins = edges.filter((e) => e.target === cur);
      if (ins.length !== 1) return null;
      cur = ins[0].source;
    }
    return off.has(cur) ? null : cur;
  };
  const out: EditorEdge[] = [];
  for (const e of edges) {
    if (off.has(e.target)) continue;
    if (!off.has(e.source)) {
      out.push(e);
      continue;
    }
    const src = upstream(e.source);
    if (!src || out.some((x) => x.source === src && x.target === e.target)) continue;
    if (edges.some((x) => x.source === src && x.target === e.target)) continue;
    out.push({ ...e, source: src });
  }
  return { nodes: nodes.filter((n) => !off.has(n.id)), edges: out };
}

// ------------------------------------------------------------------- mini-map
export interface MiniMap {
  /** the mini-map's coordinates of each node */
  rects: { id: string; x: number; y: number; w: number; h: number }[];
  /** the visible part of the canvas, in mini-map coordinates */
  view: Rect;
  /** canvas -> mini-map: x' = (x - ox) * scale */
  scale: number;
  ox: number;
  oy: number;
}

/** The mini-map's picture: the nodes and the visible area, scaled into a size. */
export function miniMap(
  nodes: readonly EditorNode[],
  nodeW: number,
  nodeH: number,
  visible: Rect,
  size: { w: number; h: number },
  pad = 8,
): MiniMap {
  const nb = boundsOf(nodes, nodeW, nodeH) ?? visible;
  const x0 = Math.min(nb.x, visible.x);
  const y0 = Math.min(nb.y, visible.y);
  const x1 = Math.max(nb.x + nb.w, visible.x + visible.w);
  const y1 = Math.max(nb.y + nb.h, visible.y + visible.h);
  const scale = Math.min((size.w - 2 * pad) / Math.max(x1 - x0, 1), (size.h - 2 * pad) / Math.max(y1 - y0, 1));
  // centre the picture in the mini-map
  const ox = x0 - ((size.w - 2 * pad) / scale - (x1 - x0)) / 2 - pad / scale;
  const oy = y0 - ((size.h - 2 * pad) / scale - (y1 - y0)) / 2 - pad / scale;
  const map = (x: number, y: number, w: number, h: number) => ({
    x: (x - ox) * scale,
    y: (y - oy) * scale,
    w: w * scale,
    h: h * scale,
  });
  return {
    rects: nodes.map((n) => ({ id: n.id, ...map(n.x, n.y, nodeW, nodeH) })),
    view: map(visible.x, visible.y, visible.w, visible.h),
    scale,
    ox,
    oy,
  };
}

/** Where on the canvas a point of the mini-map is. */
export function fromMiniMap(m: MiniMap, px: number, py: number): { x: number; y: number } {
  return { x: px / m.scale + m.ox, y: py / m.scale + m.oy };
}

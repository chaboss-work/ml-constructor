/**
 * Stage 36.2 — opening a project file without a server (mlconstructor/projects.py's normalize_project): any
 * format version — or a bare graph spec — migrated to the current one, its structure checked, with the same
 * warnings (migrated, unknown layers, broken connections, missing positions).
 *
 * The migrations and the warnings are the backend's, word for word. The structure check is lighter than the
 * backend's (pydantic checks every setting's range too): a file the editor wrote opens the same; a hand-broken
 * one may be refused here in other words, or open and be told about by the diagnosis.
 */
import { tableFromRows } from '../table';
import { PROJECT_FORMAT, PROJECT_FORMAT_VERSION } from '../project';
import { engineData } from './catalog';
import { AUTO, TRANSFORMS } from './connections';
import { canonicalDatasetId } from './datasets';
import { tr } from './i18n';
import { PyError, type PyVal } from './py';
import { getLayerCls } from './layers/registry';

const MAX_NODES = 2000;
const MAX_TABLE_ROWS = 10_000;
const MAX_TABLE_COLUMNS = 1_000;
const MAX_TABLE_CELLS = 1_000_000;

type Obj = Record<string, unknown>;
const isObj = (v: unknown): v is Obj => !!v && typeof v === 'object' && !Array.isArray(v);
const isInt = (v: unknown): v is number => typeof v === 'number' && Number.isInteger(v);

export interface ProjectWarning {
  code: string;
  message: string;
  node_id: string | null;
}

export interface ProjectLoadResult {
  ok: boolean;
  project: Obj;
  migrated_from: number | null;
  warnings: ProjectWarning[];
}

// --------------------------------------------------------------------------- //
// Format versions & migrations (word for word)
// --------------------------------------------------------------------------- //
/** A bare graph spec (nodes / edges / train, no positions) -> v1. */
function v0ToV1(raw: Obj): Obj {
  return {
    format: PROJECT_FORMAT,
    version: 1,
    name: raw['name'] || 'Imported graph',
    graph: {
      nodes: 'nodes' in raw ? raw['nodes'] : [],
      edges: 'edges' in raw ? raw['edges'] : [],
      edge_settings: raw['edge_settings'] || [],
    },
    train: raw['train'] || {},
  };
}

/** Stage 14 adds per-connection settings; a format-1 file has none (all "auto"). */
const v1ToV2 = (raw: Obj): Obj => ({ ...raw, version: 2 });

/** Stage 27 keeps your data as a table: the rows of "Your data" (train.custom_rows) become columns x1 … xk and label. */
function v2ToV3(raw: Obj): Obj {
  const train = { ...((raw['train'] as Obj) || {}) };
  const rows = train['custom_rows'];
  delete train['custom_rows'];
  const editor = { ...((raw['editor'] as Obj) || {}) };
  delete editor['custom_text'];
  const out: Obj = { ...raw, version: 3, train, editor };
  if (Array.isArray(rows) && rows.length && !raw['data']) out['data'] = tableOf(rows);
  return out;
}

/** tables.table_from_rows: the rows that are lists, as a table. */
const tableOf = (rows: unknown[]) => tableFromRows(rows.filter((r): r is number[] => Array.isArray(r)));

const MIGRATIONS: Record<number, (raw: Obj) => Obj> = { 0: v0ToV1, 1: v1ToV2, 2: v2ToV3 };

function detectVersion(raw: unknown): number {
  if (!isObj(raw)) throw new PyError('ValueError', tr('not an ML Constructor project: expected a JSON object'));
  if (raw['format'] === PROJECT_FORMAT) {
    const version = raw['version'];
    if (!isInt(version) || version < 1)
      throw new PyError('ValueError', tr('project file has an invalid format version: {version!r}', { version: version as PyVal }));
    return version;
  }
  if ('nodes' in raw) return 0;
  throw new PyError('ValueError', tr("not an ML Constructor project or graph (it has neither 'format' nor 'nodes')"));
}

function migrate(raw: unknown): [Obj, number | null] {
  let version = detectVersion(raw);
  if (version > PROJECT_FORMAT_VERSION)
    throw new PyError(
      'ValueError',
      tr(
        'this project was saved by a newer version of ML Constructor (format {version}); this one reads up to format {PROJECT_FORMAT_VERSION} — please update',
        { version, PROJECT_FORMAT_VERSION },
      ),
    );
  const source = version;
  let out = raw as Obj;
  while (version < PROJECT_FORMAT_VERSION) {
    out = MIGRATIONS[version](out);
    version += 1;
  }
  return [out, source === PROJECT_FORMAT_VERSION ? null : source];
}

// --------------------------------------------------------------------------- //
// The structure, as the backend's model reads it (lighter: see above)
// --------------------------------------------------------------------------- //
class Invalid extends Error {
  constructor(
    readonly where: string,
    readonly msg: string,
  ) {
    super(msg);
  }
}

function str(v: unknown, where: string, max: number | null = null, def?: string): string {
  if (v === undefined && def !== undefined) return def;
  if (v === undefined) throw new Invalid(where, 'Field required');
  if (typeof v !== 'string') throw new Invalid(where, 'Input should be a valid string');
  if (max !== null && v.length > max) throw new Invalid(where, `String should have at most ${max} characters`);
  return v;
}
const optStr = (v: unknown, where: string): string | null => (v === undefined || v === null ? null : str(v, where));
function list(v: unknown, where: string): unknown[] {
  if (v === undefined) return [];
  if (!Array.isArray(v)) throw new Invalid(where, 'Input should be a valid list');
  return v;
}
function dict(v: unknown, where: string): Obj {
  if (v === undefined) return {};
  if (!isObj(v)) throw new Invalid(where, 'Input should be a valid dictionary');
  return v;
}
function number(v: unknown, where: string, def: number): number {
  if (v === undefined) return def;
  if (typeof v !== 'number' || !Number.isFinite(v)) throw new Invalid(where, 'Input should be a valid number');
  return v;
}

function node(v: unknown, i: number): Obj {
  const where = `graph.nodes.${i}`;
  const n = dict(v, where);
  const out: Obj = { id: str(n['id'], `${where}.id`), type: str(n['type'], `${where}.type`), params: { ...dict(n['params'], `${where}.params`) } };
  const pos = n['position'];
  if (pos === undefined || pos === null) out['position'] = null;
  else {
    const p = dict(pos, `${where}.position`);
    out['position'] = { x: number(p['x'], `${where}.position.x`, NaN), y: number(p['y'], `${where}.position.y`, NaN) };
    if (Number.isNaN((out['position'] as Obj)['x'] as number)) throw new Invalid(`${where}.position.x`, 'Field required');
    if (Number.isNaN((out['position'] as Obj)['y'] as number)) throw new Invalid(`${where}.position.y`, 'Field required');
  }
  if (n['disabled'] === true) out['disabled'] = true; // the mark is written only on a switched-off layer
  return out;
}

function edges(v: unknown): string[][] {
  return list(v, 'graph.edges').map((e, i) => {
    const pair = list(e, `graph.edges.${i}`).map((x, j) => str(x, `graph.edges.${i}.${j}`));
    if (pair.length !== 2) throw new Invalid('graph.edges', `Value error, ${tr('edge must be [source_id, target_id], got {e!r}', { e: pair })}`);
    return pair;
  });
}

function edgeSetting(v: unknown, i: number): Obj {
  const where = `graph.edge_settings.${i}`;
  const s = dict(v, where);
  return {
    source: str(s['source'], `${where}.source`),
    target: str(s['target'], `${where}.target`),
    transform: str(s['transform'], `${where}.transform`, null, AUTO),
    params: { ...dict(s['params'], `${where}.params`) },
  };
}

/** TrainSpec: the defaults, then the file's settings (a setting the model does not have is dropped, as pydantic does). */
function train(v: unknown): Obj {
  const t = dict(v, 'train');
  const defaults = engineData().engine.train_defaults as Obj;
  const out: Obj = structuredClone(defaults);
  for (const [k, x] of Object.entries(t)) if (k in defaults) out[k] = x;
  if (typeof out['dataset'] !== 'string') throw new Invalid('train.dataset', 'Input should be a valid string');
  const rows = out['custom_rows'];
  if (rows !== null && (!Array.isArray(rows) || !rows.every((r) => Array.isArray(r) && r.every((x) => typeof x === 'number'))))
    throw new Invalid('train.custom_rows', 'Input should be a valid list');
  return out;
}

/** DataTable and its own check (_fits). */
function table(v: unknown): Obj | null {
  if (v === undefined || v === null) return null;
  const t = dict(v, 'data');
  const columns = list(t['columns'], 'data.columns').map((c, i) => {
    const col = dict(c, `data.columns.${i}`);
    const name = str(col['name'], `data.columns.${i}.name`, 120);
    if (!name.length) throw new Invalid(`data.columns.${i}.name`, 'String should have at least 1 character');
    const type = str(col['type'], `data.columns.${i}.type`, null, 'number');
    if (!['number', 'category', 'text', 'image', 'time'].includes(type))
      throw new Invalid(`data.columns.${i}.type`, "Input should be 'number', 'category', 'text', 'image' or 'time'");
    return { name, type };
  });
  const rows = list(t['rows'], 'data.rows').map((r, i) => list(r, `data.rows.${i}`));
  const n = columns.length;
  const fail = (msg: string) => new Invalid('data', `Value error, ${msg}`);
  if (n > MAX_TABLE_COLUMNS) throw fail(tr('a table has at most {max} columns, this one {n}', { max: MAX_TABLE_COLUMNS, n }));
  if (rows.length > MAX_TABLE_ROWS) throw fail(tr('a table has at most {max} rows, this one {n}', { max: MAX_TABLE_ROWS, n: rows.length }));
  if (n * rows.length > MAX_TABLE_CELLS) throw fail(tr('a table has at most {max} cells, this one {n}', { max: MAX_TABLE_CELLS, n: n * rows.length }));
  const names = new Set<string>();
  for (const c of columns) {
    if (names.has(c.name)) throw fail(tr('two columns are called {name!r}', { name: c.name }));
    names.add(c.name);
  }
  rows.forEach((row, i) => {
    if (row.length !== n) throw fail(tr('row {row} has {k} cells, but the table has {n} columns', { row: i + 1, k: row.length, n }));
  });
  return { columns, rows };
}

function bounded(v: string, where: string, min: number, max: number): string {
  if (v.length < min) throw new Invalid(where, `String should have at least ${min} character${min === 1 ? '' : 's'}`);
  if (v.length > max) throw new Invalid(where, `String should have at most ${max} characters`);
  return v;
}
function bool(v: unknown, where: string, def: boolean): boolean {
  if (v === undefined) return def;
  if (typeof v !== 'boolean') throw new Invalid(where, 'Input should be a valid boolean');
  return v;
}
function items(v: unknown, where: string, max: number, min = 0): unknown[] {
  const xs = list(v, where);
  if (xs.length > max) throw new Invalid(where, `List should have at most ${max} item${max === 1 ? '' : 's'} after validation, not ${xs.length}`);
  if (xs.length < min) throw new Invalid(where, `List should have at least ${min} item${min === 1 ? '' : 's'} after validation, not ${xs.length}`);
  return xs;
}
function oneOf(v: unknown, where: string, options: readonly string[], def: string): string {
  if (v === undefined) return def;
  if (typeof v !== 'string' || !options.includes(v)) {
    const words = options.map((o) => `'${o}'`);
    throw new Invalid(where, `Input should be ${words.slice(0, -1).join(', ')} or ${words[words.length - 1]}`);
  }
  return v;
}

/** FormulaCoeff: a coefficient of your formula, with its defaults. */
function formulaCoeff(v: unknown, where: string): Obj {
  const c = dict(v, where);
  const opt = (x: unknown, w: string): number | null => (x === undefined || x === null ? null : number(x, w, 0));
  return {
    name: bounded(str(c['name'], `${where}.name`), `${where}.name`, 1, 16),
    value: number(c['value'], `${where}.value`, 0.0),
    trainable: bool(c['trainable'], `${where}.trainable`, false),
    min: opt(c['min'], `${where}.min`),
    max: opt(c['max'], `${where}.max`),
  };
}

/** FormulaWeight: a weight of your formula ([n] or [n, m], each size a number, "in" or "out"), with its defaults. */
function formulaWeight(v: unknown, where: string): Obj {
  const w = dict(v, where);
  const shape = items(w['shape'] === undefined ? null : w['shape'], `${where}.shape`, 2, 1).map((d, j) => {
    if (isInt(d) || d === 'in' || d === 'out') return d;
    throw new Invalid(`${where}.shape.${j}`, "Input should be a valid integer, or 'in' or 'out'");
  });
  return {
    name: bounded(str(w['name'], `${where}.name`), `${where}.name`, 1, 16),
    shape,
    init: oneOf(w['init'], `${where}.init`, ['normal', 'zeros', 'ones'], 'normal'),
    trainable: bool(w['trainable'], `${where}.trainable`, true),
  };
}

/** CustomLayer ("My layers"): every field, in its order, with its defaults — the editor takes a formula layer only
 *  with its list of coefficients (a file without one opens with none, as on the server). */
function customLayer(v: unknown, i: number): Obj {
  const where = `layers.${i}`;
  const l = dict(v, where);
  const at = (k: string) => `${where}.${k}`;
  const out = l['out'] === undefined ? 0 : l['out'];
  if (!isInt(out)) throw new Invalid(at('out'), 'Input should be a valid integer');
  if (out < 0) throw new Invalid(at('out'), 'Input should be greater than or equal to 0');
  if (out > 4096) throw new Invalid(at('out'), 'Input should be less than or equal to 4096');
  return {
    key: bounded(str(l['key'], at('key')), at('key'), 1, 40),
    name: bounded(str(l['name'], at('name')), at('name'), 1, 60),
    description: str(l['description'], at('description'), 300, ''),
    family: str(l['family'], at('family'), 24, 'activation'),
    parent: l['parent'] === undefined || l['parent'] === null ? null : str(l['parent'], at('parent'), 40),
    formula: str(l['formula'], at('formula'), 400, ''),
    coeffs: items(l['coeffs'], at('coeffs'), 8).map((c, j) => formulaCoeff(c, `${at('coeffs')}.${j}`)),
    grad: str(l['grad'], at('grad'), 400, ''),
    weights: items(l['weights'], at('weights'), 6).map((w, j) => formulaWeight(w, `${at('weights')}.${j}`)),
    out,
    kind: oneOf(l['kind'], at('kind'), ['formula', 'block'], 'formula'),
    layers: items(l['layers'], at('layers'), 64).map((x, j) => structuredClone(dict(x, `${at('layers')}.${j}`))),
  };
}

function editorState(v: unknown): Obj {
  const e = dict(v, 'editor');
  const view = dict(e['view'], 'editor.view');
  const out: Obj = {
    custom_text: str(e['custom_text'], 'editor.custom_text', null, ''),
    view: {
      pan_x: number(view['pan_x'], 'editor.view.pan_x', 48.0),
      pan_y: number(view['pan_y'], 'editor.view.pan_y', 36.0),
      zoom: number(view['zoom'], 'editor.view.zoom', 1.0),
    },
  };
  const settings = dict(e['settings'], 'editor.settings');
  if (Object.keys(settings).length) out['settings'] = settings; // written only when there are some
  return out;
}

const optDict = (v: unknown, where: string): Obj | null => (v === undefined || v === null ? null : dict(v, where));

/** ProjectFile as the backend's model gives it back: every field, in its order, with its defaults. */
function projectFile(raw: Obj): Obj {
  const graph = dict(raw['graph'], 'graph');
  const layers = items(raw['layers'], 'layers', 200);
  const version = raw['version'] === undefined ? PROJECT_FORMAT_VERSION : raw['version'];
  if (!isInt(version)) throw new Invalid('version', 'Input should be a valid integer');
  return {
    format: PROJECT_FORMAT,
    version,
    name: str(raw['name'], 'name', 120, 'Untitled'),
    description: str(raw['description'], 'description', 2000, ''),
    created_at: optStr(raw['created_at'], 'created_at'),
    updated_at: optStr(raw['updated_at'], 'updated_at'),
    graph: {
      nodes: list(graph['nodes'], 'graph.nodes').map(node),
      edges: edges(graph['edges']),
      edge_settings: list(graph['edge_settings'], 'graph.edge_settings').map(edgeSetting),
    },
    train: train(raw['train']),
    editor: editorState(raw['editor']),
    data: table(raw['data']),
    layers: layers.map(customLayer),
    growing: optDict(raw['growing'], 'growing'),
    hybrids: optDict(raw['hybrids'], 'hybrids'),
  };
}

const known = (type: string): boolean => {
  try {
    getLayerCls(type);
    return true;
  } catch {
    return false;
  }
};

// --------------------------------------------------------------------------- //
// Normalize = migrate + validate + warn
// --------------------------------------------------------------------------- //
export function normalizeProject(raw: unknown): ProjectLoadResult {
  const [upgraded, source] = migrate(raw);
  let project: Obj;
  try {
    project = projectFile(upgraded);
  } catch (e) {
    if (e instanceof Invalid) throw new PyError('ValueError', tr('invalid project file at {where}: {v}', { where: e.where || '(root)', v: e.msg }));
    throw e;
  }
  const t = project['train'] as Obj;
  // The legacy default "synthetic" means blobs: name it the way the dataset picker does.
  t['dataset'] = canonicalDatasetId(t['dataset'] as string);
  // Stage 27 — your rows live in the table: rows a current-format file still lists under train.custom_rows become one.
  const rows = t['custom_rows'];
  if (Array.isArray(rows) && rows.length && project['data'] === null) project['data'] = tableOf(rows);
  t['custom_rows'] = null;

  const warnings: ProjectWarning[] = [];
  const warn = (code: string, message: string, node_id: string | null = null) => warnings.push({ code, message, node_id });
  if (source !== null)
    warn('migrated', tr('Opened a format-{source} file and upgraded it to format {PROJECT_FORMAT_VERSION}.', { source, PROJECT_FORMAT_VERSION }));

  const graph = project['graph'] as { nodes: Obj[]; edges: string[][]; edge_settings: Obj[] };
  const nodes = graph.nodes;
  if (nodes.length > MAX_NODES) throw new PyError('ValueError', tr('project has {nodes} nodes; the limit is {MAX_NODES}', { nodes: nodes.length, MAX_NODES }));
  const counts = new Map<string, number>();
  for (const n of nodes) counts.set(n['id'] as string, (counts.get(n['id'] as string) ?? 0) + 1);
  const duplicates = [...counts].filter(([, k]) => k > 1).map(([id]) => id).sort();
  if (duplicates.length) throw new PyError('ValueError', tr('project has duplicate node ids: {duplicates}', { duplicates: duplicates.join(', ') }));

  for (const n of nodes)
    if (!known(n['type'] as string))
      warn(
        'unknown_layer',
        tr("Node {id!r} has an unknown layer type {type!r}; it is kept but will not build.", { id: n['id'] as string, type: n['type'] as string }),
        n['id'] as string,
      );

  const ids = new Set(nodes.map((n) => n['id'] as string));
  const kept: string[][] = [];
  for (const e of graph.edges) {
    if (ids.has(e[0]) && ids.has(e[1])) kept.push(e);
    else warn('dangling_edge', tr('Dropped the edge {edge!r} → {edge2!r}: it points at a missing node.', { edge: e[0], edge2: e[1] }));
  }
  graph.edges = kept;

  const edgeSet = new Set(kept.map((e) => `${e[0]}\u0000${e[1]}`));
  const settings: Obj[] = [];
  for (const s of graph.edge_settings) {
    const source = s['source'] as string;
    const target = s['target'] as string;
    const transform = s['transform'] as string;
    if (!edgeSet.has(`${source}\u0000${target}`))
      warn('dangling_setting', tr('Dropped the settings of the connection {source!r} → {target!r}: there is no such connection.', { source, target }));
    else if (transform !== AUTO && !TRANSFORMS.has(transform))
      warn(
        'unknown_transform',
        tr("The connection {source!r} → {target!r} uses an unknown transform {transform!r}; it is set back to Auto.", { source, target, transform }),
      );
    else settings.push(s);
  }
  graph.edge_settings = settings;

  if (nodes.length && nodes.some((n) => n['position'] === null))
    warn('missing_positions', tr('Some nodes have no position; they are laid out automatically.'));
  return { ok: true, project, migrated_from: source, warnings };
}

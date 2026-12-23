/**
 * Stage 36.2 — what the backend knows by heart, baked by backend/tools/offline_bake.py: the error catalogue and
 * its glossary in the backend's own English (translated where shown, as the backend does), the optimizers, the
 * datasets and every layer's default settings. The engine is given them once (setEngineData) — by the static
 * editor from its assets, by the tests from the files.
 */
import type { PyVal } from './py';
import type { Fix } from './shapes';

export interface ErrorEntry {
  code: string;
  category: string;
  severity: string;
  title: string;
  why: string;
  todo: string;
  fixes: Fix[];
}

export interface OptimizerInfo {
  id: string;
  lr: number;
  torch: string;
  [k: string]: unknown;
}

export interface DatasetInfo {
  fixed_shape: number[] | null;
  fixed_classes: number | null;
  kind: string;
}

export interface LayerParamInfo {
  name: string;
  default: PyVal;
  [k: string]: unknown;
}

/** catalog.en.json: the backend's catalogues, in English. */
export interface BakedCatalog {
  errors: { entries: ErrorEntry[]; glossary: Record<string, string>; categories: Record<string, string> };
  other: Omit<ErrorEntry, 'fixes'>;
  optimizers: OptimizerInfo[];
  layers: { type: string; params: LayerParamInfo[]; [k: string]: unknown }[];
  [k: string]: unknown;
}

/** engine.json: the backend's numbers and small tables. */
export interface BakedEngine {
  version: string;
  api: number;
  layer_count: number;
  max_train_params: number;
  max_auto_params: number;
  max_fixes: number;
  train_defaults: Record<string, PyVal>;
  datasets: Record<string, DatasetInfo>;
  dataset_aliases: Record<string, string>;
  example_text: string;
  [k: string]: unknown;
}

export interface EngineData {
  catalog: BakedCatalog;
  engine: BakedEngine;
}

let DATA: EngineData | null = null;
let ENTRIES = new Map<string, ErrorEntry>();
let DEFAULTS = new Map<string, Record<string, PyVal>>();
let OPTIMIZERS = new Map<string, OptimizerInfo>();

/** Give the engine the baked files (catalog.en.json and engine.json). */
export function setEngineData(data: EngineData): void {
  DATA = data;
  ENTRIES = new Map(data.catalog.errors.entries.map((e) => [e.code, { ...e, fixes: e.fixes ?? [] }]));
  DEFAULTS = new Map(data.catalog.layers.map((l) => [l.type, Object.fromEntries(l.params.map((p) => [p.name, p.default]))]));
  OPTIMIZERS = new Map(data.catalog.optimizers.map((o) => [o.id, o]));
}

export function engineData(): EngineData {
  if (DATA === null) throw new Error('offline engine: the baked catalogues are not loaded (setEngineData)');
  return DATA;
}

/** error_codes.entry: the catalogue's entry of a code ("other" for a code it does not have). */
export function entry(code: string | null | undefined): ErrorEntry {
  const e = ENTRIES.get(code || '');
  if (e) return e;
  return { ...engineData().catalog.other, fixes: [] };
}

export function glossary(): Readonly<Record<string, string>> {
  return engineData().catalog.errors.glossary;
}

/** optimizers.by_id: Adam for an id it does not know. */
export function optimizerById(id: string): OptimizerInfo {
  engineData();
  return OPTIMIZERS.get(id) ?? OPTIMIZERS.get('adam')!;
}

/** A layer type's settings as its fields show them — kind, default, range, label ([] for a type the catalogue does not list). */
export function layerParams(typeName: string): readonly LayerParamInfo[] {
  return engineData().catalog.layers.find((l) => l.type === typeName)?.params ?? [];
}

/** growing.PARAMS: an algorithm's growth rules with their ranges, as GET /growing gives them (English labels). */
export interface GrowRule {
  key: string;
  label: string;
  lo: number;
  hi: number;
  value: number;
}
export function growRules(algorithm: string): readonly GrowRule[] {
  const g = engineData().catalog['growing'] as { algorithms: { id: string; params: GrowRule[] }[] } | undefined;
  return g?.algorithms.find((a) => a.id === algorithm)?.params ?? [];
}

/** A layer type's default settings ({} for a type the catalogue does not list). */
export function layerDefaults(typeName: string): Record<string, PyVal> {
  engineData();
  return { ...(DEFAULTS.get(typeName) ?? {}) };
}

export const maxTrainParams = (): number => engineData().engine.max_train_params;
export const maxFixes = (): number => engineData().engine.max_fixes;

/**
 * Stage 36.2 — a graph as the editor's own checks read it (mlconstructor/schema.py's GraphSpec), with the
 * training settings' defaults filled in as the backend's model fills them.
 */
import type { PyVal } from './py';

export type Params = { [k: string]: PyVal };

export interface NodeSpec {
  id: string;
  type: string;
  params: Params;
}

export interface EdgeSetting {
  source: string;
  target: string;
  transform: string;
  params: Params;
}

/** The training settings (only the ones the checks read are typed; the rest pass through). */
export interface TrainSpec {
  dataset: string;
  task: string;
  epochs: number;
  lr: number;
  batch_size: number;
  samples: number;
  num_classes: number;
  optimizer: string;
  val_fraction: number;
  test_fraction: number;
  text: string | null;
  custom_rows: number[][] | null;
  table: unknown;
  mapping: unknown;
  candles: unknown;
  [k: string]: unknown;
}

export interface GraphSpec {
  nodes: NodeSpec[];
  edges: [string, string][];
  train: TrainSpec;
  edge_settings: EdgeSetting[];
}

/** TrainSpec's defaults (engine.json's train_defaults, the backend's own). */
export const TRAIN_DEFAULTS: Readonly<TrainSpec> = {
  dataset: 'synthetic',
  task: 'auto',
  epochs: 1,
  steps: null,
  lr: 0.01,
  batch_size: 64,
  samples: 1024,
  num_classes: 10,
  optimizer: 'adam',
  weight_decay: null,
  seed: 0,
  custom_rows: null,
  checkpoint: false,
  resume: false,
  device: 'cpu',
  val_fraction: 0.2,
  test_fraction: 0.1,
  init_run: null,
  text: null,
  tokenizer: 'char',
  bpe_vocab: 512,
  diffusion_steps: 1000,
  sample_steps: 50,
  guidance: 1.0,
  recon_loss: 'auto',
  early_stop: 0,
  table: null,
  mapping: null,
  candles: null,
};

function copy<T>(v: T): T {
  return v === undefined ? v : (JSON.parse(JSON.stringify(v)) as T);
}

/** A graph as the backend reads a request: missing parts get their defaults, nothing is shared with `raw`. */
export function readSpec(raw: unknown): GraphSpec {
  const r = (raw ?? {}) as Record<string, unknown>;
  const nodes = ((r['nodes'] as unknown[]) ?? []).map((n) => {
    const o = n as Record<string, unknown>;
    return { id: String(o['id']), type: String(o['type']), params: copy((o['params'] as Params) ?? {}) };
  });
  const edges = ((r['edges'] as unknown[]) ?? []).map((e) => {
    const [s, t] = e as [string, string];
    return [String(s), String(t)] as [string, string];
  });
  const edge_settings = ((r['edge_settings'] as unknown[]) ?? []).map((e) => {
    const o = e as Record<string, unknown>;
    return {
      source: String(o['source']),
      target: String(o['target']),
      transform: o['transform'] === undefined ? 'auto' : String(o['transform']),
      params: copy((o['params'] as Params) ?? {}),
    };
  });
  const train = { ...copy(TRAIN_DEFAULTS), ...copy((r['train'] as Record<string, unknown>) ?? {}) } as TrainSpec;
  return { nodes, edges, train, edge_settings };
}

export function cloneSpec(s: GraphSpec): GraphSpec {
  return copy(s);
}

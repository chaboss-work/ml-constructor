/**
 * Stage 36.2 — the cases the engine is checked against (offline-cases.json, made by backend/tools/offline_bake.py
 * from the backend's own answers): how one is run and compared. Used by offline.spec.ts and by hand; the editor
 * itself never imports this.
 */

import catalogEn from './baked/catalog.en.json';
import engineJson from './baked/engine.json';
import localeRu from './baked/locale.ru.json';
import './layers/index';
import { suggestForGraph } from './adapters';
import { connectionOptions } from './builder';
import { setEngineData, type EngineData } from './catalog';
import { diagnose } from './diagnostics';
import { setLanguage, type Lang } from './i18n';
import { PyError, PyFloat, PyTuple, floatRepr } from './py';
import { GraphError } from './shapes';
import { readSpec } from './spec';

export interface OfflineCase {
  name: string;
  lang: Lang;
  spec: unknown;
  diagnose: Record<string, unknown>;
  suggest?: unknown;
  /** "source->target" -> the inspector's answer, or (as the repository keeps them) its fingerprint */
  connections?: Record<string, unknown>;
}

let ready = false;
export function loadEngine(): void {
  if (ready) return;
  setEngineData({ catalog: catalogEn, engine: engineJson } as unknown as EngineData);
  ready = true;
}

/** An answer as JSON gives it: Python's floats and tuples as plain numbers and lists, no undefined keys. */
export function plain(v: unknown): unknown {
  if (v instanceof PyFloat) return v.v;
  if (v instanceof PyTuple) return v.items.map(plain);
  if (v instanceof Map) return Object.fromEntries([...v.entries()].map(([k, x]) => [k, plain(x)]));
  if (Array.isArray(v)) return v.map(plain);
  if (v && typeof v === 'object') {
    const o: Record<string, unknown> = {};
    for (const [k, x] of Object.entries(v)) if (x !== undefined) o[k] = plain(x);
    return o;
  }
  return v;
}

/** The text test_end_to_end._offline_digest hashes: whole numbers as integers, sorted keys, no spaces. */
export function canonicalJson(v: unknown): string {
  if (v === null || v === undefined) return 'null';
  if (typeof v === 'number') {
    if (Number.isInteger(v)) return Math.abs(v) >= 1e21 ? BigInt(v).toString() : String(v);
    return floatRepr(v);
  }
  if (typeof v === 'string' || typeof v === 'boolean') return JSON.stringify(v);
  if (Array.isArray(v)) return `[${v.map(canonicalJson).join(',')}]`;
  const o = v as Record<string, unknown>;
  return `{${Object.keys(o)
    .filter((k) => o[k] !== undefined)
    .sort()
    .map((k) => `${JSON.stringify(k)}:${canonicalJson(o[k])}`)
    .join(',')}}`;
}

/** SHA-1 of a text's UTF-8 bytes, in hex (what Python's hashlib.sha1 gives; no Node or browser API needed). */
export function sha1(text: string): string {
  const bytes = new TextEncoder().encode(text);
  const words = new Uint32Array((((bytes.length + 8) >> 6) + 1) * 16);
  bytes.forEach((b, i) => (words[i >> 2] |= b << (24 - (i % 4) * 8)));
  words[bytes.length >> 2] |= 0x80 << (24 - (bytes.length % 4) * 8);
  words[words.length - 1] = bytes.length * 8;
  const h = [0x67452301, 0xefcdab89, 0x98badcfe, 0x10325476, 0xc3d2e1f0];
  const w = new Uint32Array(80);
  const rol = (x: number, n: number) => (x << n) | (x >>> (32 - n));
  for (let i = 0; i < words.length; i += 16) {
    for (let t = 0; t < 80; t++) w[t] = t < 16 ? words[i + t] : rol(w[t - 3] ^ w[t - 8] ^ w[t - 14] ^ w[t - 16], 1);
    let [a, b, c, d, e] = h;
    for (let t = 0; t < 80; t++) {
      const f = t < 20 ? (b & c) | (~b & d) : t < 40 ? b ^ c ^ d : t < 60 ? (b & c) | (b & d) | (c & d) : b ^ c ^ d;
      const k = t < 20 ? 0x5a827999 : t < 40 ? 0x6ed9eba1 : t < 60 ? 0x8f1bbcdc : 0xca62c1d6;
      const tmp = (rol(a, 5) + f + e + k + w[t]) >>> 0;
      e = d;
      d = c;
      c = rol(b, 30) >>> 0;
      b = a;
      a = tmp;
    }
    h[0] = (h[0] + a) >>> 0;
    h[1] = (h[1] + b) >>> 0;
    h[2] = (h[2] + c) >>> 0;
    h[3] = (h[3] + d) >>> 0;
    h[4] = (h[4] + e) >>> 0;
  }
  return h.map((x) => x.toString(16).padStart(8, '0')).join('');
}

export const digest = (answer: unknown): string => sha1(canonicalJson(answer)).slice(0, 16);

/** What a request answers, as the cases keep it: its result, or the error's kind and text. */
export function answerOf(call: () => unknown): Record<string, unknown> {
  try {
    return { result: plain(call()) };
  } catch (e) {
    if (e instanceof PyError) return { error: e.pyType, message: e.message };
    if (e instanceof GraphError) return { error: e.constructor.name, message: e.message };
    throw e;
  }
}

/** The first place where two JSON values differ, or null. */
export function firstDiff(a: unknown, b: unknown, path = ''): string | null {
  if (a === b) return null;
  if (Array.isArray(a) && Array.isArray(b)) {
    if (a.length !== b.length) return `${path}: ${a.length} items here, ${b.length} in the backend's`;
    for (let i = 0; i < a.length; i++) {
      const d = firstDiff(a[i], b[i], `${path}[${i}]`);
      if (d) return d;
    }
    return null;
  }
  if (a && b && typeof a === 'object' && typeof b === 'object' && !Array.isArray(a) && !Array.isArray(b)) {
    const oa = a as Record<string, unknown>;
    const ob = b as Record<string, unknown>;
    for (const k of [...new Set([...Object.keys(oa), ...Object.keys(ob)])].sort()) {
      if (!(k in oa)) return `${path}.${k}: missing here (the backend's: ${JSON.stringify(ob[k])?.slice(0, 300)})`;
      if (!(k in ob)) return `${path}.${k}: not in the backend's (here: ${JSON.stringify(oa[k])?.slice(0, 300)})`;
      const d = firstDiff(oa[k], ob[k], `${path}.${k}`);
      if (d) return d;
    }
    return null;
  }
  return `${path}: ${JSON.stringify(a)?.slice(0, 600)} here, ${JSON.stringify(b)?.slice(0, 600)} in the backend's`;
}

/** A problem as the cases keep it: its title, why and category are the catalogue's (checked apart). */
function kept(p: unknown): unknown {
  if (!p || typeof p !== 'object') return p;
  const { title: _t, why: _w, category: _c, ...rest } = p as Record<string, unknown>;
  return rest;
}

/** Where the engine's answers to a case differ from the backend's (null: they are the same). */
export function checkCase(c: OfflineCase): string | null {
  loadEngine();
  setLanguage(c.lang, c.lang === 'ru' ? (localeRu as Record<string, string>) : null);
  const got = plain(diagnose(readSpec(c.spec))) as Record<string, unknown>;
  const mine = {
    ...got,
    problems: (got['problems'] as unknown[]).map(kept),
    warnings: (got['warnings'] as unknown[]).map(kept),
    train_issue: kept(got['train_issue']),
  };
  const d = firstDiff(mine, c.diagnose, 'diagnose');
  if (d) return d;
  if (c.suggest !== undefined) {
    const s = firstDiff(answerOf(() => suggestForGraph(readSpec(c.spec))), c.suggest, 'suggest');
    if (s) return s;
  }
  for (const [edge, want] of Object.entries(c.connections ?? {})) {
    const [source, target] = edge.split('->');
    const answer = answerOf(() => connectionOptions(readSpec(c.spec), source, target));
    const o = typeof want === 'string' ? (digest(answer) === want ? null : `connections[${edge}]: another answer (offline_bake.py --full shows it)`) : firstDiff(answer, want, `connections[${edge}]`);
    if (o) return o;
  }
  return null;
}

// Stage 37 — the manual: the .json files are what the Markdown gives (tools/build-manual.ts), the two languages
// have the same topics, anchors and examples, every component answers the six questions in order with a simple
// and an advanced example, every layer of the palette and every one of its settings has its place, every link
// leads somewhere, and every example graph builds — with the numbers its text gives.
import { describe, expect, it } from 'vitest';

import catalogEn from '../offline/baked/catalog.en.json';
import { answer } from '../offline/engine';
import manualEn from './manual.en.json';
import manualRu from './manual.ru.json';
import {
  EXAMPLE_PREFIX,
  PART_ORDER,
  anchorsOf,
  buildManual,
  inlineText,
  linksOf,
  type Block,
  type ExampleGraph,
  type Manual,
  type Topic,
} from './manual-parse';

const LANGS = ['en', 'ru'] as const;
const MANUALS: Record<string, Manual> = { en: manualEn as unknown as Manual, ru: manualRu as unknown as Manual };
// the disk is read as i18n.spec reads it: node:fs imported at run time, out of the bundler's way
const FS_MODULE = 'node:fs';
const fs = (await import(/* @vite-ignore */ FS_MODULE)) as {
  readFileSync(p: URL, encoding: 'utf-8'): string;
  readdirSync(p: URL, o: { withFileTypes: true }): { name: string; isDirectory(): boolean }[];
};
const DOCS = new URL('../../../../../docs/manual/', import.meta.url);

/** Every .md under a folder, as paths relative to it ("layers/Linear.md"). */
function mdFiles(dir: URL, prefix = ''): string[] {
  const found: string[] = [];
  for (const e of fs.readdirSync(dir, { withFileTypes: true })) {
    if (e.isDirectory()) found.push(...mdFiles(new URL(`${e.name}/`, dir), `${prefix}${e.name}/`));
    else if (e.name.endsWith('.md')) found.push(prefix + e.name);
  }
  return found.sort();
}

/** Whether a graph has a layer of this type, on the canvas or inside a block (a Repeat's chain, as a transformer stack). */
const usesType = (nodes: { type: string; params?: Record<string, unknown> }[], type: string): boolean =>
  nodes.some((n) => n.type === type || (Array.isArray(n.params?.['layers']) && usesType(n.params['layers'] as typeof nodes, type)));

const byId = (lang: string) => new Map(MANUALS[lang].topics.map((t) => [t.id, t]));
const graphsOf = (t: Topic): ExampleGraph[] =>
  t.parts.flatMap((p) => p.blocks.filter((b): b is Extract<Block, { t: 'graph' }> => b.t === 'graph').map((b) => b.graph));
const headings = (blocks: Block[], level: 3 | 4 = 3) =>
  blocks.filter((b): b is Extract<Block, { t: 'h' }> => b.t === 'h' && b.level === level);

describe('the manual (docs/manual → core/manual/manual.<lang>.json)', () => {
  for (const lang of LANGS) {
    it(`${lang}: the .json is what the Markdown gives (else: node tools/build-manual.ts)`, () => {
      const dir = new URL(`${lang}/`, DOCS);
      const files = mdFiles(dir).map((file) => ({ file, source: fs.readFileSync(new URL(file, dir), 'utf-8') }));
      expect(JSON.parse(JSON.stringify(buildManual(lang, files)))).toEqual(MANUALS[lang]);
    });
  }

  it('both languages have the same topics, groups, anchors, kinds and example graphs', () => {
    const en = byId('en');
    const ru = byId('ru');
    expect([...ru.keys()].sort()).toEqual([...en.keys()].sort());
    const wrong: string[] = [];
    for (const [id, a] of en) {
      const b = ru.get(id)!;
      if (a.group !== b.group || a.kind !== b.kind || a.examples !== b.examples || a.order !== b.order) {
        wrong.push(`${id}: group/kind/examples/order differ`);
      }
      if (JSON.stringify(anchorsOf(a)) !== JSON.stringify(anchorsOf(b))) wrong.push(`${id}: anchors ${anchorsOf(a)} ≠ ${anchorsOf(b)}`);
      if (JSON.stringify(graphsOf(a)) !== JSON.stringify(graphsOf(b))) wrong.push(`${id}: the example graphs differ`);
    }
    expect(wrong).toEqual([]);
  });

  for (const lang of LANGS) {
    it(`${lang}: every component answers the six questions, in order, and ends with its examples`, () => {
      const wrong: string[] = [];
      for (const t of MANUALS[lang].topics) {
        if (!t.summary.trim() || t.summary.length > 220) wrong.push(`${t.id}: the summary is empty or longer than 220 characters`);
        if (t.kind !== 'component') continue;
        const want = t.examples === 'none' ? PART_ORDER.filter((k) => k !== 'examples') : PART_ORDER;
        const keys = t.parts.map((p) => p.key);
        if (JSON.stringify(keys) !== JSON.stringify(want)) {
          wrong.push(`${t.id}: parts ${t.parts.map((p) => p.title).join(' / ')}`);
          continue;
        }
        for (const p of t.parts) if (!p.blocks.length) wrong.push(`${t.id}: "${p.title}" is empty`);
        const ex = t.parts.find((p) => p.key === 'examples');
        if (!ex) continue;
        const hs = headings(ex.blocks).map((h) => inlineText(h.c));
        const pre = EXAMPLE_PREFIX[lang];
        const wantHs = t.examples === 'both' ? [pre.simple, pre.advanced] : [pre.simple];
        if (hs.length !== wantHs.length || hs.some((h, k) => !h.startsWith(wantHs[k]))) {
          wrong.push(`${t.id}: the examples are ${JSON.stringify(hs)}`);
        }
      }
      expect(wrong).toEqual([]);
    });
  }

  for (const lang of LANGS) {
    it(`${lang}: every layer of the palette has a topic, every setting an anchor, both examples a graph with it`, () => {
      const topics = byId(lang);
      const wrong: string[] = [];
      for (const l of catalogEn.layers as { type: string; category: string; params: { name: string }[] }[]) {
        const t = topics.get(`layer/${l.type}`);
        if (!t) {
          wrong.push(`layer/${l.type}: no topic`);
          continue;
        }
        if (t.group !== `layer/${l.category}`) wrong.push(`${t.id}: group ${t.group}, the palette says layer/${l.category}`);
        if (t.kind !== 'component' || t.examples !== 'both') wrong.push(`${t.id}: a layer is a component with both examples`);
        const anchors = new Set(anchorsOf(t));
        for (const p of l.params) if (!anchors.has(p.name)) wrong.push(`${t.id}: no anchor {#${p.name}}`);
        const ex = t.parts.find((p) => p.key === 'examples');
        if (!ex) continue;
        // each example (from its heading to the next) holds a graph that uses the layer
        let cur: Block[] | null = null;
        const per: Block[][] = [];
        for (const b of ex.blocks) {
          if (b.t === 'h' && b.level === 3) per.push((cur = []));
          else cur?.push(b);
        }
        per.forEach((blocks, k) => {
          const g = blocks.filter((b) => b.t === 'graph') as Extract<Block, { t: 'graph' }>[];
          if (!g.length) wrong.push(`${t.id}: example ${k + 1} has no graph`);
          else if (!g.some((b) => usesType(b.graph.nodes, l.type))) wrong.push(`${t.id}: example ${k + 1} does not use ${l.type}`);
        });
      }
      expect(wrong).toEqual([]);
    });
  }

  for (const lang of LANGS) {
    it(`${lang}: every link leads to a topic and an anchor that exist`, () => {
      const topics = byId(lang);
      const wrong: string[] = [];
      for (const t of MANUALS[lang].topics) {
        for (const link of linksOf(t)) {
          if (/^https:\/\//.test(link)) continue;
          const [id, anchor] = link.startsWith('#') ? [t.id, link.slice(1)] : link.split('#');
          const target = topics.get(id);
          if (!target) wrong.push(`${t.id} → ${link}: no such topic`);
          else if (anchor && !anchorsOf(target).includes(anchor)) wrong.push(`${t.id} → ${link}: no such anchor`);
        }
      }
      expect(wrong).toEqual([]);
    });
  }

  it('every example graph builds, with the numbers its text gives', async () => {
    const wrong: string[] = [];
    for (const t of MANUALS['en'].topics) {
      for (const [k, g] of graphsOf(t).entries()) {
        const spec = {
          nodes: g.nodes.map((n) => ({ id: n.id, type: n.type, params: n.params ?? {} })),
          edges: g.edges,
          edge_settings: g.edge_settings ?? [],
          train: g.train ?? {},
        };
        const res = await answer('POST', '/build', spec, 'en');
        const body = res.body as {
          ok?: boolean;
          total_params?: number;
          layers?: { id: string; type: string; out_shape: number[] | null }[];
          detail?: unknown;
        };
        const at = `${t.id} graph ${k + 1}`;
        if (res.status !== 200 || !body.ok) {
          wrong.push(`${at}: does not build — ${JSON.stringify(body.detail ?? body).slice(0, 300)}`);
          continue;
        }
        const want = g.expect ?? {};
        if (want.params !== undefined && body.total_params !== want.params) {
          wrong.push(`${at}: ${body.total_params} parameters, the text says ${want.params}`);
        }
        const shapeOf = (id: string) => body.layers?.find((l) => l.id === id)?.out_shape ?? null;
        if (want.out) {
          const outs = (body.layers ?? []).filter((l) => l.type === 'Output');
          const got = outs.length === 1 ? outs[0].out_shape : null;
          if (JSON.stringify(got) !== JSON.stringify(want.out)) wrong.push(`${at}: the output is ${JSON.stringify(got)}, the text says ${JSON.stringify(want.out)}`);
        }
        for (const [id, sh] of Object.entries(want.shapes ?? {})) {
          if (JSON.stringify(shapeOf(id)) !== JSON.stringify(sh)) {
            wrong.push(`${at}: ${id} gives ${JSON.stringify(shapeOf(id))}, the text says ${JSON.stringify(sh)}`);
          }
        }
      }
    }
    expect(wrong).toEqual([]);
  });
});

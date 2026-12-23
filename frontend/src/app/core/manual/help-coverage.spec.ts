// Stage 37 — the "?" next to the fields: every field of the editor and of its windows has one, and every one leads to
// a topic of the manual that exists, at a place in it that exists. A "?" whose target is computed (the layer, the
// connection, the dataset, the optimizer, the growth rule shown) is checked for every value it can take.
import { describe, expect, it } from 'vitest';

import catalogEn from '../offline/baked/catalog.en.json';
import { TRANSFORMS } from '../offline/connections';
import manualEn from './manual.en.json';
import manualRu from './manual.ru.json';
import { anchorsOf, type Manual } from './manual-parse';

// the disk is read as i18n.spec reads it: node:fs imported at run time, out of the bundler's way
const FS_MODULE = 'node:fs';
const fs = (await import(/* @vite-ignore */ FS_MODULE)) as { readFileSync(p: URL, encoding: 'utf-8'): string };
const EDITOR = new URL('../../editor/', import.meta.url);
const TEMPLATES = [
  'editor.page.html',
  'data-sheet.html',
  'candle-panel.html',
  'formula-editor.html',
  'growing-panel.html',
  'hybrids-panel.html',
];
const read = (f: string): string => fs.readFileSync(new URL(f, EDITOR), 'utf-8').replace(/<!--[\s\S]*?-->/g, '');

interface CatalogLayer {
  type: string;
  params: { name: string }[];
}
interface GrowCatalog {
  algorithms: { id: string; params: { key: string }[] }[];
  limits: { key: string }[];
}
const catalog = catalogEn as unknown as {
  layers: CatalogLayer[];
  datasets: { id: string }[];
  optimizers: { id: string }[];
  growing: GrowCatalog;
};

/** the knobs Hybrids can tune (backend/mlconstructor/evolve.py: lr, batch_size, optimizer, weight_decay, dropout:<node>) */
const HYBRID_KNOBS = ['lr', 'batch_size', 'optimizer', 'weight_decay', 'dropout'];

/** every place a computed "?" can lead to, by the expression the template computes it with */
const DYNAMIC: Record<string, () => string[]> = {
  'paramTopic(node, inner, p)': () => catalog.layers.flatMap((l) => l.params.map((p) => `layer/${l.type}#${p.name}`)),
  "'layer/' + n.type": () => catalog.layers.map((l) => `layer/${l.type}`),
  "'edge/' + (ce.transform || 'auto')": () => ['edge/auto', ...[...TRANSFORMS.keys()].map((k) => `edge/${k}`)],
  "'edge/' + ce.transform + '#' + p.name": () =>
    [...TRANSFORMS.entries()].flatMap(([k, cls]) =>
      [[1, 28, 28], [16, 8], [64]].flatMap((shape) => cls.paramDefs(shape).map((p) => `edge/${k}#${p.name}`)),
    ),
  'datasetTopic()': () => ['train/dataset', ...catalog.datasets.map((d) => `data/${d.id}`)],
  "'opt/' + optimizer()": () => catalog.optimizers.map((o) => `opt/${o.id}`),
  "'grow/' + s.algorithm": () => catalog.growing.algorithms.map((a) => `grow/${a.id}`),
  "'grow/' + s.algorithm + '#' + p.key": () => catalog.growing.algorithms.flatMap((a) => a.params.map((p) => `grow/${a.id}#${p.key}`)),
  'growRuleTopic(params, r.def.key)': () => catalog.growing.algorithms.flatMap((a) => a.params.map((p) => `grow/${a.id}#${p.key}`)),
  "'grow/limits#' + d.key": () => catalog.growing.limits.map((d) => `grow/limits#${d.key}`),
  "'window/hybrids#' + (k.key.startsWith('dropout:') ? 'dropout' : k.key)": () => HYBRID_KNOBS.map((k) => `window/hybrids#${k}`),
  "dataset() === 'candles' ? 'window/candles' : 'window/data'": () => ['window/candles', 'window/data'],
};

/** the inside of each element of a class, up to its closing tag (these elements do not nest in their own kind) */
function elementsWith(html: string, cls: RegExp): { where: string; inner: string }[] {
  const out: { where: string; inner: string }[] = [];
  const open = new RegExp(`<([a-z]+)\\b[^>]*\\bclass="${cls.source}[^"]*"[^>]*>`, 'g');
  for (const m of html.matchAll(open)) {
    const tag = m[1];
    const start = m.index! + m[0].length;
    const end = html.indexOf(`</${tag}>`, start);
    out.push({ where: m[0].slice(0, 120), inner: html.slice(start, end) });
  }
  return out;
}

function targetsOf(html: string): { expr: string; targets: string[] }[] {
  return [...html.matchAll(/\[topic\]="([^"]*)"/g)].map((m) => {
    const expr = m[1];
    const literal = /^'([^']*)'$/.exec(expr);
    if (literal) return { expr, targets: [literal[1]] };
    const all = DYNAMIC[expr];
    return { expr, targets: all ? [...new Set(all())] : [] };
  });
}

describe('the "?" next to the fields', () => {
  for (const file of TEMPLATES) {
    const html = read(file);

    it(`${file}: every field's label, and every window's title, has its "?"`, () => {
      const bare = [
        ...elementsWith(html, /(?:[^"]* )?f-label/),
        ...elementsWith(html, /sheet-h/),
        ...elementsWith(html, /switch(?: [^"]*)?/).filter((e) => e.where.startsWith('<label')),
      ]
        .filter((e) => !e.inner.includes('<mlc-help'))
        .map((e) => e.where);
      expect(bare).toEqual([]);
    });

    it(`${file}: every computed "?" is one this test knows every value of`, () => {
      const unknown = targetsOf(html)
        .filter((t) => !t.targets.length)
        .map((t) => t.expr);
      expect(unknown).toEqual([]);
    });
  }

  for (const lang of ['en', 'ru'] as const) {
    const manual = (lang === 'en' ? manualEn : manualRu) as unknown as Manual;
    const byId = new Map(manual.topics.map((t) => [t.id, t]));

    it(`[${lang}] every "?" leads to a topic, at a place that is in it`, () => {
      const wrong: string[] = [];
      for (const file of TEMPLATES) {
        for (const { targets } of targetsOf(read(file))) {
          for (const target of targets) {
            const [id, anchor] = target.split('#');
            const topic = byId.get(id);
            if (!topic) wrong.push(`${file}: ${target} — no such topic`);
            else if (anchor && !anchorsOf(topic).includes(anchor)) wrong.push(`${file}: ${target} — no such place in the topic`);
          }
        }
      }
      expect([...new Set(wrong)]).toEqual([]);
    });
  }
});

/**
 * Stage 37 — the manual: one Markdown file per topic (docs/manual/<lang>/…), parsed into plain data the
 * manual tab draws with Angular templates (no HTML from text, nothing to sanitize).
 *
 * This module imports nothing, so `node tools/build-manual.ts` can run it as it is (Node strips the types).
 *
 * A topic file:
 *
 *     ---
 *     id: layer/Linear
 *     title: Linear
 *     summary: One sentence: what it is.
 *     group: layer/dense
 *     order: 10                      (optional)
 *     keywords: dense, fully connected (optional)
 *     kind: component                (or guide: free headings)
 *     examples: both                 (or simple, or none: no examples, on purpose)
 *     ---
 *     ## What it is / ## Why you need it / ## How to use it / ## Limits / ## How it works / ## Examples
 *
 * (in Russian: Что это / Зачем это нужно / Как использовать / Пределы / Как это работает / Примеры). Inside a
 * part: paragraphs, `### Heading {#anchor}`, `#### Heading`, lists (`- `, `1. `), tables (`| a | b |`), notes
 * (`> `), code blocks, and a graph to open in the editor (a ```mlc-graph block holding JSON). Inline:
 * `code`, **bold**, *italic*, [a link](layer/Conv2d#kernel_size) — another topic, an anchor in it, `#anchor`
 * in this one, or https://….
 */

export type PartKey = 'what' | 'why' | 'how' | 'limits' | 'inside' | 'examples' | 'other';

/** The six questions every component answers, in this order. */
export const PART_ORDER: readonly PartKey[] = ['what', 'why', 'how', 'limits', 'inside', 'examples'];

/** The part headings, as written in the files. */
export const PART_TITLES: Record<string, Record<Exclude<PartKey, 'other'>, string>> = {
  en: {
    what: 'What it is',
    why: 'Why you need it',
    how: 'How to use it',
    limits: 'Limits',
    inside: 'How it works',
    examples: 'Examples',
  },
  ru: {
    what: 'Что это',
    why: 'Зачем это нужно',
    how: 'Как использовать',
    limits: 'Пределы',
    inside: 'Как это работает',
    examples: 'Примеры',
  },
};

/** How the two examples start their headings. */
export const EXAMPLE_PREFIX: Record<string, { simple: string; advanced: string }> = {
  en: { simple: 'Simple example', advanced: 'Advanced example' },
  ru: { simple: 'Простой пример', advanced: 'Сложный пример' },
};

export type Inline =
  | string
  | { b: Inline[] }
  | { i: Inline[] }
  | { code: string }
  | { link: string; c: Inline[] };

export interface ExampleGraph {
  nodes: { id: string; type: string; params?: Record<string, unknown> }[];
  edges: string[][];
  edge_settings?: { source: string; target: string; transform: string; params?: Record<string, unknown> }[];
  train?: Record<string, unknown>;
  /** What the example says about the network, checked by the tests against the real build. */
  expect?: { params?: number; out?: number[]; shapes?: Record<string, number[]> };
}

export type Block =
  | { t: 'p'; c: Inline[] }
  | { t: 'h'; level: 3 | 4; id: string | null; c: Inline[] }
  | { t: 'ul' | 'ol'; items: Inline[][] }
  | { t: 'code'; lang: string; text: string }
  | { t: 'table'; head: Inline[][]; rows: Inline[][][] }
  | { t: 'note'; c: Inline[] }
  | { t: 'graph'; graph: ExampleGraph };

export interface Part {
  key: PartKey;
  title: string;
  blocks: Block[];
}

export interface Topic {
  id: string;
  title: string;
  summary: string;
  group: string;
  order: number;
  keywords: string[];
  kind: 'component' | 'guide';
  examples: 'both' | 'simple' | 'none';
  parts: Part[];
  /** The file it came from, relative to docs/manual/<lang>/ (for messages). */
  file: string;
}

export interface Manual {
  lang: string;
  topics: Topic[];
}

export class ManualError extends Error {
  readonly file: string;
  readonly line: number;

  constructor(file: string, line: number, message: string) {
    super(`${file}:${line}: ${message}`);
    this.file = file;
    this.line = line;
  }
}

// --------------------------------------------------------------------------------------------- inline

const INLINE_STOP = /[`*\\[]/;

/** Inline markup: `code`, **bold**, *italic*, [text](target), \-escapes. */
export function parseInline(text: string, file = '', line = 0): Inline[] {
  const out: Inline[] = [];
  let buf = '';
  const flush = () => {
    if (buf) out.push(buf);
    buf = '';
  };
  let i = 0;
  while (i < text.length) {
    const ch = text[i];
    if (ch === '\\' && i + 1 < text.length) {
      buf += text[i + 1];
      i += 2;
      continue;
    }
    if (ch === '`') {
      const end = text.indexOf('`', i + 1);
      if (end < 0) throw new ManualError(file, line, `an unclosed \` in: ${text}`);
      flush();
      out.push({ code: text.slice(i + 1, end) });
      i = end + 1;
      continue;
    }
    if (ch === '*' && text[i + 1] === '*') {
      const end = findClose(text, i + 2, '**');
      if (end < 0) throw new ManualError(file, line, `an unclosed ** in: ${text}`);
      flush();
      out.push({ b: parseInline(text.slice(i + 2, end), file, line) });
      i = end + 2;
      continue;
    }
    if (ch === '*' && i + 1 < text.length && !/\s/.test(text[i + 1]) && (i === 0 || !/[\w*]/.test(text[i - 1]))) {
      const end = findItalicClose(text, i + 1);
      if (end > 0) {
        flush();
        out.push({ i: parseInline(text.slice(i + 1, end), file, line) });
        i = end + 1;
        continue;
      }
    }
    if (ch === '[') {
      const close = findClose(text, i + 1, ']');
      if (close > 0 && text[close + 1] === '(') {
        const end = text.indexOf(')', close + 2);
        if (end < 0) throw new ManualError(file, line, `an unclosed link in: ${text}`);
        flush();
        out.push({ link: text.slice(close + 2, end).trim(), c: parseInline(text.slice(i + 1, close), file, line) });
        i = end + 1;
        continue;
      }
    }
    // plain text up to the next special character
    const rest = text.slice(i + 1);
    const m = rest.search(INLINE_STOP);
    const stop = m < 0 ? text.length : i + 1 + m;
    buf += text.slice(i, stop);
    i = stop;
  }
  flush();
  return out;
}

/** The index of `close` after `from`, skipping `code` spans and escapes. */
function findClose(text: string, from: number, close: string): number {
  for (let j = from; j < text.length; j++) {
    if (text[j] === '\\') {
      j++;
      continue;
    }
    if (text[j] === '`') {
      const e = text.indexOf('`', j + 1);
      if (e < 0) return -1;
      j = e;
      continue;
    }
    if (text.startsWith(close, j)) return j;
  }
  return -1;
}

/** A closing * that ends a word (not a ** and not followed by a letter). */
function findItalicClose(text: string, from: number): number {
  for (let j = from; j < text.length; j++) {
    if (text[j] === '\\') {
      j++;
      continue;
    }
    if (text[j] === '`') {
      const e = text.indexOf('`', j + 1);
      if (e < 0) return -1;
      j = e;
      continue;
    }
    if (text[j] === '*' && text[j + 1] !== '*' && !/\s/.test(text[j - 1]) && !/\w/.test(text[j + 1] ?? '')) return j;
  }
  return -1;
}

/** The plain text of some inline markup (for search and for titles). */
export function inlineText(c: Inline[]): string {
  return c
    .map((x) => (typeof x === 'string' ? x : 'code' in x ? x.code : 'b' in x ? inlineText(x.b) : 'i' in x ? inlineText(x.i) : inlineText(x.c)))
    .join('');
}

// --------------------------------------------------------------------------------------------- blocks

const HEADING_ANCHOR = /\s*\{#([A-Za-z0-9_.:-]+)\}\s*$/;

function partKeyOf(lang: string, title: string): PartKey {
  const titles = PART_TITLES[lang] ?? PART_TITLES['en'];
  for (const k of PART_ORDER) if (titles[k as Exclude<PartKey, 'other'>] === title) return k;
  return 'other';
}

function parseFrontMatter(lines: string[], file: string): { meta: Record<string, string>; next: number } {
  if (lines[0]?.trim() !== '---') throw new ManualError(file, 1, 'a topic starts with front matter (---)');
  const meta: Record<string, string> = {};
  for (let i = 1; i < lines.length; i++) {
    const ln = lines[i];
    if (ln.trim() === '---') return { meta, next: i + 1 };
    if (!ln.trim()) continue;
    const m = /^([a-z_]+):\s*(.*)$/.exec(ln);
    if (!m) throw new ManualError(file, i + 1, `not a "key: value" line: ${ln}`);
    meta[m[1]] = m[2].trim();
  }
  throw new ManualError(file, 1, 'the front matter is not closed (---)');
}

/** One topic file → a topic. */
export function parseTopic(source: string, lang: string, file: string): Topic {
  const lines = source.replace(/\r\n?/g, '\n').split('\n');
  const { meta, next } = parseFrontMatter(lines, file);
  for (const k of ['id', 'title', 'summary', 'group']) {
    if (!meta[k]) throw new ManualError(file, 1, `the front matter has no ${k}`);
  }
  const kind = (meta['kind'] || 'component') as Topic['kind'];
  if (kind !== 'component' && kind !== 'guide') throw new ManualError(file, 1, `kind is component or guide, not ${kind}`);
  const examples = (meta['examples'] || 'both') as Topic['examples'];
  if (!['both', 'simple', 'none'].includes(examples)) throw new ManualError(file, 1, `examples is both, simple or none`);
  const topic: Topic = {
    id: meta['id'],
    title: meta['title'],
    summary: inlineText(parseInline(meta['summary'], file, 1)),
    group: meta['group'],
    order: meta['order'] ? Number(meta['order']) : 100,
    keywords: (meta['keywords'] ?? '')
      .split(',')
      .map((s) => s.trim())
      .filter(Boolean),
    kind,
    examples,
    parts: [],
    file,
  };
  if (!Number.isFinite(topic.order)) throw new ManualError(file, 1, `order is a number, not ${meta['order']}`);

  let part: Part | null = null;
  const push = (b: Block, at: number) => {
    if (!part) throw new ManualError(file, at, 'text before the first ## heading');
    part.blocks.push(b);
  };
  let para: string[] = [];
  let paraAt = 0;
  const endPara = () => {
    if (para.length) push({ t: 'p', c: parseInline(para.join(' '), file, paraAt) }, paraAt);
    para = [];
  };

  let i = next;
  while (i < lines.length) {
    const raw = lines[i];
    const ln = raw.trimEnd();
    const at = i + 1;
    if (!ln.trim()) {
      endPara();
      i++;
      continue;
    }
    if (ln.startsWith('```')) {
      endPara();
      const lang = ln.slice(3).trim();
      const body: string[] = [];
      i++;
      while (i < lines.length && !lines[i].trimEnd().startsWith('```')) body.push(lines[i++]);
      if (i >= lines.length) throw new ManualError(file, at, 'an unclosed ``` block');
      i++;
      if (lang === 'mlc-graph') {
        let graph: ExampleGraph;
        try {
          graph = JSON.parse(body.join('\n')) as ExampleGraph;
        } catch (e) {
          throw new ManualError(file, at, `the mlc-graph block is not JSON: ${(e as Error).message}`);
        }
        if (!Array.isArray(graph.nodes) || !Array.isArray(graph.edges)) {
          throw new ManualError(file, at, 'an mlc-graph has "nodes" and "edges"');
        }
        push({ t: 'graph', graph }, at);
      } else {
        push({ t: 'code', lang, text: body.join('\n') }, at);
      }
      continue;
    }
    const h = /^(#{2,4})\s+(.*)$/.exec(ln);
    if (h) {
      endPara();
      const level = h[1].length;
      let text = h[2].trim();
      if (level === 2) {
        part = { key: partKeyOf(lang, text), title: text, blocks: [] };
        topic.parts.push(part);
      } else {
        const a = HEADING_ANCHOR.exec(text);
        const id = a ? a[1] : null;
        if (a) text = text.slice(0, a.index).trim();
        push({ t: 'h', level: level as 3 | 4, id, c: parseInline(text, file, at) }, at);
      }
      i++;
      continue;
    }
    if (/^>\s?/.test(ln)) {
      endPara();
      const body: string[] = [];
      while (i < lines.length && /^>\s?/.test(lines[i].trimEnd())) body.push(lines[i++].trimEnd().replace(/^>\s?/, ''));
      push({ t: 'note', c: parseInline(body.join(' ').trim(), file, at) }, at);
      continue;
    }
    if (/^\|/.test(ln)) {
      endPara();
      const rows: string[] = [];
      while (i < lines.length && /^\|/.test(lines[i].trim())) rows.push(lines[i++].trim());
      if (rows.length < 2 || !/^\|[\s:|-]+\|?$/.test(rows[1])) throw new ManualError(file, at, 'a table has a header row and a |---| row');
      const cells = (r: string) =>
        splitRow(r).map((c) => parseInline(c.trim(), file, at));
      const head = cells(rows[0]);
      const body = rows.slice(2).map(cells);
      for (const r of body) {
        if (r.length !== head.length) throw new ManualError(file, at, `a table row has ${r.length} cells, the header ${head.length}`);
      }
      push({ t: 'table', head, rows: body }, at);
      continue;
    }
    const li = /^(\s*)([-*]|\d+\.)\s+(.*)$/.exec(ln);
    if (li && li[1].length === 0) {
      endPara();
      const ordered = /\d/.test(li[2]);
      const items: string[] = [];
      while (i < lines.length) {
        const l2 = lines[i].trimEnd();
        const m2 = /^([-*]|\d+\.)\s+(.*)$/.exec(l2);
        if (m2 && /\d/.test(m2[1]) === ordered) {
          items.push(m2[2]);
          i++;
        } else if (l2 && /^\s{2,}\S/.test(l2) && items.length) {
          items[items.length - 1] += ' ' + l2.trim();
          i++;
        } else break;
      }
      push({ t: ordered ? 'ol' : 'ul', items: items.map((s) => parseInline(s, file, at)) }, at);
      continue;
    }
    if (!para.length) paraAt = at;
    para.push(ln.trim());
    i++;
  }
  endPara();
  return topic;
}

/** The cells of a table row: split on | outside `code`. */
function splitRow(row: string): string[] {
  const s = row.replace(/^\|/, '').replace(/\|$/, '');
  const out: string[] = [];
  let cur = '';
  let code = false;
  for (let j = 0; j < s.length; j++) {
    const ch = s[j];
    if (ch === '\\' && s[j + 1] === '|') {
      cur += '|';
      j++;
      continue;
    }
    if (ch === '`') code = !code;
    if (ch === '|' && !code) {
      out.push(cur);
      cur = '';
      continue;
    }
    cur += ch;
  }
  out.push(cur);
  return out;
}

/** Every anchor a topic has (### … {#id}). */
export function anchorsOf(t: Topic): string[] {
  const out: string[] = [];
  for (const p of t.parts) for (const b of p.blocks) if (b.t === 'h' && b.id) out.push(b.id);
  return out;
}

/** Every link target in a topic. */
export function linksOf(t: Topic): string[] {
  const out: string[] = [];
  const walk = (c: Inline[]) => {
    for (const x of c) {
      if (typeof x === 'string' || 'code' in x) continue;
      if ('link' in x) {
        out.push(x.link);
        walk(x.c);
      } else walk('b' in x ? x.b : x.i);
    }
  };
  for (const p of t.parts) {
    for (const b of p.blocks) {
      if (b.t === 'p' || b.t === 'note') walk(b.c);
      else if (b.t === 'h') walk(b.c);
      else if (b.t === 'ul' || b.t === 'ol') b.items.forEach(walk);
      else if (b.t === 'table') {
        b.head.forEach(walk);
        b.rows.forEach((r) => r.forEach(walk));
      }
    }
  }
  return out;
}

/** The group order of the table of contents (the layer groups follow the palette's families). */
export const GROUP_ORDER: readonly string[] = [
  'start',
  'canvas',
  'layer/io',
  'layer/dense',
  'layer/conv',
  'layer/pool',
  'layer/activation',
  'layer/norm',
  'layer/reg',
  'layer/shape',
  'layer/merge',
  'layer/sequence',
  'layer/attention',
  'layer/llm',
  'layer/block',
  'layer/vision',
  'layer/diffusion',
  'layer/3d',
  'layer/growing',
  'edge',
  'check',
  'train',
  'opt',
  'data',
  'result',
  'grow',
  'window',
];

/** Topics in the table of contents' order: by group, then `order`, then title. */
export function sortTopics(topics: Topic[]): Topic[] {
  const g = (t: Topic) => {
    const k = GROUP_ORDER.indexOf(t.group);
    return k < 0 ? GROUP_ORDER.length : k;
  };
  return [...topics].sort((a, b) => g(a) - g(b) || a.order - b.order || a.title.localeCompare(b.title) || a.id.localeCompare(b.id));
}

/** Every topic file of one language → the manual (the same in the build script and in the tests). */
export function buildManual(lang: string, files: { file: string; source: string }[]): Manual {
  const topics = files.map((f) => parseTopic(f.source, lang, f.file));
  const seen = new Map<string, string>();
  for (const t of topics) {
    const was = seen.get(t.id);
    if (was) throw new ManualError(t.file, 1, `the id ${t.id} is taken by ${was}`);
    seen.set(t.id, t.file);
  }
  return { lang, topics: sortTopics(topics) };
}

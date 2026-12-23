/**
 * Stage 37 — the manual's text, loaded when the manual tab first opens (each language is a lazy chunk of its
 * own, so the editor does not grow), and a search over it.
 */
import type { Lang } from '../i18n/lang';
import { PART_ORDER, inlineText, type Block, type Inline, type Manual, type Topic } from './manual-parse';

const cache = new Map<Lang, Promise<Manual>>();

export function loadManual(lang: Lang): Promise<Manual> {
  let m = cache.get(lang);
  if (!m) {
    m = (lang === 'ru' ? import('./manual.ru.json') : import('./manual.en.json')).then(
      (mod) => ((mod as { default?: unknown }).default ?? mod) as Manual,
    );
    m.catch(() => cache.delete(lang)); // a failed load is tried again next time
    cache.set(lang, m);
  }
  return m;
}

/** The plain text of a block (for search). */
export function blockText(b: Block): string {
  switch (b.t) {
    case 'p':
    case 'note':
    case 'h':
      return inlineText(b.c);
    case 'ul':
    case 'ol':
      return b.items.map(inlineText).join(' ');
    case 'table':
      return [...b.head, ...b.rows.flat()].map(inlineText).join(' ');
    case 'code':
      return b.text;
    case 'graph':
      return b.graph.nodes.map((n) => `${n.id} ${n.type}`).join(' ');
  }
}

export interface SearchHit {
  topic: Topic;
  /** a place to scroll to: the anchor of the heading the words were found under (null: the top) */
  anchor: string | null;
  /** a few words around the first match in the text (empty when the title or summary matched) */
  snippet: string;
  score: number;
}

const norm = (s: string) => s.toLowerCase().replace(/ё/g, 'е');

interface TopicIndex {
  title: string;
  head: string;
  body: string;
  /** the text heading by heading, so a hit can scroll to the right place */
  sections: { anchor: string | null; text: string; low: string }[];
}

/** each topic's text, prepared for search once (the manual is not changed after it loads) */
const indexes = new WeakMap<Topic, TopicIndex>();

function indexOf(t: Topic): TopicIndex {
  let ix = indexes.get(t);
  if (!ix) {
    const sections: TopicIndex['sections'] = [];
    let cur = { anchor: null as string | null, text: '', low: '' };
    sections.push(cur);
    for (const p of t.parts) {
      for (const b of p.blocks) {
        if (b.t === 'h' && b.id) {
          cur = { anchor: b.id, text: '', low: '' };
          sections.push(cur);
        }
        cur.text += ' ' + blockText(b);
      }
    }
    for (const sec of sections) sec.low = norm(sec.text);
    ix = {
      title: norm(`${t.title} ${t.id}`),
      head: norm(`${t.summary} ${t.keywords.join(' ')}`),
      body: sections.map((sec) => sec.low).join(' '),
      sections,
    };
    indexes.set(t, ix);
  }
  return ix;
}

/** Topics that have every word of the query: in the title first, then the summary and keywords, then the text. */
export function searchManual(manual: Manual, query: string, limit = 40): SearchHit[] {
  const words = norm(query)
    .split(/[\s,.;:!?()«»"']+/)
    .filter((w) => w.length > 0);
  if (!words.length) return [];
  const hits: SearchHit[] = [];
  for (const t of manual.topics) {
    const { title, head, body, sections } = indexOf(t);
    let score = 0;
    let ok = true;
    for (const w of words) {
      if (title.includes(w)) score += 10;
      else if (head.includes(w)) score += 4;
      else if (body.includes(w)) score += 1;
      else {
        ok = false;
        break;
      }
    }
    if (!ok) continue;
    if (norm(t.title).startsWith(words[0])) score += 5;
    let anchor: string | null = null;
    let snippet = '';
    if (!words.every((w) => title.includes(w) || head.includes(w))) {
      const first = words.find((w) => !title.includes(w) && !head.includes(w))!;
      const sec = sections.find((x) => x.low.includes(first));
      if (sec) {
        anchor = sec.anchor;
        const plain = sec.text.replace(/\s+/g, ' ').trim();
        const at = norm(plain).indexOf(first);
        const from = Math.max(0, at - 50);
        snippet = (from > 0 ? '…' : '') + plain.slice(from, at + first.length + 70).trim() + (at + first.length + 70 < plain.length ? '…' : '');
      }
    }
    hits.push({ topic: t, anchor, snippet, score });
  }
  return hits.sort((a, b) => b.score - a.score).slice(0, limit);
}

/** The parts of a topic in the order of the six questions (a guide keeps its own order). */
export function partsInOrder(t: Topic) {
  if (t.kind !== 'component') return t.parts;
  return [...t.parts].sort((a, b) => PART_ORDER.indexOf(a.key) - PART_ORDER.indexOf(b.key));
}

export type { Inline };

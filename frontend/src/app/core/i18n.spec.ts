// Stage 24 — the editor in English and Russian: the dictionaries agree, nothing is left
// untranslated, numbers agree in Russian, and the page's template holds no words of its own.
import { describe, expect, it } from 'vitest';

import { textParts } from './fixes';
import { EN } from './i18n/en';
import { RU } from './i18n/ru';
import { dictOf, enForm, loadLang, resolveLang, ruForm, saveLang, setLang, tr } from './i18n';

const FS_MODULE = 'node:fs';
const fs = (await import(/* @vite-ignore */ FS_MODULE)) as { readFileSync(p: URL, encoding: 'utf-8'): string };
const SRC = new URL('../../', import.meta.url); // frontend/src/
const read = (rel: string): string => fs.readFileSync(new URL(rel, SRC), 'utf-8');

type Leaf = { path: string; value: unknown };
function leaves(obj: Record<string, unknown>, prefix = ''): Leaf[] {
  return Object.entries(obj).flatMap(([k, v]) =>
    v && typeof v === 'object' ? leaves(v as Record<string, unknown>, `${prefix}${k}.`) : [{ path: prefix + k, value: v }],
  );
}

/** Sample arguments for a dictionary function: numbers where it counts, words otherwise. */
function call(fn: (...a: unknown[]) => unknown): string {
  const args = Array.from({ length: fn.length }, (_, i) => (i === 0 ? 3 : i === 1 ? '1,234' : 'x'));
  try {
    return String(fn(...args));
  } catch {
    return String(fn(...Array.from({ length: fn.length }, () => 'x')));
  }
}

const CYRILLIC = /[А-Яа-яЁё]/;
/** words the same in both languages: names, keys, units */
const SAME_OK = new Set(['Del', '3D', 'Guidance', 'Ctrl+S', 'Shift+click', 'Colab', 'GitHub']);

describe('the dictionaries', () => {
  const en = leaves(EN as unknown as Record<string, unknown>);
  const ru = leaves(RU as unknown as Record<string, unknown>);
  const ruBy = new Map(ru.map((l) => [l.path, l.value]));

  it('have the same keys, and a word that takes a number is a function in both, with the same arguments', () => {
    expect(ru.map((l) => l.path).sort()).toEqual(en.map((l) => l.path).sort());
    for (const { path, value } of en) {
      const r = ruBy.get(path);
      expect(typeof r, path).toBe(typeof value);
      if (typeof value === 'function') expect((r as (...a: unknown[]) => unknown).length, path).toBe(value.length);
    }
    expect(en.length).toBeGreaterThan(400);
  });

  it('leave nothing untranslated: every Russian text is Russian, and none is the English one', () => {
    for (const { path, value } of ru) {
      const text = typeof value === 'function' ? call(value as (...a: unknown[]) => unknown) : String(value);
      expect(text.trim(), path).not.toBe('');
      expect(text, path).not.toMatch(/undefined|\[object/);
      const en1 = en.find((l) => l.path === path)!.value;
      const enText = typeof en1 === 'function' ? call(en1 as (...a: unknown[]) => unknown) : String(en1);
      const wordy = /[A-Za-zА-Яа-яЁё]{3,}/.test(text);
      if (wordy && !SAME_OK.has(text) && !/^[A-Z]{2,}$/.test(text)) {
        expect(CYRILLIC.test(text), `${path}: ${text}`).toBe(true);
        expect(text, path).not.toBe(enText);
      }
    }
  });

  it('agree with numbers in Russian: 1 слой, 2 слоя, 5 слоёв, 11 слоёв, 21 слой, 112 слоёв', () => {
    const f: [string, string, string] = ['слой', 'слоя', 'слоёв'];
    expect([1, 2, 4, 5, 11, 12, 14, 21, 22, 25, 101, 111, 112].map((n) => `${n} ${ruForm(n, f)}`)).toEqual([
      '1 слой', '2 слоя', '4 слоя', '5 слоёв', '11 слоёв', '12 слоёв', '14 слоёв', '21 слой', '22 слоя', '25 слоёв',
      '101 слой', '111 слоёв', '112 слоёв',
    ]);
    expect([enForm(1, 'layer', 'layers'), enForm(2, 'layer', 'layers')]).toEqual(['layer', 'layers']);
    expect(RU.insp.nLayers(3)).toBe('3 слоя');
    expect(RU.prob.problems(5)).toBe('5 проблем');
    expect(EN.prob.problems(1)).toBe('1 problem');
  });
});

describe('the language', () => {
  it('starts as chosen before, else as the browser speaks (Russian -> ru, anything else -> en)', () => {
    expect(resolveLang('ru', ['en-US'])).toBe('ru');
    expect(resolveLang('en', ['ru-RU'])).toBe('en');
    expect(resolveLang(null, ['ru-RU', 'en'])).toBe('ru');
    expect(resolveLang('de', ['de-DE', 'en-US'])).toBe('en'); // not a language we have: the browser decides
    expect(resolveLang(undefined, [])).toBe('en');
  });

  it('is remembered per browser, and a blocked storage is no error', () => {
    const data: Record<string, string> = {};
    const store = { getItem: (k: string) => data[k] ?? null, setItem: (k: string, v: string) => void (data[k] = v) };
    saveLang(store, 'ru');
    expect(data['mlc.lang']).toBe('ru');
    expect(loadLang(store, ['en'])).toBe('ru');
    const broken = {
      getItem: () => {
        throw new Error('blocked');
      },
      setItem: () => {
        throw new Error('blocked');
      },
    };
    expect(loadLang(broken, ['ru'])).toBe('ru');
    expect(() => saveLang(broken, 'en')).not.toThrow();
  });

  it('switches the words code outside the page reads', () => {
    setLang('ru');
    expect(tr().edit.loop).toBe(RU.edit.loop);
    expect(dictOf('en').edit.loop).toBe(EN.edit.loop);
    setLang('en');
    expect(tr().edit.loop).toBe(EN.edit.loop);
  });

  it('reads a glossary word written [[the words shown|its key]] — a Russian text shows its own words', () => {
    expect(textParts('Сеть ждёт [[форму|shape]] входа')).toEqual([
      { text: 'Сеть ждёт ', term: null },
      { text: 'форму', term: 'shape' },
      { text: ' входа', term: null },
    ]);
    expect(textParts('the [[shape]] of one example')[1]).toEqual({ text: 'shape', term: 'shape' });
  });
});

describe("the page's template", () => {
  // the page and, since Stage 27, the data table it opens (Stage 30: and the candles' panel; Stage 33: the growing network;
  // Stage 35: Hybrids; Stage 37: the manual tab)
  const html = (read('app/editor/editor.page.html') + read('app/editor/data-sheet.html') + read('app/editor/candle-panel.html') +
    read('app/editor/formula-editor.html') + read('app/editor/growing-panel.html') + read('app/editor/hybrids-panel.html') +
    read('app/editor/manual-view.html'))
    .replace(/<symbol[\s\S]*?<\/symbol>/g, '')
    .replace(/<!--[\s\S]*?-->/g, '');

  /** The template with Angular's own syntax taken out: attribute values, {{ … }}, @if (…) / @for (…) / @let …; */
  function textOnly(src: string): string {
    let out = src.replace(/="[^"]*"/g, '=""').replace(/\{\{[\s\S]*?\}\}/g, ' ');
    let res = '';
    for (let i = 0; i < out.length; i++) {
      const m = /^@(else if|if|for|switch|case|defer)\s*\(/.exec(out.slice(i, i + 12));
      if (m) {
        let depth = 0;
        let j = i + m[0].length - 1;
        for (; j < out.length; j++) {
          if (out[j] === '(') depth++;
          else if (out[j] === ')' && --depth === 0) break;
        }
        i = j;
        res += ' ';
        continue;
      }
      if (out.startsWith('@let', i)) {
        i = out.indexOf(';', i);
        res += ' ';
        continue;
      }
      res += out[i];
    }
    out = res.replace(/@(else|empty|default|loading|placeholder|error)\b/g, ' ').replace(/[{}]/g, ' ');
    return out;
  }
  /** the words a template may hold as they are: names, keys, units */
  const ALLOWED = new Set(['ML Constructor', 'HF', 'CPU', 'GPU (CUDA)', 'model.py', '?', '!', 'CSV', 'JSON']);

  it('holds no words of its own: every visible text comes from the dictionaries', () => {
    const found: string[] = [];
    for (const m of textOnly(html).matchAll(/>([^<>]*)</g)) {
      const text = m[1].replace(/&[a-z]+;/g, ' ').replace(/\s+/g, ' ').trim();
      if (!/[A-Za-z]{2,}/.test(text)) continue;
      if (ALLOWED.has(text) || /^(Ctrl\+[A-Z]|[A-Z])$/.test(text)) continue;
      found.push(text);
    }
    expect(found).toEqual([]);
  });

  it('has no static titles, placeholders or labels in English', () => {
    const attrs = [...html.matchAll(/\s(title|placeholder|aria-label|alt)="([^"]*)"/g)]
      .map((m) => m[2])
      .filter((v) => /[A-Za-z]{2,}/.test(v) && !v.includes('{{') && !/^Ctrl\+[A-Z]$/.test(v));
    expect(attrs).toEqual([]);
  });

  it('formats numbers and dates in the page language', () => {
    expect(html).not.toMatch(/\| number(?! *: *[^|}]*loc\(\))/);
    expect(html).not.toMatch(/\| date: '[^']*'(?! : undefined : loc\(\))/);
  });
});

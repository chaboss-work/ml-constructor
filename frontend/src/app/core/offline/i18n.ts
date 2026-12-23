/**
 * Stage 36.2 — the backend's words, in the editor (mlconstructor/i18n.py and shapes.py's words).
 *
 * The backend writes every text in English and passes it through tr(); in Russian the template is looked up
 * in the backend's own table (baked into offline/baked/locale.ru.json) and filled in afterwards. The editor's
 * own checks do the same with the same table, so a problem reads the same with or without a server.
 */
import { formatTemplate, type PyVal } from './py';

export type Lang = 'en' | 'ru';

let LANG: Lang = 'en';
let TABLE: Readonly<Record<string, string>> = {};

/** Speak `lang` from now on, with its table (the backend's English -> Russian texts; empty for English). */
export function setLanguage(lang: Lang, table: Readonly<Record<string, string>> | null): void {
  LANG = lang === 'ru' ? 'ru' : 'en';
  TABLE = LANG === 'en' ? {} : (table ?? {});
}

export function currentLang(): Lang {
  return LANG;
}

/** Run `fn` speaking `lang` (with its table), then speak as before. */
export function inLanguage<T>(lang: Lang, table: Readonly<Record<string, string>> | null, fn: () => T): T {
  const [lang0, table0] = [LANG, TABLE];
  setLanguage(lang, table);
  try {
    return fn();
  } finally {
    LANG = lang0;
    TABLE = table0;
  }
}

/** `text` in the current language, its {placeholders} filled from `values` (none given: left as it is). */
export function tr(text: string, values?: { readonly [k: string]: PyVal }): string {
  if (LANG !== 'en') text = TABLE[text] ?? text;
  return values && Object.keys(values).length ? formatTemplate(text, values, LANG === 'ru') : text;
}

/** Marks a text translated where it is shown (as N_ does in the backend). */
export const N_ = (text: string): string => text;

export function trOpt(text: string | null | undefined): string | null | undefined {
  return text ? tr(text) : text;
}

/** Nouns that follow a number: English one / many, Russian one / few / many (as the backend's NOUNS). */
export const NOUNS: Readonly<Record<string, readonly [string, string, string, string, string]>> = {
  node: ['node', 'nodes', 'нода', 'ноды', 'нод'],
  'more node': ['more node', 'more nodes', 'нода', 'ноды', 'нод'],
  row: ['row', 'rows', 'строка', 'строки', 'строк'],
  class: ['class', 'classes', 'класс', 'класса', 'классов'],
  number: ['number', 'numbers', 'число', 'числа', 'чисел'],
  channel: ['channel', 'channels', 'канал', 'канала', 'каналов'],
  step: ['step', 'steps', 'шаг', 'шага', 'шагов'],
  expert: ['expert', 'experts', 'эксперт', 'эксперта', 'экспертов'],
  connection: ['connection', 'connections', 'связь', 'связи', 'связей'],
  input: ['input', 'inputs', 'вход', 'входа', 'входов'],
  layer: ['layer', 'layers', 'слой', 'слоя', 'слоёв'],
  patch: ['patch', 'patches', 'патч', 'патча', 'патчей'],
  'query head': ['query head', 'query heads', 'голова запросов', 'головы запросов', 'голов запросов'],
  window: ['window', 'windows', 'окно', 'окна', 'окон'],
  candle: ['candle', 'candles', 'свеча', 'свечи', 'свечей'],
  gap: ['gap', 'gaps', 'пропуск', 'пропуска', 'пропусков'],
  feature: ['feature', 'features', 'признак', 'признака', 'признаков'],
};

export function noun(n: number, word: string): string {
  const [enOne, enMany, ruOne, ruFew, ruMany] = NOUNS[word];
  if (LANG === 'ru') {
    const n10 = Math.abs(n) % 10;
    const n100 = Math.abs(n) % 100;
    if (n10 === 1 && n100 !== 11) return ruOne;
    if (n10 >= 2 && n10 <= 4 && !(n100 >= 12 && n100 <= 14)) return ruFew;
    return ruMany;
  }
  return n === 1 ? enOne : enMany;
}

/** "3 nodes" / "3 ноды" (grouped: 1,234 with the thousands marked — 1 234 in Russian). */
export function plural(n: number, word: string, grouped = false): string {
  return `${grouped ? formatTemplate('{n:,}', { n }, LANG === 'ru') : formatTemplate('{n}', { n })} ${noun(n, word)}`;
}

/**
 * Stage 24 — which language the editor speaks, and nothing else: the request interceptor reads it
 * at start-up, so it must not pull the dictionaries into the first bundle (they load with the editor).
 */
export type Lang = 'en' | 'ru';

export const LANG_KEY = 'mlc.lang';
export const LANGS: readonly Lang[] = ['en', 'ru'];

let current: Lang = 'en';

export function currentLang(): Lang {
  return current;
}

/** Switch the words everything reads (the page also keeps its own signal). */
export function setLang(lang: Lang): void {
  current = lang;
}

export function parseLang(v: unknown): Lang | null {
  return v === 'en' || v === 'ru' ? v : null;
}

/** The language to start in: the one chosen before, else the browser's (Russian -> ru, anything else -> en). */
export function resolveLang(saved: unknown, browserLanguages: readonly string[] = []): Lang {
  const chosen = parseLang(saved);
  if (chosen) return chosen;
  return browserLanguages.some((l) => l.toLowerCase().startsWith('ru')) ? 'ru' : 'en';
}

type Store = { getItem(key: string): string | null; setItem(key: string, value: string): void } | null;

export function loadLang(store: Store, browserLanguages: readonly string[] = []): Lang {
  let saved: string | null = null;
  try {
    saved = store?.getItem(LANG_KEY) ?? null;
  } catch {
    saved = null;
  }
  return resolveLang(saved, browserLanguages);
}

export function saveLang(store: Store, lang: Lang): void {
  try {
    store?.setItem(LANG_KEY, lang);
  } catch {
    /* storage full or blocked: the choice just is not remembered */
  }
}

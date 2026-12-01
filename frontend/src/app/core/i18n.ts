/**
 * Stage 24 — the editor in English or Russian.
 *
 * Every word the editor shows lives in a dictionary: `i18n/en.ts` (the English one, which
 * also defines the shape — `Dict`) and `i18n/ru.ts` (typed `Dict`, so a missing or an extra
 * key fails the build). The page reads its words through `T()` (a signal of the current
 * dictionary); code outside Angular reads them with `tr()`. A word that needs a number
 * (1 слой, 2 слоя, 5 слоёв) is a function in both dictionaries.
 *
 * The backend speaks the same language: every request says it (`Accept-Language`), and the
 * backend answers in it (layer descriptions, errors, fixes, the library). Codes stay codes.
 * Which language is current lives in `i18n/lang.ts` (no dictionaries there: the request
 * interceptor needs it at start-up, the dictionaries load with the editor).
 */
import { EN, type Dict } from './i18n/en';
import { currentLang, type Lang } from './i18n/lang';
import { RU } from './i18n/ru';

export { LANGS, LANG_KEY, currentLang, loadLang, parseLang, resolveLang, saveLang, setLang } from './i18n/lang';
export type { Lang } from './i18n/lang';
export { enForm, ruForm } from './i18n/plural';
export type { Dict };

const DICTS: Record<Lang, Dict> = { en: EN, ru: RU };

export function dictOf(lang: Lang): Dict {
  return DICTS[lang];
}

/** The current dictionary (for code outside the page: graph edits, shortcuts, projects…). */
export function tr(): Dict {
  return DICTS[currentLang()];
}

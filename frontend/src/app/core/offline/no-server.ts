/**
 * Stage 36.2 — what the static site says when something needs the ML Constructor server (training, data, runs):
 * the request's language, the same words wherever it is said.
 */
import type { Lang } from '../i18n/lang';

const TEXT: Record<Lang, string> = {
  en: 'This needs the ML Constructor server: on this site networks are trained in Google Colab (the Colab button), or install ML Constructor from GitHub and run it on your computer.',
  ru: 'Для этого нужен сервер ML Constructor: на этом сайте сети обучаются в Google Colab (кнопка «Colab»), или установите ML Constructor с GitHub и запустите на своём компьютере.',
};

export const noServerText = (lang: Lang): string => TEXT[lang] ?? TEXT.en;

/** Where the full version (with its server: training on your own computer) is. */
export const GITHUB_URL = 'https://github.com/chaboss-work/ml-constructor';

/** The error a request that needs the server is refused with, as the ApiService's callers read errors. */
export const noServerError = (lang: Lang) => ({ status: 503, detail: noServerText(lang), error: undefined, offline: true });

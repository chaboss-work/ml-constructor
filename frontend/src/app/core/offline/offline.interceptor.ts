import { HttpErrorResponse, HttpInterceptorFn, HttpResponse } from '@angular/common/http';
import { from, map } from 'rxjs';

import { currentLang } from '../i18n/lang';
import { STATIC_SITE } from './mode';

/** Where the static site's requests go: nowhere — the engine answers them in the browser. */
export const OFFLINE_BASE = '/__mlc_offline_api';

/**
 * Stage 36.2 — on the static site, every request the editor sends its backend is answered in the browser by the
 * editor's own checks (core/offline/engine.ts, loaded the first time it is needed), as the backend answers it:
 * the same JSON, the same 422s. Requests that need the server (training, data, runs) answer 503.
 */
export const offlineInterceptor: HttpInterceptorFn = (req, next) => {
  if (!STATIC_SITE || !req.url.startsWith(OFFLINE_BASE)) return next(req);
  const path = req.urlWithParams.slice(OFFLINE_BASE.length);
  const lang = currentLang();
  return from(import('./engine').then((engine) => engine.answer(req.method, path, req.body, lang))).pipe(
    map((answer) => {
      if (answer.status < 400) return new HttpResponse({ status: answer.status, statusText: 'OK', body: answer.body, url: req.url });
      throw new HttpErrorResponse({ status: answer.status, statusText: answer.status === 422 ? 'Unprocessable Entity' : 'Error', error: answer.body, url: req.url });
    }),
  );
};

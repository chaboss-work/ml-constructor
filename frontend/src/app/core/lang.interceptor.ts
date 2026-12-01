import { HttpInterceptorFn } from '@angular/common/http';

import { currentLang } from './i18n/lang';

/** Stage 24: every request tells the backend the editor's language, so it answers in it. */
export const langInterceptor: HttpInterceptorFn = (req, next) =>
  next(req.clone({ setHeaders: { 'Accept-Language': currentLang() } }));

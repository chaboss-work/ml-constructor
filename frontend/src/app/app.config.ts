import { ApplicationConfig, provideBrowserGlobalErrorListeners } from '@angular/core';
import { provideRouter } from '@angular/router';
import { provideHttpClient, withInterceptors } from '@angular/common/http';
import { langInterceptor } from './core/lang.interceptor';
import { offlineInterceptor } from './core/offline/offline.interceptor';
import { routes } from './app.routes';
import { provideIonicAngular } from '@ionic/angular';

export const appConfig: ApplicationConfig = {
  providers: [
    provideBrowserGlobalErrorListeners(),
    provideRouter(routes),
    provideIonicAngular({}),
    // Stage 24: the backend answers in the editor's language; Stage 36.2: on the static site the editor answers itself
    provideHttpClient(withInterceptors([langInterceptor, offlineInterceptor])),
  ],
};

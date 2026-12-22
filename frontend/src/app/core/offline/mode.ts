/**
 * Stage 36.2 — whether this build of the editor is the static site: no ML Constructor server behind it, the
 * editor's own checks (core/offline) answer its requests in the browser and networks train in Google Colab.
 * The usual build talks to the backend; angular.json's "static" configuration puts mode.static.ts here instead.
 */
export const STATIC_SITE: boolean = false;

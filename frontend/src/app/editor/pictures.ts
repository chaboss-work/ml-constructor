import { Directive, ElementRef, effect, inject, input } from '@angular/core';

import type { GalleryImage } from '../core/graph.models';

/** A picture the backend sends (its pixels as base64 bytes, channels last) as a data URL:
 * painted once on a canvas, then taken from `cache` (Stage 20; shared with the data table, Stage 27). */
export function pictureUrl(g: GalleryImage, cache: Map<string, string>): string {
  const hit = cache.get(g.data);
  if (hit) return hit;
  const bytes = Uint8Array.from(atob(g.data), (ch) => ch.charCodeAt(0));
  const canvas = document.createElement('canvas');
  canvas.width = g.w;
  canvas.height = g.h;
  const ctx = canvas.getContext('2d');
  if (!ctx) return '';
  const img = ctx.createImageData(g.w, g.h);
  for (let i = 0; i < g.w * g.h; i++) {
    const r = bytes[i * g.c];
    img.data[i * 4] = r;
    img.data[i * 4 + 1] = g.c === 3 ? bytes[i * 3 + 1] : r;
    img.data[i * 4 + 2] = g.c === 3 ? bytes[i * 3 + 2] : r;
    img.data[i * 4 + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
  const url = canvas.toDataURL('image/png');
  if (cache.size > 600) cache.clear();
  cache.set(g.data, url);
  return url;
}

/** decoded pixels, by the picture's data (a table scrolled back and forth paints them again) */
const PIXELS = new Map<string, ImageData>();

/** Paint a picture the backend sends (its pixels as base64 bytes, channels last) on a canvas:
 * straight into its pixels, with no PNG made on the way (Stage 27: a table of pictures scrolls). */
export function paintPicture(canvas: HTMLCanvasElement, g: GalleryImage | null | undefined): void {
  if (!g) {
    canvas.width = 0;
    canvas.height = 0;
    return;
  }
  if (canvas.width !== g.w) canvas.width = g.w;
  if (canvas.height !== g.h) canvas.height = g.h;
  const ctx = canvas.getContext('2d');
  if (!ctx) return;
  let img = PIXELS.get(g.data);
  if (!img) {
    const bytes = Uint8Array.from(atob(g.data), (ch) => ch.charCodeAt(0));
    img = ctx.createImageData(g.w, g.h);
    for (let i = 0; i < g.w * g.h; i++) {
      const r = bytes[i * g.c];
      img.data[i * 4] = r;
      img.data[i * 4 + 1] = g.c === 3 ? bytes[i * 3 + 1] : r;
      img.data[i * 4 + 2] = g.c === 3 ? bytes[i * 3 + 2] : r;
      img.data[i * 4 + 3] = 255;
    }
    if (PIXELS.size > 3000) PIXELS.clear();
    PIXELS.set(g.data, img);
  }
  ctx.putImageData(img, 0, 0);
}

/** `<canvas [mlcPicture]="picture">` — the canvas shows the picture, and the next one when it changes. */
@Directive({ selector: 'canvas[mlcPicture]', standalone: true })
export class PictureCanvas {
  readonly mlcPicture = input<GalleryImage | null | undefined>(null);
  private readonly el = inject<ElementRef<HTMLCanvasElement>>(ElementRef);

  constructor() {
    effect(() => paintPicture(this.el.nativeElement, this.mlcPicture()));
  }
}

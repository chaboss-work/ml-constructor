/**
 * Stage 37 — which tab is shown (the editor or the manual) and where the manual is open.
 *
 * Every "?" next to a field asks for a topic ("layer/Linear#out_features"); the editor switches to the manual
 * tab and the manual scrolls there. A page opened as …?doc=<topic> (a "?" opened in a new browser tab) starts
 * on the manual.
 */
import { Injectable, signal } from '@angular/core';

import { currentLang, type Lang } from '../i18n/lang';

export type AppTab = 'editor' | 'manual';

export interface ManualTarget {
  topic: string;
  anchor: string | null;
  /** grows with every request, so asking twice for the same place scrolls there again */
  seq: number;
}

/** "layer/Linear#out_features" → its topic and anchor. */
export function splitTarget(target: string): { topic: string; anchor: string | null } {
  const k = target.indexOf('#');
  return k < 0 ? { topic: target, anchor: null } : { topic: target.slice(0, k), anchor: target.slice(k + 1) || null };
}

/** A part of an address as it was written (%D0%BF… back to letters); as it is when it cannot be read. */
function readable(part: string): string {
  try {
    return decodeURIComponent(part);
  } catch {
    return part;
  }
}

/** The address of a topic, for a link that opens it in a new browser tab. */
export function manualHref(target: string): string {
  return `?doc=${encodeURIComponent(target)}`;
}

@Injectable({ providedIn: 'root' })
export class ManualNav {
  readonly tab = signal<AppTab>('editor');
  /** the editor's language (the page keeps it in step), so a "?" and the manual follow a switch at once */
  readonly lang = signal<Lang>(currentLang());
  readonly target = signal<ManualTarget | null>(null);
  private seq = 0;

  constructor() {
    const q = typeof location === 'undefined' ? null : new URLSearchParams(location.search).get('doc');
    // a link written by hand keeps its anchor out of the query: …?doc=layer/Linear#out_features
    const asked = q && !q.includes('#') && location.hash.length > 1 ? q + readable(location.hash) : q;
    if (asked) this.open(asked);
  }

  /** Show the manual at a topic (and an anchor in it); no topic: where it was, or its first page. */
  open(target?: string | null): void {
    if (target) this.target.set({ ...splitTarget(target), seq: ++this.seq });
    this.tab.set('manual');
  }

  /** Back to the editor; the manual keeps its place. */
  close(): void {
    this.tab.set('editor');
  }
}

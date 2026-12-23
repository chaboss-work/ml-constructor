/**
 * Stage 37 — the "?" next to a field: opens the manual at the topic about that very thing. A plain click opens
 * it in the manual tab here; Ctrl/⌘-click or the middle button opens it in a new browser tab (…?doc=<topic>).
 */
import { Component, computed, inject, input } from '@angular/core';

import { dictOf } from '../core/i18n';
import { ManualNav, manualHref } from '../core/manual/manual-nav';

@Component({
  selector: 'mlc-help',
  standalone: true,
  template: `<a
    class="help-q"
    [href]="href()"
    [attr.data-topic]="topic()"
    [title]="title()"
    [attr.aria-label]="title()"
    (click)="go($event)"
    ><svg class="ico" aria-hidden="true"><use href="#i-help"></use></svg
  ></a>`,
  styles: [
    `
      :host {
        display: inline-flex;
        flex: 0 0 auto;
        margin-right: auto;
        vertical-align: middle;
      }
      :host(.tight) {
        margin-right: 0;
      }
      .help-q {
        position: relative;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 16px;
        height: 16px;
        margin-left: 4px;
        border-radius: 50%;
        color: var(--text-3);
        opacity: 0.7;
        text-decoration: none;
        transition:
          color var(--dur-1) var(--ease),
          opacity var(--dur-1) var(--ease),
          background-color var(--dur-1) var(--ease);
      }
      /* the target is 24×24 around the 16px circle: a click a few pixels off still opens the manual */
      .help-q::before {
        content: '';
        position: absolute;
        inset: -4px;
      }
      .help-q:hover,
      .help-q:focus-visible {
        color: var(--accent);
        opacity: 1;
        background: var(--surface-3);
        outline: none;
      }
      .help-q:focus-visible {
        box-shadow: 0 0 0 2px var(--accent-glow);
      }
      .ico {
        width: 14px;
        height: 14px;
        fill: none;
        stroke: currentColor;
        stroke-width: 1.8;
        stroke-linecap: round;
        stroke-linejoin: round;
      }
    `,
  ],
})
export class HelpLink {
  private nav = inject(ManualNav);
  /** "layer/Linear#out_features": a topic of the manual and, after #, a place in it */
  readonly topic = input.required<string>();
  /** what the field is called (for the tooltip and screen readers) */
  readonly label = input<string | null | undefined>(null);

  readonly href = computed(() => manualHref(this.topic()));
  readonly title = computed(() => dictOf(this.nav.lang()).manual.helpTitle(this.label() ?? ''));

  go(e: MouseEvent): void {
    e.stopPropagation(); // a "?" inside a switch's label does not flip the switch
    if (e.ctrlKey || e.metaKey || e.shiftKey || e.button !== 0) return; // the browser opens a new tab
    e.preventDefault();
    this.nav.open(this.topic());
  }
}

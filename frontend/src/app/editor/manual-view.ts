/**
 * Stage 37 — the manual tab: every component of the editor, each answering the same questions (what it is, why,
 * how to use it, its limits, how it works, a simple and an advanced example). The table of contents and a search
 * on the left, the topic on the right; a "?" next to a field opens its topic at that field. An example's network
 * opens in the editor with one click.
 */
import { NgTemplateOutlet } from '@angular/common';
import {
  Component,
  DestroyRef,
  ElementRef,
  Injector,
  afterNextRender,
  computed,
  effect,
  inject,
  output,
  signal,
  untracked,
  viewChild,
} from '@angular/core';

import { dictOf } from '../core/i18n';
import { ManualNav, manualHref, splitTarget } from '../core/manual/manual-nav';
import { GROUP_ORDER, type Block, type ExampleGraph, type Inline, type Manual, type Part, type Topic } from '../core/manual/manual-parse';
import { loadManual, partsInOrder, searchManual } from '../core/manual/manual-store';

export interface ManualExample {
  graph: ExampleGraph;
  /** the topic's title and the example's heading, for the project's name */
  title: string;
}

interface Place {
  topic: string;
  anchor: string | null;
}

@Component({
  selector: 'mlc-manual',
  standalone: true,
  imports: [NgTemplateOutlet],
  templateUrl: './manual-view.html',
  styleUrls: ['./manual-view.scss'],
})
export class ManualView {
  private nav = inject(ManualNav);
  private injector = inject(Injector);
  /** the text may arrive after the tab is gone: then nothing is done with it */
  private destroyed = false;
  private main = viewChild<ElementRef<HTMLElement>>('main');

  /** an example's network, to open in the editor */
  readonly openExample = output<ManualExample>();

  readonly T = computed(() => dictOf(this.nav.lang()));
  readonly manual = signal<Manual | null>(null);
  readonly error = signal<string | null>(null);
  readonly place = signal<Place | null>(null);
  readonly query = signal('');
  /** places visited before, for "back" */
  private trail: Place[] = [];
  readonly canGoBack = signal(false);
  /** the heading to flash after a jump */
  readonly flash = signal<string | null>(null);

  readonly byId = computed(() => new Map((this.manual()?.topics ?? []).map((t) => [t.id, t])));
  readonly topic = computed<Topic | null>(() => {
    const m = this.manual();
    if (!m) return null;
    const p = this.place();
    return (p && this.byId().get(p.topic)) || this.byId().get('start/intro') || m.topics[0] || null;
  });
  readonly groups = computed(() => {
    const m = this.manual();
    if (!m) return [];
    const out: { key: string; title: string; topics: Topic[] }[] = [];
    for (const t of m.topics) {
      let g = out[out.length - 1];
      if (!g || g.key !== t.group) out.push((g = { key: t.group, title: this.groupTitle(t.group), topics: [] }));
      g.topics.push(t);
    }
    return out;
  });
  readonly hits = computed(() => {
    const m = this.manual();
    const q = this.query().trim();
    return m && q ? searchManual(m, q) : null;
  });
  readonly neighbours = computed(() => {
    const m = this.manual();
    const t = this.topic();
    if (!m || !t) return { prev: null, next: null };
    const k = m.topics.indexOf(t);
    return { prev: m.topics[k - 1] ?? null, next: m.topics[k + 1] ?? null };
  });
  /** the group of the topic shown, open in the table of contents */
  readonly openGroups = signal<Set<string>>(new Set());

  constructor() {
    inject(DestroyRef).onDestroy(() => (this.destroyed = true));
    // the language: load its text (the place is kept — the ids are the same in both; words searched for in the other are not)
    effect(() => {
      const lang = this.nav.lang();
      this.error.set(null);
      untracked(() => this.query.set(''));
      loadManual(lang).then(
        (m) => {
          if (this.destroyed || this.nav.lang() !== lang) return;
          this.manual.set(m);
          this.scrollSoon();
        },
        () => {
          if (!this.destroyed) this.error.set(dictOf(lang).manual.loadFailed);
        },
      );
    });
    // a "?" or a link from outside: go there
    effect(() => {
      const t = this.nav.target();
      if (!t) return;
      untracked(() => this.go({ topic: t.topic, anchor: t.anchor }, false));
    });
    // the table of contents opens the group of the topic shown
    effect(() => {
      const t = this.topic();
      if (!t) return;
      untracked(() => {
        if (!this.openGroups().has(t.group)) this.openGroups.set(new Set([...this.openGroups(), t.group]));
      });
    });
  }

  // ------------------------------------------------------------------ navigation
  go(p: Place, remember = true): void {
    const cur = this.place();
    if (remember && cur && (cur.topic !== p.topic || cur.anchor !== p.anchor)) {
      this.trail.push(cur);
      if (this.trail.length > 50) this.trail.shift();
    }
    this.canGoBack.set(this.trail.length > 0);
    this.place.set(p);
    this.scrollSoon();
  }

  back(): void {
    const p = this.trail.pop();
    this.canGoBack.set(this.trail.length > 0);
    if (p) {
      this.place.set(p);
      this.scrollSoon();
    }
  }

  openTopic(t: Topic, anchor: string | null = null): void {
    this.go({ topic: t.id, anchor });
  }

  /** A link in the text: another topic (or a place in it) here, a web page in a new tab. */
  follow(e: MouseEvent, link: string): void {
    if (this.isExternal(link)) return;
    if (e.ctrlKey || e.metaKey || e.shiftKey || e.button !== 0) return;
    e.preventDefault();
    const t = this.topic();
    const target = link.startsWith('#') && t ? `${t.id}${link}` : link;
    this.go(splitTarget(target));
  }

  isExternal(link: string): boolean {
    return /^https?:\/\//.test(link);
  }

  linkHref(link: string): string {
    if (this.isExternal(link)) return link;
    const t = this.topic();
    return manualHref(link.startsWith('#') && t ? `${t.id}${link}` : link);
  }

  toggleGroup(key: string): void {
    const s = new Set(this.openGroups());
    if (s.has(key)) s.delete(key);
    else s.add(key);
    this.openGroups.set(s);
  }

  partJump(key: string): void {
    this.scrollTo(`m-part-${key}`);
  }

  private scrollSoon(): void {
    if (this.destroyed) return;
    afterNextRender(
      () => {
        const p = this.place();
        const el = this.main()?.nativeElement;
        if (!el) return;
        if (p?.anchor) {
          this.scrollTo(`m-${p.anchor}`);
          this.flash.set(p.anchor);
          setTimeout(() => {
            if (this.flash() === p.anchor) this.flash.set(null);
          }, 1800);
        } else el.scrollTop = 0;
      },
      { injector: this.injector },
    );
  }

  private scrollTo(id: string): void {
    const el = this.main()?.nativeElement;
    const target = el?.ownerDocument.getElementById(id);
    if (el && target && el.contains(target)) el.scrollTop = Math.max(0, target.offsetTop - 12);
  }

  // ------------------------------------------------------------------ words
  groupTitle(group: string): string {
    const T = this.T();
    const g = T.manual.groups as Record<string, string>;
    if (group.startsWith('layer/')) {
      const fam = (T.fam as Record<string, string>)[group.slice(6)] ?? group.slice(6);
      return `${g['layers']} · ${fam}`;
    }
    return g[group] ?? group;
  }

  parts(t: Topic): Part[] {
    return partsInOrder(t);
  }

  /** the short names of the parts, for the row of jumps under the title */
  partShort(p: Part): string {
    const s = this.T().manual.partShort as Record<string, string>;
    return s[p.key] ?? p.title;
  }

  /** a heading's anchor in this topic: only fields and examples have one */
  isFieldHeading(b: Block): boolean {
    return b.t === 'h' && !!b.id && !b.id.startsWith('example-');
  }

  fieldAnchors(t: Topic): { id: string; text: string }[] {
    const how = t.parts.find((p) => p.key === 'how');
    if (!how) return [];
    return how.blocks
      .filter((b): b is Extract<Block, { t: 'h' }> => b.t === 'h' && b.level === 3 && !!b.id)
      .map((b) => ({ id: b.id!, text: this.plain(b.c) }));
  }

  plain(c: Inline[]): string {
    return c.map((x) => (typeof x === 'string' ? x : 'code' in x ? x.code : this.plain('b' in x ? x.b : 'i' in x ? x.i : x.c))).join('');
  }

  // inline markup, for the template (it cannot narrow a union)
  kind(x: Inline): 's' | 'code' | 'b' | 'i' | 'link' {
    if (typeof x === 'string') return 's';
    if ('code' in x) return 'code';
    if ('b' in x) return 'b';
    if ('i' in x) return 'i';
    return 'link';
  }
  str(x: Inline): string {
    return x as string;
  }
  code(x: Inline): string {
    return (x as { code: string }).code;
  }
  kids(x: Inline): Inline[] {
    const o = x as { b?: Inline[]; i?: Inline[]; c?: Inline[] };
    return o.b ?? o.i ?? o.c ?? [];
  }
  link(x: Inline): string {
    return (x as { link: string }).link;
  }
  blk<K extends Block['t']>(b: Block, _t: K): Extract<Block, { t: K }> {
    return b as Extract<Block, { t: K }>;
  }
  /** a list's items (a bulleted and a numbered list share one shape) */
  items(b: Block): Inline[][] {
    return (b as Extract<Block, { t: 'ul' | 'ol' }>).items;
  }

  // ------------------------------------------------------------------ an example's network
  /** the nodes in the order data flows through them */
  nodesInOrder(g: ExampleGraph): ExampleGraph['nodes'] {
    const indeg = new Map(g.nodes.map((n) => [n.id, 0]));
    for (const [, b] of g.edges) indeg.set(b, (indeg.get(b) ?? 0) + 1);
    const queue = g.nodes.filter((n) => !indeg.get(n.id));
    const out: ExampleGraph['nodes'] = [];
    const byId = new Map(g.nodes.map((n) => [n.id, n]));
    while (queue.length) {
      const n = queue.shift()!;
      out.push(n);
      for (const [a, b] of g.edges) {
        if (a !== n.id) continue;
        indeg.set(b, (indeg.get(b) ?? 0) - 1);
        if (indeg.get(b) === 0 && byId.get(b)) queue.push(byId.get(b)!);
      }
    }
    for (const n of g.nodes) if (!out.includes(n)) out.push(n);
    return out;
  }

  /** a plain chain: every layer feeds the next one */
  isChain(g: ExampleGraph): boolean {
    const order = this.nodesInOrder(g);
    if (g.edges.length !== order.length - 1) return false;
    return order.every((n, k) => k === 0 || g.edges.some(([a, b]) => a === order[k - 1].id && b === n.id));
  }

  paramsText(n: ExampleGraph['nodes'][number]): string {
    return Object.entries(n.params ?? {})
      .map(([k, v]) => `${k} ${Array.isArray(v) ? v.join('×') : typeof v === 'object' ? JSON.stringify(v) : String(v)}`)
      .join(', ');
  }

  edgesText(g: ExampleGraph): string {
    return g.edges.map(([a, b]) => `${a} → ${b}`).join(', ');
  }

  num(n: number): string {
    return n.toLocaleString(this.nav.lang() === 'ru' ? 'ru-RU' : 'en-US');
  }

  shape(s: number[]): string {
    return s.join('×');
  }

  /** the project's name for an example: the topic's short name and the example's heading (the nearest ### above) */
  exampleTitle(t: Topic, part: Part, at: number): string {
    const name = t.title.split(' — ')[0];
    for (let k = at; k >= 0; k--) {
      const b = part.blocks[k];
      if (b.t === 'h' && b.level === 3) return `${name} — ${this.plain(b.c)}`;
    }
    return name;
  }

  open(g: ExampleGraph, title: string): void {
    this.openExample.emit({ graph: g, title });
  }

  readonly GROUP_ORDER = GROUP_ORDER;
}

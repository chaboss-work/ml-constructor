// Stage 35 — Hybrids: evolution tunes how the project's network trains (the learning rate, the batch size, the
// optimizer, the weight decay, the share of every Dropout) while the network stays as it is. A random search of the
// same size always runs beside it. The window: what is tuned and in what range, the budget, how the data is split
// (the test part is never read); the search live — the best so far of both searches, the generation on show as
// cards, where each setting of a copy came from, the journal; "Apply" (undone with Undo), "Replay", the journal
// as JSON and CSV, the network with a copy's settings as a .py file; the final check on the test rows (the project's
// settings, the evolution's best and the random search's best trained anew on new seeds), once, at the end. The
// settings and the journal (with the final check) are kept with the project.
import { Component, OnDestroy, OnInit, computed, effect, inject, input, output, signal, untracked } from '@angular/core';

import { ApiService } from '../core/api.service';
import type { GraphSpec, OptimizerInfo } from '../core/graph.models';
import { sameSettings } from '../core/growing';
import {
  DEFAULT_HYBRIDS,
  applyEvent,
  applyFinalEvent,
  bestOf,
  csvOf,
  curvePoints,
  curvesOf,
  eliteOf,
  finalRequestOf,
  knobView,
  knobsOn,
  lineageOf,
  patchOf,
  plannedOf,
  populationAt,
  powersIn,
  requestOf,
  specWith,
  stoppedJournal,
  withBudget,
  withKnob,
  type BudgetKey,
  type EvolveEvent,
  type FinalEvent,
  type FinalLive,
  type FinalName,
  type HybridCopy,
  type HybridFinal,
  type HybridJournal,
  type HybridKnob,
  type HybridPatch,
  type HybridPlan,
  type HybridSettings,
  type HybridState,
  type KnobValue,
} from '../core/hybrids';
import type { Dict } from '../core/i18n';
import { HelpLink } from './help-link';

/** the charts' drawing size (stretched to the window's width) */
const CW = 600;
const CH = 150;
const GH = 80;
/** a step of "Replay" (ms): 75 copies take about 20 s */
const PLAY_MS = 260;

function download(name: string, text: string, type: string): void {
  const url = URL.createObjectURL(new Blob([text], { type }));
  const a = document.createElement('a');
  a.href = url;
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 0);
}

/** A row of the final check's table: a contestant, its test score on every seed, the mean and the spread. */
export interface FinalRow {
  name: FinalName;
  label: string;
  /** the contestant with the very same settings (nothing trained): words for it */
  same: string | null;
  cells: { seed: number; text: string; training: boolean; note: string | null }[];
  mean: string;
  spread: string;
}

/** A card of the generation on show: a copy (or the one in training), its settings, its score. */
export interface HybridCard {
  id: number;
  copy: HybridCopy | null;
  op: HybridCopy['op'];
  parents: number[];
  values: { key: string; label: string; text: string; changed: boolean }[];
  score: string;
  /** the score's share of the chart's range, for the bar (0…1) */
  bar: number;
  elite: boolean;
  best: boolean;
  training: boolean;
  /** how far the copy in training got (0…1; null: not training) */
  progress: number | null;
  status: HybridCopy['status'] | null;
}

@Component({
  selector: 'mlc-hybrids-panel',
  standalone: true,
  imports: [HelpLink],
  templateUrl: './hybrids-panel.html',
  styleUrls: ['./hybrids-panel.scss'],
})
export class HybridsPanel implements OnInit, OnDestroy {
  readonly T = input.required<Dict>();
  readonly lang = input<string>('en');
  /** the graph as training sees it (null: no Input yet — nothing to search on) */
  readonly project = input<GraphSpec | null>(null);
  /** every optimizer with its name (GET /optimizers) */
  readonly optimizers = input<OptimizerInfo[]>([]);
  /** the window's settings the project keeps (null: none yet) */
  readonly savedSettings = input<HybridSettings | null>(null);
  /** the journal of the project's last search (null: none) */
  readonly savedJournal = input<HybridJournal | null>(null);
  readonly settingsChange = output<HybridSettings>();
  readonly journalChange = output<HybridJournal>();
  /** "Apply": a copy's settings (the evolution's best, or the copy picked), for the project to take (one undo step) */
  readonly apply = output<HybridPatch>();
  /** "Undo" right after "Apply" */
  readonly undoApply = output<void>();
  readonly closed = output<void>();

  private readonly api = inject(ApiService);
  readonly CW = CW;
  readonly CH = CH;
  readonly GH = GH;

  readonly settings = signal<HybridSettings>(structuredClone(DEFAULT_HYBRIDS));
  readonly beforeReset = signal<HybridSettings | null>(null);
  readonly plan = signal<HybridPlan | null>(null);
  readonly planError = signal<string | null>(null);
  readonly state = signal<HybridState>({ journal: null, live: null });
  readonly running = signal(false);
  readonly error = signal<string | null>(null);
  /** the journal on show is the one the project keeps */
  readonly fromProject = signal(false);
  /** the rows of the journal on show (the replay moves it; null: all of them, as they come) */
  readonly index = signal<number | null>(null);
  readonly playing = signal(false);
  /** the copy whose lineage is shown (null: the evolution's best) */
  readonly selected = signal<number | null>(null);
  /** the copy whose settings "Apply" put into the project (null: none, or taken back) */
  readonly applied = signal<number | null>(null);
  /** the final check is training its networks */
  readonly finalRunning = signal(false);
  /** its network in training */
  readonly finalLive = signal<FinalLive | null>(null);
  readonly finalError = signal<string | null>(null);
  readonly exportError = signal<string | null>(null);
  private timer: ReturnType<typeof setInterval> | null = null;
  private abort: AbortController | null = null;
  private finalAbort: AbortController | null = null;
  private destroyed = false;

  readonly H = computed(() => this.T().hybrids);
  readonly loc = computed(() => (this.lang() === 'ru' ? 'ru' : 'en-US'));
  readonly knobs = computed<HybridKnob[]>(() => this.plan()?.knobs ?? []);
  readonly planned = computed(() => plannedOf(this.settings()));
  readonly ticked = computed(() => knobsOn(this.settings(), this.knobs()).length);
  readonly atDefaults = computed(() => sameSettings(this.settings(), DEFAULT_HYBRIDS));
  /** a range the backend would refuse: no power of two to try, or the lower bound not below the upper one */
  readonly rangeProblems = computed(() => {
    const out: Record<string, string> = {};
    for (const k of this.knobs()) {
      const v = knobView(k, this.settings().knobs[k.key]);
      if (!v.on || k.kind === 'choice') continue;
      if (k.kind === 'pow2' ? !powersIn(v.lo, v.hi).length : v.lo >= v.hi) out[k.key] = k.kind === 'pow2' ? this.H().noPowers : this.H().badRange;
    }
    return out;
  });
  readonly searchable = computed(
    () => !!this.project() && !!this.plan() && !this.planError() && this.ticked() > 0 && !this.running() && !this.finalRunning()
      && !Object.keys(this.rangeProblems()).length,
  );

  readonly journal = computed(() => this.state().journal);
  readonly live = computed(() => (this.index() == null ? this.state().live : null));
  /** the rows on show: all of them (live), or as far as the replay got */
  readonly rows = computed<HybridCopy[]>(() => {
    const j = this.journal();
    if (!j) return [];
    const i = this.index();
    return i == null ? j.copies : j.copies.slice(0, i);
  });
  readonly shown = computed(() => this.rows().length);
  readonly total = computed(() => this.journal()?.copies.length ?? 0);
  readonly best = computed(() => bestOf(this.rows(), 'evolution'));
  readonly randomBest = computed(() => bestOf(this.rows(), 'random'));
  readonly projectCopy = computed(() => this.rows().find((c) => c.op === 'project') ?? null);
  /** the evolution's best of the whole journal */
  readonly winner = computed(() => {
    const j = this.journal();
    return j ? bestOf(j.copies, 'evolution') : null;
  });
  readonly view = computed(() => {
    const j = this.journal();
    if (!j) return { generation: 0, ids: [] as number[], random: [] as number[] };
    const v = populationAt(j, this.shown());
    const l = this.live();
    if (l && l.generation > v.generation) {
      // the first copy of a new generation is training: the best of the one before went on already
      const prev = j.generations.find((g) => g.generation === l.generation - 1);
      return { generation: l.generation, ids: prev ? eliteOf(j, prev) : [], random: [] as number[] };
    }
    return v;
  });
  readonly lineage = computed(() => {
    const j = this.journal();
    const id = this.selected() ?? this.best()?.id;
    return j && id != null && this.rows().some((c) => c.id === id) ? lineageOf(j, id) : null;
  });
  /** the copy "Apply" puts into the project: the one whose lineage is on show (picked, else the evolution's best) */
  readonly target = computed<HybridCopy | null>(() => {
    const id = this.lineage()?.copy;
    return id == null ? null : (this.journal()?.copies.find((c) => c.id === id) ?? null);
  });
  readonly canApply = computed(() => {
    const c = this.target();
    return !!c && c.op !== 'project' && c.status === 'trained' && !this.running() && !this.finalRunning() && this.applied() !== c.id;
  });
  /** the final check can start: the search is over, a copy of the evolution trained, the project keeps a test part */
  readonly canFinal = computed(() => {
    const j = this.journal();
    return !!j && !!this.project() && !this.running() && !this.finalRunning() && (this.plan()?.fractions.test ?? 0) > 0
      && j.copies.some((c) => c.status === 'trained' && c.search !== 'random');
  });
  readonly final = computed<HybridFinal | null>(() => this.journal()?.final ?? null);
  /** the network changed since the search (another count of parameters): the check trains it as it is now */
  readonly graphChanged = computed(() => {
    const j = this.journal();
    const p = this.plan();
    return j && p && j.total_params && p.total_params !== j.total_params ? { then: j.total_params, now: p.total_params } : null;
  });
  /** the evolution found nothing better than the project's own settings, but the random search did: that copy */
  readonly betterRandom = computed(() => {
    const j = this.journal();
    const w = this.winner();
    const r = j ? bestOf(j.copies, 'random') : null;
    return w && r && w.op === 'project' && r.op !== 'project' && (r.score ?? -Infinity) > (w.score ?? -Infinity) ? r : null;
  });

  /** the score axis: every score on show, a little room above and below */
  private readonly range = computed<[number, number]>(() => {
    const s = this.rows().map((c) => c.score).filter((v): v is number => v != null && Number.isFinite(v));
    if (!s.length) return [0, 1];
    let lo = Math.min(...s);
    let hi = Math.max(...s);
    const pad = (hi - lo) * 0.08 || 0.01;
    lo -= pad;
    hi += pad;
    if (this.journal()?.metric === 'accuracy') {
      lo = Math.max(0, lo);
      hi = Math.min(1, hi);
    }
    return [lo, hi];
  });
  readonly axis = computed(() => {
    const [lo, hi] = this.range();
    return { lo: this.scoreText(lo), hi: this.scoreText(hi) };
  });
  readonly curves = computed(() => {
    const j = this.journal();
    if (!j) return null;
    const c = curvesOf(this.rows());
    const [lo, hi] = this.range();
    const n = Math.max(j.planned.evolution, c.evolution.length, c.random.length, 2);
    return {
      evolution: curvePoints(c.evolution, n, CW, CH, lo, hi),
      random: curvePoints(c.random, n, CW, CH, lo, hi),
      done: { evolution: c.evolution.length, random: c.random.length, of: j.planned.evolution },
    };
  });
  /** by generation: the evolution's best so far and mean, the random search's best so far */
  readonly genCurves = computed(() => {
    const j = this.journal();
    if (!j) return null;
    const rows = this.rows();
    const shownLast = rows.length ? rows[rows.length - 1].id : -1;
    const lastOf = new Map<number, number>();
    for (const c of j.copies) lastOf.set(c.generation, Math.max(lastOf.get(c.generation) ?? -1, c.id));
    const gens = [...j.generations].sort((a, b) => a.generation - b.generation)
      .filter((g) => (lastOf.get(g.generation) ?? Infinity) <= shownLast); // a generation shows once its last copy does
    const [lo, hi] = this.range();
    const n = Math.max(j.budget.generations, 2);
    return {
      best: curvePoints(gens.map((g) => g.best_ever_score), n, CW, GH, lo, hi),
      mean: curvePoints(gens.map((g) => g.mean_score), n, CW, GH, lo, hi),
      random: curvePoints(gens.map((g) => g.random_best_score), n, CW, GH, lo, hi),
      count: gens.length,
    };
  });
  readonly cards = computed<HybridCard[]>(() => {
    const j = this.journal();
    if (!j) return [];
    const byId = new Map(j.copies.map((c) => [c.id, c]));
    const v = this.view();
    const prev = j.generations.find((g) => g.generation === v.generation - 1);
    const elite = new Set(prev ? eliteOf(j, prev) : []);
    const best = this.best()?.id;
    const [lo, hi] = this.range();
    const out: HybridCard[] = v.ids.map((id) => {
      const c = byId.get(id)!;
      return {
        id, copy: c, op: c.op, parents: c.parents, values: this.valuesOf(c.genome, c.changed), score: this.scoreText(c.score),
        bar: c.score == null ? 0 : Math.max(0, Math.min(1, (c.score - lo) / (hi - lo || 1))), elite: elite.has(id) && v.generation > 0,
        best: id === best, training: false, progress: null, status: c.status,
      };
    });
    const l = this.live();
    if (l && l.search !== 'random' && !v.ids.includes(l.copy)) {
      out.push({
        id: l.copy, copy: null, op: l.op, parents: l.parents, values: this.valuesOf(l.genome, l.changed), score: '…', bar: 0,
        elite: false, best: false, training: true, progress: l.total ? Math.min(1, l.step / l.total) : 0, status: null,
      });
    }
    return out;
  });
  /** the random search in the generation on show: how many it trained, its best so far */
  readonly randomLine = computed(() => {
    const j = this.journal();
    if (!j) return null;
    const v = this.view();
    const g = j.generations.find((x) => x.generation === v.generation);
    const l = this.live();
    const training = !!l && l.search === 'random';
    const rb = this.randomBest();
    return {
      trained: v.random.length,
      of: g ? g.random_trained : null,
      training,
      progress: training && l?.total ? Math.min(1, l.step / l.total) : null,
      best: rb && rb.search === 'random' ? rb.id : null,
      score: rb ? this.scoreText(rb.score) : '',
    };
  });
  readonly columns = computed(() => (this.journal()?.knobs ?? []).filter((k) => k.on));

  constructor() {
    // what the search can change in this project: asked when the project is known
    effect(() => {
      const p = this.project();
      untracked(() => this.loadPlan(p));
    });
  }

  ngOnInit(): void {
    // the project's settings and journal, once, when the window opens (the inputs are set by now, not in the constructor)
    const own = this.savedSettings();
    if (own) this.settings.set(structuredClone(own));
    const kept = this.savedJournal();
    if (kept) {
      this.state.set({ journal: structuredClone(kept), live: null });
      this.fromProject.set(true);
    }
  }

  ngOnDestroy(): void {
    this.destroyed = true;
    this.pause();
    if (this.running()) {
      // closed in the middle of a search: it stops, and the project keeps what was trained
      const j = stoppedJournal(this.state());
      if (j?.copies.length) this.journalChange.emit(structuredClone(j));
    } else if (this.finalRunning()) {
      // closed in the middle of the final check: it stops, and the journal keeps the networks trained so far
      const j = this.journal();
      if (j?.final) this.journalChange.emit(structuredClone(j));
    }
    this.abort?.abort();
    this.finalAbort?.abort();
  }

  private loadPlan(p: GraphSpec | null): void {
    this.planError.set(null);
    if (!p) {
      this.plan.set(null);
      return;
    }
    // the plan on show stays until the new one comes (after "Apply" the project's values change under it)
    const s = this.settings();
    this.api.evolvePlan(requestOf({ ...s, knobs: {} }, p, [])).subscribe({
      next: (plan) => this.plan.set(plan),
      error: (e: unknown) => this.planError.set(this.why(e)),
    });
  }

  // ---------------------------------------------------------------- the settings
  private commit(next: HybridSettings): void {
    this.settings.set(next);
    this.beforeReset.set(null);
    this.settingsChange.emit(structuredClone(next));
  }

  /** a knob as the window shows it: on or off, the range, the options */
  knobOf(k: HybridKnob) {
    return knobView(k, this.settings().knobs[k.key]);
  }

  setOn(k: HybridKnob, ev: Event): void {
    this.commit(withKnob(this.settings(), k, { on: (ev.target as HTMLInputElement).checked }));
  }

  setBound(k: HybridKnob, which: 'lo' | 'hi', ev: Event): void {
    const el = ev.target as HTMLInputElement;
    const v = parseFloat(el.value.replace(',', '.'));
    const cur = this.knobOf(k);
    if (!Number.isFinite(v)) {
      el.value = this.boundText(cur[which]);
      return;
    }
    const next = withKnob(this.settings(), k, { [which]: v });
    this.commit(next);
    el.value = this.boundOf(k, which);
  }

  setOption(k: HybridKnob, id: string, ev: Event): void {
    const on = (ev.target as HTMLInputElement).checked;
    const cur = this.knobOf(k).options;
    const all = this.plan()?.optimizers ?? cur;
    const next = on ? all.filter((o) => o === id || cur.includes(o)) : cur.filter((o) => o !== id);
    if (!next.length) {
      (ev.target as HTMLInputElement).checked = true; // one optimizer at least
      return;
    }
    this.commit(withKnob(this.settings(), k, { options: next }));
  }

  setBudget(key: BudgetKey, ev: Event): void {
    const el = ev.target as HTMLInputElement;
    const raw = el.value.trim().replace(',', '.');
    const blank = key === 'epochs' || key === 'steps' ? raw === '' : false;
    const v = blank ? null : parseFloat(raw);
    if (!blank && !Number.isFinite(v)) {
      el.value = String(this.settings()[key] ?? '');
      return;
    }
    const pct = key === 'crossover' || key === 'mutation';
    const next = withBudget(this.settings(), key, v == null ? null : pct ? v / 100 : v);
    this.commit(next);
    const kept = next[key];
    el.value = kept == null ? '' : String(pct ? Math.round(kept * 100) : kept);
  }

  resetSettings(): void {
    if (this.atDefaults()) return;
    const before = this.settings();
    this.commit(structuredClone(DEFAULT_HYBRIDS));
    this.beforeReset.set(before);
  }

  undoReset(): void {
    const b = this.beforeReset();
    if (!b) return;
    this.commit(b);
  }

  // ---------------------------------------------------------------- the search
  async start(): Promise<void> {
    const p = this.project();
    if (!p || !this.searchable()) return;
    this.pause();
    this.index.set(null);
    this.selected.set(null);
    this.applied.set(null);
    this.fromProject.set(false);
    this.error.set(null);
    this.state.set({ journal: null, live: null });
    this.running.set(true);
    const abort = new AbortController();
    this.abort = abort;
    try {
      await this.api.evolveStream(requestOf(this.settings(), p, this.knobs()), (e) => this.onEvent(e), abort.signal);
    } catch (err) {
      if (!abort.signal.aborted) this.error.set(this.H().failed(this.why(err)));
    } finally {
      if (this.abort === abort) this.abort = null;
      const j = stoppedJournal(this.state());
      if (j && !j.finished) {
        this.state.set({ journal: j, live: null });
        if (j.copies.length && !this.destroyed) this.journalChange.emit(structuredClone(j));
      }
      this.running.set(false);
    }
  }

  onEvent(e: EvolveEvent): void {
    if (e.type === 'error') {
      this.error.set(this.H().broke(e.detail));
      return;
    }
    this.state.update((st) => applyEvent(st, e));
    if (e.type === 'done') {
      const j = this.state().journal;
      if (j) this.journalChange.emit(structuredClone(j));
    }
  }

  stop(): void {
    this.abort?.abort();
  }

  // ---------------------------------------------------------------- the final check
  /** The final check: the project's settings (as the search started from them), the evolution's best and the random
   * search's best, trained anew on new seeds with the project's budget and scored on the test rows. Kept in the
   * journal, a check stopped halfway too. */
  async runFinal(): Promise<void> {
    const p = this.project();
    const j = this.journal();
    const req = j && p ? finalRequestOf(j, p) : null;
    if (!req || !this.canFinal()) return;
    this.pause();
    this.index.set(null);
    this.finalError.set(null); // the check on show stays until the new one starts (a refused one changes nothing)
    this.finalLive.set(null);
    this.finalRunning.set(true);
    const abort = new AbortController();
    this.finalAbort = abort;
    try {
      await this.api.evolveFinal(req.body, (e) => this.onFinalEvent(e, req.copies), abort.signal);
    } catch (err) {
      if (!abort.signal.aborted) this.finalError.set(this.H().finalFailed(this.why(err)));
    } finally {
      if (this.finalAbort === abort) this.finalAbort = null;
      this.finalLive.set(null);
      this.finalRunning.set(false);
      const after = this.journal();
      if (after?.final && !after.final.finished && !this.destroyed) this.journalChange.emit(structuredClone(after));
    }
  }

  onFinalEvent(e: FinalEvent, copies: HybridFinal['copies'] = { evolution: null, random: null }): void {
    if (e.type === 'error') {
      this.finalError.set(this.H().finalBroke(e.detail));
      return;
    }
    const st = applyFinalEvent({ final: this.final(), live: this.finalLive() }, e, copies);
    this.finalLive.set(st.live);
    this.setFinal(st.final);
    if (e.type === 'done') {
      const j = this.journal();
      if (j) this.journalChange.emit(structuredClone(j));
    }
  }

  stopFinal(): void {
    this.finalAbort?.abort();
  }

  private setFinal(f: HybridFinal | null): void {
    this.state.update((st) => (st.journal ? { ...st, journal: { ...st.journal, final: f } } : st));
  }

  private why(err: unknown): string {
    const e = err as { detail?: unknown; error?: { detail?: unknown }; message?: unknown } | null;
    const detail = e?.detail ?? e?.error?.detail;
    if (typeof detail === 'string' && detail) return detail;
    if (Array.isArray(detail) && detail.length && typeof detail[0]?.msg === 'string') return detail[0].msg;
    return typeof e?.message === 'string' ? e.message : String(err);
  }

  // ---------------------------------------------------------------- apply, replay, export
  applyTarget(): void {
    const c = this.target();
    if (!c || !this.canApply()) return;
    this.apply.emit(patchOf(c));
    this.applied.set(c.id);
  }

  undoApplied(): void {
    if (this.applied() == null) return;
    this.undoApply.emit();
    this.applied.set(null);
  }

  select(id: number): void {
    this.selected.set(id);
  }

  seek(ev: Event): void {
    this.pause();
    const v = Number((ev.target as HTMLInputElement).value);
    this.index.set(v >= this.total() ? null : v);
  }

  play(): void {
    const n = this.total();
    if (n < 2 || this.running()) return;
    this.pause();
    const i = this.index();
    if (i == null || i >= n) this.index.set(1);
    this.playing.set(true);
    this.timer = setInterval(() => {
      const next = (this.index() ?? n) + 1;
      if (next >= n) {
        this.index.set(null);
        this.pause();
        return;
      }
      this.index.set(next);
    }, PLAY_MS);
  }

  pause(): void {
    if (this.timer) clearInterval(this.timer);
    this.timer = null;
    this.playing.set(false);
  }

  exportJson(): void {
    const j = this.journal();
    if (j) download('hybrids-journal.json', JSON.stringify(j, null, 1) + '\n', 'application/json');
  }

  exportCsv(): void {
    const j = this.journal();
    if (!j) return;
    const H = this.H();
    download('hybrids-journal.csv', csvOf(j, { head: H.head, search: H.search, op: H.op, status: H.status }), 'text/csv');
  }

  /** The network with the settings of the copy on show (the one "Apply" takes) as a PyTorch file. */
  exportPy(): void {
    const c = this.target();
    const p = this.project();
    if (!c || !p || this.running()) return;
    this.exportError.set(null);
    this.api.exportPytorch(specWith(p, patchOf(c)), true).subscribe({
      next: (r) => download(r.filename.replace(/\.py$/, '') + `-hybrid-${c.id}.py`, r.code, 'text/x-python'),
      error: (e: unknown) => this.exportError.set(this.why(e)),
    });
  }

  // ---------------------------------------------------------------- the words
  private fmt(v: number, opts: Intl.NumberFormatOptions): string {
    return new Intl.NumberFormat(this.loc(), opts).format(v);
  }

  /** a score as the page writes it: accuracy in per cent, R² as a number */
  scoreText(v: number | null | undefined): string {
    if (v == null || !Number.isFinite(v)) return '—';
    return this.journal()?.metric === 'r2' || this.plan()?.metric === 'r2'
      ? this.fmt(v, { minimumFractionDigits: 3, maximumFractionDigits: 3 })
      : this.fmt(v, { style: 'percent', minimumFractionDigits: 1, maximumFractionDigits: 1 });
  }

  metricName(): string {
    const m = this.journal()?.metric ?? this.plan()?.metric;
    return m === 'r2' ? this.H().metricR2 : this.H().metricAcc;
  }

  /** a knob's value as the page writes it */
  valueText(k: Pick<HybridKnob, 'kind'>, v: KnobValue | null | undefined): string {
    if (v == null) return '—';
    if (typeof v === 'string') return this.optimizers().find((o) => o.id === v)?.name ?? v;
    if (k.kind === 'decay' && v === 0) return this.H().noDecay;
    if (k.kind === 'pow2') return this.fmt(v, { maximumFractionDigits: 0 });
    if (k.kind === 'share') return this.fmt(v, { maximumFractionDigits: 2 });
    return this.fmt(v, { maximumSignificantDigits: 3 });
  }

  /** a short name for a card: "lr", "batch", …, "Dropout drop" */
  shortOf(key: string): string {
    const H = this.H();
    if (key.startsWith('dropout:')) return H.shortDropout(key.slice(8));
    return ({ lr: H.shortLr, batch_size: H.shortBatch, optimizer: H.shortOptimizer, weight_decay: H.shortDecay } as Record<string, string>)[key] ?? key;
  }

  private kindOf(key: string): HybridKnob['kind'] {
    return (this.journal()?.knobs ?? this.knobs()).find((k) => k.key === key)?.kind ?? (key === 'batch_size' ? 'pow2' : 'log');
  }

  valuesOf(genome: Record<string, KnobValue>, changed: readonly string[]): HybridCard['values'] {
    return Object.entries(genome).map(([key, v]) => ({
      key, label: this.shortOf(key), text: this.valueText({ kind: this.kindOf(key) }, v), changed: changed.includes(key),
    }));
  }

  cellOf(c: HybridCopy, key: string): string {
    return this.valueText({ kind: this.kindOf(key) }, c.genome[key]);
  }

  optimizerName(id: string): string {
    return this.optimizers().find((o) => o.id === id)?.name ?? id;
  }

  powersText(k: HybridKnob): string {
    const v = this.knobOf(k);
    const p = powersIn(v.lo, v.hi);
    return p.length ? this.H().tried(p.join(', ')) : this.H().noPowers;
  }

  boundOf(k: HybridKnob, which: 'lo' | 'hi'): string {
    return this.boundText(this.knobOf(k)[which]);
  }

  /** a bound in a field: every digit kept, the decimal sign of the page's language (read back either way) */
  private boundText(v: number): string {
    const s = String(v);
    return this.lang() === 'ru' ? s.replace('.', ',') : s;
  }

  limitsText(k: HybridKnob): string {
    return k.min == null || k.max == null ? '' : this.H().limits(this.valueText(k, k.min), this.valueText(k, k.max));
  }

  timeText(sec: number | null | undefined): string {
    if (sec == null || !Number.isFinite(sec)) return '—';
    const H = this.H();
    if (sec < 9.95) return H.seconds(this.fmt(Math.max(0, sec), { maximumFractionDigits: 1 })); // a copy of a small project takes less than a second
    const s = Math.round(sec);
    if (s < 60) return H.seconds(String(s));
    if (s < 3600) return H.minutes(String(Math.floor(s / 60)), String(s % 60));
    return H.hours(String(Math.floor(s / 3600)), String(Math.floor((s % 3600) / 60)));
  }

  /** what the bar says: the copy in training and the time left, how the search ended, or the kept journal */
  statusText = computed(() => {
    const j = this.journal();
    const H = this.H();
    if (!j) return '';
    const n = (v: number) => this.fmt(v, { maximumFractionDigits: 0 });
    if (this.running()) {
      const l = this.state().live;
      const done = j.copies.length;
      const left = j.copies.length ? j.copies.reduce((a, c) => a + (c.seconds ?? 0), 0) / j.copies.length * Math.max(0, j.planned.total - done) : null;
      // between two copies (none in training) the generation is the one the next copy belongs to
      const gen = l?.generation ?? Math.min(j.budget.generations - 1, j.generations.length);
      const line = H.running(n(Math.min(done + 1, j.planned.total)), n(j.planned.total), n(gen + 1), n(j.budget.generations));
      return left != null && done ? `${line} · ${H.left(this.timeText(left))}` : line;
    }
    if (j.finished) return H.doneIn(this.timeText(j.seconds));
    return H.stoppedAt(n(j.copies.filter((c) => c.status !== 'stopped').length), n(j.planned.total));
  });

  howText(how: string, from: number): string {
    const H = this.H();
    return how === 'project' ? H.howProject : how === 'drawn' ? H.howDrawn(String(from)) : H.howMutated(String(from));
  }

  kindLabel(key: string): string {
    return (this.journal()?.knobs ?? this.knobs()).find((k) => k.key === key)?.label ?? key;
  }

  fraction(v: number | undefined): string {
    return v == null ? '—' : this.fmt(v, { style: 'percent', maximumFractionDigits: 0 });
  }

  count(v: number | null | undefined): string {
    return v == null ? '—' : this.fmt(v, { maximumFractionDigits: 0 });
  }

  /** a share in per cent, for the fields of crossover and mutation */
  pct(v: number): number {
    return Math.round(v * 100);
  }

  /** how long a copy takes: the copies trained so far, else the estimate by the project's copy */
  readonly perCopy = computed(() => {
    const j = this.journal();
    if (!j) return null;
    const done = j.copies.filter((c) => c.seconds != null);
    if (done.length) return done.reduce((a, c) => a + (c.seconds ?? 0), 0) / done.length;
    return j.estimate != null && j.planned.total ? j.estimate / j.planned.total : null;
  });
  /** how long the whole search takes, by the same average: the first copy alone also reads the data, so its time
   * (the server's estimate) runs long on a small project */
  readonly wholeTime = computed(() => {
    const per = this.perCopy();
    const j = this.journal();
    return per != null && j ? per * j.planned.total : null;
  });

  /** a difference of two scores: accuracy in points (of per cent), R² as a number; signed or not */
  gapText(v: number | null, signed = true, short = false): string {
    if (v == null || !Number.isFinite(v)) return '—';
    const H = this.H();
    const r2 = (this.final()?.metric ?? this.journal()?.metric) === 'r2';
    const n = this.fmt(Math.abs(r2 ? v : v * 100), { minimumFractionDigits: r2 ? 3 : 1, maximumFractionDigits: r2 ? 3 : 1 });
    const text = signed ? `${v < 0 ? '−' : '+'}${n}` : n;
    return r2 ? text : short ? H.pointsShort(text) : H.points(text);
  }

  /** a seed as it is (the backend's number) */
  seedText(s: number): string {
    return String(s);
  }

  /** a contestant as the table names it (with the copy whose settings it is) */
  private rowLabel(name: FinalName, f: HybridFinal): string {
    const H = this.H();
    if (name === 'project') return H.finalRowProject;
    const id = this.count(f.copies[name]);
    return name === 'evolution' ? H.finalRowEvolution(id) : H.finalRowRandom(id);
  }

  /** a contestant as a sentence names it: «the evolution (#5)», and after «than», «of» */
  private vname(name: FinalName, f: HybridFinal): { nom: string; gen: string } {
    const base = this.H().finalNames[name];
    const id = name === 'project' ? null : f.copies[name];
    const tail = id == null ? '' : ` (${this.H().copyN(this.count(id))})`;
    return { nom: base.nom + tail, gen: base.gen + tail };
  }

  /** the final check's table: a row a contestant, a cell a seed (the network in training: «…») */
  readonly finalRows = computed<FinalRow[]>(() => {
    const f = this.final();
    if (!f) return [];
    const live = this.finalLive();
    const H = this.H();
    return f.contenders.map((c) => ({
      name: c.name,
      label: this.rowLabel(c.name, f),
      same: c.same_as ? H.finalSameAs[c.same_as] : null,
      cells: f.seeds.map((seed) => {
        const r = c.results.find((x) => x.seed === seed);
        const training = !!live && live.contender === c.name && live.seed === seed;
        return {
          seed, training, note: r?.note ?? null,
          text: training ? '…' : r ? (r.test == null ? H.status[r.status] : this.scoreText(r.test)) : '',
        };
      }),
      mean: this.scoreText(c.mean),
      spread: c.results.filter((r) => r.test != null).length > 1 ? this.gapText(c.spread, false, true) : '—',
    }));
  });

  /** the verdicts of the final check, in words */
  readonly finalVerdicts = computed(() => {
    const f = this.final();
    if (!f) return [];
    const cap = (s: string) => s.charAt(0).toUpperCase() + s.slice(1);
    return f.verdicts.map((v) => {
      const a = this.vname(v.a, f);
      const b = this.vname(v.b, f);
      return {
        key: `${v.a}-${v.b}`, verdict: v.verdict,
        text: this.H().verdict[v.verdict](cap(a.nom), a.gen, b.nom, b.gen, this.gapText(v.gap), this.gapText(v.margin, false)),
      };
    });
  });

  /** what the final check's line says: the network in training and the time left, or how it ended */
  readonly finalStatus = computed(() => {
    const f = this.final();
    const H = this.H();
    if (!f) return '';
    const n = (v: number) => this.fmt(v, { maximumFractionDigits: 0 });
    const done = f.contenders.reduce((a, c) => a + c.results.filter((r) => !r.same_as).length, 0);
    if (this.finalRunning()) {
      const l = this.finalLive();
      const seed = l ? f.seeds.indexOf(l.seed) : -1;
      const line = H.finalRunning(n(Math.min(done + 1, f.planned)), n(f.planned), n((seed < 0 ? 0 : seed) + 1), n(f.seeds.length));
      const secs = f.contenders.flatMap((c) => c.results).filter((r) => !r.same_as && r.seconds != null).map((r) => r.seconds as number);
      return secs.length ? `${line} · ${H.left(this.timeText((secs.reduce((a, b) => a + b, 0) / secs.length) * Math.max(0, f.planned - done)))}` : line;
    }
    return f.finished ? H.finalDoneIn(this.timeText(f.seconds)) : H.finalStopped(n(done), n(f.planned));
  });

  /** how a copy came to be: the project's settings, drawn at random, a child of one or two parents */
  opText(op: HybridCopy['op'], parents: readonly number[]): string {
    const H = this.H();
    if (op === 'child') {
      const p = parents.map((x) => this.count(x));
      return p.length > 1 ? H.childOf(p[0], p[1]) : H.mutantOf(p[0] ?? '');
    }
    return H.op[op];
  }

  valueOfKey(key: string, v: KnobValue): string {
    return this.valueText({ kind: this.kindOf(key) }, v);
  }

  secText(v: number | null): string {
    return v == null ? '—' : this.fmt(v, { minimumFractionDigits: 1, maximumFractionDigits: 1 });
  }
}

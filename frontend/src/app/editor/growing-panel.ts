/**
 * Stage 33 — the growing network's window: an algorithm (GNG, SOINN, ESOINN or evolution) or a preset, the data (a 2D
 * shape or the project's own rows), every growth rule and limit with what it does; the network grown live over the
 * data, its growth replayed with a slider, its numbers per step (nodes and edges, the quantization error, the accuracy
 * of its labels; for evolution the fitness and the diversity per generation), and what each rule and limit did. Kept in
 * the project, or taken as standalone Python.
 */
import { DecimalPipe, formatNumber } from '@angular/common';
import { Component, OnDestroy, computed, effect, inject, input, output, signal, untracked } from '@angular/core';

import { ApiService } from '../core/api.service';
import type { GraphSpec } from '../core/graph.models';
import {
  COLOURS,
  NOT_GROWABLE,
  boxOf,
  clampTo,
  colourOf,
  columnsOf,
  defaultGrowSettings,
  featuresText,
  fitSettings,
  liveColumns,
  parseFeatures,
  sameSettings,
  tableOf,
  toggleInput,
  withTarget,
  dotsPath,
  edgesPath,
  limitOf,
  mergeSnap,
  openSaved,
  place,
  polyline,
  presetSettings,
  radiusOf,
  requestOf,
  ruleOf,
  savedOf,
  settingsFor,
  hitWords,
  ruleWords,
  stoppedWords,
  type ColourBy,
  type EffectWords,
  type GrowAlgorithm,
  type GrowCatalog,
  type GrowEvent,
  type GrowMeta,
  type GrowPoint,
  type GrowResult,
  type GrowSaved,
  type GrowSetting,
  type GrowSettings,
  type GrowShape,
  type GrowSnap,
  type GrowSource,
} from '../core/growing';
import type { Dict } from '../core/i18n';
import { HelpLink } from './help-link';

/** the picture's side */
export const SIZE = 520;
export const CHART_W = 240;
export const CHART_H = 56;
/** the replay's pace: a snapshot per … ms */
export const PLAY_MS = 70;

interface Chart {
  key: string;
  title: string;
  lines: { cls: string; points: string }[];
}

/** A file handed to the browser to save. */
function download(name: string, text: string): void {
  const url = URL.createObjectURL(new Blob([text], { type: 'text/x-python' }));
  const a = document.createElement('a');
  a.href = url;
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 0);
}

@Component({
  selector: 'mlc-growing-panel',
  standalone: true,
  imports: [DecimalPipe, HelpLink],
  templateUrl: './growing-panel.html',
  styleUrls: ['./growing-panel.scss'],
})
export class GrowingPanel implements OnDestroy {
  readonly T = input.required<Dict>();
  readonly lang = input<string>('en');
  readonly catalog = input<GrowCatalog | null>(null);
  /** the growing network the project keeps (shown when the window opens) */
  readonly saved = input<GrowSaved | null>(null);
  /** the graph as training sees it (null: no Input yet — the project's rows are out of reach) */
  readonly project = input<GraphSpec | null>(null);
  readonly datasetName = input<string>('');
  /** the project's rows are pictures (MNIST, CIFAR-10): not standardized unless asked */
  readonly imageData = input<boolean>(false);
  /** 08.12 — the window's settings the project keeps (saved as they change; null: none yet) */
  readonly savedSettings = input<GrowSettings | null>(null);
  /** 08.12 — every change of a setting, for the project to keep */
  readonly settingsChange = output<GrowSettings>();
  readonly kept = output<GrowSaved>();
  readonly closed = output<void>();

  private readonly api = inject(ApiService);
  readonly SIZE = SIZE;
  readonly CHART_W = CHART_W;
  readonly CHART_H = CHART_H;

  readonly settings = signal<GrowSettings | null>(null);
  readonly running = signal(false);
  readonly history = signal<GrowSnap[]>([]);
  readonly meta = signal<GrowMeta | null>(null);
  readonly result = signal<GrowResult | null>(null);
  readonly index = signal(0);
  readonly playing = signal(false);
  readonly error = signal<string | null>(null);
  readonly colourBy = signal<ColourBy>('cluster');
  readonly keptNow = signal(false);
  /** the network on show is the one the project keeps (no replay until it is grown again) */
  readonly fromProject = signal(false);
  readonly exporting = signal(false);
  /** the settings the network on show grew with (what "Keep" and the export use) */
  private grownWith: GrowSettings | null = null;
  private follow = true;
  private timer: ReturnType<typeof setInterval> | null = null;
  private abort: AbortController | null = null;
  /** 08.12 — the settings before "Defaults" (what "Undo the reset" brings back, until the next change) */
  readonly beforeReset = signal<GrowSettings | null>(null);
  /** 08.12 — the feature numbers typed could not be read */
  readonly featuresError = signal<string | null>(null);

  readonly loc = computed(() => (this.lang() === 'ru' ? 'ru' : 'en-US'));
  /** the page's words for what the rules and limits did (a kept network's in the page's language too) */
  private readonly words = computed(() => this.T().grow as unknown as EffectWords);
  readonly ruleList = computed(() => (this.result()?.rules ?? []).map((r) => ({ code: r.code, text: ruleWords(this.words(), r, this.loc()) })));
  readonly limitList = computed(() =>
    (this.result()?.limits ?? []).map((h) => ({ code: h.code, text: hitWords(this.words(), h, this.isGa(), this.loc()) })),
  );
  readonly stoppedText = computed(() => {
    const r = this.result();
    return r ? stoppedWords(this.words(), r, this.isGa(), this.loc()) : '';
  });
  /** the features are standardized: as asked, else the project's rows but not pictures */
  readonly stdOn = computed(() => {
    const s = this.settings();
    return !!s && (s.standardize ?? (s.source === 'project' && !this.imageData()));
  });
  readonly algo = computed(() => {
    const c = this.catalog();
    const s = this.settings();
    return c && s ? (c.algorithms.find((a) => a.id === s.algorithm) ?? null) : null;
  });
  readonly shapeInfo = computed(() => {
    const s = this.settings();
    return this.catalog()?.shapes.find((x) => x.id === s?.shape.kind) ?? null;
  });
  /** 08.12 — your table, when the project trains on it: its columns can be chosen to grow on and to label the nodes */
  readonly table = computed(() => tableOf(this.project()));
  /** the project's own wiring of your table, as columns (what "As the project wires it" grows on) */
  readonly projectCols = computed(() => {
    const t = this.table();
    return t ? columnsOf(t, this.project()?.train?.mapping ?? null) : null;
  });
  /** the columns are chosen here (else: as the project wires them) */
  readonly choosing = computed(() => !!this.settings()?.columns);
  /** the columns the network grows on and the one labelling its nodes (null: none to grow on) */
  readonly cols = computed(() => {
    const s = this.settings();
    const t = this.table();
    if (!s || !t) return null;
    return s.columns ? liveColumns(s.columns, t) : this.projectCols();
  });
  /** chosen here, and not one column left to grow on */
  readonly colsEmpty = computed(() => this.choosing() && !!this.table() && !this.cols());
  /** every column of your table: an input, the target, or neither (free text and pictures cannot be inputs) */
  readonly colRows = computed(() => {
    const t = this.table();
    const s = this.settings();
    if (!t || !s) return [];
    const c = s.columns ?? this.projectCols() ?? { inputs: [], target: null };
    return t.columns.map((col) => ({
      name: col.name,
      type: col.type,
      growable: !NOT_GROWABLE.includes(col.type),
      input: c.inputs.includes(col.name) && c.target !== col.name,
      target: c.target === col.name,
    }));
  });
  readonly noTarget = computed(() => !this.colRows().some((r) => r.target));
  /** the target is a number: four ranges of it label the nodes */
  readonly targetNumber = computed(() => {
    const t = this.table();
    const target = this.cols()?.target;
    return !!t && !!target && t.columns.find((x) => x.name === target)?.type === 'number';
  });
  /** what "As the project wires it" grows on, in words */
  readonly projectColsText = computed(() => {
    const c = this.projectCols();
    const G = this.T().grow;
    if (!c) return '';
    const shown = c.inputs.slice(0, 6).join(', ');
    const ins = c.inputs.length > 6 ? G.moreCols(shown, formatNumber(c.inputs.length - 6, this.loc(), '1.0-0')) : shown || G.nothing;
    return G.colsProjectNote(ins, c.target ?? G.nothing);
  });
  /** 08.12 — how many numbers a row of another dataset has (the Input's shape; null: not known here) */
  readonly featureCount = computed(() => {
    const p = this.project();
    if (!p || this.table()) return null;
    const shape = p.nodes.find((n) => n.type === 'Input')?.params['shape'];
    return Array.isArray(shape) && shape.length && shape.every((v) => Number.isInteger(v) && v > 0)
      ? (shape as number[]).reduce((a, b) => a * b, 1)
      : null;
  });
  readonly featuresShown = computed(() => featuresText(this.settings()?.features));
  readonly featuresNote = computed(() => {
    const G = this.T().grow;
    const n = this.featureCount();
    const k = this.settings()?.features?.length ?? 0;
    const fmt = (v: number) => formatNumber(v, this.loc(), '1.0-0');
    if (k) return n ? G.featuresSome(fmt(k), fmt(n)) : G.featuresSomeOnly(fmt(k));
    return n ? G.featuresAll(fmt(n)) : G.featuresAllOnly;
  });
  /** 08.12 — every setting is as the window first opens */
  readonly atDefaults = computed(() => {
    const c = this.catalog();
    const s = this.settings();
    return !c || !s || sameSettings(s, defaultGrowSettings(c));
  });
  /** nodes can be labelled: the project's rows (their classes; 08.12: your table, with a target), or a shape made of parts */
  readonly canLabel = computed(() => {
    const s = this.settings();
    if (s?.source !== 'project') return !!this.shapeInfo()?.labelled;
    return !this.table() || !!this.cols()?.target;
  });
  readonly growable = computed(() => {
    const s = this.settings();
    return !!s && !this.running() && (s.source === 'shape' || (!!this.project() && !this.colsEmpty()));
  });
  readonly snap = computed<GrowSnap | null>(() => {
    const h = this.history();
    return h.length ? h[Math.min(this.index(), h.length - 1)] : null;
  });
  readonly isGa = computed(() => (this.meta()?.algorithm ?? this.settings()?.algorithm) === 'ga');
  readonly totalSteps = computed(() => this.meta()?.limits['steps'] ?? this.settings()?.limits['steps'] ?? 0);

  private readonly box = computed(() => boxOf(this.meta()?.points ?? [], this.history()));
  private readonly at = computed(() => place(this.box(), SIZE));
  /** the data's points, a path per part (-2: no parts; -1: noise) */
  readonly pointPaths = computed(() => {
    const m = this.meta();
    if (!m) return [];
    const at = this.at();
    const byLabel = this.colourBy() === 'label';
    const groups = new Map<number, [number, number][]>();
    m.points.forEach((p, i) => {
      const lab = m.point_labels ? m.point_labels[i] : -2;
      const c = lab === -1 ? -1 : lab < 0 || !byLabel ? -2 : lab % COLOURS; // coloured by their part only when the nodes are
      const g = groups.get(c) ?? [];
      g.push(at(p));
      groups.set(c, g);
    });
    return [...groups].map(([c, xy]) => ({ c, d: dotsPath(xy, 1.5) }));
  });
  readonly edgesD = computed(() => {
    const s = this.snap();
    return s ? edgesPath(s.nodes.map(this.at()), s.edges) : '';
  });
  /** the nodes, a path per colour (their cluster, or their label) */
  readonly nodePaths = computed(() => {
    const s = this.snap();
    if (!s) return [];
    const at = this.at();
    const col = colourOf(s, this.colourBy());
    const groups = new Map<number, { xy: [number, number][]; r: number[] }>();
    s.nodes.forEach((p, i) => {
      const c = col[i] ?? 0;
      const g = groups.get(c) ?? { xy: [], r: [] };
      g.xy.push(at(p));
      g.r.push(radiusOf(s.size[i] ?? 0));
      groups.set(c, g);
    });
    return [...groups].map(([c, g]) => ({ c, d: dotsPath(g.xy, g.r) }));
  });
  readonly hasLabels = computed(() => !!this.snap()?.labels && !!this.meta()?.classes);
  readonly legend = computed(() => {
    const classes = this.meta()?.classes;
    return classes && this.colourBy() === 'label' ? classes.map((name, i) => ({ name, c: i % COLOURS })) : [];
  });
  private readonly points = computed<GrowPoint[]>(() =>
    this.history().map((s) => ({ step: s.step, n: s.n, m: s.m, clusters: s.clusters, qe: s.qe, acc: s.acc, best: s.best, mean: s.mean, diversity: s.diversity })),
  );
  readonly charts = computed<Chart[]>(() => {
    const ps = this.points();
    if (ps.length < 2) return [];
    const G = this.T().grow;
    const line = (key: keyof GrowPoint, lo?: number, hi?: number) => polyline(ps.map((p) => p[key] as number | null | undefined), CHART_W, CHART_H, lo, hi);
    const top = Math.max(1, ...ps.map((p) => Math.max(p.n, p.m)));
    const out: Chart[] = [
      { key: 'growth', title: G.chartGrowth, lines: [{ cls: 'l-b', points: line('m', 0, top) }, { cls: 'l-a', points: line('n', 0, top) }] },
      { key: 'error', title: G.chartError, lines: [{ cls: 'l-a', points: line('qe', 0) }] },
    ];
    if (ps.some((p) => p.acc != null)) out.push({ key: 'acc', title: G.chartAcc, lines: [{ cls: 'l-a', points: line('acc', 0, 1) }] });
    if (ps.some((p) => p.best != null)) {
      const vals = ps.flatMap((p) => [p.best, p.mean]).filter((v): v is number => v != null && Number.isFinite(v));
      const lo = Math.min(...vals);
      const hi = Math.max(...vals);
      out.push({ key: 'fitness', title: G.chartFitness, lines: [{ cls: 'l-b', points: line('mean', lo, hi) }, { cls: 'l-a', points: line('best', lo, hi) }] });
      out.push({ key: 'diversity', title: G.chartDiversity, lines: [{ cls: 'l-a', points: line('diversity', 0) }] });
    }
    return out;
  });
  readonly markerX = computed(() => {
    const n = this.history().length;
    return n > 1 ? (Math.min(this.index(), n - 1) / (n - 1)) * CHART_W : CHART_W / 2;
  });
  readonly sliderPct = computed(() => {
    const n = this.history().length;
    return `${n > 1 ? (Math.min(this.index(), n - 1) / (n - 1)) * 100 : 100}%`;
  });
  readonly stepText = computed(() => {
    const s = this.snap();
    if (!s) return '';
    const fmt = (n: number) => formatNumber(n, this.loc(), '1.0-0');
    const G = this.T().grow;
    return this.isGa() ? G.genOf(fmt(s.step), fmt(this.totalSteps())) : G.stepOf(fmt(s.step), fmt(this.totalSteps()));
  });

  constructor() {
    // the catalogue arrives: start from the kept network, or from the first preset
    effect(() => {
      const cat = this.catalog();
      if (!cat || untracked(this.settings)) return;
      const kept = untracked(this.saved);
      if (kept) {
        const base = settingsFor(cat, kept.settings.algorithm, kept.settings);
        this.settings.set({ ...base, params: { ...base.params, ...kept.settings.params }, limits: { ...base.limits, ...kept.settings.limits } });
        const open = openSaved(kept);
        this.meta.set(open.meta);
        this.history.set(open.history);
        this.result.set(open.result);
        this.grownWith = structuredClone(kept.settings);
        this.fromProject.set(true);
        this.keptNow.set(true);
      } else {
        this.settings.set(defaultGrowSettings(cat));
      }
      // 08.12: the settings the project kept as they changed win (the kept network still shows)
      const own = untracked(this.savedSettings);
      if (own) this.settings.set(fitSettings(cat, own));
    });
  }

  ngOnDestroy(): void {
    this.pause();
    this.abort?.abort();
  }

  // ---------------------------------------------------------------- the settings
  private edit(change: (s: GrowSettings) => GrowSettings): void {
    const s = this.settings();
    if (s) this.commit(change(s));
  }

  /** 08.12 — a setting changed: shown, and handed to the project to keep (a reset's undo is gone) */
  private commit(next: GrowSettings): void {
    this.settings.set(next);
    this.beforeReset.set(null);
    this.settingsChange.emit(structuredClone(next));
  }

  /** 08.12 — every setting back to how the window first opens; "Undo the reset" brings them back */
  resetSettings(): void {
    const c = this.catalog();
    const s = this.settings();
    if (!c || !s || this.running() || this.atDefaults()) return;
    const prev = structuredClone(s);
    this.commit(defaultGrowSettings(c));
    this.beforeReset.set(prev);
    this.featuresError.set(null);
  }

  undoReset(): void {
    const prev = this.beforeReset();
    if (prev && !this.running()) this.commit(prev);
  }

  chooseAlgorithm(id: GrowAlgorithm): void {
    const c = this.catalog();
    const s = this.settings();
    if (c && s && s.algorithm !== id) this.commit(settingsFor(c, id, s));
  }

  usePreset(id: string): void {
    const c = this.catalog();
    const p = c?.presets.find((x) => x.id === id);
    if (c && p) this.commit(presetSettings(c, p, this.settings()));
  }

  // ---------------------------------------------------------------- 08.12: inputs and target
  /** grow on the columns chosen here (true), or as the project wires them (false) */
  chooseColumns(on: boolean): void {
    const base = this.projectCols();
    if (!base || on === this.choosing()) return;
    this.edit((s) => {
      const next = { ...s };
      if (on) next.columns = { inputs: [...base.inputs], target: base.target };
      else delete next.columns;
      return next;
    });
  }

  setInput(name: string, ev: Event): void {
    const on = (ev.target as HTMLInputElement).checked;
    const t = this.table();
    const base = this.projectCols();
    if (!t || !base) return;
    this.edit((s) => ({ ...s, columns: toggleInput(s.columns ?? base, name, on, t.columns.map((c) => c.name)) }));
  }

  /** every column that can grow a network as an input (the target stays the target), or none */
  allInputs(on: boolean): void {
    const t = this.table();
    const base = this.projectCols();
    if (!t || !base) return;
    this.edit((s) => {
      const c = s.columns ?? base;
      const inputs = on ? t.columns.filter((x) => !NOT_GROWABLE.includes(x.type) && x.name !== c.target).map((x) => x.name) : [];
      return { ...s, columns: { inputs, target: c.target } };
    });
  }

  /** the column that labels the nodes (null: none) */
  setTarget(name: string | null): void {
    const base = this.projectCols();
    if (!base) return;
    this.edit((s) => ({ ...s, columns: withTarget(s.columns ?? base, name) }));
  }

  /** another dataset: the features to grow on, typed from 1 ("1-4, 7"; empty: every one) */
  setFeatures(ev: Event): void {
    const el = ev.target as HTMLInputElement;
    const f = parseFeatures(el.value);
    if (f === undefined) {
      this.featuresError.set(this.T().grow.featuresBad(el.value.trim()));
      return;
    }
    this.featuresError.set(null);
    el.value = featuresText(f);
    this.edit((s) => {
      const next = { ...s };
      if (f) next.features = f;
      else delete next.features;
      return next;
    });
  }

  setSource(source: GrowSource): void {
    this.edit((s) => ({ ...s, source }));
  }

  setShape(patch: Partial<GrowShape>): void {
    this.edit((s) => ({ ...s, shape: { ...s.shape, ...patch } }));
  }

  /** A whole number of the shape, kept in its range (the field shows what was kept). */
  shapeNumber(key: 'points' | 'clusters' | 'seed', ev: Event, lo: number, hi: number): void {
    const el = ev.target as HTMLInputElement;
    const v = clampTo({ lo, hi, integer: true, value: this.settings()?.shape[key] ?? lo }, parseFloat(el.value));
    el.value = String(v);
    this.setShape({ [key]: v } as Partial<GrowShape>);
  }

  /** A share as a percent for a field (0.1 -> 10). */
  pct(x: number): number {
    return Math.round(x * 1000) / 10;
  }

  noisePct(ev: Event): void {
    const el = ev.target as HTMLInputElement;
    const pct = clampTo({ lo: 0, hi: 50, integer: false, value: 0 }, parseFloat(el.value));
    el.value = String(pct);
    this.setShape({ noise: Math.round(pct * 10) / 1000 });
  }

  setParam(def: GrowSetting, ev: Event): void {
    const el = ev.target as HTMLInputElement;
    const v = clampTo({ ...def, value: this.settings()?.params[def.key] ?? def.value }, parseFloat(el.value));
    el.value = String(v);
    this.edit((s) => ({ ...s, params: { ...s.params, [def.key]: v } }));
  }

  setLimit(def: GrowSetting, ev: Event): void {
    const el = ev.target as HTMLInputElement;
    const v = clampTo({ ...def, value: this.settings()?.limits[def.key] ?? def.value }, parseFloat(el.value));
    el.value = String(v);
    this.edit((s) => ({ ...s, limits: { ...s.limits, [def.key]: v } }));
  }

  setFlag(key: 'labels' | 'standardize', ev: Event): void {
    const on = (ev.target as HTMLInputElement).checked;
    this.edit((s) => ({ ...s, [key]: on }));
  }

  setRun(key: 'seed' | 'snapshots', ev: Event): void {
    const el = ev.target as HTMLInputElement;
    const [lo, hi] = key === 'seed' ? [0, 2 ** 31 - 1] : [2, 200];
    const v = clampTo({ lo, hi, integer: true, value: this.settings()?.[key] ?? lo }, parseFloat(el.value));
    el.value = String(v);
    this.edit((s) => ({ ...s, [key]: v }));
  }

  /** What the rule a setting moves did in the growth on show. */
  effectOf(key: string): string | null {
    const r = ruleOf(this.result(), key);
    return r ? ruleWords(this.words(), r, this.loc()) : null;
  }

  /** The limit a setting sets, if the growth on show reached it. */
  hitOf(key: string): string | null {
    const h = limitOf(this.result(), key);
    return h ? hitWords(this.words(), h, this.isGa(), this.loc()) : null;
  }

  // ---------------------------------------------------------------- growing
  async grow(): Promise<void> {
    const s = this.settings();
    if (!s || !this.growable()) return;
    this.pause();
    this.running.set(true);
    this.error.set(null);
    this.history.set([]);
    this.result.set(null);
    this.meta.set(null);
    this.index.set(0);
    this.follow = true;
    this.keptNow.set(false);
    this.fromProject.set(false);
    this.grownWith = structuredClone(s);
    const abort = new AbortController();
    this.abort = abort;
    try {
      await this.api.growStream(requestOf(s, this.project()), (e) => this.onEvent(e), abort.signal);
    } catch (err) {
      if (!abort.signal.aborted) this.error.set(this.T().grow.failed(this.why(err)));
    } finally {
      if (this.abort === abort) this.abort = null;
      this.running.set(false);
    }
  }

  onEvent(e: GrowEvent): void {
    if (e.type === 'start') {
      this.meta.set(e.meta);
    } else if (e.type === 'snap') {
      this.history.update((h) => mergeSnap(h, e.snap));
      if (this.follow) this.index.set(this.history().length - 1);
    } else if (e.type === 'done') {
      this.result.set(e.result);
      this.index.set(Math.max(0, this.history().length - 1));
    } else if (e.type === 'error') {
      this.error.set(this.T().grow.failed(e.detail));
    }
  }

  stop(): void {
    this.abort?.abort();
  }

  private why(err: unknown): string {
    const e = err as { detail?: unknown; error?: { detail?: unknown }; message?: unknown } | null;
    const detail = e?.detail ?? e?.error?.detail;
    if (typeof detail === 'string' && detail) return detail;
    return typeof e?.message === 'string' ? e.message : String(err);
  }

  // ---------------------------------------------------------------- the replay
  seek(ev: Event): void {
    this.pause();
    this.follow = false;
    this.index.set(Number((ev.target as HTMLInputElement).value));
  }

  play(): void {
    const n = this.history().length;
    if (n < 2) return;
    this.pause();
    this.follow = false;
    if (this.index() >= n - 1) this.index.set(0);
    this.playing.set(true);
    this.timer = setInterval(() => {
      const i = this.index() + 1;
      if (i >= this.history().length) {
        this.pause();
        return;
      }
      this.index.set(i);
    }, PLAY_MS);
  }

  pause(): void {
    if (this.timer) clearInterval(this.timer);
    this.timer = null;
    this.playing.set(false);
  }

  // ---------------------------------------------------------------- keeping it
  keep(): void {
    const r = this.result();
    const m = this.meta();
    const h = this.history();
    if (!r || !m || !h.length || !this.grownWith) return;
    this.kept.emit(savedOf(this.grownWith, r, h[h.length - 1], m));
    this.keptNow.set(true);
  }

  exportPy(): void {
    const s = this.grownWith ?? this.settings();
    if (!s || this.exporting()) return;
    this.exporting.set(true);
    this.error.set(null);
    this.api.growExport(requestOf(s, this.project())).subscribe({
      next: (res) => {
        this.exporting.set(false);
        download(res.filename, res.code);
      },
      error: (e: unknown) => {
        this.exporting.set(false);
        this.error.set(this.T().grow.exportFailed(this.why(e)));
      },
    });
  }
}

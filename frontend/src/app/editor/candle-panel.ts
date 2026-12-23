/**
 * Stage 30 — your table as price candles, in the editor's Data window: which columns hold the candles,
 * how a window is made (candles in it, the features of each, the period of SMA / EMA / RSI) and what it
 * learns about the candle a few steps ahead — its direction or its return; whether the network's Input
 * and outputs fit; the facts and warnings of the backend; and the candle chart: the parts of the split in
 * time behind the candles, the window under the pointer with the candle its label looks at, every
 * window's label, and — after training — where the network was right or wrong over the held-out period.
 * A learning and research example: it says so first.
 */
import { DecimalPipe } from '@angular/common';
import { Component, computed, input, model, output, signal } from '@angular/core';

import {
  CANDLE_FEATURES,
  CANDLE_ROLES,
  HORIZONS,
  LOOKBACKS,
  PERIODS,
  THRESHOLDS,
  ZOOMS,
  candleChart,
  candleOutputs,
  momentText,
  partBands,
  predictionCounts,
  predictionMarks,
  stepParts,
  viewRange,
  windowAt,
  windowBox,
  windowWidth,
  withValue,
  type CandleRole,
} from '../core/candles';
import type { CandleFeature, CandleInfo, CandlePredictions, CandleSettings } from '../core/graph.models';
import type { Dict } from '../core/i18n';
import type { NetInfo } from '../core/mapping';
import type { GraphFix } from './data-sheet';
import { HelpLink } from './help-link';

/** the chart's own units: its width and height (it is stretched to the window) */
const W = 900;
const H = 230;
const PART_KEYS = ['train', 'val', 'test', 'gap'] as const;

@Component({
  selector: 'mlc-candle-panel',
  standalone: true,
  imports: [DecimalPipe, HelpLink],
  templateUrl: './candle-panel.html',
  styleUrls: ['./candle-panel.scss'],
})
export class CandlePanel {
  readonly T = input.required<Dict>();
  readonly lang = input<string>('en');
  /** what the backend made of the table (null: not yet, or it cannot) */
  readonly info = input<CandleInfo | null>(null);
  readonly settings = model.required<CandleSettings>();
  /** the table's columns, to choose from */
  readonly columns = input<string[]>([]);
  readonly hasTable = input(false);
  /** the network: its Input's width and its outputs */
  readonly net = input<NetInfo | null>(null);
  /** the period's predictions of the run trained last, while they are being made, and why they could not be */
  readonly pred = input<CandlePredictions | null>(null);
  readonly predBusy = input(false);
  readonly predError = input<string | null>(null);
  /** a run trained on these candles exists */
  readonly canPredict = input(false);
  /** a fix of the graph (the Input's shape, the last layer's outputs) */
  readonly graphFix = output<GraphFix>();
  readonly predict = output<void>();

  readonly W = W;
  readonly H = H;
  readonly ROLES = CANDLE_ROLES;
  readonly FEATURES = CANDLE_FEATURES;
  readonly ZOOMS = ZOOMS;
  readonly loc = computed(() => (this.lang() === 'ru' ? 'ru' : 'en-US'));

  // ------------------------------------------------------------ the settings
  readonly lookbacks = computed(() => withValue(LOOKBACKS, this.settings().lookback));
  readonly periods = computed(() => withValue(PERIODS, this.settings().period));
  readonly horizons = computed(() => withValue(HORIZONS, this.settings().horizon));
  readonly thresholds = computed(() => withValue(THRESHOLDS, this.settings().threshold));

  set(change: Partial<CandleSettings>): void {
    this.settings.set({ ...this.settings(), ...change });
  }

  setRole(role: CandleRole, name: string): void {
    const next = { ...this.settings() };
    if (name) next[role] = name;
    else delete next[role];
    this.settings.set(next);
  }

  toggleFeature(f: CandleFeature): void {
    const have = this.settings().features;
    const want = have.includes(f) ? have.filter((x) => x !== f) : [...have, f];
    if (!want.length) return; // a window needs at least one feature
    this.set({ features: want }); // a new one goes last: the others keep their places in the window
  }

  pctText(v: number): string {
    return v.toLocaleString(this.loc(), { maximumFractionDigits: 2 });
  }

  // ------------------------------------------------------------ the network
  readonly width = computed(() => windowWidth(this.settings()));
  readonly inputOk = computed(() => {
    const w = this.net()?.inputWidth;
    return w == null || w === this.width();
  });
  readonly outputsWanted = computed(() => candleOutputs(this.settings()));
  readonly outputsOk = computed(() => {
    const have = this.net()?.outputWidth;
    if (have == null) return true;
    return this.settings().target === 'return' ? have === 1 : have >= this.outputsWanted();
  });

  fixInput(shape: number[]): void {
    const id = this.net()?.inputId;
    if (id) this.graphFix.emit({ node: id, param: 'shape', value: shape });
  }

  fixOutputs(): void {
    const layer = this.net()?.outputLayer;
    if (layer) this.graphFix.emit({ node: layer.node, param: layer.param, value: this.outputsWanted() });
  }

  // ------------------------------------------------------------ the facts
  readonly stepText = computed(() => {
    const i = this.info();
    const p = i ? stepParts(i.step_ms) : null;
    return p ? this.T().candles.every(p[0], this.T().candles.units[p[1]]) : '';
  });

  readonly partRows = computed(() => {
    const i = this.info();
    if (!i) return [];
    const step = i.step_ms;
    return [0, 1, 2]
      .filter((p) => i.part_times[p])
      .map((p) => {
        const [from, to] = i.part_times[p]!;
        const counts = i.class_counts[p] ?? [];
        const n = counts.reduce((a, b) => a + b, 0);
        return {
          part: p,
          name: this.T().candles.parts[PART_KEYS[p]],
          span: this.T().candles.span(momentText(from, step, this.loc()), momentText(to, step, this.loc())),
          counts: i.classes
            ? i.classes.map((c, j) => `${c} ${(counts[j] ?? 0).toLocaleString(this.loc())}`).join(' · ')
            : this.T().candles.windowsN(n, n.toLocaleString(this.loc())),
        };
      });
  });

  // ------------------------------------------------------------ the chart
  readonly zoom = signal(120);
  /** the first candle in view (null: the newest ones, where the held-out period is) */
  readonly start = signal<number | null>(null);
  readonly showLabels = signal(true);
  /** the window end under the pointer */
  readonly hover = signal<number | null>(null);

  readonly count = computed(() => this.info()?.candles ?? 0);
  readonly maxStart = computed(() => Math.max(0, this.count() - this.zoom()));
  readonly range = computed(() => {
    const s = this.start();
    return viewRange(this.count(), s === null ? this.maxStart() : s, this.zoom());
  });
  readonly chart = computed(() => {
    const i = this.info();
    return i ? candleChart(i, this.range(), W, H) : null;
  });
  readonly bands = computed(() => {
    const i = this.info();
    return i ? partBands(i.window_parts, this.range(), W) : [];
  });
  /** every window's label on its last candle: up at the top, down at the bottom, flat in the middle */
  readonly labelMarks = computed(() => {
    const i = this.info();
    const ch = this.chart();
    if (!i || !ch || !i.classes) return [];
    const top = i.classes.length - 1;
    return ch.bars
      .filter((b) => i.targets[b.k] !== null && i.window_parts[b.k] >= 0)
      .map((b) => {
        const cls = i.targets[b.k] as number;
        return { k: b.k, x: b.x - ch.slot / 2, w: ch.slot, cls: cls === 0 ? 'down' : cls === top ? 'up' : 'flat' };
      });
  });
  readonly marks = computed(() => {
    const p = this.pred();
    return p && this.info() ? predictionMarks(p, this.range(), W) : [];
  });
  readonly box = computed(() => {
    const k = this.hover();
    return k === null ? null : windowBox(k, this.settings(), this.range(), W);
  });
  readonly hoverText = computed(() => {
    const k = this.hover();
    const i = this.info();
    if (k === null || !i) return '';
    const when = momentText(i.t[k], i.step_ms, this.loc());
    const y = i.targets[k];
    const label =
      y === null
        ? this.T().candles.unknownLabel
        : i.classes
          ? (i.classes[y] ?? String(y))
          : this.T().candles.retLabel(y.toLocaleString(this.loc(), { maximumFractionDigits: 3, signDisplay: 'always' }));
    return this.T().candles.hover(when, label, this.settings().horizon);
  });
  readonly firstMoment = computed(() => {
    const i = this.info();
    return i && this.range().end > this.range().start ? momentText(i.t[this.range().start], i.step_ms, this.loc()) : '';
  });
  readonly lastMoment = computed(() => {
    const i = this.info();
    return i && this.range().end > this.range().start ? momentText(i.t[this.range().end - 1], i.step_ms, this.loc()) : '';
  });

  setZoom(z: number): void {
    const r = this.range();
    this.zoom.set(z);
    if (this.start() !== null) this.start.set(Math.max(0, Math.round((r.start + r.end) / 2 - z / 2)));
  }

  pan(v: number): void {
    this.start.set(v >= this.maxStart() ? null : v);
  }

  hoverAt(ev: MouseEvent): void {
    const el = ev.currentTarget as Element | null;
    const i = this.info();
    if (!el || !i) return;
    const box = el.getBoundingClientRect();
    this.hover.set(box.width > 0 ? windowAt(i, this.range(), (ev.clientX - box.left) / box.width) : null);
  }

  // ------------------------------------------------------------ the predictions
  readonly matrix = computed(() => {
    const p = this.pred();
    return p ? predictionCounts(p) : null;
  });
}

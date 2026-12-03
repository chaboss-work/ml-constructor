// Stage 30 — price candles in the editor: the settings a project keeps, what a window needs of the network,
// and the candle chart's geometry (the candles in view, the parts behind them, the window under the pointer,
// the network's right and wrong answers over the held-out period).
// Run alone:  node node_modules/vitest/vitest.mjs run src/app/core/candles.spec.ts --globals --environment node
import { describe, expect, it } from 'vitest';

import {
  CANDLE_FEATURES,
  DEFAULT_CANDLES,
  candleChart,
  candleClassCount,
  candleOutputs,
  candleSettings,
  candleTableParts,
  momentText,
  partBands,
  predictionCounts,
  predictionMarks,
  sameCandles,
  stepParts,
  viewRange,
  windowAt,
  windowBox,
  windowWidth,
  withValue,
} from './candles';
import type { CandleInfo, CandlePredictions } from './graph.models';

/** five candles: up, down, a doji, up, down — every one a window's end but the last */
function info(over: Partial<CandleInfo> = {}): CandleInfo {
  return {
    columns: { time: 'time', clock: null, open: 'open', high: 'high', low: 'low', close: 'close', volume: 'volume' },
    candles: 5,
    bad: 0,
    dupes: 0,
    unsorted: false,
    step_ms: 3_600_000,
    gaps: 0,
    longest_gap: 0,
    gap_list: [],
    order: [4, 3, 2, 1, 0],
    targets: [1, 0, 1, 0, null],
    window_parts: [0, 3, 1, 2, -1],
    windows: 4,
    used: 4,
    gap_windows: 0,
    purged: 1,
    features: ['ret'],
    classes: ['down', 'up'],
    class_counts: [[0, 1], [0, 1], [1, 0]],
    part_times: [],
    warnings: [],
    t: [0, 1, 2, 3, 4].map((i) => 1_704_067_200_000 + 3_600_000 * i),
    o: [10, 12, 11, 11, 14],
    h: [12.5, 12.2, 11.4, 14.5, 14.1],
    l: [9.5, 10.8, 10.6, 10.9, 12.9],
    c: [12, 11, 11, 14, 13],
    ...over,
  };
}

function pred(over: Partial<CandlePredictions> = {}): CandlePredictions {
  return { ok: true, run_id: 'r', part: 'test', ends: [0, 2, 3], actual: [1, 1, 0], predicted: [1, 0, 0], warnings: [],
           classes: ['down', 'up'], ...over };
}

describe('the candle settings', () => {
  it("start from the defaults and keep what a project set — within the backend's bounds", () => {
    expect(candleSettings(null)).toEqual({ ...DEFAULT_CANDLES });
    const s = candleSettings({ lookback: 1000, period: 1, horizon: 2.4, target: 'return', threshold: -3, skip_gaps: false,
                               loss: 'mae', features: ['rsi', 'nope', 'ret'], close: 'Close', time: '', open: 7 });
    expect(s).toEqual({ lookback: 512, period: 2, horizon: 2, target: 'return', threshold: 0, skip_gaps: false, loss: 'mae',
                        features: ['rsi', 'ret'], close: 'Close' }); // the project's order: the window's
    expect(candleSettings({ features: [] }).features).toEqual(DEFAULT_CANDLES.features);
    expect(candleSettings({ target: 'price', loss: 'huber', threshold: 0.5 })).toMatchObject({ target: 'direction', loss: 'mse', threshold: 0.5 });
  });

  it('are the same with a column left to be found or not given — but not with the features in another order', () => {
    const a = candleSettings({ features: ['rsi', 'ret'] });
    expect(sameCandles(a, { ...a, features: ['ret', 'rsi'] })).toBe(false); // another window: weights would not fit
    expect(sameCandles(a, { ...a, features: ['rsi', 'ret'] })).toBe(true);
    expect(candleSettings({ features: ['ret', 'ret', 'vol'] }).features).toEqual(['ret', 'vol']);
    expect(sameCandles(a, { ...a, close: null })).toBe(true);
    expect(sameCandles(a, { ...a, close: 'Close' })).toBe(false);
    expect(sameCandles({ ...DEFAULT_CANDLES }, candleSettings({}))).toBe(true);
    expect(sameCandles(a, { ...a, horizon: 2 })).toBe(false);
  });

  it('tell what a window needs of the network: lookback × features numbers in, a score per class (or one number) out', () => {
    expect(windowWidth({ ...DEFAULT_CANDLES })).toBe(32 * 4);
    expect(candleClassCount({ ...DEFAULT_CANDLES })).toBe(2);
    expect(candleClassCount({ ...DEFAULT_CANDLES, threshold: 0.2 })).toBe(3);
    expect(candleClassCount({ ...DEFAULT_CANDLES, target: 'return' })).toBeNull();
    expect([candleOutputs({ ...DEFAULT_CANDLES }), candleOutputs({ ...DEFAULT_CANDLES, threshold: 1 }),
            candleOutputs({ ...DEFAULT_CANDLES, target: 'return' })]).toEqual([2, 3, 1]);
    expect(withValue([8, 16, 32], 20)).toEqual([8, 16, 20, 32]);
    expect(withValue([8, 16, 32], 16)).toEqual([8, 16, 32]);
    expect(CANDLE_FEATURES).toEqual(['ret', 'logp', 'vol', 'range', 'body', 'sma', 'ema', 'rsi', 'volat']);
  });

  it("give every table row its part — a window's end only; a row left out between the parts trains in none", () => {
    expect(candleTableParts(info(), 5)).toEqual([-1, 2, 1, -1, 0]);
    expect(candleTableParts(info({ order: [0, 1, 9, 2, 3] }), 4)).toEqual([0, -1, 2, -1]);
  });
});

describe('the candle chart', () => {
  it('shows a slice of the candles, kept inside the series', () => {
    expect(viewRange(1000, 990, 120)).toEqual({ start: 880, end: 1000 });
    expect(viewRange(1000, -5, 120)).toEqual({ start: 0, end: 120 });
    expect(viewRange(50, 10, 120)).toEqual({ start: 0, end: 50 });
    expect(viewRange(0, 0, 120)).toEqual({ start: 0, end: 0 });
  });

  it('draws each candle in its slot: higher prices higher up, a doji still a line, up and down told apart', () => {
    const ch = candleChart(info(), { start: 0, end: 5 }, 500, 200);
    expect(ch.slot).toBe(100);
    expect(ch.min).toBe(9.5);
    expect(ch.max).toBe(14.5);
    expect(ch.bars.map((b) => b.x)).toEqual([50, 150, 250, 350, 450]);
    expect(ch.bars.map((b) => b.up)).toEqual([true, false, true, true, false]);
    expect(ch.y(14.5)).toBeLessThan(ch.y(9.5));
    expect(ch.y(9.5)).toBeLessThan(200);
    expect(ch.y(14.5)).toBeGreaterThan(0); // a little room above and below
    const doji = ch.bars[2];
    expect(doji.bottom - doji.top).toBe(1);
    for (const b of ch.bars) expect(b.hi <= b.top && b.top < b.bottom && b.bottom <= b.lo + 1e-9).toBe(true);
    expect(candleChart(info(), { start: 3, end: 5 }, 200, 100).bars.map((b) => b.k)).toEqual([3, 4]);
    const flat = candleChart(info({ o: [5, 5, 5, 5, 5], h: [5, 5, 5, 5, 5], l: [5, 5, 5, 5, 5], c: [5, 5, 5, 5, 5] }), { start: 0, end: 5 }, 100, 100);
    expect(Number.isFinite(flat.y(5))).toBe(true);
  });

  it('puts the parts of the split behind the candles, a run of one part as one band', () => {
    expect(partBands([0, 0, 0, 3, 1, 1, 3, 2, 2, -1], { start: 0, end: 10 }, 100)).toEqual([
      { part: 0, x: 0, w: 30 }, { part: 3, x: 30, w: 10 }, { part: 1, x: 40, w: 20 }, { part: 3, x: 60, w: 10 },
      { part: 2, x: 70, w: 20 },
    ]);
    expect(partBands([-1, 0, 0, 1], { start: 2, end: 4 }, 40)).toEqual([{ part: 0, x: 0, w: 20 }, { part: 1, x: 20, w: 20 }]);
  });

  it('shows the window under the pointer: the candles it reads and the candle its label looks at', () => {
    const s = { ...DEFAULT_CANDLES, lookback: 3, horizon: 2 };
    expect(windowBox(5, s, { start: 0, end: 10 }, 100)).toEqual({ x: 30, w: 30, labelX: 75 });
    expect(windowBox(1, s, { start: 0, end: 10 }, 100)).toEqual({ x: 0, w: 20, labelX: 35 }); // cut at the view's edge
    expect(windowBox(8, s, { start: 0, end: 10 }, 100).labelX).toBeNull(); // the label is past the view
    expect(windowAt(info(), { start: 0, end: 5 }, 0.05)).toBe(0);
    expect(windowAt(info(), { start: 0, end: 5 }, 0.5)).toBe(2);
    expect(windowAt(info(), { start: 0, end: 5 }, 0.95)).toBeNull(); // no window ends at the last candle
    expect(windowAt(info(), { start: 0, end: 5 }, 1)).toBeNull();
    expect(windowAt(info(), { start: 0, end: 0 }, 0.5)).toBeNull();
  });

  it("marks where the network was right and wrong over the held-out period — a return by the sign", () => {
    expect(predictionMarks(pred(), { start: 0, end: 5 }, 500)).toEqual([
      { k: 0, x: 50, right: true, predicted: 1, actual: 1 },
      { k: 2, x: 250, right: false, predicted: 0, actual: 1 },
      { k: 3, x: 350, right: true, predicted: 0, actual: 0 },
    ]);
    expect(predictionMarks(pred(), { start: 2, end: 3 }, 100).map((m) => m.k)).toEqual([2]);
    const ret = pred({ classes: null, actual: [0.4, -0.2, 0.1], predicted: [0.1, 0.3, -0.5] });
    expect(predictionMarks(ret, { start: 0, end: 5 }, 500).map((m) => m.right)).toEqual([true, false, false]);
    expect(predictionCounts(pred())).toEqual([[1, 0], [1, 1]]);
    expect(predictionCounts(ret)).toBeNull();
  });

  it('writes a moment as people read it — a day, or a day and a time — and the usual step in whole units', () => {
    const ms = Date.UTC(2024, 0, 5, 10, 30);
    expect(momentText(ms, 3_600_000, 'en-GB')).toBe('05/01/2024 10:30');
    expect(momentText(ms, 86_400_000, 'ru-RU')).toBe('05.01.2024');
    expect(momentText(Number.NaN, 1, 'en-GB')).toBe('');
    expect(stepParts(60_000)).toEqual([1, 'min']);
    expect(stepParts(15 * 60_000)).toEqual([15, 'min']);
    expect(stepParts(3_600_000)).toEqual([1, 'h']);
    expect(stepParts(4 * 3_600_000)).toEqual([4, 'h']);
    expect(stepParts(86_400_000)).toEqual([1, 'd']);
    expect(stepParts(7 * 86_400_000)).toEqual([1, 'w']);
    expect(stepParts(10 * 86_400_000)).toEqual([10, 'd']);
    expect(stepParts(0)).toBeNull();
  });
});

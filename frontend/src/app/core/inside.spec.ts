// Stage 26 — inside the model: the page's side (the matrix's shading, histogram bars, the gradients' line).
import { describe, expect, it } from 'vitest';

import type { GradWarning } from './graph.models';
import { abbr, barHeights, cellShades, layerWarning, logPoints, rowShares, sci, shapeText, snapshotIndex, wrapIndex } from './inside';

describe('the confusion matrix', () => {
  it('shades each cell by its share of the row (how often this right class got this answer)', () => {
    expect(rowShares([[8, 2], [1, 3]])).toEqual([[0.8, 0.2], [0.25, 0.75]]);
    expect(rowShares([[0, 0], [5, 0]])).toEqual([[0, 0], [1, 0]]); // a class with no rows: nothing to shade
  });

  it('colours the mistakes relative to the most frequent confusion, so even rare ones show', () => {
    // a good network: 2 % and 1 % mistakes — the worse is fully coloured, the other half as much
    expect(cellShades([[98, 2, 0], [1, 99, 0], [0, 0, 50]])).toEqual([[0.98, 1, 0], [0.5, 0.99, 0], [0, 0, 1]]);
    expect(cellShades([[5, 0], [0, 5]])).toEqual([[1, 0], [0, 1]]); // no mistakes: nothing red
  });

  it('shortens long class names for the matrix’s narrow columns', () => {
    expect(abbr('airplane')).toBe('airp');
    expect(abbr('самолёт')).toBe('само');
    expect(abbr('7')).toBe('7');
    expect(abbr('cat')).toBe('cat');
  });
});

describe('histograms', () => {
  it('draws bars as heights from 0 to 1, the tallest 1', () => {
    expect(barHeights({ lo: -1, hi: 1, counts: [2, 8, 4, 0] })).toEqual([0.25, 1, 0.5, 0]);
    expect(barHeights({ lo: 0, hi: 0, counts: [0, 0] })).toEqual([0, 0]);
    expect(barHeights(null)).toEqual([]);
  });

  it('draws the gradients’ typical size on a log scale, skipping the epochs with none', () => {
    // 1e-12 at the bottom, 1e2 at the top of a 140 × 14 box; epoch 0 has no gradients yet
    expect(logPoints([null, 1e-12, 1e2], 140, 14)).toBe('70,14 140,0');
    expect(logPoints([1e-5], 100, 14)).toBe('50,7'); // one point: in the middle
    expect(logPoints([1e-20, 1e9], 10, 10)).toBe('0,10 10,0'); // beyond the range: at its edges
    expect(logPoints([0, NaN, -1], 10, 10)).toBe('');
  });

  it('writes very small and very big sizes in short scientific notation', () => {
    expect(sci(0.0031)).toBe('3.1e-3');
    expect(sci(0.0031, ',')).toBe('3,1e-3');
    expect(sci(7.2e-9)).toBe('7.2e-9');
    expect(sci(9.96e-4)).toBe('1e-3'); // rounding up to the next power of ten
    expect(sci(0.25)).toBe('0.25');
    expect(sci(782.49)).toBe('780');
    expect(sci(4.8e9)).toBe('4.8e9');
    expect(sci(0)).toBe('0');
    expect(sci(null)).toBe('—');
  });
});

describe('layers and examples', () => {
  const warnings: GradWarning[] = [
    { kind: 'vanishing', ids: ['fc0', 'fc1'], epoch: 4, value: 2e-7, text: '' },
    { kind: 'exploding', ids: ['head'], epoch: 1, text: '' },
  ];

  it('says which warning names a layer', () => {
    expect(layerWarning('fc1', warnings)).toBe('vanishing');
    expect(layerWarning('head', warnings)).toBe('exploding');
    expect(layerWarning('fc2', warnings)).toBeNull();
    expect(layerWarning('fc0', undefined)).toBeNull();
  });

  it('steps through the examples round and round', () => {
    expect(wrapIndex(0, -1, 60)).toBe(59);
    expect(wrapIndex(59, 1, 60)).toBe(0);
    expect(wrapIndex(10, 1, 60)).toBe(11);
    expect(wrapIndex(3, 1, 0)).toBe(0);
  });

  it('shows the snapshot the slider chose, the last one by default', () => {
    expect(snapshotIndex(5, null)).toBe(4);
    expect(snapshotIndex(5, 2)).toBe(2);
    expect(snapshotIndex(5, 9)).toBe(4);
    expect(snapshotIndex(5, -3)).toBe(0);
    expect(snapshotIndex(0, null)).toBe(0);
  });

  it('writes a shape the way the page does', () => {
    expect(shapeText([16, 28, 28])).toBe('16×28×28');
  });
});

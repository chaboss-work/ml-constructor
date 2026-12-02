// Stage 25 — try the model: the page's side (pixels to rows, rows typed by hand, the classes' order).
import { describe, expect, it } from 'vitest';

import { byProbability, fitSide, grayRows, inputShapeOf, parseRow, parseTableRow, previewRgba, readsPictures, rgbPlanes, tableRowText } from './predict';

/** RGBA for a w × h picture from a function of (x, y) -> [r, g, b]. */
function rgba(w: number, h: number, f: (x: number, y: number) => [number, number, number]): Uint8ClampedArray {
  const d = new Uint8ClampedArray(w * h * 4);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const [r, g, b] = f(x, y);
      d.set([r, g, b, 255], (y * w + x) * 4);
    }
  }
  return d;
}

describe('pixels to rows', () => {
  it('averages blocks of the canvas into rows of brightness', () => {
    const d = rgba(4, 4, (x) => (x < 2 ? [255, 255, 255] : [0, 0, 0]));
    expect(grayRows(d, 4, 4, 2)).toEqual([
      [255, 0],
      [255, 0],
    ]);
    const half = rgba(2, 2, (x, y) => (x === 0 && y === 0 ? [255, 255, 255] : [0, 0, 0]));
    expect(grayRows(half, 2, 2, 2)).toEqual([[64]]); // one white pixel of four
    expect(grayRows(rgba(1, 1, () => [255, 0, 0]), 1, 1)).toEqual([[76]]); // brightness, not the red channel
  });

  it('keeps a colour picture as three planes', () => {
    const d = rgba(2, 1, (x) => (x ? [1, 2, 3] : [4, 5, 6]));
    expect(rgbPlanes(d, 2, 1)).toEqual([[[4, 1]], [[5, 2]], [[6, 3]]]);
  });

  it('brings a photo to at most 128 pixels a side, in proportion', () => {
    expect(fitSide(1024, 512)).toEqual({ width: 128, height: 64 });
    expect(fitSide(50, 40)).toEqual({ width: 50, height: 40 });
  });
});

describe('the rest of Try it', () => {
  it('reads a row typed by hand, and refuses a word in it', () => {
    expect(parseRow('1, 2.5;-3  4e1')).toEqual([1, 2.5, -3, 40]);
    expect(parseRow('1, two, 3')).toBeNull();
    expect(parseRow('   ')).toBeNull();
  });

  it('reads a row of your table as typed: by ";", else tabs, else commas (Stage 28)', () => {
    expect(parseTableRow('5,1; 3.5 ;setosa; ')).toEqual(['5,1', '3.5', 'setosa', null]);
    expect(parseTableRow('1\t2,5\tred')).toEqual(['1', '2,5', 'red']);
    expect(parseTableRow('1, 2, blue')).toEqual(['1', '2', 'blue']);
    expect(parseTableRow('  ')).toBeNull();
    expect(tableRowText([5.1, null, 'setosa', undefined])).toBe('5.1; ; setosa; ');
    expect(parseTableRow(tableRowText([5.1, null, 'setosa']))).toEqual(['5.1', null, 'setosa']);
  });

  it('orders the classes by probability, ties by class (the order of the top 3)', () => {
    expect(byProbability([0.1, 0.6, 0.1, 0.2])).toEqual([1, 3, 0, 2]);
  });

  it('draws for a picture network, takes a row otherwise', () => {
    expect(readsPictures([1, 28, 28])).toBe(true);
    expect(readsPictures([3, 32, 32])).toBe(true);
    expect(readsPictures([64])).toBe(false);
    expect(readsPictures([16, 64])).toBe(false);
    expect(inputShapeOf({ nodes: [{ type: 'Linear', params: {} }, { type: 'Input', params: { shape: [1, 28, 28] } }] })).toEqual([1, 28, 28]);
  });

  it('shows what the network saw: a gray picture, and a colour one', () => {
    const gray = previewRgba([[[0, 1]]])!;
    expect([gray.width, gray.height, ...gray.data]).toEqual([2, 1, 0, 0, 0, 255, 255, 255, 255, 255]);
    const colour = previewRgba([[[1]], [[0.5]], [[0]]])!;
    expect([...colour.data]).toEqual([255, 128, 0, 255]);
    expect(previewRgba(null)).toBeNull();
  });
});

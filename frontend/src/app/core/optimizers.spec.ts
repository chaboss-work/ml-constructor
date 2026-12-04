import { describe, expect, it } from 'vitest';

import type { OptimizerInfo } from './graph.models';
import {
  DECAY_CHOICES,
  DEFAULT_OPTIMIZER,
  HINT_GAP,
  HINT_W,
  decayOf,
  groupOptimizers,
  hintLines,
  hintPlace,
  lrFarFrom,
  optimizerOf,
  plainDoc,
  withDecay,
  withOptimizer,
} from './optimizers';

const opt = (id: string, family: OptimizerInfo['family'], lr: number, decay = 0, takes = true): OptimizerInfo => ({
  id,
  name: id,
  torch: id,
  family,
  lr,
  decay,
  takes_decay: takes,
  summary: `${id} summary`,
  pros: `${id} pros`,
  best_for: `${id} best`,
  watch: `${id} watch`,
});
const LIST = [
  opt('sgd', 'sgd', 0.05),
  opt('momentum', 'sgd', 0.01),
  opt('adam', 'adam', 1e-3),
  opt('adamw', 'adam', 1e-3, 0.01),
  opt('rmsprop', 'adaptive', 1e-3),
  opt('rprop', 'full', 1e-2, 0, false),
  opt('lbfgs', 'full', 1, 0, false),
];
const by = (id: string) => LIST.find((o) => o.id === id)!;

describe('optimizers (Stage 31 addition)', () => {
  it('groups by family, the Adam family first, keeping the backend order inside', () => {
    const g = groupOptimizers(LIST);
    expect(g.map((x) => x.family)).toEqual(['adam', 'sgd', 'adaptive', 'full']);
    expect(g[0].items.map((o) => o.id)).toEqual(['adam', 'adamw']);
    expect(g[1].items.map((o) => o.id)).toEqual(['sgd', 'momentum']);
    expect(groupOptimizers([by('rmsprop')]).map((x) => x.family)).toEqual(['adaptive']); // empty families left out
  });

  it('reads the optimizer a project names, the backend default when none', () => {
    expect(optimizerOf({})).toBe(DEFAULT_OPTIMIZER);
    expect(optimizerOf({ optimizer: '' })).toBe('adam');
    expect(optimizerOf({ optimizer: 'lbfgs' })).toBe('lbfgs');
    expect(optimizerOf({ optimizer: 3 })).toBe('adam');
  });

  it('the weight decay: the one set, else the optimizer default; none for Rprop and L-BFGS', () => {
    expect(decayOf({}, by('adamw'))).toBe(0.01);
    expect(decayOf({}, by('adam'))).toBe(0);
    expect(decayOf({ weight_decay: 0 }, by('adamw'))).toBe(0); // a 0 set is a 0, not the default
    expect(decayOf({ weight_decay: 0.05 }, by('adam'))).toBe(0.05);
    expect(decayOf({ weight_decay: 0.05 }, by('lbfgs'))).toBe(0);
    expect(decayOf({ weight_decay: -1 }, by('adamw'))).toBe(0.01);
    expect(decayOf({ weight_decay: 'x' }, null)).toBe(0);
  });

  it('choosing an optimizer resets the weight decay to its own; setting the default writes nothing', () => {
    const extra = { seed: 3, optimizer: 'adamw', weight_decay: 0.1 };
    expect(withOptimizer(extra, by('sgd'))).toEqual({ seed: 3, optimizer: 'sgd' });
    expect(extra.weight_decay).toBe(0.1); // the old settings stay as they were
    expect(withDecay({ optimizer: 'adamw' }, by('adamw'), 0.05)).toEqual({ optimizer: 'adamw', weight_decay: 0.05 });
    expect(withDecay({ optimizer: 'adamw', weight_decay: 0.05 }, by('adamw'), 0.01)).toEqual({ optimizer: 'adamw' });
    expect(withDecay({ optimizer: 'adamw' }, by('adamw'), 0)).toEqual({ optimizer: 'adamw', weight_decay: 0 });
    expect(withDecay({ optimizer: 'lbfgs', weight_decay: 0.1 }, by('lbfgs'), 0.1)).toEqual({ optimizer: 'lbfgs' });
    expect(withDecay({}, by('adam'), Number.NaN)).toEqual({});
    expect(DECAY_CHOICES).toContain(0.01);
    expect(DECAY_CHOICES[0]).toBe(0);
  });

  it('says when the learning rate is more than ten times away from the usual one', () => {
    expect(lrFarFrom(0.001, 1)).toBe(true);
    expect(lrFarFrom(0.05, 1)).toBe(true);
    expect(lrFarFrom(0.1, 1)).toBe(false); // ten times exactly: no advice
    expect(lrFarFrom(0.5, 1)).toBe(false);
    expect(lrFarFrom(0.01, 0.001)).toBe(false); // the app's default with Adam
    expect(lrFarFrom(0.02, 0.001)).toBe(true);
    expect(lrFarFrom(0.005, 0.001)).toBe(false);
    expect(lrFarFrom(0, 0.001)).toBe(false);
  });

  it('drops the docstring code marks from a description', () => {
    expect(plainDoc('Linear layer. ``in_features`` comes from the shape.')).toBe('Linear layer. in_features comes from the shape.');
    expect(plainDoc('``p`` and ``dim``')).toBe('p and dim');
    expect(plainDoc('a `b` c')).toBe('a `b` c');
    expect(plainDoc(null)).toBe('');
  });

  it('places the card to the right of the item, to its left without room, upwards near the foot', () => {
    const item = { left: 10, right: 210, top: 100, bottom: 130 };
    expect(hintPlace(item, 1400, 900)).toEqual({ left: 210 + HINT_GAP, top: 100, bottom: null });
    const atRight = { left: 1100, right: 1380, top: 100, bottom: 130 };
    expect(hintPlace(atRight, 1400, 900)).toEqual({ left: 1100 - HINT_GAP - HINT_W, top: 100, bottom: null });
    const low = { left: 10, right: 210, top: 800, bottom: 830 };
    expect(hintPlace(low, 1400, 900)).toEqual({ left: 218, top: null, bottom: 70 });
    const narrow = { left: 20, right: 200, top: 10, bottom: 40 };
    expect(hintPlace(narrow, 360, 700).left).toBe(HINT_GAP); // no room either side: kept on screen
    expect(hintPlace({ left: 10, right: 210, top: -40, bottom: -10 }, 1400, 900).top).toBe(HINT_GAP);
  });

  it('keeps only the lines with something to say', () => {
    expect(hintLines([{ label: '', text: 'a' }, { label: 'b', text: ' ' }, { label: 'c', text: '' }, { label: 'd', text: 'x' }]))
      .toEqual([{ label: '', text: 'a' }, { label: 'd', text: 'x' }]);
  });
});

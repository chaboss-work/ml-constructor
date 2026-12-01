// Unit tests for undo / redo (Stage 23).
// Run alone:  node node_modules/vitest/vitest.mjs run src/app/core/history.spec.ts --globals --environment node
import { History } from './history';

const h = () => new History<{ v: number }>((s) => JSON.stringify(s), 3);

describe('History', () => {
  it('steps back and forward through the recorded states', () => {
    const hist = h();
    hist.reset({ v: 0 });
    expect(hist.canUndo).toBe(false);
    hist.record({ v: 1 });
    hist.record({ v: 2 });
    expect(hist.depth).toBe(2);
    expect(hist.undo()).toEqual({ v: 1 });
    expect(hist.undo()).toEqual({ v: 0 });
    expect(hist.undo()).toBeNull(); // nothing before the start
    expect(hist.redo()).toEqual({ v: 1 });
    expect(hist.redo()).toEqual({ v: 2 });
    expect(hist.redo()).toBeNull();
  });

  it('a new edit after undo drops the redo branch', () => {
    const hist = h();
    hist.reset({ v: 0 });
    hist.record({ v: 1 });
    hist.undo();
    expect(hist.canRedo).toBe(true);
    hist.record({ v: 5 });
    expect(hist.canRedo).toBe(false);
    expect(hist.undo()).toEqual({ v: 0 });
  });

  it('an unchanged state is not a step', () => {
    const hist = h();
    hist.reset({ v: 0 });
    expect(hist.record({ v: 0 })).toBe(false);
    expect(hist.record({ v: 1 })).toBe(true);
    expect(hist.record({ v: 1 })).toBe(false);
    expect(hist.depth).toBe(1);
    expect(hist.isCurrent({ v: 1 })).toBe(true);
  });

  it('keeps only the last steps', () => {
    const hist = h(); // limit 3
    hist.reset({ v: 0 });
    for (let i = 1; i <= 10; i++) hist.record({ v: i });
    expect(hist.depth).toBe(3);
    hist.undo();
    hist.undo();
    expect(hist.undo()).toEqual({ v: 7 });
    expect(hist.undo()).toBeNull();
  });

  it('reset starts over', () => {
    const hist = h();
    hist.reset({ v: 0 });
    hist.record({ v: 1 });
    hist.reset({ v: 9 });
    expect(hist.canUndo).toBe(false);
    expect(hist.canRedo).toBe(false);
  });
});

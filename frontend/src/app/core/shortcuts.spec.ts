// Unit tests for the keyboard (Stage 23).
// Run alone:  node node_modules/vitest/vitest.mjs run src/app/core/shortcuts.spec.ts --globals --environment node
import { SHORTCUTS, cheatSheet, matchShortcut, worksWhileTyping } from './shortcuts';

const press = (code: string, mods: { ctrl?: boolean; shift?: boolean; alt?: boolean; meta?: boolean } = {}, key = '') =>
  matchShortcut({ code, key, ctrlKey: mods.ctrl, shiftKey: mods.shift, altKey: mods.alt, metaKey: mods.meta })?.action ??
  null;

describe('shortcuts', () => {
  it('match by the physical key, so a Russian layout works too', () => {
    // in a Russian layout Ctrl+Z types "я": the code is still KeyZ
    expect(matchShortcut({ code: 'KeyZ', key: 'я', ctrlKey: true })?.action).toBe('undo');
    expect(press('KeyZ', { ctrl: true, shift: true })).toBe('redo');
    expect(press('KeyY', { ctrl: true })).toBe('redo');
    expect(press('KeyC', { ctrl: true })).toBe('copy');
    expect(press('KeyV', { meta: true })).toBe('paste'); // ⌘ on a Mac
    expect(press('KeyD', { ctrl: true })).toBe('duplicate');
    expect(press('KeyG', { ctrl: true })).toBe('wrap');
    expect(press('KeyB', { ctrl: true })).toBe('disable');
  });

  it('tell Ctrl and Shift apart, and never fire with Alt', () => {
    expect(press('KeyF')).toBe('fit');
    expect(press('KeyF', { ctrl: true })).toBe('search');
    expect(press('Slash')).toBe('search');
    expect(press('Slash', { shift: true })).toBe('cheatsheet');
    expect(press('KeyZ')).toBeNull(); // a plain "z" is typing, not undo
    expect(press('KeyZ', { ctrl: true, alt: true })).toBeNull();
  });

  it('name keys like Delete and the arrows by what they are', () => {
    expect(matchShortcut({ key: 'Delete', code: 'Delete' })?.action).toBe('delete');
    expect(matchShortcut({ key: 'Backspace', code: 'Backspace' })?.action).toBe('delete');
    expect(matchShortcut({ key: 'Escape', code: 'Escape' })?.action).toBe('escape');
    expect(matchShortcut({ key: 'ArrowLeft', code: 'ArrowLeft', shiftKey: true })?.action).toBe('nudgeLeft');
  });

  it('only saving and Esc work while typing in a field', () => {
    expect(worksWhileTyping('save')).toBe(true);
    expect(worksWhileTyping('escape')).toBe(true);
    expect(worksWhileTyping('delete')).toBe(false);
    expect(worksWhileTyping('undo')).toBe(false); // the field's own undo wins
  });

  it('have no two shortcuts on the same keys', () => {
    const seen = new Set<string>();
    for (const s of SHORTCUTS) {
      const k = `${s.code ?? s.key}|${!!s.ctrl}|${!!s.shift}`;
      expect(seen.has(k), k).toBe(false);
      seen.add(k);
    }
  });

  it('list every action on the cheat sheet once', () => {
    const listed = cheatSheet().flatMap((g) => g.items.map((s) => s.action));
    const actions = new Set(SHORTCUTS.map((s) => s.action));
    for (const a of actions) {
      if (a.startsWith('nudge') && a !== 'nudgeLeft') continue; // the arrows share one line
      expect(listed.filter((x) => x === a).length, a).toBe(1);
    }
  });
});

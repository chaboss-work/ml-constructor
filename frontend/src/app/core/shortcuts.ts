/**
 * Stage 23 — the keyboard: every shortcut in one table, which the editor obeys and the
 * cheat sheet ("?") lists. Letters match by the physical key (`code`), so they work in any
 * keyboard layout (a Russian one too); Ctrl also means ⌘ on a Mac.
 */

export type Action =
  | 'undo'
  | 'redo'
  | 'copy'
  | 'cut'
  | 'paste'
  | 'duplicate'
  | 'selectAll'
  | 'delete'
  | 'escape'
  | 'wrap'
  | 'disable'
  | 'fit'
  | 'layout'
  | 'search'
  | 'cheatsheet'
  | 'save'
  | 'zoomIn'
  | 'zoomOut'
  | 'nudgeLeft'
  | 'nudgeRight'
  | 'nudgeUp'
  | 'nudgeDown';

export interface Shortcut {
  action: Action;
  /** how the cheat sheet writes it */
  keys: string;
  label: string;
  group: 'Edit' | 'Select' | 'Layers' | 'View' | 'Project';
  /** the physical key (KeyboardEvent.code) — or `key` for keys named by what they type */
  code?: string;
  key?: string;
  ctrl?: boolean;
  shift?: boolean;
  /** a second way to press the same thing: not listed again on the cheat sheet */
  alias?: boolean;
}

export const SHORTCUTS: readonly Shortcut[] = [
  { action: 'undo', keys: 'Ctrl+Z', label: 'Undo', group: 'Edit', code: 'KeyZ', ctrl: true },
  { action: 'redo', keys: 'Ctrl+Shift+Z', label: 'Redo', group: 'Edit', code: 'KeyZ', ctrl: true, shift: true },
  { action: 'redo', keys: 'Ctrl+Y', label: 'Redo', group: 'Edit', code: 'KeyY', ctrl: true, alias: true },
  { action: 'copy', keys: 'Ctrl+C', label: 'Copy', group: 'Edit', code: 'KeyC', ctrl: true },
  { action: 'cut', keys: 'Ctrl+X', label: 'Cut', group: 'Edit', code: 'KeyX', ctrl: true },
  { action: 'paste', keys: 'Ctrl+V', label: 'Paste', group: 'Edit', code: 'KeyV', ctrl: true },
  { action: 'duplicate', keys: 'Ctrl+D', label: 'Duplicate', group: 'Edit', code: 'KeyD', ctrl: true },
  { action: 'delete', keys: 'Delete', label: 'Delete the selection', group: 'Edit', key: 'Delete' },
  { action: 'delete', keys: 'Backspace', label: 'Delete the selection', group: 'Edit', key: 'Backspace', alias: true },
  { action: 'selectAll', keys: 'Ctrl+A', label: 'Select everything', group: 'Select', code: 'KeyA', ctrl: true },
  { action: 'escape', keys: 'Esc', label: 'Clear the selection, close a menu', group: 'Select', key: 'Escape' },
  { action: 'nudgeLeft', keys: '←', label: 'Move the selection (Shift: by 1 px)', group: 'Select', key: 'ArrowLeft' },
  { action: 'nudgeRight', keys: '→', label: 'Move the selection', group: 'Select', key: 'ArrowRight', alias: true },
  { action: 'nudgeUp', keys: '↑', label: 'Move the selection', group: 'Select', key: 'ArrowUp', alias: true },
  { action: 'nudgeDown', keys: '↓', label: 'Move the selection', group: 'Select', key: 'ArrowDown', alias: true },
  { action: 'wrap', keys: 'Ctrl+G', label: 'Wrap the chosen chain in a Repeat block', group: 'Layers', code: 'KeyG', ctrl: true },
  { action: 'disable', keys: 'Ctrl+B', label: 'Switch a layer off / on (bypass)', group: 'Layers', code: 'KeyB', ctrl: true },
  { action: 'fit', keys: 'F', label: 'Fit the graph to the screen', group: 'View', code: 'KeyF' },
  { action: 'layout', keys: 'L', label: 'Arrange the graph neatly', group: 'View', code: 'KeyL' },
  { action: 'zoomIn', keys: '+', label: 'Zoom in', group: 'View', code: 'Equal' },
  { action: 'zoomOut', keys: '−', label: 'Zoom out', group: 'View', code: 'Minus' },
  { action: 'search', keys: 'Ctrl+F', label: 'Find a layer on the canvas', group: 'View', code: 'KeyF', ctrl: true },
  { action: 'search', keys: '/', label: 'Find a layer on the canvas', group: 'View', code: 'Slash', alias: true },
  { action: 'cheatsheet', keys: '?', label: 'These shortcuts', group: 'View', code: 'Slash', shift: true },
  { action: 'save', keys: 'Ctrl+S', label: 'Save the project', group: 'Project', code: 'KeyS', ctrl: true },
];

/** Which shortcut a key press is (null for none). Exact on Ctrl and Shift; Alt never matches. */
export function matchShortcut(ev: {
  code?: string;
  key?: string;
  ctrlKey?: boolean;
  metaKey?: boolean;
  shiftKey?: boolean;
  altKey?: boolean;
}): Shortcut | null {
  if (ev.altKey) return null;
  const ctrl = !!(ev.ctrlKey || ev.metaKey);
  for (const s of SHORTCUTS) {
    const keyMatch = s.code ? s.code === ev.code : s.key === ev.key;
    if (!keyMatch || !!s.ctrl !== ctrl) continue;
    // nudging takes Shift as "finer", so Shift is free there; elsewhere it must match
    if (s.action.startsWith('nudge') || !!s.shift === !!ev.shiftKey) return s;
  }
  return null;
}

/** Shortcuts that work while typing in a field (the rest would steal the field's keys). */
export function worksWhileTyping(a: Action): boolean {
  return a === 'save' || a === 'escape';
}

/** The cheat sheet: the shortcuts by group, each action once. */
export function cheatSheet(): { group: Shortcut['group']; items: Shortcut[] }[] {
  const groups: Shortcut['group'][] = ['Edit', 'Select', 'Layers', 'View', 'Project'];
  return groups.map((group) => ({ group, items: SHORTCUTS.filter((s) => s.group === group && !s.alias) }));
}

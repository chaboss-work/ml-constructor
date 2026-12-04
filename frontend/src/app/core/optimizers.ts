/**
 * Stage 31 (addition) — the optimizers in the training settings, and the hint card shown beside a layer or an
 * optimizer on hover.
 *
 * The optimizers and their texts come from the backend (`GET /optimizers`, in the page's language); the choice is
 * kept with the training settings the project carries (`optimizer`, `weight_decay`: null = the optimizer's own
 * default, 0.01 for AdamW, else 0).
 */
import type { OptimizerFamily, OptimizerInfo } from './graph.models';

/** the families in the order the list shows them: the Adam family first (the usual choice) */
export const OPT_FAMILIES: readonly OptimizerFamily[] = ['adam', 'sgd', 'adaptive', 'full'];
/** weight decay one click away */
export const DECAY_CHOICES: readonly number[] = [0, 1e-4, 1e-3, 0.01, 0.05, 0.1];
/** what the backend trains with when a project names none */
export const DEFAULT_OPTIMIZER = 'adam';

export interface OptimizerGroup {
  family: OptimizerFamily;
  items: OptimizerInfo[];
}

/** The list by family, in OPT_FAMILIES order, each family in the backend's order; empty families left out. */
export function groupOptimizers(list: readonly OptimizerInfo[]): OptimizerGroup[] {
  return OPT_FAMILIES.map((family) => ({ family, items: list.filter((o) => o.family === family) })).filter((g) => g.items.length);
}

/** The optimizer a project's training settings name (the backend's default when none). */
export function optimizerOf(extra: Record<string, unknown>): string {
  const id = extra['optimizer'];
  return typeof id === 'string' && id ? id : DEFAULT_OPTIMIZER;
}

/** The weight decay a run trains with: the one set, else the optimizer's own default (0 when it takes none). */
export function decayOf(extra: Record<string, unknown>, info: OptimizerInfo | null): number {
  if (info && !info.takes_decay) return 0;
  const v = extra['weight_decay'];
  return typeof v === 'number' && Number.isFinite(v) && v >= 0 ? v : info?.decay ?? 0;
}

/** The training settings after choosing `info`: its weight decay back to its own default. */
export function withOptimizer(extra: Record<string, unknown>, info: OptimizerInfo): Record<string, unknown> {
  const next: Record<string, unknown> = { ...extra, optimizer: info.id };
  delete next['weight_decay'];
  return next;
}

/** The training settings after setting the weight decay (the optimizer's own default is not written down). */
export function withDecay(extra: Record<string, unknown>, info: OptimizerInfo | null, value: number): Record<string, unknown> {
  const next: Record<string, unknown> = { ...extra };
  if (!info || !info.takes_decay || value === info.decay || !Number.isFinite(value) || value < 0) delete next['weight_decay'];
  else next['weight_decay'] = value;
  return next;
}

/** Far enough from an optimizer's usual learning rate (more than ten times either way) to say so: the app's
 * default 0.01 with Adam (0.001) is fine, 0.01 with L-BFGS (1) is not. */
export function lrFarFrom(lr: number, usual: number): boolean {
  return lr > 0 && usual > 0 && (lr > usual * 10 || lr < usual / 10);
}

/** A layer's description as it reads: the docstring's ``code`` marks dropped. */
export function plainDoc(doc: string | null | undefined): string {
  return (doc ?? '').replace(/``([^`]*)``/g, '$1');
}

// ------------------------------------------------------------------ the hint card

export interface HintLine {
  /** a heading ("Strengths", "When to take it"); empty: a plain paragraph */
  label: string;
  text: string;
}

export interface HintPlace {
  left: number;
  /** one of the two is set: the card hangs from `top`, or grows up from `bottom` near the screen's foot */
  top: number | null;
  bottom: number | null;
}

export interface HintCard {
  title: string;
  sub: string;
  lines: HintLine[];
  foot: string;
  place: HintPlace;
}

export const HINT_W = 320;
export const HINT_GAP = 8;

/** Where the card goes for an item at `r`: to its right, or to its left when the right has no room; hanging from
 * the item's top, or — in the lower part of the screen — growing up from its bottom. */
export function hintPlace(
  r: { left: number; right: number; top: number; bottom: number },
  vw: number,
  vh: number,
  w = HINT_W,
  gap = HINT_GAP,
): HintPlace {
  const right = r.right + gap + w <= vw - gap;
  const left = right ? r.right + gap : Math.max(gap, r.left - gap - w);
  const low = r.top > vh * 0.6;
  return {
    left: Math.round(left),
    top: low ? null : Math.round(Math.max(gap, r.top)),
    bottom: low ? Math.round(Math.max(gap, vh - r.bottom)) : null,
  };
}

/** The card's lines: the paragraphs and headings that have something to say. */
export function hintLines(lines: readonly HintLine[]): HintLine[] {
  return lines.filter((l) => !!l.text?.trim());
}

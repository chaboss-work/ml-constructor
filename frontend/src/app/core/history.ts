/**
 * Stage 23 — undo / redo. The editor records a snapshot of the work (the graph and the
 * training settings) after each edit settles; undo steps back through them, redo forward.
 * Snapshots are the editor's own immutable values (it never mutates a node in place), so
 * keeping them costs no copies; a key (the snapshot as JSON) tells a real change from none.
 * No Angular here — the editor drives it, the unit tests check it.
 */
export class History<T> {
  private past: { state: T; key: string }[] = [];
  private future: { state: T; key: string }[] = [];

  constructor(
    private readonly keyOf: (state: T) => string,
    private readonly limit = 100,
  ) {}

  /** Start over from this state (a project opened, a template loaded): nothing to undo. */
  reset(state: T): void {
    this.past = [{ state, key: this.keyOf(state) }];
    this.future = [];
  }

  /** Record the state after an edit. A state equal to the current one is not a step. */
  record(state: T): boolean {
    const key = this.keyOf(state);
    if (this.past.length && this.past[this.past.length - 1].key === key) return false;
    this.past.push({ state, key });
    if (this.past.length > this.limit + 1) this.past.splice(0, this.past.length - this.limit - 1);
    this.future = [];
    return true;
  }

  /** Step back: the state before the last edit (null when there is none). */
  undo(): T | null {
    if (this.past.length < 2) return null;
    this.future.push(this.past.pop()!);
    return this.past[this.past.length - 1].state;
  }

  /** Step forward again (null when nothing was undone). */
  redo(): T | null {
    const next = this.future.pop();
    if (!next) return null;
    this.past.push(next);
    return next.state;
  }

  /** Whether the current state is the one recorded last (nothing edited since). */
  isCurrent(state: T): boolean {
    return !!this.past.length && this.past[this.past.length - 1].key === this.keyOf(state);
  }

  get canUndo(): boolean {
    return this.past.length > 1;
  }

  get canRedo(): boolean {
    return this.future.length > 0;
  }

  /** How many steps back there are. */
  get depth(): number {
    return Math.max(0, this.past.length - 1);
  }
}

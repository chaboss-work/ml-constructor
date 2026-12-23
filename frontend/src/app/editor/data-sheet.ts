/**
 * Stage 27 — a dataset as a table, in the editor's Data window.
 *
 * Two sources, one view. Your data (`table`) lives here: it is read from a CSV / TSV / JSON file or
 * pasted, edited cell by cell, gets rows and columns added and deleted, is found in, filtered and
 * sorted, saved as CSV or JSON — every edit can be undone. A built-in dataset (`spec`) comes from
 * the backend a page at a time (POST /data/table) and is only looked at. Either way: the rows in
 * view are the only ones drawn (a table of 10 000 rows scrolls smoothly), pictures show as a grid,
 * numbers over time as a chart, every column with its statistics, and the split into training,
 * new data and the final test row by row.
 */
import {
  Component,
  ElementRef,
  computed,
  effect,
  inject,
  input,
  model,
  output,
  signal,
  untracked,
  viewChild,
} from '@angular/core';

import { ApiService } from '../core/api.service';
import type {
  ColumnMapping,
  ColumnStats,
  ColumnType,
  DataTable,
  MappedColumn,
  GalleryImage,
  GraphSpec,
  TableCell,
  TableRowOut,
  TableView,
} from '../core/graph.models';
import { History } from '../core/history';
import type { Dict } from '../core/i18n';
import { barHeights } from '../core/inside';
import {
  EDIT_TYPES,
  FILTER_OPS,
  MAX_ROWS,
  TOP_MAX,
  addColumn,
  addRow,
  chartLine,
  classesByPart,
  columnStats,
  columnValues,
  deleteColumn,
  deleteRows,
  fits,
  isMissing,
  moveColumn,
  parseCellInput,
  parseTable,
  partCounts,
  queryRows,
  renameColumn,
  setCell,
  setColumnType,
  timeValue,
  toCsv,
  toJson,
  windowOf,
  type FilterOp,
  type ParsedTable,
  type RowFilter,
} from '../core/table';
import {
  applyFix,
  checkWiring,
  defaultMapping,
  ENCODES,
  FILLS,
  renameInWiring,
  SCALES,
  setColumnWiring,
  type NetInfo,
  type WiringFix,
  type WiringIssue,
  unwire,
  wireInput,
  wireTarget,
  wiringFits,
  wiringFixText,
  wiringIssueText,
  wiringOk,
  wiringSummary,
} from '../core/mapping';
import { PictureCanvas } from './pictures';
import { HelpLink } from './help-link';

export type SheetView = 'table' | 'wiring' | 'grid' | 'chart' | 'columns';
/** Stage 28 — where a dragged column is dropped: the Input (before `at`), the target, or left out */
export type WireZone = 'input' | 'target' | 'none';
/** a change of the graph a wiring fix asks for (the editor applies it) */
export interface GraphFix {
  node: string;
  param: string;
  value: unknown;
}
type Shown = number | string | GalleryImage | null;

export interface ShownRow {
  /** its place in the view */
  k: number;
  /** its row in the dataset (-1: its page is still on its way) */
  index: number;
  part: number | null;
  cells: readonly Shown[] | null;
}

/** rows asked of the backend at a time */
export const PAGE = 100;
export const ROW_H = 30;
export const PIC_ROW_H = 46;
export const COL_W = 140;
export const NUM_W = 84;
export const PART_W = 112;
export const HEAD_H = 34;
const GRID_W = 88;
const GRID_H = 108;
const CHART_W = 640;
const CHART_H = 200;

const sameWindow = (a: { start: number; end: number }, b: { start: number; end: number }) => a.start === b.start && a.end === b.end;
const range = (a: number, b: number) => Array.from({ length: Math.max(0, b - a) }, (_, i) => a + i);

@Component({
  selector: 'mlc-data-sheet',
  standalone: true,
  imports: [PictureCanvas, HelpLink],
  templateUrl: './data-sheet.html',
  styleUrls: ['./data-sheet.scss', './data-sheet-wiring.scss'],
})
export class DataSheet {
  private readonly api = inject(ApiService);

  readonly T = input.required<Dict>();
  readonly lang = input<string>('en');
  /** a built-in dataset: the network whose data is shown (null: your own table) */
  readonly spec = input<GraphSpec | null>(null);
  /** your data — edited here */
  readonly table = model<DataTable | null>(null);
  /** each row's part (0 training, 1 new data, 2 test), from the data preview; null: not known yet */
  readonly parts = input<number[] | null>(null);
  /** what a saved file is called */
  readonly fileName = input<string>('data');
  /** Stage 28 — which columns feed the network's Input and which is the target (null: Stage 9's rule) */
  readonly mapping = model<ColumnMapping | null>(null);
  /** the network: its Input (and width), its outputs — the wiring is checked against them */
  readonly net = input<NetInfo | null>(null);
  /** a wiring fix that changes the graph (the Input's shape, the last layer's outputs) */
  readonly graphFix = output<GraphFix>();
  /** Stage 30 — false: the table is read another way (as candles), so it has no wiring of its own here */
  readonly wired = input<boolean>(true);
  /** 08.12 — a built-in dataset that can be copied as your own table (the copy is edited; the dataset stays) */
  readonly copyable = input<boolean>(false);
  readonly copyBusy = input<boolean>(false);
  readonly copyAsMine = output<void>();
  readonly SCALES = SCALES;
  readonly ENCODES = ENCODES.filter((e) => e !== 'auto');
  readonly FILLS = FILLS;
  readonly TASKS = ['auto', 'classification', 'regression'] as const;
  readonly LOSSES = ['mse', 'mae'] as const;

  readonly remote = computed(() => this.spec() !== null);
  readonly EDIT_TYPES = EDIT_TYPES;
  readonly FILTER_OPS = FILTER_OPS;
  readonly ROW_H = ROW_H;
  readonly COL_W = COL_W;
  readonly NUM_W = NUM_W;
  readonly PART_W = PART_W;
  readonly HEAD_H = HEAD_H;
  readonly CHART_W = CHART_W;
  readonly CHART_H = CHART_H;

  readonly view = signal<SheetView>('table');

  // ------------------------------------------------ finding, filtering, sorting
  readonly search = signal('');
  readonly filters = signal<RowFilter[]>([]);
  readonly sort = signal<{ col: number; desc: boolean } | null>(null);
  /** only one part of the split */
  readonly part = signal<number | null>(null);
  /** a built-in dataset: only one class (its number) */
  readonly classFilter = signal<number | null>(null);
  /** what the backend was asked to find (the search, once typing stops) */
  private readonly remoteSearch = signal('');
  private searchTimer: ReturnType<typeof setTimeout> | null = null;

  // ------------------------------------------------ a built-in dataset, page by page
  readonly meta = signal<TableView | null>(null);
  readonly pages = signal<ReadonlyMap<number, readonly TableRowOut[]>>(new Map());
  readonly busy = signal(false);
  readonly error = signal<string | null>(null);
  private gen = 0;
  private readonly pending = new Set<number>();
  private statsOf: GraphSpec | null = null;

  // ------------------------------------------------ your table: edits, undo
  readonly editing = signal<{ row: number; col: number; text: string; error: string | null } | null>(null);
  readonly selected = signal<ReadonlySet<number>>(new Set());
  readonly pickedCol = signal<number | null>(null);
  readonly colNameError = signal<string | null>(null);
  readonly pasteOpen = signal(false);
  readonly pasteText = signal('');
  readonly notice = signal<string[]>([]);
  readonly problem = signal<string | null>(null);
  /** the row a "Show" asked for, marked for a moment */
  readonly flashRow = signal<number | null>(null);
  readonly canUndo = signal(false);
  readonly canRedo = signal(false);
  private ver = 0;
  private mine: DataTable | null | undefined = undefined;
  private readonly history = new History<{ v: number; t: DataTable | null }>((s) => String(s.v), 60);

  // ------------------------------------------------ the chart
  /** the column along the x axis (null: the row number) */
  readonly chartX = signal<number | null>(null);
  readonly chartY = signal<number | null>(null);

  // ------------------------------------------------ scrolling
  readonly scrollTop = signal(0);
  readonly scrollLeft = signal(0);
  readonly viewH = signal(440);
  readonly viewW = signal(900);
  private readonly scroller = viewChild<ElementRef<HTMLElement>>('scroller');
  private readonly cellInput = viewChild<ElementRef<HTMLInputElement>>('cellInput');
  private resize: ResizeObserver | null = null;

  constructor() {
    // a table set from outside (a project opened, the dataset switched): a fresh undo history
    effect(() => {
      const t = this.table();
      untracked(() => {
        if (t === this.mine) return;
        this.mine = t;
        this.history.reset({ v: ++this.ver, t });
        this.syncUndo();
        this.selected.set(new Set());
        this.editing.set(null);
        if (this.pickedCol() !== null && (!t || this.pickedCol()! >= t.columns.length)) this.pickedCol.set(null);
      });
    });
    // a built-in dataset, or its filters changed: start again from its first page
    effect(() => {
      const spec = this.spec();
      const part = this.part();
      const label = this.classFilter();
      const search = this.remoteSearch();
      if (spec) untracked(() => this.reload(spec, part, label, search));
    });
    // the pages coming into view
    effect(() => {
      if (!this.remote() || !this.meta()) return;
      const [first, last] = this.view() === 'grid' ? this.gridSpan() : [this.rowWin().start, this.rowWin().end];
      untracked(() => this.ensurePages(first, last));
    });
    // the scrolled box: measured now and whenever it changes size
    effect(() => {
      const el = this.scroller()?.nativeElement;
      untracked(() => {
        this.resize?.disconnect();
        this.resize = null;
        if (!el) return;
        this.measure(el);
        if (typeof ResizeObserver !== 'undefined') {
          this.resize = new ResizeObserver(() => this.measure(el));
          this.resize.observe(el);
        }
      });
    });
    // a cell being edited takes the keyboard
    effect(() => {
      const el = this.cellInput()?.nativeElement;
      if (el)
        untracked(() => {
          el.focus();
          el.select();
        });
    });
  }

  // ================================================================== what is shown
  readonly columns = computed<{ name: string; type: ColumnType }[]>(() =>
    this.remote() ? (this.meta()?.columns ?? []) : (this.table()?.columns ?? []),
  );

  /** every column's statistics: the backend's for a built-in dataset, counted here for yours
   * (only while the Columns view is open) */
  readonly stats = computed<(ColumnStats | null)[]>(() => {
    if (this.remote()) return (this.meta()?.columns ?? []).map((c) => c.stats);
    const t = this.table();
    if (!t || this.view() !== 'columns') return [];
    return t.columns.map((c, j) => columnStats(c.type, columnValues(t, j)));
  });

  /** your rows a view shows, in its order */
  readonly order = computed(() => {
    const t = this.table();
    if (this.remote() || !t) return [];
    return queryRows(t, { search: this.search(), filters: this.filters(), sort: this.sort(), part: this.part() }, this.parts());
  });

  readonly count = computed(() => (this.remote() ? (this.meta()?.matched ?? 0) : this.order().length));
  readonly total = computed(() => (this.remote() ? (this.meta()?.total ?? 0) : (this.table()?.rows.length ?? 0)));
  readonly hasPictures = computed(() => this.columns().some((c) => c.type === 'image'));
  readonly rowH = computed(() => (this.hasPictures() ? PIC_ROW_H : ROW_H));
  readonly labelCol = computed(() => {
    if (this.remote()) return this.meta()?.label_column ?? null;
    if (!this.wired()) return null; // Stage 30: candles have no label column
    const n = this.columns().length;
    return n >= 2 ? n - 1 : null;
  });
  readonly classes = computed(() => {
    const j = this.labelCol();
    return this.remote() && j !== null ? (this.meta()?.columns[j]?.classes ?? null) : null;
  });
  readonly views = computed<SheetView[]>(() => {
    const out: SheetView[] = this.remote() || !this.wired() ? ['table'] : ['table', 'wiring'];
    if (this.hasPictures()) out.push('grid');
    if (!this.remote() && this.columns().some((c) => c.type === 'number')) out.push('chart');
    out.push('columns');
    return out;
  });
  readonly shownView = computed<SheetView>(() => (this.views().includes(this.view()) ? this.view() : 'table'));
  readonly canSearch = computed(() => !this.remote() || this.columns().some((c) => c.type === 'text' || c.type === 'category'));

  readonly rowWin = computed(() => windowOf(this.scrollTop(), this.viewH() - HEAD_H, this.rowH(), this.count(), 8), {
    equal: sameWindow,
  });
  readonly colWin = computed(
    () => windowOf(Math.max(0, this.scrollLeft() - NUM_W), this.viewW(), COL_W, this.columns().length, 2),
    { equal: sameWindow },
  );
  readonly shownCols = computed(() => range(this.colWin().start, this.colWin().end));
  readonly innerW = computed(() => NUM_W + this.columns().length * COL_W + PART_W);
  readonly shownRows = computed<ShownRow[]>(() => {
    const w = this.rowWin();
    return range(w.start, w.end).map((k) => this.rowAt(k));
  });

  // the picture grid
  readonly gridCols = computed(() => Math.max(1, Math.floor(Math.max(GRID_W, this.viewW()) / GRID_W)));
  readonly gridWin = computed(
    () => windowOf(this.scrollTop(), this.viewH(), GRID_H, Math.ceil(this.count() / this.gridCols()), 3),
    { equal: sameWindow },
  );
  readonly gridItems = computed<ShownRow[]>(() => {
    const [a, b] = this.gridSpan();
    return range(a, b).map((k) => this.rowAt(k));
  });
  readonly GRID_H = GRID_H;
  readonly GRID_W = GRID_W;

  readonly picCol = computed(() => Math.max(0, this.columns().findIndex((c) => c.type === 'image')));
  readonly gridRows = computed(() => Math.ceil(this.count() / this.gridCols()));

  /** a column's type */
  c(j: number): ColumnType | undefined {
    return this.columns()[j]?.type;
  }

  private gridSpan(): [number, number] {
    const w = this.gridWin();
    const c = this.gridCols();
    return [w.start * c, Math.min(this.count(), w.end * c)];
  }

  private rowAt(k: number): ShownRow {
    if (this.remote()) {
      const r = this.pages().get(Math.floor(k / PAGE))?.[k % PAGE];
      return r ? { k, index: r.index, part: r.part, cells: r.cells } : { k, index: -1, part: null, cells: null };
    }
    const i = this.order()[k];
    return { k, index: i, part: this.parts()?.[i] ?? null, cells: this.table()!.rows[i] };
  }

  // ================================================================== the split
  readonly partCounts = computed(() => (this.remote() ? (this.meta()?.parts ?? [0, 0, 0]) : partCounts(this.parts())));
  readonly splitKnown = computed(() => (this.remote() ? !!this.meta() : !!this.parts() && this.parts()!.length === this.total()));
  readonly splitShares = computed(() => {
    const c = this.partCounts();
    const n = c.reduce((a, b) => a + b, 0) || 1;
    return c.map((v) => v / n);
  });
  /** each class's rows in each part (the class column), at most TOP_MAX classes */
  readonly classSplit = computed<{ label: string; counts: number[] }[]>(() => {
    const j = this.labelCol();
    if (j === null) return [];
    if (this.remote()) {
      const m = this.meta();
      const names = this.classes();
      if (!m?.part_classes || !names) return [];
      return names.map((label, c) => ({ label, counts: m.part_classes!.map((p) => p[c] ?? 0) }));
    }
    const t = this.table();
    const p = this.parts();
    if (!t || !p || p.length !== t.rows.length || t.columns[j].type !== 'category') return [];
    const out = classesByPart(columnValues(t, j), p);
    return out.length <= TOP_MAX ? out : [];
  });

  // ================================================================== your table wired to the network (Stage 28)
  /** the wiring in use: your own, else Stage 9's rule */
  readonly wiring = computed<ColumnMapping>(() => this.mapping() ?? defaultMapping(this.table()));
  readonly summary = computed(() => {
    const t = this.table();
    return t && !this.remote() && this.wired() ? wiringSummary(t, this.wiring()) : null;
  });
  readonly issues = computed<WiringIssue[]>(() => {
    const t = this.table();
    return t && !this.remote() && this.wired() && t.columns.length ? checkWiring(t, this.wiring(), this.net()) : [];
  });
  readonly errors = computed(() => this.issues().filter((i) => i.level === 'error'));
  /** the columns neither feeding the Input nor the target */
  readonly unwired = computed(() => {
    const m = this.wiring();
    const used = new Set([...m.inputs.map((x) => x.column), ...(m.target ? [m.target] : [])]);
    return this.columns().filter((c) => !used.has(c.name));
  });
  readonly dropZone = signal<WireZone | null>(null);
  private dragged: string | null = null;

  /** What training takes from your table, or why it cannot yet. */
  trainText(): string {
    const s = this.summary();
    const T = this.T().wiring;
    if (!s) return '';
    const errs = this.errors();
    if (errs.length) return `${T.errors(errs.length)}: ${this.issueText(errs[0])}`;
    const what = s.task === 'regression' ? T.regression : T.classes(s.classes?.length ?? 0, this.classList(s.classes ?? []));
    return T.trainTakes(this.T().table.rows(s.rows.length, this.fmtInt(s.rows.length)), s.features.length, this.wiring().target ?? '', what);
  }

  readonly trainOk = computed(() => wiringOk(this.issues()));

  /** The classes' names and the numbers training gives them: cat → 0, dog → 1 (the first dozen). */
  classList(names: readonly string[]): string {
    const list = names.slice(0, 12).map((n, i) => `${this.show(n)} → ${i}`);
    return list.join(', ') + (names.length > 12 ? ', …' : '');
  }

  /** The table row (counted from 1) where an empty cell of a column stops training, if there is one. */
  problemRow(): number | null {
    const e = this.errors()[0];
    const t = this.table();
    const s = this.summary();
    if (!e || e.code !== 'missing' || !t || !s) return null;
    const j = t.columns.findIndex((c) => c.name === e.column);
    const row = s.rows.find((i) => isMissing(t.rows[i][j]) || !fits(t.columns[j].type, t.rows[i][j]));
    return row === undefined ? null : row + 1;
  }

  // ---- wiring the columns
  private setWiring(m: ColumnMapping): void {
    this.mapping.set(m);
  }

  toInput(column: string, at?: number): void {
    this.setWiring(wireInput(this.wiring(), column, at));
  }

  toTarget(column: string): void {
    this.setWiring(wireTarget(this.wiring(), column));
  }

  leaveOut(column: string): void {
    this.setWiring(unwire(this.wiring(), column));
  }

  setWire(column: string, patch: Partial<MappedColumn>): void {
    this.setWiring(setColumnWiring(this.wiring(), column, patch));
  }

  setTask(v: string): void {
    this.setWiring({ ...this.wiring(), task: v as ColumnMapping['task'] });
  }

  setLoss(v: string): void {
    this.setWiring({ ...this.wiring(), loss: v as ColumnMapping['loss'] });
  }

  colType(name: string): ColumnType | undefined {
    return this.columns().find((c) => c.name === name)?.type;
  }

  onDragStart(ev: DragEvent, column: string): void {
    this.dragged = column;
    ev.dataTransfer?.setData('text/plain', column);
    if (ev.dataTransfer) ev.dataTransfer.effectAllowed = 'move';
  }

  onDragOver(ev: DragEvent, zone: WireZone): void {
    ev.preventDefault();
    if (ev.dataTransfer) ev.dataTransfer.dropEffect = 'move';
    if (this.dropZone() !== zone) this.dropZone.set(zone);
  }

  onDragLeave(zone: WireZone): void {
    if (this.dropZone() === zone) this.dropZone.set(null);
  }

  /** A column dropped on the Input (before the row `at`), the target, or back among the columns. */
  onDrop(ev: DragEvent, zone: WireZone, at?: number): void {
    ev.preventDefault();
    ev.stopPropagation();
    const column = ev.dataTransfer?.getData('text/plain') || this.dragged;
    this.dragged = null;
    this.dropZone.set(null);
    if (!column || !this.columns().some((c) => c.name === column)) return;
    if (zone === 'input') this.toInput(column, at);
    else if (zone === 'target') this.toTarget(column);
    else this.leaveOut(column);
  }

  // ---- the checks
  fix(f: WiringFix): void {
    const t = this.table();
    if (!t) return;
    if (f.id === 'set_input' || f.id === 'set_outputs') {
      if (f.node && f.param) this.graphFix.emit({ node: f.node, param: f.param, value: f.value });
      return;
    }
    this.setWiring(applyFix(t, this.wiring(), f));
  }

  issueText(i: WiringIssue): string {
    return wiringIssueText(this.T().wiring, i, (v) => this.show(v), (n) => this.fmtInt(n));
  }

  fixText(f: WiringFix): string {
    return wiringFixText(this.T().wiring, f, this.columns()[this.columns().length - 1]?.name ?? '');
  }

  levelName(i: WiringIssue): string {
    return this.T().wiring.level[i.level];
  }

  /** The row a problem names: every filter off, scrolled to it, marked. */
  showRow(row: number): void {
    this.view.set('table');
    this.search.set('');
    this.filters.set([]);
    this.sort.set(null);
    this.part.set(null);
    this.flashRow.set(row);
    const el = this.scroller()?.nativeElement;
    const top = Math.max(0, row * this.rowH() - this.rowH() * 2);
    if (el) el.scrollTop = top;
    this.scrollTop.set(top);
  }

  // ================================================================== a built-in dataset
  private reload(spec: GraphSpec, part: number | null, label: number | null, search: string): void {
    const gen = ++this.gen;
    this.pending.clear();
    const stats = this.statsOf !== spec;
    this.busy.set(true);
    this.error.set(null);
    this.api.dataTable({ spec, offset: 0, limit: PAGE, part, label, search, stats }).subscribe({
      next: (v) => {
        if (gen !== this.gen) return;
        const before = this.meta();
        if (!stats && before) v = { ...v, columns: v.columns.map((c, j) => ({ ...c, stats: before.columns[j]?.stats ?? c.stats })) };
        this.statsOf = spec;
        this.meta.set(v);
        this.pages.set(new Map([[0, v.rows]]));
        this.busy.set(false);
        this.toTop();
      },
      error: (e) => {
        if (gen !== this.gen) return;
        this.error.set(errorText(e));
        this.busy.set(false);
      },
    });
  }

  private ensurePages(first: number, last: number): void {
    const spec = this.spec();
    const n = this.count();
    if (!spec || !n) return;
    for (let p = Math.floor(first / PAGE); p <= Math.floor(Math.max(first, last - 1) / PAGE) && p * PAGE < n; p++) {
      if (this.pages().has(p) || this.pending.has(p)) continue;
      this.pending.add(p);
      const gen = this.gen;
      this.api
        .dataTable({
          spec,
          offset: p * PAGE,
          limit: PAGE,
          part: this.part(),
          label: this.classFilter(),
          search: this.remoteSearch(),
          stats: false,
        })
        .subscribe({
          next: (v) => {
            if (gen !== this.gen) return;
            this.pending.delete(p);
            const m = new Map(this.pages());
            m.set(p, v.rows);
            this.pages.set(m);
          },
          error: () => this.pending.delete(p),
        });
    }
  }

  setSearch(v: string): void {
    this.search.set(v);
    if (!this.remote()) return;
    if (this.searchTimer) clearTimeout(this.searchTimer);
    this.searchTimer = setTimeout(() => this.remoteSearch.set(v.trim()), 300);
  }

  setPart(v: string): void {
    this.part.set(v === '' ? null : Number(v));
    this.toTop();
  }

  setClass(v: string): void {
    this.classFilter.set(v === '' ? null : Number(v));
  }

  // ================================================================== scrolling
  onScroll(el: HTMLElement): void {
    this.scrollTop.set(el.scrollTop);
    this.scrollLeft.set(el.scrollLeft);
    this.measure(el);
  }

  private measure(el: HTMLElement): void {
    if (el.clientHeight > 0) this.viewH.set(el.clientHeight);
    if (el.clientWidth > 0) this.viewW.set(el.clientWidth);
  }

  private toTop(): void {
    const el = this.scroller()?.nativeElement;
    if (el) el.scrollTop = 0;
    this.scrollTop.set(0);
  }

  setView(v: SheetView): void {
    this.view.set(v);
    this.toTop();
  }

  // ================================================================== your table: reading
  onFile(ev: Event): void {
    const el = ev.target as HTMLInputElement;
    const file = el.files?.[0];
    el.value = '';
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => this.read(String(reader.result ?? ''), file.name, 'replace');
    reader.readAsText(file);
  }

  pasteApply(how: 'replace' | 'append'): void {
    if (this.read(this.pasteText(), '', how)) {
      this.pasteOpen.set(false);
      this.pasteText.set('');
    }
  }

  /** A table read from text: replaces yours, or adds its rows to it (columns matched by name, or by
   * place when the text names none). False when it cannot be read. */
  read(text: string, name: string, how: 'replace' | 'append'): boolean {
    const T = this.T().table;
    const r = parseTable(text, name);
    if ('error' in r) {
      this.problem.set(r.error === 'empty' ? T.errEmpty : r.error === 'json' ? T.errJson(r.detail) : T.errColumns(r.n));
      return false;
    }
    const t = this.table();
    let next: DataTable = r.table;
    if (how === 'append' && t && t.columns.length) {
      const glued = appendRows(t, r);
      if (!glued) {
        this.problem.set(T.errAppend);
        return false;
      }
      next = glued;
    }
    this.problem.set(null);
    this.apply(next);
    // Stage 28: a wiring naming columns the new table lacks starts over from the default rule
    const m = this.mapping();
    if (m && !wiringFits(next, m)) this.mapping.set(null);
    const lines = [T.read(T.rows(r.table.rows.length, this.fmtInt(r.table.rows.length)), r.table.columns.length, r.format.toUpperCase())];
    if (!r.header && r.format !== 'json') lines.push(T.noHeader);
    if (r.dropped) lines.push(T.dropped(this.fmtInt(r.dropped)));
    if (r.ragged) lines.push(T.ragged(r.ragged));
    this.notice.set(lines);
    this.pickedCol.set(null);
    this.toTop();
    return true;
  }

  // ================================================================== your table: editing
  private apply(t: DataTable | null): void {
    this.mine = t;
    this.table.set(t);
    this.history.record({ v: ++this.ver, t });
    this.syncUndo();
  }

  private syncUndo(): void {
    this.canUndo.set(this.history.canUndo);
    this.canRedo.set(this.history.canRedo);
  }

  undo(): void {
    const s = this.history.undo();
    if (!s) return;
    this.mine = s.t;
    this.table.set(s.t);
    this.syncUndo();
    this.editing.set(null);
  }

  redo(): void {
    const s = this.history.redo();
    if (!s) return;
    this.mine = s.t;
    this.table.set(s.t);
    this.syncUndo();
  }

  startEdit(row: number, col: number): void {
    const t = this.table();
    if (this.remote() || !t || row < 0) return;
    const v = t.rows[row]?.[col] ?? null;
    this.editing.set({ row, col, text: v === null ? '' : String(v), error: null });
  }

  editText(text: string): void {
    this.editing.update((e) => (e ? { ...e, text, error: null } : e));
  }

  commitEdit(): void {
    const e = this.editing();
    const t = this.table();
    if (!e || !t) return;
    const r = parseCellInput(e.text, t.columns[e.col].type);
    if ('error' in r) {
      this.editing.set({ ...e, error: r.error === 'number' ? this.T().table.cellNumber : this.T().table.cellTime });
      return;
    }
    this.editing.set(null);
    const next = setCell(t, e.row, e.col, r.value);
    if (next !== t) this.apply(next);
  }

  onEditKey(ev: KeyboardEvent): void {
    if (ev.key === 'Enter') {
      ev.preventDefault();
      ev.stopPropagation();
      this.commitEdit();
    } else if (ev.key === 'Escape') {
      ev.preventDefault();
      ev.stopPropagation(); // Esc gives the cell up: the window stays open
      this.editing.set(null);
    }
  }

  onEditBlur(): void {
    const e = this.editing();
    if (e && !e.error) this.commitEdit();
  }

  newRow(): void {
    const t = this.table();
    if (!t || !t.columns.length) return;
    this.apply(addRow(t));
    this.search.set('');
    this.filters.set([]);
    this.part.set(null);
    this.sort.set(null);
    const el = this.scroller()?.nativeElement;
    const top = Math.max(0, t.rows.length * this.rowH());
    if (el) el.scrollTop = top;
    this.scrollTop.set(top);
  }

  newColumn(): void {
    const t = this.table() ?? { columns: [], rows: [] };
    const next = addColumn(t, this.T().table.newColumn, 'number');
    this.apply(next);
    this.pickedCol.set(next.columns.length - 1);
  }

  toggleRow(i: number): void {
    const s = new Set(this.selected());
    if (s.has(i)) s.delete(i);
    else s.add(i);
    this.selected.set(s);
  }

  /** Select every row shown — or, when they all are, none. */
  toggleAll(): void {
    const shown = this.order();
    const s = this.selected();
    this.selected.set(shown.length && shown.every((i) => s.has(i)) ? new Set() : new Set(shown));
  }

  readonly allSelected = computed(() => {
    const shown = this.order();
    const s = this.selected();
    return shown.length > 0 && shown.every((i) => s.has(i));
  });

  deleteSelected(): void {
    const t = this.table();
    if (!t || !this.selected().size) return;
    this.apply(deleteRows(t, this.selected()));
    this.selected.set(new Set());
  }

  // ---- a column
  pickColumn(j: number): void {
    if (this.remote()) return;
    this.pickedCol.set(this.pickedCol() === j ? null : j);
    this.colNameError.set(null);
  }

  renameCol(name: string): void {
    const t = this.table();
    const j = this.pickedCol();
    if (!t || j === null) return;
    if (name.trim() === t.columns[j].name) {
      this.colNameError.set(null);
      return;
    }
    const next = renameColumn(t, j, name);
    if (!next) {
      this.colNameError.set(this.T().table.nameTaken);
      return;
    }
    this.colNameError.set(null);
    const before = t.columns[j].name;
    this.apply(next);
    const m = this.mapping();
    if (m) this.mapping.set(renameInWiring(m, before, next.columns[j].name)); // Stage 28: the wiring follows
  }

  setColType(type: string): void {
    const t = this.table();
    const j = this.pickedCol();
    if (!t || j === null || !EDIT_TYPES.includes(type as ColumnType)) return;
    const r = setColumnType(t, j, type as ColumnType);
    this.apply(r.table);
    this.notice.set(r.misfit ? [this.T().table.misfit(r.misfit)] : []);
  }

  moveCol(by: number): void {
    const t = this.table();
    const j = this.pickedCol();
    if (!t || j === null) return;
    const to = by === Infinity ? t.columns.length - 1 : j + by;
    if (to < 0 || to >= t.columns.length || to === j) return;
    this.apply(moveColumn(t, j, to));
    this.pickedCol.set(to);
    this.fixSortAfterMove(j, to);
  }

  /** The picked column to the end: training takes the last column as the class. */
  makeLast(): void {
    this.moveCol(Infinity);
  }

  private fixSortAfterMove(from: number, to: number): void {
    this.sort.set(null);
    this.filters.set(this.filters().filter((f) => f.col !== from && f.col !== to));
  }

  deleteCol(): void {
    const t = this.table();
    const j = this.pickedCol();
    if (!t || j === null) return;
    const m = this.mapping();
    if (m) this.mapping.set(unwire(m, t.columns[j].name)); // Stage 28: a deleted column is wired no more
    this.apply(deleteColumn(t, j));
    this.pickedCol.set(null);
    this.sort.set(null);
    this.filters.set(this.filters().filter((f) => f.col !== j).map((f) => (f.col > j ? { ...f, col: f.col - 1 } : f)));
  }

  // ---- sorting and filters
  /** By this column; again: the other way; a third time: as it was. */
  sortBy(j: number): void {
    const s = this.sort();
    this.sort.set(!s || s.col !== j ? { col: j, desc: false } : !s.desc ? { col: j, desc: true } : null);
    this.toTop();
  }

  sortMark(j: number): string {
    const s = this.sort();
    return !s || s.col !== j ? '' : s.desc ? '▼' : '▲';
  }

  addFilter(): void {
    const n = this.columns().length;
    if (!n) return;
    this.filters.set([...this.filters(), { col: this.pickedCol() ?? 0, op: 'eq', value: '' }]);
  }

  setFilter(i: number, patch: Partial<RowFilter>): void {
    this.filters.set(this.filters().map((f, k) => (k === i ? { ...f, ...patch } : f)));
    this.toTop();
  }

  removeFilter(i: number): void {
    this.filters.set(this.filters().filter((_, k) => k !== i));
  }

  opNeedsValue(op: FilterOp): boolean {
    return op !== 'empty' && op !== 'filled';
  }

  // ---- saving
  download(kind: 'csv' | 'json'): void {
    const t = this.table();
    if (!t) return;
    const text = kind === 'csv' ? toCsv(t) : toJson(t);
    const blob = new Blob([text], { type: kind === 'csv' ? 'text/csv;charset=utf-8' : 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${(this.fileName() || 'data').replace(/[\\/:*?"<>|]+/g, ' ').trim() || 'data'}.${kind}`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 2000);
  }

  // ================================================================== the chart
  readonly numberCols = computed(() =>
    this.columns()
      .map((c, j) => ({ ...c, j }))
      .filter((c) => c.type === 'number'),
  );
  readonly axisCols = computed(() =>
    this.columns()
      .map((c, j) => ({ ...c, j }))
      .filter((c) => c.type === 'number' || c.type === 'time'),
  );
  /** the column drawn: chosen, else the first one of numbers */
  readonly yCol = computed(() => {
    const y = this.chartY();
    const nums = this.numberCols();
    return y !== null && nums.some((c) => c.j === y) ? y : (nums[0]?.j ?? null);
  });
  /** along a time column if there is one (unless chosen otherwise), else the row number */
  readonly xCol = computed(() => {
    const x = this.chartX();
    if (x === -1) return null;
    if (x !== null && this.axisCols().some((c) => c.j === x)) return x;
    return this.columns().findIndex((c) => c.type === 'time') >= 0 ? this.columns().findIndex((c) => c.type === 'time') : null;
  });
  readonly line = computed(() => {
    const t = this.table();
    const y = this.yCol();
    if (!t || y === null || this.shownView() !== 'chart') return null;
    const x = this.xCol();
    const order = this.order();
    const xs = order.map((i) => (x === null ? i + 1 : t.columns[x].type === 'time' ? timeValue(t.rows[i][x]) : numberOr(t.rows[i][x])));
    const ys = order.map((i) => numberOr(t.rows[i][y]));
    return chartLine(xs, ys, CHART_W, CHART_H);
  });

  setChartX(v: string): void {
    this.chartX.set(v === '' ? -1 : Number(v));
  }

  setChartY(v: string): void {
    this.chartY.set(Number(v));
  }

  axisText(v: number, col: number | null): string {
    if (col !== null && this.columns()[col]?.type === 'time') return timeText(v);
    return this.fmtStat(v);
  }

  // ================================================================== showing values
  private nf = new Map<string, Intl.NumberFormat>();

  /** A number as people read it: up to 6 significant digits, in the page's language. */
  fmt(v: number | null | undefined): string {
    if (v === null || v === undefined || !Number.isFinite(v)) return '—';
    const key = this.lang();
    let f = this.nf.get(key);
    if (!f) {
      f = new Intl.NumberFormat(key, { maximumSignificantDigits: 6 });
      this.nf.set(key, f);
    }
    return f.format(v);
  }

  fmtInt(v: number): string {
    return this.fmt(v);
  }

  private sf = new Map<string, Intl.NumberFormat>();

  /** A statistic: 4 significant digits are enough to read a mean or a spread. */
  fmtStat(v: number | null | undefined): string {
    if (v === null || v === undefined || !Number.isFinite(v)) return '—';
    const key = this.lang();
    let f = this.sf.get(key);
    if (!f) {
      f = new Intl.NumberFormat(key, { maximumSignificantDigits: 4 });
      this.sf.set(key, f);
    }
    return f.format(v);
  }

  /** What a cell shows: numbers in the page's language, a line break as ↵, a lone space as ␣. */
  show(v: Shown): string {
    if (v === null || v === undefined) return '';
    if (typeof v === 'number') return this.fmt(v);
    if (typeof v === 'string') return v === ' ' ? '␣' : v.replace(/\r?\n/g, '↵');
    return '';
  }

  isPic(v: Shown): v is GalleryImage {
    return !!v && typeof v === 'object';
  }

  /** a cell's picture, for its canvas (null: not a picture) */
  asPic(v: Shown | undefined): GalleryImage | null {
    return v && typeof v === 'object' ? v : null;
  }

  /** a column's name in full (the header cuts a long one), and what a click on it does */
  colTitle(name: string): string {
    return this.remote() ? name : `${name}\n${this.T().table.pickColumn}`;
  }

  /** A cell holding something its column's type does not take (a word among numbers). */
  odd(v: Shown, j: number): boolean {
    const c = this.columns()[j];
    return !!c && !this.isPic(v) && !isMissing(v) && !fits(c.type, v);
  }

  partName(p: number | null): string {
    const D = this.T().data;
    return p === 0 ? D.partTrain : p === 1 ? D.partNew : p === 2 ? D.partTest : '';
  }

  typeShort(type: ColumnType): string {
    return this.T().table.typeShort[type];
  }

  viewName(v: SheetView): string {
    const T = this.T().table;
    if (v === 'wiring') return this.T().wiring.view;
    return v === 'table' ? T.viewTable : v === 'grid' ? T.viewGrid : v === 'chart' ? T.viewChart : T.viewColumns;
  }

  bars(st: ColumnStats | null): number[] {
    return barHeights(st?.hist ?? null);
  }

  /** A category's values to draw as bars: the classes in their order when they are known, else
   * the most frequent first; each with its share of the largest. */
  balance(st: ColumnStats | null, j: number): { label: string; count: number; share: number }[] {
    if (!st) return [];
    let top = st.top.map((t) => ({ label: this.show(t.value) || '∅', count: t.count }));
    const names = j === this.labelCol() ? this.classes() : null;
    if (names) {
      const by = new Map(top.map((t) => [t.label, t.count]));
      top = names.slice(0, TOP_MAX).map((n) => ({ label: this.show(n), count: by.get(this.show(n)) ?? 0 }));
    }
    const most = Math.max(1, ...top.map((t) => t.count));
    return top.map((t) => ({ ...t, share: t.count / most }));
  }

  statRange(st: ColumnStats, type: ColumnType): [string, string] {
    if (type === 'time') return [timeText(st.min), timeText(st.max)];
    return [this.fmtStat(st.min), this.fmtStat(st.max)];
  }

  shapeText(shape: number[] | null): string {
    return shape ? shape.join('×') : '';
  }

  pct(v: number): string {
    return `${Math.round(v * 100)}%`;
  }
}

/** Your rows plus the ones read: columns matched by name (or by place when the text names none,
 * with as many columns). Null when they do not match. */
function appendRows(t: DataTable, r: ParsedTable): DataTable | null {
  const width = t.columns.length;
  let at: number[];
  if (r.header || r.format === 'json') {
    const by = new Map(t.columns.map((c, j) => [c.name, j]));
    at = r.table.columns.map((c) => by.get(c.name) ?? -1);
    if (at.some((j) => j < 0)) return null;
  } else {
    if (r.table.columns.length !== width) return null;
    at = r.table.columns.map((_, j) => j);
  }
  const rows = r.table.rows.map((row) => {
    const out: TableCell[] = new Array(width).fill(null);
    row.forEach((v, k) => (out[at[k]] = v));
    return out;
  });
  return { columns: t.columns, rows: [...t.rows, ...rows].slice(0, MAX_ROWS) };
}

function numberOr(v: TableCell | undefined): number | null {
  return typeof v === 'number' && Number.isFinite(v) ? v : null;
}

/** A moment as it was written: 2024-03-01 14:30 (UTC, the time as written). */
function timeText(ms: number | null | undefined): string {
  if (ms === null || ms === undefined || !Number.isFinite(ms)) return '—';
  const iso = new Date(ms).toISOString();
  return iso.endsWith('T00:00:00.000Z') ? iso.slice(0, 10) : iso.slice(0, 16).replace('T', ' ');
}

function errorText(e: unknown): string {
  const err = e as { error?: { detail?: unknown }; message?: string };
  const d = err?.error?.detail;
  return typeof d === 'string' ? d : (err?.message ?? String(e));
}

import { CommonModule, formatNumber, registerLocaleData } from '@angular/common';
import localeRu from '@angular/common/locales/ru';
import {
  Component,
  DestroyRef,
  ElementRef,
  HostListener,
  afterNextRender,
  computed,
  effect,
  inject,
  signal,
  untracked,
  viewChild,
  type WritableSignal,
} from '@angular/core';

import { ApiService } from '../core/api.service';
import { COLAB_NOTEBOOK_URL, colabFileName, colabTask } from '../core/colab';
import {
  FAMILIES,
  Family,
  archLook,
  fmtNum,
  familyOf,
  graphDepths,
  groupByFamily,
  groupParams,
  iconOf,
  keyParams,
  waveOf,
} from '../core/families';
import {
  BATCH_STEPS,
  EPOCH_STEPS,
  FrameBatcher,
  LIMITS,
  LR_STEPS,
  type Range,
  PASS_MS,
  SAMPLE_STEPS,
  WAVE_TICK_MS,
  downsample,
  fits,
  keepIn,
  ladderPct,
  nearestIndex,
  glowAt,
  progressOf,
  rangePct,
  totalSteps,
  wavePhase,
} from '../core/live';
import {
  NodeView,
  THEME_MODES,
  Theme,
  ThemeMode,
  browserEnv,
  loadMode,
  loadMotion,
  loadView,
  paintTheme,
  resolveTheme,
  setMode,
  setMotion,
  setView,
} from '../core/theme';
import {
  AdapterProposal,
  ArchitectureInfo,
  BuildResult,
  ConnectionOption,
  ConnectionOptions,
  DataPreview,
  DatasetInfo,
  Diagnosis,
  DrawResult,
  EdgeSummary,
  EditorEdge,
  EditorNode,
  FixInfo,
  GalleryImage,
  GenerateResult,
  GraphErrorInfo,
  GraphSpec,
  LayerInfo,
  ParamDef,
  Problem,
  ProjectLoadResult,
  ProjectSummary,
  RunResult,
  TrainCfg,
  TrainEvent,
  TestResult,
  PredictResult,
  TrainResult,
  WeightsInfo,
  ActivationsResult,
  Hist,
  InspectResult,
  LayerTrace,
} from '../core/graph.models';
import {
  EARLY_CHOICES,
  MATRIX_MAX,
  abbr,
  barHeights,
  cellShades,
  layerWarning,
  logPoints,
  sci,
  shapeText,
  snapshotIndex,
  wrapIndex,
} from '../core/inside';

/** Stage 26 — the tabs of Inside the model. */
type InsideTab = 'errors' | 'activations' | 'weights';
import {
  AUTO,
  DEFAULT_GEN,
  DEFAULT_TRAIN,
  DEFAULT_VIEW,
  EditorSnapshot,
  type EditorSettings,
  type GenSettings,
  LocalProjectMeta,
  MAX_PROJECT_BYTES,
  ProjectOrigin,
  ProjectStorage,
  UI_TRAIN_KEYS,
  edgeSettings,
  fingerprint,
  fromProjectFile,
  layoutGraph,
  projectFileName,
  readCurrentFormat,
  toProjectFile,
} from '../core/project';
import { applyFixOps, textParts } from '../core/fixes';
import { ManualNav } from '../core/manual/manual-nav';
import { HelpLink } from './help-link';
import { ManualView, type ManualExample } from './manual-view';
import {
  AlignMode,
  Fragment,
  GRID,
  Rect,
  activeGraph,
  alignNodes,
  autoLayout,
  blockInputs,
  boundsOf,
  connectRefusal,
  copyFragment,
  deleteNodes,
  disableRefusal,
  fitView,
  fromMiniMap,
  insertAfter,
  miniMap,
  moveNodes,
  nodesInRect,
  parseFragment,
  pasteFragment,
  rectOf,
  snap,
  wrapInRepeat,
} from '../core/graph-edit';
import { History } from '../core/history';
import type {
  CandlePredictions,
  CandleSettings,
  ColumnMapping,
  CustomLayer,
  DataTable,
  FormulaCoeff,
  FormulaWeight,
  OptimizerInfo,
} from '../core/graph.models';
import {
  DECAY_CHOICES,
  DEFAULT_OPTIMIZER,
  type HintCard,
  decayOf,
  groupOptimizers,
  hintLines,
  hintPlace,
  lrFarFrom,
  optimizerOf,
  plainDoc,
  withDecay,
  withOptimizer,
} from '../core/optimizers';
import { DEFAULT_CANDLES, candleSettings as readCandleSettings, candleTableParts, sameCandles } from '../core/candles';
import {
  checkWiring,
  defaultMapping,
  netInfoOf,
  targetTask,
  type NetInfo,
  wiringIssueText,
  wiringOk,
  wiringSummary,
} from '../core/mapping';
import { CandlePanel } from './candle-panel';
import { FormulaEditor, issueWords, type FormulaDraft } from './formula-editor';
import { GrowingPanel } from './growing-panel';
import { HybridsPanel } from './hybrids-panel';
import type { HybridJournal, HybridPatch, HybridSettings } from '../core/hybrids';
import {
  clampTo,
  effectNumber,
  hitWords,
  LIMIT_OF,
  ruleWords,
  sameSettings,
  type EffectWords,
  type GrowCatalog,
  type GrowSaved,
  type GrowSetting,
  type GrowSettings,
} from '../core/growing';
import {
  addLayers,
  blockParams,
  formulaParams,
  libraryFile,
  loadLibrary,
  mergeLayers,
  newLayerKey,
  readFormula,
  readLibraryFile,
  saveLibrary,
} from '../core/formula';
import { DataSheet, type GraphFix } from './data-sheet';
import { pictureUrl } from './pictures';
import { cheatSheet, matchShortcut, worksWhileTyping } from '../core/shortcuts';
import { LANGS, Lang, dictOf, loadLang, saveLang, setLang, tr } from '../core/i18n';
import { STATIC_SITE } from '../core/offline/mode';
import { GITHUB_URL } from '../core/offline/no-server';
import {
  DRAW_SIZE,
  SEND_FACTOR,
  TOKEN_DATASETS,
  byProbability,
  fitSide,
  grayRows,
  inputShapeOf,
  parseRow,
  parseTableRow,
  previewRgba,
  readsPictures,
  rgbPlanes,
  tableRowText,
} from '../core/predict';

/** Stage 25 — a run trained in this session, with the graph it was trained as (Try it and Compare use it). */
interface TriedRun {
  run_id: string;
  spec: GraphSpec;
  dataset: string;
  inShape: number[] | null;
  n: number;
  acc: number | null;
  /** Stage 28 — what `acc` is: accuracy, or R² for a number to predict */
  metric: 'accuracy' | 'r2';
  /** Stage 28 — a run on your table: its input columns (Try it takes one value each) and a training row of them */
  columns: string[] | null;
  example: string;
}

// Stage 24: numbers and dates in Russian format too (1 234,5; 3 дек. 2026)
registerLocaleData(localeRu);

/** Stage 24 — the language to start in (the one chosen before, else the browser's), set before any request. */
function startLang(store: { getItem(key: string): string | null; setItem(key: string, value: string): void } | null): Lang {
  const browser = typeof navigator !== 'undefined' ? [...(navigator.languages ?? []), navigator.language ?? ''] : [];
  const lang = loadLang(store, browser);
  setLang(lang);
  if (typeof document !== 'undefined') document.documentElement.lang = lang;
  return lang;
}

const NODE_W = 174;
/** Stage 22 — a node's height, the same in the compact and the detailed view: the wires end at its
 * ports, and the templates' layout (112 px a row) keeps room for a shape on every wire. */
const NODE_H = 64;
/** Above this many connections the data-flow animation stays off (it redraws every wire, every frame). */
const MAX_FLOW_EDGES = 150;
/** Stage 23 — an edit becomes an undo step once it has settled this long (typing, sliders). */
const HISTORY_DELAY_MS = 400;
/** Stage 23 — what a layer dragged out of the palette carries. */
const LAYER_MIME = 'application/x-mlc-layer';
/** Stage 23 — the mini-map's size on screen. */
const MINI = { w: 180, h: 120 };
const AUTOSAVE_DELAY_MS = 700;
const ANALYSIS_DELAY_MS = 450;
/** The backend API this page needs: Stage 21 (every problem explained, with one-click fixes). */
const REQUIRED_API = 21;
/** Stage 21 — how many problems the panel shows before "more". */
const PROBLEMS_SHOWN = 3;
/** Stage 18 — the longest text Your text takes (characters). */
const MAX_TEXT_CHARS = 1_000_000;

/** Stage 17 — a parameter count in words for the library: 8.2B, 671B, 999.9M, 152K. */
export function humanCount(n: number | null | undefined): string {
  if (n == null) return '';
  for (const [size, unit] of [
    [1e12, 'T'],
    [1e9, 'B'],
    [1e6, 'M'],
    [1e3, 'K'],
  ] as const) {
    if (n >= size * 0.9995) {
      // 999.9M reads as 1B, not 1000M
      const v = n / size;
      return `${v >= 100 ? Math.round(v) : Number(v.toFixed(1))}${unit}`;
    }
  }
  return String(n);
}
/** Stage 16 — the share of rows kept for the final test unless the project says otherwise. */
const DEFAULT_TEST_FRACTION = 0.1;
/** The choices of the "Final test" picker. */
const TEST_CHOICES: { value: number; label: string; short: string }[] = [
  { value: 0, label: 'Off — no final test', short: 'Off' },
  { value: 0.1, label: '10 % of rows (default)', short: '10 %' },
  { value: 0.2, label: '20 % of rows', short: '20 %' },
  { value: 0.3, label: '30 % of rows', short: '30 %' },
];
/** The largest weights file the backend accepts (64 MB). */
const MAX_WEIGHTS_BYTES = 64 * 1024 * 1024;

/** A file's bytes as base64, in chunks (no call-stack limit on big files). */
function toBase64(buf: ArrayBuffer): string {
  const bytes = new Uint8Array(buf);
  let s = '';
  for (let i = 0; i < bytes.length; i += 0x8000) s += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  return btoa(s);
}
/** Stage 15 — the share of rows held out for validation unless the project says otherwise. */
const DEFAULT_VAL_FRACTION = 0.2;
/** The choices of the "Check on new data" picker. */
const VAL_CHOICES: { value: number; label: string; short: string }[] = [
  { value: 0, label: 'Off — measure on the training rows', short: 'Off' },
  { value: 0.1, label: '10 % of rows', short: '10 %' },
  { value: 0.2, label: '20 % of rows (default)', short: '20 %' },
  { value: 0.3, label: '30 % of rows', short: '30 %' },
  { value: 0.5, label: '50 % of rows', short: '50 %' },
];
const ORIGINS: readonly ProjectOrigin[] = ['new', 'browser', 'server', 'file'];

interface Notice {
  kind: 'info' | 'warn' | 'error';
  text: string;
  details: string[];
}

/** Stage 23 — what undo / redo step through: the graph and the training settings. */
interface HistoryState {
  nodes: EditorNode[];
  edges: EditorEdge[];
  train: {
    dataset: string;
    epochs: number;
    lr: number;
    batch_size: number;
    samples: number;
    val_fraction: number;
    test_fraction: number;
    checkpoint: boolean;
    resume: boolean;
    device: string;
  };
  extra: Record<string, unknown>;
}

/** A remembered yes / no of the view (snap to grid, the mini-map). */
function readFlag(key: string, fallback: boolean): boolean {
  try {
    const v = localStorage.getItem(key);
    return v === null ? fallback : v === '1';
  } catch {
    return fallback;
  }
}

function writeFlag(key: string, on: boolean): void {
  try {
    localStorage.setItem(key, on ? '1' : '0');
  } catch {
    /* storage blocked: the choice lasts until the page closes */
  }
}

/** A node switched back on: the mark leaves it entirely. */
function switchedOn(n: EditorNode): EditorNode {
  const { disabled: _off, ...rest } = n;
  return rest;
}

/** What the wire being dragged would do to the data, in a few words. */
export function fitNote(o: ConnectionOptions): { text: string; kind: 'ok' | 'adapt' | 'bad' } {
  const shape = (v: number[] | null | undefined) => (v?.length ? v.join('×') : '');
  const d = tr();
  if (o.auto_transform === 'none') return { kind: 'ok', text: d.msg.fits(shape(o.in_shape)) };
  if (o.auto_transform) {
    const label = o.options.find((x) => x.transform === o.auto_transform)?.label ?? o.auto_transform;
    return { kind: 'adapt', text: d.msg.adapts(label, shape(o.auto_out_shape)) };
  }
  return { kind: 'bad', text: o.problem || d.msg.nothingFits };
}

/** Stage 37 — the datasets that have a topic of their own in the manual */
const MANUAL_DATASETS = new Set(['blobs', 'shells', 'tokens', 'text', 'custom', 'candles', 'mnist', 'cifar10']);

@Component({
  selector: 'app-editor',
  standalone: true,
  // Stage 22: the design system replaces Ionic's widgets (tokens: src/theme/tokens.css,
  // shared components: src/styles.scss) — the page is plain, themable HTML.
  imports: [CommonModule, DataSheet, CandlePanel, FormulaEditor, GrowingPanel, HybridsPanel, HelpLink, ManualView],
  templateUrl: './editor.page.html',
  // Stage 37: while the manual is open the editor's windows hide with it (editor.page.scss), back as they were
  host: { '[class.on-manual]': "manualNav.tab() === 'manual'" },
  styleUrls: [
    './editor.page.scss',
    './canvas.scss',
    './nodes.scss',
    './interact.scss',
    './inspector.scss',
    './projects.scss',
    './connections.scss',
    './training.scss',
    './problems.scss',
    './try.scss',
    './inside.scss',
    './hints.scss',
  ],
})
export class EditorPage {
  private api = inject(ApiService);

  readonly NODE_W = NODE_W;

  // ---- the look (Stage 22): theme, node view, animations — remembered per browser ----
  private themeEnv = browserEnv();
  readonly THEME_MODES = THEME_MODES;
  // ---- Stage 24: the language — the page's words (T), the backend's answers (Accept-Language) ----
  readonly LANGS = LANGS;
  /** Stage 36.2 — the static site: no server (training, data and runs are Colab's), the editor's own checks answer */
  readonly staticSite = STATIC_SITE;
  readonly githubUrl = GITHUB_URL;
  /** each language named in itself */
  readonly LANG_NAMES: Record<Lang, string> = { en: 'English', ru: 'Русский' };
  lang = signal<Lang>(startLang(this.themeEnv.store));
  T = computed(() => dictOf(this.lang()));
  // ---- Stage 37: the manual tab; the "?" next to every field opens it at that field ----
  readonly manualNav = inject(ManualNav);
  /** the manual is kept once it has been opened (its place and its search stay) */
  readonly manualOpened = signal(false);
  private manualSync = effect(() => {
    this.manualNav.lang.set(this.lang());
    if (this.manualNav.tab() === 'manual') this.manualOpened.set(true);
  });
  /** numbers and dates as the language writes them */
  loc = computed(() => (this.lang() === 'ru' ? 'ru' : 'en-US'));
  themeMode = signal<ThemeMode>(loadMode(this.themeEnv));
  theme = signal<Theme>(resolveTheme(this.themeMode(), this.themeEnv.systemDark()));
  nodeView = signal<NodeView>(loadView(this.themeEnv));
  motion = signal(loadMotion(this.themeEnv));
  /** the node / connection under the pointer: its wires light up and show the data flowing */
  hoverNode = signal<string | null>(null);
  hoverEdge = signal<string | null>(null);
  /** the inspector's sections, the layer's description, its advanced settings */
  private secClosed = signal<Record<string, boolean>>({});
  docOpen = signal(false);
  advOpen = signal(false);
  readonly EPOCH_STEPS = EPOCH_STEPS;
  readonly LR_STEPS = LR_STEPS;
  readonly BATCH_STEPS = BATCH_STEPS;
  readonly SAMPLE_STEPS = SAMPLE_STEPS;
  readonly LIMITS = LIMITS;
  /** Live training on the canvas: where the run is (null when no run streams). */
  trainLive = signal<{
    step: number;
    total: number | null;
    epoch: number;
    epochs: number;
    acc: number | null;
    valAcc: number | null;
  } | null>(null);
  /** Steps arrive one line each; the page takes them together, 20 times a second. */
  private stepBatch = new FrameBatcher<TrainEvent>((items) => this.applySteps(items));
  /** The system asks for less motion: the training wave stays still (the progress still shows). */
  private reduceMotion = (() => {
    try {
      return !!window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;
    } catch {
      return false;
    }
  })();
  /** The training wave, while a run streams and animations are on: 20 times a second the page sets
   * the opacity of each node's two glow elements (glowAt) — nothing else. No CSS animation runs, so
   * the browser never draws per screen frame; and no style is recomputed beyond those elements
   * (a CSS variable on the canvas did that for the whole canvas: ~4 ms a tick, measured). */
  private waveDriver = effect((onCleanup) => {
    if (!this.waveOn()) return;
    const start = performance.now();
    const timer = setInterval(() => {
      const phase = wavePhase(performance.now() - start, PASS_MS);
      document.querySelectorAll<HTMLElement>('.canvas-wrap .node').forEach((n) => {
        const [f, b] = glowAt(phase, Number(n.dataset['wave']) || 0);
        const g = n.querySelectorAll<HTMLElement>('.glow');
        if (g.length === 2) {
          g[0].style.opacity = f.toFixed(3);
          g[1].style.opacity = b.toFixed(3);
        }
      });
    }, WAVE_TICK_MS);
    onCleanup(() => clearInterval(timer));
  });

  // ====================================================== Stage 23 — an interactive editor
  private destroyRef = inject(DestroyRef);
  /** the chosen nodes; the inspector shows the one clicked last (selectedId) */
  selection = signal<ReadonlySet<string>>(new Set());
  /** undo / redo: the graph and the training settings, recorded once each edit settles */
  private history = new History<HistoryState>((st) => JSON.stringify(st));
  /** an edit not yet recorded as a step (it still counts for "can undo") */
  private pendingEdit = signal(false);
  private historyVersion = signal(0);
  canUndo = computed(() => {
    this.historyVersion();
    return this.pendingEdit() || this.history.canUndo;
  });
  canRedo = computed(() => {
    this.historyVersion();
    return !this.pendingEdit() && this.history.canRedo;
  });
  private historyTimer: ReturnType<typeof setTimeout> | null = null;
  private tweening = false;
  /** copied nodes — in this tab; the system clipboard carries them to other tabs */
  private clipboard: Fragment | null = null;
  hasClipboard = signal(false);
  private pasteCount = 0;
  private clipboardJustSet = false;
  /** the copy as the system clipboard holds it (to tell it from a newer copy made elsewhere) */
  private clipboardText = '';
  /** whether the browser's paste event followed a Ctrl+V (a page without one pastes this tab's copy) */
  private pasteHandled = false;
  snapOn = signal(readFlag('mlc.snap', true));
  miniMapOn = signal(readFlag('mlc.minimap', true));
  /** the canvas's size on screen (the mini-map, fitting, a new layer's place) */
  viewport = signal({ w: 900, h: 600 });
  /** a wire dragged out of an output port, and where its loose end is (canvas coordinates) */
  wireFrom = signal<string | null>(null);
  wireEnd = signal<{ x: number; y: number }>({ x: 0, y: 0 });
  private wireMoved = false;
  /** what the wire would do at the node under it: refused, fits, adapts, or nothing fits */
  wireHover = signal<{ target: string; text: string; kind: 'ok' | 'adapt' | 'bad' | 'wait'; x: number; y: number } | null>(
    null,
  );
  private wireCheckSeq = 0;
  /** the selection box being drawn (canvas coordinates) */
  box = signal<Rect | null>(null);
  private boxStart: { x: number; y: number; add: boolean } | null = null;
  private dragStart: {
    x: number;
    y: number;
    primary: string;
    at: Map<string, { x: number; y: number }>;
    moved: boolean;
  } | null = null;
  private miniFrozen: ReturnType<typeof miniMap> | null = null;
  private miniEl: Element | null = null;
  /** the right-click menu (screen position inside the canvas, the canvas point it opened at) */
  menu = signal<{
    x: number;
    y: number;
    kind: 'node' | 'edge' | 'canvas';
    id: string | null;
    at: { x: number; y: number };
    picker: boolean;
  } | null>(null);
  pickerQuery = signal('');
  /** find a layer on the canvas */
  searchOpen = signal(false);
  searchQuery = signal('');
  searchIndex = signal(0);
  cheatOpen = signal(false);
  readonly CHEAT = cheatSheet();
  readonly GRID = GRID;
  readonly MINI = MINI;

  // ---- palette ----
  layers = signal<LayerInfo[]>([]);
  layersError = signal<string | null>(null);
  paletteQuery = signal('');

  // ---- architecture library (Stage 7) ----
  architectures = signal<ArchitectureInfo[]>([]);

  // ---- datasets, data preview & export (Stage 8) ----
  // `stage8` turns the new UI on only once the backend answers /datasets, so the
  // live app keeps working against an older backend (features just stay hidden).
  stage8 = signal(false);
  datasets = signal<DatasetInfo[]>([]);
  dataset = signal<string>('synthetic');
  dataPreview = signal<DataPreview | null>(null);
  dataModalOpen = signal(false);
  exportCode = signal<string>('');
  exportModalOpen = signal(false);
  exportCopied = signal(false);
  overlayBusy = signal(false);
  overlayError = signal<string | null>(null);

  // ---- Your text (Stage 18): a GPT learns it, then writes ----
  textData = signal<string>('');
  textError = signal<string | null>(null);
  genPrompt = signal('');
  genLength = signal(200);
  genTemperature = signal(0.8);
  /** Stage 29 — draw among the k most likely tokens (0 = all), and the most likely that make up p (1 = all) */
  genTopK = signal(0);
  genTopP = signal(1);
  /** 08.12 — text generation's settings as one value (kept with the project when they differ from the defaults) */
  genSettings = computed<GenSettings>(() => ({
    prompt: this.genPrompt(),
    length: this.genLength(),
    temperature: this.genTemperature(),
    top_k: this.genTopK(),
    top_p: this.genTopP(),
  }));
  genIsDefault = computed(() => sameSettings(this.genSettings(), DEFAULT_GEN));
  /** the settings before "Defaults": "Undo the reset" shows until something changes again */
  private genBefore = signal<GenSettings | null>(null);
  genUndoable = computed(() => !!this.genBefore() && this.genIsDefault());
  /** Stage 29 — how Your text becomes tokens, and how many tokens the BPE learns */
  tokenizer = signal<'char' | 'bpe'>('char');
  bpeVocab = signal(512);
  /** the BPE sizes to choose from (a project's own size too) */
  bpeSizes = computed(() => [...new Set([256, 512, 1024, 2048, 4096, this.bpeVocab()])].sort((a, b) => a - b));
  readonly TOP_K = [0, 5, 10, 20, 40, 100];
  readonly TOP_P = [1, 0.95, 0.9, 0.8, 0.5];
  /** Stage 29 — what was read from a PDF or DOCX (a line under the text), and while it is being read */
  textNotice = signal<string | null>(null);
  textReading = signal(false);
  genBusy = signal(false);
  genError = signal<string | null>(null);
  genResult = signal<GenerateResult | null>(null);
  private genSeed = 0;
  /** the text's different characters (code points, as the backend counts them) */
  textDistinct = computed(() => new Set(Array.from(this.textData())).size);
  /** Stage 29 — the vocabulary "Fit vocabulary" gives the network: the text's characters, or the BPE's tokens
   * (known once the preview has learned them) */
  textVocabWanted = computed<number | null>(() => {
    if (this.tokenizer() !== 'bpe') return this.textDistinct();
    const p = this.dataPreview();
    return p?.tokenizer === 'bpe' && p.bpe_size ? p.bpe_size : null;
  });
  /** how many tokens the network scores: its LM head (else its Embedding) */
  networkVocab = computed(() => {
    const head = this.nodes().find((n) => n.type === 'LMHead');
    const emb = this.nodes().find((n) => n.type === 'Embedding');
    const v = head ? head.params['vocab'] : emb ? emb.params['num_embeddings'] : null;
    return typeof v === 'number' ? v : null;
  });

  // ---- your data (Stage 9's rows; a table since Stage 27) ----
  /** your data as a table: read, edited and saved in the Data window, kept with the project */
  customTable = signal<DataTable | null>(null);
  /** each of its rows' part (0 training, 1 new data, 2 test), from the data preview */
  customParts = signal<number[] | null>(null);
  /** Stage 28 — how its columns feed the network, as you wired them (null: Stage 9's rule — every number and
   * category column but the last feeds the Input, the last is the target) */
  customMapping = signal<ColumnMapping | null>(null);
  /** the wiring in use */
  customWiring = computed(() => this.customMapping() ?? defaultMapping(this.customTable()));
  /** what your table asks the network to learn: classes or a number (null: no target yet) */
  customTask = computed(() => targetTask(this.customTable(), this.customWiring()));
  /** the network as the wiring's checks see it: its Input, how many numbers it gives, the layer that sets them */
  netInfo = computed<NetInfo | null>(
    () => {
      const g = activeGraph(this.nodes(), this.edges());
      return netInfoOf(g.nodes, g.edges, this.shapeById());
    },
    { equal: (a, b) => JSON.stringify(a) === JSON.stringify(b) },
  );
  /** what the checks say of the wiring (errors stop training) */
  customIssues = computed(() => {
    const t = this.customTable();
    return t && t.columns.length ? checkWiring(t, this.customWiring(), this.netInfo()) : [];
  });
  /** rows, and no error in the wiring: the preview and training can take your table */
  customReady = computed(() => !!this.customTable()?.rows.length && wiringOk(this.customIssues()));
  /** a number that changes with your table or its wiring: what the live check follows (not the table itself) */
  private dataSeq = 0;
  private dataKey = computed(() => {
    this.customTable();
    this.customMapping();
    return ++this.dataSeq;
  });
  // ---- your own layers (Stage 31) ----
  /** My layers kept in this browser */
  myLibrary = signal<CustomLayer[]>(loadLibrary());
  /** My layers kept with the open project */
  projectLayers = signal<CustomLayer[]>([]);
  /** the palette's My layers: this browser's and the project's (the project's version of one wins), as searched */
  myLayers = computed(() => {
    const q = this.paletteQuery().trim().toLowerCase();
    const all = mergeLayers(this.myLibrary(), this.projectLayers());
    return q ? all.filter((l) => `${l.name} ${l.formula} ${l.description}`.toLowerCase().includes(q)) : all;
  });
  /** the formula editor, while it is open */
  formulaDraft = signal<FormulaDraft | null>(null);
  /** Stage 33 — the growing network's window, its catalogue (the backend's texts, in the page's language) and the
   * grown network the project keeps */
  growOpen = signal(false);
  growCatalog = signal<GrowCatalog | null>(null);
  growError = signal<string | null>(null);
  projectGrowing = signal<GrowSaved | null>(null);
  /** 08.12 — the growing window's settings, kept with the project as they change (null: its defaults) */
  projectGrowSettings = signal<GrowSettings | null>(null);
  /** the graph as training sees it, for growing on the project's rows (null: no Input yet) */
  growSpec = computed<GraphSpec | null>(() =>
    this.growOpen() && this.nodes().some((n) => n.type === 'Input' && !n.disabled) ? this.toSpec() : null,
  );
  growDataset = computed(() => this.datasets().find((d) => d.id === this.dataset())?.name ?? this.dataset());
  /** Stage 34 — a growing network node needs the growth rules' catalogue for its inspector */
  private growCatalogAsked = false;
  private readonly growNodeCatalog = effect(() => {
    if (this.nodes().some((n) => n.type === 'GrowingNet') && !untracked(this.growCatalog) && !this.growCatalogAsked) {
      this.growCatalogAsked = true;
      untracked(() => this.loadGrowCatalog());
    }
  });
  /** the project's rows are pictures (MNIST, CIFAR-10): a growing network leaves them as they are by default */
  growImages = computed(() => this.datasets().find((d) => d.id === this.dataset())?.kind === 'real');
  /** Stage 35 — «Hybrids»: evolution tunes how the network trains; the window, its settings and the journal of the
   * last search, both kept with the project */
  hybridsOpen = signal(false);
  projectHybrids = signal<HybridJournal | null>(null);
  projectHybridSettings = signal<HybridSettings | null>(null);
  /** the graph as training sees it, while the window is open (null: no Input yet) */
  hybridsSpec = computed<GraphSpec | null>(() =>
    this.hybridsOpen() && this.nodes().some((n) => n.type === 'Input' && !n.disabled) ? this.toSpec() : null,
  );
  /** the activations that are formulas: what a layer of yours can start from */
  formulaParents = computed(() => this.layers().filter((l) => !!l.formula));
  formulaFamilies = computed(() => FAMILIES.map((f) => ({ key: f.key, name: this.famName(f.key) })));
  /** a word after My layers changed (saved, removed) */
  mineNotice = signal<string | null>(null);
  /** Stage 32 — a chain saved as a layer of yours (or a block of yours, renamed): while its sheet is open */
  blockDraft = signal<{
    mode: 'new' | 'edit';
    key?: string;
    name: string;
    description: string;
    layers: { type: string; params: Record<string, unknown> }[];
    replace: boolean;
  } | null>(null);

  // ---- Stage 31 (addition): every optimizer, and the hint card on hover ----
  readonly DECAY_CHOICES = DECAY_CHOICES;
  /** a layer's description without the docstring's ``code`` marks */
  readonly plainDoc = plainDoc;
  /** every optimizer with its texts in the page's language (GET /optimizers) */
  optimizers = signal<OptimizerInfo[]>([]);
  optimizerGroups = computed(() => groupOptimizers(this.optimizers()));
  /** the optimizer and its weight decay: kept with the training settings the project carries */
  optimizer = computed(() => optimizerOf(this.trainExtra()));
  optimizerInfo = computed(() => this.optimizers().find((o) => o.id === this.optimizer()) ?? null);
  weightDecay = computed(() => decayOf(this.trainExtra(), this.optimizerInfo()));
  /** the chosen optimizer's usual learning rate, when the one set is ten times or more away from it */
  lrAdvice = computed(() => {
    const o = this.optimizerInfo();
    return o && lrFarFrom(this.lr(), o.lr) ? o.lr : null;
  });
  /** the list of optimizers while it is open; the chosen one's full card in the panel */
  optOpen = signal(false);
  optMore = signal(false);
  /** the card beside the layer or optimizer under the pointer (or the keyboard's focus) */
  hint = signal<HintCard | null>(null);
  private hintTimer: ReturnType<typeof setTimeout> | null = null;
  /** how long the pointer rests on an item before its card shows (ms; the keyboard's focus shows it at once) */
  hintDelay = 350;

  // ---- your table as price candles (Stage 30) ----
  /** how the "candles" dataset reads your table (the same table as Your data) */
  candleSettings = signal<CandleSettings>(readCandleSettings(null));
  /** what the run trained last says over the held-out period, while it is asked, and why it could not */
  candlePred = signal<CandlePredictions | null>(null);
  candlePredBusy = signal(false);
  candlePredError = signal<string | null>(null);
  /** the table's columns, to choose the candles' columns from */
  tableColumns = computed(() => this.customTable()?.columns.map((c) => c.name) ?? []);
  /** the run the period's predictions come from: the last training on candles */
  candleRun = computed(() => (this.dataset() === 'candles' ? (this.trainResult()?.run_id ?? null) : null));
  /** a built-in dataset in the Data window: the network it is shown for */
  dataSpec = signal<GraphSpec | null>(null);
  private previewTimer: ReturnType<typeof setTimeout> | null = null;

  // ---- live training + checkpoints (Stage 11) ----
  liveLoss = signal<number[]>([]);
  liveAcc = signal<number[]>([]);
  /** Stage 15 — held-out accuracy per epoch while training streams. */
  liveValAcc = signal<number[]>([]);
  saveCheckpoint = signal(false);
  resumeCheckpoint = signal(false);

  // ---- GPU as an explicit opt-in (Stage 12) ----
  cudaAvailable = signal(false); // from /health — the Device picker only shows when true
  device = signal<'cpu' | 'cuda' | 'auto'>('cpu');

  // ---- projects: save / open / autosave (Stage 13) ----
  projectName = signal(this.T().msg.untitled);
  projectDesc = signal('');
  private projectCreated = signal<string | null>(null);
  /** Training settings without an editor control (optimizer, seed, …), kept as loaded. */
  private trainExtra = signal<Record<string, unknown>>({});
  origin = signal<ProjectOrigin>('new');
  localId = signal<string | null>(null);
  serverSlug = signal<string | null>(null);
  private savedFp = signal<string | null>(null);
  dirty = signal(false);
  lastAutosave = signal<Date | null>(null);
  autosaveError = signal<string | null>(null);
  projectsOpen = signal(false);
  localProjects = signal<LocalProjectMeta[]>([]);
  serverEnabled = signal(false); // from /health — the server section only shows when true
  serverProjects = signal<ProjectSummary[]>([]);
  serverError = signal<string | null>(null);
  serverBusy = signal(false);
  notice = signal<Notice | null>(null);
  dropHover = signal(false);
  private store = ProjectStorage.browser();
  private autosaveTimer: ReturnType<typeof setTimeout> | null = null;
  private autosaveArmed = false;
  private noticeTimer: ReturnType<typeof setTimeout> | null = null;

  // ---- graph ----
  nodes = signal<EditorNode[]>([]);
  edges = signal<EditorEdge[]>([]);
  selectedId = signal<string | null>(null);
  connectFrom = signal<string | null>(null);

  // ---- smart connections (Stage 14) ----
  /** the selected connection, as "source->target" */
  selectedEdge = signal<string | null>(null);
  /** the live build after each edit: shapes on the nodes, transforms on the wires */
  analysis = signal<BuildResult | null>(null);
  /** why the graph does not build yet (soft: shown without pressing Build) */
  analysisError = signal<GraphErrorInfo | null>(null);
  /** where the last explicit Build / Train failed (for the red highlight) */
  runErrorInfo = signal<GraphErrorInfo | null>(null);
  connOptions = signal<ConnectionOptions | null>(null);
  connError = signal<string | null>(null);

  // ---- clear errors with fixes (Stage 21) ----
  /** the live check after each edit: every problem and warning, explained, with checked fixes */
  diagnosis = signal<Diagnosis | null>(null);
  problemsOpen = signal(true);
  problemsAll = signal(false);
  /** the problem the canvas points at (pulsing outline) */
  focusKey = signal<string | null>(null);
  /** a glossary word opened under a problem */
  openTerm = signal<{ key: string; term: string; label: string } | null>(null);
  fixNote = signal<string | null>(null);
  libraryFlash = signal(false);
  private fixNoteTimer: ReturnType<typeof setTimeout> | null = null;
  readonly PROBLEMS_SHOWN = PROBLEMS_SHOWN;
  /** The server runs an older backend than this page (a restart updates it). */
  backendOutdated = signal(false);
  private analysisTimer: ReturnType<typeof setTimeout> | null = null;
  private analysisSeq = 0;

  // ---- view ----
  pan = signal<{ x: number; y: number }>({ x: DEFAULT_VIEW.pan_x, y: DEFAULT_VIEW.pan_y });
  zoom = signal(DEFAULT_VIEW.zoom);

  // ---- run ----
  busy = signal(false);
  buildResult = signal<BuildResult | null>(null);
  trainResult = signal<TrainResult | null>(null);
  runError = signal<string | null>(null);
  proposals = signal<AdapterProposal[]>([]);
  innerSel = signal<number | null>(null); // selected inner layer of a Block (Repeat) node

  // ---- train config ----
  epochs = signal(3);
  lr = signal(0.01);
  batchSize = signal(64);
  samples = signal(512);
  /** Stage 15 — share of rows held out for validation (the network never trains on them). */
  valFraction = signal(DEFAULT_VAL_FRACTION);
  valChoices = computed(() => this.choiceLabels(VAL_CHOICES, DEFAULT_VAL_FRACTION, this.T().checks.valOff));
  /** Stage 16 — share of rows kept for the final test (never trained on, not judged per epoch). */
  testFraction = signal(DEFAULT_TEST_FRACTION);
  testChoices = computed(() => this.choiceLabels(TEST_CHOICES, DEFAULT_TEST_FRACTION, this.T().checks.testOff));
  // ---- Stage 26: inside the model ----
  readonly MATRIX_MAX = MATRIX_MAX;
  readonly EARLY_CHOICES = EARLY_CHOICES;
  /** Early stopping's patience (0 = off): kept with the training settings the project carries. */
  earlyStop = computed(() => Math.max(0, Math.round(Number(this.trainExtra()['early_stop']) || 0)));
  insideOpen = signal(false);
  insideTab = signal<InsideTab>('errors');
  inspectRes = signal<InspectResult | null>(null);
  inspectBusy = signal(false);
  inspectError = signal<string | null>(null);
  actRes = signal<ActivationsResult | null>(null);
  actBusy = signal(false);
  actError = signal<string | null>(null);
  actIndex = signal(0);
  weightsAt = signal<number | null>(null);
  insideLayers = computed<LayerTrace[]>(() => this.trainResult()?.layers ?? []);
  /** Mistakes and activations for a classifier's run; every trained network's layers. */
  insideTabs = computed<InsideTab[]>(() => [
    ...(this.canInspect() ? (['errors', 'activations'] as InsideTab[]) : []),
    ...(this.insideLayers().length ? (['weights'] as InsideTab[]) : []),
  ]);
  shownTab = computed<InsideTab | null>(() => {
    const tabs = this.insideTabs();
    return tabs.includes(this.insideTab()) ? this.insideTab() : (tabs[0] ?? null);
  });
  shares = computed(() => cellShades(this.inspectRes()?.confusion ?? []));
  weightsIdx = computed(() => snapshotIndex(this.insideLayers()[0]?.epochs.length ?? 0, this.weightsAt()));
  actTotal = computed(() => this.actRes()?.samples || this.inspectRes()?.samples || 0);
  /** Stage 26: a drawing or row was tried — Activations can look at it too. */
  tryHasInput = signal(false);
  // ---- Stage 25: try the model ----
  runs = signal<TriedRun[]>([]);
  private runCount = 0;
  readonly DRAW_SIZE = DRAW_SIZE;
  tryRun = computed(() => {
    const id = this.trainResult()?.run_id;
    return (id && this.runs().find((r) => r.run_id === id)) || null;
  });
  canTry = computed(() => {
    const t = this.trainResult();
    const r = this.tryRun();
    return (
      !!t &&
      !!r &&
      (t.task === 'classification' || t.task === 'regression') &&
      !TOKEN_DATASETS.includes(r.dataset) &&
      r.dataset !== 'candles' // Stage 30: a window of scaled candles is no row to type in — the chart shows the period
    );
  });
  /** Mistakes and activations: a classifier's (Stage 28: a number to predict has no classes to mix up). */
  canInspect = computed(() => this.canTry() && this.trainResult()?.task === 'classification');
  /** Stage 28 — the run learned from your table: Try it takes a row of its values. */
  tryTable = computed(() => this.tryRun()?.columns ?? null);
  /** Stage 28 — the run being trained predicts a number: its badge shows R². */
  liveR2 = signal(false);
  tryPicture = computed(() => readsPictures(this.tryRun()?.inShape));
  /** How many numbers a typed row needs: every number of the Input's shape ([2, 3] takes 6, as the backend reads it). */
  tryRowSize = computed(() => {
    const sh = this.tryRun()?.inShape;
    return sh?.length ? sh.reduce((a, b) => a * b, 1) : 0;
  });
  tryRow = signal('');
  tryResult = signal<PredictResult | null>(null);
  tryCompare = signal<PredictResult | null>(null);
  compareRunId = signal<string | null>(null);
  compareRuns = computed(() =>
    this.runs().filter((r) => r.run_id !== this.tryRun()?.run_id && !TOKEN_DATASETS.includes(r.dataset)),
  );
  tryBusy = signal(false);
  tryError = signal<string | null>(null);
  compareLabel = computed(() => {
    const r = this.runs().find((x) => x.run_id === this.compareRunId());
    return r ? this.runLabel(r) : '';
  });
  tryCanvas = viewChild<ElementRef<HTMLCanvasElement>>('tryCanvas');
  trySeen = viewChild<ElementRef<HTMLCanvasElement>>('trySeen');
  private tryInput: { input?: number[]; image?: unknown[]; row?: (string | null)[] } | null = null;
  private tryPrev: { x: number; y: number } | null = null;
  private tryTimer: ReturnType<typeof setTimeout> | null = null;
  private tryCanvasReady: HTMLCanvasElement | null = null;
  /** The last final test (shown only while it belongs to the current weights). */
  testResult = signal<TestResult | null>(null);
  testBusy = signal(false);
  testError = signal<string | null>(null);
  /** Weights loaded from a file: Test checks them, the next Train starts from them. */
  loadedWeights = signal<{ run_id: string; name: string; info: WeightsInfo } | null>(null);
  weightsBusy = signal(false);

  // ---- interaction internals ----
  private mode: 'idle' | 'drag' | 'pan' | 'box' | 'mini' = 'idle';
  private lastX = 0;
  private lastY = 0;
  private seq = 0;

  constructor() {
    // Stage 27: your table edited in the Data window — its parts and its check against the network follow
    // (Stage 28: and its wiring; a wiring with errors shows them in the window instead of a preview)
    effect(() => {
      this.dataKey(); // only an edit of the table or its wiring runs this (opening the window previews itself)
      const ready = this.customReady();
      this.candleSettings(); // Stage 30: and how the candles are read
      if (untracked(() => this.dataset()) === 'candles') this.netInfo(); // and what the network takes: the facts are its own
      untracked(() => {
        if (this.previewTimer) clearTimeout(this.previewTimer);
        this.previewTimer = null;
        if (this.dataModalOpen() && this.dataset() === 'candles') {
          this.candlePred.set(null); // it spoke of other windows
          this.candlePredError.set(null);
          if (!this.customTable()?.rows.length) {
            this.dataPreview.set(null);
            this.customParts.set(null);
            return;
          }
          this.previewTimer = setTimeout(() => this.previewData(), 400);
          return;
        }
        if (!this.dataModalOpen() || this.dataset() !== 'custom') return;
        if (!ready) {
          this.customParts.set(null);
          this.dataPreview.set(null);
          this.overlayError.set(null); // it spoke of the table before this edit
          return;
        }
        this.previewTimer = setTimeout(() => this.previewData(), 400);
      });
    });
    this.api.layers().subscribe({
      next: (ls) => this.layers.set(ls),
      error: (e) => this.layersError.set(this.errMsg(e)),
    });
    this.loadOptimizers();
    this.api.architectures().subscribe({
      next: (a) => this.architectures.set(a),
      error: () => this.architectures.set([]), // non-fatal: the templates menu just stays hidden
    });
    this.api.datasets().subscribe({
      next: (ds) => {
        this.datasets.set(ds);
        if (ds.length) {
          // Keep a restored project's dataset; otherwise start on the first one. That
          // swap is housekeeping, not an edit, so a clean project stays clean.
          if (!ds.some((d) => d.id === this.dataset())) {
            const wasClean = !this.isDirtyNow();
            this.dataset.set(ds[0].id);
            if (wasClean) this.savedFp.set(this.currentFp());
          }
          this.stage8.set(true); // backend supports Stage 8 — show the dataset picker, Data & Export
        }
      },
      error: () => this.stage8.set(false), // older backend: hide the Stage 8 UI, app still works
    });
    this.api.health().subscribe({
      next: (h) => {
        this.cudaAvailable.set(!!h.cuda_available);
        this.backendOutdated.set((h.api ?? 0) < REQUIRED_API);
        this.serverEnabled.set(!!h.server_projects);
      },
      error: () => {
        this.cudaAvailable.set(false);
        this.serverEnabled.set(false);
      },
    });

    // Bring back the autosaved draft (your work survives a reload); first visit -> the example.
    const restored = this.restoreAutosave();
    if (restored !== 'restored') this.startFresh(this.exampleSnapshot());
    effect(() => {
      this.snapshot(); // track every piece of project state...
      if (this.autosaveArmed) this.scheduleAutosave(); // ...and save a draft shortly after a change
    });
    effect(() => {
      this.graphKey(); // layers, parameters and connections — not positions...
      this.scheduleAnalysis(); // ...rebuild shortly after a change: live shapes and transforms
    });
    this.autosaveArmed = restored !== 'pending';

    // Stage 23: each edit becomes an undo step once it settles
    effect(() => {
      this.historyState();
      untracked(() => this.scheduleRecord());
    });
    afterNextRender(() => this.watchViewport());

    // Stage 22: "as the system" follows the system's light / dark switch while the page is open
    paintTheme(this.themeEnv, this.theme(), false);
    try {
      window.matchMedia?.('(prefers-color-scheme: dark)').addEventListener('change', (e) => {
        if (this.themeMode() !== 'auto') return;
        const t: Theme = e.matches ? 'dark' : 'light';
        this.theme.set(t);
        paintTheme(this.themeEnv, t, true);
      });
    } catch {
      /* an old browser without change events: the theme updates on the next load */
    }
  }

  // ------------------------------------------------------------ the look (Stage 22)
  setThemeMode(m: ThemeMode): void {
    this.themeMode.set(m);
    this.theme.set(setMode(this.themeEnv, m));
  }

  themeTitle(m: ThemeMode): string {
    const d = this.T().msg;
    return m === 'light' ? d.themeLight : m === 'dark' ? d.themeDark : d.themeAuto;
  }

  themeIcon(m: ThemeMode): string {
    return m === 'light' ? 'sun' : m === 'dark' ? 'moon' : 'auto';
  }

  setNodeView(v: NodeView): void {
    this.nodeView.set(v);
    setView(this.themeEnv, v);
  }

  toggleMotion(): void {
    const on = !this.motion();
    this.motion.set(on);
    setMotion(this.themeEnv, on);
  }

  /** The dotted grid moves and scales with the canvas (two layers: fine dots, every fifth bolder). */
  gridPos = computed(() => {
    const p = this.pan();
    return `${p.x}px ${p.y}px, ${p.x}px ${p.y}px`;
  });
  gridSize = computed(() => {
    const z = this.zoom();
    return `${110 * z}px ${110 * z}px, ${22 * z}px ${22 * z}px`;
  });

  /** A node's height: the wires end at its ports. */
  readonly NODE_H = NODE_H;

  private layerByType = computed(() => new Map(this.layers().map((l) => [l.type, l])));

  /** node id -> its family (colour, icon) and the icon it shows */
  private famById = computed(() => {
    const byType = this.layerByType();
    const m = new Map<string, Family>();
    for (const n of this.nodes()) {
      const cat = byType.get(n.type)?.category;
      const fam = familyOf(cat);
      m.set(n.id, { ...fam, icon: iconOf(n.type, cat) });
    }
    return m;
  });

  famOf(n: EditorNode): Family {
    return this.famById().get(n.id) ?? familyOf(null);
  }

  famVar(key: string): string {
    return `var(--fam-${key})`;
  }

  layerIcon(l: LayerInfo): string {
    return iconOf(l.type, l.category);
  }

  famKey(l: LayerInfo): string {
    return familyOf(l.category).key;
  }

  archLookOf(a: ArchitectureInfo): { family: string; icon: string } {
    return archLook(a.category);
  }

  /** The palette: layers grouped by family, in a fixed order. */
  paletteGroups = computed(() => groupByFamily(this.filteredLayers()));

  /** The families on the canvas, for the small legend. */
  legend = computed(() => {
    const keys = new Set<string>();
    const out: Family[] = [];
    for (const n of this.nodes()) {
      const f = this.famById().get(n.id);
      if (f && !keys.has(f.key)) {
        keys.add(f.key);
        out.push(f);
      }
    }
    return out.slice(0, 10);
  });

  /** Each node's place in the training wave (0 at the inputs … 1 at the deepest node). */
  waveByNode = computed(() =>
    waveOf(
      graphDepths(
        this.nodes().map((n) => n.id),
        this.edges().map((e) => [e.source, e.target] as const),
      ),
    ),
  );

  /** node id -> its parameter count (the detailed view's badge) */
  paramsByNode = computed(() => new Map((this.liveBuild()?.layers ?? []).map((l) => [l.id, l.num_params])));

  /** The node the training result shows on: the (first) Output. */
  outputId = computed(() => this.nodes().find((n) => n.type === 'Output')?.id ?? null);

  /** A run is streaming: the canvas shows the wave, the Output its progress ring. */
  training = computed(() => this.trainLive() !== null);
  /** The wave shows: a run streams, animations are on, and the system does not ask for less motion. */
  waveOn = computed(() => this.training() && this.motion() && !this.reduceMotion);

  trainPct = computed(() => {
    const t = this.trainLive();
    return t ? progressOf(t.step, t.total) : 0;
  });

  /** The progress ring around the Output's icon (a circle with pathLength 100). */
  ringDash = computed(() => `${(this.trainPct() * 100).toFixed(1)} 100`);

  trainPctText = computed(() => {
    const t = this.trainLive();
    return t?.total ? `${Math.floor(this.trainPct() * 100)} %` : t ? `step ${t.step}` : '';
  });

  /** What the Output node says: the run's progress while it trains, the result after. */
  outputBadge = computed<{ text: string; title: string; good: boolean; live: boolean } | null>(() => {
    const live = this.trainLive();
    if (live) {
      const acc = live.valAcc ?? live.acc;
      if (this.liveR2() && acc != null) {
        return { text: `R² ${this.dec(acc, 2)}`, title: this.T().msg.badgeTrainingR2(live.epoch, live.epochs), good: false, live: true };
      }
      return {
        text: acc != null ? `${this.dec(acc * 100, 1)} %` : `${Math.floor(this.trainPct() * 100)} %`,
        title: this.T().msg.badgeTraining(live.epoch, live.epochs, acc != null),
        good: false,
        live: true,
      };
    }
    const t = this.trainResult();
    if (!t) return null;
    if (this.isGenerative(t.task)) {
      const err = t.final_val_loss ?? t.final_loss ?? NaN; // Stage 26: a run that broke down has no loss
      return { text: this.T().msg.badgeErr(this.dec(err, 3)), title: this.T().msg.badgeError(this.dec(err, 3)), good: t.fit === 'generalises', live: false };
    }
    const acc = t.final_val_accuracy ?? t.final_accuracy;
    if (t.metric === 'r2') {
      // Stage 28: a number to predict — R² (1 = every value right) and the average error in the target's units
      return {
        text: `R² ${this.dec(acc, 2)}`,
        title: this.T().msg.badgeR2(this.sig(acc, 3), this.sig(t.final_val_mae ?? t.final_mae)),
        good: t.final_val_accuracy != null && t.fit === 'generalises',
        live: false,
      };
    }

    return {
      text: `${this.dec(acc * 100, 1)} %`,
      title: t.final_val_accuracy != null ? this.T().msg.badgeAccNew(this.dec(acc, 3)) : this.T().msg.badgeAccTrain(this.dec(acc, 3)),
      good: t.final_val_accuracy != null && t.fit === 'generalises',
      live: false,
    };
  });

  /** The detailed view's line of key settings. */
  keyLine(n: EditorNode): string {
    if (n.type === 'Repeat') return this.innerSummary(n);
    if (n.type === 'Formula') return this.formulaLine(n.params); // Stage 31
    return keyParams(n.params, this.layerByType().get(n.type)?.params);
  }

  /** A node's second line: its id — and in the detailed view its key settings after it. */
  subLine(n: EditorNode): string {
    if (this.nodeView() !== 'detailed') return n.id;
    const k = this.keyLine(n);
    return k ? `${n.id} · ${k}` : n.id;
  }

  /** A connection lights up under the pointer, when selected, or when its node is hovered. */
  isLit(e: { id: string; source: string; target: string }): boolean {
    const h = this.hoverNode();
    return e.id === this.hoverEdge() || e.id === this.selectedEdge() || (!!h && (e.source === h || e.target === h));
  }

  /** The data-flow animation on the lit wires (hovered, selected, of the hovered node). Not while
   * training: redrawing the wires then cost ~2 % of the training speed (measured; the browser shares
   * the processor) — the wires glow still, and the wave on the nodes shows the batch passing. */
  flowOn(e: { id: string; source: string; target: string }): boolean {
    if (!this.motion() || this.training() || this.edges().length > MAX_FLOW_EDGES) return false;
    return this.isLit(e);
  }

  /** The tensor shape on a wire: always in the detailed view, else when a transform or the pointer is there. */
  showBadge(e: { id: string; source: string; target: string; label: string; shape: string }): boolean {
    if (!e.label && !e.shape) return false;
    return this.nodeView() === 'detailed' || !!e.label || this.isLit(e);
  }

  isSecOpen(key: string): boolean {
    return !this.secClosed()[key];
  }

  toggleSec(key: string): void {
    this.secClosed.update((s) => ({ ...s, [key]: !s[key] }));
  }

  /** The inspector's groups for the selected layer. */
  selectedGroups = computed(() => groupParams(this.selectedInfo()?.params ?? []));

  /** The same groups for a block's inner layer. */
  groupsOf(defs: readonly ParamDef[]): ReturnType<typeof groupParams> {
    return groupParams(defs);
  }

  /** How a parameter is edited: a switch, segments, a list, a slider or a plain field. */
  paramKind(p: ParamDef): 'switch' | 'seg' | 'select' | 'range' | 'number' | 'list' | 'text' | 'formula' | 'coeffs' | 'weights' | 'growrules' {
    if (p.type === 'formula' || p.type === 'coeffs' || p.type === 'weights' || p.type === 'growrules') return p.type; // Stage 31; 32; 34
    if (p.type === 'bool') return 'switch';
    if (p.choices?.length) {
      const words = p.choice_labels?.length === p.choices.length ? p.choice_labels : p.choices; // Stage 34: their names
      return words.length <= 4 && words.every((c) => c.length <= 12) ? 'seg' : 'select';
    }
    if ((p.type === 'int' || p.type === 'float') && p.min != null && p.max != null && p.max > p.min) return 'range';
    if (p.type === 'int' || p.type === 'float') return 'number';
    if (p.type === 'intlist') return 'list';
    return 'text';
  }

  /** A parameter's value as its field shows it (lists as "1, 28, 28"). */
  paramValue(params: Record<string, unknown>, p: ParamDef): string | number | boolean {
    const v = params[p.name] ?? p.default;
    if (p.type === 'intlist') return Array.isArray(v) ? v.join(', ') : String(v ?? '');
    return v as string | number | boolean;
  }

  rangeStep(p: ParamDef): number {
    return p.type === 'int' ? 1 : Math.max((Number(p.max) - Number(p.min)) / 100, 1e-6);
  }

  rangePctOf(p: ParamDef, v: unknown): string {
    return rangePct(Number(p.min), Number(p.max), Number(v));
  }

  ladderIdx(steps: readonly number[], v: number): number {
    return nearestIndex(steps, v);
  }

  ladderPct(steps: readonly number[], v: number): string {
    return ladderPct(steps, v);
  }

  /** One setter for a field of the node inspector: a node's parameter, or one of its block's inner layers. */
  setP(nodeId: string, inner: number | null, p: ParamDef, raw: unknown): void {
    if (inner == null) this.setParam(nodeId, p, raw);
    else this.setInnerParam(inner, p, raw);
  }

  /** The area under a sparkline (its points closed along the bottom). */
  areaOf(points: string): string {
    return points ? `${points} 216,60 4,60` : '';
  }

  /** Steps arrive together once per frame: one redraw for many of them. */
  private applySteps(items: TrainEvent[]): void {
    const losses: number[] = [];
    let last = 0;
    for (const e of items) {
      if (e.loss != null) losses.push(e.loss);
      if (e.step != null) last = e.step;
    }
    if (losses.length) this.liveLoss.update((a) => a.concat(losses));
    if (last) this.trainLive.update((t) => (t ? { ...t, step: last } : t));
  }

  // ---------------------------------------------------------------- derived
  selectedNode = computed(() => this.nodes().find((n) => n.id === this.selectedId()) ?? null);

  selectedInfo = computed<LayerInfo | null>(() => {
    const n = this.selectedNode();
    return n ? this.layers().find((l) => l.type === n.type) ?? null : null;
  });

  // Palette filtered by the search box (by label, type or category) — the
  // catalogue is now 29 layers, so a filter keeps it navigable.
  filteredLayers = computed<LayerInfo[]>(() => {
    const q = this.paletteQuery().trim().toLowerCase();
    const ls = this.layers();
    if (!q) return ls;
    return ls.filter(
      (l) =>
        l.label.toLowerCase().includes(q) ||
        l.type.toLowerCase().includes(q) ||
        l.category.toLowerCase().includes(q),
    );
  });

  // ---- Block (Repeat) node: the inner linear chain it stamps N times ----
  blockLayers = computed<{ type: string; params: Record<string, unknown> }[]>(() => {
    const n = this.selectedNode();
    return n?.type === 'Repeat' ? ((n.params['layers'] as { type: string; params: Record<string, unknown> }[]) ?? []) : [];
  });

  // Layer types allowed inside a block: no Input/Output (io), no merges, no nested blocks.
  innerTypes = computed<string[]>(() =>
    this.layers()
      .filter((l) => l.category !== 'io' && l.category !== 'merge' && l.type !== 'Repeat')
      .map((l) => l.type),
  );

  /** The explicit Build's result, else the live one. */
  liveBuild = computed(() => this.buildResult() ?? this.analysis());

  shapeById = computed(() => {
    const map = new Map<string, number[] | null>();
    const b = this.liveBuild();
    if (b) for (const s of b.layers) map.set(s.id, s.out_shape);
    // Stage 21: a broken graph still shows the shapes worked out before the problem
    else for (const [id, sh] of Object.entries(this.diagnosis()?.shapes ?? {})) map.set(id, sh);
    return map;
  });

  // (27.12: a broken graph still shows what its connections do, as far as it could be worked out)
  edgeInfo = computed(
    () => new Map((this.liveBuild()?.edges ?? this.diagnosis()?.edges ?? []).map((e) => [`${e.source}->${e.target}`, e])),
  );

  /** Where the current problem is: the explicit Build's error first, else the live one. */
  private problem = computed(() => this.runErrorInfo() ?? this.analysisError());

  // ---- Stage 21: every problem, highlighted where it is ----
  /** What the Problems panel lists: the explicit Build / Train error first, then the live ones, then warnings. */
  problemList = computed<Problem[]>(() => {
    const d = this.diagnosis();
    const out: Problem[] = [];
    const run = this.runErrorInfo();
    if (run?.code) out.push(this.asProblem(run));
    for (const p of [...(d?.problems ?? []), ...(d?.warnings ?? [])]) {
      if (!out.some((q) => this.problemKey(q) === this.problemKey(p))) out.push(p);
    }
    if (!d && !run?.code) {
      const soft = this.problem(); // an older backend: its one message, without the catalogue
      if (soft) out.push(this.asProblem(soft));
    }
    return out;
  });
  errorCount = computed(() => this.problemList().filter((p) => p.severity !== 'warning').length);
  warningCount = computed(() => this.problemList().filter((p) => p.severity === 'warning').length);
  shownProblems = computed(() =>
    this.problemsAll() ? this.problemList() : this.problemList().slice(0, PROBLEMS_SHOWN),
  );
  /** node id -> the worst problem on it (a layer inside a block marks the block) */
  issueByNode = computed(() => {
    const m = new Map<string, 'error' | 'warning'>();
    for (const p of this.problemList()) {
      const ids = p.node_id ? [p.node_id] : [];
      if (p.code === 'unused_branch' && p.fixes[0]) {
        for (const o of p.fixes[0].ops) if (o.op === 'remove_node') ids.push(String(o['node']));
      }
      for (const id of ids) if (m.get(id) !== 'error') m.set(id, p.severity === 'warning' ? 'warning' : 'error');
    }
    return m;
  });
  issueByEdge = computed(() => {
    const m = new Map<string, 'error' | 'warning'>();
    for (const p of this.problemList()) {
      if (p.edge?.length !== 2) continue;
      const k = `${p.edge[0]}->${p.edge[1]}`;
      if (m.get(k) !== 'error') m.set(k, p.severity === 'warning' ? 'warning' : 'error');
    }
    return m;
  });
  private focused = computed(() => this.problemList().find((p) => this.problemKey(p) === this.focusKey()) ?? null);
  focusNode = computed(() => {
    const p = this.focused();
    return p && !(p.edge?.length === 2) ? p.node_id : null;
  });
  focusEdge = computed(() => {
    const e = this.focused()?.edge;
    return e?.length === 2 ? `${e[0]}->${e[1]}` : null;
  });

  edgeViews = computed(() => {
    const byId = new Map(this.nodes().map((n) => [n.id, n]));
    const info = this.edgeInfo();
    const selected = this.selectedEdge();
    const issues = this.issueByEdge();
    const focus = this.focusEdge();
    const fams = this.famById();
    const shapes = this.shapeById();
    const views: {
      id: string;
      source: string;
      target: string;
      d: string;
      mx: number;
      my: number;
      label: string;
      /** Stage 22: the tensor shape the target receives, for the wire */
      shape: string;
      /** Stage 22: the source's family colour */
      color: string;
      /** Stage 23: an end is switched off */
      off: boolean;
      auto: boolean;
      selected: boolean;
      problem: boolean;
      warn: boolean;
      focus: boolean;
      title: string;
    }[] = [];
    for (const e of this.edges()) {
      const s = byId.get(e.source);
      const t = byId.get(e.target);
      if (!s || !t) continue;
      const x1 = s.x + NODE_W / 2;
      const y1 = s.y + NODE_H;
      const x2 = t.x + NODE_W / 2;
      const y2 = t.y;
      const k = Math.max(36, Math.abs(y2 - y1) / 2);
      const id = `${e.source}->${e.target}`;
      const live = info.get(id);
      const pinned = !!e.transform && e.transform !== AUTO;
      const label = live?.label ?? (pinned ? (e.transform as string) : '');
      const inOut = live ? ` · [${live.in_shape.join('×')}] → [${live.out_shape.join('×')}]` : '';
      const arriving = live?.out_shape ?? shapes.get(e.source) ?? null;
      views.push({
        id,
        source: e.source,
        target: e.target,
        d: `M ${x1} ${y1} C ${x1} ${y1 + k}, ${x2} ${y2 - k}, ${x2} ${y2}`,
        mx: (x1 + x2) / 2, // the curve's midpoint (its control points share the ends' x)
        my: (y1 + y2) / 2,
        label,
        shape: arriving ? arriving.join('×') : '',
        color: `var(--fam-${fams.get(e.source)?.key ?? 'other'})`,
        off: !!s.disabled || !!t.disabled,
        auto: live ? live.auto : !pinned,
        selected: id === selected,
        problem: issues.get(id) === 'error',
        warn: issues.get(id) === 'warning',
        focus: id === focus,
        title: `${e.source} → ${e.target}${label ? ' · ' + label : ''}${inOut}${this.T().msg.clickToSetUp}`,
      });
    }
    return views;
  });

  // ---- the connection inspector ----
  selectedEdgeObj = computed(() => {
    const key = this.selectedEdge();
    return key ? (this.edges().find((e) => `${e.source}->${e.target}` === key) ?? null) : null;
  });

  selectedEdgeInfo = computed<EdgeSummary | null>(() => {
    const key = this.selectedEdge();
    return key ? (this.edgeInfo().get(key) ?? null) : null;
  });

  /** The option matching the selected connection's pinned transform (null on auto). */
  currentOption = computed<ConnectionOption | null>(() => {
    const e = this.selectedEdgeObj();
    if (!e?.transform || e.transform === AUTO) return null;
    return this.connOptions()?.options.find((o) => o.transform === e.transform) ?? null;
  });

  /** What "auto" does right now, for the selector's first entry. */
  autoSummary = computed(() => {
    const o = this.connOptions();
    if (!o?.auto_transform) return '';
    if (o.auto_transform === 'none') return this.T().msg.autoNoChange;
    const label = o.options.find((x) => x.transform === o.auto_transform)?.label ?? o.auto_transform;
    return this.T().msg.autoNow(label, o.auto_out_shape ? o.auto_out_shape.join('×') : '');
  });

  // layers, parameters and connection settings — what the live build depends on (not positions)
  private graphKey = computed(() =>
    JSON.stringify({
      n: this.nodes().map((n) => [n.id, n.type, n.params, !!n.disabled]),
      e: this.edges().map((e) => [e.source, e.target, e.transform ?? AUTO, e.params ?? {}]),
      i: this.nodes().length,
      // Stage 21: the live check also asks whether the chosen data and settings would refuse the network
      t: [
        this.dataset(),
        this.lr(),
        this.batchSize(),
        this.samples(),
        this.valFraction(),
        this.testFraction(),
        this.dataset() === 'custom' || this.dataset() === 'candles' ? this.dataKey() : 0, // Stage 28: your table and its wiring
        this.dataset() === 'candles' ? JSON.stringify(this.candleSettings()) : '', // Stage 30: read as candles
        this.optimizer(), // Stage 31 (addition): L-BFGS refuses a generative network; the learning rate is judged per optimizer
        this.textData().length,
        this.dataset() === 'text' ? `${this.tokenizer()}:${this.bpeVocab()}` : '', // Stage 29
      ],
    }),
  );

  canvasTransform = computed(() => {
    const p = this.pan();
    return `translate(${p.x}px, ${p.y}px) scale(${this.zoom()})`;
  });

  // Live training curves (Stage 11): prefer the streamed arrays, else the final result.
  curveLoss = computed(() => {
    const live = this.liveLoss();
    return live.length ? live : (this.trainResult()?.loss_curve ?? []);
  });
  curveAcc = computed(() => {
    const live = this.liveAcc();
    return live.length ? live : (this.trainResult()?.acc_curve ?? []);
  });
  curveValAcc = computed(() => {
    const live = this.liveValAcc();
    return live.length ? live : (this.trainResult()?.val_acc_curve ?? []);
  });

  lossPoints = computed(() => this.pointsOf(this.curveLoss(), false));
  // Accuracy on a fixed 0..1 axis so the height reads as accuracy.
  accPoints = computed(() => this.pointsOf(this.curveAcc(), true));
  valAccPoints = computed(() => this.pointsOf(this.curveValAcc(), true));
  /** Stage 15 — the picker's label for a share that is not one of its choices (from a project). */
  valChoiceMissing = computed(() => !VAL_CHOICES.some((c) => c.value === this.valFraction()));
  testChoiceMissing = computed(() => !TEST_CHOICES.some((c) => c.value === this.testFraction()));
  /** Stage 16 — the weights Test and Save weights act on: the last training, else the loaded file. */
  currentRunId = computed(() => this.trainResult()?.run_id ?? this.loadedWeights()?.run_id ?? null);
  /** The final test, while it still belongs to the current weights. */
  shownTest = computed(() => {
    const t = this.testResult();
    return t && t.run_id === this.currentRunId() ? t : null;
  });

  // Everything a project file holds, as one value (autosave tracks it).
  private snapshot = computed<EditorSnapshot>(() => {
    const p = this.pan();
    return {
      name: this.projectName(),
      description: this.projectDesc(),
      createdAt: this.projectCreated(),
      nodes: this.nodes(),
      edges: this.edges(),
      train: this.uiTrain(),
      trainExtra: this.trainExtra(),
      table: this.customTable(),
      view: { pan_x: p.x, pan_y: p.y, zoom: this.zoom() },
      ...(this.projectLayers().length ? { layers: this.projectLayers() } : {}), // Stage 31: My layers
      ...(this.projectGrowing() ? { growing: this.projectGrowing() } : {}), // Stage 33: the growing network
      ...(this.projectHybrids() ? { hybrids: this.projectHybrids() } : {}), // Stage 35: the last search's journal
      ...this.settingsPart(), // 08.12: the windows' settings, kept as they change
    };
  });

  /** 08.12 — the windows' settings a project keeps (defaults left out). */
  private settingsPart(): { settings?: EditorSettings } {
    const settings: EditorSettings = {};
    const grow = this.projectGrowSettings();
    if (grow) settings.grow = grow;
    const hybrids = this.projectHybridSettings();
    if (hybrids) settings.hybrids = hybrids;
    if (!this.genIsDefault()) settings.gen = this.genSettings();
    return Object.keys(settings).length ? { settings } : {};
  }

  /** 08.12 — text generation set up as given. */
  private applyGen(g: GenSettings): void {
    this.genPrompt.set(g.prompt);
    this.genLength.set(g.length);
    this.genTemperature.set(g.temperature);
    this.genTopK.set(g.top_k);
    this.genTopP.set(g.top_p);
  }

  /** 08.12 — text generation back to how it starts; "Undo the reset" brings the settings back. */
  resetGen(): void {
    if (this.genIsDefault()) return;
    this.genBefore.set(this.genSettings());
    this.applyGen(DEFAULT_GEN);
  }

  undoGenReset(): void {
    const before = this.genBefore();
    if (before) this.applyGen(before);
    this.genBefore.set(null);
  }

  /** 08.12 — every training setting is as a new project starts (the data aside). */
  trainIsDefault = computed(() => {
    const x = this.trainExtra();
    return (
      this.epochs() === DEFAULT_TRAIN.epochs &&
      this.lr() === DEFAULT_TRAIN.lr &&
      this.batchSize() === DEFAULT_TRAIN.batch_size &&
      this.samples() === DEFAULT_TRAIN.samples &&
      this.valFraction() === DEFAULT_VAL_FRACTION &&
      this.testFraction() === DEFAULT_TEST_FRACTION &&
      !this.saveCheckpoint() &&
      !this.resumeCheckpoint() &&
      this.device() === 'cpu' &&
      this.optimizer() === DEFAULT_OPTIMIZER &&
      !('weight_decay' in x) &&
      !x['early_stop']
    );
  });

  /** 08.12 — the training settings back to how a new project starts: epochs, the optimizer and its weight decay, the
   * learning rate, the batch, the samples, the checks, the early stop, the device, the checkpoints. The data and its
   * settings stay. One undo step (Ctrl+Z). */
  resetTrainDefaults(): void {
    if (this.trainIsDefault()) return;
    this.step(() => {
      this.epochs.set(DEFAULT_TRAIN.epochs);
      this.lr.set(DEFAULT_TRAIN.lr);
      this.batchSize.set(DEFAULT_TRAIN.batch_size);
      this.samples.set(DEFAULT_TRAIN.samples);
      this.valFraction.set(DEFAULT_VAL_FRACTION);
      this.testFraction.set(DEFAULT_TEST_FRACTION);
      this.saveCheckpoint.set(false);
      this.resumeCheckpoint.set(false);
      this.device.set('cpu');
      this.trainExtra.update((t) => {
        const next = { ...t };
        for (const k of ['optimizer', 'weight_decay', 'early_stop']) delete next[k];
        return next;
      });
    });
    this.optOpen.set(false);
    this.hideHint();
    this.showNotice('info', this.T().train.resetDone);
  }

  /** 08.12 — a layer's settings that "Defaults" leaves as they are: a block's inner layers. */
  private static readonly KEEP_ON_RESET: readonly string[] = ['layers'];

  /** 08.12 — every setting of the layer is at its default. */
  layerAtDefaults(n: EditorNode, info: LayerInfo): boolean {
    return info.params.every((p) => EditorPage.KEEP_ON_RESET.includes(p.name) || sameSettings(n.params[p.name] ?? p.default, p.default));
  }

  /** 08.12 — every setting of a layer back to its default (its connections and a block's inner layers stay); one undo step. */
  resetLayer(id: string, info: LayerInfo): void {
    const n = this.nodes().find((x) => x.id === id);
    if (!n || this.layerAtDefaults(n, info)) return;
    this.step(() => {
      this.nodes.update((ns) =>
        ns.map((x) => {
          if (x.id !== id) return x;
          const params = this.defaultsOf(info);
          for (const k of EditorPage.KEEP_ON_RESET) if (k in x.params) params[k] = structuredClone(x.params[k]);
          return { ...x, params };
        }),
      );
      this.invalidateBuild();
    });
  }

  // One short word on the toolbar for where the work stands; the tooltip says more.
  saveStatus = computed(() => {
    const d = this.T().msg;
    if (this.autosaveError()) return d.autosaveOff;
    if (this.dirty()) return d.edited;
    switch (this.origin()) {
      case 'browser':
        return d.savedBrowser;
      case 'server':
        return d.savedServer;
      case 'file':
        return d.savedFile;
      default:
        return d.draft;
    }
  });

  saveTooltip = computed(() => {
    const err = this.autosaveError();
    if (err) return err;
    const at = this.lastAutosave();
    const d = this.T().msg;
    const when = at ? d.lastAt(at.toLocaleTimeString(this.loc(), { hour: '2-digit', minute: '2-digit' })) : '';
    const where = this.origin() === 'server' ? d.saveHintServer : d.saveHintBrowser;
    return d.draftTooltip(when, where);
  });

  private pointsOf(c: number[], fixed01: boolean): string {
    if (c.length === 0) return '';
    if (c.length > 220) c = downsample(c, 220); // Stage 22: the 220-px chart never redraws thousands of points
    const W = 220;
    const H = 60;
    const pad = 4;
    const max = fixed01 ? 1 : Math.max(...c);
    const min = fixed01 ? 0 : Math.min(...c);
    const span = max - min || 1;
    const n = c.length - 1 || 1;
    return c
      .map((v, i) => {
        const x = pad + (i / n) * (W - 2 * pad);
        const y = pad + (1 - (Math.min(max, Math.max(min, v)) - min) / span) * (H - 2 * pad);
        return `${x.toFixed(1)},${y.toFixed(1)}`;
      })
      .join(' ');
  }

  // ---------------------------------------------------------------- palette
  /** A click in the palette: the layer appears where you are looking. */
  addNode(layer: LayerInfo): void {
    const v = this.visibleRect();
    const k = this.nodes().length % 4;
    this.addNodeAt(layer, v.x + v.w / 2 - NODE_W / 2 + k * GRID, v.y + v.h / 3 + k * GRID);
  }

  /** A new layer at a canvas point (snapped to the grid when snapping is on); it is selected. */
  addNodeAt(layer: LayerInfo, x: number, y: number): string {
    return this.step(() => {
      const id = this.freshId(layer.type);
      const at = this.snapOn() ? { x: snap(x), y: snap(y) } : { x: Math.round(x), y: Math.round(y) };
      this.nodes.update((ns) => [...ns, { id, type: layer.type, ...at, params: this.defaultsOf(layer) }]);
      this.selectOnly([id]);
      this.invalidateBuild();
      return id;
    });
  }

  /** A layer's settings as it starts (a block starts empty). */
  defaultsOf(layer: LayerInfo): Record<string, unknown> {
    const params: Record<string, unknown> = {};
    for (const p of layer.params) params[p.name] = structuredClone(p.default);
    if (layer.type === 'Repeat' && !Array.isArray(params['layers'])) params['layers'] = [];
    return params;
  }

  /** Stage 23: a layer dragged out of the palette carries its type. */
  onLayerDragStart(layer: LayerInfo, ev: DragEvent): void {
    ev.dataTransfer?.setData(LAYER_MIME, layer.type);
    if (ev.dataTransfer) ev.dataTransfer.effectAllowed = 'copy';
  }

  /** A new node id that no node in the graph uses yet (opened projects bring their own ids). */
  private freshId(type: string): string {
    const taken = new Set(this.nodes().map((n) => n.id));
    let id: string;
    do {
      this.seq += 1;
      id = `${type.toLowerCase()}_${this.seq}`;
    } while (taken.has(id));
    return id;
  }

  // -------------------------------------------------------------- selection
  select(id: string): void {
    this.selectOnly([id]);
  }

  /** Choose exactly these nodes (the last one is what the inspector shows). */
  selectOnly(ids: string[]): void {
    this.selection.set(new Set(ids));
    this.selectedId.set(ids.length ? ids[ids.length - 1] : null);
    this.selectedEdge.set(null);
  }

  isSel(id: string): boolean {
    return this.selection().has(id);
  }

  selectAll(): void {
    this.selectOnly(this.nodes().map((n) => n.id));
  }

  /** The chosen nodes, in the graph's order. */
  selectedNodes = computed(() => this.nodes().filter((n) => this.selection().has(n.id)));

  /** Forget chosen nodes and connections that are gone (an undo, a fix…). */
  private pruneSelection(): void {
    const ids = new Set(this.nodes().map((n) => n.id));
    const kept = [...this.selection()].filter((id) => ids.has(id));
    if (kept.length !== this.selection().size) this.selection.set(new Set(kept));
    if (this.selectedId() && !ids.has(this.selectedId()!)) this.selectedId.set(kept[kept.length - 1] ?? null);
    const se = this.selectedEdge();
    if (se && !this.edges().some((e) => `${e.source}->${e.target}` === se)) {
      this.selectedEdge.set(null);
      this.connOptions.set(null);
    }
  }

  /** Delete what is chosen: the nodes (with their connections), else the chosen connection. */
  deleteSelected(): void {
    const ids = [...this.selection()];
    if (!ids.length) {
      if (this.selectedEdge()) this.deleteSelectedEdge();
      return;
    }
    this.step(() => {
      const r = deleteNodes(this.nodes(), this.edges(), ids);
      this.nodes.set(r.nodes);
      this.edges.set(r.edges);
      this.selectOnly([]);
      this.invalidateBuild();
    });
  }

  // ------------------------------------------------------- undo / redo (Stage 23)
  private historyState = computed<HistoryState>(() => ({
    nodes: this.nodes(),
    edges: this.edges(),
    train: {
      dataset: this.dataset(),
      epochs: this.epochs(),
      lr: this.lr(),
      batch_size: this.batchSize(),
      samples: this.samples(),
      val_fraction: this.valFraction(),
      test_fraction: this.testFraction(),
      checkpoint: this.saveCheckpoint(),
      resume: this.resumeCheckpoint(),
      device: this.device(),
    },
    extra: this.trainExtra(),
  }));

  private scheduleRecord(): void {
    if (this.mode === 'drag' || this.tweening) {
      this.pendingEdit.set(true); // a drag or an animation is recorded when it ends
      return;
    }
    const changed = !this.history.isCurrent(this.historyState());
    this.pendingEdit.set(changed);
    if (!changed) return;
    if (this.historyTimer) clearTimeout(this.historyTimer);
    this.historyTimer = setTimeout(() => this.recordNow(), HISTORY_DELAY_MS);
  }

  /** Make the latest edit an undo step now (before an undo, at a drag's end). */
  private recordNow(): void {
    if (this.historyTimer) {
      clearTimeout(this.historyTimer);
      this.historyTimer = null;
    }
    this.history.record(this.historyState());
    this.syncHistory();
  }

  /** A discrete edit (delete, paste, connect…) is one undo step of its own: what was typed just
   * before becomes a step first, then the edit. Typing and sliders keep merging while they go on. */
  private step<T>(edit: () => T): T {
    this.recordNow();
    const result = edit();
    this.recordNow();
    return result;
  }

  private syncHistory(): void {
    this.pendingEdit.set(false);
    this.historyVersion.update((v) => v + 1);
  }

  undo(): void {
    this.recordNow();
    const st = this.history.undo();
    if (st) this.restoreState(st);
    this.syncHistory();
  }

  redo(): void {
    this.recordNow();
    const st = this.history.redo();
    if (st) this.restoreState(st);
    this.syncHistory();
  }

  private restoreState(st: HistoryState): void {
    this.nodes.set(st.nodes);
    this.edges.set(st.edges);
    const t = st.train;
    this.dataset.set(t.dataset);
    this.epochs.set(t.epochs);
    this.lr.set(t.lr);
    this.batchSize.set(t.batch_size);
    this.samples.set(t.samples);
    this.valFraction.set(t.val_fraction);
    this.testFraction.set(t.test_fraction);
    this.saveCheckpoint.set(t.checkpoint);
    this.resumeCheckpoint.set(t.resume);
    this.device.set(t.device as 'cpu' | 'cuda' | 'auto');
    this.trainExtra.set(st.extra);
    this.pruneSelection();
    this.invalidateBuild();
  }

  // ------------------------------------------------------ copy / paste (Stage 23)
  copy(): void {
    const f = copyFragment(this.nodes(), this.edges(), this.selection());
    if (!f) return;
    this.clipboard = f;
    this.clipboardText = JSON.stringify(f);
    this.hasClipboard.set(true);
    this.pasteCount = 0;
    this.clipboardJustSet = true; // the browser's copy event that follows writes it to the system clipboard
    setTimeout(() => (this.clipboardJustSet = false));
  }

  cut(): void {
    this.copy();
    if (this.clipboard) this.deleteSelected();
  }

  /** Paste: at a point (the menu's), else a little further each time. */
  paste(at?: { x: number; y: number }): void {
    if (this.clipboard) this.pasteFragmentAt(this.clipboard, at);
  }

  private pasteFragmentAt(f: Fragment, at?: { x: number; y: number }): void {
    let dx: number;
    let dy: number;
    if (at) {
      const b = boundsOf(f.nodes, NODE_W, NODE_H)!;
      dx = at.x - b.x;
      dy = at.y - b.y;
    } else {
      this.pasteCount += 1;
      dx = dy = 2 * GRID * this.pasteCount;
    }
    this.step(() => {
      const p = pasteFragment(f, this.nodes().map((n) => n.id), dx, dy);
      this.nodes.update((ns) => [...ns, ...p.nodes]);
      this.edges.update((es) => [...es, ...p.edges]);
      this.selectOnly(p.ids);
    });
    this.invalidateBuild();
  }

  duplicate(): void {
    const f = copyFragment(this.nodes(), this.edges(), this.selection());
    if (!f) return;
    this.step(() => {
      const p = pasteFragment(f, this.nodes().map((n) => n.id), 2 * GRID, 2 * GRID);
      this.nodes.update((ns) => [...ns, ...p.nodes]);
      this.edges.update((es) => [...es, ...p.edges]);
      this.selectOnly(p.ids);
    });
    this.invalidateBuild();
  }

  @HostListener('document:copy', ['$event'])
  @HostListener('document:cut', ['$event'])
  onClipboardEvent(ev: ClipboardEvent): void {
    if (!this.clipboardJustSet || !this.clipboard || this.isTyping(ev.target) || this.onManual()) return;
    ev.clipboardData?.setData('text/plain', this.clipboardText);
    ev.preventDefault();
  }

  /** The browser's paste (after Ctrl+V): the system clipboard holds the latest copy, made here or in
   * another tab, so its nodes win; with no nodes there, what was copied here is pasted. */
  @HostListener('document:paste', ['$event'])
  onPasteEvent(ev: ClipboardEvent): void {
    if (this.isTyping(ev.target) || this.anySheetOpen() || this.onManual()) return;
    this.pasteHandled = true;
    const text = ev.clipboardData?.getData('text/plain') ?? '';
    const f = text === this.clipboardText ? this.clipboard : parseFragment(text);
    if (f && f !== this.clipboard) {
      this.clipboard = f;
      this.clipboardText = text;
      this.hasClipboard.set(true);
      this.pasteCount = 0;
    }
    if (!this.clipboard) return;
    ev.preventDefault();
    this.paste();
  }

  // ------------------------------------------- layers: off / block / insert / align
  /** How many inputs a layer takes: its port count, any number for a merge, one otherwise. */
  maxInputs(n: EditorNode): number {
    const info = this.layerByType().get(n.type);
    if (info?.category === 'merge') return Infinity;
    if (n.type === 'Repeat') {
      const inner = (n.params['layers'] as { type: string }[]) ?? [];
      return blockInputs(inner, (t) => this.layerByType().get(t)?.inputs ?? []);
    }
    return Math.max(1, info?.inputs?.length ?? 0);
  }

  /** Every chosen layer is switched off (the menu then offers to switch them on). */
  selectionAllOff = computed(() => {
    const sel = this.selectedNodes();
    return sel.length > 0 && sel.every((n) => !!n.disabled);
  });

  /** Why the chosen layer cannot be switched off (null when it can, or for several). */
  disableReason = computed(() => {
    const sel = this.selectedNodes();
    return sel.length === 1 && !sel[0].disabled ? disableRefusal(sel[0], this.edges()) : null;
  });

  /** Switch the chosen layers off — or back on when they all are off. */
  toggleDisable(): void {
    const ids = this.selection();
    const sel = this.selectedNodes();
    if (!sel.length) return;
    this.recordNow();
    if (sel.every((n) => n.disabled)) {
      this.nodes.update((ns) => ns.map((n) => (ids.has(n.id) ? switchedOn(n) : n)));
    } else {
      const edges = this.edges();
      const allowed = new Set(sel.filter((n) => !n.disabled && !disableRefusal(n, edges)).map((n) => n.id));
      const refused = sel.map((n) => (n.disabled ? null : disableRefusal(n, edges))).find((r) => !!r);
      if (allowed.size) this.nodes.update((ns) => ns.map((n) => (allowed.has(n.id) ? { ...n, disabled: true } : n)));
      if (refused) this.showNotice('warn', refused);
    }
    this.recordNow();
    this.invalidateBuild();
  }

  /** A node's family key by its id (the mini-map's colours). */
  famKeyOf(id: string): string {
    return this.famById().get(id)?.key ?? 'other';
  }

  /** The kinds of the chosen layers, for the multi-selection panel. */
  selectedTypesText = computed(() => [...new Set(this.selectedNodes().map((n) => n.type))].join(', '));

  /** Whether the chosen layers can become a Repeat block (the reason when not). */
  wrapCheck = computed(() =>
    wrapInRepeat(this.nodes(), this.edges(), this.selection(), (t) => this.layerByType().get(t)?.category),
  );

  wrapReasonText = computed(() => {
    const r = this.wrapCheck();
    return 'reason' in r ? r.reason : null;
  });

  wrapSelection(): void {
    const r = this.wrapCheck();
    if ('reason' in r) {
      this.showNotice('warn', r.reason);
      return;
    }
    this.step(() => {
      this.nodes.set(r.nodes);
      this.edges.set(r.edges);
      this.selectOnly([r.block]);
    });
    this.innerSel.set(null);
    this.invalidateBuild();
  }

  /** A new layer on a connection (in the old connection's place). */
  insertOnEdge(key: string, layer: LayerInfo): void {
    const [source, target] = key.split('->');
    const res = applyFixOps(
      { nodes: this.nodes(), edges: this.edges() },
      [{ op: 'insert_node', source, target, type: layer.type, params: this.defaultsOf(layer) }],
      { nodeW: NODE_W, nodeH: NODE_H },
    );
    this.step(() => {
      this.nodes.set(res.nodes);
      this.edges.set(res.edges);
      this.selectOnly(res.added);
    });
    this.invalidateBuild();
  }

  /** A new layer right after a node: it takes over the node's outputs. */
  insertAfterNode(id: string, layer: LayerInfo): void {
    const r = insertAfter(this.nodes(), this.edges(), id, { type: layer.type, params: this.defaultsOf(layer) });
    this.step(() => {
      this.nodes.set(r.nodes);
      this.edges.set(r.edges);
      this.selectOnly([r.id]);
    });
    this.invalidateBuild();
  }

  alignSelection(mode: AlignMode): void {
    this.step(() => this.nodes.set(alignNodes(this.nodes(), this.selection(), mode, NODE_W, NODE_H)));
  }

  private nudge(dx: number, dy: number, fine: boolean): void {
    const step = fine ? 1 : GRID;
    this.nodes.set(moveNodes(this.nodes(), this.selection(), dx * step, dy * step));
  }

  // ------------------------------------------------------- the right-click menu
  openMenu(kind: 'node' | 'edge' | 'canvas', id: string | null, ev: MouseEvent): void {
    ev.preventDefault();
    ev.stopPropagation();
    const r = (document.querySelector('.canvas-wrap') as HTMLElement | null)?.getBoundingClientRect();
    const at = this.toCanvas(ev.clientX, ev.clientY);
    if (kind === 'node' && id && !this.selection().has(id)) this.select(id);
    if (kind === 'edge' && id) {
      this.selectOnly([]);
      this.selectedEdge.set(id);
      this.connOptions.set(null);
      this.loadConnectionOptions();
    }
    this.pickerQuery.set('');
    const v = this.viewport(); // keep the menu inside the canvas near its right and bottom edges
    const x = Math.max(4, Math.min(ev.clientX - (r?.left ?? 0), v.w - 244));
    const y = Math.max(4, Math.min(ev.clientY - (r?.top ?? 0), v.h - 330));
    this.menu.set({ x, y, kind, id, at, picker: false });
  }

  closeMenu(): void {
    if (this.menu()) this.menu.set(null);
  }

  openPicker(): void {
    this.menu.update((m) => (m ? { ...m, picker: true } : m));
    this.pickerQuery.set('');
    setTimeout(() => (document.querySelector('.ctx-picker input') as HTMLInputElement | null)?.focus());
  }

  /** The layers the menu's picker offers (an Input only on the empty canvas). */
  pickerLayers = computed(() => {
    const q = this.pickerQuery().trim().toLowerCase();
    const onCanvas = this.menu()?.kind === 'canvas';
    return this.layers()
      .filter((l) => onCanvas || l.type !== 'Input')
      .filter((l) => !q || l.label.toLowerCase().includes(q) || l.type.toLowerCase().includes(q) || l.category.includes(q))
      .slice(0, 12);
  });

  pickLayer(layer: LayerInfo): void {
    const m = this.menu();
    if (!m) return;
    this.menu.set(null);
    if (m.kind === 'canvas') this.addNodeAt(layer, m.at.x - NODE_W / 2, m.at.y - NODE_H / 2);
    else if (m.kind === 'edge' && m.id) this.insertOnEdge(m.id, layer);
    else if (m.kind === 'node' && m.id) this.insertAfterNode(m.id, layer);
  }

  pickerKey(ev: KeyboardEvent): void {
    if (ev.key === 'Enter' && this.pickerLayers().length) {
      ev.preventDefault();
      this.pickLayer(this.pickerLayers()[0]);
    }
  }

  // ------------------------------------------------- view: fit, arrange, mini-map
  /** The visible part of the canvas, in canvas coordinates. */
  visibleRect = computed<Rect>(() => {
    const p = this.pan();
    const z = this.zoom();
    const v = this.viewport();
    return { x: -p.x / z, y: -p.y / z, w: v.w / z, h: v.h / z };
  });

  miniModel = computed(() => miniMap(this.nodes(), NODE_W, NODE_H, this.visibleRect(), MINI));

  fitToScreen(): void {
    const b = boundsOf(this.nodes(), NODE_W, NODE_H);
    if (!b) return;
    const t = fitView(b, this.viewport());
    const p0 = this.pan();
    const z0 = this.zoom();
    this.animate(220, (k) => {
      this.zoom.set(z0 + (t.zoom - z0) * k);
      this.pan.set({ x: Math.round(p0.x + (t.pan.x - p0.x) * k), y: Math.round(p0.y + (t.pan.y - p0.y) * k) });
    });
  }

  /** Arrange the graph neatly (rows by depth) — the nodes glide to their places. */
  autoArrange(): void {
    if (!this.nodes().length) return;
    const from = new Map(this.nodes().map((n) => [n.id, { x: n.x, y: n.y }]));
    const to = new Map(autoLayout(this.nodes(), this.edges(), NODE_W, NODE_H).map((n) => [n.id, { x: n.x, y: n.y }]));
    this.recordNow(); // what came before is a step of its own
    this.tweening = true;
    this.animate(
      320,
      (k) =>
        this.nodes.update((ns) =>
          ns.map((n) => {
            const a = from.get(n.id);
            const b = to.get(n.id);
            return a && b ? { ...n, x: Math.round(a.x + (b.x - a.x) * k), y: Math.round(a.y + (b.y - a.y) * k) } : n;
          }),
        ),
      () => {
        this.tweening = false;
        this.recordNow();
      },
    );
  }

  /** A short eased animation (instant when animations are off). */
  private animate(ms: number, step: (k: number) => void, done?: () => void): void {
    if (!this.motion() || this.reduceMotion || typeof requestAnimationFrame !== 'function') {
      step(1);
      done?.();
      return;
    }
    const t0 = performance.now();
    const tick = () => {
      const k = Math.min(1, (performance.now() - t0) / ms);
      step(1 - Math.pow(1 - k, 3));
      if (k < 1) requestAnimationFrame(tick);
      else done?.();
    };
    requestAnimationFrame(tick);
  }

  toggleSnap(): void {
    this.snapOn.set(!this.snapOn());
    writeFlag('mlc.snap', this.snapOn());
  }

  toggleMiniMap(): void {
    this.miniMapOn.set(!this.miniMapOn());
    writeFlag('mlc.minimap', this.miniMapOn());
  }

  /** The mini-map: press or drag on it to look there. */
  miniDown(ev: PointerEvent): void {
    if (ev.button !== 0) return;
    ev.stopPropagation();
    ev.preventDefault();
    this.mode = 'mini';
    this.miniEl = ev.currentTarget as Element;
    this.miniFrozen = this.miniModel(); // the picture holds still while you drag on it
    this.miniMove(ev);
  }

  private miniMove(ev: PointerEvent): void {
    const r = this.miniEl?.getBoundingClientRect();
    const m = this.miniFrozen;
    if (!r || !m) return;
    const p = fromMiniMap(m, ev.clientX - r.left, ev.clientY - r.top);
    const v = this.viewport();
    const z = this.zoom();
    this.pan.set({ x: Math.round(v.w / 2 - p.x * z), y: Math.round(v.h / 2 - p.y * z) });
  }

  private watchViewport(): void {
    const el = document.querySelector('.canvas-wrap') as HTMLElement | null;
    if (!el) return;
    const measure = () => this.viewport.set({ w: el.clientWidth || 900, h: el.clientHeight || 600 });
    measure();
    if (typeof ResizeObserver === 'undefined') return;
    const ro = new ResizeObserver(measure);
    ro.observe(el);
    this.destroyRef.onDestroy(() => ro.disconnect());
  }

  /** A screen point -> the canvas point under it. */
  private toCanvas(clientX: number, clientY: number): { x: number; y: number } {
    const r = (document.querySelector('.canvas-wrap') as HTMLElement | null)?.getBoundingClientRect();
    const p = this.pan();
    const z = this.zoom();
    return { x: (clientX - (r?.left ?? 0) - p.x) / z, y: (clientY - (r?.top ?? 0) - p.y) / z };
  }

  /** Zoom, keeping the canvas point under (sx, sy) in place. */
  private zoomAt(factor: number, sx: number, sy: number): void {
    const z = this.zoom();
    const nz = Math.min(2.5, Math.max(0.3, z * factor));
    if (nz === z) return;
    const p = this.pan();
    const cx = (sx - p.x) / z;
    const cy = (sy - p.y) / z;
    this.zoom.set(nz);
    this.pan.set({ x: Math.round(sx - cx * nz), y: Math.round(sy - cy * nz) });
  }

  zoomBy(factor: number): void {
    const v = this.viewport();
    this.zoomAt(factor, v.w / 2, v.h / 2);
  }

  // ------------------------------------------------------ find on the canvas
  searchMatches = computed(() => {
    const q = this.searchQuery().trim().toLowerCase();
    if (!q) return [] as string[];
    const byType = this.layerByType();
    return this.nodes()
      .filter(
        (n) =>
          n.id.toLowerCase().includes(q) ||
          n.type.toLowerCase().includes(q) ||
          (byType.get(n.type)?.label ?? '').toLowerCase().includes(q),
      )
      .map((n) => n.id);
  });

  matchSet = computed(() => new Set(this.searchMatches()));

  openSearch(): void {
    this.searchOpen.set(true);
    setTimeout(() => (document.querySelector('.canvas-search input') as HTMLInputElement | null)?.select());
  }

  closeSearch(): void {
    this.searchOpen.set(false);
    this.searchQuery.set('');
  }

  setSearch(q: string): void {
    this.searchQuery.set(q);
    this.searchIndex.set(0);
    this.showMatch();
  }

  nextMatch(dir: number): void {
    const m = this.searchMatches();
    if (!m.length) return;
    this.searchIndex.set((this.searchIndex() + dir + m.length) % m.length);
    this.showMatch();
  }

  private showMatch(): void {
    const id = this.searchMatches()[this.searchIndex()];
    const n = id ? this.nodes().find((x) => x.id === id) : null;
    if (!n) return;
    this.select(n.id);
    this.centerOn(n.x + NODE_W / 2, n.y + NODE_H / 2);
  }

  searchKey(ev: KeyboardEvent): void {
    if (ev.key === 'Enter') {
      ev.preventDefault();
      this.nextMatch(ev.shiftKey ? -1 : 1);
    }
  }

  // ------------------------------------------------------------- the keyboard
  private isTyping(t: EventTarget | null): boolean {
    const el = t as HTMLElement | null;
    return (
      !!el &&
      (['INPUT', 'TEXTAREA', 'SELECT'].includes(el.tagName) ||
        el.isContentEditable ||
        !!el.closest?.('ion-input, ion-searchbar, ion-textarea, ion-select'))
    );
  }

  /** Stage 37: the manual tab is in front — the canvas, its keys and its windows are put aside. */
  private onManual(): boolean {
    return this.manualNav.tab() === 'manual';
  }

  private anySheetOpen(): boolean {
    return this.projectsOpen() || this.dataModalOpen() || this.exportModalOpen() || this.cheatOpen() || this.hybridsOpen();
  }

  /** Esc: close what is open, cancel what is going on, else clear the selection. */
  private onEscape(): void {
    if (this.menu()) this.menu.set(null);
    else if (this.cheatOpen()) this.cheatOpen.set(false);
    else if (this.searchOpen()) this.closeSearch();
    else if (this.projectsOpen()) this.closeProjects();
    else if (this.dataModalOpen()) this.closeData();
    else if (this.exportModalOpen()) this.closeExport();
    else if (this.wireFrom() || this.connectFrom()) {
      this.endWire();
      this.cancelConnect();
    } else if (this.selection().size || this.selectedEdge()) this.selectOnly([]);
  }

  // ------------------------------------------------- connections (Stage 14)
  selectEdge(key: string, ev: Event): void {
    ev.stopPropagation();
    this.selectedEdge.set(key);
    this.selectedId.set(null);
    this.connectFrom.set(null);
    this.connOptions.set(null);
    this.loadConnectionOptions();
  }

  deleteSelectedEdge(): void {
    const key = this.selectedEdge();
    if (!key) return;
    this.step(() => {
      this.edges.update((es) => es.filter((e) => `${e.source}->${e.target}` !== key));
      this.selectedEdge.set(null);
      this.connOptions.set(null);
      this.invalidateBuild();
    });
  }

  /** Ask the backend what this connection can do: the shape arriving, auto's pick, every option. */
  private loadConnectionOptions(): void {
    const e = this.selectedEdgeObj();
    if (!e) {
      this.connOptions.set(null);
      return;
    }
    const key = `${e.source}->${e.target}`;
    this.connError.set(null);
    this.api.connectionOptions(this.toSpec(), e.source, e.target).subscribe({
      next: (o) => {
        if (this.selectedEdge() === key) this.connOptions.set(o);
      },
      error: (err) => {
        if (this.selectedEdge() !== key) return;
        this.connOptions.set(null);
        this.connError.set(
          err?.status === 404 || err?.status === 405 ? this.T().msg.outdated : this.errMsg(err),
        );
      },
    });
  }

  private updateSelectedEdge(patch: (e: EditorEdge) => EditorEdge): void {
    const key = this.selectedEdge();
    if (!key) return;
    this.edges.update((es) => es.map((e) => (`${e.source}->${e.target}` === key ? patch(e) : e)));
    this.invalidateBuild();
  }

  /** Pick the connection's transform: "auto", or one option (with its first preset). */
  setEdgeTransform(kind: string): void {
    this.step(() => {
      if (!kind || kind === AUTO) {
        this.updateSelectedEdge(({ source, target }) => ({ source, target }));
        return;
      }
      const opt = this.connOptions()?.options.find((o) => o.transform === kind);
      const params = structuredClone(opt?.presets[0] ?? {});
      this.updateSelectedEdge((e) => ({ source: e.source, target: e.target, transform: kind, params }));
    });
  }

  applyEdgePreset(preset: Record<string, unknown>): void {
    this.step(() => this.updateSelectedEdge((e) => ({ ...e, params: structuredClone(preset) })));
  }

  setEdgeParam(p: ParamDef, raw: unknown): void {
    const val = this.coerceParam(p, raw);
    this.updateSelectedEdge((e) => ({ ...e, params: { ...(e.params ?? {}), [p.name]: val } }));
  }

  /** The value an edge parameter shows: its own, else the option's default preset, else the def's default. */
  edgeParam(p: ParamDef): string | number | boolean {
    const own = this.selectedEdgeObj()?.params?.[p.name];
    const v = own ?? this.currentOption()?.presets[0]?.[p.name] ?? p.default;
    if (p.type === 'intlist') return Array.isArray(v) ? v.join(', ') : String(v ?? '');
    return v as string | number | boolean;
  }

  presetLabel(p: Record<string, unknown>): string {
    if ('channels' in p) return `${p['channels']}×${p['height']}×${p['width']}`;
    if ('shape' in p) return Array.isArray(p['shape']) ? (p['shape'] as number[]).join('×') : String(p['shape']);
    if ('length' in p) return this.T().conn.presetSteps(Number(p['length']));
    if ('mode' in p) return p['mode'] === 'patches' ? `patches ${p['patch']}²` : String(p['mode']);
    return Object.values(p).join(', ');
  }

  isPresetActive(p: Record<string, unknown>): boolean {
    const own = this.selectedEdgeObj()?.params ?? {};
    return Object.entries(p).every(([k, v]) => JSON.stringify(own[k]) === JSON.stringify(v));
  }

  private scheduleAnalysis(): void {
    if (this.analysisTimer) clearTimeout(this.analysisTimer);
    this.analysisTimer = setTimeout(() => this.runAnalysis(), ANALYSIS_DELAY_MS);
  }

  /** Build the graph in the background after each edit: live shapes on the nodes,
   * live transforms on the wires, and a gentle note when it does not build yet. */
  private runAnalysis(): void {
    this.analysisTimer = null;
    const seq = ++this.analysisSeq;
    if (!this.nodes().length) {
      this.analysis.set(null);
      this.analysisError.set(null);
      return;
    }
    const spec = this.toSpec();
    this.api.diagnose(spec).subscribe({
      next: (raw) => {
        if (seq !== this.analysisSeq) return; // a newer edit is on its way
        const d = raw;
        this.diagnosis.set(d);
        this.analysis.set(d.build);
        const first = d.problems[0];
        this.analysisError.set(first ? { ...first, hint: null } : null);
      },
      error: (e) => {
        if (seq !== this.analysisSeq) return;
        this.diagnosis.set(null);
        if (e?.status === 404 || e?.status === 405) {
          this.buildAnalysis(seq, spec); // an older backend without /diagnose: the Stage 14 live build
          return;
        }
        this.analysis.set(null);
        this.analysisError.set(e?.status === 0 ? null : this.errInfo(e));
      },
    });
    if (this.selectedEdge()) this.loadConnectionOptions();
  }

  private buildAnalysis(seq: number, spec: GraphSpec): void {
    this.api.build(spec).subscribe({
      next: (r) => {
        if (seq !== this.analysisSeq) return;
        this.analysis.set(r);
        this.analysisError.set(null);
      },
      error: (e) => {
        if (seq !== this.analysisSeq) return;
        this.analysis.set(null);
        this.analysisError.set(e?.status === 0 ? null : this.errInfo(e));
      },
    });
  }

  // ------------------------------------------- clear errors with fixes (Stage 21)
  problemKey(p: Problem): string {
    return `${p.code}|${p.node_id ?? ''}|${(p.edge ?? []).join('>')}|${p.inner ?? ''}`;
  }

  /** A 422's `error` as a problem card (an older backend's has no catalogue words). */
  private asProblem(e: GraphErrorInfo): Problem {
    return {
      code: e.code ?? 'other',
      severity: e.severity ?? 'error',
      category: e.category ?? '',
      title: e.title ?? this.T().msg.notBuilt,
      message: e.message,
      why: e.why ?? '',
      todo: e.todo ?? e.hint ?? '',
      terms: e.terms ?? {},
      node_id: e.node_id,
      edge: e.edge,
      inner: e.inner ?? null,
      param: e.param ?? null,
      fixes: e.fixes ?? [],
    };
  }

  /** The "why" / "what to do" text in pieces: glossary words become buttons. */
  parts(text: string): { text: string; term: string | null }[] {
    return textParts(text ?? '');
  }

  // ------------------------------------------------------------------ Stage 25: try the model
  private rememberRun(result: TrainResult, spec: GraphSpec): void {
    if (!result.run_id) return;
    const run: TriedRun = {
      run_id: result.run_id,
      spec: structuredClone(spec),
      dataset: spec.train?.dataset ?? 'blobs',
      inShape: inputShapeOf(spec),
      n: ++this.runCount,
      acc: result.final_val_accuracy ?? result.final_accuracy ?? null,
      metric: result.metric === 'r2' ? 'r2' : 'accuracy',
      ...this.tableOf(spec),
    };
    this.runs.update((rs) => [...rs.filter((r) => r.run_id !== run.run_id).slice(-5), run]);
    this.tryResult.set(null);
    this.tryCompare.set(null);
    this.tryError.set(null);
    this.tryInput = null;
    this.tryHasInput.set(false);
    this.tryCanvasReady = null; // a new run: a clean canvas
    this.resetInside();
  }

  runLabel(r: TriedRun): string {
    const acc = r.acc == null ? ''
      : r.metric === 'r2' ? `R² ${formatNumber(r.acc, this.loc(), '1.3-3')}` : `${formatNumber(r.acc * 100, this.loc(), '1.1-1')} %`;
    return this.T().tryit.runLabel(r.n, acc);
  }

  /** Stage 28 — a run on your table: its input columns and the first training row's values of them. */
  private tableOf(spec: GraphSpec): { columns: string[] | null; example: string } {
    const t = spec.train?.table;
    const m = spec.train?.mapping;
    if (spec.train?.dataset !== 'custom' || !t || !m) return { columns: null, example: '' };
    const columns = m.inputs.map((x) => x.column);
    const at = columns.map((c) => t.columns.findIndex((col) => col.name === c));
    const first = wiringSummary(t, m).rows[0];
    return { columns, example: first === undefined ? '' : tableRowText(at.map((j) => (j >= 0 ? t.rows[first][j] : null))) };
  }

  /** A number with its first `digits` significant digits, in the page's format (— when there is none). */
  sig(v: number | null | undefined, digits = 4): string {
    return v == null || !Number.isFinite(v) ? '—' : v.toLocaleString(this.loc(), { maximumSignificantDigits: digits });
  }

  probPct(p: number): string {
    return `${this.dec(p * 100, 1)} %`;
  }

  /** `v` with exactly `digits` decimals, as the page's language writes numbers (87,5 in Russian; NaN: —). */
  dec(v: number, digits: number): string {
    return Number.isFinite(v) ? formatNumber(v, this.loc(), `1.${digits}-${digits}`).replace(/\u00a0|\s/g, '') : '—';
  }

  /** The bars to show: every class (up to 12), else the 10 most likely. */
  barOrder(pr: PredictResult): number[] {
    return pr.probs.length <= 12 ? pr.probs.map((_, i) => i) : byProbability(pr.probs).slice(0, 10);
  }

  isTop(pr: PredictResult, i: number): boolean {
    return pr.top.some((t) => t.index === i);
  }

  /** The drawing canvas: black, as MNIST's background (once, when it appears). */
  private readyCanvas(): HTMLCanvasElement | null {
    const c = this.tryCanvas()?.nativeElement ?? null;
    if (c && this.tryCanvasReady !== c) {
      const g = c.getContext('2d');
      if (g) {
        g.fillStyle = '#000';
        g.fillRect(0, 0, c.width, c.height);
      }
      this.tryCanvasReady = c;
    }
    return c;
  }

  private tryPoint(c: HTMLCanvasElement, ev: PointerEvent): { x: number; y: number } {
    const r = c.getBoundingClientRect();
    return { x: ((ev.clientX - r.left) * c.width) / (r.width || c.width), y: ((ev.clientY - r.top) * c.height) / (r.height || c.height) };
  }

  private tryStroke(c: HTMLCanvasElement, a: { x: number; y: number }, b: { x: number; y: number }): void {
    const g = c.getContext('2d');
    if (!g) return;
    g.strokeStyle = '#fff';
    g.lineWidth = 22;
    g.lineCap = 'round';
    g.lineJoin = 'round';
    g.beginPath();
    g.moveTo(a.x, a.y);
    g.lineTo(b.x, b.y);
    g.stroke();
  }

  tryDown(ev: PointerEvent): void {
    const c = this.readyCanvas();
    if (!c || ev.button !== 0) return;
    ev.preventDefault();
    ev.stopPropagation();
    (ev.target as Element).setPointerCapture?.(ev.pointerId);
    this.tryPrev = this.tryPoint(c, ev);
    this.tryStroke(c, this.tryPrev, this.tryPrev);
  }

  tryMove(ev: PointerEvent): void {
    const c = this.tryCanvas()?.nativeElement;
    if (!this.tryPrev || !c) return;
    const p = this.tryPoint(c, ev);
    this.tryStroke(c, this.tryPrev, p);
    this.tryPrev = p;
  }

  tryUp(): void {
    if (!this.tryPrev) return;
    this.tryPrev = null;
    if (this.tryTimer) clearTimeout(this.tryTimer);
    this.tryTimer = setTimeout(() => this.tryDrawing(), 120);
  }

  /** Send the drawing: its pixels as rows of brightness, four times smaller (the backend makes it MNIST-like). */
  tryDrawing(): void {
    const c = this.readyCanvas();
    const g = c?.getContext('2d');
    if (!c || !g) return;
    const px = g.getImageData(0, 0, c.width, c.height).data;
    const channels = this.tryRun()?.inShape?.[0] ?? 1;
    const image = channels === 3 ? rgbPlanes(px, c.width, c.height) : grayRows(px, c.width, c.height, SEND_FACTOR);
    this.tryGuess({ image });
  }

  tryClear(): void {
    this.tryCanvasReady = null;
    this.readyCanvas();
    this.tryResult.set(null);
    this.tryCompare.set(null);
    this.tryError.set(null);
    this.tryInput = null;
    this.tryHasInput.set(false);
  }

  /** A photo from the computer: drawn smaller on the canvas, then sent like a drawing. */
  tryUpload(ev: Event): void {
    const input = ev.target as HTMLInputElement;
    const file = input.files?.[0];
    input.value = '';
    if (!file) return;
    const url = URL.createObjectURL(file);
    const img = new Image();
    img.onload = () => {
      URL.revokeObjectURL(url);
      const off = document.createElement('canvas');
      const { width, height } = fitSide(img.naturalWidth, img.naturalHeight);
      off.width = width;
      off.height = height;
      const g = off.getContext('2d');
      if (!g) return;
      g.drawImage(img, 0, 0, width, height);
      const px = g.getImageData(0, 0, width, height).data;
      const channels = this.tryRun()?.inShape?.[0] ?? 1;
      this.tryGuess({ image: channels === 3 ? rgbPlanes(px, width, height) : grayRows(px, width, height) });
      const c = this.readyCanvas(); // show it on the canvas too
      c?.getContext('2d')?.drawImage(img, 0, 0, c.width, c.height);
    };
    img.onerror = () => {
      URL.revokeObjectURL(url);
      this.tryError.set(this.T().msg.couldNotRead(file.name));
    };
    img.src = url;
  }

  tryRowGo(): void {
    if (this.tryTable()) {
      const values = parseTableRow(this.tryRow()); // Stage 28: your table's values, as the table holds them
      if (!values) {
        this.tryError.set(this.T().tryit.rowTable(this.tryTable()!.join(', ')));
        return;
      }
      this.tryGuess({ row: values });
      return;
    }
    const row = parseRow(this.tryRow());
    if (!row) {
      this.tryError.set(this.T().tryit.notNumbers);
      return;
    }
    this.tryGuess({ input: row });
  }

  setCompare(id: string): void {
    this.compareRunId.set(id || null);
    this.tryCompare.set(null);
    if (this.tryInput) this.tryGuess(this.tryInput);
  }

  private tryGuess(payload: { input?: number[]; image?: unknown[]; row?: (string | null)[] }): void {
    const run = this.tryRun();
    if (!run) return;
    this.tryInput = payload;
    this.tryHasInput.set(true);
    this.tryBusy.set(true);
    this.tryError.set(null);
    this.api.predict({ spec: run.spec, run_id: run.run_id, ...payload, invert: 'auto' }).subscribe({
      next: (r) => {
        this.tryResult.set(r);
        this.tryBusy.set(false);
        this.paintSeen(r);
      },
      error: (e) => {
        this.tryBusy.set(false);
        this.tryError.set(e?.error?.error?.title ? `${e.error.error.title}: ${e.error.detail ?? ''}` : this.errMsg(e));
      },
    });
    const other = this.runs().find((r) => r.run_id === this.compareRunId());
    if (other) {
      this.api.predict({ spec: other.spec, run_id: other.run_id, ...payload, invert: 'auto' }).subscribe({
        next: (r) => this.tryCompare.set(r),
        error: () => this.tryCompare.set(null),
      });
    }
  }

  // ------------------------------------------------------------------ Stage 31 (addition): optimizers, hint cards
  /** the optimizers and their texts; an older server without them leaves the choice to the project's file */
  private loadOptimizers(): void {
    this.api.optimizers().subscribe({ next: (os) => this.optimizers.set(os), error: () => undefined });
  }

  setOptimizer(o: OptimizerInfo): void {
    this.trainExtra.update((t) => withOptimizer(t, o));
    this.optOpen.set(false);
    this.hideHint();
  }

  setWeightDecay(v: number): void {
    this.trainExtra.update((t) => withDecay(t, this.optimizerInfo(), v));
  }

  /** a number as the page writes it (a learning rate, a weight decay) */
  numText(v: number): string {
    return formatNumber(v, this.loc(), '1.0-4');
  }

  /** a weight decay outside the choices (the Hybrids search puts in ones like 0.0000217): three significant
   * digits where four decimals would round it to 0, which reads as "off" */
  decayText(v: number): string {
    return v !== 0 && Math.abs(v) < 0.001 ? new Intl.NumberFormat(this.loc(), { maximumSignificantDigits: 3 }).format(v) : this.numText(v);
  }

  /** the card for a layer of the palette: what it does, its strengths, when to take it */
  hintLayer(l: LayerInfo, ev: Event, now = false): void {
    const h = this.T().hint;
    const fam = this.famName(familyOf(l.category).key);
    this.showHint({
      title: l.label,
      sub: l.label === l.type ? fam : `${l.type} · ${fam}`,
      lines: [{ label: '', text: plainDoc(l.doc) }, { label: h.pros, text: l.pros ?? '' }, { label: h.use, text: l.use ?? '' }],
      foot: h.addTip,
    }, ev, now);
  }

  /** the card for one of My layers: its formula and description (Stage 32: a block — its chain) */
  hintMine(l: CustomLayer, ev: Event, now = false): void {
    const h = this.T().hint;
    const block = l.kind === 'block';
    this.showHint({
      title: l.name,
      sub: block ? h.block : h.mine,
      lines: block
        ? [{ label: this.T().block.card(l.layers?.length ?? 0), text: this.chainText(l.layers) }, { label: '', text: l.description }]
        : [{ label: '', text: `f(x) = ${l.formula}` }, { label: '', text: l.grad ? `f'(x) := ${l.grad}` : '' }, { label: '', text: l.description }],
      foot: h.addTip,
    }, ev, now);
  }

  /** the card for an optimizer: what it does, its strengths, the tasks it suits, what to watch, its usual rate */
  hintOptimizer(o: OptimizerInfo, ev: Event, now = false): void {
    const h = this.T().hint;
    this.showHint({
      title: o.name,
      sub: `torch.optim.${o.torch}`,
      lines: [
        { label: '', text: o.summary },
        { label: h.pros, text: o.pros },
        { label: h.use, text: o.best_for },
        { label: h.watch, text: o.watch },
        { label: h.lr, text: this.numText(o.lr) },
      ],
      foot: h.pickTip,
    }, ev, now);
  }

  hideHint(): void {
    this.clearHintTimer();
    this.hint.set(null);
  }

  private showHint(card: Omit<HintCard, 'place'>, ev: Event, now: boolean): void {
    const el = ev.currentTarget as HTMLElement | null;
    this.clearHintTimer();
    if (!el) return;
    const open = () => {
      this.hintTimer = null;
      const place = hintPlace(el.getBoundingClientRect(), window.innerWidth, window.innerHeight);
      this.hint.set({ ...card, lines: hintLines(card.lines), place });
    };
    if (now || this.hintDelay <= 0) open();
    else this.hintTimer = setTimeout(open, this.hintDelay);
  }

  private clearHintTimer(): void {
    if (this.hintTimer) clearTimeout(this.hintTimer);
    this.hintTimer = null;
  }

  // ------------------------------------------------------------------ Stage 26: inside the model
  setEarlyStop(n: number): void {
    this.trainExtra.update((t) => {
      const next = { ...t };
      if (n > 0) next['early_stop'] = n;
      else delete next['early_stop'];
      return next;
    });
  }

  tabLabel(tab: InsideTab): string {
    const d = this.T().inside;
    return tab === 'errors' ? d.tabErrors : tab === 'activations' ? d.tabActivations : d.tabWeights;
  }

  toggleInside(): void {
    this.insideOpen.update((o) => !o);
    if (this.insideOpen()) this.loadTab();
  }

  setInsideTab(tab: InsideTab): void {
    this.insideTab.set(tab);
    this.loadTab();
  }

  /** From the result's gradient note: the Weights tab, open. */
  openWeights(): void {
    this.insideOpen.set(true);
    this.insideTab.set('weights');
  }

  /** What the shown tab needs from the server, fetched once per run. */
  private loadTab(): void {
    const tab = this.shownTab();
    if (tab === 'errors' && !this.inspectRes() && !this.inspectBusy()) this.loadInspect(null);
    if (tab === 'activations' && !this.actRes() && !this.actBusy()) this.loadActivations({ index: this.actIndex() });
  }

  /** A new run: what was seen inside the last one is gone (and an open panel looks at the new one). */
  private resetInside(): void {
    this.inspectRes.set(null);
    this.inspectError.set(null);
    this.actRes.set(null);
    this.actError.set(null);
    this.actIndex.set(0);
    this.weightsAt.set(null);
    if (this.insideOpen()) queueMicrotask(() => this.loadTab());
  }

  private apiError(e: { error?: { error?: { title?: string }; detail?: string } }): string {
    return e?.error?.error?.title ? `${e.error.error.title}: ${e.error.detail ?? ''}` : this.errMsg(e);
  }

  loadInspect(pair: [number, number] | null): void {
    const run = this.tryRun();
    if (!run) return;
    this.inspectBusy.set(true);
    this.inspectError.set(null);
    this.api.inspect({ spec: run.spec, run_id: run.run_id, pair }).subscribe({
      next: (r) => {
        this.inspectBusy.set(false);
        if (r.run_id === this.tryRun()?.run_id) this.inspectRes.set(r);
      },
      error: (e) => {
        this.inspectBusy.set(false);
        this.inspectError.set(this.apiError(e));
      },
    });
  }

  /** A cell off the diagonal: the mistakes of that right class taken for that answer. */
  pickCell(right: number, answer: number): void {
    if (right === answer || !this.inspectRes()?.confusion[right]?.[answer]) return;
    this.loadInspect([right, answer]);
  }

  isPicked(right: number, answer: number): boolean {
    const p = this.inspectRes()?.pair;
    return !!p && p[0] === right && p[1] === answer;
  }

  /** A mistake: what the convolutions see in it. */
  openMistake(index: number): void {
    this.insideTab.set('activations');
    this.actIndex.set(index);
    this.loadActivations({ index });
  }

  stepExample(delta: number): void {
    const i = wrapIndex(this.actIndex(), delta, this.actTotal());
    this.actIndex.set(i);
    this.loadActivations({ index: i });
  }

  /** The drawing (or row) last tried in Try it. */
  actFromTry(): void {
    if (this.tryInput) this.loadActivations({ ...this.tryInput });
  }

  loadActivations(payload: { index?: number; input?: number[]; image?: unknown[] }): void {
    const run = this.tryRun();
    if (!run) return;
    this.actBusy.set(true);
    this.actError.set(null);
    this.api.activations({ spec: run.spec, run_id: run.run_id, ...payload, invert: 'auto', channels: 16 }).subscribe({
      next: (r) => {
        this.actBusy.set(false);
        if (r.run_id === this.tryRun()?.run_id) this.actRes.set(r);
      },
      error: (e) => {
        this.actBusy.set(false);
        this.actError.set(this.apiError(e));
      },
    });
  }

  abbr(label: string): string {
    return abbr(label);
  }

  bars(h: Hist | null | undefined): number[] {
    return barHeights(h);
  }

  sciText(v: number | null | undefined): string {
    return sci(v, this.lang() === 'ru' ? ',' : '.');
  }

  shapeText(shape: number[]): string {
    return shapeText(shape);
  }

  rmsLine(t: LayerTrace): string {
    return logPoints(t.grad_rms, 140, 28);
  }

  warnOf(id: string): 'vanishing' | 'exploding' | null {
    return layerWarning(id, this.trainResult()?.grad_warnings);
  }

  /** The small picture of what the network saw. */
  private paintSeen(r: PredictResult): void {
    setTimeout(() => {
      const c = this.trySeen()?.nativeElement;
      const px = previewRgba(r.input_used);
      const g = c?.getContext('2d');
      if (!c || !px || !g) return;
      c.width = px.width;
      c.height = px.height;
      g.putImageData(new ImageData(px.data as unknown as Uint8ClampedArray<ArrayBuffer>, px.width, px.height), 0, 0);
    });
  }

  /** Stage 24: switch the language — the page's words at once, the backend's on a fresh fetch. */
  setLanguage(lang: Lang): void {
    if (lang === this.lang()) return;
    setLang(lang);
    saveLang(this.themeEnv.store, lang);
    this.lang.set(lang);
    document.documentElement.lang = lang;
    this.api.layers().subscribe({ next: (ls) => this.layers.set(ls), error: () => undefined });
    this.loadOptimizers(); // their texts in the new language
    if (this.growCatalog()) this.loadGrowCatalog(); // Stage 33: the growth rules' texts too
    this.api.architectures().subscribe({ next: (a) => this.architectures.set(a), error: () => undefined });
    this.api.datasets().subscribe({ next: (ds) => this.datasets.set(ds), error: () => undefined });
    this.scheduleAnalysis(); // the problems, the shapes' notes and the fixes come back in the new language
    if (this.selectedEdge()) this.loadConnectionOptions();
  }

  /** A layer family's name in the page's language. */
  famName(key: string): string {
    return (this.T().fam as Record<string, string>)[key] ?? key;
  }

  private choiceLabels(
    choices: readonly { value: number; label: string; short: string }[],
    dflt: number,
    offLabel: string,
  ): { value: number; label: string; short: string }[] {
    const d = this.T();
    return choices.map((c) =>
      c.value === 0
        ? { value: 0, label: offLabel, short: d.checks.off }
        : { value: c.value, label: d.checks.pctRows(c.short, c.value === dflt), short: c.short },
    );
  }

  toggleTerm(p: Problem, term: string, ev: Event, label = term): void {
    ev.stopPropagation();
    const key = this.problemKey(p);
    const open = this.openTerm();
    this.openTerm.set(open && open.key === key && open.term === term ? null : { key, term, label });
  }

  termText(p: Problem): { term: string; text: string } | null {
    const open = this.openTerm();
    if (!open || open.key !== this.problemKey(p)) return null;
    const text = p.terms[open.term] ?? p.terms[open.term.replace(/s$/, '')];
    return text ? { term: open.label, text } : null;
  }

  /** Point the canvas at a problem: select its node or connection and bring it into view. */
  focusProblem(p: Problem, ev?: Event): void {
    ev?.stopPropagation();
    this.focusKey.set(this.problemKey(p));
    const e = p.edge?.length === 2 ? p.edge : null;
    const key = e ? `${e[0]}->${e[1]}` : null;
    if (e && key && this.edges().some((x) => `${x.source}->${x.target}` === key)) {
      this.selectedEdge.set(key);
      this.selectedId.set(null);
      this.connOptions.set(null);
      this.loadConnectionOptions();
      const a = this.nodes().find((n) => n.id === e[0]);
      const b = this.nodes().find((n) => n.id === e[1]);
      if (a && b) this.centerOn((a.x + b.x) / 2 + NODE_W / 2, (a.y + NODE_H + b.y) / 2);
      return;
    }
    const n = p.node_id ? this.nodes().find((x) => x.id === p.node_id) : null;
    if (n) {
      this.select(n.id);
      if (p.inner != null) this.innerSel.set(p.inner);
      this.centerOn(n.x + NODE_W / 2, n.y + NODE_H / 2);
    }
  }

  /** Pan so that the canvas point (x, y) sits in the upper middle of the visible canvas. */
  private centerOn(x: number, y: number): void {
    const wrap = document.querySelector('.canvas-wrap') as HTMLElement | null;
    const w = wrap?.clientWidth ?? 900;
    const h = wrap?.clientHeight ?? 600;
    const z = this.zoom();
    this.pan.set({ x: Math.round(w / 2 - x * z), y: Math.round(h * 0.38 - y * z) });
  }

  /** One click: apply a fix's edits to the graph (and do what only the editor can do). */
  applyFix(f: FixInfo, ev?: Event): void {
    ev?.stopPropagation();
    this.recordNow(); // Stage 23: a fix is one undo step
    let res;
    try {
      res = applyFixOps({ nodes: this.nodes(), edges: this.edges() }, f.ops, { nodeW: NODE_W, nodeH: NODE_H });
    } catch {
      this.showFixNote(this.T().msg.graphChanged);
      this.scheduleAnalysis();
      return;
    }
    const graphEdit = f.ops.some((o) => o.op !== 'ui' && o.op !== 'set_train');
    if (graphEdit) {
      this.nodes.set(res.nodes);
      this.edges.set(res.edges);
      this.pruneSelection();
      this.invalidateBuild();
      this.trainResult.set(null);
    }
    for (const [k, v] of Object.entries(res.train)) this.setTrainValue(k, v);
    this.runError.set(null);
    this.runErrorInfo.set(null);
    this.focusKey.set(null);
    this.openTerm.set(null);
    this.showFixNote(`✓ ${f.label}`);
    for (const a of res.ui) this.runUiAction(a);
    this.scheduleAnalysis();
    this.recordNow();
  }

  private showFixNote(text: string): void {
    this.fixNote.set(text);
    if (this.fixNoteTimer) clearTimeout(this.fixNoteTimer);
    this.fixNoteTimer = setTimeout(() => this.fixNote.set(null), 3500);
  }

  /** A number field typed in (epochs, batch, learning rate…): taken while it is in its range; on leaving the field
   * (change) kept in it, and the field shows what was kept — the backend refuses anything outside (schema.py). */
  typeIn(sig: WritableSignal<number>, r: Range, ev: Event, leaving = false): void {
    const el = ev.target as HTMLInputElement;
    const v = el.value.trim() === '' ? NaN : Number(el.value);
    if (!leaving) {
      if (fits(r, v)) sig.set(v);
      return;
    }
    const kept = keepIn(r, v) ?? sig();
    sig.set(kept);
    el.value = String(kept);
  }

  /** A training setting a fix changes. */
  private setTrainValue(name: string, v: unknown): void {
    switch (name) {
      case 'dataset':
        this.setDataset(String(v));
        break;
      case 'epochs':
        this.epochs.set(Number(v));
        break;
      case 'lr':
        this.lr.set(Number(v));
        break;
      case 'batch_size':
        this.batchSize.set(Number(v));
        break;
      case 'samples':
        this.samples.set(Number(v));
        break;
      case 'val_fraction':
        this.valFraction.set(Number(v));
        break;
      case 'test_fraction':
        this.testFraction.set(Number(v));
        break;
      case 'device':
        this.device.set(v as 'cpu' | 'cuda' | 'auto');
        break;
      case 'optimizer': {
        // Stage 31 (addition): as choosing it does — its weight decay back to its own
        const o = this.optimizers().find((x) => x.id === String(v));
        this.trainExtra.update((t) => (o ? withOptimizer(t, o) : { ...t, optimizer: String(v) }));
        break;
      }
      default:
        this.trainExtra.update((t) => ({ ...t, [name]: v }));
    }
  }

  /** What a fix asks of the editor itself. */
  private runUiAction(a: string): void {
    switch (a) {
      case 'open_data':
        this.openData();
        break;
      case 'use_example_text':
        if (this.dataset() !== 'text') this.setDataset('text');
        this.useExampleText();
        break;
      case 'open_library':
        document.querySelector('.arch-list')?.scrollIntoView({ behavior: 'smooth', block: 'start' });
        this.libraryFlash.set(true);
        setTimeout(() => this.libraryFlash.set(false), 1800);
        break;
      case 'open_weights':
        (document.querySelector('.weights-file') as HTMLInputElement | null)?.click();
        break;
      case 'train':
        this.onTrain();
        break;
      case 'run_once':
        this.onRunOnce();
        break;
      case 'try_clear': // Stage 25
        this.tryRow.set('');
        this.tryClear();
        break;
      case 'edit_formula': {
        // Stage 31: the formula of the layer at fault — the one selected, else one with a problem, else the first
        const ns = this.nodes().filter((n) => n.type === 'Formula');
        const faulty = new Set(this.problemList().map((p) => p.node_id));
        const n = ns.find((x) => x.id === this.selectedId()) ?? ns.find((x) => faulty.has(x.id)) ?? ns[0];
        if (n) this.editNodeFormula(n);
        break;
      }
    }
  }

  /** Clear the canvas (Ctrl+Z brings it back). */
  clearGraph(): void {
    if (!this.nodes().length) return;
    this.recordNow();
    this.nodes.set([]);
    this.edges.set([]);
    this.recordNow();
    this.selectOnly([]);
    this.connectFrom.set(null);
    this.invalidateBuild();
    this.trainResult.set(null);
    this.runError.set(null);
    this.showNotice('info', this.T().msg.cleared);
  }

  // ---------------------------------------------------------------- connect
  /** Connect two layers — or say why not. */
  connectNodes(source: string, target: string): boolean {
    const refusal = connectRefusal(this.nodes(), this.edges(), source, target, (n) => this.maxInputs(n));
    if (refusal) {
      if (source !== target) this.showNotice('warn', refusal);
      return false;
    }
    this.step(() => this.edges.update((es) => [...es, { source, target }]));
    this.invalidateBuild();
    return true;
  }

  /** The other way to connect: click an output port, then an input port. */
  finishConnect(targetId: string, ev: Event): void {
    ev.stopPropagation();
    const src = this.connectFrom();
    this.connectFrom.set(null);
    if (src) this.connectNodes(src, targetId);
  }

  cancelConnect(): void {
    this.connectFrom.set(null);
  }

  // ------------------------------------------- dragging a wire out of a port (Stage 23)
  wireDown(id: string, ev: PointerEvent): void {
    if (ev.button !== 0) return;
    ev.stopPropagation();
    ev.preventDefault();
    this.closeMenu();
    this.wireFrom.set(id);
    this.wireEnd.set(this.toCanvas(ev.clientX, ev.clientY));
    this.wireMoved = false;
    this.wireHover.set(null);
  }

  /** While a wire is dragged: every other node -> why it cannot take it (null: it can). */
  wireTargets = computed(() => {
    const from = this.wireFrom();
    if (!from) return null;
    const ns = this.nodes();
    const es = this.edges();
    return new Map(ns.filter((n) => n.id !== from).map((n) => [n.id, connectRefusal(ns, es, from, n.id, (x) => this.maxInputs(x))]));
  });

  /** The wire being dragged, from its port to the pointer. */
  wirePath = computed(() => {
    const from = this.nodes().find((n) => n.id === this.wireFrom());
    if (!from) return '';
    const x1 = from.x + NODE_W / 2;
    const y1 = from.y + NODE_H;
    const e = this.wireEnd();
    const k = Math.max(36, Math.abs(e.y - y1) / 2);
    return `M ${x1} ${y1} C ${x1} ${y1 + k}, ${e.x} ${e.y - k}, ${e.x} ${e.y}`;
  });

  /** The wire reaches a node: can it take it — and what would happen to the data? */
  wireEnter(target: string, ev: PointerEvent): void {
    const from = this.wireFrom();
    if (!from || target === from) return;
    const refusal = this.wireTargets()?.get(target) ?? null;
    const at = this.toCanvas(ev.clientX, ev.clientY);
    this.wireHover.set({ target, text: refusal ?? this.T().msg.checking, kind: refusal ? 'bad' : 'wait', x: at.x, y: at.y });
    if (refusal) return;
    const seq = ++this.wireCheckSeq;
    this.api.connectionOptions(this.toSpec([...this.edges(), { source: from, target }]), from, target).subscribe({
      next: (o) => {
        if (seq === this.wireCheckSeq) this.wireHover.update((h) => (h && h.target === target ? { ...h, ...fitNote(o) } : h));
      },
      error: () => {
        if (seq === this.wireCheckSeq) {
          this.wireHover.update((h) => (h && h.target === target ? { ...h, text: this.T().msg.dropToConnect, kind: 'wait' } : h));
        }
      },
    });
  }

  wireLeave(target: string): void {
    if (this.wireHover()?.target === target) this.wireHover.set(null);
  }

  /** The wire is dropped on a node (or its input port): connect. */
  wireUp(target: string, ev: PointerEvent): void {
    const from = this.wireFrom();
    if (!from) return;
    ev.stopPropagation();
    this.endWire();
    if (target !== from) this.connectNodes(from, target);
  }

  private endWire(): void {
    this.wireFrom.set(null);
    this.wireHover.set(null);
    this.wireCheckSeq++;
  }

  // -------------------------------------------------------------- dragging
  /** Press on a node: choose it (Shift / Ctrl: add or remove it), then drag the chosen ones. */
  nodePointerDown(id: string, ev: PointerEvent): void {
    if (ev.button !== 0) return; // the right button opens the menu
    ev.stopPropagation();
    this.closeMenu();
    if (this.wireFrom()) return;
    if (ev.shiftKey || ev.ctrlKey || ev.metaKey) {
      const sel = new Set(this.selection());
      if (sel.has(id)) {
        sel.delete(id);
        this.selection.set(sel);
        this.selectedId.set(sel.size ? [...sel][sel.size - 1] : null);
        return;
      }
      sel.add(id);
      this.selection.set(sel);
      this.selectedId.set(id);
      this.selectedEdge.set(null);
    } else if (!this.selection().has(id)) {
      this.select(id);
    } else {
      this.selectedId.set(id);
      this.selectedEdge.set(null);
    }
    const p = this.toCanvas(ev.clientX, ev.clientY);
    const ids = this.selection();
    this.recordNow(); // an edit just before the drag is a step of its own
    this.dragStart = {
      x: p.x,
      y: p.y,
      primary: id,
      at: new Map(this.nodes().filter((n) => ids.has(n.id)).map((n) => [n.id, { x: n.x, y: n.y }])),
      moved: false,
    };
    this.mode = 'drag';
  }

  /** Press on the empty canvas: pan — or, with Shift, draw a selection box (Ctrl+Shift: add to it). */
  canvasDown(ev: PointerEvent): void {
    if (ev.button !== 0) return;
    this.closeMenu();
    if (ev.shiftKey) {
      const p = this.toCanvas(ev.clientX, ev.clientY);
      this.mode = 'box';
      this.boxStart = { ...p, add: ev.ctrlKey || ev.metaKey };
      this.box.set(rectOf(p.x, p.y, p.x, p.y));
      return;
    }
    this.mode = 'pan';
    this.lastX = ev.clientX;
    this.lastY = ev.clientY;
    this.selectOnly([]);
    this.cancelConnect();
  }

  @HostListener('document:pointermove', ['$event'])
  onPointerMove(ev: PointerEvent): void {
    if (this.wireFrom()) {
      const p = this.toCanvas(ev.clientX, ev.clientY);
      const e0 = this.wireEnd();
      if (Math.abs(p.x - e0.x) + Math.abs(p.y - e0.y) > 2) this.wireMoved = true;
      this.wireEnd.set(p);
      return;
    }
    if (this.mode === 'idle') return;
    if (this.mode === 'drag') return this.dragTo(ev);
    if (this.mode === 'mini') return this.miniMove(ev);
    if (this.mode === 'box' && this.boxStart) {
      const p = this.toCanvas(ev.clientX, ev.clientY);
      this.box.set(rectOf(this.boxStart.x, this.boxStart.y, p.x, p.y));
      return;
    }
    const dx = ev.clientX - this.lastX;
    const dy = ev.clientY - this.lastY;
    this.lastX = ev.clientX;
    this.lastY = ev.clientY;
    if (this.mode === 'pan') this.pan.update((p) => ({ x: p.x + dx, y: p.y + dy }));
  }

  /** Move the chosen nodes with the pointer; the one under it snaps to the grid, the rest follow. */
  private dragTo(ev: PointerEvent): void {
    const d = this.dragStart;
    if (!d) return;
    const p = this.toCanvas(ev.clientX, ev.clientY);
    if (!d.moved && Math.abs(p.x - d.x) + Math.abs(p.y - d.y) < 3 / this.zoom()) return; // a click, not a drag
    d.moved = true;
    const base = d.at.get(d.primary)!;
    let nx = base.x + p.x - d.x;
    let ny = base.y + p.y - d.y;
    if (this.snapOn()) {
      nx = snap(nx);
      ny = snap(ny);
    }
    const dx = nx - base.x;
    const dy = ny - base.y;
    this.nodes.update((ns) =>
      ns.map((n) => {
        const s0 = d.at.get(n.id);
        return s0 ? { ...n, x: s0.x + dx, y: s0.y + dy } : n;
      }),
    );
  }

  @HostListener('document:pointerup')
  onPointerUp(): void {
    const from = this.wireFrom();
    if (from) {
      this.endWire();
      if (!this.wireMoved) this.connectFrom.set(from); // a click on the port: now click an input port
      return;
    }
    if (this.mode === 'box') {
      const r = this.box();
      const keep = this.boxStart?.add ? [...this.selection()] : [];
      this.box.set(null);
      this.boxStart = null;
      if (r) this.selectOnly([...new Set([...keep, ...nodesInRect(this.nodes(), r, NODE_W, NODE_H)])]);
    }
    const dragged = this.mode === 'drag' && !!this.dragStart?.moved;
    this.mode = 'idle';
    this.dragStart = null;
    this.miniFrozen = null;
    if (dragged) this.recordNow();
  }

  /** The wheel zooms around the pointer. */
  onWheel(ev: WheelEvent): void {
    ev.preventDefault();
    this.closeMenu();
    const r = (ev.currentTarget as HTMLElement | null)?.getBoundingClientRect();
    this.zoomAt(ev.deltaY < 0 ? 1.1 : 1 / 1.1, ev.clientX - (r?.left ?? 0), ev.clientY - (r?.top ?? 0));
  }

  // ---------------------------------------------------------------- params
  private coerceParam(p: ParamDef, raw: unknown): unknown {
    if (p.type === 'growrules') return raw && typeof raw === 'object' && !Array.isArray(raw) ? raw : {}; // Stage 34
    if (p.type === 'int') return Math.round(Number(raw));
    if (p.type === 'float') return Number(raw);
    if (p.type === 'bool') return !!raw;
    if (p.type === 'intlist') {
      return String(raw)
        .split(',')
        .map((s) => parseInt(s.trim(), 10))
        .filter((x) => !Number.isNaN(x));
    }
    return String(raw);
  }

  /** Stage 28 — a wiring check's fix that changes the network (the Input's shape, the last layer's outputs): one undo step. */
  applyGraphFix(f: GraphFix): void {
    if (!this.nodes().some((n) => n.id === f.node)) return;
    this.recordNow();
    this.nodes.update((ns) =>
      ns.map((n) => (n.id === f.node ? { ...n, params: { ...n.params, [f.param]: structuredClone(f.value) } } : n)),
    );
    this.invalidateBuild();
    this.trainResult.set(null);
    this.scheduleAnalysis();
    this.recordNow();
  }

  setParam(nodeId: string, p: ParamDef, raw: unknown): void {
    const val = this.coerceParam(p, raw);
    this.nodes.update((ns) =>
      ns.map((n) => {
        if (n.id !== nodeId) return n;
        const params: Record<string, unknown> = { ...n.params, [p.name]: val };
        // Stage 34: another algorithm has other growth rules — the old ones go
        if (n.type === 'GrowingNet' && p.name === 'algorithm' && n.params['algorithm'] !== val) params['rules'] = {};
        return { ...n, params };
      }),
    );
    this.invalidateBuild();
  }

  /** Stage 34 — a growing network's growth rules as its inspector shows them: its algorithm's, each with its value. */
  growRulesOf(params: Record<string, unknown>): { def: GrowSetting; value: number }[] {
    const algo = String(params['algorithm'] ?? 'gng');
    const defs = this.growCatalog()?.algorithms.find((a) => a.id === algo)?.params ?? [];
    const raw = params['rules'];
    const rules = (raw && typeof raw === 'object' && !Array.isArray(raw) ? raw : {}) as Record<string, unknown>;
    return defs.map((def) => ({ def, value: typeof rules[def.key] === 'number' ? (rules[def.key] as number) : def.value }));
  }

  // ---- Stage 37: where each field's "?" leads ----
  /** A layer's setting: the layer's topic at that setting (an inner layer of a Repeat block: that layer's). */
  paramTopic(nodeId: string, inner: number | null, p: ParamDef): string {
    const n = this.nodes().find((x) => x.id === nodeId);
    const type = inner != null && n && n.id === this.selectedId() ? (this.blockLayers()[inner]?.type ?? n.type) : n?.type;
    return `layer/${type ?? ''}#${p.name}`;
  }

  /** The dataset field: the chosen dataset's own topic (an unknown one: the field's). */
  readonly datasetTopic = computed(() => {
    const id = this.dataset();
    return MANUAL_DATASETS.has(id) ? `data/${id}` : 'train/dataset';
  });

  /** A growth rule of a growing network: its algorithm's topic, at the rule. */
  growRuleTopic(params: Record<string, unknown>, key: string): string {
    return `grow/${String(params['algorithm'] ?? 'gng')}#${key}`;
  }

  /** Stage 34 — one growth rule changed, kept in its range (the field shows what was kept). */
  setGrowRule(nodeId: string, inner: number | null, p: ParamDef, params: Record<string, unknown>, def: GrowSetting, ev: Event): void {
    const el = ev.target as HTMLInputElement;
    const v = clampTo(def, parseFloat(el.value));
    el.value = String(v);
    const raw = params['rules'];
    const rules = { ...((raw && typeof raw === 'object' && !Array.isArray(raw) ? raw : {}) as Record<string, number>), [def.key]: v };
    this.setP(nodeId, inner, p, rules);
  }

  /** Stage 34 — what a growing network of the graph grew in the last training. */
  growSummaryOf(id: string) {
    return this.trainResult()?.growing?.find((g) => g.id === id) ?? null;
  }

  /** Stage 34 — its numbers and what its rules did and the limits it reached, in the page's words. */
  growSummaryText(id: string): { line: string; effects: string[] } | null {
    const s = this.growSummaryOf(id);
    if (!s) return null;
    const loc = this.loc();
    const n = (v: number) => effectNumber(v, loc);
    const words = this.T().grow as unknown as EffectWords;
    const cat = this.growCatalog();
    const codes = cat?.algorithms.find((a) => a.id === s.algorithm)?.rules ?? [];
    const effects = codes.map((code) => {
      const count = s.rules[code + '_n'];
      const value = code === 'moved_b' || code === 'moved_n' ? (count ? (s.rules[code] ?? 0) / count : 0) : (s.rules[code] ?? 0);
      return ruleWords(words, { code, value, text: '', params: [] }, loc);
    });
    for (const [code, h] of Object.entries(s.limits)) {
      const limit = code === 'max_nodes' ? s.max_nodes : (cat?.limits.find((l) => l.key === (LIMIT_OF[code] ?? code))?.value ?? 0);
      effects.push(hitWords(words, { code, first: h.first, count: h.count, limit, text: '' }, false, loc));
    }
    return { line: this.T().grow.nodeGrownLine(n(s.nodes), n(s.edges), n(s.clusters), n(s.rows)), effects };
  }

  // -------------------------------------------------------- block inner chain
  nodeTitle(n: EditorNode): string {
    if (n.type === 'Formula' && typeof n.params['name'] === 'string' && n.params['name'].trim()) {
      return n.params['name'].trim(); // Stage 31: your activation goes by its name
    }
    if (n.type === 'Input' && typeof n.params['name'] === 'string' && n.params['name'].trim()) {
      return `Input · ${n.params['name'].trim()}`; // Stage 19: a model can take several inputs
    }
    if (n.type === 'Repeat' && typeof n.params['name'] === 'string' && n.params['name'].trim()) {
      const reps = Number(n.params['repeat'] ?? 1);
      return reps > 1 ? `${n.params['name'].trim()} ×${reps}` : n.params['name'].trim(); // Stage 32: a block of yours
    }
    return n.type === 'Repeat' ? this.T().canvas.blockTimes(String(n.params['repeat'] ?? 1)) : n.type;
  }

  innerSummary(n: EditorNode): string {
    const ls = (n.params['layers'] as { type: string }[]) ?? [];
    return ls.length ? ls.map((l) => l.type).join(' → ') : '(empty)';
  }

  innerInfo(type: string): LayerInfo | null {
    return this.layers().find((l) => l.type === type) ?? null;
  }

  addInner(type: string): void {
    if (!type) return;
    const info = this.innerInfo(type);
    const params: Record<string, unknown> = {};
    if (info) for (const p of info.params) params[p.name] = structuredClone(p.default);
    const blkId = this.selectedId();
    this.step(() =>
      this.nodes.update((ns) =>
        ns.map((n) => {
          if (n.id !== blkId) return n;
          const layers = [...((n.params['layers'] as unknown[]) ?? []), { type, params }];
          return { ...n, params: { ...n.params, layers } };
        }),
      ),
    );
    this.innerSel.set(this.blockLayers().length - 1);
    this.invalidateBuild();
  }

  removeInner(idx: number): void {
    const blkId = this.selectedId();
    this.step(() =>
      this.nodes.update((ns) =>
        ns.map((n) => {
          if (n.id !== blkId) return n;
          const layers = ((n.params['layers'] as unknown[]) ?? []).filter((_, i) => i !== idx);
          return { ...n, params: { ...n.params, layers } };
        }),
      ),
    );
    this.innerSel.set(null);
    this.invalidateBuild();
  }

  setInnerParam(idx: number, p: ParamDef, raw: unknown): void {
    const val = this.coerceParam(p, raw);
    const blkId = this.selectedId();
    this.nodes.update((ns) =>
      ns.map((n) => {
        if (n.id !== blkId) return n;
        const layers = [...((n.params['layers'] as { type: string; params: Record<string, unknown> }[]) ?? [])];
        if (!layers[idx]) return n;
        layers[idx] = { ...layers[idx], params: { ...layers[idx].params, [p.name]: val } };
        return { ...n, params: { ...n.params, layers } };
      }),
    );
    this.invalidateBuild();
  }

  paramDisplay(n: EditorNode, p: ParamDef): string | number {
    const v = n.params[p.name];
    if (p.type === 'intlist') return Array.isArray(v) ? v.join(', ') : String(v ?? '');
    return v as string | number;
  }

  // ------------------------------------------------------------------- run
  private toSpec(edgesOverride?: EditorEdge[]): GraphSpec {
    const train: GraphSpec['train'] = {
      ...(this.trainExtra() as Partial<TrainCfg>), // optimizer, seed, … as the project carries them
      dataset: this.dataset(),
      epochs: this.epochs(),
      lr: this.lr(),
      batch_size: this.batchSize(),
      samples: this.samples(),
      val_fraction: this.valFraction(),
      test_fraction: this.testFraction(),
    };
    // Start from loaded weights only while they are loaded (a stale id in a project is dropped).
    delete train.init_run;
    const loaded = this.loadedWeights();
    if (loaded) train.init_run = loaded.run_id;
    // Stage 28: your table and how its columns feed the network (the backend makes the numbers)
    if (this.dataset() === 'custom' && this.customTable()) {
      train.table = this.customTable()!;
      train.mapping = this.customWiring();
    }
    if (this.dataset() === 'text') {
      train.text = this.textData();
      train.tokenizer = this.tokenizer(); // Stage 29
      train.bpe_vocab = this.bpeVocab();
    }
    if (this.dataset() === 'candles') {
      // Stage 30: your table, read as price candles
      if (this.customTable()) train.table = this.customTable()!;
      train.candles = this.candleSettings();
    }
    if (this.saveCheckpoint()) train.checkpoint = true;
    if (this.resumeCheckpoint()) train.resume = true;
    // The GPU only where this backend has one: a project saved on a CUDA machine still trains elsewhere.
    if (this.device() !== 'cpu' && this.cudaAvailable()) train.device = this.device();
    // Stage 23: switched-off layers leave the graph the backend sees (their input passes straight on)
    const active = activeGraph(this.nodes(), edgesOverride ?? this.edges());
    const spec: GraphSpec = {
      nodes: active.nodes.map((n) => ({ id: n.id, type: n.type, params: n.params })),
      edges: active.edges.map((e) => [e.source, e.target]),
      train,
    };
    const settings = edgeSettings(active.edges);
    if (settings.length) spec.edge_settings = settings; // only when a connection is not on auto
    return spec;
  }

  /** The training settings the editor's controls hold, as saved in a project. */
  private uiTrain(): Partial<TrainCfg> {
    const t: Partial<TrainCfg> = {
      dataset: this.dataset(),
      epochs: this.epochs(),
      lr: this.lr(),
      batch_size: this.batchSize(),
      samples: this.samples(),
    };
    if (this.textData()) t.text = this.textData(); // and so does your text (Stage 18)
    if (this.tokenizer() !== 'char') t.tokenizer = this.tokenizer(); // Stage 29: BPE, and its size
    if (this.bpeVocab() !== 512) t.bpe_vocab = this.bpeVocab();
    if (this.customMapping()) t.mapping = this.customMapping()!; // Stage 28: your wiring (none: the default rule)
    if (!sameCandles(this.candleSettings(), DEFAULT_CANDLES)) t.candles = this.candleSettings(); // Stage 30
    if (this.saveCheckpoint()) t.checkpoint = true;
    if (this.resumeCheckpoint()) t.resume = true;
    if (this.device() !== 'cpu') t.device = this.device();
    if (this.valFraction() !== DEFAULT_VAL_FRACTION) t.val_fraction = this.valFraction();
    if (this.testFraction() !== DEFAULT_TEST_FRACTION) t.test_fraction = this.testFraction();
    return t;
  }

  /** Stage 17 — a parameter count in words (8.2B, 671B) for the library. */
  human(n: number | null | undefined): string {
    return humanCount(n);
  }

  /** Stage 17 — the live build says the network is too big to train here (a real-size flagship). */
  inspectOnly = computed(() => this.analysis()?.trainable === false);

  /** Stage 17 — where the flagship group starts in the library list. */
  firstFlagship = computed(() =>
    this.architectures().findIndex((a) => a.scale === 'mini' && a.category === 'language'),
  );
  /** Stage 19 — where the image / 3D / sound / vision flagships start. */
  firstVisionFlagship = computed(() =>
    this.architectures().findIndex((a) => a.scale === 'mini' && a.category !== 'language'),
  );
  /** Stage 19 — why the network cannot be trained here yet (several inputs, a picture as output). */
  trainNote = computed(() => this.analysis()?.train_note ?? null);
  /** Stage 19 — small enough to run once here (a real-size flagship is not). */
  runnable = computed(() => this.analysis()?.runnable !== false);
  /** Stage 20 — what training will teach this graph (from the live build). */
  taskName = computed(() => this.analysis()?.task ?? null);
  /** Stage 20 — the gallery while training: the pictures after the latest epoch. */
  liveGallery = signal<GalleryImage[]>([]);
  liveGalleryEpoch = signal(0);
  /** Stage 20 — pictures drawn with the trained weights, and the Draw controls. */
  drawResult = signal<DrawResult | null>(null);
  drawBusy = signal(false);
  drawError = signal<string | null>(null);
  drawLabel = signal('');
  drawCount = signal(10);
  drawSteps = signal(50);
  drawGuidance = signal(1);
  private drawSeed = 0;
  private imgCache = new Map<string, string>();
  drawClassOptions = computed(() => Array.from({ length: this.trainResult()?.draw_classes ?? 0 }, (_, i) => i));

  /** Stage 20 — the VAE sampling layer (it lets a reconstruction network draw new pictures). */
  isSampler = (l: { type: string }): boolean => l.type === 'Reparameterize';

  isGenerative(task: string | null | undefined): boolean {
    return task === 'reconstruction' || task === 'diffusion';
  }

  /** A gallery picture as a data URL (painted once on a canvas, then cached). */
  imgUrl(g: GalleryImage): string {
    return pictureUrl(g, this.imgCache);
  }

  /** Stage 20 — draw new pictures with the trained weights. */
  onDraw(): void {
    const runId = this.currentRunId();
    if (!runId) return;
    this.drawBusy.set(true);
    this.drawError.set(null);
    this.drawSeed += 1;
    const label = this.drawLabel() === '' ? null : Number(this.drawLabel());
    this.api
      .draw(this.toSpec(), runId, this.drawCount(), label, this.drawSteps(), this.drawGuidance(), this.drawSeed)
      .subscribe({
        next: (r) => {
          this.drawResult.set(r);
          this.drawBusy.set(false);
        },
        error: (err) => {
          this.drawError.set(err?.status === 405 ? this.T().msg.outdated : this.errMsg(err));
          this.drawBusy.set(false);
        },
      });
  }

  /** Stage 19 — the last forward pass on random inputs. */
  onceResult = signal<RunResult | null>(null);
  onceBusy = signal(false);
  onceError = signal<string | null>(null);

  /** Stage 19 — run the network once on random inputs: does it run, what comes out, how fast. */
  onRunOnce(): void {
    if (!this.nodes().length) return;
    this.onceBusy.set(true);
    this.onceError.set(null);
    this.api.run(this.toSpec()).subscribe({
      next: (r) => {
        this.onceResult.set(r);
        this.onceBusy.set(false);
      },
      error: (err) => {
        this.onceResult.set(null);
        this.onceError.set(err?.status === 404 || err?.status === 405 ? this.T().msg.outdated : this.errMsg(err));
        const info = this.errInfo(err);
        if (info.code) this.showRunProblem(info);
        this.onceBusy.set(false);
      },
    });
  }

  shapeStr(s: number[] | null | undefined): string {
    return (s ?? []).join('×');
  }

  /** What Run once fed an input, in words. */
  kindText(kind: string): string {
    const d = this.T().msg;
    return kind === 'tokens' ? d.kindTokens : kind === 'timestep' ? d.kindSteps : d.kindNumbers;
  }

  sampleStr(v: number[]): string {
    return v.map((x) => (Math.abs(x) >= 100 ? x.toExponential(2) : this.dec(x, 3))).join('  ');
  }

  /** Stage 16 — the "Final test" picker. */
  setTestFraction(v: string | number): void {
    const f = Number(v);
    if (!Number.isFinite(f) || f < 0 || f > 0.5) return;
    this.testFraction.set(f);
    this.trainResult.set(null);
  }

  /** Stage 16 — the final test on the current weights (the last training, or the loaded file). */
  onTest(): void {
    const runId = this.currentRunId();
    if (!runId) return;
    this.testBusy.set(true);
    this.testError.set(null);
    this.api.test(this.toSpec(), runId).subscribe({
      next: (r) => {
        this.testResult.set(r);
        this.testBusy.set(false);
        // bring the result into view: it sits under the training numbers
        setTimeout(() => document.querySelector('.final-test')?.scrollIntoView({ block: 'nearest', behavior: 'smooth' }), 60);
      },
      error: (err) => {
        this.testError.set(this.errMsg(err));
        const info = this.errInfo(err);
        if (info.code) this.showRunProblem(info); // Stage 21: e.g. no test part -> "Set Final test to 10 %"
        this.testBusy.set(false);
      },
    });
  }

  /** Stage 16 — download the current weights as a .pt file. */
  onSaveWeights(): void {
    const runId = this.currentRunId();
    if (!runId) return;
    const a = document.createElement('a');
    a.href = this.api.weightsUrl(runId, projectFileName(this.projectName()).replace(/\.mlc\.json$/, ''));
    a.download = '';
    document.body.appendChild(a);
    a.click();
    a.remove();
  }

  /** Stage 16 — load a weights file (.pt) into this graph. */
  onWeightsFile(ev: Event): void {
    const input = ev.target as HTMLInputElement;
    const file = input.files?.[0];
    input.value = '';
    if (!file) return;
    if (file.size > MAX_WEIGHTS_BYTES) {
      this.showNotice('error', this.T().msg.weightsTooBig(file.name));
      return;
    }
    this.weightsBusy.set(true);
    file
      .arrayBuffer()
      .then((buf) => {
        this.api.uploadWeights(this.toSpec(), toBase64(buf), file.name).subscribe({
          next: (info) => {
            this.loadedWeights.set({ run_id: info.run_id, name: file.name, info });
            this.trainResult.set(null);
            this.weightsBusy.set(false);
            this.showNotice('info', this.T().msg.weightsLoaded(info.note ?? this.T().msg.weightsLoadedDefault));
          },
          error: (err) => {
            this.weightsBusy.set(false);
            this.showNotice('error', this.T().msg.couldNotLoad(file.name, this.errMsg(err)));
          },
        });
      })
      .catch(() => {
        this.weightsBusy.set(false);
        this.showNotice('error', this.T().msg.couldNotRead(file.name));
      });
  }

  /** Stop starting from the loaded weights (the next Train starts fresh). */
  clearLoadedWeights(): void {
    this.loadedWeights.set(null);
  }

  /** Stage 15 — the "Check on new data" picker. */
  setValFraction(v: string | number): void {
    const f = Number(v);
    if (!Number.isFinite(f) || f < 0 || f > 0.5) return;
    this.valFraction.set(f);
    this.trainResult.set(null);
  }

  /** Stage 15 — a share as a percentage for the picker ("25 %"). */
  pct(v: number): string {
    return `${Math.round(v * 100)} %`;
  }

  /** Stage 15 — the verdict's symbol: ✓ generalises, ⚠ otherwise. */
  fitIcon(fit: string | null | undefined): string {
    return fit === 'generalises' ? '✓' : '⚠';
  }

  onBuild(): void {
    this.busy.set(true);
    this.runError.set(null);
    this.runErrorInfo.set(null);
    this.proposals.set([]);
    this.trainResult.set(null);
    const spec = this.toSpec();
    this.api.build(spec).subscribe({
      next: (r) => {
        this.buildResult.set(r);
        this.busy.set(false);
      },
      error: (e) => {
        this.buildResult.set(null);
        this.runError.set(this.errMsg(e));
        const info = this.errInfo(e);
        this.runErrorInfo.set(info);
        this.busy.set(false);
        if (info.code) {
          // Stage 21: the Problems panel explains it, with its fixes; the view jumps to the culprit
          this.problemsOpen.set(true);
          this.focusProblem(this.asProblem(info));
        } else {
          this.fetchSuggestions(spec); // an older backend: offer a one-click adapter if a shape mismatch is fixable
        }
      },
    });
  }

  /** Stage 36.1 — train in Google Colab: save a task file (this graph and its training setup, as Train would
   *  send them) and open the notebook that trains it in the user's own Colab, on a Google GPU. Nothing trains
   *  on the server behind this editor; the weights come back through Load weights. */
  onColab(): void {
    const blocked = this.trainBlocker();
    if (blocked) {
      this.runError.set(blocked);
      return;
    }
    this.runError.set(null);
    const name = this.projectName();
    const file = colabFileName(name);
    const task = colabTask(name, this.toSpec(), this.lang());
    const url = URL.createObjectURL(new Blob([JSON.stringify(task)], { type: 'application/json' }));
    const a = document.createElement('a');
    a.href = url;
    a.download = file;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
    // Not 'noopener' in the features: with it window.open always answers null, and a blocked pop-up
    // could not be told apart; the new tab loses its link back to this page by hand instead.
    const tab = window.open(COLAB_NOTEBOOK_URL, '_blank');
    if (tab) tab.opener = null;
    const steps = this.T().msg.colabSteps(file, this.staticSite);
    // A blocked pop-up still gets its way to Colab: the link, in words, after the steps.
    this.showNotice('info', this.T().msg.colabSaved(file), tab === null ? [...steps, this.T().msg.colabPopup(COLAB_NOTEBOOK_URL)] : steps, true);
  }

  /** What keeps a training from starting, in words — the data it needs is missing or wired wrong — or null.
   *  Train and the Colab button (Stage 36.1) ask the same before anything leaves the editor. */
  private trainBlocker(): string | null {
    if (this.dataset() === 'custom') {
      if (!this.customTable()?.rows.length) return this.T().msg.selectData;
      // Stage 28: a wiring training would refuse is told before anything is sent
      const errs = this.customIssues().filter((i) => i.level === 'error');
      if (errs.length) return `${this.T().wiring.errors(errs.length)}: ${wiringIssueText(this.T().wiring, errs[0])}`;
    }
    if (this.dataset() === 'text' && !this.textData().trim()) return this.T().msg.addText;
    if (this.dataset() === 'candles' && !this.customTable()?.rows.length) return this.T().candles.needTable;
    return null;
  }

  onTrain(): void {
    const blocked = this.trainBlocker();
    if (blocked) {
      this.runError.set(blocked);
      return;
    }
    this.genResult.set(null);
    this.candlePred.set(null); // Stage 30: they spoke of the run before
    this.candlePredError.set(null);
    this.busy.set(true);
    this.runError.set(null);
    this.runErrorInfo.set(null);
    this.proposals.set([]);
    this.trainResult.set(null);
    this.liveLoss.set([]);
    this.liveAcc.set([]);
    this.liveValAcc.set([]);
    this.liveGallery.set([]);
    this.drawResult.set(null);
    this.drawError.set(null);
    const spec = this.toSpec();
    this.liveR2.set(
      (this.dataset() === 'custom' && this.customTask() === 'regression') ||
        (this.dataset() === 'candles' && this.candleSettings().target === 'return'), // Stage 30: a return is a number
    );
    this.stepBatch.reset();
    const epochs = this.epochs();
    const batch = this.batchSize();
    const cap = Number(this.trainExtra()['steps']) || null;
    this.api
      .trainStream(spec, (e) => {
        if (e.type === 'step') {
          this.stepBatch.push(e); // Stage 22: no drawing here — the page takes the steps once per frame
          return;
        }
        this.stepBatch.flush(); // whatever else arrives, the steps before it come first
        if (e.type === 'start') {
          this.liveLoss.set([]);
          this.liveAcc.set([]);
          this.liveValAcc.set([]);
          this.trainLive.set({ step: 0, total: totalSteps(e, epochs, batch, cap), epoch: 0, epochs, acc: null, valAcc: null });
        } else if (e.type === 'epoch') {
          if (e.acc != null) this.liveAcc.update((a) => [...a, e.acc as number]);
          if (e.val_acc != null) this.liveValAcc.update((a) => [...a, e.val_acc as number]);
          this.trainLive.update((t) =>
            t ? { ...t, epoch: e.epoch ?? t.epoch, acc: e.acc ?? t.acc, valAcc: e.val_acc ?? t.valAcc } : t,
          );
        } else if (e.type === 'samples' && e.images) {
          this.liveGallery.set(e.images); // Stage 20: the pictures after this epoch
          this.liveGalleryEpoch.set(e.epoch ?? 0);
        } else if (e.type === 'done' && e.result) {
          this.trainLive.set(null);
          this.trainResult.set(e.result);
          this.rememberRun(e.result, spec); // Stage 25: Try it and Compare use the graph it was trained as
          if (e.result.run_id) this.loadedWeights.set(null); // the loaded weights went into this run
          this.busy.set(false);
        } else if (e.type === 'error') {
          this.trainLive.set(null);
          this.runError.set(e.detail ?? this.T().msg.trainingFailed);
          if (e.error?.code) this.showRunProblem(e.error);
          this.busy.set(false);
        }
      })
      .then(() => {
        this.stepBatch.flush();
        this.trainLive.set(null);
        if (this.busy() && !this.trainResult()) this.busy.set(false); // stream ended without a result
      })
      .catch((err) => {
        this.stepBatch.reset();
        this.trainLive.set(null);
        if (err?.fallback) {
          // older backend without /train/stream — fall back to the plain endpoint
          this.api.train(spec).subscribe({
            next: (r) => {
              this.trainResult.set(r);
              this.rememberRun(r, spec);
              this.busy.set(false);
            },
            error: (e) => {
              this.runError.set(this.errMsg(e));
              this.busy.set(false);
            },
          });
        } else {
          this.runError.set(err?.detail || this.errMsg(err));
          if (err?.error?.code) this.showRunProblem(err.error);
          this.busy.set(false);
        }
      });
  }

  /** Stage 21 — an error from Train / Run once / Test, as a card in the Problems panel. */
  private showRunProblem(info: GraphErrorInfo): void {
    this.runErrorInfo.set(info);
    this.problemsOpen.set(true);
    if (info.node_id || info.edge) this.focusProblem(this.asProblem(info));
  }

  // ------------------------------------------------ data & export (Stage 8)
  setDataset(id: string): void {
    if (!id) return;
    this.dataset.set(id);
    this.trainResult.set(null);
    this.candlePred.set(null);
    this.candlePredError.set(null);
  }

  datasetInfo(id: string) {
    return this.datasets().find((d) => d.id === id) ?? null;
  }

  /** 08.12 — a built-in dataset being copied as your own table */
  copyBusy = signal(false);

  /** 08.12 — the built-in dataset on show copied into your own table: the project's data from now on, edited freely
   * (the built-in dataset stays as it is). Your table, if you have one, is replaced — after asking. Undo (Ctrl+Z)
   * goes back to the built-in dataset; the copy stays as your table. */
  copyAsMine(): void {
    if (this.copyBusy()) return;
    const spec = this.dataSpec() ?? this.toSpec();
    if (this.customTable()?.rows.length && !confirm(this.T().msg.confirmReplaceTable(this.growDataset()))) return;
    this.copyBusy.set(true);
    this.overlayError.set(null);
    this.api.dataCopy(spec).subscribe({
      next: (r) => {
        this.copyBusy.set(false);
        this.customTable.set(r.table);
        this.customMapping.set(structuredClone(r.mapping));
        this.step(() => this.setDataset('custom'));
        this.dataSpec.set(null);
        this.dataPreview.set(null);
        this.customParts.set(null);
        if (this.customReady()) this.previewData();
        const whole = r.copied >= r.total;
        this.showNotice(whole ? 'info' : 'warn', this.T().msg.copiedAsMine(r.name), r.note ? [r.note] : []);
      },
      error: (e) => {
        this.copyBusy.set(false);
        this.overlayError.set(this.errMsg(e));
      },
    });
  }

  /** Show the format and a few real rows of the training set for this graph.
   * For the "custom" dataset this opens the paste/upload editor instead; the
   * preview then runs once rows are applied. */
  openData(): void {
    this.dataModalOpen.set(true);
    this.overlayError.set(null);
    this.dataPreview.set(null);
    this.dataSpec.set(null);
    if (this.dataset() === 'custom') {
      this.overlayBusy.set(false);
      if (this.customReady()) this.previewData();
      return;
    }
    if (this.dataset() === 'text') {
      this.overlayBusy.set(false);
      if (this.textData().trim()) this.previewData();
      return;
    }
    if (this.dataset() === 'candles') {
      // Stage 30: the candles come from your table: open a CSV first
      this.overlayBusy.set(false);
      if (this.customTable()?.rows.length) this.previewData();
      return;
    }
    this.previewData();
  }

  /** Stage 30 — what the run trained last says over the held-out period, window by window, next to what happened. */
  predictCandles(): void {
    const run = this.candleRun();
    if (!run) return;
    this.candlePredBusy.set(true);
    this.candlePredError.set(null);
    this.api.candlePredict(this.toSpec(), run).subscribe({
      next: (r) => {
        this.candlePred.set(r);
        this.candlePredBusy.set(false);
      },
      error: (e) => {
        this.candlePred.set(null);
        this.candlePredError.set(this.errMsg(e));
        this.candlePredBusy.set(false);
      },
    });
  }

  // ------------------------------------------------ your own layers (Stage 31)
  /** Open the formula editor: a new layer of yours, a node's formula, or one of My layers. */
  openFormula(d: Partial<FormulaDraft> & Pick<FormulaDraft, 'mode'>): void {
    this.mineNotice.set(null);
    this.formulaDraft.set({
      name: '', description: '', family: 'activation', parent: null, formula: 'x * sigmoid(b * x)',
      coeffs: [{ name: 'b', value: 1, trainable: true, min: 0.1, max: 5 }], grad: '', weights: [], out: 0, inDim: null, ...d,
    });
  }

  newFormulaLayer(): void {
    this.openFormula({ mode: 'new' });
  }

  /** "Create a layer from ReLU": the activation as a formula — with this node's own setting (LeakyReLU's slope). */
  formulaFromNode(n: EditorNode): void {
    const f = this.layerByType().get(n.type)?.formula;
    if (!f) return;
    const coeffs = f.coeffs.map((c) => ({ ...c }));
    const slope = n.params['negative_slope'];
    if (n.type === 'LeakyReLU' && typeof slope === 'number' && coeffs.length) coeffs[0] = { ...coeffs[0], value: slope };
    this.openFormula({ mode: 'new', parent: n.type, formula: f.formula, coeffs });
  }

  editNodeFormula(n: EditorNode): void {
    const grad = String(n.params['grad'] ?? '');
    const r = readFormula(String(n.params['formula'] ?? ''), n.params['coeffs'], n.params['weights'] ?? [], grad);
    const coeffs = 'issue' in r ? ((Array.isArray(n.params['coeffs']) ? n.params['coeffs'] : []) as FormulaCoeff[]) : r.coeffs;
    const weights = 'issue' in r ? ((Array.isArray(n.params['weights']) ? n.params['weights'] : []) as FormulaWeight[]) : r.weights;
    const out = Number(n.params['out'] ?? 0);
    // Stage 32: the input's features where the node stands — what its weights' "in" is
    const pred = this.edges().find((e) => e.target === n.id)?.source;
    const shape = pred ? this.shapeById().get(pred) : null;
    const inDim = shape?.length ? shape[shape.length - 1] : null;
    this.openFormula({
      mode: 'node', nodeId: n.id, name: String(n.params['name'] ?? ''), formula: String(n.params['formula'] ?? ''), coeffs, grad,
      weights, out: Number.isFinite(out) && out > 0 ? out : 0, inDim,
    });
  }

  editNodeFormulaById(id: string): void {
    const n = this.nodes().find((x) => x.id === id);
    if (n) this.editNodeFormula(n);
  }

  editMyLayer(l: CustomLayer): void {
    if (l.kind === 'block') {
      this.blockDraft.set({ mode: 'edit', key: l.key, name: l.name, description: l.description, layers: structuredClone(l.layers ?? []), replace: false });
      return;
    }
    const c = structuredClone(l);
    this.openFormula({ ...c, mode: 'layer', key: l.key, grad: c.grad ?? '', weights: c.weights ?? [], out: c.out ?? 0 });
  }

  /** Stage 33 — open the growing network's window (its catalogue fetched the first time). */
  openGrowing(): void {
    this.growOpen.set(true);
    if (!this.growCatalog()) this.loadGrowCatalog();
  }

  closeGrowing(): void {
    this.growOpen.set(false);
  }

  private loadGrowCatalog(): void {
    this.growError.set(null);
    this.api.growingCatalog().subscribe({
      next: (c) => this.growCatalog.set(c),
      error: (e) => this.growError.set(this.errMsg(e)),
    });
  }

  /** Stage 33 — the grown network kept with the project (saved with it, like My layers). */
  keepGrowing(g: GrowSaved): void {
    this.projectGrowing.set(structuredClone(g));
  }

  /** Stage 35 — open «Hybrids» (the optimizers' names come from the page's list). */
  openHybrids(): void {
    this.hybridsOpen.set(true);
  }

  closeHybrids(): void {
    this.hybridsOpen.set(false);
  }

  /** Stage 35 — the journal of the last search, kept with the project. */
  keepHybrids(j: HybridJournal): void {
    this.projectHybrids.set(structuredClone(j));
  }

  /** Stage 35 — the best settings a search found, into the project as one undo step: the learning rate, the batch
   * size, the optimizer (a weight decay set by hand stays — the copies trained with it), the weight decay, the share
   * of each Dropout. */
  applyHybrid(p: HybridPatch): void {
    this.step(() => {
      if (p.lr != null) this.lr.set(p.lr);
      if (p.batch_size != null) this.batchSize.set(p.batch_size);
      if (p.optimizer != null || p.weight_decay != null) {
        this.trainExtra.update((t) => {
          const next: Record<string, unknown> = p.optimizer != null ? { ...t, optimizer: p.optimizer } : { ...t };
          if (p.weight_decay == null) return next;
          const info = this.optimizers().find((o) => o.id === optimizerOf(next)) ?? null;
          return withDecay(next, info, p.weight_decay);
        });
      }
      const drops = p.dropout;
      if (Object.keys(drops).length) {
        this.nodes.update((ns) => ns.map((n) => (n.id in drops ? { ...n, params: { ...n.params, p: drops[n.id] } } : n)));
      }
      this.invalidateBuild();
    });
  }

  closeFormula(): void {
    this.formulaDraft.set(null);
  }

  private keepLibrary(layers: CustomLayer[]): void {
    this.myLibrary.set(layers);
    saveLibrary(layers);
  }

  /** Keep a layer among My layers: with the project and in this browser. */
  saveFormulaLayer(d: FormulaDraft): void {
    const all = mergeLayers(this.myLibrary(), this.projectLayers());
    const key = d.mode === 'layer' && d.key ? d.key : newLayerKey(d.name, new Set(all.map((l) => l.key)));
    const layer: CustomLayer = {
      key, name: d.name, description: d.description, family: d.family, parent: d.parent, formula: d.formula,
      coeffs: d.coeffs.map((c) => ({ ...c })),
      ...(d.grad.trim() ? { grad: d.grad.trim() } : {}), // Stage 32: its slope, weights and output size
      ...(d.weights.length ? { weights: d.weights.map((w) => ({ ...w, shape: [...w.shape] })) } : {}),
      ...(d.out ? { out: d.out } : {}),
    };
    this.projectLayers.update((ls) => mergeLayers(ls, [layer]));
    this.keepLibrary(mergeLayers(this.myLibrary(), [layer]));
    this.formulaDraft.set(null);
    this.mineNotice.set(this.T().formula.saved(d.name));
  }

  /** Into the graph: this node's formula (one undo step), or a new layer of yours after the selected one. */
  applyFormula(d: FormulaDraft): void {
    const params = formulaParams(d);
    if (d.mode === 'node' && d.nodeId) {
      const id = d.nodeId;
      this.recordNow();
      const next = (old: Record<string, unknown>) => {
        const p = { ...old, ...params };
        for (const k of ['grad', 'weights', 'out']) if (!(k in params)) delete p[k]; // Stage 32: taken out in the editor
        return p;
      };
      this.nodes.update((ns) => ns.map((n) => (n.id === id ? { ...n, params: next(n.params) } : n)));
      this.invalidateBuild();
      this.trainResult.set(null);
      this.scheduleAnalysis();
      this.recordNow();
    } else {
      this.addFormulaNode(params);
    }
    this.formulaDraft.set(null);
  }

  /** One of My layers into the graph: a formula as a Formula node, a block (Stage 32) as one Repeat node. */
  addMyLayer(l: CustomLayer): void {
    if (l.kind === 'block') this.addFormulaNode(blockParams(l), 'Repeat');
    else this.addFormulaNode(formulaParams(l));
  }

  private addFormulaNode(params: Record<string, unknown>, type = 'Formula'): void {
    const v = this.visibleRect();
    const k = this.nodes().length % 4;
    this.step(() => {
      const id = this.freshId(type);
      const x = v.x + v.w / 2 - NODE_W / 2 + k * GRID;
      const y = v.y + v.h / 3 + k * GRID;
      const at = this.snapOn() ? { x: snap(x), y: snap(y) } : { x: Math.round(x), y: Math.round(y) };
      this.nodes.update((ns) => [...ns, { id, type, ...at, params: structuredClone(params) }]);
      this.selectOnly([id]);
      this.invalidateBuild();
      return id;
    });
  }

  // ------------------------------------------------ Stage 32: a chain saved as a layer of yours; My layers as a file
  /** "Save as a layer…": the chosen chain (as Wrap would make it) into the sheet that names it. */
  saveAsLayer(): void {
    const r = this.wrapCheck();
    if ('reason' in r) {
      this.showNotice('warn', r.reason);
      return;
    }
    const block = r.nodes.find((n) => n.id === r.block)!;
    const layers = structuredClone(block.params['layers'] as { type: string; params: Record<string, unknown> }[]);
    this.blockDraft.set({ mode: 'new', name: '', description: '', layers, replace: true });
  }

  setBlockDraft(change: Partial<{ name: string; description: string; replace: boolean }>): void {
    this.blockDraft.update((d) => (d ? { ...d, ...change } : d));
  }

  closeBlock(): void {
    this.blockDraft.set(null);
  }

  /** the chain of a block, in words: Linear → ReLU → Linear */
  chainText(layers: readonly { type: string; params?: Record<string, unknown> }[] | undefined): string {
    const named = (l: { type: string; params?: Record<string, unknown> }) => {
      const n = l.params?.['name'];
      return (l.type === 'Formula' || l.type === 'Repeat') && typeof n === 'string' && n.trim() ? n.trim() : l.type;
    };
    return (layers ?? []).map(named).join(' → ');
  }

  /** Keep the block among My layers (with the project and in this browser); a new one may take the chain's place in the
   * graph as one block — one undo step. */
  keepBlock(): void {
    const d = this.blockDraft();
    const name = d?.name.trim() ?? '';
    if (!d || !name) return;
    const all = mergeLayers(this.myLibrary(), this.projectLayers());
    const key = d.mode === 'edit' && d.key ? d.key : newLayerKey(name, new Set(all.map((l) => l.key)));
    const layer: CustomLayer = {
      key, name, description: d.description.trim(), family: 'block', parent: null, formula: '', coeffs: [], kind: 'block',
      layers: structuredClone(d.layers),
    };
    this.projectLayers.update((ls) => mergeLayers(ls, [layer]));
    this.keepLibrary(mergeLayers(this.myLibrary(), [layer]));
    if (d.mode === 'new' && d.replace) {
      const r = this.wrapCheck();
      if (!('reason' in r)) {
        this.step(() => {
          this.nodes.set(r.nodes.map((n) => (n.id === r.block ? { ...n, params: { ...n.params, name } } : n)));
          this.edges.set(r.edges);
          this.selectOnly([r.block]);
        });
        this.innerSel.set(null);
        this.invalidateBuild();
      }
    }
    this.blockDraft.set(null);
    this.mineNotice.set(this.T().block.saved(name));
  }

  /** My layers as a file to keep or share (with their version, so a later app can read them). */
  exportLibrary(): void {
    const layers = mergeLayers(this.myLibrary(), this.projectLayers());
    if (!layers.length) {
      this.mineNotice.set(this.T().library.empty);
      return;
    }
    const url = URL.createObjectURL(new Blob([libraryFile(layers)], { type: 'application/json' }));
    const a = document.createElement('a');
    a.href = url;
    a.download = 'my-layers.mlc-layers.json';
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  onLibraryFile(ev: Event): void {
    const input = ev.target as HTMLInputElement;
    const file = input.files?.[0];
    input.value = '';
    if (file) void file.text().then((text) => this.importLibrary(text));
  }

  /** Layers from a file added to yours: its version checked, a layer that cannot be used left out — saying why. */
  importLibrary(text: string): void {
    const L = this.T().library;
    const r = readLibraryFile(text, new Set(this.layers().map((l) => l.type)));
    if ('error' in r) {
      this.mineNotice.set(r.error === 'newer' ? L.newer(r.version ?? 0) : r.error === 'notJson' ? L.notJson : L.notLibrary);
      return;
    }
    const merged = addLayers(this.myLibrary(), r.layers);
    this.keepLibrary(merged.layers);
    const skipped = r.skipped.map((s) => `${s.name} (${L.skipWhy(s.why)})`).join(', ');
    this.mineNotice.set(L.added(merged.added, merged.same) + (skipped ? ' ' + L.skipped(skipped) : ''));
  }

  removeMyLayer(l: CustomLayer): void {
    // the library is kept outside the undo history (Ctrl+Z cannot bring it back): asked first, as a project's delete
    if (!confirm(this.T().formula.confirmRemove(l.name))) return;
    this.keepLibrary(this.myLibrary().filter((x) => x.key !== l.key));
    this.projectLayers.update((ls) => ls.filter((x) => x.key !== l.key));
  }

  /** A formula node's second line: its formula and its coefficients' values. */
  formulaLine(params: Record<string, unknown>): string {
    const cs = Array.isArray(params['coeffs']) ? (params['coeffs'] as FormulaCoeff[]) : [];
    const vals = cs.map((c) => `${c.name}=${typeof c.value === 'number' ? fmtNum(c.value) : '?'}`).join(' ');
    return [String(params['formula'] ?? ''), vals].filter(Boolean).join(' · ');
  }

  /** The coefficients as the inspector lists them. */
  coeffsLine(params: Record<string, unknown>): string {
    const cs = Array.isArray(params['coeffs']) ? (params['coeffs'] as FormulaCoeff[]) : [];
    const F = this.T().formula;
    return cs.map((c) => `${c.name} = ${typeof c.value === 'number' ? fmtNum(c.value) : '?'} (${c.trainable ? F.learnedMark : F.fixedMark})`).join(' · ');
  }

  /** What is wrong with a formula node, in words, under the field it is about: the formula (with its coefficients and
   * weights) or, Stage 32, its slope of its own (empty: nothing). */
  formulaIssueOf(params: Record<string, unknown>, field = 'formula'): string {
    const r = readFormula(String(params['formula'] ?? ''), params['coeffs'], params['weights'] ?? [], String(params['grad'] ?? ''));
    if (!('issue' in r)) return '';
    return (r.issue.field === 'grad') === (field === 'grad') ? issueWords(this.T(), r.issue) : '';
  }

  /** Stage 32 — the weights as the inspector lists them: W: out × in · b: out */
  weightsLine(params: Record<string, unknown>): string {
    const ws = Array.isArray(params['weights']) ? (params['weights'] as FormulaWeight[]) : [];
    return ws.map((w) => `${w.name}: ${(Array.isArray(w.shape) ? w.shape : []).join(' × ')}`).join(' · ');
  }

  /** Stage 30 — from the training results: the Data window with its candle chart, and the period's predictions. */
  showCandlePeriod(): void {
    this.openData();
    this.predictCandles();
  }

  // ------------------------------------------------ Your text (Stage 18)
  setTextData(v: string): void {
    if (v.length > MAX_TEXT_CHARS) {
      this.textError.set(this.T().msg.textTooLong(v.length.toLocaleString(this.loc())));
      return;
    }
    this.textError.set(null);
    this.textData.set(v);
    this.trainResult.set(null);
  }

  applyText(): void {
    if (!this.textData().trim()) {
      this.textError.set(this.T().msg.pasteText);
      return;
    }
    this.previewData();
  }

  onTextFile(ev: Event): void {
    const input = ev.target as HTMLInputElement;
    const file = input.files?.[0];
    input.value = '';
    if (!file) return;
    this.textNotice.set(null);
    if (/\.(pdf|docx)$/i.test(file.name)) {
      // Stage 36.2: the static site has no backend to read them
      if (this.staticSite) this.textError.set(this.T().data.staticDoc);
      else this.readDocument(file); // Stage 29: the backend reads a PDF or DOCX as text
      return;
    }
    const reader = new FileReader();
    reader.onload = () => {
      this.setTextData(String(reader.result ?? ''));
      if (!this.textError()) this.applyText();
    };
    reader.readAsText(file);
  }

  /** Stage 29 — characters or BPE: the preview cuts the text again. */
  setTokenizer(v: 'char' | 'bpe'): void {
    if (v === this.tokenizer()) return;
    this.tokenizer.set(v);
    this.trainResult.set(null);
    if (this.textData().trim()) this.previewData();
  }

  setBpeVocab(n: number): void {
    if (!Number.isFinite(n) || n === this.bpeVocab()) return;
    this.bpeVocab.set(Math.min(16384, Math.max(64, Math.round(n))));
    this.trainResult.set(null);
    if (this.textData().trim() && this.tokenizer() === 'bpe') this.previewData();
  }

  /** A token as the preview shows it: a line break as ↵ before the break itself. */
  showToken(piece: string): string {
    return piece.replace(/\n/g, '↵\n');
  }

  useExampleText(): void {
    this.api.textExample().subscribe({
      next: (r) => {
        this.setTextData(r.text);
        this.applyText();
      },
      error: (e) => this.textError.set(this.errMsg(e)),
    });
  }

  /** Stage 29 — a PDF or DOCX file: sent as base64, read on the server, its text put in Your text. */
  private readDocument(file: File): void {
    const reader = new FileReader();
    this.textReading.set(true);
    this.textError.set(null);
    reader.onload = () => {
      const url = String(reader.result ?? '');
      this.api.textExtract(file.name, url.slice(url.indexOf(',') + 1)).subscribe({
        next: (r) => {
          this.textReading.set(false);
          const n = r.chars;
          const lines = [this.T().data.readDoc(n, n.toLocaleString(this.loc()), r.format.toUpperCase(), r.pages ?? 0)];
          if (r.truncated) lines.push(this.T().data.docCut);
          this.setTextData(r.text);
          if (!this.textError()) {
            this.textNotice.set(lines.join(' '));
            this.applyText();
          }
        },
        error: (e) => {
          this.textReading.set(false);
          this.textError.set(e?.error?.detail ? String(e.error.detail) : this.errMsg(e));
        },
      });
    };
    reader.onerror = () => {
      this.textReading.set(false);
      this.textError.set(this.T().msg.couldNotRead(file.name));
    };
    reader.readAsDataURL(file);
  }

  /** Give every character of the text a token of its own: the Embedding and the LM head
   * get the text's number of different characters. */
  fitVocabulary(): void {
    const v = Math.max(2, this.textVocabWanted() ?? this.textDistinct()); // Stage 29: the BPE's tokens too
    this.nodes.update((ns) =>
      ns.map((n) =>
        n.type === 'LMHead'
          ? { ...n, params: { ...n.params, vocab: v } }
          : n.type === 'Embedding'
            ? { ...n, params: { ...n.params, num_embeddings: v } }
            : n,
      ),
    );
    this.trainResult.set(null);
    this.showNotice('info', this.T().msg.vocabSet(v));
    this.previewData();
  }

  /** Your GPT writes: continue the prompt with the current weights. */
  onGenerate(): void {
    const runId = this.currentRunId();
    if (!runId) return;
    this.genBusy.set(true);
    this.genError.set(null);
    this.genSeed += 1;
    this.api
      .generate(this.toSpec(), runId, this.genPrompt(), this.genLength(), this.genTemperature(), this.genSeed,
        this.genTopK(), this.genTopP())
      .subscribe({
        next: (r) => {
          this.genResult.set(r);
          this.genBusy.set(false);
        },
        error: (err) => {
          this.genError.set(this.errMsg(err));
          this.genBusy.set(false);
        },
      });
  }

  private previewData(): void {
    if (this.staticSite) {
      // Stage 36.2: the rows are made by the server — the static site has none (your table and text work here as they are)
      this.dataPreview.set(null);
      this.customParts.set(null);
      this.overlayError.set(null);
      this.overlayBusy.set(false);
      return;
    }
    this.overlayBusy.set(true);
    this.overlayError.set(null);
    const spec = this.toSpec();
    this.api.dataPreview(spec, 6).subscribe({
      next: (p) => {
        this.dataPreview.set(p);
        this.overlayBusy.set(false);
        // Stage 27: your rows' parts; a built-in dataset opens as a table for this very network
        if (p.dataset === 'custom') this.customParts.set(p.parts ?? null);
        else if (p.dataset === 'candles') {
          // Stage 30: a table row's part is its candle's, as a window's end
          this.customParts.set(p.candles ? candleTableParts(p.candles, this.customTable()?.rows.length ?? 0) : null);
        } else this.dataSpec.set(spec);
      },
      error: (e) => {
        this.dataPreview.set(null);
        this.customParts.set(null);
        this.overlayError.set(this.errMsg(e));
        this.overlayBusy.set(false);
      },
    });
  }

  closeData(): void {
    this.dataModalOpen.set(false);
  }

  /** Generate standalone PyTorch source for this graph and show it. */
  openExport(): void {
    this.exportModalOpen.set(true);
    this.overlayError.set(null);
    this.overlayBusy.set(true);
    this.exportCode.set('');
    this.exportCopied.set(false);
    this.api.exportPytorch(this.toSpec(), true).subscribe({
      next: (r) => {
        this.exportCode.set(r.code);
        this.overlayBusy.set(false);
      },
      error: (e) => {
        this.overlayError.set(this.errMsg(e));
        this.overlayBusy.set(false);
      },
    });
  }

  closeExport(): void {
    this.exportModalOpen.set(false);
  }

  copyCode(): void {
    const code = this.exportCode();
    if (!code) return;
    navigator.clipboard?.writeText(code).then(
      () => {
        this.exportCopied.set(true);
        setTimeout(() => this.exportCopied.set(false), 1500);
      },
      () => this.overlayError.set(this.T().msg.copyFailed),
    );
  }

  // ---------------------------------------------------------- smart adapters
  private fetchSuggestions(spec: GraphSpec): void {
    this.api.suggest(spec).subscribe({
      next: (s) => this.proposals.set(s.proposals ?? []),
      error: () => this.proposals.set([]),
    });
  }

  /** Insert the proposed adapter node on its edge and rebuild (one-click fix). */
  applyProposal(p: AdapterProposal): void {
    const id = this.freshId(p.adapter_type);
    const src = this.nodes().find((n) => n.id === p.source_id);
    const tgt = this.nodes().find((n) => n.id === p.target_id);
    const x = src && tgt ? Math.round((src.x + tgt.x) / 2) : 90;
    const y = src && tgt ? Math.round((src.y + tgt.y) / 2) : 90;
    const node: EditorNode = { id, type: p.adapter_type, x, y, params: { ...p.params } };
    this.nodes.update((ns) => [...ns, node]);
    this.edges.update((es) => [
      ...es.filter((e) => !(e.source === p.source_id && e.target === p.target_id)),
      { source: p.source_id, target: id },
      { source: id, target: p.target_id },
    ]);
    this.proposals.set([]);
    this.runError.set(null);
    this.onBuild();
  }

  private invalidateBuild(): void {
    this.buildResult.set(null);
    this.proposals.set([]);
    this.runErrorInfo.set(null);
    this.onceResult.set(null); // Stage 19: a forward pass of the old graph says nothing about the new one
    this.onceError.set(null);
  }

  /** The structured part of a 422 (where the problem is, what to do), or just the message. */
  private errInfo(e: unknown): GraphErrorInfo {
    const err = e as { error?: { error?: GraphErrorInfo } };
    return err?.error?.error ?? { message: this.errMsg(e), node_id: null, edge: null, hint: null };
  }

  private errMsg(e: unknown): string {
    const err = e as { error?: { detail?: string }; message?: string; status?: number };
    if (err?.error?.detail) return err.error.detail;
    if (err?.status === 0) return this.T().msg.noBackend;
    return err?.message ?? this.T().msg.requestFailed;
  }

  // ------------------------------------------------ architecture library (S7)
  /** Start a new project from a ready architecture: fetch its full graph, lay it
   * out on the canvas, and adopt its recommended training config. The nodes are
   * ordinary, editable layer nodes — the user can re-wire and tune every one. */
  /** Open an architecture from the library. A flagship's real size comes from its mini entry
   * (`from`): the published model, sized on the meta device — inspect only (Stage 17). */
  loadArchitecture(id: string, from?: ArchitectureInfo): void {
    if (this.busy() || !this.confirmDiscard()) return;
    this.busy.set(true);
    this.runError.set(null);
    this.proposals.set([]);
    this.api.architecture(id).subscribe({
      next: (spec) => {
        const info = this.architectures().find((a) => a.id === id);
        const real = !!from && from.real_id === id;
        const t = spec.train ?? {};
        const trainExtra: Record<string, unknown> = {};
        for (const [k, v] of Object.entries(t)) if (!UI_TRAIN_KEYS.includes(k)) trainExtra[k] = v;
        // Stage 17: a template's connection settings come along (e.g. the LM head reads the last token)
        const settings = new Map((spec.edge_settings ?? []).map((s) => [`${s.source}->${s.target}`, s]));
        const name = real ? (from!.real_name ?? id) : (info?.name ?? id);
        this.busy.set(false);
        this.startFresh({
          name,
          description: real ? this.T().msg.realSizeDesc(from!.description, from!.hf_url ?? '') : (info?.description ?? ''),
          createdAt: null,
          nodes: layoutGraph(spec.nodes, spec.edges),
          edges: spec.edges.map(([source, target]) => {
            const s = settings.get(`${source}->${target}`);
            return s ? { source, target, transform: s.transform, params: { ...(s.params ?? {}) } } : { source, target };
          }),
          train: {
            // the template brings its recommended schedule; your data choice stays, unless the
            // template needs its own task (the flagships learn "next token")
            ...this.uiTrain(),
            ...(t.dataset && t.dataset !== 'synthetic' ? { dataset: t.dataset } : {}),
            ...(t.text ? { text: this.textData() || t.text } : {}),
            epochs: t.epochs ?? this.epochs(),
            lr: t.lr ?? this.lr(),
            batch_size: t.batch_size ?? this.batchSize(),
            samples: t.samples ?? this.samples(),
          },
          trainExtra,
          table: this.customTable(),
          view: { pan_x: 48, pan_y: 24, zoom: 0.8 },
        });
        this.showNotice(
          'info',
          real
            ? this.T().msg.realSizeNotice(name, (from!.real_params ?? 0).toLocaleString(this.loc()))
            : this.T().msg.fromTemplate(name),
        );
      },
      error: (e) => {
        this.runError.set(this.errMsg(e));
        this.busy.set(false);
      },
    });
  }

  /** Stage 37 — an example's network from the manual, opened as a new project (asks first, as a template does). */
  openManualExample(ex: ManualExample): void {
    if (this.busy() || !this.confirmDiscard()) return;
    const g = ex.graph;
    const settings = new Map((g.edge_settings ?? []).map((st) => [`${st.source}->${st.target}`, st]));
    const t = (g.train ?? {}) as Record<string, unknown>;
    // a new project's settings with the example's own on top: what the manual describes, whatever was set before
    const train = { ...this.blankSnapshot().train } as Record<string, unknown>;
    const trainExtra: Record<string, unknown> = {};
    for (const [k, v] of Object.entries(t)) (UI_TRAIN_KEYS.includes(k) ? train : trainExtra)[k] = v;
    this.manualNav.close();
    this.runError.set(null);
    this.proposals.set([]);
    this.startFresh({
      name: ex.title,
      description: '',
      createdAt: null,
      nodes: layoutGraph(
        g.nodes.map((n) => ({ id: n.id, type: n.type, params: { ...(n.params ?? {}) } })),
        g.edges,
      ),
      edges: g.edges.map(([source, target]) => {
        const st = settings.get(`${source}->${target}`);
        return st ? { source, target, transform: st.transform, params: { ...(st.params ?? {}) } } : { source, target };
      }),
      train: train as EditorSnapshot['train'],
      trainExtra,
      table: this.customTable(),
      view: { pan_x: 48, pan_y: 24, zoom: 0.8 },
    });
    this.showNotice('info', this.T().manual.openedExample(ex.title));
  }

  // ------------------------------------------------ projects (Stage 13)
  openProjects(): void {
    this.localProjects.set(this.store.list());
    this.projectsOpen.set(true);
    if (this.serverEnabled()) this.refreshServerProjects();
  }

  closeProjects(): void {
    this.projectsOpen.set(false);
  }

  /** New, empty project (asks first if there are unsaved changes). */
  newProject(): void {
    if (this.busy() || !this.confirmDiscard()) return;
    this.startFresh(this.blankSnapshot());
    this.projectsOpen.set(false);
    this.showNotice('info', this.T().msg.newProject);
  }

  /** Ctrl+S / Save: save where the project lives — the server for a server
   * project, otherwise this browser's project library. */
  saveProject(): void {
    if (this.origin() === 'server' && this.serverSlug() && this.serverEnabled()) this.saveToServer();
    else this.saveLocal(false);
  }

  /** Save into this browser's project library — in place, or as a new copy. */
  saveLocal(asCopy: boolean): void {
    if (!this.store.available) {
      this.showNotice('error', this.T().msg.noStorage);
      return;
    }
    const prevName = this.projectName();
    const prevCreated = this.projectCreated();
    if (asCopy) {
      this.projectName.set(this.T().msg.copyName(prevName).slice(0, 120));
      this.projectCreated.set(null);
    }
    try {
      const res = this.store.save(asCopy ? null : this.localId(), toProjectFile(this.snapshot()));
      this.localId.set(res.id);
      this.serverSlug.set(null);
      this.origin.set('browser');
      this.projectCreated.set(res.project.created_at ?? null);
      this.markSaved();
      this.localProjects.set(this.store.list());
      this.showNotice('info', asCopy ? this.T().msg.savedCopy(res.project.name) : this.T().msg.savedHere(res.project.name));
    } catch {
      this.projectName.set(prevName);
      this.projectCreated.set(prevCreated);
      this.showNotice('error', this.T().msg.storageFull);
    }
  }

  openLocal(id: string): void {
    if (this.busy() || !this.confirmDiscard()) return;
    const raw = this.store.load(id);
    if (raw == null) {
      this.showNotice('error', this.T().msg.gone);
      this.localProjects.set(this.store.list());
      return;
    }
    const current = readCurrentFormat(raw);
    if (current) {
      this.adoptLoaded({ ok: true, project: current, migrated_from: null, warnings: [] }, 'browser', { localId: id });
      return;
    }
    this.api.normalizeProject(raw).subscribe({
      next: (res) => this.adoptLoaded(res, 'browser', { localId: id }),
      error: (e) => this.showNotice('error', this.T().msg.couldNotOpenIt(this.errMsg(e))),
    });
  }

  deleteLocal(p: LocalProjectMeta): void {
    if (!confirm(this.T().msg.confirmDeleteLocal(p.name))) return;
    try {
      this.store.remove(p.id);
    } catch {
      this.showNotice('error', this.T().msg.storageUpdate);
    }
    if (this.localId() === p.id) this.detachFromStore();
    this.localProjects.set(this.store.list());
  }

  /** Download the project as a `.mlc.json` file (opens on any ML Constructor). */
  downloadProject(): void {
    const project = toProjectFile(this.snapshot());
    const now = new Date().toISOString();
    project.created_at = project.created_at ?? now;
    project.updated_at = now;
    const blob = new Blob([JSON.stringify(project, null, 1)], { type: 'application/json' });
    if (blob.size > MAX_PROJECT_BYTES) {
      this.showNotice('error', this.T().msg.tooBigToReopen);
      return;
    }
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = projectFileName(project.name);
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
    if (this.origin() === 'new' || this.origin() === 'file') {
      this.origin.set('file');
      this.markSaved(fingerprint(project));
    }
    this.showNotice('info', this.T().msg.downloaded(a.download));
  }

  onProjectFile(ev: Event): void {
    const input = ev.target as HTMLInputElement;
    const file = input.files?.[0];
    input.value = '';
    if (file) this.openProjectFile(file);
  }

  /** Open a `.mlc.json` file — any format version, or a bare graph spec. The
   * backend migrates and checks it; warnings are shown, nothing is lost silently. */
  openProjectFile(file: File): void {
    if (this.busy()) return;
    if (file.size > MAX_PROJECT_BYTES) {
      this.showNotice('error', this.T().msg.fileTooLarge(file.name));
      return;
    }
    if (!this.confirmDiscard()) return;
    const reader = new FileReader();
    reader.onload = () => {
      let raw: unknown;
      try {
        raw = JSON.parse(String(reader.result ?? ''));
      } catch {
        this.showNotice('error', this.T().msg.notJson(file.name));
        return;
      }
      this.api.normalizeProject(raw).subscribe({
        next: (res) => this.adoptLoaded(res, 'file', {}),
        error: (e) => {
          // An older backend without /projects/normalize still opens current-format files.
          const current = e?.status === 404 || e?.status === 405 ? readCurrentFormat(raw) : null;
          if (current) this.adoptLoaded({ ok: true, project: current, migrated_from: null, warnings: [] }, 'file', {});
          else this.showNotice('error', this.T().msg.couldNotOpen(file.name, this.errMsg(e)));
        },
      });
    };
    reader.onerror = () => this.showNotice('error', this.T().msg.couldNotRead(file.name));
    reader.readAsText(file);
  }

  // Drop a project file anywhere on the canvas to open it.
  onDragOver(ev: DragEvent): void {
    const types = Array.from(ev.dataTransfer?.types ?? []);
    if (types.includes(LAYER_MIME)) {
      ev.preventDefault(); // Stage 23: a layer from the palette
      ev.dataTransfer!.dropEffect = 'copy';
      return;
    }
    if (!types.includes('Files')) return;
    ev.preventDefault();
    ev.dataTransfer!.dropEffect = 'copy';
    this.dropHover.set(true);
  }

  onDragLeave(ev: DragEvent): void {
    const to = ev.relatedTarget as Node | null;
    if (!to || !(ev.currentTarget as HTMLElement).contains(to)) this.dropHover.set(false);
  }

  onDrop(ev: DragEvent): void {
    ev.preventDefault();
    this.dropHover.set(false);
    const type = ev.dataTransfer?.getData(LAYER_MIME);
    if (type) {
      const layer = this.layerByType().get(type);
      if (layer) {
        const p = this.toCanvas(ev.clientX, ev.clientY);
        this.addNodeAt(layer, p.x - NODE_W / 2, p.y - NODE_H / 2); // the layer lands under the pointer
      }
      return;
    }
    const file = ev.dataTransfer?.files?.[0];
    if (file) this.openProjectFile(file);
  }

  refreshServerProjects(): void {
    this.api.listProjects().subscribe({
      next: (list) => {
        this.serverProjects.set(list);
        this.serverError.set(null);
      },
      error: (e) => this.serverError.set(this.errMsg(e)),
    });
  }

  /** Save on the server: in place for a server project, else as a new one. */
  saveToServer(): void {
    if (!this.serverEnabled() || this.serverBusy()) return;
    const project = toProjectFile(this.snapshot());
    const slug = this.origin() === 'server' ? this.serverSlug() : null;
    this.serverBusy.set(true);
    (slug ? this.api.saveProject(slug, project) : this.api.createProject(project)).subscribe({
      next: (r) => {
        this.serverBusy.set(false);
        this.serverSlug.set(r.slug);
        this.localId.set(null);
        this.origin.set('server');
        this.markSaved(fingerprint(project)); // what was sent, even if you kept editing meanwhile
        this.refreshServerProjects();
        this.showNotice('info', this.T().msg.savedOnServer(project.name));
      },
      error: (e) => {
        this.serverBusy.set(false);
        this.showNotice('error', this.T().msg.couldNotSaveServer(this.errMsg(e)));
      },
    });
  }

  openServer(slug: string): void {
    if (this.busy() || !this.confirmDiscard()) return;
    this.api.getProject(slug).subscribe({
      next: (res) => this.adoptLoaded(res, 'server', { serverSlug: slug }),
      error: (e) => this.showNotice('error', this.T().msg.couldNotOpen(slug, this.errMsg(e))),
    });
  }

  deleteServer(p: ProjectSummary): void {
    if (!confirm(this.T().msg.confirmDeleteServer(p.name))) return;
    this.api.deleteProject(p.slug).subscribe({
      next: () => {
        if (this.origin() === 'server' && this.serverSlug() === p.slug) this.detachFromStore();
        this.refreshServerProjects();
      },
      error: (e) => this.showNotice('error', this.T().msg.couldNotDelete(p.name, this.errMsg(e))),
    });
  }

  /** Stage 23: every shortcut comes from one table (core/shortcuts.ts) — the cheat sheet lists it. */
  @HostListener('document:keydown', ['$event'])
  onKeyDown(ev: KeyboardEvent): void {
    const sc = matchShortcut(ev);
    if (!sc) return;
    if (this.onManual() && sc.action !== 'save') return; // the canvas is hidden: its keys would act unseen
    if (this.isTyping(ev.target) && !worksWhileTyping(sc.action)) return;
    if (sc.action === 'save') {
      ev.preventDefault();
      this.saveProject();
      return;
    }
    if (sc.action === 'escape') {
      this.onEscape();
      return;
    }
    if (this.anySheetOpen()) return;
    const chosen = this.selection().size > 0;
    switch (sc.action) {
      case 'undo':
        ev.preventDefault();
        this.undo();
        break;
      case 'redo':
        ev.preventDefault();
        this.redo();
        break;
      case 'copy': // no preventDefault: the browser's copy event that follows fills the system clipboard
        if (chosen) this.copy();
        break;
      case 'cut':
        if (chosen) this.cut();
        break;
      case 'paste':
        // no preventDefault: the browser's paste event that follows brings the system clipboard (the
        // latest copy, from another tab too); a page that sends none pastes what was copied here
        this.pasteHandled = false;
        setTimeout(() => {
          if (!this.pasteHandled) this.paste();
        });
        break;
      case 'duplicate':
        ev.preventDefault();
        this.duplicate();
        break;
      case 'selectAll':
        ev.preventDefault();
        this.selectAll();
        break;
      case 'delete':
        if (chosen || this.selectedEdge()) {
          ev.preventDefault();
          this.deleteSelected();
        }
        break;
      case 'wrap':
        ev.preventDefault();
        if (chosen) this.wrapSelection();
        break;
      case 'disable':
        ev.preventDefault();
        this.toggleDisable();
        break;
      case 'fit':
        ev.preventDefault();
        this.fitToScreen();
        break;
      case 'layout':
        ev.preventDefault();
        this.autoArrange();
        break;
      case 'search':
        ev.preventDefault();
        this.openSearch();
        break;
      case 'cheatsheet':
        ev.preventDefault();
        this.cheatOpen.set(true);
        break;
      case 'zoomIn':
        ev.preventDefault();
        this.zoomBy(1.15);
        break;
      case 'zoomOut':
        ev.preventDefault();
        this.zoomBy(1 / 1.15);
        break;
      case 'nudgeLeft':
      case 'nudgeRight':
      case 'nudgeUp':
      case 'nudgeDown':
        if (!chosen) break;
        ev.preventDefault();
        this.nudge(
          sc.action === 'nudgeLeft' ? -1 : sc.action === 'nudgeRight' ? 1 : 0,
          sc.action === 'nudgeUp' ? -1 : sc.action === 'nudgeDown' ? 1 : 0,
          ev.shiftKey,
        );
        break;
    }
  }

  // Never lose the last few hundred milliseconds of work: write a pending draft
  // right away when the tab is hidden or closed.
  @HostListener('window:beforeunload')
  @HostListener('document:visibilitychange')
  flushPendingAutosave(): void {
    if (this.autosaveTimer) this.flushAutosave();
  }

  /** Load a snapshot into every piece of editor state. */
  private applySnapshot(s: EditorSnapshot): void {
    const num = (v: unknown, fallback: number) => (typeof v === 'number' && Number.isFinite(v) ? v : fallback);
    const t = s.train;
    this.projectName.set(s.name);
    this.projectDesc.set(s.description);
    this.projectCreated.set(s.createdAt);
    this.nodes.set(s.nodes);
    this.edges.set(s.edges);
    this.dataset.set(typeof t.dataset === 'string' && t.dataset ? t.dataset : (this.datasets()[0]?.id ?? 'synthetic'));
    // a project written by hand may hold what the backend refuses (500 epochs, a batch of 0): kept in range
    this.epochs.set(keepIn(LIMITS.epochs, num(t.epochs, DEFAULT_TRAIN.epochs)) ?? DEFAULT_TRAIN.epochs);
    this.lr.set(keepIn(LIMITS.lr, num(t.lr, DEFAULT_TRAIN.lr)) ?? DEFAULT_TRAIN.lr);
    this.batchSize.set(keepIn(LIMITS.batch, num(t.batch_size, DEFAULT_TRAIN.batch_size)) ?? DEFAULT_TRAIN.batch_size);
    this.samples.set(keepIn(LIMITS.samples, num(t.samples, DEFAULT_TRAIN.samples)) ?? DEFAULT_TRAIN.samples);
    this.customTable.set(s.table); // Stage 27: your data is the project's table
    this.customMapping.set(t.mapping && typeof t.mapping === 'object' ? structuredClone(t.mapping) : null); // Stage 28
    this.candleSettings.set(readCandleSettings(t.candles)); // Stage 30
    this.projectLayers.set(s.layers ? s.layers.map((l) => structuredClone(l)) : []); // Stage 31: and into this browser's
    if (s.layers?.length) this.keepLibrary(mergeLayers(this.myLibrary(), s.layers));
    this.projectGrowing.set(s.growing ? structuredClone(s.growing) : null); // Stage 33
    this.projectGrowSettings.set(s.settings?.grow ? structuredClone(s.settings.grow) : null); // 08.12
    this.projectHybrids.set(s.hybrids ? structuredClone(s.hybrids) : null); // Stage 35
    this.projectHybridSettings.set(s.settings?.hybrids ? structuredClone(s.settings.hybrids) : null);
    this.hybridsOpen.set(false);
    this.applyGen(s.settings?.gen ?? DEFAULT_GEN); // 08.12: how text generation was set up
    this.genBefore.set(null);
    this.growOpen.set(false);
    this.formulaDraft.set(null);
    this.candlePred.set(null);
    this.candlePredError.set(null);
    this.customParts.set(null);
    this.textData.set(typeof t.text === 'string' ? t.text : '');
    this.tokenizer.set(t.tokenizer === 'bpe' ? 'bpe' : 'char'); // Stage 29
    this.bpeVocab.set(typeof t.bpe_vocab === 'number' && t.bpe_vocab >= 64 && t.bpe_vocab <= 16384 ? t.bpe_vocab : 512);
    this.textNotice.set(null);
    this.textError.set(null);
    this.genResult.set(null);
    this.genError.set(null);
    const vf = num(t.val_fraction, DEFAULT_VAL_FRACTION);
    this.valFraction.set(vf >= 0 && vf <= 0.5 ? vf : DEFAULT_VAL_FRACTION);
    const tf = num(t.test_fraction, DEFAULT_TEST_FRACTION);
    this.testFraction.set(tf >= 0 && tf <= 0.5 ? tf : DEFAULT_TEST_FRACTION);
    this.loadedWeights.set(null);
    this.testResult.set(null);
    this.testError.set(null);
    this.saveCheckpoint.set(t.checkpoint === true);
    this.resumeCheckpoint.set(t.resume === true);
    this.device.set(t.device === 'cuda' || t.device === 'auto' ? t.device : 'cpu');
    this.trainExtra.set({ ...s.trainExtra });
    this.pan.set({ x: s.view.pan_x, y: s.view.pan_y });
    this.zoom.set(s.view.zoom);
    this.selectedId.set(null);
    this.selectedEdge.set(null);
    this.innerSel.set(null);
    this.connectFrom.set(null);
    this.buildResult.set(null);
    this.trainResult.set(null);
    this.runError.set(null);
    this.runErrorInfo.set(null);
    this.analysis.set(null);
    this.analysisError.set(null);
    this.proposals.set([]);
    this.liveLoss.set([]);
    this.liveAcc.set([]);
    this.liveValAcc.set([]);
    this.seq = s.nodes.length;
    // Stage 23: a project opened (or a template) starts a history of its own
    this.selection.set(new Set());
    this.menu.set(null);
    this.history.reset(this.historyState());
    this.syncHistory();
  }

  private startFresh(s: EditorSnapshot): void {
    this.applySnapshot(s);
    this.origin.set('new');
    this.localId.set(null);
    this.serverSlug.set(null);
    this.markSaved();
  }

  private adoptLoaded(
    res: ProjectLoadResult,
    origin: ProjectOrigin,
    ids: { localId?: string | null; serverSlug?: string | null },
  ): void {
    this.applySnapshot(fromProjectFile(res.project));
    this.origin.set(origin);
    this.localId.set(ids.localId ?? null);
    this.serverSlug.set(ids.serverSlug ?? null);
    this.markSaved();
    this.projectsOpen.set(false);
    const details = (res.warnings ?? []).filter((w) => w.code !== 'migrated').map((w) => w.message);
    const ds = this.datasets();
    if (ds.length && !ds.some((d) => d.id === this.dataset())) {
      details.push(this.T().msg.datasetMissing(this.dataset()));
    }
    const upgraded = res.migrated_from != null ? this.T().msg.upgraded(res.migrated_from) : '';
    this.showNotice(details.length ? 'warn' : 'info', this.T().msg.opened(res.project.name, upgraded), details);
  }

  /** The stored copy is gone (deleted): keep the work on the canvas as an unsaved draft. */
  private detachFromStore(): void {
    this.origin.set('new');
    this.localId.set(null);
    this.serverSlug.set(null);
    this.savedFp.set(null);
    this.flushAutosave();
  }

  /** Remember the current state (or the given fingerprint) as saved. */
  private markSaved(fp: string = this.currentFp()): void {
    this.savedFp.set(fp);
    this.flushAutosave();
  }

  private currentFp(): string {
    return fingerprint(toProjectFile(this.snapshot()));
  }

  private isDirtyNow(): boolean {
    return this.currentFp() !== this.savedFp();
  }

  /** Ask before replacing work that is not saved anywhere but the autosaved draft. */
  private confirmDiscard(): boolean {
    if (!this.nodes().length || !this.isDirtyNow()) return true;
    return confirm(this.T().msg.confirmReplace(this.projectName()));
  }

  private scheduleAutosave(): void {
    if (this.autosaveTimer) clearTimeout(this.autosaveTimer);
    this.autosaveTimer = setTimeout(() => this.flushAutosave(), AUTOSAVE_DELAY_MS);
  }

  private flushAutosave(): void {
    if (this.autosaveTimer) {
      clearTimeout(this.autosaveTimer);
      this.autosaveTimer = null;
    }
    const project = toProjectFile(this.snapshot());
    this.dirty.set(fingerprint(project) !== this.savedFp());
    if (!this.autosaveArmed) return;
    if (!this.store.available) {
      this.autosaveError.set(this.T().msg.autosaveBlocked);
      return;
    }
    try {
      this.store.writeAutosave({
        project,
        origin: this.origin(),
        localId: this.localId(),
        serverSlug: this.serverSlug(),
        savedFp: this.savedFp(),
        at: new Date().toISOString(),
      });
      this.autosaveError.set(null);
      this.lastAutosave.set(new Date());
    } catch {
      this.autosaveError.set(this.T().msg.autosaveTooBig);
    }
  }

  /** Bring back the autosaved draft. `pending`: it is an older format the backend
   * migrates first — autosave stays off until then, so the old draft is never
   * overwritten by the example. */
  private restoreAutosave(): 'restored' | 'pending' | 'none' {
    const rec = this.store.readAutosave();
    if (!rec) return 'none';
    const origin = ORIGINS.includes(rec.origin) ? rec.origin : 'new';
    const ids = { localId: rec.localId ?? null, serverSlug: rec.serverSlug ?? null };
    const current = readCurrentFormat(rec.project);
    if (current) {
      this.applySnapshot(fromProjectFile(current));
      this.origin.set(origin);
      this.localId.set(ids.localId);
      this.serverSlug.set(ids.serverSlug);
      this.savedFp.set(rec.savedFp ?? null);
      this.dirty.set(this.isDirtyNow());
      this.lastAutosave.set(rec.at ? new Date(rec.at) : null);
      return 'restored';
    }
    this.api.normalizeProject(rec.project).subscribe({
      next: (res) => {
        this.autosaveArmed = true;
        this.adoptLoaded(res, origin, ids);
      },
      error: () => {
        this.autosaveArmed = true;
        this.showNotice('warn', this.T().msg.oldDraft);
      },
    });
    return 'pending';
  }

  private showNotice(kind: Notice['kind'], text: string, details: string[] = [], sticky = false): void {
    const n: Notice = { kind, text, details };
    this.notice.set(n);
    if (this.noticeTimer) clearTimeout(this.noticeTimer);
    if (kind === 'info' && !sticky) {
      this.noticeTimer = setTimeout(() => {
        if (this.notice() === n) this.notice.set(null);
      }, 3500);
    }
  }

  // -------------------------------------------------------------- example
  private blankSnapshot(): EditorSnapshot {
    return {
      name: this.T().msg.untitled,
      description: '',
      createdAt: null,
      nodes: [],
      edges: [],
      train: { dataset: this.datasets()[0]?.id ?? this.dataset(), epochs: 3, lr: 0.01, batch_size: 64, samples: 512 },
      trainExtra: {},
      table: null,
      view: { ...DEFAULT_VIEW },
    };
  }

  private exampleSnapshot(): EditorSnapshot {
    const mk = (id: string, type: string, x: number, y: number, params: Record<string, unknown> = {}): EditorNode => ({
      id,
      type,
      x,
      y,
      params,
    });
    return {
      ...this.blankSnapshot(),
      nodes: [
        mk('input_1', 'Input', 70, 24, { shape: [1, 28, 28] }),
        mk('flatten_2', 'Flatten', 70, 136, {}),
        mk('linear_3', 'Linear', 70, 248, { out_features: 64, bias: true }),
        mk('relu_4', 'ReLU', 70, 360, {}),
        mk('linear_5', 'Linear', 70, 472, { out_features: 10, bias: true }),
        mk('output_6', 'Output', 70, 584, {}),
      ],
      edges: [
        { source: 'input_1', target: 'flatten_2' },
        { source: 'flatten_2', target: 'linear_3' },
        { source: 'linear_3', target: 'relu_4' },
        { source: 'relu_4', target: 'linear_5' },
        { source: 'linear_5', target: 'output_6' },
      ],
    };
  }
}

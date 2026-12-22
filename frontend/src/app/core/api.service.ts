import { HttpClient } from '@angular/common/http';
import { currentLang } from './i18n/lang';
import { Injectable, inject } from '@angular/core';
import { Observable } from 'rxjs';

import type { GrowCatalog, GrowEvent, GrowRequestBody } from './growing';
import { STATIC_SITE } from './offline/mode';
import { noServerError } from './offline/no-server';
import { OFFLINE_BASE } from './offline/offline.interceptor';
import type { EvolveEvent, EvolveRequestBody, FinalEvent, FinalRequestBody, HybridPlan } from './hybrids';

import {
  ArchitectureInfo,
  BuildResult,
  CandlePredictions,
  Diagnosis,
  GraphErrorInfo,
  ConnectionOptions,
  DataCopyResult,
  DataPreview,
  DatasetInfo,
  ExportResult,
  DrawResult,
  GenerateResult,
  TextExtractResult,
  GraphSpec,
  HealthInfo,
  RunResult,
  LayerInfo,
  OptimizerInfo,
  ProjectFile,
  ProjectLoadResult,
  ProjectSaveResult,
  ProjectSummary,
  SuggestResult,
  TableRequest,
  TableView,
  PredictRequest,
  InspectRequest,
  InspectResult,
  ActivationsRequest,
  ActivationsResult,
  PredictResult,
  TestResult,
  TrainEvent,
  TrainResult,
  WeightsInfo,
} from './graph.models';

/**
 * Base URL of the PyTorch backend. It is served on port 8050 on the same host
 * that serves this app, so LAN access works too (backend must bind 0.0.0.0).
 * For a custom host, override `API_BASE`. Stage 36.2 — the static site has no backend:
 * its requests are answered in the browser (core/offline/offline.interceptor.ts).
 */
const API_BASE = STATIC_SITE ? OFFLINE_BASE : `http://${location.hostname || 'localhost'}:8050`;

@Injectable({ providedIn: 'root' })
export class ApiService {
  private http = inject(HttpClient);
  readonly base = API_BASE;

  health(): Observable<HealthInfo> {
    return this.http.get<HealthInfo>(`${API_BASE}/health`);
  }

  layers(): Observable<LayerInfo[]> {
    return this.http.get<LayerInfo[]>(`${API_BASE}/layers`);
  }

  /** Stage 31 (addition) — every optimizer the training can use, with what each is good at. */
  /** Stage 33 — the growing networks: every growth rule and limit with what it does, the shapes, the presets. */
  growingCatalog(): Observable<GrowCatalog> {
    return this.http.get<GrowCatalog>(`${API_BASE}/growing`);
  }

  /** Stage 33 — a grown network as standalone Python (NumPy only). */
  growExport(req: GrowRequestBody): Observable<ExportResult> {
    return this.http.post<ExportResult>(`${API_BASE}/grow/export`, req);
  }

  /** Stage 33 — grow a network live: POST the settings and stream NDJSON events (`start`, a `snap` per snapshot,
   * `done`), invoking `onEvent` for each. Aborting `signal` stops the growth (the backend stops at its next snapshot).
   * Rejects with `{status, detail, error}` when the settings or the data are refused. */
  async growStream(req: GrowRequestBody, onEvent: (e: GrowEvent) => void, signal?: AbortSignal): Promise<void> {
    return this.ndjson('/grow/stream', req, onEvent, signal);
  }

  /** Stage 35 — Hybrids: what a search would change and how many copies it trains, before it starts. */
  evolvePlan(req: EvolveRequestBody): Observable<HybridPlan> {
    return this.http.post<HybridPlan>(`${API_BASE}/evolve/plan`, req);
  }

  /** Stage 35 — the search live: NDJSON events (`start`, `estimate`, `training`, `tick`, `copy`, `generation`,
   * `done`). Aborting `signal` stops it in the middle of the copy in training. Rejects with `{status, detail, error}`
   * when the project or the settings are refused. */
  async evolveStream(req: EvolveRequestBody, onEvent: (e: EvolveEvent) => void, signal?: AbortSignal): Promise<void> {
    return this.ndjson('/evolve/stream', req, onEvent, signal);
  }

  /** Stage 35 — the final check on the test rows, live: NDJSON events (`start`, `training`, `tick`, `result`,
   * `done`). Aborting `signal` stops it in the middle of the network in training. Rejects with `{status, detail,
   * error}` when the project, the settings or the split are refused. */
  async evolveFinal(req: FinalRequestBody, onEvent: (e: FinalEvent) => void, signal?: AbortSignal): Promise<void> {
    return this.ndjson('/evolve/final', req, onEvent, signal);
  }

  /** POST a body and hand each line of the NDJSON answer to `onEvent` as it comes. */
  private async ndjson<E>(path: string, body: unknown, onEvent: (e: E) => void, signal?: AbortSignal): Promise<void> {
    if (STATIC_SITE) throw noServerError(currentLang()); // Stage 36.2: no server on the static site
    const resp = await fetch(`${API_BASE}${path}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', 'Accept-Language': currentLang() },
      body: JSON.stringify(body),
      signal,
    });
    if (!resp.ok || !resp.body) {
      let detail = '';
      let error: GraphErrorInfo | undefined;
      try {
        const answer = await resp.json();
        detail = typeof answer?.detail === 'string' ? answer.detail : JSON.stringify(answer?.detail ?? '');
        error = answer?.error ?? undefined;
      } catch {
        /* no JSON body */
      }
      throw { status: resp.status, detail, error };
    }
    const reader = resp.body.getReader();
    const decoder = new TextDecoder();
    let buf = '';
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      let nl: number;
      while ((nl = buf.indexOf('\n')) >= 0) {
        const line = buf.slice(0, nl).trim();
        buf = buf.slice(nl + 1);
        if (line) onEvent(JSON.parse(line) as E);
      }
    }
  }

  optimizers(): Observable<OptimizerInfo[]> {
    return this.http.get<OptimizerInfo[]>(`${API_BASE}/optimizers`);
  }

  build(spec: GraphSpec): Observable<BuildResult> {
    return this.http.post<BuildResult>(`${API_BASE}/build`, spec);
  }

  /** Stage 21 — the live check: every problem and warning, explained, with one-click fixes. */
  diagnose(spec: GraphSpec): Observable<Diagnosis> {
    return this.http.post<Diagnosis>(`${API_BASE}/diagnose`, spec);
  }

  train(spec: GraphSpec): Observable<TrainResult> {
    return this.http.post<TrainResult>(`${API_BASE}/train`, spec);
  }

  suggest(spec: GraphSpec): Observable<SuggestResult> {
    return this.http.post<SuggestResult>(`${API_BASE}/suggest`, spec);
  }

  /** Architecture library (Stage 7): the menu of ready public architectures. */
  architectures(): Observable<ArchitectureInfo[]> {
    return this.http.get<ArchitectureInfo[]>(`${API_BASE}/architectures`);
  }

  /** The full, editable graph for one ready architecture. */
  architecture(id: string): Observable<GraphSpec> {
    return this.http.get<GraphSpec>(`${API_BASE}/architectures/${id}`);
  }

  /** Datasets the trainer can run on (Stage 8). */
  datasets(): Observable<DatasetInfo[]> {
    return this.http.get<DatasetInfo[]>(`${API_BASE}/datasets`);
  }

  /** A few real rows of the training set for a graph, plus its format (Stage 8). */
  dataPreview(spec: GraphSpec, rows = 6): Observable<DataPreview> {
    return this.http.post<DataPreview>(`${API_BASE}/data/preview?rows=${rows}`, spec);
  }

  /** Stage 27 — a dataset as a table: its columns and their statistics, a page of its rows. */
  dataTable(req: TableRequest): Observable<TableView> {
    return this.http.post<TableView>(`${API_BASE}/data/table`, req);
  }

  /** 08.12 — a built-in dataset copied as your own table (the built-in one stays as it is). */
  dataCopy(spec: GraphSpec, rows: number | null = null): Observable<DataCopyResult> {
    return this.http.post<DataCopyResult>(`${API_BASE}/data/copy`, { spec, rows });
  }

  /** Standalone PyTorch source for a graph (Stage 8). */
  exportPytorch(spec: GraphSpec, includeTraining = true): Observable<ExportResult> {
    return this.http.post<ExportResult>(
      `${API_BASE}/export/pytorch?include_training=${includeTraining}`,
      spec,
    );
  }

  /** The connection inspector (Stage 14): the shape arriving on one edge, what
   * "auto" picks, and every transform that applies (with presets and reasons). */
  connectionOptions(spec: GraphSpec, source: string, target: string): Observable<ConnectionOptions> {
    return this.http.post<ConnectionOptions>(`${API_BASE}/connections/options`, { spec, source, target });
  }

  // ---- final test & trained weights (Stage 16) ----
  /** The final test: a run's weights on the graph's test rows. */
  test(spec: GraphSpec, runId: string): Observable<TestResult> {
    return this.http.post<TestResult>(`${API_BASE}/test`, { spec, run_id: runId });
  }

  /** Stage 25: what a trained run makes of one input — every class's probability. */
  predict(req: PredictRequest): Observable<PredictResult> {
    return this.http.post<PredictResult>(`${API_BASE}/predict`, req);
  }

  /** Stage 26: the confusion matrix, each class's numbers and the surest mistakes on the held-out rows. */
  inspect(req: InspectRequest): Observable<InspectResult> {
    return this.http.post<InspectResult>(`${API_BASE}/inspect`, req);
  }

  /** Stage 26: what every convolution sees in one example, and the first convolution's filters. */
  activations(req: ActivationsRequest): Observable<ActivationsResult> {
    return this.http.post<ActivationsResult>(`${API_BASE}/activations`, req);
  }

  /** Load a weights file (.pt, base64) into the graph; the server keeps it as a run. */
  uploadWeights(spec: GraphSpec, data: string, name?: string): Observable<WeightsInfo> {
    return this.http.post<WeightsInfo>(`${API_BASE}/weights/upload`, { spec, data, name });
  }

  /** Stage 18 — continue a prompt with weights trained on your text (Stage 29: drawing among the top k tokens,
   * and the most likely that make up top_p of the chances). */
  /** Stage 30 — a run's predictions over the held-out period of your candles, next to what happened. */
  candlePredict(spec: GraphSpec, runId: string): Observable<CandlePredictions> {
    return this.http.post<CandlePredictions>(`${API_BASE}/candles/predict`, { spec, run_id: runId });
  }

  generate(spec: GraphSpec, runId: string, prompt: string, length: number, temperature: number, seed: number,
           topK = 0, topP = 1) {
    return this.http.post<GenerateResult>(`${API_BASE}/generate`, {
      spec,
      run_id: runId,
      prompt,
      length,
      temperature,
      seed,
      top_k: topK,
      top_p: topP,
    });
  }

  /** Stage 29 — a PDF or DOCX file (base64) read as text for Your text. */
  textExtract(name: string, data: string): Observable<TextExtractResult> {
    return this.http.post<TextExtractResult>(`${API_BASE}/text/extract`, { name, data });
  }

  /** Stage 20 — draw pictures with a run's weights (a diffusion model or a VAE). */
  draw(spec: GraphSpec, runId: string, count: number, label: number | null, steps: number, guidance: number,
       seed: number): Observable<DrawResult> {
    return this.http.post<DrawResult>(`${API_BASE}/generate/images`, {
      spec,
      run_id: runId,
      count,
      label,
      steps,
      guidance,
      seed,
    });
  }

  /** Stage 19 — one forward pass on random inputs: does the network run, what comes out. */
  run(spec: GraphSpec): Observable<RunResult> {
    return this.http.post<RunResult>(`${API_BASE}/run`, spec);
  }

  /** Stage 18 — the example text for Your text. */
  textExample(): Observable<{ text: string }> {
    return this.http.get<{ text: string }>(`${API_BASE}/text/example`);
  }

  /** Where a run's weights download from (a .pt file). */
  weightsUrl(runId: string, name: string): string {
    return `${API_BASE}/runs/${encodeURIComponent(runId)}/weights?name=${encodeURIComponent(name)}`;
  }

  // ---- projects (Stage 13) ----
  /** Open a project file of any supported version (or a bare graph spec): the
   * backend migrates it to the current format and reports warnings. */
  normalizeProject(raw: unknown): Observable<ProjectLoadResult> {
    return this.http.post<ProjectLoadResult>(`${API_BASE}/projects/normalize`, raw);
  }

  /** Projects stored on the server (when the instance enables them). */
  listProjects(): Observable<ProjectSummary[]> {
    return this.http.get<ProjectSummary[]>(`${API_BASE}/projects`);
  }

  getProject(slug: string): Observable<ProjectLoadResult> {
    return this.http.get<ProjectLoadResult>(`${API_BASE}/projects/${encodeURIComponent(slug)}`);
  }

  /** Store a new project on the server; it picks a free name from the title. */
  createProject(project: ProjectFile): Observable<ProjectSaveResult> {
    return this.http.post<ProjectSaveResult>(`${API_BASE}/projects`, project);
  }

  saveProject(slug: string, project: ProjectFile): Observable<ProjectSaveResult> {
    return this.http.put<ProjectSaveResult>(`${API_BASE}/projects/${encodeURIComponent(slug)}`, project);
  }

  deleteProject(slug: string): Observable<{ ok: boolean; slug: string }> {
    return this.http.delete<{ ok: boolean; slug: string }>(`${API_BASE}/projects/${encodeURIComponent(slug)}`);
  }

  /** Live training (Stage 11): POST the graph and stream NDJSON progress events,
   * invoking `onEvent` for each. Rejects with `{status, fallback, detail, error}` — set
   * `fallback` when the backend has no streaming endpoint (404), so the caller can
   * fall back to the plain `train()`. */
  async trainStream(spec: GraphSpec, onEvent: (e: TrainEvent) => void): Promise<void> {
    if (STATIC_SITE) throw { ...noServerError(currentLang()), fallback: false }; // Stage 36.2: training is in Colab there
    const resp = await fetch(`${API_BASE}/train/stream`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', 'Accept-Language': currentLang() }, // Stage 24
      body: JSON.stringify(spec),
    });
    if (!resp.ok || !resp.body) {
      let detail = '';
      let error: GraphErrorInfo | undefined;
      try {
        const body = await resp.json();
        detail = body?.detail ?? '';
        error = body?.error ?? undefined; // Stage 21: the problem explained, with fixes
      } catch {
        /* no JSON body */
      }
      throw { status: resp.status, fallback: resp.status === 404 && !error, detail, error };
    }
    const reader = resp.body.getReader();
    const decoder = new TextDecoder();
    let buf = '';
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      let nl: number;
      while ((nl = buf.indexOf('\n')) >= 0) {
        const line = buf.slice(0, nl).trim();
        buf = buf.slice(nl + 1);
        if (line) onEvent(JSON.parse(line) as TrainEvent);
      }
    }
  }
}

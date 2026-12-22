/**
 * Stage 36.2 — the editor without a server: the requests the editor sends the backend, answered here, in the
 * browser, as the backend answers them (the same JSON, the same 422s) — shapes, parameter counts, the diagnosis,
 * the smart adapters, the connection inspector, the catalogues, the library, opening project files. Training,
 * data and runs have no server here: those requests answer 503, and the editor offers Google Colab instead.
 *
 * Loaded on demand (offline.interceptor.ts imports it only on the static site); the Russian files only when the
 * editor speaks Russian.
 */
import catalogEn from './baked/catalog.en.json';
import engineJson from './baked/engine.json';
import gallery from './baked/gallery.json';
import './layers/index';
import { suggestForGraph } from './adapters';
import { buildModel, connectionOptions, planGraph, type BuildResult, type GraphPlan } from './builder';
import { setEngineData, maxTrainParams, type BakedCatalog, type EngineData } from './catalog';
import { diagnose, problemOf } from './diagnostics';
import { resolveTask } from './generative';
import { setLanguage, tr, type Lang } from './i18n';
import { noServerText } from './no-server';
import { normalizeProject } from './project-normalize';
import { PyError, PyFloat, PyTuple, strRepr } from './py';
import { GraphError } from './shapes';
import { readSpec, type GraphSpec } from './spec';

/** What a request answers: a status and its JSON body. */
export interface OfflineAnswer {
  status: number;
  body: unknown;
}

type Catalog = BakedCatalog & {
  datasets: unknown;
  architectures: unknown;
  growing: unknown;
  errors: unknown;
};

const RU: { catalog: Catalog | null; locale: Record<string, string> | null } = { catalog: null, locale: null };

/** The files of a language (Russian: loaded the first time it is needed). */
async function languageFiles(lang: Lang): Promise<Catalog> {
  if (lang !== 'ru') return catalogEn as unknown as Catalog;
  if (RU.catalog === null) {
    const [catalog, locale] = await Promise.all([import('./baked/catalog.ru.json'), import('./baked/locale.ru.json')]);
    RU.catalog = (catalog.default ?? catalog) as unknown as Catalog;
    RU.locale = (locale.default ?? locale) as unknown as Record<string, string>;
  }
  return RU.catalog;
}

let ready = false;
function start(): void {
  if (ready) return;
  setEngineData({ catalog: catalogEn, engine: engineJson } as unknown as EngineData);
  ready = true;
}

/** An answer as JSON gives it: Python's floats and tuples as plain numbers and lists, Maps as objects. */
function plain(v: unknown): unknown {
  if (v instanceof PyFloat) return v.v;
  if (v instanceof PyTuple) return v.items.map(plain);
  if (v instanceof Map) return Object.fromEntries([...v.entries()].map(([k, x]) => [k, plain(x)]));
  if (Array.isArray(v)) return v.map(plain);
  if (v && typeof v === 'object') {
    const o: Record<string, unknown> = {};
    for (const [k, x] of Object.entries(v)) if (x !== undefined) o[k] = plain(x);
    return o;
  }
  return v;
}

const ok = (body: unknown): OfflineAnswer => ({ status: 200, body: plain(body) });

/** diagnostics.describe_error: the `error` of a 422 — the problem in plain words with its fixes checked on `spec`. */
function describeError(exc: GraphError | PyError, spec: GraphSpec | null): Record<string, unknown> {
  let plan: GraphPlan | null = null;
  if (spec !== null) {
    try {
      plan = planGraph(spec, true);
    } catch (e) {
      if (!(e instanceof GraphError)) throw e;
    }
  }
  if (exc instanceof GraphError) return { ...(plain(problemOf(exc, spec, plan)) as Record<string, unknown>), hint: exc.hint };
  // a KeyError or a ValueError that is not one of ours: the catalogue's "other", told with its own text
  const other = problemOf(new GraphError(exc.message), null, null, null, false);
  return { ...(plain(other) as Record<string, unknown>), hint: null };
}

/** The backend's _USER_ERRORS (ShapeError, KeyError, ValueError — a GraphError is a ValueError) answer 422. */
function failed(e: unknown, spec: GraphSpec | null): OfflineAnswer {
  if (e instanceof GraphError || (e instanceof PyError && (e.pyType === 'KeyError' || e.pyType === 'ValueError'))) {
    // str(KeyError(text)) is the text in quotes; the problem's message is the text itself
    const detail = e instanceof PyError && e.pyType === 'KeyError' ? strRepr(e.message) : e.message;
    return { status: 422, body: { detail, error: describeError(e, spec) } };
  }
  if (e instanceof PyError) return { status: 500, body: 'Internal Server Error' }; // as the backend: torch refused
  throw e;
}

/** POST /build: shapes and parameter counts, what training would do with it and whether it can. */
function build(spec: GraphSpec): BuildResult {
  const result = buildModel(spec);
  const plan = resolveTask(spec, result);
  result.task = plan.task;
  result.runnable = result.total_params <= maxTrainParams();
  result.train_note = result.runnable ? plan.reason : null;
  result.trainable = result.runnable && result.train_note === null;
  result.max_train_params = maxTrainParams();
  return result;
}

/** Answer one request of the editor (path without the server's base, e.g. "/diagnose"). */
export async function answer(method: string, path: string, body: unknown, lang: Lang): Promise<OfflineAnswer> {
  start();
  const catalog = await languageFiles(lang);
  setLanguage(lang, lang === 'ru' ? RU.locale : null);
  const route = path.split('?')[0].replace(/\/+$/, '') || '/';
  const engine = engineJson as unknown as { version: string; api: number; layer_count: number; example_text: string };

  if (method === 'GET') {
    switch (route) {
      case '/health':
        return ok({
          status: 'ok',
          version: engine.version,
          layers: engine.layer_count,
          cuda_available: false,
          server_projects: false,
          api: engine.api,
          offline: true,
        });
      case '/layers':
        return ok(catalog.layers);
      case '/optimizers':
        return ok(catalog.optimizers);
      case '/datasets':
        return ok(catalog.datasets);
      case '/architectures':
        return ok(catalog.architectures);
      case '/growing':
        return ok(catalog.growing);
      case '/errors':
        return ok(catalog.errors);
      case '/text/example':
        return ok({ text: engine.example_text });
    }
    const arch = /^\/architectures\/([^/]+)$/.exec(route);
    if (arch) {
      const id = decodeURIComponent(arch[1]);
      const graphs = gallery as unknown as Record<string, unknown>;
      if (Object.prototype.hasOwnProperty.call(graphs, id)) return ok(structuredClone(graphs[id]));
      const known = Object.keys(graphs).sort().join(', ') || '(none)';
      // str(KeyError(text)) is the text in quotes
      return { status: 404, body: { detail: strRepr(tr('unknown architecture {arch_id!r}; known: {known}', { arch_id: id, known })) } };
    }
  }

  if (method === 'POST') {
    const req = (body ?? {}) as Record<string, unknown>;
    switch (route) {
      case '/build':
      case '/diagnose':
      case '/suggest': {
        const spec = readSpec(req);
        try {
          if (route === '/build') return ok(build(spec));
          if (route === '/diagnose') return ok(diagnose(spec));
          return ok({ ok: true, proposals: suggestForGraph(spec) });
        } catch (e) {
          return failed(e, spec);
        }
      }
      case '/connections/options': {
        const spec = readSpec(req['spec']);
        try {
          return ok(connectionOptions(spec, String(req['source']), String(req['target'])));
        } catch (e) {
          return failed(e, spec);
        }
      }
      case '/projects/normalize':
        try {
          return ok(normalizeProject(body));
        } catch (e) {
          if (e instanceof PyError && e.pyType === 'ValueError') return { status: 422, body: { detail: e.message } };
          throw e;
        }
    }
  }
  return { status: 503, body: { detail: noServerText(lang), offline: true } };
}

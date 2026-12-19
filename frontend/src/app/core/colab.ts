/**
 * Stage 36.1 — train in Google Colab.
 *
 * The Colab button saves a **task file**: this very graph with its training setup,
 * exactly as Train would send it to the backend, plus the project's name and the
 * editor's language. The notebook in the repository (`colab/ml_constructor.ipynb`)
 * clones this package into the user's own Colab, reads the file and trains it there,
 * on a Google GPU — nothing trains on the server that serves the editor.
 */
import { GraphSpec } from './graph.models';
import { PROJECT_FILE_SUFFIX, projectFileName } from './project';

export const COLAB_NOTEBOOK_URL =
  'https://colab.research.google.com/github/chaboss-work/ml-constructor/blob/main/colab/ml_constructor.ipynb';
export const COLAB_TASK_FORMAT = 'mlconstructor.colab';
export const COLAB_TASK_VERSION = 1;
export const COLAB_FILE_SUFFIX = '.colab.json';

export interface ColabTask {
  format: typeof COLAB_TASK_FORMAT;
  version: number;
  name: string;
  /** The language the notebook speaks: the editor's own. */
  lang: string;
  spec: GraphSpec;
}

/** The task the notebook trains: the graph as Train sends it, named, in the editor's language. */
export function colabTask(name: string, spec: GraphSpec, lang: string): ColabTask {
  return {
    format: COLAB_TASK_FORMAT,
    version: COLAB_TASK_VERSION,
    name: name.trim() || 'project',
    lang: lang === 'ru' ? 'ru' : 'en',
    spec,
  };
}

/** `My net.colab.json` — the project's name made safe for a file name, by the rule a project file is named by. */
export function colabFileName(name: string): string {
  return projectFileName(name).slice(0, -PROJECT_FILE_SUFFIX.length) + COLAB_FILE_SUFFIX;
}

/**
 * Stage 37 — builds the manual the editor shows from its Markdown files:
 *
 *     node tools/build-manual.ts            (from frontend/; Node ≥ 23 runs TypeScript as it is)
 *
 * docs/manual/<lang>/**.md → src/app/core/manual/manual.<lang>.json. The tests fail when a .json is not what
 * the Markdown gives, so after editing a topic run this again.
 */
import { readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, join, relative } from 'node:path';
import { fileURLToPath } from 'node:url';

import { buildManual } from '../src/app/core/manual/manual-parse.ts';

const here = dirname(fileURLToPath(import.meta.url));
const root = join(here, '..', '..', 'docs', 'manual');
const out = join(here, '..', 'src', 'app', 'core', 'manual');

function mdFiles(dir: string): string[] {
  const found: string[] = [];
  for (const e of readdirSync(dir, { withFileTypes: true })) {
    const p = join(dir, e.name);
    if (e.isDirectory()) found.push(...mdFiles(p));
    else if (e.name.endsWith('.md')) found.push(p);
  }
  return found.sort();
}

for (const lang of ['en', 'ru']) {
  const dir = join(root, lang);
  const files = mdFiles(dir).map((p) => ({ file: relative(dir, p).replace(/\\/g, '/'), source: readFileSync(p, 'utf8') }));
  const manual = buildManual(lang, files);
  writeFileSync(join(out, `manual.${lang}.json`), JSON.stringify(manual, null, 1) + '\n', 'utf8');
  console.log(`${lang}: ${manual.topics.length} topics`);
}

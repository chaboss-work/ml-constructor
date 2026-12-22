// Stage 36.2 — the editor without a server: its own checks (core/offline) answer as the backend does, on the
// backend's own answers for the library, every layer on five inputs, the broken graphs (in English and Russian)
// and the variations — the diagnosis, the smart adapters and the connection inspector of every edge.
// The cases come from backend/tools/offline_bake.py; a backend change without rebaking fails its own test.
import { describe, expect, it } from 'vitest';

import cases from './offline-cases.json';
import { checkCase, type OfflineCase } from './cases';

const all = cases as unknown as OfflineCase[];
const groups = [...new Set(all.map((c) => c.name.split(':')[0]))];

describe('the editor without a server answers as the backend (offline-cases.json)', () => {
  it('has the cases', () => {
    expect(all.length).toBeGreaterThan(400);
    expect(groups).toEqual(['library', 'layer', 'broken', 'variation']);
  });
  for (const group of groups)
    it(`${group}: every case`, () => {
      const wrong: string[] = [];
      for (const c of all.filter((x) => x.name.startsWith(`${group}:`))) {
        const d = checkCase(c);
        if (d) wrong.push(`${c.name} [${c.lang}] ${d}`);
      }
      expect(wrong).toEqual([]);
    });
});

// Stage 37 — the search over the manual: every word of the query has to be there, the title counts most, a hit in
// the text leads to the heading it was found under, and «ё» is found as «е».
import { describe, expect, it } from 'vitest';

import manualEn from './manual.en.json';
import manualRu from './manual.ru.json';
import type { Manual } from './manual-parse';
import { partsInOrder, searchManual } from './manual-store';

const EN = manualEn as unknown as Manual;
const RU = manualRu as unknown as Manual;

describe('the search over the manual', () => {
  it('finds a topic by its title, first', () => {
    const hits = searchManual(EN, 'linear');
    expect(hits[0].topic.id).toBe('layer/Linear');
    expect(hits[0].anchor).toBeNull();
  });

  it('leads a hit in the text to the heading it was found under', () => {
    const hit = searchManual(EN, 'out_features').find((h) => h.topic.id === 'layer/Linear');
    expect(hit?.anchor).toBe('out_features');
    expect(hit?.snippet).toContain('out_features');
  });

  it('needs every word of the query', () => {
    expect(searchManual(EN, 'linear zzzqqq')).toEqual([]);
    expect(searchManual(EN, '   ')).toEqual([]);
  });

  it('reads «ё» as «е» and ignores the case', () => {
    const a = searchManual(RU, 'ВЫХОДНЫЕ признаки').map((h) => h.topic.id);
    expect(a).toContain('layer/Linear');
    const withYo = searchManual(RU, 'ещё').map((h) => h.topic.id);
    const withYe = searchManual(RU, 'еще').map((h) => h.topic.id);
    expect(withYo).toEqual(withYe);
  });

  it('keeps the six questions in their order', () => {
    const t = RU.topics.find((x) => x.id === 'layer/Linear')!;
    expect(partsInOrder(t).map((p) => p.key)).toEqual(['what', 'why', 'how', 'limits', 'inside', 'examples']);
  });
});

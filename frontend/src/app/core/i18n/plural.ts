/** Stage 24 — words that go with a number, in each language (no imports: the dictionaries use it). */

/** Russian number agreement: ruForm(5, ['слой', 'слоя', 'слоёв']) -> 'слоёв'. */
export function ruForm(n: number, forms: readonly [string, string, string]): string {
  const n10 = Math.abs(n) % 10;
  const n100 = Math.abs(n) % 100;
  if (n10 === 1 && n100 !== 11) return forms[0];
  if (n10 >= 2 && n10 <= 4 && !(n100 >= 12 && n100 <= 14)) return forms[1];
  return forms[2];
}

/** English: one / many. */
export function enForm(n: number, one: string, many: string): string {
  return n === 1 ? one : many;
}

// Stage 27 — your data as a table: reading CSV / TSV / JSON, describing a column (on the backend's
// own cases), editing, finding, filtering, sorting, the rows training takes, the scrolling window.
import { describe, expect, it } from 'vitest';

import cases from './table-cases.json';
import {
  MAX_ROWS,
  addColumn,
  addRow,
  cellMatches,
  chartLine,
  classesByPart,
  columnStats,
  deleteColumn,
  deleteRows,
  inferType,
  moveColumn,
  NO_QUERY,
  parseCellInput,
  parseTable,
  partCounts,
  queryRows,
  renameColumn,
  setCell,
  setColumnType,
  tableFromRows,
  timeValue,
  toCsv,
  toJson,
  trainRows,
  windowOf,
  type ColumnType,
  type DataTable,
  type ParsedTable,
} from './table';

const ok = (r: ReturnType<typeof parseTable>): ParsedTable => {
  if ('error' in r) throw new Error(`not read: ${JSON.stringify(r)}`);
  return r;
};

describe('a column is described the way the backend describes it', () => {
  it('gives the very numbers the backend gives, case by case', () => {
    for (const c of cases.stats) expect(columnStats(c.type as ColumnType, c.values), JSON.stringify(c.values)).toEqual(c.stats);
  });

  it('reads every date the way the backend reads it', () => {
    for (const t of cases.times) expect(timeValue(t.text), t.text).toBe(t.ms);
    expect(timeValue(1709251200000)).toBeNull(); // a number is not a date written as text
  });
});

describe('reading a table', () => {
  it('reads CSV with a header, quotes, line breaks in a cell and empty cells', () => {
    const r = ok(parseTable('name,age,city\n"Smith, John",42,Paris\nAnna,,"New\nYork"\nBob, 7 ,NA\n'));
    expect([r.format, r.header, r.dropped, r.ragged]).toEqual(['csv', true, 0, 0]);
    expect(r.table.columns).toEqual([
      { name: 'name', type: 'text' },
      { name: 'age', type: 'number' },
      { name: 'city', type: 'text' },
    ]);
    expect(r.table.rows).toEqual([
      ['Smith, John', 42, 'Paris'],
      ['Anna', null, 'New\nYork'],
      ['Bob', 7, null],
    ]);
  });

  it('finds the separator: semicolons with decimal commas, tabs, bars', () => {
    const ru = ok(parseTable('рост;вес;пол\n1,75;70,5;м\n1,62;55;ж\n1,80;82;м\n1,70;60;ж\n'));
    expect(ru.table.columns.map((c) => c.type)).toEqual(['number', 'number', 'category']);
    expect(ru.table.rows[0]).toEqual([1.75, 70.5, 'м']);
    const tsv = ok(parseTable('a\tb\n1\t2,5\n', 'data.tsv'));
    expect([tsv.format, tsv.table.rows]).toEqual(['tsv', [[1, 2.5]]]);
    expect(ok(parseTable('a|b\n1|2\n3|4')).table.rows).toEqual([[1, 2], [3, 4]]);
    // a comma separates, so "3,14" in quotes stays one text
    expect(ok(parseTable('a,b\n"3,14",1\n"2,5",2\n"x",3')).table.rows[0]).toEqual(['3,14', 1]);
  });

  it("reads Stage 9's rows: numbers by spaces or commas, comments, the last one the class", () => {
    const spaced = ok(parseTable('# my data\n2 0 0 0 0\n0 2 0 0 1\n0 0 2 0 2\n'));
    expect([spaced.format, spaced.header]).toEqual(['rows', false]);
    expect(spaced.table.columns).toEqual([
      { name: 'x1', type: 'number' },
      { name: 'x2', type: 'number' },
      { name: 'x3', type: 'number' },
      { name: 'x4', type: 'number' },
      { name: 'label', type: 'category' },
    ]);
    expect(spaced.table.rows[2]).toEqual([0, 0, 2, 0, 2]);
    const commas = ok(parseTable('2, 0, 0\n0, 2, 1\n'));
    expect([commas.header, commas.table.rows]).toEqual([false, [[2, 0, 0], [0, 2, 1]]]);
    // a header naming the class: the class column is a category too
    expect(ok(parseTable('x,y,label\n1,2,0\n3,4,1')).table.columns[2]).toEqual({ name: 'label', type: 'category' });
    expect(ok(parseTable('x,y,price\n1,2,0\n3,4,1')).table.columns[2]).toEqual({ name: 'price', type: 'number' });
  });

  it('reads a column of lines, an index column without a name, duplicate names, short rows', () => {
    const lines = ok(parseTable('a new day\nthe old night\n'));
    expect(lines.table.columns).toEqual([{ name: 'x1', type: 'text' }]);
    expect(lines.table.rows).toEqual([['a new day'], ['the old night']]);
    const index = ok(parseTable(',a,b\n0,1,2\n1,3,4'));
    expect(index.table.columns.map((c) => c.name)).toEqual(['column 1', 'a', 'b']);
    const dup = ok(parseTable('a,a,\n1,2,3\n4,5'));
    expect(dup.table.columns.map((c) => c.name)).toEqual(['a', 'a (2)', 'column 3']);
    expect([dup.ragged, dup.table.rows]).toEqual([1, [[1, 2, 3], [4, 5, null]]]);
  });

  it('reads JSON: rows of objects, rows of values, this app’s own format with its types', () => {
    const objs = ok(parseTable('[{"a": 1, "b": "x"}, {"a": 2.5, "c": true}, {"a": 3, "b": null}]'));
    expect(objs.table.columns.map((c) => c.name)).toEqual(['a', 'b', 'c']);
    expect(objs.table.rows).toEqual([[1, 'x', null], [2.5, null, 'true'], [3, null, null]]);
    expect(ok(parseTable('[[1, 2, 0], [3, 4, 1]]')).table.columns.map((c) => c.name)).toEqual(['x1', 'x2', 'label']);
    const mine: DataTable = {
      columns: [
        { name: 'code', type: 'text' },
        { name: 'n', type: 'number' },
        { name: 'when', type: 'time' },
      ],
      rows: [['007', 1.5, '2024-03-01'], ['12', null, null]],
    };
    expect(ok(parseTable(toJson(mine))).table).toEqual(mine); // its types kept: "007" stays a text
  });

  it('says what is wrong, and leaves out the rows beyond what a table holds', () => {
    expect(parseTable('  \n ')).toEqual({ error: 'empty' });
    expect('error' in parseTable('[1, 2')).toBe(true);
    expect(parseTable(Array.from({ length: 1001 }, (_, i) => `c${i}`).join(',') + '\n' + '1,'.repeat(1000) + '1')).toEqual({
      error: 'columns',
      n: 1001,
    });
    const big = ok(parseTable('a,b\n' + Array.from({ length: MAX_ROWS + 5 }, (_, i) => `${i},${i % 3}`).join('\n')));
    expect([big.table.rows.length, big.dropped, big.table.rows[MAX_ROWS - 1]]).toEqual([MAX_ROWS, 5, [MAX_ROWS - 1, (MAX_ROWS - 1) % 3]]);
  });
});

describe('column types', () => {
  it('reads numbers, a class column, dates, a few words, many words', () => {
    expect(inferType(['1', '2.5', '-3'], false)).toBe('number');
    expect(inferType(['0', '1', '2', '1'], true)).toBe('category');
    expect(inferType(['0', '1', '2.5'], true)).toBe('number');
    expect(inferType(['1', '2', 'x', '4', '5', '6', '7', '8', '9', '10'], false)).toBe('number'); // a typo keeps it numbers
    expect(inferType(['2024-01-01', '2024-01-02 10:00'], false)).toBe('time');
    expect(inferType(['a', 'b', 'a', 'b'], false)).toBe('category');
    expect(inferType(['a', 'b', 'c'], false)).toBe('text');
    expect(inferType(['setosa', 'virginica', 'setosa'], false, false, true)).toBe('category'); // the last column: words that repeat
    expect(inferType(['a', 'b', 'c'], false, false, true)).toBe('text'); // ... but not when every one is different
    expect(inferType([null, '', 'NA'], false)).toBe('text');
  });

  it('changes a column’s type keeping every value, and counts what does not fit', () => {
    const t: DataTable = { columns: [{ name: 'v', type: 'text' }], rows: [['1'], ['2,5'], ['x'], [null]] };
    const num = setColumnType(t, 0, 'number');
    expect([num.table.rows, num.misfit, num.table.columns[0].type]).toEqual([[[1], [2.5], ['x'], [null]], 1, 'number']);
    const back = setColumnType(num.table, 0, 'text');
    expect([back.table.rows, back.misfit]).toEqual([[['1'], ['2.5'], ['x'], [null]], 0]);
    const time = setColumnType({ columns: [{ name: 't', type: 'text' }], rows: [['2024-01-01'], ['soon']] }, 0, 'time');
    expect(time.misfit).toBe(1);
    expect(t.rows).toEqual([['1'], ['2,5'], ['x'], [null]]); // the table given is left as it was
  });
});

describe('editing', () => {
  const base: DataTable = {
    columns: [
      { name: 'a', type: 'number' },
      { name: 'b', type: 'text' },
    ],
    rows: [[1, 'x'], [2, 'y'], [3, 'z']],
  };

  it('sets cells, adds and deletes rows and columns — a new table every time', () => {
    const t1 = setCell(base, 1, 0, 20);
    expect(t1.rows[1]).toEqual([20, 'y']);
    expect(t1.rows[0]).toBe(base.rows[0]); // the rows not edited are shared, not copied
    expect(base.rows[1]).toEqual([2, 'y']);
    expect(setCell(base, 1, 0, 2)).toBe(base); // nothing changed: the same table
    expect(addRow(base).rows).toEqual([[1, 'x'], [2, 'y'], [3, 'z'], [null, null]]);
    expect(addRow(base, 0).rows[0]).toEqual([null, null]);
    expect(deleteRows(base, [0, 2]).rows).toEqual([[2, 'y']]);
    const t2 = addColumn(base, 'a', 'category', 1);
    expect(t2.columns.map((c) => c.name)).toEqual(['a', 'a (2)', 'b']);
    expect(t2.rows[0]).toEqual([1, null, 'x']);
    expect(deleteColumn(t2, 0).rows[2]).toEqual([null, 'z']);
    expect(renameColumn(base, 0, ' size ')!.columns[0].name).toBe('size');
    expect(renameColumn(base, 0, 'b')).toBeNull();
    expect(renameColumn(base, 0, '  ')).toBeNull();
    const moved = moveColumn(base, 0, 1);
    expect([moved.columns.map((c) => c.name), moved.rows[0]]).toEqual([['b', 'a'], ['x', 1]]);
  });

  it('reads what is typed into a cell by its column’s type', () => {
    expect(parseCellInput('3,5', 'number')).toEqual({ value: 3.5 });
    expect(parseCellInput(' -2e3 ', 'number')).toEqual({ value: -2000 });
    expect(parseCellInput('abc', 'number')).toEqual({ error: 'number' });
    expect(parseCellInput('', 'number')).toEqual({ value: null });
    expect(parseCellInput('2', 'category')).toEqual({ value: 2 });
    expect(parseCellInput('cat', 'category')).toEqual({ value: 'cat' });
    expect(parseCellInput('31.12.2024', 'time')).toEqual({ value: '31.12.2024' });
    expect(parseCellInput('yesterday', 'time')).toEqual({ error: 'time' });
    expect(parseCellInput(' two words ', 'text')).toEqual({ value: ' two words ' });
  });
});

describe('finding, filtering, sorting', () => {
  const people: DataTable = {
    columns: [
      { name: 'name', type: 'text' },
      { name: 'age', type: 'number' },
      { name: 'city', type: 'category' },
      { name: 'joined', type: 'time' },
    ],
    rows: [
      ['Item 10', 41, 'Paris', '2023-05-01'],
      ['item 2', null, 'Rome', '2024-02-01'],
      ['Anna', 29, 'paris', null],
      ['Bob', 35, 'Oslo', '2022-01-15'],
      ['Eve', 'n/a?', null, '2024-01-01'],
    ],
  };
  const q = (over: Partial<typeof NO_QUERY>) => queryRows(people, { ...NO_QUERY, ...over });

  it('finds a text in any cell, whatever its case', () => {
    expect(q({ search: 'PAR' })).toEqual([0, 2]);
    expect(q({ search: '35' })).toEqual([3]);
    expect(q({ search: '' })).toEqual([0, 1, 2, 3, 4]);
  });

  it('filters by a column: compares numbers and dates as such, words whatever their case', () => {
    expect(q({ filters: [{ col: 1, op: 'gt', value: '30' }] })).toEqual([0, 3]);
    expect(q({ filters: [{ col: 1, op: 'lt', value: '30,5' }] })).toEqual([2]);
    expect(q({ filters: [{ col: 2, op: 'eq', value: 'PARIS' }] })).toEqual([0, 2]);
    expect(q({ filters: [{ col: 2, op: 'ne', value: 'paris' }] })).toEqual([1, 3]);
    expect(q({ filters: [{ col: 1, op: 'empty', value: '' }] })).toEqual([1]);
    expect(q({ filters: [{ col: 2, op: 'filled', value: '' }] })).toEqual([0, 1, 2, 3]);
    expect(q({ filters: [{ col: 0, op: 'contains', value: 'item' }] })).toEqual([0, 1]);
    expect(q({ filters: [{ col: 3, op: 'lt', value: '01.01.2024' }] })).toEqual([0, 3]);
    expect(q({ filters: [{ col: 1, op: 'eq', value: '41.0' }] })).toEqual([0]);
    // every filter must pass
    expect(q({ filters: [{ col: 1, op: 'gt', value: '30' }, { col: 2, op: 'eq', value: 'oslo' }] })).toEqual([3]);
    expect(cellMatches('abc', 'text', { col: 0, op: 'gt', value: 'x' })).toBe(false);
  });

  it('sorts: numbers by value, words in a natural order, dates by moment — empty and odd cells last either way', () => {
    expect(q({ sort: { col: 1, desc: false } })).toEqual([2, 3, 0, 4, 1]);
    expect(q({ sort: { col: 1, desc: true } })).toEqual([0, 3, 2, 4, 1]);
    expect(q({ sort: { col: 0, desc: false } })).toEqual([2, 3, 4, 1, 0]); // item 2 before Item 10
    expect(q({ sort: { col: 3, desc: true } })).toEqual([1, 4, 0, 3, 2]);
    expect(q({ sort: { col: 2, desc: false }, search: 'i' })).toEqual([0, 2, 1]); // Paris, paris (as written), Rome
  });

  it('shows one part of the split', () => {
    expect(queryRows(people, { ...NO_QUERY, part: 1 }, [0, 1, 0, 2, 1])).toEqual([1, 4]);
    expect(queryRows(people, { ...NO_QUERY, part: 1 }, null)).toEqual([0, 1, 2, 3, 4]); // no split known yet
  });
});

describe('the rows training takes', () => {
  it('takes the features and a class number from every row', () => {
    const t = tableFromRows([[0.5, 1, 0], [2, 3, 1]]);
    expect(t.columns.map((c) => [c.name, c.type])).toEqual([['x1', 'number'], ['x2', 'number'], ['label', 'category']]);
    expect(trainRows(t)).toEqual({ ok: true, rows: [[0.5, 1, 0], [2, 3, 1]], classes: null });
  });

  it('numbers the classes’ names in order: numbers first, then words', () => {
    const t: DataTable = {
      columns: [
        { name: 'x', type: 'number' },
        { name: 'species', type: 'category' },
      ],
      rows: [[1, 'versicolor'], [2, 'setosa'], [3, 'versicolor'], [4, 2.5]],
    };
    expect(trainRows(t)).toEqual({
      ok: true,
      rows: [[1, 2], [2, 1], [3, 2], [4, 0]],
      classes: ['2.5', 'setosa', 'versicolor'],
    });
  });

  it('says where a row cannot be trained on', () => {
    const cols = [
      { name: 'x', type: 'number' as ColumnType },
      { name: 'label', type: 'category' as ColumnType },
    ];
    expect(trainRows({ columns: cols, rows: [] })).toEqual({ ok: false, problem: { kind: 'empty' } });
    expect(trainRows({ columns: cols.slice(1), rows: [[1]] })).toEqual({ ok: false, problem: { kind: 'columns' } });
    expect(trainRows({ columns: cols, rows: [[1, 0], ['x', 1]] })).toEqual({ ok: false, problem: { kind: 'feature', row: 1, col: 0 } });
    expect(trainRows({ columns: cols, rows: [[1, 0], [null, 1]] })).toEqual({ ok: false, problem: { kind: 'feature', row: 1, col: 0 } });
    expect(trainRows({ columns: cols, rows: [[1, 0], [2, null]] })).toEqual({ ok: false, problem: { kind: 'label', row: 1 } });
  });
});

describe('writing a table', () => {
  it('writes CSV that reads back to the same cells', () => {
    const t: DataTable = {
      columns: [
        { name: 'name, full', type: 'text' },
        { name: 'n', type: 'number' },
        { name: 'note', type: 'text' },
      ],
      rows: [['Smith, "J"', 1.5, 'two\nlines'], ['Anna', null, 'ok'], ['Bob', -2, 'x']],
    };
    const csv = toCsv(t);
    expect(csv.split('\n')[0]).toBe('"name, full",n,note');
    expect(csv).toContain('"Smith, ""J""",1.5,"two\nlines"');
    expect(ok(parseTable(csv)).table).toEqual(t);
    expect(toCsv(t, '\t').split('\n')[1]).toBe('"Smith, ""J"""\t1.5\t"two');
  });
});

describe('the split, the scrolling window, a chart', () => {
  it('counts the rows of each part, and each class in each part', () => {
    expect(partCounts([0, 0, 1, 2, 0])).toEqual([3, 1, 1]);
    expect(partCounts(null)).toEqual([0, 0, 0]);
    expect(classesByPart(['b', 'a', 'b', null, 'a'], [0, 1, 2, 0, 0])).toEqual([
      { label: 'a', counts: [1, 1, 0] },
      { label: 'b', counts: [1, 0, 1] },
    ]);
  });

  it('shows only the rows in view (and a few more), wherever the table is scrolled to', () => {
    expect(windowOf(0, 420, 28, 10_000)).toEqual({ start: 0, end: 19 });
    expect(windowOf(28_000, 420, 28, 10_000)).toEqual({ start: 996, end: 1019 });
    expect(windowOf(279_580, 420, 28, 10_000)).toEqual({ start: 9981, end: 10_000 });
    expect(windowOf(999_999, 420, 28, 10)).toEqual({ start: 10, end: 10 });
    expect(windowOf(0, 420, 28, 0)).toEqual({ start: 0, end: 0 });
  });

  it('draws a series in the order of time, keeping its peaks when it is long', () => {
    const line = chartLine([3, 1, 2, null], [30, 10, 20, 5], 100, 50)!;
    expect(line.points).toBe('0,50 50,25 100,0');
    expect([line.xmin, line.xmax, line.ymin, line.ymax, line.n]).toEqual([1, 3, 10, 30, 3]);
    const xs = Array.from({ length: 10_000 }, (_, i) => i);
    const ys = xs.map((i) => (i === 4321 ? 1000 : Math.sin(i / 50)));
    const long = chartLine(xs, ys, 100, 50)!;
    const pts = long.points.split(' ');
    expect(pts.length).toBeLessThanOrEqual(200);
    expect(pts.some((p) => p.endsWith(',0'))).toBe(true); // the peak is still drawn
    expect(chartLine([null], [1], 10, 10)).toBeNull();
  });
});

// Stage 28 — your table wired to the network: what the network sees (on the backend's own cases), and every
// check of a wiring — each one triggered, each fix applied.
import { describe, expect, it } from 'vitest';

import type { ColumnMapping, DataTable } from './graph.models';
import { EN } from './i18n/en';
import { RU } from './i18n/ru';
import cases from './table-cases.json';
import {
  applyFix,
  checkWiring,
  classNames,
  defaultMapping,
  netInfoOf,
  orderedValues,
  renameInWiring,
  setColumnWiring,
  targetTask,
  unwire,
  wireInput,
  wireTarget,
  wiringFits,
  wiringFixText,
  wiringIssueText,
  wiringOk,
  wiringSummary,
  type NetInfo,
  type WiringIssue,
} from './mapping';

const num = (name: string) => ({ name, type: 'number' as const });
const cat = (name: string) => ({ name, type: 'category' as const });
const codes = (issues: WiringIssue[]) => issues.map((i) => i.code);
const issue = (issues: WiringIssue[], code: string) => issues.find((i) => i.code === code)!;

describe('what the network sees: the backend makes it the same way', () => {
  it('agrees with every wiring case the backend wrote: the task, the features, the classes, the rows', () => {
    for (const c of cases.wiring) {
      const t = c.table as DataTable;
      const m = (c.mapping as ColumnMapping | null) ?? defaultMapping(t);
      const s = wiringSummary(t, m);
      expect([s.task, s.features, s.classes, s.rows], JSON.stringify(c.table.columns)).toEqual([c.task, c.features, c.classes, c.rows]);
    }
  });

  it("wires Stage 9's way by default: the last column is the target, numbers and categories before it the inputs", () => {
    const t: DataTable = { columns: [{ name: 'when', type: 'time' }, { name: 'note', type: 'text' }, cat('city'), num('price')], rows: [] };
    expect(defaultMapping(t)).toEqual({ inputs: [{ column: 'city' }], target: 'price' });
    expect(targetTask(t, defaultMapping(t))).toBe('regression');
    expect(targetTask(t, { inputs: [], target: 'city' })).toBe('classification');
    expect(targetTask(t, { inputs: [], target: 'price', task: 'classification' })).toBe('classification');
    expect(targetTask(t, { inputs: [], target: null })).toBeNull();
    expect(defaultMapping({ columns: [num('a')], rows: [] })).toEqual({ inputs: [], target: null });
  });

  it('orders classes and categories as the backend does', () => {
    expect(classNames([2, 0, 1, null])).toEqual(['0', '1', '2']);
    expect(classNames([0, 2, 2, null])).toEqual(['0', '1', '2']); // whole numbers are the classes as they are: 1 has no row
    expect(classNames([0, 2.5, 1])).toEqual(['0', '1', '2.5']); // not all whole: named, in order
    expect(classNames(['virginica', 'setosa', 2.5, 'setosa'])).toEqual(['2.5', 'setosa', 'virginica']);
    expect(orderedValues(['b', 10, 'a', 2, null, ' ', 2])).toEqual(['2', '10', 'a', 'b']);
  });
});

describe('the checks of a wiring', () => {
  const iris: DataTable = {
    columns: [num('sl'), num('sw'), cat('species')],
    rows: Array.from({ length: 30 }, (_, i) => [4 + (i % 7) * 0.3, 2 + (i % 5) * 0.2, ['setosa', 'versicolor', 'virginica'][i % 3]]),
  };
  const wired: ColumnMapping = { inputs: [{ column: 'sl' }, { column: 'sw' }], target: 'species' };
  const net = (inputWidth: number | null, outputWidth: number | null): NetInfo => ({
    inputId: 'in', inputWidth, outputWidth, outputLayer: { node: 'fc2', param: 'out_features' },
  });

  it('finds nothing wrong with a good wiring, and lets training go', () => {
    const issues = checkWiring(iris, wired, net(2, 3));
    expect(issues).toEqual([]);
    expect(wiringOk(issues)).toBe(true);
  });

  it('wants a target: the last column, in one click', () => {
    const issues = checkWiring(iris, { inputs: wired.inputs, target: null });
    expect(codes(issues)).toEqual(['no_target']);
    expect(wiringOk(issues)).toBe(false);
    expect(applyFix(iris, { inputs: [...wired.inputs, { column: 'species' }], target: null }, issues[0].fixes[0])).toEqual(wired);
    const gone = checkWiring(iris, { ...wired, target: 'kind' });
    expect([gone[0].code, gone[0].column, gone[0].fixes[0].id]).toEqual(['unknown_column', 'kind', 'target_last']);
  });

  it('wants an input: every number and category column but the target, in one click', () => {
    const issues = checkWiring(iris, { inputs: [], target: 'species' });
    expect(codes(issues)).toEqual(['no_inputs']);
    expect(applyFix(iris, { inputs: [], target: 'species' }, issues[0].fixes[0]).inputs).toEqual(wired.inputs);
  });

  it('takes off the inputs a column that is gone, the target, a text', () => {
    const t: DataTable = { columns: [...iris.columns, { name: 'note', type: 'text' }], rows: iris.rows.map((r) => [...r, 'hi']) };
    const m: ColumnMapping = { inputs: [...wired.inputs, { column: 'petal' }, { column: 'species' }, { column: 'note' }], target: 'species' };
    const issues = checkWiring(t, m);
    expect(issues.map((i) => [i.code, i.column])).toEqual([
      ['unknown_column', 'petal'],
      ['target_input', 'species'],
      ['not_numeric', 'note'],
    ]);
    const fixed = issues.reduce((acc, i) => applyFix(t, acc, i.fixes[0]), m);
    expect(fixed.inputs).toEqual(wired.inputs);
  });

  it('wants the empty cells filled — the mean, the most frequent value — or their rows dropped', () => {
    const t: DataTable = { columns: iris.columns, rows: iris.rows.map((r, i) => (i === 4 ? [null, r[1], r[2]] : i === 6 ? [r[0], 'n/a', r[2]] : r)) };
    const issues = checkWiring(t, wired);
    expect(issues.map((i) => [i.code, i.column, i.count])).toEqual([
      ['missing', 'sl', 1],
      ['missing', 'sw', 1], // a cell that does not fit counts as empty
    ]);
    expect(issues[0].fixes.map((f) => f.id)).toEqual(['fill_mean', 'drop_rows']);
    expect(applyFix(t, wired, issues[0].fixes[0]).inputs[0]).toEqual({ column: 'sl', fill: 'mean' });
    expect(applyFix(t, wired, issues[0].fixes[1]).inputs[0]).toEqual({ column: 'sl', fill: 'drop' });
    const c: DataTable = { columns: [cat('city'), num('y')], rows: [['a', 1], [null, 2], ['b', 3]] };
    const ci = checkWiring(c, { inputs: [{ column: 'city' }], target: 'y' });
    expect([ci[0].code, ci[0].fixes[0].id]).toEqual(['missing', 'fill_mode']);
    const fixed = applyFix(t, applyFix(t, wired, issues[0].fixes[0]), issues[1].fixes[1]);
    expect(codes(checkWiring(t, fixed))).toEqual(['rows_left_out']); // the dropped row is told, not an error
  });

  it('refuses a logarithm of a value below zero', () => {
    const t: DataTable = { columns: iris.columns, rows: iris.rows.map((r, i) => (i === 2 ? [-1, r[1], r[2]] : r)) };
    const m = setColumnWiring(wired, 'sl', { log: true });
    const issues = checkWiring(t, m);
    expect(codes(issues)).toEqual(['log_negative']);
    expect(applyFix(t, m, issues[0].fixes[0]).inputs[0]).toEqual({ column: 'sl', log: false });
  });

  it("checks the network: the Input's width, a score per class, one output for a number — fixed in the graph", () => {
    const w = checkWiring(iris, wired, net(4, 3));
    expect([w[0].code, w[0].count, w[0].value, w[0].fixes[0]]).toEqual(['width', 2, 4, { id: 'set_input', node: 'in', param: 'shape', value: [2] }]);
    const c = checkWiring(iris, wired, net(2, 2));
    expect([c[0].code, c[0].fixes[0]]).toEqual(['classes', { id: 'set_outputs', node: 'fc2', param: 'out_features', value: 3 }]);
    const reg: DataTable = { columns: [num('x'), num('y')], rows: Array.from({ length: 12 }, (_, i) => [i, (i * 7) % 5]) };
    const o = checkWiring(reg, { inputs: [{ column: 'x' }], target: 'y' }, net(1, 3));
    expect([o[0].code, o[0].value, o[0].fixes[0].value]).toEqual(['one_output', 3, 1]);
    // a one-hot category is as wide as its values
    const city: DataTable = { columns: [cat('city'), num('y')], rows: [['a', 1], ['b', 2], ['c', 3], ['a', 4]] };
    expect(issue(checkWiring(city, { inputs: [{ column: 'city' }], target: 'y' }, net(1, 1)), 'width').count).toBe(3);
    expect(checkWiring(city, { inputs: [{ column: 'city', encode: 'label' }], target: 'y' }, net(1, 1))).toEqual([]);
  });

  it('warns of columns that tell nothing, or repeat each other', () => {
    const t: DataTable = {
      columns: [num('a'), num('b'), num('zero'), num('copy'), cat('y')],
      rows: Array.from({ length: 12 }, (_, i) => [i % 4, i % 3, 0, i % 4, i < 6 ? 'p' : 'q']), // no input tells the class
    };
    const m: ColumnMapping = { inputs: [{ column: 'a' }, { column: 'b' }, { column: 'b' }, { column: 'zero' }, { column: 'copy' }], target: 'y' };
    const issues = checkWiring(t, m);
    expect(issues.map((i) => [i.code, i.column, i.other ?? null])).toEqual([
      ['duplicate_input', 'b', null],
      ['constant', 'zero', null],
      ['identical', 'copy', 'a'],
    ]);
    expect(applyFix(t, m, issues[0].fixes[0]).inputs.map((x) => x.column)).toEqual(['a', 'b', 'zero', 'copy']);
    expect(wiringOk(issues)).toBe(true); // warnings do not stop training
  });

  it('warns when an input gives the answer away: too much like the target, or a later row’s target', () => {
    const rows = Array.from({ length: 30 }, (_, i) => {
      const y = Math.sin(i) * 10 + i;
      return [i * 0.5, y * 2 + 1, `2024-01-${String(1 + i).padStart(2, '0')}`, y];
    });
    const t: DataTable = { columns: [num('x'), num('twice'), { name: 'day', type: 'time' }, num('y')], rows };
    const leak = checkWiring(t, { inputs: [{ column: 'x', scale: 'zscore' }, { column: 'twice', scale: 'zscore' }], target: 'y' });
    expect([leak[0].code, leak[0].column]).toEqual(['leak', 'twice']);
    expect(leak[0].value).toBeCloseTo(1, 6);
    // tomorrow's target as today's input: a peek into the future
    const ahead = rows.map((r, i) => [r[0], rows[Math.min(i + 1, rows.length - 1)][3], r[2], r[3]]);
    const future = checkWiring({ ...t, rows: ahead }, { inputs: [{ column: 'x', scale: 'zscore' }, { column: 'twice', scale: 'zscore' }], target: 'y' });
    expect(future.map((i) => [i.code, i.column, i.count ?? null])).toEqual([['future', 'twice', 1]]);
    // classes: an input whose every value means one class
    const c: DataTable = {
      columns: [num('x'), cat('code'), cat('y')],
      rows: Array.from({ length: 20 }, (_, i) => [i % 7, ['A1', 'B2'][i % 2], ['a', 'b'][i % 2]]),
    };
    const cl = checkWiring(c, { inputs: [{ column: 'x' }, { column: 'code' }], target: 'y' });
    expect(cl.map((i) => [i.code, i.column])).toEqual([['leak', 'code']]);
    expect(applyFix(c, { inputs: [{ column: 'x' }, { column: 'code' }], target: 'y' }, cl[0].fixes[0]).inputs).toEqual([{ column: 'x' }]);
  });

  it('warns of scales far apart, and scales every number in one click', () => {
    const t: DataTable = {
      columns: [num('small'), num('big'), cat('kind'), cat('y')],
      rows: Array.from({ length: 12 }, (_, i) => [i * 0.001, i * 1000, ['a', 'b', 'c'][i % 3], ['p', 'q'][i % 2]]),
    };
    const m: ColumnMapping = { inputs: [{ column: 'small' }, { column: 'big' }, { column: 'kind', encode: 'label' }], target: 'y' };
    const issues = checkWiring(t, m);
    expect(codes(issues)).toEqual(['scales']);
    expect(issues[0].value).toBeCloseTo(1e6, -2);
    const scaled = applyFix(t, m, issues[0].fixes[0]);
    expect(scaled.inputs.map((x) => x.scale)).toEqual(['zscore', 'zscore', undefined]); // the numbers only: a category keeps its codes
    expect(checkWiring(t, scaled)).toEqual([]);
  });

  it('sees numbers far from zero as large: years next to a count of rooms, or next to one-hot flags', () => {
    const rows = Array.from({ length: 8 }, (_, i) => [1 + (i % 4), 1990 + i * 3, ['north', 'south'][i % 2], ['p', 'q'][(i >> 1) % 2]]);
    const t: DataTable = { columns: [num('rooms'), num('year'), cat('area'), cat('y')], rows };
    const issues = checkWiring(t, { inputs: [{ column: 'rooms' }, { column: 'year' }], target: 'y' });
    expect(codes(issues).filter((c) => c === 'scales')).toEqual(['scales']); // the years vary by 21, yet sit near 2000
    const year = Math.sqrt(2000.5 ** 2 + 47.25); // the years' root mean square: their mean, and their spread of 6.9
    expect(issue(issues, 'scales').value).toBeCloseTo(year / Math.sqrt(7.5), 6);
    const withFlags = checkWiring(t, { inputs: [{ column: 'year' }, { column: 'area' }], target: 'y' });
    expect(issue(withFlags, 'scales').value).toBeCloseTo(year, 6); // a one-hot flag is 0 or 1
    const half = checkWiring(t, { inputs: [{ column: 'rooms', scale: 'zscore' }, { column: 'year' }], target: 'y' });
    expect(issue(half, 'scales').value).toBeCloseTo(year, 6); // a scaled number is about 1: the years still stand out
    // scaled — or only categories and scaled numbers — nothing to tell
    expect(codes(checkWiring(t, { inputs: [{ column: 'year', scale: 'zscore' }, { column: 'area' }], target: 'y' }))).not.toContain('scales');
    expect(codes(checkWiring(t, { inputs: [{ column: 'rooms', log: true }, { column: 'year', log: true }], target: 'y' }))).not.toContain('scales');
    // the line is 10 times: payments of about 60 next to one-hot flags are too far apart …
    const pay: DataTable = {
      columns: [num('pay'), cat('plan'), cat('y')],
      rows: Array.from({ length: 8 }, (_, i) => [56 + i, ['a', 'b'][i % 2], ['p', 'q'][(i >> 1) % 2]]),
    };
    expect(issue(checkWiring(pay, { inputs: [{ column: 'pay' }, { column: 'plan' }], target: 'y' }), 'scales').value).toBeGreaterThan(50);
    // … counts of rooms (up to 4) next to them are not, and one number alone has nothing to differ from
    expect(codes(checkWiring(t, { inputs: [{ column: 'rooms' }, { column: 'area' }], target: 'y' }))).not.toContain('scales');
    expect(codes(checkWiring(t, { inputs: [{ column: 'year' }], target: 'y' }))).not.toContain('scales');
  });

  it('tells of imbalanced classes, classes with few rows and rows with no target', () => {
    const rows: (string | number | null)[][] = [
      ...Array.from({ length: 30 }, (_, i) => [i % 9, 'common']),
      ...Array.from({ length: 4 }, (_, i) => [i * 2, 'rare']),
      [1, null],
      [2, ''],
    ];
    const t: DataTable = { columns: [num('x'), cat('y')], rows };
    const issues = checkWiring(t, { inputs: [{ column: 'x' }], target: 'y' });
    expect(issues.map((i) => [i.code, i.level, i.column ?? null, i.count ?? null])).toEqual([
      ['imbalance', 'warning', 'rare', 4],
      ['few_per_class', 'hint', 'rare', 4],
      ['rows_left_out', 'hint', null, 2],
    ]);
    expect(issue(issues, 'imbalance')).toMatchObject({ other: 'common', value: 30 });
  });

  it('lists errors first, then warnings, then hints', () => {
    const t: DataTable = { columns: [num('zero'), num('x'), cat('y')], rows: [[0, 1, 'a'], [0, null, 'b'], [0, 3, null]] };
    const issues = checkWiring(t, { inputs: [{ column: 'zero' }, { column: 'x' }], target: 'y' });
    const rank = { error: 0, warning: 1, hint: 2 };
    const levels = issues.map((i) => rank[i.level]);
    expect(levels).toEqual([...levels].sort((a, b) => a - b));
    expect(new Set(levels)).toEqual(new Set([0, 1, 2]));
  });
});

describe('editing a wiring', () => {
  const m: ColumnMapping = { inputs: [{ column: 'a', scale: 'zscore' }, { column: 'b' }], target: 'y' };

  it('wires a column to the Input or the target, or leaves it out — never both at once', () => {
    expect(wireInput(m, 'c').inputs.map((x) => x.column)).toEqual(['a', 'b', 'c']);
    expect(wireInput(m, 'c', 0).inputs.map((x) => x.column)).toEqual(['c', 'a', 'b']);
    expect(wireInput(m, 'a', 2).inputs).toEqual([{ column: 'b' }, { column: 'a', scale: 'zscore' }]); // moved, settings kept
    expect(wireInput(m, 'y')).toEqual({ inputs: [...m.inputs, { column: 'y' }], target: null });
    expect(wireTarget(m, 'a')).toEqual({ inputs: [{ column: 'b' }], target: 'a' });
    expect(unwire(m, 'y')).toEqual({ ...m, target: null });
    expect(unwire(m, 'a').inputs).toEqual([{ column: 'b' }]);
    expect(setColumnWiring(m, 'b', { fill: 'median', column: 'x' }).inputs[1]).toEqual({ column: 'b', fill: 'median' });
    expect(renameInWiring(m, 'y', 'target')).toEqual({ ...m, target: 'target' });
    expect(renameInWiring(m, 'a', 'alpha').inputs[0]).toEqual({ column: 'alpha', scale: 'zscore' });
  });

  it('knows whether a table still has the columns a wiring names', () => {
    const t: DataTable = { columns: [num('a'), num('b'), cat('y')], rows: [] };
    expect(wiringFits(t, m)).toBe(true);
    expect(wiringFits({ ...t, columns: t.columns.slice(0, 2) }, m)).toBe(false); // the target is gone
    expect(wiringFits({ ...t, columns: [num('a'), cat('y')] }, m)).toBe(false); // an input is gone
    expect(wiringFits({ ...t, columns: [num('a'), num('b')] }, { ...m, target: null })).toBe(true);
  });
});

describe('the network as the checks see it', () => {
  const node = (id: string, type: string, params: Record<string, unknown> = {}) => ({ id, type, params });
  const line = (...ids: string[]) => ids.slice(1).map((id, k) => ({ source: ids[k], target: id }));

  it('reads the Input (its width: the size of its shape) and the Output (its last dimension)', () => {
    const nodes = [node('in', 'Input', { shape: [1, 4, 4] }), node('fl', 'Flatten'), node('fc', 'Linear', { out_features: 3 }), node('out', 'Output')];
    const info = netInfoOf(nodes, line('in', 'fl', 'fc', 'out'), new Map([['out', [2, 3]]]));
    expect(info).toEqual({ inputId: 'in', inputWidth: 16, outputWidth: 3, outputLayer: { node: 'fc', param: 'out_features' } });
    // no shapes worked out yet: the outputs are not known; a shape that is not a list of sizes: no width
    expect(netInfoOf(nodes, line('in', 'fl', 'fc', 'out'), new Map())!.outputWidth).toBeNull();
    const odd = [node('in', 'Input', { shape: [0, 'x'] }), node('out', 'Output')];
    expect(netInfoOf(odd, line('in', 'out'), new Map())!.inputWidth).toBeNull();
  });

  it('finds the layer that sets the outputs through layers that keep the shape, and stops at others', () => {
    const through = [node('in', 'Input', { shape: [4] }), node('fc', 'Linear', { out_features: 5 }), node('drop', 'Dropout'), node('sm', 'Softmax'), node('out', 'Output')];
    expect(netInfoOf(through, line('in', 'fc', 'drop', 'sm', 'out'), new Map())!.outputLayer).toEqual({ node: 'fc', param: 'out_features' });
    const lm = [node('in', 'Input', { shape: [8] }), node('head', 'LMHead', { vocab: 50 }), node('out', 'Output')];
    expect(netInfoOf(lm, line('in', 'head', 'out'), new Map())!.outputLayer).toEqual({ node: 'head', param: 'vocab' });
    const merged = [node('in', 'Input', { shape: [4] }), node('a', 'Linear'), node('b', 'Linear'), node('add', 'Add'), node('out', 'Output')];
    const edges = [...line('in', 'a', 'add', 'out'), ...line('in', 'b', 'add')];
    expect(netInfoOf(merged, edges, new Map())!.outputLayer).toBeNull(); // two inputs: no one layer to change
    const flat = [node('in', 'Input', { shape: [4] }), node('fl', 'Flatten'), node('out', 'Output')];
    expect(netInfoOf(flat, line('in', 'fl', 'out'), new Map())!.outputLayer).toBeNull(); // a reshaping layer stops the walk
  });

  it('knows no network with several Inputs or Outputs', () => {
    const two = [node('a', 'Input', { shape: [2] }), node('b', 'Input', { shape: [2] }), node('out', 'Output')];
    expect(netInfoOf(two, [], new Map())).toBeNull();
    expect(netInfoOf([node('in', 'Input', { shape: [2] })], [], new Map())).toBeNull();
  });
});

describe('the checks in words', () => {
  const t: DataTable = {
    columns: [num('x'), num('same'), num('one'), cat('kind'), cat('y')],
    rows: [[1, 1, 5, 'a', 'no'], [2, 2, 5, null, 'no'], [3, 3, 5, 'b', 'no'], [4, 4, 5, 'a', 'no'], [5000, 5000, 5, 'a', 'no'], [6, 6, 5, 'b', 'yes']],
  };
  const net: NetInfo = { inputId: 'in', inputWidth: 9, outputWidth: 1, outputLayer: { node: 'fc', param: 'out_features' } };

  it('tells every issue and names every fix, in English and in Russian', () => {
    const issues = checkWiring(t, defaultMapping(t), net);
    const en = issues.map((i) => wiringIssueText(EN.wiring, i));
    expect(en).toEqual([
      '«kind» has 1 empty cell among the rows that train.',
      'The inputs give 5 features, but the Input takes 9.',
      'The target has 2 classes, but the network gives 1 score.',
      '«one» holds one value only: it tells the network nothing.',
      '«same» repeats «x» cell by cell.',
      'The numbers’ scales differ 2041 times: without scaling, training learns poorly.', // up to 5000, next to one-hot flags
      'The classes are imbalanced: «yes» has 1 row, «no» 5.',
      'Class «yes» has only 1 row: the validation and test parts may get none.',
    ]);
    const fixes = issues.flatMap((i) => i.fixes).map((f) => wiringFixText(EN.wiring, f, 'y'));
    expect(fixes).toEqual(['Fill with the most frequent', 'Drop those rows', 'Set the Input to 5', 'Give the last layer 2 outputs', 'Take «one» off', 'Take «same» off', 'Scale every number (z-score)']);
    expect(wiringIssueText(RU.wiring, issues[0])).toBe('В «kind» среди строк обучения 1 пустая ячейка.');
    expect(wiringFixText(RU.wiring, issues[2].fixes[0], 'y')).toBe('Дать последнему слою 2 выхода');
    // a class's value and a large number are written by the page (its format)
    const show = (v: string) => `‹${v}›`;
    const int = (n: number) => `#${n}`;
    expect(wiringIssueText(EN.wiring, issues[6], show, int)).toBe('The classes are imbalanced: «‹yes›» has 1 row, «‹no›» 5.');
    expect(wiringIssueText(EN.wiring, { code: 'scales', level: 'warning', value: 1520.4, fixes: [] }, show, int))
      .toBe('The numbers’ scales differ #1520 times: without scaling, training learns poorly.');
    expect(wiringFixText(EN.wiring, { id: 'target_last' }, 'price')).toBe('Make «price» the target');
    const times = (v: number) => wiringIssueText(RU.wiring, { code: 'scales', level: 'warning', value: v, fixes: [] });
    expect([times(5763), times(15), times(21), times(1154.7)].map((x) => x.split(':')[0])).toEqual([
      'Масштабы чисел различаются в 5763 раза', 'Масштабы чисел различаются в 15 раз',
      'Масштабы чисел различаются в 21 раз', 'Масштабы чисел различаются в 1155 раз',
    ]);
  });
});

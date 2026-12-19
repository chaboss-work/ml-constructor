import { describe, expect, it } from 'vitest';
import { COLAB_NOTEBOOK_URL, colabFileName, colabTask } from './colab';
import { GraphSpec } from './graph.models';

const spec: GraphSpec = {
  nodes: [
    { id: 'in', type: 'Input', params: { shape: [8] } },
    { id: 'fc', type: 'Linear', params: { out_features: 3 } },
    { id: 'out', type: 'Output', params: {} },
  ],
  edges: [
    ['in', 'fc'],
    ['fc', 'out'],
  ],
  train: { dataset: 'synthetic', epochs: 2 } as GraphSpec['train'],
};

describe('Stage 36.1 — the Colab task file', () => {
  it('carries the graph as Train sends it, the name and the language', () => {
    const t = colabTask('Моя сеть', spec, 'ru');
    expect(t.format).toBe('mlconstructor.colab');
    expect(t.version).toBe(1);
    expect(t.name).toBe('Моя сеть');
    expect(t.lang).toBe('ru');
    expect(t.spec).toBe(spec);
    expect(JSON.parse(JSON.stringify(t)).spec.edges).toEqual([
      ['in', 'fc'],
      ['fc', 'out'],
    ]);
  });

  it('speaks English unless the editor speaks Russian, and names a nameless project', () => {
    expect(colabTask('net', spec, 'en').lang).toBe('en');
    expect(colabTask('net', spec, 'de').lang).toBe('en');
    expect(colabTask('   ', spec, 'ru').name).toBe('project');
  });

  it('names the file after the project, safely', () => {
    expect(colabFileName('Гибриды: MNIST')).toBe('Гибриды MNIST.colab.json');
    expect(colabFileName('a/b\\c*?')).toBe('a b c.colab.json');
    expect(colabFileName('  ')).toBe('project.colab.json');
    expect(colabFileName('x'.repeat(200))).toBe('x'.repeat(80) + '.colab.json');
  });

  it('opens the notebook from the public repository', () => {
    expect(COLAB_NOTEBOOK_URL).toBe(
      'https://colab.research.google.com/github/chaboss-work/ml-constructor/blob/main/colab/ml_constructor.ipynb',
    );
  });
});

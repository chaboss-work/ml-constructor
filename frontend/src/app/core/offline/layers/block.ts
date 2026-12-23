/**
 * Stage 36.2 — the Repeat block: an inner chain of layers stamped N times (mlconstructor/layers/block.py,
 * blocks.py, assembly.py).
 */
import * as fx from '../fx';
import { tr } from '../i18n';
import { PyError, repr, str, type PyVal } from '../py';
import { ShapeError, GraphError, type Fix, type Op, type Shape } from '../shapes';
import type { Params } from '../spec';
import { LayerNode, type Built } from './base';
import { getLayerCls, register } from './registry';

export class RepeatNode extends LayerNode {
  repeat(): number {
    const reps = this.pInt('repeat', 2);
    if (reps < 1)
      throw new ShapeError(tr('Block {id!r}: repeat must be at least 1, got {reps}', { id: this.id, reps }), {
        code: 'param_range',
        param: 'repeat',
        node_id: this.id,
        fixes: [fx.setParam(this.id, 'repeat', 1)],
      });
    return reps;
  }

  /** An error of the i-th inner layer points at this block, and its fixes edit that inner layer. */
  rehome(exc: ShapeError, i: number): ShapeError {
    const innerId = `${this.id}__inner${i}`;
    if (exc.node_id !== null && exc.node_id !== innerId) return exc;
    exc.node_id = this.id;
    exc.inner = i;
    const where = tr('(layer {v} inside the block “{id}”)', { v: i + 1, id: this.id });
    exc.message = exc.message.split(`“${innerId}”`).join(where).split(repr(innerId)).join(where);
    const moved: Fix[] = [];
    for (const f of exc.fixes) {
      let ops: Op[] | null = [];
      for (const o of f.ops ?? []) {
        if (o['op'] === 'set_param' && o['node'] === innerId) ops.push(fx.opSetInnerParam(this.id, i, String(o['name']), o['value']));
        else if (o['node'] === innerId || o['source'] === innerId || o['target'] === innerId) {
          ops = null; // an edit of the inner layer's connections: not possible inside a block
          break;
        } else ops.push(o);
      }
      if (ops && ops.length) moved.push({ label: tr('{label} (layer {n} of the block)', { label: f.label, n: i + 1 }), ops });
    }
    exc.fixes = moved;
    return exc;
  }

  /** The repeat count has its own check (repeat()); the inner layers are checked one by one (innerOut). */
  override checkSettings(): void {}

  innerOut(i: number, node: LayerNode, sh: Shape, extra: Record<string, Shape> | null = null): Shape {
    try {
      node.checkSettings();
      const ports = node.inputPorts();
      if (extra !== null && ports.length) return node.outShapePorts([sh, ...ports.slice(1).map((n) => extra[n])]);
      return node.outShape(sh);
    } catch (e) {
      if (e instanceof ShapeError) throw this.rehome(e, i);
      throw e;
    }
  }

  /** A fresh set of inner layers (one repetition's worth). */
  makeInnerNodes(): LayerNode[] {
    const specs = this.p('layers', []);
    const list = (specs ? (Array.isArray(specs) ? specs : typeof specs === 'string' ? [...specs] : Object.keys(specs as object)) : []) as PyVal[];
    if (!list.length)
      throw new ShapeError(tr('Block {id!r} is empty — add at least one inner layer', { id: this.id }), { code: 'block_empty', node_id: this.id });
    const nodes: LayerNode[] = [];
    list.forEach((spec, i) => {
      const remove = fx.fix(tr('Remove layer {v} from the block', { v: i + 1 }), fx.opRemoveInner(this.id, i));
      let cls;
      try {
        if (spec === null || typeof spec !== 'object' || Array.isArray(spec)) {
          if (typeof spec === 'string') throw new PyError('TypeError', 'string indices must be integers, not \'str\'');
          if (Array.isArray(spec)) throw new PyError('TypeError', 'list indices must be integers or slices, not str');
          throw new PyError('TypeError', `'${spec === null || spec === undefined ? 'NoneType' : typeof spec === 'boolean' ? 'bool' : Number.isInteger(spec) ? 'int' : 'float'}' object is not subscriptable`);
        }
        const o = spec as Params;
        if (!('type' in o)) throw new PyError('KeyError', repr('type'));
        cls = getLayerCls(typeof o['type'] === 'string' ? o['type'] : str(o['type'] ?? null));
        if (typeof o['type'] !== 'string') throw new PyError('KeyError', repr(o['type'] ?? null));
      } catch (e) {
        if (e instanceof PyError && (e.pyType === 'KeyError' || e.pyType === 'TypeError'))
          throw new ShapeError(tr('Block {id!r}: inner layer #{v} is of an unknown type: {exc}', { id: this.id, v: i + 1, exc: e.message }), {
            code: 'unknown_layer',
            node_id: this.id,
            fixes: [remove],
          });
        throw e;
      }
      const params = (spec as Params)['params'];
      const node = new cls(`${this.id}__inner${i}`, (params === undefined ? {} : params) as Params);
      if (!node.needsInput || node.isMerge || node.typeName === 'Input' || node.typeName === 'Output')
        throw new ShapeError(
          tr("Block {id!r}: inner layer {type_name!r} is not allowed inside a block (a block is a linear chain — no Input/Output/merge)", {
            id: this.id,
            type_name: node.typeName,
          }),
          { code: 'block_bad_inner', node_id: this.id, fixes: [remove] },
        );
      nodes.push(node);
    });
    return nodes;
  }

  outShape(inShape: Shape | null): Shape {
    if (this.inputPorts().length) {
      const names = this.inputPorts().slice(1).join(', ');
      throw new ShapeError(tr('Block {id!r} also needs {names} — connect it as a second input of the block', { id: this.id, names }), {
        node_id: this.id,
        code: 'block_needs_input',
        hint: tr('The layers inside read another input: wire the main data first, then that input.'),
      });
    }
    let sh = this.requireShape(inShape);
    const reps = this.repeat();
    for (let r = 0; r < reps; r++) this.makeInnerNodes().forEach((node, i) => (sh = this.innerOut(i, node, sh)));
    return sh;
  }

  build(inShape: Shape | null): Built {
    const sh = this.requireShape(inShape);
    return this.buildChain(sh, this.repeat(), [], []);
  }

  /** blocks.Block: the chain built `repeat` times, each with its own weights (build_chain per repeat). */
  buildChain(inShape: Shape, repeat: number, extraShapes: Shape[], extraNames: readonly string[]): Built {
    if (repeat < 1) throw new GraphError(tr('repeat must be at least 1, got {repeat}', { repeat }), { code: 'param_range' });
    const extra: Record<string, Shape> = {};
    extraNames.forEach((n, i) => (extra[n] = extraShapes[i]));
    let shape: Shape = inShape;
    let params = 0;
    for (let r = 0; r < repeat; r++) {
      for (const node of this.makeInnerNodes()) {
        const ports = node.inputPorts();
        let built: Built | null;
        let out: Shape;
        if (ports.length) {
          const missing = ports.slice(1).filter((n) => !(n in extra));
          if (missing.length)
            throw new ShapeError(
              tr('{id} ({type_name}) needs the input(s) {missing}, which this chain does not get', {
                id: node.id,
                type_name: node.typeName,
                missing: missing.join(', '),
              }),
              { node_id: node.id, code: 'block_needs_input' },
            );
          const shapes = [node.checkPort(0, shape), ...ports.slice(1).map((n, i) => node.checkPort(i + 1, extra[n]))];
          out = node.outShapePorts(shapes);
          built = node.buildPorts(shapes);
        } else {
          out = node.outShape(shape);
          built = node.build(shape);
        }
        params += built ? built.params : 0;
        shape = out;
      }
    }
    return { params };
  }

  // -- inner layers with several inputs: the block takes them once -------------- //
  override inputPorts(): readonly string[] {
    let nodes: LayerNode[];
    try {
      nodes = this.makeInnerNodes();
    } catch (e) {
      if (e instanceof ShapeError) return [];
      throw e;
    }
    let main: string | null = null;
    const extra: string[] = [];
    for (const node of nodes) {
      const ports = node.inputPorts();
      if (ports.length) {
        main = main || ports[0];
        for (const n of ports.slice(1)) if (!extra.includes(n)) extra.push(n);
      }
    }
    return extra.length ? [main || 'input', ...extra] : [];
  }

  override checkPort(index: number, shape: Shape): Shape {
    if (index === 0) return [...shape];
    const name = this.inputPorts()[index];
    this.makeInnerNodes().forEach((node, i) => {
      const ports = node.inputPorts();
      if (ports.slice(1).includes(name)) {
        try {
          node.checkPort(ports.indexOf(name), shape);
        } catch (e) {
          if (e instanceof ShapeError) throw this.rehome(e, i);
          throw e;
        }
      }
    });
    return [...shape];
  }

  override portExamples(index: number): Shape[] {
    let name: string;
    let nodes: LayerNode[];
    try {
      const ports = this.inputPorts();
      if (index >= ports.length) return [];
      name = ports[index];
      nodes = this.makeInnerNodes();
    } catch (e) {
      if (e instanceof ShapeError) return [];
      throw e;
    }
    for (const node of nodes) {
      const ports = node.inputPorts();
      if (index === 0 && ports.length) return node.portExamples(0);
      if (index > 0 && ports.slice(1).includes(name)) return node.portExamples(ports.indexOf(name));
    }
    return [];
  }

  override outShapePorts(shapes: Shape[]): Shape {
    const names = this.inputPorts().slice(1);
    const extra: Record<string, Shape> = {};
    names.forEach((n, i) => (extra[n] = shapes[i + 1]));
    let sh = this.requireShape(shapes[0]);
    const reps = this.repeat();
    for (let r = 0; r < reps; r++) this.makeInnerNodes().forEach((node, i) => (sh = this.innerOut(i, node, sh, extra)));
    return sh;
  }

  override buildPorts(shapes: Shape[]): Built {
    return this.buildChain(this.requireShape(shapes[0]), this.repeat(), shapes.slice(1), this.inputPorts().slice(1));
  }
}
register('Repeat', RepeatNode, { category: 'block', label: 'Block (repeat)' });

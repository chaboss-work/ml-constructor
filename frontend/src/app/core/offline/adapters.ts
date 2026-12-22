/**
 * Stage 36.2 — smart adapters (mlconstructor/adapters.py, Stage 5): where a connection is pinned to a transform
 * that does not fit, propose the node to drop in between — a Flatten before a Linear.
 */
import { planGraph } from './builder';
import { tr } from './i18n';
import { prod, tuple, type PyVal } from './py';
import { ShapeError, type Shape } from './shapes';
import type { GraphSpec, Params } from './spec';
import type { LayerNode } from './layers/base';

export interface AdapterProposal {
  source_id: string;
  target_id: string;
  adapter_type: string;
  params: Params;
  reason: string;
  in_shape: number[];
  out_shape: number[];
}

type Candidate = (shape: Shape) => [string, Params, number[]] | null;

/** Collapse a rank>=2 shape — (C,H,W), (L,E), … — into a 1-D vector. */
const flattenCandidate: Candidate = (shape) => (shape.length >= 2 ? ['Flatten', {}, [prod(shape)]] : null);

const CANDIDATES: Candidate[] = [flattenCandidate];

function reason(adapterType: string, targetType: string, inShape: Shape, outShape: number[]): string {
  if (adapterType === 'Flatten')
    return tr('{target_type} expects a 1-D input, but receives {in_shape} — Flatten collapses it to a {out_shape}-feature vector', {
      target_type: targetType,
      in_shape: tuple([...inShape]),
      out_shape: outShape[0],
    });
  return tr('Insert {adapter_type} to reconcile shapes {in_shape} → {out_shape}', {
    adapter_type: adapterType,
    in_shape: tuple([...inShape]),
    out_shape: tuple(outShape as PyVal[]),
  });
}

function firstFixingAdapter(srcShape: Shape, target: LayerNode): [string, Params, number[]] | null {
  for (const candidate of CANDIDATES) {
    const res = candidate(srcShape);
    if (res === null) continue;
    try {
      target.outShape(res[2]);
    } catch (e) {
      if (e instanceof ShapeError) continue;
      throw e;
    }
    return res;
  }
  return null;
}

/** For every single-input edge whose target cannot take the source's shape, an adapter node that fixes it. */
export function suggestForGraph(spec: GraphSpec): AdapterProposal[] {
  const plan = planGraph(spec, true);
  const proposals: AdapterProposal[] = [];
  for (const exc of plan.errors) {
    if (!exc.edge) continue;
    const [src, dst] = exc.edge;
    const node = plan.nodes.get(dst);
    if (node === undefined || node.isMerge || node.inputPorts().length || !plan.out_shapes.has(src)) continue;
    const inSh = plan.out_shapes.get(src)!;
    const found = firstFixingAdapter(inSh, node);
    if (found === null) continue;
    const [atype, params, adapted] = found;
    proposals.push({
      source_id: src,
      target_id: dst,
      adapter_type: atype,
      params,
      reason: reason(atype, node.typeName, inSh, adapted),
      in_shape: [...inSh],
      out_shape: adapted,
    });
  }
  return proposals;
}

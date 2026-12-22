/**
 * Stage 36.2 — the layer types the editor's own checks know (mlconstructor/registry.py).
 *
 * Every layer of the backend has a type here. Most work out their shapes and weights exactly as the backend
 * does; a few big generative blocks (a U-Net, a VAE, FLUX's blocks…) are "worked out in Colab": the editor
 * cannot size them without the server, and says so instead of guessing (see rare.ts).
 */
import { tr } from '../i18n';
import { PyError, repr } from '../py';
import type { LayerClass } from './base';

export const LAYER_REGISTRY = new Map<string, LayerClass>();

export function register(typeName: string, cls: LayerClass, info: Partial<Pick<LayerClass, 'category' | 'label' | 'needsInput' | 'isMerge' | 'ports'>> = {}): LayerClass {
  if (LAYER_REGISTRY.has(typeName)) throw new Error(`duplicate layer type registered: ${repr(typeName)}`);
  const c = cls as unknown as Record<string, unknown>;
  c['typeName'] = typeName;
  for (const [k, v] of Object.entries(info)) c[k] = v;
  LAYER_REGISTRY.set(typeName, cls);
  return cls;
}

/** get_layer_cls: an unknown type raises a KeyError with the backend's words. */
export function getLayerCls(typeName: string): LayerClass {
  const cls = LAYER_REGISTRY.get(typeName);
  if (cls) return cls;
  const known = [...LAYER_REGISTRY.keys()].sort().join(', ') || '(none loaded)';
  throw new PyError('KeyError', repr(tr('unknown layer type {type_name!r}; known: {known}', { type_name: typeName, known })));
}

/** The message a KeyError carries (str(KeyError) repr-quotes it; args[0] is the text). */
export function keyErrorText(e: PyError): string {
  const m = /^'(.*)'$/s.exec(e.message) ?? /^"(.*)"$/s.exec(e.message);
  return m ? m[1].replace(/\\'/g, "'").replace(/\\\\/g, '\\') : e.message;
}

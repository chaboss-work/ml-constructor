/**
 * Stage 36.2 — every layer type the editor's own checks know: importing this file registers them all.
 */
import './basic';
import './conv';
import './norm';
import './sequence';
import './block';
import './llm';
import './formula';
import './gen';
import './rare';
import './growing';

export { LAYER_REGISTRY, getLayerCls } from './registry';

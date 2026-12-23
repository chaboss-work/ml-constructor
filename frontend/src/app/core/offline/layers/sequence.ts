/**
 * Stage 36.2 — embeddings, recurrent layers and attention (mlconstructor/layers/sequence.py, attention.py).
 */
import * as fx from '../fx';
import { N_, tr } from '../i18n';
import { PyError, mod } from '../py';
import { ShapeError, type Shape } from '../shapes';
import { LayerNode, torchDims, torchDropout, type Built } from './base';
import { register } from './registry';

export class EmbeddingNode extends LayerNode {
  outShape(inShape: Shape | null): Shape {
    const [length] = this.requireShape(inShape, 1, N_('(L,) token indices'));
    return [length, this.pInt('embedding_dim', 32)];
  }
  build(inShape: Shape | null): Built {
    this.requireShape(inShape, 1, N_('(L,) token indices'));
    const n = this.pInt('num_embeddings', 1000);
    const d = this.pInt('embedding_dim', 32);
    torchDims([n, d]);
    return { params: n * d, table: [n, d] };
  }
}
register('Embedding', EmbeddingNode, { category: 'sequence', label: 'Embedding' });

const GATES: Readonly<Record<string, number>> = { RNN: 1, LSTM: 4, GRU: 3 };

class RecurrentNode extends LayerNode {
  geom(inShape: Shape | null): [number, number, number, number, boolean] {
    const [length, feat] = this.requireShape(inShape, 2, '(L, input_size)');
    return [length, feat, this.pInt('hidden_size', 64), this.pInt('num_layers', 1), this.pBool('return_sequence', false)];
  }
  outShape(inShape: Shape | null): Shape {
    const [length, , hidden, , ret] = this.geom(inShape);
    return ret ? [length, hidden] : [hidden];
  }
  makeRnn(): void {}
  build(inShape: Shape | null): Built {
    const [, feat, hidden, layers] = this.geom(inShape);
    this.makeRnn();
    if (hidden <= 0) throw new PyError('ValueError', 'hidden_size must be greater than zero');
    if (layers <= 0) throw new PyError('ValueError', 'num_layers must be greater than zero');
    const gate = GATES[this.typeName];
    let params = 0;
    for (let k = 0; k < layers; k++) params += gate * hidden * ((k === 0 ? feat : hidden) + hidden + 2);
    return { params };
  }
}

class RNNNode extends RecurrentNode {
  override makeRnn(): void {
    const nl = this.pStr('nonlinearity', 'tanh');
    if (nl !== 'tanh' && nl !== 'relu')
      throw new ShapeError(tr("RNN {id!r}: nonlinearity must be 'tanh' or 'relu', got {nl!r}", { id: this.id, nl }), {
        code: 'param_choice',
        param: 'nonlinearity',
        fixes: [fx.setParam(this.id, 'nonlinearity', 'tanh'), fx.setParam(this.id, 'nonlinearity', 'relu')],
      });
  }
}
register('RNN', RNNNode, { category: 'sequence', label: 'RNN' });
register('LSTM', class extends RecurrentNode {}, { category: 'sequence', label: 'LSTM' });
register('GRU', class extends RecurrentNode {}, { category: 'sequence', label: 'GRU' });

// --------------------------------------------------------------------------- //
// attention
// --------------------------------------------------------------------------- //
class MultiheadAttentionNode extends LayerNode {
  check(inShape: Shape | null): [number, number, number] {
    const [length, embed] = this.requireShape(inShape, 2, '(L, embed_dim)');
    const heads = this.pInt('num_heads', 4);
    if (mod(embed, heads) !== 0)
      throw new ShapeError(
        tr('MultiheadAttention “{id}”: its vectors of {embed} numbers (embed_dim) do not split into {heads} equal heads (num_heads)', {
          id: this.id,
          embed,
          heads,
        }),
        { code: 'not_divisible', param: 'num_heads', fixes: fx.divisorFixes(this.id, 'num_heads', embed, heads, ['number', N_(' per head')]) },
      );
    return [length, embed, heads];
  }
  outShape(inShape: Shape | null): Shape {
    const [length, embed] = this.check(inShape);
    return [length, embed];
  }
  build(inShape: Shape | null): Built {
    const [, embed] = this.check(inShape);
    this.pFloat('dropout', 0);
    torchDims([3 * embed, embed]);
    return { params: 4 * embed * embed + 4 * embed };
  }
}
register('MultiheadAttention', MultiheadAttentionNode, { category: 'attention', label: 'MultiheadAttention' });

class TransformerEncoderLayerNode extends LayerNode {
  check(inShape: Shape | null): [number, number, number, string] {
    const [length, dmodel] = this.requireShape(inShape, 2, '(L, d_model)');
    const heads = this.pInt('nhead', 4);
    if (mod(dmodel, heads) !== 0)
      throw new ShapeError(
        tr('TransformerEncoderLayer “{id}”: its vectors of {dmodel} numbers (d_model) do not split into {heads} equal heads (nhead)', {
          id: this.id,
          dmodel,
          heads,
        }),
        { code: 'not_divisible', param: 'nhead', fixes: fx.divisorFixes(this.id, 'nhead', dmodel, heads, ['number', N_(' per head')]) },
      );
    const act = this.pStr('activation', 'relu');
    if (act !== 'relu' && act !== 'gelu')
      throw new ShapeError(tr("TransformerEncoderLayer {id!r}: activation must be 'relu' or 'gelu', got {act!r}", { id: this.id, act }), {
        code: 'param_choice',
        param: 'activation',
        fixes: [fx.setParam(this.id, 'activation', 'relu'), fx.setParam(this.id, 'activation', 'gelu')],
      });
    return [length, dmodel, heads, act];
  }
  outShape(inShape: Shape | null): Shape {
    const [length, dmodel] = this.check(inShape);
    return [length, dmodel];
  }
  build(inShape: Shape | null): Built {
    const [, d] = this.check(inShape);
    const ff = this.pInt('dim_feedforward', 256);
    torchDropout(this.pFloat('dropout', 0.1));
    torchDims([ff, d]);
    return { params: 4 * d * d + 4 * d + d * ff + ff + ff * d + d + 4 * d };
  }
}
register('TransformerEncoderLayer', TransformerEncoderLayerNode, { category: 'attention', label: 'TransformerEncoderLayer' });

class PositionalEncodingNode extends LayerNode {
  outShape(inShape: Shape | null): Shape {
    return this.requireShape(inShape, 2, '(L, embed_dim)');
  }
  build(inShape: Shape | null): Built {
    this.requireShape(inShape, 2, '(L, embed_dim)');
    this.pInt('max_len', 512);
    torchDropout(this.pFloat('dropout', 0));
    return { params: 0 };
  }
}
register('PositionalEncoding', PositionalEncodingNode, { category: 'attention', label: 'PositionalEncoding' });

"""Your own text for a language model (Stage 18): a vocabulary, training windows and
generation.

The simplest honest tokenizer: every character is a token. A text becomes training
rows of ``L`` characters, each labelled with the character that follows — exactly
what a GPT learns, at the character level. After training, :func:`generate_text`
continues a prompt one character at a time.

Stage 29 — a BPE vocabulary learned from the text itself (:func:`bpe_learn`, no
outside service): words and pieces of words become tokens, so a window of ``L``
tokens holds several times more text. The text is cut into words first (a word keeps
the space before it), and pairs of neighbouring tokens are merged only inside a word.

The windows are cut inside **blocks** of the text, and each row carries its block
as a group: the split into training / validation / test then keeps a block whole,
so no held-out row has a near-copy (its neighbour window) among the training rows.

Self-contained on purpose (torch only): the PyTorch export copies these functions
verbatim, so an exported ``model.py`` builds the same rows and writes the same way.
"""

import heapq
import re
from collections import Counter, defaultdict

import torch

#: The token rare characters share when the network's vocabulary is too small.
UNKNOWN = "�"


def text_vocab(text, size):
    """The text's characters, most frequent first (ties by code point), as at most
    `size` tokens: if the text has more characters, the rarest share one UNKNOWN
    token (the last)."""
    counts = Counter(text)
    chars = sorted(counts, key=lambda c: (-counts[c], ord(c)))
    if len(chars) > size:
        chars = chars[: size - 1] + [UNKNOWN]
    return chars


#: Stage 29 — the pieces a text is cut into before BPE: a word (letters, with the space
#: before it), a number, a run of signs, or spaces; every character falls in one piece.
PIECE = re.compile(r" ?[^\W\d_]+| ?\d+| ?(?:[^\w\s]|_)+|\s+(?!\S)|\s+")


def text_pieces(text):
    """The text's pieces (see PIECE); a very long one (a line of dots, a run of spaces) is
    cut every 64 characters, so learning and encoding stay quick."""
    return [w[i:i + 64] for w in PIECE.findall(text) for i in range(0, len(w), 64)]


def bpe_learn(text, size):
    """A BPE vocabulary learned from the text (Stage 29): its characters first (as
    text_vocab gives them), then — inside words, never across them — the most frequent
    pair of neighbouring tokens becomes a new token, again and again, until there are
    `size` tokens or no pair occurs twice (ties: the pair of smaller ids). Returns
    (vocab, merges): merges[r] is the pair of ids whose merge made token len(base) + r."""
    vocab = text_vocab(text, size)
    if len(vocab) >= size or UNKNOWN in vocab:
        return vocab, []
    index = {c: i for i, c in enumerate(vocab)}
    counted = Counter(text_pieces(text))
    words = [[index[c] for c in w] for w in counted]
    freq = list(counted.values())
    pairs = Counter()
    where = defaultdict(set)
    for w, seq in enumerate(words):
        for p in zip(seq, seq[1:]):
            pairs[p] += freq[w]
            where[p].add(w)
    heap = [(-n, p) for p, n in pairs.items()]
    heapq.heapify(heap)
    merges = []
    while len(vocab) < size and heap:
        n, p = heapq.heappop(heap)
        if pairs.get(p, 0) != -n:  # an old count: the pair's current one is further down the heap
            continue
        if -n < 2:
            break
        new = len(vocab)
        vocab.append(vocab[p[0]] + vocab[p[1]])
        merges.append(p)
        changed = set()
        for w in where.pop(p, ()):
            seq, f = words[w], freq[w]
            for q in zip(seq, seq[1:]):
                pairs[q] -= f
                changed.add(q)
            out, i = [], 0
            while i < len(seq):
                if i + 1 < len(seq) and seq[i] == p[0] and seq[i + 1] == p[1]:
                    out.append(new)
                    i += 2
                else:
                    out.append(seq[i])
                    i += 1
            words[w] = out
            for q in zip(out, out[1:]):
                pairs[q] += f
                changed.add(q)
                where[q].add(w)
        for q in changed:
            if pairs.get(q, 0) > 0:
                heapq.heappush(heap, (-pairs[q], q))
            else:
                pairs.pop(q, None)
    return vocab, merges


def bpe_cut(vocab, merges, size):
    """The first `size` tokens of a learned BPE vocabulary (its first merges), or None
    when `size` cannot hold even its characters."""
    first = len(vocab) - len(merges)
    if size < first:
        return None
    return vocab[:size], merges[: max(0, size - first)]


def text_tokens(text, size, tokenizer="char", bpe_size=0, cache=None):
    """The vocabulary and merges for at most `size` tokens (the network's): characters
    (Stage 18), or BPE pieces learned from the text up to `bpe_size` (Stage 29) — of
    which the network takes the first `size`. `cache` (a dict) keeps the learning."""
    if tokenizer == "bpe" and bpe_size > 0:
        key = ("bpe", int(bpe_size), len(text), hash(text))
        learned = cache.get(key) if cache is not None else None
        if learned is None:
            learned = bpe_learn(text, int(bpe_size))
            if cache is not None:
                cache[key] = learned
        cut = bpe_cut(learned[0], learned[1], size)
        if cut is not None:
            return cut
    return text_vocab(text, size), []


def encode_text(text, vocab, merges=()):
    """Text -> token ids. Characters: each one its token (outside the vocabulary ->
    UNKNOWN, else 0). BPE (Stage 29): every word's characters, then its pairs merged in
    the order they were learned."""
    first = len(vocab) - len(merges)
    index = {c: i for i, c in enumerate(vocab[:first])}
    fallback = index.get(UNKNOWN, 0)
    if not merges:
        return [index.get(c, fallback) for c in text]
    rank = {tuple(p): r for r, p in enumerate(merges)}
    known = {}
    out = []
    for word in text_pieces(text):
        ids = known.get(word)
        if ids is None:
            ids = [index.get(c, fallback) for c in word]
            while len(ids) > 1:
                ranks = [rank.get((a, b)) for a, b in zip(ids, ids[1:])]
                best = min((r for r in ranks if r is not None), default=None)
                if best is None:
                    break
                a, b = merges[best]
                merged, i = [], 0
                while i < len(ids):
                    if i + 1 < len(ids) and ids[i] == a and ids[i + 1] == b:
                        merged.append(first + best)
                        i += 2
                    else:
                        merged.append(ids[i])
                        i += 1
                ids = merged
            known[word] = ids
        out.extend(ids)
    return out


def text_ids(text, size, tokenizer="char", bpe_size=0, cache=None):
    """The text as tokens: (vocab, merges, ids as a tensor) — see text_tokens. `cache`
    (a dict) keeps them for the next call on the same text."""
    key = ("ids", tokenizer, int(bpe_size), int(size), len(text), hash(text))
    hit = cache.get(key) if cache is not None else None
    if hit is not None:
        return hit
    vocab, merges = text_tokens(text, size, tokenizer, bpe_size, cache)
    out = (vocab, merges, torch.tensor(encode_text(text, vocab, merges), dtype=torch.long))
    if cache is not None:
        cache[key] = out
    return out


def decode_text(ids, vocab):
    return "".join(vocab[int(i)] if 0 <= int(i) < len(vocab) else UNKNOWN for i in ids)


def text_block(n_chars, length):
    """How long a block of the text is: about a twentieth of it, between 2 and 32
    windows long."""
    return max(2 * (length + 1), min(32 * (length + 1), n_chars // 20))


def text_windows(text, length, vocab_size, samples, seed, tokenizer="char", bpe_size=0, cache=None):
    """Rows for next-token training: X = `length` tokens (as float token ids), y = the
    token after each of them (the window shifted by one: a GPT learns at every
    position; a model that scores only the last position uses the last), groups = the
    block each row comes from. At most `samples` rows, a random choice (fixed by
    `seed`) kept in text order. Tokens: characters, or BPE pieces (Stage 29)."""
    ids = text_ids(text, vocab_size, tokenizer, bpe_size, cache)[2]
    block = text_block(len(ids), length)
    n_blocks = len(ids) // block
    per_block = block - length  # windows that stay inside their block (and keep their label there)
    starts = (torch.arange(n_blocks)[:, None] * block + torch.arange(per_block)[None, :]).reshape(-1)
    groups = torch.arange(n_blocks)[:, None].expand(n_blocks, per_block).reshape(-1)
    if starts.numel() > samples:
        g = torch.Generator().manual_seed(int(seed))
        keep = torch.randperm(starts.numel(), generator=g)[:samples].sort().values
        starts, groups = starts[keep], groups[keep]
    X = ids[starts[:, None] + torch.arange(length)[None, :]]
    y = ids[starts[:, None] + 1 + torch.arange(length)[None, :]]
    return X.float(), y, groups


def pick_token(logits, temperature=0.8, top_k=0, top_p=1.0, g=None):
    """One token from its scores (Stage 29): temperature 0 = always the most likely;
    else drawn from the softmax of scores / temperature — only among the `top_k` most
    likely (0 = all) and the fewest most likely whose chances add up to `top_p` (1 = all)."""
    if temperature <= 0:
        return int(logits.argmax())
    scores = logits.float() / float(temperature)
    if 0 < int(top_k) < scores.numel():
        cut = torch.topk(scores, int(top_k)).values[-1]
        scores = scores.masked_fill(scores < cut, float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    if float(top_p) < 1.0:
        order = torch.argsort(probs, descending=True)
        before = torch.cumsum(probs[order], dim=0) - probs[order]  # the chances of the more likely ones
        drop = order[before >= float(top_p)]
        probs[drop] = 0.0
        probs = probs / probs.sum()
    return int(torch.multinomial(probs, 1, generator=g))


def generate_text(model, vocab, context, prompt, steps, temperature=0.8, seed=0, merges=(), top_k=0, top_p=1.0):
    """Continue `prompt` by `steps` tokens: the model reads the last `context` tokens,
    scores every token, and one is picked (see pick_token). Returns the continuation
    only."""
    g = torch.Generator().manual_seed(int(seed))
    pad = encode_text(" ", vocab, merges)[0] if " " in vocab else 0
    ids = encode_text(prompt, vocab, merges)
    out = []
    model.eval()
    with torch.no_grad():
        for _ in range(int(steps)):
            window = ids[-context:] or [pad]
            try:  # a GPT reads a short prompt as it is ...
                logits = model(torch.tensor([window], dtype=torch.float32))[0]
            except RuntimeError:  # ... a network fixed to `context` tokens gets it padded with spaces
                window = ([pad] * context + window)[-context:]
                logits = model(torch.tensor([window], dtype=torch.float32))[0]
            if logits.dim() == 2:  # scores at every position: the next character is the last one's
                logits = logits[-1]
            logits = logits[: len(vocab)]  # only real tokens
            nxt = pick_token(logits, temperature, top_k, top_p, g)
            ids.append(nxt)
            out.append(nxt)
    return decode_text(out, vocab)

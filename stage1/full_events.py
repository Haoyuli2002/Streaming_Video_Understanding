"""Full-duration, single-view Stage 1. No truncation, no temporal pooling."""
import random
import math
from collections import Counter

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def event_batches(keys, epochs, seed, ebs=32):
    """Shuffle by epoch, carry the remainder and flush the last partial step."""
    if len(set(keys)) != len(keys) or not keys or min(epochs, ebs) < 1:
        raise ValueError("Invalid events or schedule")
    stream = []
    for epoch in range(epochs):
        order = list(keys)
        random.Random(seed + epoch).shuffle(order)
        stream.extend(order)
    assert set(Counter(stream).values()) == {epochs}
    return [stream[i:i + ebs] for i in range(0, len(stream), ebs)]


def microbatches(keys, visual, text, *, cap=98304, text_cap=1840, bs=8):
    """Limit total visual tokens and right-padded LM length, without changing step membership."""
    group, used = [], 0
    for k in sorted(keys, key=lambda x: (text[x], visual[x])):
        if group and (len(group) >= bs or used + visual[k] > cap or (len(group)+1) * text[k] > text_cap):
            yield group
            group, used = [], 0
        group.append(k)
        used += visual[k]
    if group:
        yield group


def _attend(attn, q, visual, sizes):
    # Project all tokens together. Separate attention calls prevent cross-event leakage.
    keys = attn.split(attn.key(visual)).split(sizes, dim=-2)
    values = attn.split(attn.value(visual)).split(sizes, dim=-2)
    return torch.cat([F.scaled_dot_product_attention(qi, k[None], v[None])
                      for qi, k, v in zip(q.split(1), keys, values, strict=True)])


def _long_read(enc, attn, q, tokens, block):
    """Recompute K,V and the adapter one block at a time for very long singletons."""
    def part(query, frames):
        v = enc.vision_layernorm(enc.adapter(frames))
        return attn.part(query, v[None])
    result = None
    for chunk in tokens.split(block):
        if torch.is_grad_enabled():
            mean, z = checkpoint(part, q, chunk, use_reentrant=False, preserve_rng_state=False)
        else:
            mean, z = part(q, chunk)
        if result is None:
            result, total = mean, z
        else:
            new = torch.logaddexp(total, z)
            result = result * (total-new).exp() + mean * (z-new).exp()
            total = new
    return result


def packed_encoder(enc, events, *, cap=98304, block=8192):
    """Same weights and operations as Compressor.batch without rectangular visual padding."""
    if enc.temporal_pe or enc.dropout.p or not events:
        raise ValueError("Packed path needs nonempty events, no dropout and no temporal PE")
    sizes = [math.prod(x.shape[:-1]) for x in events]
    long = sum(sizes) > cap
    if not min(sizes) or (long and len(events) != 1):
        raise ValueError("Over-budget inputs must be processed as single events")
    device = enc.queries.device
    parts = [e.reshape(-1, e.shape[-1]).to(device, non_blocking=True) for e in events]
    tokens = parts[0] if len(parts) == 1 else torch.cat(parts)
    del parts
    if not torch.is_autocast_enabled(device.type):
        tokens = tokens.float()
    if not long:
        visual = enc.vision_layernorm(enc.adapter(tokens))
    x = enc.norm(enc.queries).expand(len(events), -1, -1)
    for layer in enc.layers:
        x = layer.attention(x, x, x.size(-2))
        a = layer.cross
        if a is not None:
            q = a.split(a.query(x))
            if long:
                out = _long_read(enc, a, q, tokens, block)
            elif torch.is_grad_enabled() and sum(sizes) > 65536:
                out = checkpoint(_attend, a, q, visual, sizes, use_reentrant=False, preserve_rng_state=False)
            else:
                out = _attend(a, q, visual, sizes)
            x = a.norm(x + a.dense(out.transpose(-3, -2).flatten(-2)))
        x = layer.norm(x + layer.down(F.gelu(layer.up(x))))
    return x

"""Greedy decoding from projected visual prefixes, without caption inputs."""
import torch
import torch.nn.functional as F

MAX_NEW_TOKENS = 192


def next_token(frozen, hidden):
    # The split checkpoint ties the head to the embedding table. Avoid a full
    # FP32 copy of the vocabulary matrix on machines with unified memory.
    weight = frozen.head.weight
    if frozen.cpu_fallback:
        logits = torch.cat([F.linear(hidden.float(), w.float()).to(hidden.dtype)
                            for w in weight.split(16384)], dim=-1)
    else:
        logits = F.linear(hidden, weight)
    if not torch.isfinite(logits).all():
        raise FloatingPointError("Nonfinite generation logits")
    return logits.argmax(-1)


@torch.no_grad()
def generate_captions(frozen, prefixes, max_new_tokens=MAX_NEW_TOKENS, progress=None):
    """Reuse the training prompt and a fresh causal cache for this batch only."""
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be positive")
    count = len(prefixes)
    embed = frozen.text.embed_tokens
    inputs = torch.cat([
        embed(frozen.before).expand(count, -1, -1),
        prefixes.to(frozen.before.device).to(frozen.dtype),
        embed(frozen.after).expand(count, -1, -1),
    ], dim=1)
    cache = None
    ids = [[] for _ in range(count)]
    done = [False] * count
    for step in range(max_new_tokens):
        out = frozen.text(inputs_embeds=inputs, past_key_values=cache, use_cache=True)
        cache = out.past_key_values
        if cache is None:
            raise RuntimeError("Decoder did not return a generation cache")
        nxt = next_token(frozen, out.last_hidden_state[:, -1])
        for i, t in enumerate(nxt.tolist()):
            if not done[i]:
                if t == frozen.eos:
                    done[i] = True
                else:
                    ids[i].append(t)
        if progress and (step == 0 or (step+1) % 16 == 0 or all(done)):
            progress(step+1, sum(done))
        if all(done):
            break
        inputs = embed(nxt[:, None])
    return [dict(generated_caption=frozen.tokenizer.decode(seq, skip_special_tokens=True),
                 generated_tokens=len(seq), finish_reason="eos" if end else "length")
            for seq, end in zip(ids, done, strict=True)]


def mps_decoder(frozen):
    """Native BF16 linear layers, independent of the CPU training forward overrides."""
    from types import SimpleNamespace
    from accelerate import init_empty_weights
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel

    if frozen.head is not frozen.text.embed_tokens:
        raise ValueError("Observe100 requires the tied Qwen split checkpoint")
    with init_empty_weights():
        text = Qwen3_5TextModel(frozen.text.config)
    # Share the memory-mapped host weights until each parameter moves to Metal.
    # Retain the original CPU module for recovery if a transfer fails mid-layer.
    text.load_state_dict(frozen.text.state_dict(), strict=True, assign=True)
    text.requires_grad_(False).eval().to("mps")
    torch.mps.synchronize()
    return SimpleNamespace(text=text, head=text.embed_tokens, cpu_fallback=False,
                           before=frozen.before.to("mps"), after=frozen.after.to("mps"),
                           dtype=frozen.dtype, eos=frozen.eos, tokenizer=frozen.tokenizer)


def release_mps():
    import gc
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def choose_decoder(frozen, device):
    if device == "mps" and getattr(frozen.before, "device", torch.device("cpu")).type == "mps":
        return frozen  # Reuse the NTP decoder without a second copy of the tied vocabulary.
    if device == "cpu" or (device == "auto" and not torch.backends.mps.is_available()):
        return frozen
    try:
        # Keep space for attention, recurrent state, logits and temporary buffers.
        weights = sum(p.numel()*p.element_size() for p in frozen.text.parameters())
        free = torch.mps.recommended_max_memory() - torch.mps.driver_allocated_memory()
        if free < weights + 2 * 1024**3:
            raise RuntimeError("Insufficient recommended MPS working set for weights and cache")
        return mps_decoder(frozen)
    except RuntimeError as err:
        if device != "auto":
            raise
        print(f"MPS decoder load failed, using CPU: {err}", flush=True)
    release_mps()
    return frozen


@torch.no_grad()
def decode_batches(frozen, pending, read_prefix, cap, device, progress):
    """Prefix length is constant, independent of original video duration."""
    if not pending:
        return
    initial_cap = cap
    decoder = choose_decoder(frozen, device)
    while pending:
        ids = pending[:cap]
        backend = "mps" if decoder is not frozen else "cpu"
        if hasattr(decoder, "head"):
            backend = decoder.head.weight.device.type
        if device == "mps" and backend != "mps":
            raise RuntimeError("Generation requested MPS but the decoder is on another device")
        info = dict(event=ids[0], events=ids, microbatch=len(ids),
                    generation_device=backend, remaining=len(pending))
        if backend == "mps":
            info["mps_driver_GiB"] = round(torch.mps.driver_allocated_memory()/2**30, 3)
        progress(**info)
        prefixes = torch.stack([read_prefix(k) for k in ids])
        try:
            captions = generate_captions(decoder, prefixes, progress=lambda n, done:
                progress(**info, decode_step=n, finished_in_batch=done))
        except (RuntimeError, FloatingPointError) as err:
            oom = isinstance(err, torch.OutOfMemoryError) or "out of memory" in str(err).lower()
            if len(ids) > 1 and (oom or isinstance(err, FloatingPointError)):
                cap = max(1, len(ids)//2)
                print(f"Retrying generation with BS <= {cap}: {err}", flush=True)
            elif backend == "mps" and device == "auto":
                decoder = frozen
                cap = initial_cap
                print(f"Retrying unfinished generation on CPU: {err}", flush=True)
            else:
                raise
        else:
            yield [(k, dict(**caption, generation_device=backend))
                   for k, caption in zip(ids, captions, strict=True)]
            pending = pending[len(ids):]
            continue
        release_mps()

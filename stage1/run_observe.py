"""Local MPS training on Observe100, then full validation and held-out test."""
import argparse
from collections import Counter
import fcntl
import gc
import json
import math
from pathlib import Path
import random
import time

import torch

from curves import render
from generation import decode_batches, release_mps, MAX_NEW_TOKENS
from backbone import FrozenQwen
from compressor import Stage1, encoder_checkpoint_options
from local_batch import models, frozen_model, losses, caption_prefixes, Memory, MPSStats
from observe import examples
from train import (CONFIG, TRAIN, add_visual_layernorm_argument, digest, gradient_norm, lr_at,
                   restore, save, select_visual_layernorm, warmup_updates)


def write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def append(path, obj):
    with path.open("a") as f:
        f.write(json.dumps(obj, allow_nan=False) + "\n")


def key(e):
    return f"{e.uid}/{e.index}"


def duration(e):
    return e.end - e.start


def caption_summary(rows):
    counts = Counter(r["generated_caption"].strip() for r in rows)
    return dict(events=len(rows), unique_captions=len(counts),
                most_frequent_count=max(counts.values()),
                mean_ntp_loss=sum(r["ntp_loss"] for r in rows)/len(rows))


def dataset(data, subset=None):
    """Optional UID manifest selects whole videos. Omitting validation disables all probes."""
    parts = {}
    seen = set()
    if subset is not None and set(subset) not in ({"train","test"}, {"train","validation","test"}):
        raise ValueError("Subset must contain train and test, optionally validation")
    for split, expected in (("train", 80), ("validation", 10), ("test", 10)):
        if subset is not None and split not in subset:
            continue
        es = list(examples(data / "events.jsonl.gz", data / "split.csv", data / "media", split))
        if subset is not None:
            ids = subset[split]
            if not isinstance(ids, list) or not ids or len(ids) != len(set(ids)):
                raise ValueError(f"Expected unique video IDs for {split}")
            es = [e for e in es if e.uid in ids]
            if {e.uid for e in es} != set(ids):
                raise ValueError(f"Unknown video IDs or wrong split for {split}")
            expected = len(ids)
        parents = {e.video.parent for e in es}
        if (len({e.video for e in es}) != expected or seen & parents
                or len(set(map(key, es))) != len(es) or any(not e.video.is_file() for e in es)):
            raise ValueError(f"Check media, split overlap or labels in {split}")
        seen |= parents
        parts[split] = es
    return parts


def epoch_batches(training, batch_size, ga, epochs):
    """Reproducible across resume. Never combine partial batches across epochs."""
    ebs = batch_size * ga
    for epoch in range(epochs):
        order = list(training)
        random.Random(TRAIN["seed"] + epoch).shuffle(order)
        for i in range(0, len(order), 16):
            order[i:i+16] = sorted(order[i:i+16], key=duration)
        for i in range(0, len(order), ebs):
            batch = order[i:i+ebs]
            yield epoch, batch


def microbatches(batch, cap, tokens, nominal=4):
    # Bound padded visual and text work. Keep whole Observes even for single long events.
    # Split each nominal group independently so GA preserves the baseline event order.
    if len(batch) > nominal:
        for i in range(0, len(batch), nominal):
            yield from microbatches(batch[i:i+nominal], cap, tokens, nominal)
        return
    todo = sorted(batch, key=duration)
    while todo:
        n = min(cap, len(todo))
        while n > 1 and (duration(todo[n-1]) * n > 124 or max(tokens[key(e)] for e in todo[:n]) * n > 640):
            n -= 1
        yield todo[:n]
        todo = todo[n:]


def eval_batches(events, cap, tokens):
    """Pack similarly sized events. A single long event is never truncated."""
    if cap not in (1, 2, 4, 8):
        raise ValueError("Invalid evaluation batch size")
    pending = sorted(events, key=lambda e: (duration(e), tokens[key(e)]))
    i = 0
    while i < len(pending):
        n = cap
        while n > 1 and (i+n > len(pending) or n*duration(pending[i+n-1]) > 124
                         or n*max(tokens[key(e)] for e in pending[i:i+n]) > 1024):
            n //= 2
        yield pending[i:i+n]
        i += n


def save_rows(path, results, keys):
    tmp = path.with_suffix(".jsonl.tmp")
    tmp.write_text("".join(json.dumps(results[k], allow_nan=False, ensure_ascii=False)+"\n"
                           for k in keys if k in results))
    tmp.replace(path)


def score_test_batch(net, frozen, batch):
    features = [frozen.encode(e, 2) for e in batch]
    prefixes = caption_prefixes(net, features).to(frozen.dtype)
    del features
    scores = frozen.batch_caption_loss(prefixes, [e.caption for e in batch]).tolist()
    return scores, prefixes.cpu()


def prefix_file(directory, event_id):
    return directory / (event_id.replace("/", "_") + ".pt")


def generate_test(frozen, rows, directory, path, cap, device, progress):
    """Reuse completed generations, never feed target captions to the decoder."""
    by_id = {r["event"]: r for r in rows}
    results = {}
    if path.exists():
        for line in path.read_text().splitlines(keepends=True):
            if not line.endswith("\n"):
                break
            row = json.loads(line)
            k = row["event"]
            if k not in by_id or k in results:
                raise ValueError(f"Unexpected Test event: {k}")
            if (all(row.get(field) == value for field, value in by_id[k].items())
                    and (device == "auto" or row.get("generation_device", "cpu") == device)
                    and isinstance(row.get("generated_caption"), str)
                    and row.get("finish_reason") in ("length", "eos")):
                results[k] = row

    def read_prefix(k):
        return torch.load(prefix_file(directory, k), weights_only=True, map_location="cpu")

    pending = [k for k in by_id if k not in results]
    def report(**info):
        progress(completed=len(results), count=len(rows), **info)
    for batch in decode_batches(frozen, pending, read_prefix, cap, device, report):
        for k, caption in batch:
            results[k] = {**by_id[k], **caption}
        save_rows(path, results, by_id)
    return [results[k] for k in by_id]


@torch.no_grad()
def evaluate_split(net, frozen, events, path, cap, progress, *, prefix_dir=None):
    """Resume by event ID, including old single-event runs. Persist in dataset order."""
    by_id = {key(e): e for e in events}
    results = {}
    if path.exists():
        for line in path.read_text().splitlines(keepends=True):
            if not line.endswith("\n"):
                break  # interrupted write from the old sequential evaluator
            row = json.loads(line)
            k = row["event"]
            e = by_id.get(k)
            if (e is None or k in results or (row["start"], row["end"]) != (e.start, e.end)
                    or not math.isfinite(row["caption_ce"]) or row["targets"] < 1):
                raise ValueError(f"{path.name} evaluation does not match labels: {k}")
            results[k] = row

    if prefix_dir is not None:
        prefix_dir.mkdir(exist_ok=True)
        ntp_device = getattr(frozen.before, "device", torch.device("cpu")).type
        results = {k: row for k, row in results.items()
                   if row.get("gt_caption") == by_id[k].caption
                   and row.get("ntp_device", "cpu") == ntp_device
                   and row.get("ntp_loss") == row["caption_ce"]
                   and prefix_file(prefix_dir, k).is_file()}
    pending = [e for e in events if key(e) not in results]
    targets = {key(e): len(frozen.ids(e.caption))+1 for e in pending}
    prefix = len(frozen.before) + CONFIG["memory"]["num_queries"] + len(frozen.after)
    tokens = {k: prefix+n-1 for k, n in targets.items()}
    batches = eval_batches(pending, cap, tokens)
    while batch := next(batches, None):
        info = dict(completed=len(results), count=len(events), event=key(batch[0]),
                    events=list(map(key, batch)), microbatch=len(batch))
        progress(**info)
        try:
            if prefix_dir is not None:
                scores, prefixes = score_test_batch(net, frozen, batch)
            else:
                scores = losses(net, frozen, [frozen.encode(e, 2) for e in batch],
                                [e.caption for e in batch]).tolist()
            if not all(map(math.isfinite, scores)):
                raise FloatingPointError("Nonfinite evaluation loss")
        except (RuntimeError, FloatingPointError) as err:
            if len(batch) == 1 or not (isinstance(err, (torch.OutOfMemoryError, FloatingPointError))
                                       or "out of memory" in str(err).lower()):
                raise
            cap = len(batch)//2
            print(f"{path.stem}: retrying with eval BS <= {cap}: {err}", flush=True)
        else:
            for i, (e, ce) in enumerate(zip(batch, scores, strict=True)):
                results[key(e)] = dict(event=key(e), start=e.start, end=e.end,
                                       caption_ce=ce, targets=targets[key(e)])
                if prefix_dir is not None:
                    results[key(e)].update(video=e.video.name, gt_caption=e.caption, ntp_loss=ce,
                                           ntp_device=ntp_device)
                    target = prefix_file(prefix_dir, key(e))
                    tmp = target.with_suffix(".tmp")
                    torch.save(prefixes[i].clone(), tmp)
                    tmp.replace(target)
            save_rows(path, results, by_id)
            torch.mps.empty_cache()
            continue
        # Leave the exception scope before clearing cached MPS allocations.
        gc.collect()
        torch.mps.empty_cache()
        pending = [e for e in pending if key(e) not in results]
        batches = eval_batches(pending, cap, tokens)

    return [results[k] for k in by_id]


def check_cached_training(run, training, validate, *, source_plan=None):
    if validate or not (run/"plan.json").is_file():
        raise ValueError("Cache-only mode requires a source plan and no validation probes")
    if source_plan is None:
        if not (run/"latest.pt").is_file():
            raise ValueError("To initialize a fresh run, supply --vision-cache-from")
    else:
        original = json.loads((run/"plan.json").read_text())
        for field in ("vision", "labels_sha256", "split_sha256", "cached_vision_sha256", "video_ids"):
            if original.get(field) != source_plan.get(field):
                raise ValueError(f"Incompatible vision cache: {field}")
    for event in training:
        path = prefix_file(run/"train_features", key(event))
        if not path.is_file():
            raise FileNotFoundError(f"Uncached training event: {path}")
        if source_plan is not None:
            f = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
            if (f.ndim != 4 or len(f) != duration(event) or f.size(-1) != source_plan["vision"]["width"]
                    or not torch.isfinite(f).all()):
                raise ValueError(f"Invalid cached features: {path}")


def fit(args):
    run, data = args.run, args.data
    plan_path = run/"plan.json"
    previous = json.loads(plan_path.read_text()) if plan_path.exists() else None
    visual_layernorm = select_visual_layernorm(args.visual_layernorm, previous)
    subset = json.loads(args.subset.read_text()) if args.subset else None
    parts = dataset(data, subset)
    validate = "validation" in parts
    training = parts["train"]
    ga = args.grad_accum
    ebs = args.microbatch * ga
    epochs = TRAIN["epochs"]
    batches = epoch_batches(training, args.microbatch, ga, epochs)
    steps = math.ceil(len(training) / ebs)
    total = steps * epochs
    samples = {}
    for s in (("train", "validation") if validate else ()):
        pool = parts[s].copy()
        random.Random(TRAIN["seed"]).shuffle(pool)
        samples[s] = [e for e in pool if 3 <= duration(e) <= 15][:2]
    plan = dict(arm="A", device="mps", frozen_device="cpu", vision_device="mps",
                vision=CONFIG["vision"], memory=CONFIG["memory"], block=2048,
                training={**TRAIN, "batch_size": args.microbatch, "effective_batch_events": ebs,
                          "gradient_accumulation_steps": ga,
                          "precision": "FP32 Q-Former, BF16 frozen Qwen",
                          "event_order": "seeded shuffle, then sorted by duration in pools of 16",
                          "padding": "masked visual, causal right-padded text"},
                updates=total, updates_per_epoch=steps, microbatch_limit=args.microbatch,
                warmup_updates=warmup_updates(total), eval_every=20 if validate else 0,
                max_padded_groups=124, max_padded_lm_tokens=640,
                fixed_events={s:list(map(key, es)) for s, es in samples.items()},
                events={s:len(es) for s, es in parts.items()},
                videos={s:len({e.video for e in es}) for s, es in parts.items()},
                labels_sha256=digest(data/"events.jsonl.gz"), split_sha256=digest(data/"split.csv"),
                internvideo2_sha256=digest(args.init))
    if subset is not None:
        plan["video_ids"] = subset
    if args.cache_vision:
        plan["cached_vision_sha256"] = digest(args.vision)
    if args.no_temporal_pe:
        plan["memory"] = {**plan["memory"], "positions": "none"}
    if visual_layernorm:
        plan["visual_layernorm"] = True
    if args.vision_cache_from:
        plan.update(frozen_device=args.cached_lm, vision_device=None,
                    vision_cache_from=args.vision_cache_from.name)
    if previous is not None and previous != plan:
        raise ValueError("Run directory belongs to another configuration")
    if args.test_only:
        if not (run/"plan.json").exists() or not (run/"latest.pt").exists():
            raise FileNotFoundError("Test requires a completed training run")
    elif args.vision_cache_from:
        check_cached_training(args.vision_cache_from, training, validate, source_plan=plan)
        write_json(run/"plan.json", plan)
    elif args.cached_lm:
        check_cached_training(run, training, validate)
    else:
        write_json(run/"plan.json", plan)
    # Keep the original plan immutable for strict optimizer/RNG restoration.
    # Subsequent execution devices are recorded alongside each measured update.
    devices = dict(frozen_device=args.cached_lm or "cpu",
                   vision_device=None if args.cached_lm else "mps",
                   decoder_checkpointing=args.cached_lm == "mps")
    output = run/f"benchmark-{args.cached_lm}" if args.benchmark_update else run
    output.mkdir(exist_ok=True)

    def status(phase, **detail):
        obj = dict(time=time.strftime("%Y-%m-%d %H:%M:%S %Z"), phase=phase, updates=total, **devices, **detail)
        write_json(output/"status.json", obj)
        print(json.dumps(obj), flush=True)

    test_device = args.test_device or args.cached_lm or "cpu"
    if args.test_only:
        devices.update(frozen_device=test_device, vision_device="mps", decoder_checkpointing=False)
    status("loading", events=plan["events"])
    if args.cached_lm == "mps" or test_device == "mps":
        torch.mps.set_per_process_memory_fraction(1.0)
    if args.test_only:
        torch.set_num_threads(5)
        state = torch.load(run/"latest.pt", weights_only=True, map_location="cpu", mmap=True)
        if state["step"] != total or state["plan"] != plan:
            raise ValueError("Test requires a matching final checkpoint")
        net = Stage1("A", plan["block"], **encoder_checkpoint_options(state))
        net.load_state_dict(state["model"], strict=True, assign=True)
        del state
        net.to("mps")
        return evaluate_final(args, plan, parts, net, None, status, devices, test_device)
    net, frozen, opt = models(args.qwen, args.vision, args.init, cached_lm=args.cached_lm,
                              temporal_pe=not args.no_temporal_pe, visual_layernorm=visual_layernorm)
    checkpoint, metrics = run/"latest.pt", run/"metrics.jsonl"
    start = restore(checkpoint, net, opt, plan) if checkpoint.exists() else 0
    if args.benchmark_update and start >= total:
        raise ValueError("No remaining training batch to benchmark")
    if args.cached_lm:
        if frozen.vision is not None or any(
            p.requires_grad or p.device.type != args.cached_lm for p in frozen.text.parameters()
        ):
            raise RuntimeError("Unexpected frozen model placement")
        torch.mps.synchronize()
        release_mps()
        append(output/"device_history.jsonl", dict(time=time.time(), resumed_step=start,
               driver_GiB=torch.mps.driver_allocated_memory()/2**30,
               recommended_GiB=torch.mps.recommended_max_memory()/2**30, **devices))
        status("restored", step=start, decoder_layers=len(frozen.text.layers))
    if args.benchmark_update:
        metrics = output/"metrics.jsonl"
    rows = []
    if metrics.exists() and not args.benchmark_update:
        rows = [json.loads(r) for r in metrics.read_text().splitlines(keepends=True) if r.endswith("\n")]
        metrics.write_text("".join(json.dumps(r)+"\n" for r in rows if r.get("update", r.get("step")) <= start))
    tokens = {key(e): len(frozen.ids(e.caption))+len(frozen.before)+len(frozen.after)+32 for e in training}
    cache = {}
    vision_cache = (args.vision_cache_from or run)/"train_features"
    if args.cache_vision and not args.vision_cache_from:
        vision_cache.mkdir(exist_ok=True)

    def encode(e):
        if key(e) in cache:
            return cache[key(e)]
        if args.cache_vision and key(e) in training_set:
            path = prefix_file(vision_cache, key(e))
            if not path.exists():
                if args.cached_lm:
                    raise FileNotFoundError(path)
                # Only cache the frozen tower. Trainable adapter and PE run on every pass.
                feats = frozen.encode(e, 2).cpu()
                tmp = path.with_suffix(".tmp")
                torch.save(feats, tmp)
                tmp.replace(path)
                return feats
            return torch.load(path, weights_only=True, map_location="cpu", mmap=True)
        return frozen.encode(e, 2)

    training_set = set(map(key, training))

    @torch.no_grad()
    def probe(step):
        net.eval()
        point = dict(step=step, n_train=2, n_val=2)
        fixed = samples["train"] + samples["validation"]
        for e in fixed:
            status("fixed_eval", step=step, event=key(e))
            if key(e) not in cache:
                cache[key(e)] = encode(e).cpu()
        vals = []
        for i in range(0, len(fixed), args.microbatch):
            es = fixed[i:i+args.microbatch]
            vals.extend(losses(net, frozen, [encode(e) for e in es], [e.caption for e in es]).tolist())
        point.update(train_eval=sum(vals[:2])/2, validation=sum(vals[2:])/2)
        append(metrics, point)
        print(point, flush=True)
        render(run)
        net.train()
        torch.mps.empty_cache()

    def update(batch, step, cap):
        opt.zero_grad(set_to_none=True)
        scores, sizes, timings = [], [], []
        for micro in microbatches(batch, cap, tokens, args.microbatch):
            begin = time.monotonic()
            inputs = []
            for e in micro:
                status("train", update=step, epoch=(step-1)//steps+1, event=key(e), seconds=duration(e),
                       microbatch=len(micro), lr=opt.param_groups[0]["lr"], warmup_updates=plan["warmup_updates"])
                inputs.append(encode(e))
            torch.mps.empty_cache()
            values = losses(net, frozen, inputs, [e.caption for e in micro])
            if not torch.isfinite(values).all():
                raise FloatingPointError("Nonfinite training loss")
            (values.sum()/len(batch)).backward()
            scores.extend(values.detach().tolist())
            sizes.append(len(micro))
            del values, inputs
            if args.cached_lm:
                torch.mps.synchronize()
                timings.append(time.monotonic() - begin)
                print(json.dumps(dict(update=step, micro=len(sizes), seconds=timings[-1],
                                      loss=scores[-len(micro):], driver_GiB=torch.mps.driver_allocated_memory()/2**30)),
                      flush=True)
        norm = gradient_norm(net)
        return sum(scores)/len(batch), sizes, float(norm), timings

    if validate and (start % plan["eval_every"] == 0 or start == total) and not any(r.get("step") == start for r in rows):
        probe(start)
    for offset, (epoch, batch) in enumerate(batches):
        if offset < start:
            continue
        step = offset + 1
        lr = lr_at(step, total, TRAIN["lr"])
        for g in opt.param_groups:
            g["lr"] = lr
        cap = args.microbatch
        with Memory() as mem, MPSStats(output/"gpu.csv", step, period=1) as gpu:
            while True:
                try:
                    loss, sizes, norm, timings = update(batch, step, cap)
                    break
                except (RuntimeError, FloatingPointError) as err:
                    if cap == 1 or not any(x in str(err).lower() for x in ("out of memory", "nonfinite", "non-finite")):
                        raise
                    cap //= 2
                    status("retry", update=step, reason=str(err), microbatch_limit=cap)
                opt.zero_grad(set_to_none=True)
                gc.collect()
                torch.mps.empty_cache()
            opt.step()
            torch.mps.synchronize()
            opt.zero_grad(set_to_none=True)
        record = dict(update=step, epoch=epoch+1, loss={"caption":loss}, events=list(map(key, batch)), microbatches=sizes,
                      microbatch_seconds=timings, **devices,
                      duration_s=sum(map(duration, batch)), grad_norm=norm, lr=lr, **mem.stats(), **gpu.summary())
        append(metrics, record)
        print(record, flush=True)
        torch.mps.empty_cache()
        if args.benchmark_update:
            status("benchmark_complete", update=step, seconds=record["seconds"])
            return  # Discard this optimizer step. Never touch the live checkpoint or metrics.
        if step == 1 or step % 5 == 0 or step % steps == 0 or (args.cached_lm and step == start+1):
            temp = run/f"writing-{step}.pt"
            if temp.exists():
                raise FileExistsError(temp)
            save(temp, net, opt, step, plan)
            temp.replace(checkpoint)
        if validate and (step % plan["eval_every"] == 0 or step == total):
            probe(step)
        else:
            render(run)

    if start < total:
        del g  # Last optimizer parameter group can otherwise retain the compressor.
    del opt
    cache.clear()
    if args.cached_lm or test_device == "mps":
        frozen = None
        release_mps()
    evaluate_final(args, plan, parts, net, frozen, status, devices, test_device)


def evaluate_final(args, plan, parts, net, frozen, status, devices, test_device):
    run, total = args.run, plan["updates"]
    validate = "validation" in parts
    if frozen is None:
        devices.update(frozen_device=test_device, vision_device="mps", decoder_checkpointing=False)
        status("loading_test", step=total)
        if test_device == "mps":
            frozen = FrozenQwen(args.qwen, "mps", torch.bfloat16, CONFIG["memory"]["prompt"], args.vision)
            for module in (net, frozen.vision, frozen.text, frozen.head):
                if any(p.device.type != "mps" for p in module.parameters()):
                    raise RuntimeError("Test requires all model weights on MPS")
        else:
            frozen = frozen_model(args.qwen, args.vision)
    gc.collect()
    torch.mps.empty_cache()
    net.eval()
    summary = {}
    with torch.no_grad():
        for split in (("validation", "test") if validate else ("test",)):
            es = parts[split]
            prefix_dir = run/"test_prefixes" if split == "test" else None
            path = run/("test_ntp.jsonl" if split == "test" else "validation.jsonl")
            results = evaluate_split(net, frozen, es, path, args.eval_batch_size,
                                     lambda **info: status(split, step=total, **info),
                                     prefix_dir=prefix_dir)
            if split == "test":
                # All 32-token inputs are durable. No visual model is needed for decoding.
                net.to_empty(device="meta")  # fit() also holds this module until evaluation returns.
                del net, frozen.vision
                release_mps()
                devices.update(vision_device=None)
                decode_device = "mps" if test_device == "mps" else args.generation_device
                status("generation", step=total, count=len(results), device=decode_device)
                results = generate_test(frozen, results, prefix_dir, run/"test.jsonl",
                                        args.eval_batch_size, decode_device,
                                        lambda **info: status("generation", step=total, **info))
            summary[split] = dict(events=len(results), videos=plan["videos"][split],
                                  event_mean_ce=sum(r["caption_ce"] for r in results)/len(results),
                                  token_mean_ce=sum(r["caption_ce"]*r["targets"] for r in results)/sum(r["targets"] for r in results))
            if split == "test":
                summary[split]["ntp_devices"] = dict(Counter(r.get("ntp_device", "cpu") for r in results))
                summary[split]["by_video"] = {
                    name: caption_summary([r for r in results if r["video"] == name])
                    for name in sorted({r["video"] for r in results})
                }
                summary[split]["generation"] = dict(
                    **caption_summary(results),
                    strategy="greedy", max_new_tokens=MAX_NEW_TOKENS,
                    devices={d: sum(r.get("generation_device", "cpu") == d for r in results)
                             for d in ("cpu", "mps")},
                    captions=len(results), truncated=sum(r["finish_reason"] == "length" for r in results),
                    empty=sum(not r["generated_caption"].strip() for r in results))
            write_json(run/"evaluation.json", summary)
    status("complete", step=total, results=summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, fromfile_prefix_chars="@")
    for name in ("data", "run", "qwen", "vision", "init"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--subset", type=Path, help="JSON of video IDs by split. Omit validation to skip it entirely.")
    p.add_argument("--cache-vision", action="store_true", help="Reuse frozen training ViT outputs across epochs")
    p.add_argument("--no-temporal-pe", action="store_true",
                   help="Skip the extra sinusoidal time embedding before Q-Former cross-attention")
    add_visual_layernorm_argument(p)
    p.add_argument("--vision-cache-from", type=Path,
                   help="Read verified ViT outputs from another run without importing its model or optimizer")
    p.add_argument("--cached-lm", choices=("cpu", "mps"),
                   help="Resume without ViT from a complete feature cache. MPS recomputes frozen decoder layers.")
    p.add_argument("--benchmark-update", action="store_true",
                   help="Time the next cached optimizer update in isolation and discard it")
    p.add_argument("--microbatch", type=int, choices=(1,2,4), default=TRAIN["batch_size"])
    p.add_argument("--eval-batch-size", type=int, choices=(1,2,4,8), default=TRAIN["eval_batch_size"],
                   help="Maximum events per full validation/test batch, independent of training")
    p.add_argument("--test-device", choices=("cpu", "mps"),
                   help="Final evaluation LM. Defaults to cached LM device or CPU. MPS keeps generation on MPS.")
    p.add_argument("--test-only", action="store_true",
                   help="Load only a matching final checkpoint, skipping optimizer and training setup")
    p.add_argument("--generation-device", choices=("auto", "mps", "cpu"), default="auto",
                   help="Auto uses native BF16 MPS for Test decoding, with CPU fallback")
    p.add_argument("--grad-accum", type=int, default=TRAIN["gradient_accumulation_steps"],
                   help="Nominal microbatches per optimizer update, independent of memory splits")
    args = p.parse_args()
    if args.vision_cache_from and (not args.cached_lm or args.run.resolve() == args.vision_cache_from.resolve()):
        p.error("--vision-cache-from requires --cached-lm and a separate output directory")
    if args.test_only and args.benchmark_update:
        p.error("--test-only cannot be combined with --benchmark-update")
    if (args.test_device or args.cached_lm) == "mps" and args.generation_device == "cpu":
        p.error("Use --test-device cpu to request CPU generation")
    if args.cached_lm and not args.cache_vision:
        p.error("--cached-lm requires --cache-vision")
    if args.benchmark_update and not args.cached_lm:
        p.error("--benchmark-update requires --cached-lm")
    if args.grad_accum < 1:
        p.error("--grad-accum must be positive")
    args.run.mkdir(parents=True, exist_ok=True)
    with (args.run/".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fit(args)

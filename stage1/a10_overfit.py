"""Train the LayerNorm model on cached Observe events and optionally run held-out testing."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import time

import torch

from backbone import VisionPatchLinear
from benchmark_a10 import (EFFECTIVE_BATCH, GPUMonitor, describe_workload, full_batches,
                           load_frozen, load_workload, new_trainable_model, pack_update,
                           park_vision, update)
from generation import generate_captions
from observe import Observe
from train import CONFIG, TRAIN, digest, restore, save

BATCH_SIZE = 8
LEARNING_RATE = 2e-5
EVAL_INTERVAL = 50
OBSERVE10_SAVE_INTERVAL = 10
FEATURE_SAVE_INTERVAL = 16


def swap_sources(feats, cross):
    groups = {}
    for key in feats:
        groups.setdefault(key.split("/")[0], []).append(key)
    swaps = {}
    if cross:
        for uid, keys in groups.items():
            other = [key for key in feats if key.split("/")[0] != uid]
            for key in keys:
                swaps[key] = min(other, key=lambda x: (abs(len(feats[x]) - len(feats[key])), x))
    else:
        for keys in groups.values():
            keys = sorted(keys, key=lambda k: (len(feats[k]), k))
            swaps.update(zip(keys, keys[1:] + keys[:1], strict=True))
    return swaps


@torch.no_grad()
def evaluate(net, frozen, features, captions, lengths, step, generate, *, swap=True):
    net.eval()
    torch.cuda.empty_cache()
    keys = sorted(features, key=lambda k: lengths[k])
    prefixes = {}
    for i in range(0, len(keys), BATCH_SIZE):
        batch = keys[i:i+BATCH_SIZE]
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            vectors = net.caption(net.encoder.batch([features[k].to("cuda") for k in batch]))
        prefixes.update(zip(batch, vectors.to(torch.bfloat16), strict=True))
    conditions = {"real": dict(zip(keys, keys, strict=True))}
    if swap:
        conditions.update(within_video=swap_sources(features, cross=False),
                          cross_video=swap_sources(features, cross=True))
    rows = {k: {"step": step, "event": k, "gt_caption": captions[k],
                "targets": len(frozen.ids(captions[k])) + 1} for k in keys}
    for name, sources in conditions.items():
        for i in range(0, len(keys), BATCH_SIZE):
            batch = keys[i:i+BATCH_SIZE]
            visual = torch.stack([prefixes[sources[k]] for k in batch])
            vals = frozen.batch_caption_loss(visual, [captions[k] for k in batch])
            if not torch.isfinite(vals).all():
                raise FloatingPointError(f"Nonfinite evaluation loss at step {step}")
            for k, loss in zip(batch, vals.tolist(), strict=True):
                rows[k][f"{name}_ce"] = loss
                rows[k][f"{name}_source"] = sources[k]
    if generate:
        for i in range(0, len(keys), 4):
            batch = keys[i:i+4]
            replies = generate_captions(frozen, torch.stack([prefixes[k] for k in batch]),
                                        max_new_tokens=256)
            for k, reply in zip(batch, replies, strict=True):
                rows[k].update(reply)

    records = sorted(rows.values(), key=lambda r: (r["event"].split("/")[0], int(r["event"].split("/")[1])))
    summary = {"step": step, "events": len(rows), "generation": generate}
    for name in conditions:
        summary[f"{name}_ce"] = sum(row[f"{name}_ce"] for row in records) / len(rows)
        summary[f"{name}_token_ce"] = (
            sum(row[f"{name}_ce"] * row["targets"] for row in records)
            / sum(row["targets"] for row in records)
        )
        if name != "real":
            summary[f"{name}_delta"] = summary[f"{name}_ce"] - summary["real_ce"]
            summary[f"{name}_higher"] = sum(row[f"{name}_ce"] > row["real_ce"] for row in records)
    if generate:
        normal = lambda s: " ".join(s.lower().split())
        counts = Counter(normal(row["generated_caption"]) for row in records)
        summary.update(unique_captions=len(counts), most_common_count=max(counts.values()),
                       exact_normalized=sum(normal(row["generated_caption"]) == normal(row["gt_caption"])
                                            for row in records),
                       truncated=sum(row["finish_reason"] == "length" for row in records))
    net.train()
    print(json.dumps({"evaluation": summary}, allow_nan=False), flush=True)
    return summary, records


def save_checkpoint(directory, net, optimizer, step, plan):
    path = directory / f"step-{step:06}.pt"
    save(path, net, optimizer, step, plan)
    return checkpoint_record(path)


def checkpoint_record(path):
    with path.open("rb") as file:
        checksum = hashlib.file_digest(file, "sha256").hexdigest()
    return {"name": path.name, "size": path.stat().st_size, "sha256": checksum}


def save_progress(directory, net, optimizer, step, plan):
    path = directory / f"progress-{step:06}.pt"
    save(path, net, optimizer, step, plan)
    for previous in directory.glob("progress-*.pt"):
        if previous != path:
            previous.unlink()


def preflight(net, optimizer, frozen, batches, features, captions, lengths, boundaries=None):
    micros = [micro for batch in batches for micro in pack_update(batch, BATCH_SIZE, lengths, features)]

    def visual_tokens(micro):
        return len(micro) * max(visual.numel() // visual.shape[-1] for _, visual in micro)

    def text_tokens(micro):
        return len(micro) * max(lengths[event] for event, _ in micro)

    worst_visual = max(micros, key=visual_tokens)
    worst_text = max(micros, key=text_tokens)
    worst_combined = max(micros, key=lambda micro: visual_tokens(micro) * text_tokens(micro))
    probe = [worst_visual, worst_text, worst_combined, worst_visual]
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    losses = update(net, optimizer, frozen, captions, probe, boundaries=boundaries)
    loss = (sum(losses) if boundaries else losses).item()
    torch.cuda.synchronize()
    if not float("-inf") < loss < float("inf"):
        raise FloatingPointError("Nonfinite Observe10 preflight loss")
    return dict(batch_size=BATCH_SIZE, gradient_accumulation=len(probe), loss=loss,
                seconds=time.monotonic()-start, peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
                peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                largest_visual_batch=visual_tokens(worst_visual), largest_text_batch=text_tokens(worst_text))


@torch.no_grad()
def evaluate_test(net, frozen, bundle, test, total, *, split="test", feature_root=None):
    frozen.vision.cuda()
    features, captions, metadata = {}, {}, {}
    for row in test:
        key = row["event"]
        uid, index = key.split("/")
        example = Observe(uid, int(index), bundle / row["file"], row["start_s"], row["end_s"], row["caption"])
        if feature_root is None:
            features[key] = frozen.encode(example, frame_batch=8)
        else:
            features[key] = cached_feature(frozen, example, Path(feature_root) / f"{split}-features")
        captions[key] = example.caption
        metadata[key] = {"start_s": example.start, "end_s": example.end}
    park_vision(frozen, keep_vision=split == "validation")
    torch.cuda.empty_cache()
    prompt_tokens = len(frozen.before) + len(frozen.after) + 32
    lengths = {key: prompt_tokens + len(frozen.ids(caption)) for key, caption in captions.items()}
    summary, rows = evaluate(net, frozen, features, captions, lengths, total,
                             generate=split == "test", swap=split == "test")
    if hasattr(net, "segmentation"):
        from segmentation import evaluate_boundaries
        net.eval()
        summary["segmentation"] = evaluate_boundaries(net, test, features)
    return {**summary, "split": split, "videos": len({k.split("/")[0] for k in features})}, [
        {**row, **metadata[row["event"]]} for row in rows
    ]


def cache_path(directory, example):
    return directory / f"{example.uid}_{example.index}.pt"


def cached_feature(frozen, example, directory, source=None):
    directory.mkdir(parents=True, exist_ok=True)
    path = cache_path(directory, example)
    if not path.exists():
        with tempfile.NamedTemporaryFile(dir=directory, suffix=".partial", delete=False) as tmp:
            pending = Path(tmp.name)
        try:
            if source is not None and source.is_file():
                shutil.copyfile(source, pending)
            else:
                torch.save(frozen.encode(example, frame_batch=8).cpu(), pending)
            tensor = load_feature(pending, example)
            pending.replace(path)
            return tensor
        finally:
            pending.unlink(missing_ok=True)
    return load_feature(path, example)


def load_feature(path, example, *, mmap=False):
    tensor = torch.load(path, weights_only=True, map_location="cpu", mmap=mmap)
    if tensor.ndim != 4 or tensor.size(0) != example.end - example.start or tensor.size(-1) != 2560:
        raise ValueError(f"Invalid visual cache at {path.name}")
    return tensor


def collect_train_features(frozen, rows, bundle, durable_cache, scratch, features, captions):
    durable_cache.mkdir(parents=True, exist_ok=True)
    scratch.mkdir(parents=True, exist_ok=True)
    pending = 0
    for done, row in enumerate(rows, 1):
        key = row["event"]
        uid, index = key.split("/")
        example = Observe(uid, int(index), bundle / row["file"], row["start_s"], row["end_s"], row["caption"])
        durable = cache_path(durable_cache, example)
        if not durable.exists():
            cached_feature(frozen, example, durable_cache, bundle / "cached" / durable.name)
            pending += 1
        local = scratch / durable.name
        shutil.copyfile(durable, local)
        features[key] = load_feature(local, example, mmap=True)
        captions[key] = example.caption
        if pending >= FEATURE_SAVE_INTERVAL or (done == len(rows) and pending):
            yield "feature_checkpoint", {"split": "train", "done": done, "total": len(rows)}
            pending = 0


def train(bundle, snapshot, checkpoint_directory, total, code_revision=None, *, feature_root=None):
    bundle = Path(bundle)
    checkpoint_directory = Path(checkpoint_directory)
    test_manifest = bundle / "test-events.json"
    test = json.loads(test_manifest.read_text()) if test_manifest.exists() else None
    validation_manifest = bundle / "validation-events.json"
    validation = json.loads(validation_manifest.read_text()) if validation_manifest.exists() else None
    joint = feature_root is not None
    if joint and not validation:
        raise ValueError("Joint segmentation requires Observe100")
    cache = Path(feature_root) if joint else checkpoint_directory
    if validation:
        training = json.loads((bundle / "events.json").read_text())
        if len(training) != 769 or len(validation) != 94:
            raise ValueError("Unexpected Observe100 train or validation events")
        frozen, execution = load_frozen(snapshot, "linear-only")
        frozen.vision.patch_embed = VisionPatchLinear(frozen.vision.patch_embed.proj)
        execution["vision_patch_projection"] = "linear"
        features, captions = {}, {}
        yield "status", {"phase": "encoding_train", "step": 0, "total": total}
        scratch = tempfile.TemporaryDirectory()
        yield from collect_train_features(frozen, training, bundle, cache / "train-features",
                                          Path(scratch.name), features, captions)
        park_vision(frozen, keep_vision=True)
        lengths = describe_workload(frozen, features, captions, execution)
    else:
        features, captions, lengths, frozen, execution = load_workload(
            bundle, snapshot, "linear-only", expected_events=102 if test else 23, keep_vision=bool(test)
        )
    boundaries = None
    if joint:
        from segmentation import ACTIONS, BoundaryTraining
        boundaries = BoundaryTraining(training, features)
    initializer = bundle / "internvideo2-32.safetensors"
    net, optimizer = new_trainable_model(initializer, LEARNING_RATE, segmentation=joint)
    batches = full_batches(list(features), total)
    exposure = Counter(event for batch in batches for event in batch)
    plan = {
        **execution, "device": "cuda", "arm": "A", "lr": LEARNING_RATE, "lr_schedule": "constant",
        "batch_size": BATCH_SIZE, "gradient_accumulation": EFFECTIVE_BATCH//BATCH_SIZE,
        "effective_batch_events": EFFECTIVE_BATCH, "updates": total, "seed": TRAIN["seed"],
        "memory": {**CONFIG["memory"], "positions": "none"}, "vision": CONFIG["vision"],
        "video_ids": sorted({key.split("/")[0] for key in features}), "events": len(features),
        "event_exposures": dict(exposure), "max_new_tokens": 256, "eval_interval": EVAL_INTERVAL,
        "internvideo2_sha256": digest(initializer),
    }
    if joint:
        plan["segmentation"] = dict(width=2560, layers=2, heads=8, head_dim=64, ffn_width=2560,
                                    actions=list(ACTIONS), decision_hz=1, threshold=0.5,
                                    train_cuts=boundaries.positives, train_continues=boundaries.negatives,
                                    cut_weight=boundaries.cut_weight, loss_weight=1.)
    if test:
        test_keys = {row["event"] for row in test}
        test_videos = {key.split("/")[0] for key in test_keys}
        expected = (106, 10) if validation else (48, 2)
        if ((len(test), len(test_videos)) != expected or len(test_keys) != len(test)
                or set(plan["video_ids"]) & test_videos):
            raise ValueError("Unexpected held-out events")
        source = Path(__file__).parent
        plan.update(test_video_ids=sorted(test_videos), test_events=len(test), eval_interval=0,
                    progress_checkpoint_interval=OBSERVE10_SAVE_INTERVAL,
                    source_sha256={path.name: digest(path) for path in sorted(source.glob("*.py"))},
                    config_sha256=digest(source.parent / "config.json"))
    if validation:
        plan.update(code_revision=code_revision, epochs=3, drop_last_events=769 * 3 - total * EFFECTIVE_BATCH,
                    validation_video_ids=sorted({row["event"].split("/")[0] for row in validation}),
                    validation_events=len(validation))
    yield "plan", plan
    offset = 0
    if test:
        finished = sorted(checkpoint_directory.glob("step-*.pt"))
        candidates = [*finished, *checkpoint_directory.glob("progress-*.pt")]
        if candidates:
            latest = max(candidates, key=lambda path: path.stem.rsplit("-", 1)[1])
            offset = restore(latest, net, optimizer, plan)
            yield "status", {"phase": "resuming", "step": offset, "total": total}
            for path in finished:
                yield "checkpoint", checkpoint_record(path)
        else:
            yield "status", {"phase": "preflight", "step": 0, "total": total}
            yield "preflight", preflight(net, optimizer, frozen, batches, features, captions, lengths, boundaries)
            del net, optimizer
            torch.cuda.empty_cache()
            net, optimizer = new_trainable_model(initializer, LEARNING_RATE, segmentation=joint)
    else:
        yield "status", {"phase": "evaluating", "step": 0, "total": total}
        yield "evaluation", evaluate(net, frozen, features, captions, lengths, 0, generate=True)

    compute_seconds = 0.0
    interval = OBSERVE10_SAVE_INTERVAL if test else EVAL_INTERVAL
    packed = None
    for start in range(offset, total, interval):
        end = min(start + interval, total)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        with GPUMonitor() as monitor:
            begin = time.monotonic()
            for step in range(start+1, end+1):
                packed = pack_update(batches[step-1], BATCH_SIZE, lengths, features)
                losses = update(net, optimizer, frozen, captions, packed, boundaries=boundaries)
                value = (losses[0] if joint else losses).item()
                if not float("-inf") < value < float("inf"):
                    raise FloatingPointError(f"Nonfinite training loss at {step}")
                seconds = compute_seconds + time.monotonic() - begin
                metric = dict(step=step, total=total, caption_ce=value, lr=LEARNING_RATE,
                              events=EFFECTIVE_BATCH, compute_seconds=seconds,
                              training_eta_seconds=seconds / (step-offset) * (total-step))
                if joint:
                    metric["cut_ce"] = losses[1].item()
                    metric["loss"] = value + metric["cut_ce"]
                if step == 1 or step % 10 == 0:
                    print(json.dumps({"training": metric}, allow_nan=False), flush=True)
                yield "metric", metric
            torch.cuda.synchronize()
            finish = time.monotonic()
        compute_seconds += finish - begin
        yield "gpu", dict(step_start=start+1, step_end=end, seconds=finish-begin,
                          events_per_second=(end-start)*EFFECTIVE_BATCH/(finish-begin),
                          torch_allocated_peak_gib=torch.cuda.max_memory_allocated()/2**30,
                          **monitor.measurements(begin, finish))
        if not test:
            yield "status", {"phase": "evaluating", "step": end, "total": total}
            yield "evaluation", evaluate(net, frozen, features, captions, lengths, end,
                                         generate=end % 100 == 0 or end == total)
        if end % 100 == 0 or end == total:
            yield "status", {"phase": "saving", "step": end, "total": total}
            checkpoint = save_checkpoint(checkpoint_directory, net, optimizer, end, plan)
            if test:
                for previous in checkpoint_directory.glob("progress-*.pt"):
                    previous.unlink()
            yield "checkpoint", checkpoint
        elif test:
            save_progress(checkpoint_directory, net, optimizer, end, plan)
            yield "progress_checkpoint", {"step": end, "total": total}
    if test:
        del optimizer, boundaries, features, packed
        net.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        if validation:
            scratch.cleanup()
            yield "status", {"phase": "validation", "step": total, "total": total}
            yield "validation", evaluate_test(net, frozen, bundle, validation, total, split="validation", feature_root=feature_root)
        yield "status", {"phase": "testing", "step": total, "total": total}
        yield "test", evaluate_test(net, frozen, bundle, test, total, feature_root=feature_root)
    yield "status", {"phase": "complete", "step": total, "total": total,
                     "compute_seconds": compute_seconds}

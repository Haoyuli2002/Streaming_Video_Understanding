"""Window-level feature reconstruction and event-level captioning on Observe manifests."""

import argparse
from collections import Counter
import gc
import json
import math
from pathlib import Path
import time

import torch

from full_events import event_batches, microbatches
from generation import generate_captions
from observe import Observe
from observe_early_stop import TrainPatience
from observe_feature_store import SourceFeatureStore, file_hash, read, store
from train import CONFIG, TRAIN, gradient_norm, make_optimizer, restore, save
from windowed import from_plan, load_windowed

VISION = dict(
    CONFIG["vision"], target_wh=None, pad_to_grid=True, input_mode="source frame pairs, pad only"
)
INPUTS = ("events.json", "test-events.json", "sources.json")
EVENT_BATCH = 12
LM_BUDGET = 4096


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["audit", "train", "eval"])
    parser.add_argument("--bundle", type=Path, required=True, help="Observe500 full manifest bundle")
    data = parser.add_mutually_exclusive_group()
    data.add_argument("--features", type=Path, help="Read-only vit-source2fps-v1 directory")
    data.add_argument("--clips", type=Path, help="Original source clips instead of a feature store")
    parser.add_argument("--qwen", type=Path)
    parser.add_argument("--vision-file", type=Path, help="Only for the local split Qwen snapshot")
    parser.add_argument("--device", choices=["cuda", "cpu", "mps"], default="cuda")
    parser.add_argument("--run", type=Path, help="Independent training or evaluation directory")
    init = parser.add_mutually_exclusive_group()
    init.add_argument("--init", type=Path, help="InternVideo2-Chat query weights")
    init.add_argument("--checkpoint", type=Path)
    parser.add_argument("--window-seconds", "-k", "--k", type=int, default=2)
    parser.add_argument("--queries", type=int, choices=[32, 64, 96, 128], default=32)
    parser.add_argument("--window-batch", type=int, default=16, help="Parallel windows of matching shape")
    parser.add_argument("--event-batch", type=int, default=EVENT_BATCH, help="Maximum events per LM call")
    parser.add_argument(
        "--max-lm-tokens", type=int, default=LM_BUDGET, help="Padded LM budget, except singletons"
    )
    parser.add_argument("--block", type=int, default=2048)
    parser.add_argument("--temporal-pe", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--visual-weight", type=float, default=1.0)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--ebs", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument(
        "--patience", type=int, default=100, help="Steps without a new minimum caption CE"
    )
    parser.add_argument("--save-every", type=int, default=32)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--limit", type=int, help="Debug only, first N events within the selected split")
    a = parser.parse_args(argv)
    if (
        min(
            a.window_seconds,
            a.window_batch,
            a.event_batch,
            a.max_lm_tokens,
            a.block,
            a.epochs,
            a.ebs,
            a.lr,
            a.patience,
            a.save_every,
            a.max_new_tokens,
            a.limit if a.limit is not None else 1,
        )
        <= 0
    ):
        parser.error("Sizes, learning rate and intervals must be positive")
    if a.visual_weight < 0 or not math.isfinite(a.visual_weight) or not math.isfinite(a.lr):
        parser.error("Invalid loss weight or learning rate")
    if a.mode != "audit" and not (a.run and a.qwen and (a.features or a.clips)):
        parser.error("Provide --run, --qwen and one of --features or --clips")
    if a.mode == "train" and not (a.init or a.checkpoint):
        parser.error("Provide --init or --checkpoint")
    if a.mode == "eval" and not a.checkpoint:
        parser.error("Evaluation requires a windowed checkpoint")
    return a


def manifests(bundle):
    train, test, sources = (read(bundle / name) for name in INPUTS)
    seen, parents = set(), set()
    for split, rows in (("train", train), ("test", test)):
        if not rows:
            raise ValueError(f"No {split} events")
        keys = {r["parent_key"] for r in rows}
        if parents & keys:
            raise ValueError("Source video shared by train and test")
        parents.update(keys)
        for r in rows:
            key = r["event"]
            uid, idx = key.split("/")
            meta = sources[uid]
            if (
                key in seen
                or not idx.isdecimal()
                or not r["caption"].strip()
                or meta["split"] != split
                or meta["file"] != r["file"]
                or Path(r["file"]).name != r["file"]
                or type(r["start_s"]) is not int
                or type(r["end_s"]) is not int
                or not 0 <= r["start_s"] < r["end_s"]
            ):
                raise ValueError(f"Invalid event {key} in {split}")
            seen.add(key)
    return train, test, sources


def describe(rows, k, queries):
    seconds = [r["end_s"] - r["start_s"] for r in rows]
    windows = [(t + k - 1) // k for t in seconds]
    return dict(
        videos=len({r["parent_key"] for r in rows}),
        events=len(rows),
        seconds=sum(seconds),
        windows=sum(windows),
        partial_tails=sum(t % k != 0 for t in seconds),
        mean_prefix_tokens=sum(windows) * queries / len(rows),
        max_prefix_tokens=max(windows) * queries,
    )


def feature_reader(a, rows, sources, frozen=None):
    """Check all manifest bounds first. Verify contents on first use, without mutating caches."""
    if a.features:
        cache = SourceFeatureStore(a.features, a.bundle, VISION)
        if set(cache.index["inputs"]) != set(INPUTS):
            raise ValueError("Incomplete feature provenance")
        cache.ensure(rows)
        for r in rows:
            key = r["event"]
            info = cache.records[key]
            src = sources[key.split("/")[0]]
            shape = [r["end_s"] - r["start_s"], *src["grid"], VISION["width"]]
            if (
                info["shape"] != shape
                or info["split"] != src["split"]
                or info["source_sha256"] != src["sha256"]
                or cache.path(key).stat().st_size != info["size"]
            ):
                raise ValueError(f"Unexpected feature grid, source or split for {key}")
        return lambda r: cache.get(r["event"])

    checked = set()

    def encode(r):
        uid, idx = r["event"].split("/")
        path = a.clips / r["file"]
        if uid not in checked:
            if file_hash(path) != sources[uid]["sha256"]:
                raise ValueError(f"Unexpected clip for {uid}")
            checked.add(uid)
        event = Observe(uid, int(idx), path, r["start_s"], r["end_s"], r["caption"])
        # Keep raw grids on the host. Window checkpointing transfers only the active group.
        with torch.no_grad():
            return frozen.encode(event, frame_batch=4).to("cpu", dtype=torch.bfloat16)

    return encode


def train_plan(a, rows, inputs, init_sha):
    q = a.queries
    return dict(
        architecture="windowed_qformer_v1",
        arm="A+B",
        device=a.device,
        window_seconds=a.window_seconds,
        window_batch=a.window_batch,
        event_batch=a.event_batch,
        max_lm_tokens=a.max_lm_tokens,
        block=a.block,
        visual_weight=a.visual_weight,
        visual_layernorm=True,
        vision=VISION,
        memory={
            **CONFIG["memory"],
            "num_queries": q,
            "initialization": "InternVideo2-Chat 32+64" if q == 96 else "InternVideo2-Chat 32",
            "positions": "window-relative seconds" if a.temporal_pe else "none",
            "cache": f"ceil(T/{a.window_seconds}) x {q} x 768, chronological",
        },
        epochs=a.epochs,
        effective_batch_events=a.ebs,
        seed=TRAIN["seed"],
        lr=a.lr,
        lr_schedule="constant",
        optimizer="AdamW",
        weight_decay=TRAIN["weight_decay"],
        betas=TRAIN["betas"],
        dropout=0.0,
        patience=a.patience,
        stop_metric="train.caption_ce",
        events=len(rows),
        updates=math.ceil(len(rows) * a.epochs / a.ebs),
        inputs=inputs,
        qwen=str(a.qwen.resolve()),
        internvideo2_sha256=init_sha,
        source_sha256={
            name: file_hash(Path(__file__).with_name(name))
            for name in (
                "windowed.py",
                "compressor.py",
                "train_windowed.py",
                "train.py",
                "backbone.py",
                "a10_overfit.py",
                "observe.py",
                "full_events.py",
                "observe_feature_store.py",
                "observe_early_stop.py",
                "generation.py",
            )
        },
    )


def plan_microbatches(model, frozen, rows, event_batch, max_lm_tokens):
    """Budget the assembled prompt, real visual prefix and caption (EOS is a target)."""
    if not rows or min(event_batch, max_lm_tokens) < 1:
        raise ValueError("Expected events and positive microbatch limits")
    k = model.window_seconds
    counts = [(r["end_s"] - r["start_s"] + k - 1) // k for r in rows]
    prompt = len(frozen.before) + len(frozen.after)
    lengths = [
        prompt + n * len(model.encoder.queries) + len(frozen.ids(r["caption"]))
        for n, r in zip(counts, rows, strict=True)
    ]
    # Use row positions so a repeated event at an epoch boundary still counts twice.
    groups = list(
        microbatches(
            range(len(rows)), counts, lengths, cap=math.inf, text_cap=max_lm_tokens, bs=event_batch
        )
    )
    return groups, lengths


def _backward(model, frozen, items, features, window_batch, denominator):
    device = model.encoder.queries.device
    events = [features(r) for r in items]
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        losses = model.batch_losses(
            events, frozen, [r["caption"] for r in items], window_batch=window_batch
        )
        objective = model.objective(losses)
    if not torch.isfinite(objective).all():
        raise FloatingPointError([r["event"] for r in items])
    (objective.sum() / denominator).backward()
    return torch.stack([losses["caption"], losses["visual"], objective], dim=1).detach()


def train_step(
    model, optimizer, frozen, rows, features, *, event_batch=EVENT_BATCH, max_lm_tokens=LM_BUDGET
):
    """Accumulate the event mean across all microbatches. Only commit one update."""
    groups, lengths = plan_microbatches(model, frozen, rows, event_batch, max_lm_tokens)
    window_batch = model.window_batch
    retries = 0
    while True:
        optimizer.zero_grad(set_to_none=True)
        totals = []
        try:
            for i, group in enumerate(groups):
                items = [rows[j] for j in group]
                totals.append(_backward(model, frozen, items, features, window_batch, len(rows)))
            break
        except torch.cuda.OutOfMemoryError:
            # A failed backward may already have written some gradients. Replay the
            # whole step with smaller groups and no changes to Adam state or weights.
            if len(group) > 1:
                mid = len(group) // 2
                groups[i : i + 1] = [group[:mid], group[mid:]]
            elif window_batch > 1:
                window_batch //= 2
            else:
                raise
        retries += 1
        optimizer.zero_grad(set_to_none=True)
        totals.clear()
        gc.collect()
        torch.cuda.empty_cache()
    norm = float(gradient_norm(model))
    if not norm or any(p.grad is not None for p in frozen.parameters()):
        raise RuntimeError("Missing compression gradients or unfrozen Qwen")
    optimizer.step()
    caption, visual, total = torch.cat(totals).float().mean(0).tolist()
    return dict(
        events=len(rows),
        micro_sizes=[len(group) for group in groups],
        padded_lm_tokens=[len(group) * max(lengths[j] for j in group) for group in groups],
        real_lm_tokens=sum(lengths),
        effective_window_batch=window_batch,
        oom_retries=retries,
        caption_ce=caption,
        visual_cosine_loss=visual if model.visual_weight else None,
        loss=total,
        grad_norm=norm,
    )


def run_train(a, train, inputs, frozen, features):
    from a10_overfit import save_progress

    rows = {r["event"]: r for r in train}
    if a.checkpoint:
        original = read(a.run / "plan.json")
        init_sha = original["internvideo2_sha256"]
    else:
        init_sha = file_hash(a.init)
    plan = train_plan(a, train, inputs, init_sha)
    model = from_plan(plan)
    if a.init:
        model.encoder.init_internvideo2(a.init)
    model.to(a.device).train()
    opt = make_optimizer(model, a.lr)
    rule = TrainPatience(a.patience)
    batches = event_batches(list(rows), a.epochs, plan["seed"], a.ebs)
    path = a.run / "metrics.jsonl"
    if a.checkpoint:
        if a.checkpoint.resolve().parent != a.run.resolve() or original != plan:
            raise ValueError("Resume requires the original training directory and settings")
        offset = restore(a.checkpoint, model, opt, plan)
        lines = path.read_text().splitlines()[:offset]
        for line in lines:
            r = json.loads(line)
            rule.observe(r["step"], r["caption_ce"])
        if rule.step != offset or rule.stopped or offset == len(batches):
            raise ValueError("Missing history or run already finished")
        if any(
            int(f.stem.split("-")[1]) > offset
            for pattern in ("step-*.pt", "progress-*.pt")
            for f in a.run.glob(pattern)
        ):
            raise ValueError("Select the most recent checkpoint")
        # A terminated process may have printed further steps after the last durable state.
        tmp = path.with_suffix(".writing")
        tmp.write_text("".join(line + "\n" for line in lines))
        tmp.replace(path)
    else:
        store(a.run / "plan.json", plan)
    for step, keys in enumerate(batches[rule.step :], rule.step + 1):
        start = time.monotonic()
        result = train_step(
            model,
            opt,
            frozen,
            [rows[k] for k in keys],
            features,
            event_batch=a.event_batch,
            max_lm_tokens=a.max_lm_tokens,
        )
        rule.observe(step, result["caption_ce"])
        epoch = min(step * a.ebs // len(rows), a.epochs)
        previous_epoch = (step - 1) * a.ebs // len(rows)
        finished_epoch = epoch > previous_epoch
        metric = dict(
            **result,
            **rule.state(),
            total=len(batches),
            seconds=time.monotonic() - start,
            epoch=(step - 1) * a.ebs // len(rows) + 1,
            completed_epochs=epoch,
        )
        line = json.dumps(metric, allow_nan=False)
        with path.open("a") as out:
            out.write(line + "\n")
        print(line, flush=True)
        if finished_epoch or rule.stopped or step % a.save_every == 0 or step == 1:
            if finished_epoch or rule.stopped:
                dest = a.run / f"step-{step:06}.pt"
                save(dest, model, opt, step, plan)
            else:
                dest = a.run / f"progress-{step:06}.pt"
                save_progress(a.run, model, opt, step, plan)
            store(a.run / "latest.json", dict(checkpoint=dest.name, **rule.state()))
            for completed in range(previous_epoch + 1, epoch + 1):
                store(a.run / f"epoch-{completed:02}.json", dict(step=step, checkpoint=dest.name))
        if rule.stopped:
            break


@torch.no_grad()
def evaluate(a, test, inputs, frozen, features):
    ck = torch.load(a.checkpoint, weights_only=True, map_location="cpu", mmap=True)
    plan, step = ck["plan"], ck["step"]
    del ck
    if (
        plan["inputs"] != inputs
        or plan["vision"] != VISION
        or plan["memory"]["prompt"] != CONFIG["memory"]["prompt"]
    ):
        raise ValueError("Evaluation data, input features or prompt differ from training")
    model = load_windowed(a.checkpoint, a.device)
    records = []
    with (a.run / "test.jsonl").open("x") as output:
        for row in test:
            x = features(row)
            with torch.autocast(a.device, dtype=torch.bfloat16, enabled=a.device == "cuda"):
                memory, visual = model.encode_event(x, reconstruct=model.visual_weight > 0)
                prefix = model.prefix(memory)
            ce = frozen.caption_loss(prefix, row["caption"])
            # Use exactly the same projected tokens as NTP, with no caption input.
            text = generate_captions(frozen, prefix[None], a.max_new_tokens)[0]
            result = dict(
                event=row["event"],
                start_s=row["start_s"],
                end_s=row["end_s"],
                windows=len(memory),
                prefix_tokens=len(prefix),
                real_ce=float(ce),
                visual_cosine_loss=float(visual) if visual is not None else None,
                gt_caption=row["caption"],
                **text,
            )
            output.write(json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n")
            output.flush()
            records.append(result)
            del x, memory, prefix
    counts = Counter(" ".join(r["generated_caption"].lower().split()) for r in records)
    n = len(records)
    summary = dict(
        events=n,
        step=step,
        checkpoint=str(a.checkpoint),
        max_new_tokens=a.max_new_tokens,
        caption_ce=sum(r["real_ce"] for r in records) / n,
        visual_cosine_loss=(
            sum(r["visual_cosine_loss"] for r in records) / n if model.visual_weight else None
        ),
        duplicate_events=sum(v for v in counts.values() if v > 1),
        truncated=sum(r["finish_reason"] == "length" for r in records),
    )
    store(a.run / "evaluation.json", summary)
    print(json.dumps(summary), flush=True)


def main(a):
    train, test, sources = manifests(a.bundle)
    if a.mode == "audit":
        report = {
            name: describe(rows, a.window_seconds, a.queries)
            for name, rows in (("train", train), ("test", test))
        }
        if a.features:
            feature_reader(a, train + test, sources)
        print(json.dumps(report, indent=2))
        return
    rows = (train if a.mode == "train" else test)[: a.limit]
    a.run.mkdir(parents=True, exist_ok=True)
    if not (a.checkpoint and a.mode == "train") and any(a.run.iterdir()):
        raise FileExistsError("Use a new output directory")
    inputs = {name: file_hash(a.bundle / name) for name in INPUTS}
    features = feature_reader(a, rows, sources) if a.features else None
    from backbone import FrozenQwen

    if a.device == "cuda" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA BF16 support required")
    frozen = FrozenQwen(
        a.qwen,
        a.device,
        torch.bfloat16,
        CONFIG["memory"]["prompt"],
        a.vision_file,
        vision_cfg=VISION,
        load_vision=not (a.features and a.vision_file),
        checkpoint_decoder=a.mode == "train",
    )
    if a.features:
        frozen.vision = None
    else:
        features = feature_reader(a, rows, sources, frozen)
    torch.manual_seed(TRAIN["seed"])
    action = run_train if a.mode == "train" else evaluate
    action(a, rows, inputs, frozen, features)


if __name__ == "__main__":
    main(arguments())

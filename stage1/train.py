"""Single-device Stage 1. Run with --help for inputs and training controls."""

import argparse
from copy import copy
from contextlib import nullcontext
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random
import time

import torch

from compressor import Stage1, encoder_checkpoint_options
from observe import examples

BASE = Path(__file__).resolve().parents[1]
CONFIG = json.loads((BASE / "config.json").read_text())
TRAIN = CONFIG["training"]


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["audit", "train", "eval"])
    p.add_argument("--labels", type=Path, default=BASE / CONFIG["data"]["labels"], dest="labels")
    p.add_argument("--splits", type=Path, default=BASE / "data/split.csv")
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--media", type=Path, help="Root containing Gemini_New_Annotation/")
    source.add_argument("--sample-map", type=Path, help="For a small local training subset only")
    p.add_argument("--qwen", type=Path, help="Local Qwen3.5-4B HF snapshot")
    p.add_argument("--vision-file", type=Path, help="Only for split text/vision cache")
    init = p.add_mutually_exclusive_group()
    init.add_argument("--internvideo2", type=Path, help="Query weights from fetch_internvideo2.py")
    init.add_argument("--blip", type=Path, help="instruct_blip_vicuna7b_trimmed.pth, LAVIS format")
    p.add_argument("--arm", choices=["A", "B", "A+B"], default=TRAIN["main"])
    p.add_argument("--device", choices=["cuda", "mps", "cpu"], default="cuda")
    p.add_argument("--block", type=int, default=4096, help="Spatial-temporal attention block size")
    add_visual_layernorm_argument(p)
    p.add_argument("--mps-stats", action="store_true", help="Log system-wide Apple GPU counters during updates")
    p.add_argument("--cpu-backbone", action="store_true", help="Run frozen Qwen on CPU with MPS training")
    p.add_argument("--eval-every", type=int, default=0, help="Paired loss curves every N updates (0 disables)")
    p.add_argument("--eval-limit", type=int, default=16, help="Fixed number of examples per split for curves")
    p.add_argument("--frame-batch", type=int, default=2, help="One-second groups per vision batch")
    p.add_argument("--batch", type=int, default=TRAIN["effective_batch_events"])
    p.add_argument("--epochs", type=int, default=TRAIN["epochs"])
    p.add_argument("--lr", type=float, default=TRAIN["lr"])
    p.add_argument("--save-every", type=int, default=100)
    p.add_argument("--run", type=Path, help="Checkpoint directory for training")
    init.add_argument(
        "--checkpoint", type=Path, help="Resume from a completed optimizer update, or evaluate"
    )
    p.add_argument("--limit", type=int, help="Explicit small subset for debugging")
    a = p.parse_args()
    if (
        min(a.frame_batch, a.block, a.batch, a.epochs, a.lr, a.save_every, a.limit or 1) <= 0
        or a.limit == 0 or a.eval_limit <= 0 or a.eval_every < 0
    ):
        p.error("Positive sizes, learning rate and intervals required")
    if a.mps_stats and (a.device != "mps" or a.mode != "train"):
        p.error("--mps-stats requires train --device mps")
    if a.cpu_backbone and a.device != "mps":
        p.error("--cpu-backbone requires --device mps")
    if a.eval_every and (a.mode != "train" or a.sample_map):
        p.error("--eval-every is for train with --media and separate validation data")
    if a.mode != "audit" and not a.qwen:
        p.error("Specify --qwen")
    if a.mode == "train" and (not a.run or not (a.blip or a.internvideo2 or a.checkpoint)):
        p.error("Training requires --run and one of --internvideo2, --blip, --checkpoint")
    if a.mode == "eval" and (not (a.checkpoint or a.internvideo2 or a.blip) or a.sample_map):
        p.error("Evaluation requires initialization or checkpoint and --media for validation videos")
    return a


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def add_visual_layernorm_argument(parser):
    parser.add_argument(
        "--visual-layernorm", action=argparse.BooleanOptionalAction, default=None,
        help="Normalize each adapted visual token before time encoding (on for new runs)",
    )


def select_visual_layernorm(requested, previous=None):
    """Keep the original architecture when resuming an existing run."""
    if previous is None:
        return requested if requested is not None else True
    stored = previous.get("visual_layernorm", False)
    if requested is not None and requested != stored:
        raise ValueError("A different visual normalization setting requires a new run")
    return stored


def manifest(a):
    split = "validation" if a.mode == "eval" else "train"
    events = list(examples(a.labels, a.splits, a.media or a.sample_map.parent, split, a.sample_map))
    if a.limit:
        events = events[: a.limit]
    paths = {e.video for e in events}
    missing = [p for p in paths if not p.is_file()]
    counts = dict(
        split=split,
        clips=len(paths),
        events=len(events),
        missing_clips=len(missing),
        fps=a.fps,
        frames=sum(e.end - e.start for e in events) * a.fps,
        groups=sum(e.end - e.start for e in events),
        sources=Counter(e.uid[:3] for e in events),
    )
    print(json.dumps(counts), flush=True)
    if a.mode != "audit" and (missing or not events):
        raise ValueError(f"Incomplete {split} media. First missing files: {missing[:3]}")
    return events


def make_optimizer(net, lr, **kwargs):
    decay, exempt = [], []
    for name, param in net.named_parameters():
        if param.requires_grad:
            no_decay = param.ndim < 2 or any(s in name for s in ("bias", "ln", "bn"))
            (exempt if no_decay else decay).append(param)
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": TRAIN["weight_decay"]},
         {"params": exempt, "weight_decay": 0.0}],
        lr=lr, betas=tuple(TRAIN["betas"]), **kwargs,
    )


def warmup_updates(total):
    return math.ceil(total * TRAIN["warmup_fraction"])


def lr_at(update, total, base, *, decay=True):
    """One-based optimizer update, including partial batches, independent of microbatch splits."""
    if not 1 <= update <= total:
        raise ValueError("Update outside the training plan")
    warm = warmup_updates(total)
    if update <= warm:
        start = TRAIN["warmup_lr"]
        return start + (base - start) * update / warm
    if not decay:
        return base
    floor = TRAIN["min_lr"]
    # Reach the floor after the last update, so the final batch still trains.
    progress = (update - warm) / (total - warm + 1)
    return floor + (base - floor) * (1 + math.cos(math.pi * progress)) / 2


def gradient_norm(net):
    limit = TRAIN["grad_clip_norm"]
    return torch.nn.utils.clip_grad_norm_(
        net.parameters(), math.inf if limit is None else limit, error_if_nonfinite=True
    )


def compute(net, frozen, event, frame_batch):
    with torch.no_grad():
        frames = frozen.encode(event, frame_batch).to(next(net.parameters()).device)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=frames.is_cuda):
        return net(frames, frozen, event.caption)


def group(net, frozen, batch, frame_batch, train):
    totals = Counter()
    for e in batch:
        try:
            with torch.set_grad_enabled(train):
                out = compute(net, frozen, e, frame_batch)
                loss = sum(out.values()) / len(batch)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite loss")
                if train:
                    loss.backward()
                for key, val in out.items():
                    totals[key] += val.detach().item() / len(batch)
                del out, loss
        except Exception as exc:
            raise RuntimeError(f"{e.uid} event {e.index}, {e.start}-{e.end}s at {e.video}") from exc
    return dict(totals)


def save(path, net, opt, step, plan):
    if path.exists():
        raise FileExistsError(path)
    tmp = path.with_suffix(".partial")
    torch.save(
        dict(
            model=net.state_dict(),
            optimizer=opt.state_dict(),
            step=step,
            plan=plan,
            rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state() if plan["device"] == "cuda" else None,
            mps_rng=torch.mps.get_rng_state() if plan["device"] == "mps" else None,
        ),
        tmp,
    )
    tmp.replace(path)


def restore(path, net, opt=None, plan=None):
    state = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    if opt is not None and plan != state["plan"]:
        raise ValueError("Resume settings/data differ from the original run")
    net.load_state_dict(state["model"], strict=True)
    if opt is not None:
        opt.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"])
        if state["cuda_rng"] is not None:
            torch.cuda.set_rng_state(state["cuda_rng"])
        if state.get("mps_rng") is not None:
            torch.mps.set_rng_state(state["mps_rng"])
    return state["step"]


def paired_eval(net, frozen, train_events, val_events, frame_batch, step):
    """Same samples at every step. No dropout or gradient updates, including on train."""
    previous = net.training
    net.eval()
    try:
        scores = {
            key: sum(group(net, frozen, batch, frame_batch, False).values())
            for key, batch in [("train_eval", train_events), ("validation", val_events)]
        }
    finally:
        net.train(previous)
    return dict(step=step, n_train=len(train_events), n_val=len(val_events), **scores)


def main(a):
    # Old 1 FPS checkpoints used a learned temporal projection. Keep their entire input path.
    a.fps = CONFIG["vision"]["fps"]
    vision_cfg = CONFIG["vision"]
    requested_norm = getattr(a, "visual_layernorm", None)
    if a.checkpoint:
        state = torch.load(a.checkpoint, weights_only=True, map_location="cpu", mmap=True)
        previous = state["plan"]
        a.fps = previous.get("fps", previous.get("vision", {}).get("fps", 1))
        if a.mode == "eval":
            # Earlier paired checkpoints used the original video resolution.
            vision_cfg = previous.get("vision", {**vision_cfg, "target_wh": None})
        encoder_options = encoder_checkpoint_options(state)
        if a.fps not in (1, 2) or (a.fps == 1) != encoder_options["project_time"]:
            raise ValueError("Incompatible checkpoint sampling and time encoding")
        select_visual_layernorm(requested_norm, encoder_options)
        del state
    else:
        encoder_options = dict(visual_layernorm=select_visual_layernorm(requested_norm))
    events = manifest(a)
    if a.mode == "audit":
        return
    if a.device == "cuda" and (not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()):
        raise RuntimeError("CUDA BF16 support required for GPU run")
    if a.device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS unavailable. Check Metal access in the current process.")
    from backbone import FrozenQwen

    interval = getattr(a, "eval_every", 0)
    if interval:
        from curves import render

        val_args = copy(a)
        val_args.mode, val_args.limit = "eval", a.eval_limit
        val_events = manifest(val_args)
        train_events = events[:a.eval_limit]
        if {e.video for e in events} & {e.video for e in val_events}:
            raise ValueError("Training and validation clips overlap")

    seed = TRAIN["seed"]
    torch.manual_seed(seed)
    net = Stage1(a.arm, a.block, **encoder_options)
    if a.checkpoint:
        if "segmentation" in previous:
            from segmentation import SegmentationHead
            net.segmentation = SegmentationHead()
        keys = ("internvideo2_sha256", "blip_sha256", "initialization_sha256")
        key = next((name for name in keys if name in previous), None)
        if key is None:
            raise ValueError("Checkpoint plan is missing the initialization SHA-256")
        # Keep the original key for the strict resume plan comparison.
        initialization = {key: previous[key]}
        del previous
    elif a.blip:
        net.encoder.init_blip(a.blip)
        initialization = {"blip_sha256": digest(a.blip)}
    else:
        net.encoder.init_internvideo2(a.internvideo2)
        initialization = {"internvideo2_sha256": digest(a.internvideo2)}
    net.to(a.device)
    frozen_device = "cpu" if getattr(a, "cpu_backbone", False) else a.device
    frozen = FrozenQwen(
        a.qwen, frozen_device, torch.bfloat16, CONFIG["memory"]["prompt"], a.vision_file,
        paired=(a.fps == 2), vision_cfg=vision_cfg,
    )
    if a.mode == "eval":
        step = restore(a.checkpoint, net) if a.checkpoint else 0
        net.eval()
        print(
            json.dumps(dict(validation=group(net, frozen, events, a.frame_batch, False), step=step))
        )
        return

    steps = math.ceil(len(events) / a.batch)
    total = steps * a.epochs
    plan = dict(
        arm=a.arm,
        events=len(events),
        labels=digest(a.labels),
        split=digest(a.splits),
        subset=digest(a.sample_map) if a.sample_map else None,
        limit=a.limit,
        seed=seed,
        device=a.device,
        lr=a.lr,
        batch=a.batch,
        block=a.block,
        frame_batch=a.frame_batch,
        epochs=a.epochs,
        total=total,
        warmup_updates=warmup_updates(total),
        qwen=str(a.qwen.resolve()),
        prompt=CONFIG["memory"]["prompt"],
        settings=TRAIN,
        **initialization,
        vision_file=str(a.vision_file.resolve()) if a.vision_file else None,
    )
    if a.fps == 2:
        plan.update(fps=2, temporal_pe="fixed_sinusoidal", input_mode="nonoverlapping_pairs",
                    vision=vision_cfg)
    if encoder_options["visual_layernorm"]:
        plan["visual_layernorm"] = True
    if frozen_device != a.device:
        plan["frozen_device"] = frozen_device
    if interval:
        plan.update(eval_every=interval, eval_limit=a.eval_limit)
    opt = make_optimizer(net, a.lr)
    offset = restore(a.checkpoint, net, opt, plan) if a.checkpoint else 0
    a.run.mkdir(exist_ok=True, parents=True)
    if not a.checkpoint and any(a.run.iterdir()):
        raise FileExistsError("Use a new run directory or specify --checkpoint")
    (a.run / "plan.json").write_text(json.dumps(plan, indent=2))
    print(json.dumps(plan), flush=True)
    if offset >= total:
        raise ValueError(f"Checkpoint already completed all {total} updates")

    def record(row):
        print(json.dumps(row), flush=True)
        with (a.run / "metrics.jsonl").open("a") as f:
            f.write(json.dumps(row) + "\n")
        if interval:
            render(a.run)

    if interval:
        record(paired_eval(net, frozen, train_events, val_events, a.frame_batch, offset))
    started = time.monotonic()
    for epoch in range(offset // steps, a.epochs):
        order = list(events)
        random.Random(seed + epoch).shuffle(order)
        for i in range(max(offset - epoch * steps, 0), steps):
            batch = order[i * a.batch : (i + 1) * a.batch]
            step = epoch * steps + i
            for params in opt.param_groups:
                params["lr"] = lr_at(step + 1, total, a.lr)
            opt.zero_grad(set_to_none=True)
            monitor = nullcontext()
            if getattr(a, "mps_stats", False):
                from mps_stats import MPSStats
                monitor = MPSStats(a.run / "gpu.csv", step + 1)
            with monitor as usage:
                metrics = group(net, frozen, batch, a.frame_batch, True)
                norm = gradient_norm(net)
                opt.step()
                if a.device == "mps":
                    torch.mps.synchronize()
            done = step + 1
            elapsed = time.monotonic() - started
            progress = dict(
                update=done,
                total=total,
                epoch=epoch + 1,
                events=len(batch),
                lr=opt.param_groups[0]["lr"],
                grad_norm=float(norm),
                loss=metrics,
                updates_per_s=(done - offset) / elapsed,
                eta_s=elapsed * (total - done) / (done - offset),
            )
            if usage is not None:
                progress.update(usage.summary())
            record(progress)
            if i + 1 == steps or done % a.save_every == 0:
                name = f"epoch-{epoch+1:03}.pt" if i + 1 == steps else f"step-{done:06}.pt"
                save(a.run / name, net, opt, done, plan)
            if interval and (done % interval == 0 or done == total):
                opt.zero_grad(set_to_none=True)
                record(paired_eval(net, frozen, train_events, val_events, a.frame_batch, done))


if __name__ == "__main__":
    main(arguments())

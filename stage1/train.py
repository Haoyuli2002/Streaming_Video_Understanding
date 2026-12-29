"""One-GPU Stage 1. Run with --help for inputs and training controls."""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random
import time

import torch

from compressor import Stage1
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
    p.add_argument("--blip", type=Path, help="instruct_blip_vicuna7b_trimmed.pth, LAVIS format")
    p.add_argument("--arm", choices=["A", "B", "A+B"], default=TRAIN["main"])
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--block", type=int, default=4096, help="Spatial-temporal attention block size")
    p.add_argument("--frame-batch", type=int, default=2)
    p.add_argument("--batch", type=int, default=TRAIN["effective_batch_events"])
    p.add_argument("--epochs", type=int, default=TRAIN["epochs"])
    p.add_argument("--lr", type=float, default=TRAIN["lr"])
    p.add_argument("--save-every", type=int, default=100)
    p.add_argument("--run", type=Path, help="Checkpoint directory for training")
    p.add_argument(
        "--checkpoint", type=Path, help="Resume from a completed optimizer update, or evaluate"
    )
    p.add_argument("--limit", type=int, help="Explicit small subset for debugging")
    a = p.parse_args()
    if (
        min(a.frame_batch, a.block, a.batch, a.epochs, a.lr, a.save_every, a.limit or 1) <= 0
        or a.limit == 0
    ):
        p.error("Positive sizes, learning rate and intervals required")
    if a.mode != "audit" and not a.qwen:
        p.error("Specify --qwen")
    if a.checkpoint and a.blip:
        p.error("Choose either --checkpoint for resume or --blip for initialization")
    if a.mode == "train" and (not a.run or not (a.blip or a.checkpoint)):
        p.error("Training requires --run and either --blip or --checkpoint")
    if a.mode == "eval" and (not a.checkpoint or a.sample_map):
        p.error("Evaluation requires --checkpoint and --media for validation videos")
    return a


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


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
        frames=sum(e.end - e.start for e in events),
        sources=Counter(e.uid[:3] for e in events),
    )
    print(json.dumps(counts), flush=True)
    if a.mode != "audit" and (missing or not events):
        raise ValueError(f"Incomplete {split} media. First missing files: {missing[:3]}")
    return events


def lr_at(step, total, base):
    warm = math.ceil(total * TRAIN["warmup_fraction"])
    if step < warm:
        return base * (step + 1) / warm
    return base * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm))) / 2


def compute(net, frozen, event, frame_batch):
    with torch.no_grad():
        frames = frozen.encode(event, frame_batch)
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
    return state["step"]


def main(a):
    events = manifest(a)
    if a.mode == "audit":
        return
    if a.device == "cuda" and (not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()):
        raise RuntimeError("CUDA BF16 support required for GPU run")
    from backbone import FrozenQwen

    seed = TRAIN["seed"]
    torch.manual_seed(seed)
    net = Stage1(a.arm, a.block)
    if not a.checkpoint:
        net.encoder.init_blip(a.blip)
        init_hash = digest(a.blip)
    else:
        init_hash = torch.load(a.checkpoint, weights_only=True, map_location="cpu", mmap=True)[
            "plan"
        ]["blip_sha256"]
    net.to(a.device)
    frozen = FrozenQwen(a.qwen, a.device, torch.bfloat16, CONFIG["memory"]["prompt"], a.vision_file)
    if a.mode == "eval":
        step = restore(a.checkpoint, net)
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
        qwen=str(a.qwen.resolve()),
        prompt=CONFIG["memory"]["prompt"],
        settings=TRAIN,
        blip_sha256=init_hash,
        vision_file=str(a.vision_file.resolve()) if a.vision_file else None,
    )
    opt = torch.optim.AdamW(
        net.parameters(), lr=a.lr, weight_decay=TRAIN["weight_decay"], betas=tuple(TRAIN["betas"])
    )
    offset = restore(a.checkpoint, net, opt, plan) if a.checkpoint else 0
    a.run.mkdir(exist_ok=True, parents=True)
    if not a.checkpoint and any(a.run.iterdir()):
        raise FileExistsError("Use a new run directory or specify --checkpoint")
    (a.run / "plan.json").write_text(json.dumps(plan, indent=2))
    print(json.dumps(plan), flush=True)
    if offset >= total:
        raise ValueError(f"Checkpoint already completed all {total} updates")
    started = time.monotonic()
    for epoch in range(offset // steps, a.epochs):
        order = list(events)
        random.Random(seed + epoch).shuffle(order)
        for i in range(max(offset - epoch * steps, 0), steps):
            batch = order[i * a.batch : (i + 1) * a.batch]
            step = epoch * steps + i
            opt.param_groups[0]["lr"] = lr_at(step, total, a.lr)
            opt.zero_grad(set_to_none=True)
            metrics = group(net, frozen, batch, a.frame_batch, True)
            norm = torch.nn.utils.clip_grad_norm_(
                net.parameters(), TRAIN["grad_clip_norm"], error_if_nonfinite=True
            )
            opt.step()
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
            print(json.dumps(progress), flush=True)
            with (a.run / "metrics.jsonl").open("a") as f:
                f.write(json.dumps(progress) + "\n")
            if i + 1 == steps or done % a.save_every == 0:
                name = f"epoch-{epoch+1:03}.pt" if i + 1 == steps else f"step-{done:06}.pt"
                save(a.run / name, net, opt, done, plan)


if __name__ == "__main__":
    main(arguments())

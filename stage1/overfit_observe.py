"""Single-video memorization check using cached, pre-adapter Observe features."""
import argparse
import collections
import fcntl
import json
import math
import os
from pathlib import Path
import statistics
import time

import torch

from curves import render
from generation import release_mps, MAX_NEW_TOKENS
from local_batch import models, losses, Memory, MPSStats
from run_observe import (dataset, key, prefix_file, epoch_batches, microbatches, evaluate_split,
                         generate_test, append, write_json)
from train import (CONFIG, TRAIN, add_visual_layernorm_argument, digest, gradient_norm, lr_at,
                   restore, save, select_visual_layernorm, warmup_updates)


def read(path):
    return [json.loads(s) for s in path.read_text().splitlines() if s.strip()]


def inputs(args):
    source = json.loads((args.source/"plan.json").read_text())
    if (source["vision"] != CONFIG["vision"] or args.uid not in source["video_ids"]["train"]
            or source["labels_sha256"] != digest(args.data/"events.jsonl.gz")
            or source["split_sha256"] != digest(args.data/"split.csv")
            or source["internvideo2_sha256"] != digest(args.init)
            or source["cached_vision_sha256"] != digest(args.vision)):
        raise ValueError("Check the training subset, ViT cache and model paths")
    es = [e for e in dataset(args.data, source["video_ids"])["train"] if e.uid == args.uid]
    if len(es) < 2 or len({e.video for e in es}) != 1:
        raise ValueError("Select exactly one training video with multiple Observes")
    features = {}
    for e in es:
        path = prefix_file(args.source/"train_features", key(e))
        f = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
        if f.ndim != 4 or f.size(0) != e.end-e.start or f.size(-1) != 2560 or not torch.isfinite(f).all():
            raise ValueError(f"Bad ViT cache for {key(e)}")
        features[key(e)] = f
    return source, es, features


@torch.no_grad()
def evaluate(net, lm, es, epoch, run, status):
    folder = run / f"epoch-{epoch:03}"
    folder.mkdir(exist_ok=True)
    if (folder/"summary.json").exists():
        return
    net.eval()
    release_mps()
    def report(phase):
        return lambda **kwargs: status(phase, epoch=epoch, **kwargs)
    directory = folder/"prefixes"
    rows = evaluate_split(net, lm, es, folder/"ntp.jsonl", 2, report("ntp"), prefix_dir=directory)
    # Greedy decoding receives the projected queries and the fixed prompt only.
    rows = generate_test(lm, rows, directory, folder/"captions.jsonl", 4, "mps", report("generation"))
    if len(rows) != len(es) or any(r["generation_device"] != "mps" for r in rows):
        raise RuntimeError("Incomplete evaluation")
    # Keep target captions fixed and cyclically swap complete event prefixes.
    status("swap", epoch=epoch)
    for i in range(0, len(rows), 2):
        chunk = rows[i:i+2]
        ids = [rows[(i+j+1) % len(rows)]["event"] for j in range(len(chunk))]
        bank = torch.stack([torch.load(prefix_file(directory, k), weights_only=True,
                                       map_location="cpu") for k in ids])
        scores = lm.batch_caption_loss(bank, [r["gt_caption"] for r in chunk]).tolist()
        for r, idx, loss in zip(chunk, ids, scores, strict=True):
            r.update(swapped_event=idx, swapped_loss=loss, epoch=epoch)
    (folder/"paired.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False)+"\n" for r in rows))
    counts = collections.Counter(r["generated_caption"].strip() for r in rows)
    stats = dict(epoch=epoch, events=len(rows), ntp=statistics.mean(r["ntp_loss"] for r in rows),
                 swapped=statistics.mean(r["swapped_loss"] for r in rows),
                 swap_higher=sum(r["swapped_loss"] > r["ntp_loss"] for r in rows),
                 unique=len(counts), most_common=max(counts.values()),
                 exact=sum(r["generated_caption"].strip()==r["gt_caption"].strip() for r in rows),
                 truncated=sum(r["finish_reason"]=="length" for r in rows))
    write_json(folder/"summary.json", stats)
    print("Evaluation", stats, flush=True)
    net.train()
    release_mps()


def fit(args):
    torch.set_num_threads(5)
    torch.mps.set_per_process_memory_fraction(1.)
    run = args.run
    plan_path = run/"plan.json"
    previous = json.loads(plan_path.read_text()) if plan_path.exists() else None
    visual_layernorm = select_visual_layernorm(args.visual_layernorm, previous)
    source, es, features = inputs(args)
    bs, ga = TRAIN["batch_size"], TRAIN["gradient_accumulation_steps"]
    steps = math.ceil(len(es)/(bs*ga))
    total = steps*args.epochs
    memory = dict(CONFIG["memory"])
    if not args.temporal_pe:
        memory["positions"] = "none"
    plan = dict(arm="A", device="mps", frozen_device="mps", vision_device=None, block=2048,
                vision=CONFIG["vision"], memory=memory,
                training={**TRAIN, "epochs":args.epochs, "precision":"FP32 Q-Former, BF16 frozen Qwen",
                          "event_order":"seeded shuffle, then sorted by duration in pools of 16"},
                updates=total, updates_per_epoch=steps, warmup_updates=warmup_updates(total),
                eval_every=0, generation_every_epochs=args.every, generation_max_tokens=MAX_NEW_TOKENS,
                video_ids={"train":[args.uid]}, video=es[0].video.name, events={"train":len(es)},
                vision_cache_from=args.source.name,
                **{k:source[k] for k in ("labels_sha256","split_sha256","cached_vision_sha256","internvideo2_sha256")})
    if visual_layernorm:
        plan["visual_layernorm"] = True
    if args.no_dropout:
        plan["training"]["dropout"] = 0.0
    if args.no_lr_decay:
        plan["training"]["schedule"] = "linear_warmup_constant"
    if previous is not None and previous != plan:
        raise ValueError("Different plan in this directory")
    write_json(plan_path, plan)
    def status(phase, **detail):
        write_json(run/"status.json", dict(time=time.strftime("%F %T %Z"), phase=phase,
                   updates=total, device="mps", **detail))
    status("loading", events=len(es))
    print("Verified",args.uid,plan["video"],len(es),"Observes",total,"updates",flush=True)
    net, lm, opt = models(args.qwen, args.vision, args.init, cached_lm="mps",
                          temporal_pe=args.temporal_pe, visual_layernorm=visual_layernorm,
                          dropout=0.0 if args.no_dropout else 0.1)
    assert lm.vision is None
    lm.encode = lambda e, batch: features[key(e)]
    checkpoint, metrics = run/"latest.pt", run/"metrics.jsonl"
    start = restore(checkpoint, net, opt, plan) if checkpoint.is_file() else 0
    if metrics.exists():
        records = [r for r in read(metrics) if r["update"] <= start]
        assert [r["update"] for r in records] == list(range(1,start+1))
        metrics.write_text("".join(json.dumps(r)+"\n" for r in records))
    tokens = {key(e): len(lm.ids(e.caption))+len(lm.before)+len(lm.after)+32 for e in es}
    def assess(epoch):
        folder=run/f"epoch-{epoch:03}"
        folder.mkdir(exist_ok=True)
        if not (folder/"checkpoint.pt").exists():
            os.link(checkpoint, folder/"checkpoint.pt")
        evaluate(net, lm, es, epoch, run, status)
    if start and start % (steps*args.every) == 0:
        assess(start//steps)
    for step, (ep, batch) in enumerate(epoch_batches(es, bs, ga, args.epochs), 1):
        if step <= start:
            continue
        net.train()
        lr = lr_at(step,total,TRAIN["lr"],decay=not args.no_lr_decay)
        for group in opt.param_groups:
            group["lr"]=lr
        scores, sizes = [], []
        with Memory() as mem, MPSStats(run/"gpu.csv",step,period=1) as gpu:
            opt.zero_grad(set_to_none=True)
            for micro in microbatches(batch,bs,tokens,bs):
                status("train",epoch=ep+1,update=step,lr=lr,completed=len(scores),
                       events=list(map(key,micro)))
                torch.mps.empty_cache()
                vals = losses(net,lm,[features[key(e)] for e in micro],[e.caption for e in micro])
                if not torch.isfinite(vals).all():
                    raise FloatingPointError(f"Nonfinite loss at update {step}")
                (vals.sum()/len(batch)).backward()
                scores.extend(vals.detach().tolist())
                sizes.append(len(micro))
                del vals
                torch.mps.synchronize()
            norm=float(gradient_norm(net))
            opt.step()
            torch.mps.synchronize()
            opt.zero_grad(set_to_none=True)
        record=dict(update=step,epoch=ep+1,lr=lr,events=list(map(key,batch)),microbatches=sizes,
                    grad_norm=norm,loss={"caption":statistics.mean(scores)},**mem.stats(),**gpu.summary())
        append(metrics, record)
        print(time.strftime("%T"),"update",step,"loss",record["loss"],"seconds",record["seconds"],flush=True)
        if step==1 or step%steps==0:
            tmp=run/"next.pt"
            save(tmp, net, opt, step, plan)
            tmp.replace(checkpoint)
            render(run)
        if step % (steps*args.every)==0:
            assess(ep+1)
    status("complete",epoch=args.epochs,update=total)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("source","run","data","init","qwen","vision"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--uid",required=True)
    p.add_argument("--epochs",type=int,default=50)
    p.add_argument("--every",type=int,default=10)
    add_visual_layernorm_argument(p)
    p.add_argument("--temporal-pe", action="store_true", help="Add fixed positions after visual normalization")
    p.add_argument("--no-dropout", action="store_true", help="Disable Q-Former dropout in the memorization check")
    p.add_argument("--no-lr-decay", action="store_true", help="Keep the base learning rate after linear warmup")
    args=p.parse_args()
    if args.every<1 or args.epochs<1 or args.epochs%args.every:
        p.error("Expected complete intervals of --every epochs")
    args.run.mkdir(parents=True,exist_ok=True)
    with (args.run/".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        fit(args)


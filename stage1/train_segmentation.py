"""Train and evaluate the Observe100 boundary head using frozen one-second ViT grids."""
from collections import defaultdict
import json
import math
from pathlib import Path
import random

import torch
from torch import nn
import torch.nn.functional as F

from a10_overfit import cached_feature, checkpoint_record, load_feature
from observe import Observe
from segmentation import BoundaryTraining, CUT, SegmentationHead, match_boundaries, timelines
from train import make_optimizer, restore, save

EPOCHS, BATCH, LR = 3, 24, 1e-4
SEED = 42


class NormalizedHead(SegmentationHead):
    def __init__(self, width=2560, heads=8, head_dim=64):
        super().__init__(width, heads, head_dim)
        self.visual_norm = nn.LayerNorm(width)
        self.spatial_scale = nn.Parameter(torch.tensor(0.1))
        nn.init.normal_(self.types, std=0.20)

    def inputs(self, mean, previous, current):
        return tuple(self.visual_norm(x.float()).to(x.dtype) for x in (mean, previous, current))


def examples(rows, bundle):
    for row in rows:
        key = row["event"]
        uid, i = key.split("/")
        yield key, Observe(uid, int(i), bundle / row["file"], row["start_s"], row["end_s"], row["caption"])


@torch.no_grad()
def rank_continue_points(data, device):
    """Rank valid in-event negatives within each source clip using two cosine changes."""
    pools = defaultdict(list)
    for key, frames in data.features.items():
        if len(frames) < 2:
            continue
        tokens = frames.to(device=device, dtype=torch.float32).flatten(1)
        now = tokens[1:]
        earlier = tokens[:-1]
        previous_similarity = F.cosine_similarity(now, earlier, dim=-1)
        history_similarity = F.cosine_similarity(now, earlier.cumsum(0), dim=-1)
        changes = (1-torch.minimum(previous_similarity, history_similarity)).tolist()
        uid = key.split("/")[0]
        pools[uid].extend((change, key, second) for second, change in enumerate(changes, 1))
    return {uid: [(key, second) for _, key, second in sorted(scored, reverse=True)]
            for uid, scored in pools.items()}


def sample_continue_points(data, ranked, epoch):
    """Each hard draw is from the same clip as one of the selected positive anchors."""
    rng = random.Random(SEED+epoch)
    cuts = [key for key, prev in data.previous.items() if prev is not None]
    hard_count = (len(cuts)+1)//2
    selected_anchors = defaultdict(int)
    for key in rng.sample(cuts, hard_count):
        selected_anchors[key.split("/")[0]] += 1
    hard = []
    for uid, need in sorted(selected_anchors.items()):
        candidates = ranked[uid]
        pool = candidates[:max(need, (len(candidates)+3)//4)]
        hard.extend(rng.sample(pool, need))
    excluded = set(hard)
    remaining = [point for uid in sorted(ranked) for point in ranked[uid] if point not in excluded]
    random_points = rng.sample(remaining, len(cuts)-hard_count)
    selected = defaultdict(set)
    for key, second in hard + random_points:
        selected[key].add(second)
    return selected, dict(hard=hard, random=random_points, cut_anchors_by_video=dict(selected_anchors))


def batches(data, device, epoch, batch_size=BATCH, *, continues=None):
    by_grid = defaultdict(list)
    for key, frames in data.features.items():
        by_grid[frames.shape[1:]].append(key)

    rng = random.Random(SEED+epoch)
    grids = list(by_grid.values())
    rng.shuffle(grids)
    for keys in grids:
        rng.shuffle(keys)
        bucket, count = [], 0
        for key in keys:
            offset = 1
            keep = continues.get(key, ()) if continues is not None else ()
            for mean, prev, now, action in data.chunks(key, device, batch_size):
                if continues is not None and action != CUT:
                    indices = [i for i in range(len(now)) if offset+i in keep]
                    offset += len(now)
                    if not indices:
                        continue
                    mean, prev, now = mean[indices], prev[indices], now[indices]
                labels = torch.full((len(now),), action, dtype=torch.long, device=device)
                bucket.append((mean, prev, now, labels))
                count += len(now)
                if count >= 4*batch_size:
                    stacked = [torch.cat(a) for a in zip(*bucket, strict=True)]
                    order = torch.randperm(count, device=device)
                    for idx in order.split(batch_size):
                        yield tuple(value[idx] for value in stacked)
                    bucket, count = [], 0
        if bucket:
            stacked = [torch.cat(a) for a in zip(*bucket, strict=True)]
            order = torch.randperm(count, device=device)
            for idx in order.split(batch_size):
                yield tuple(value[idx] for value in stacked)


@torch.no_grad()
def replay(model, seconds):
    """Update the event mean only after the current argmax decision."""
    count = torch.ones((), dtype=torch.int64, device=seconds.device)
    total = seconds[0].float().clone()
    detected = []
    with torch.autocast(seconds.device.type, dtype=torch.bfloat16, enabled=seconds.is_cuda):
        for i in range(1, len(seconds)):
            frame = seconds[i]
            mean = (total/count).to(frame.dtype)
            logits = model(mean[None], seconds[i-1:i], seconds[i:i+1])[0]
            cut = logits[CUT] > logits[0]
            detected.append(cut)
            total = torch.where(cut, frame.float(), total+frame)
            count = torch.where(cut, 1, count+1)
    return (torch.stack(detected).nonzero().flatten().add(1).cpu().tolist() if detected else [])


def boundary_metrics(predicted, reference):
    return [2*match_boundaries(predicted, reference, tol)/max(1, len(predicted)+len(reference))
            for tol in (0, 1, 2)]


@torch.no_grad()
def evaluate(model, rows, features):
    model.eval()
    device = next(model.parameters()).device
    per_video = {}
    for uid, spans in sorted(timelines(rows, features).items()):
        start = spans[0][0]
        seconds = torch.cat([features[key] for _, _, key in spans]).to(device)
        reference = [t-start for t, _, _ in spans[1:]]
        predicted = replay(model, seconds)
        fixed = list(range(5, len(seconds), 5))
        per_video[uid] = dict(seconds=len(seconds), reference=reference, predicted=predicted,
                              fixed5=fixed, f1=boundary_metrics(predicted, reference),
                              fixed5_f1=boundary_metrics(fixed, reference))
    seconds = sum(r["seconds"] for r in per_video.values())
    cuts = sum(len(r["predicted"]) for r in per_video.values())
    positives = sum(len(r["reference"]) for r in per_video.values())
    def aggregate(key):
        return [2*sum(match_boundaries(r[key], r["reference"], tol) for r in per_video.values())
                /max(1, sum(len(r[key]) for r in per_video.values())+positives) for tol in (0, 1, 2)]

    return dict(per_video=per_video, f1=aggregate("predicted"), fixed5_f1=aggregate("fixed5"),
                macro_f1=[sum(r["f1"][i] for r in per_video.values())/len(per_video) for i in range(3)],
                predicted_cuts=cuts, gt_cuts=positives, cuts_per_minute=60*cuts/seconds,
                gt_cuts_per_minute=60*positives/seconds)


def vision_only(snapshot):
    """Load only the frozen vision tower from the exact pinned Qwen snapshot."""
    from accelerate import init_empty_weights
    from safetensors.torch import safe_open
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Config, Qwen3_5VisionModel
    from backbone import FrozenQwen, Qwen3VLVideoProcessor, VisionPatchLinear
    from train import CONFIG

    snapshot = Path(snapshot)
    prefix = "model.visual."
    shards = defaultdict(list)
    index = json.loads((snapshot/"model.safetensors.index.json").read_text())["weight_map"]
    for key, shard in index.items():
        if key.startswith(prefix):
            shards[shard].append(key)
    weights = {}
    cfg = Qwen3_5Config.from_pretrained(snapshot, local_files_only=True)
    cfg.vision_config._attn_implementation = "sdpa"
    for shard, keys in shards.items():
        with safe_open(snapshot/shard, framework="pt", device="cpu") as f:
            weights.update({k.removeprefix(prefix):f.get_tensor(k) for k in keys})
    with init_empty_weights():
        encoder = Qwen3_5VisionModel(cfg.vision_config)
    encoder.load_state_dict(weights, assign=True)
    encoder = encoder.eval().requires_grad_(False).to("cuda")
    if encoder.dtype != torch.bfloat16:
        raise ValueError(f"Expected BF16 snapshot parameters, got {encoder.dtype}")
    encoder.patch_embed = VisionPatchLinear(encoder.patch_embed.proj)
    provider = FrozenQwen.__new__(FrozenQwen)
    nn.Module.__init__(provider)
    provider.vision, provider.paired = encoder, True
    args = CONFIG["vision"]
    provider.target_wh = args["target_wh"]
    provider.processor = Qwen3VLVideoProcessor(
        size={"shortest_edge": args["min_pixels"], "longest_edge": args["max_pixels"]})
    return provider


def train(bundle, snapshot, checkpoints, reusable, *, cut_weight=None, evaluation_cache=None,
          balanced_sampling=False):
    import shutil
    import tempfile
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    parts = {split:json.loads((bundle/file).read_text()) for split, file in
             (("train","events.json"),("val","validation-events.json"),("test","test-events.json"))}
    with tempfile.TemporaryDirectory() as work:
        train_features = {}
        for i, (key, example) in enumerate(examples(parts["train"], bundle), 1):
            name = example.uid+"_"+str(example.index)+".pt"
            path = Path(work)/name
            shutil.copyfile(reusable/"train-features"/name, path)
            train_features[key] = load_feature(path, example, mmap=True)
            if i%64 == 0 or i == len(parts["train"]):
                yield "status", dict(phase="loading_train_cache", loaded=i,total=len(parts["train"]))
        data = BoundaryTraining(parts["train"], train_features)
        if (len(data.features),data.positives,data.negatives)!=(769,689,22039):
            raise ValueError("Unexpected Observe100 training split")
        if balanced_sampling and cut_weight is not None:
            raise ValueError("Balanced sampling uses equal class weights")
        positive_weight = 1. if balanced_sampling else (data.cut_weight if cut_weight is None else cut_weight)
        if not math.isfinite(positive_weight) or positive_weight <= 0:
            raise ValueError("CUT loss weight must be finite and positive")
        model = NormalizedHead().cuda()
        opt = make_optimizer(model, LR, fused=True)
        plan = dict(epochs=EPOCHS, batch=BATCH, lr=LR, clip_norm=1., seed=SEED, device="cuda",
                    train_cut=data.positives, train_continue=data.negatives, cut_weight=positive_weight,
                    decision="CUT logit > CONTINUE logit", visual_layernorm=True,
                    spatial_scale_init=0.1, type_std=0.2, best_metric="val macro F1 at 1s")
        points = data.positives + data.negatives
        if balanced_sampling:
            points = 2*data.positives
            plan.update(decisions_per_epoch=points, continue_draws_per_epoch=data.positives,
                        hard_draws_per_epoch=(data.positives+1)//2,
                        random_draws_per_epoch=data.positives//2, resample_each_epoch=True,
                        hard_pool="top quartile of same-video negatives by max of adjacent/history cosine distance")
        yield "plan", plan
        if balanced_sampling:
            yield "status", dict(phase="ranking_training_negatives")
            ranked = rank_continue_points(data, "cuda")
        heldout = {}
        def split_features(split):
            if split not in heldout:
                split_rows = examples(parts[split], bundle)
                if evaluation_cache is None:
                    provider = vision_only(snapshot)
                    heldout[split] = {key: cached_feature(provider, example, checkpoints/f"{split}-features")
                                      for key, example in split_rows}
                else:
                    directory = evaluation_cache/f"{split}-features"
                    heldout[split] = {
                        key: load_feature(directory/f"{example.uid}_{example.index}.pt", example)
                        for key, example in split_rows
                    }
            return heldout[split]
        weight = torch.tensor([1.,positive_weight],device="cuda")
        scale = (data.negatives + positive_weight*data.positives)/(data.negatives+data.positives)
        best = -1.
        best_path = None
        for epoch in range(1,EPOCHS+1):
            model.train()
            running = torch.zeros((),device="cuda")
            seen = 0
            continues, sampling = sample_continue_points(data, ranked, epoch) if balanced_sampling else (None, None)
            for step,(mean,prev,now,label) in enumerate(batches(data, "cuda", epoch, continues=continues),1):
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    logits = model(mean,prev,now).float()
                    loss = F.cross_entropy(logits,label,weight=weight,reduction="sum")/(len(label)*scale)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                seen += len(label)
                running += loss.detach()*len(label)
                if step == 1 or step%25 == 0:
                    yield "status", dict(phase="training",epoch=epoch,step=step,seconds_seen=seen,
                                         seconds_total=points,loss=float(running/seen))
            if seen != points:
                raise RuntimeError("Missed or duplicated decisions in the training epoch")
            yield "status",dict(phase="validation",epoch=epoch,train_loss=float(running/seen))
            results = evaluate(model,parts["val"],split_features("val"))
            path = checkpoints/f"epoch-{epoch:03d}.pt"
            save(path,model,opt,epoch,plan)
            if results["macro_f1"][1]>best:
                best = results["macro_f1"][1]
                best_path = path
            yield "epoch",dict(epoch=epoch, val=results, best_epoch=best_path.stem, updates=step,
                               samples=sampling, checkpoint=checkpoint_record(path))
        restore(best_path,model)
        yield "status",dict(phase="testing",best_epoch=best_path.stem)
        yield "test",dict(best_epoch=best_path.stem,**evaluate(model,parts["test"],split_features("test")))
        if balanced_sampling and best_path != path:
            restore(path,model)
            yield "test-last",dict(epoch=EPOCHS,**evaluate(model,parts["test"],split_features("test")))
        yield "status",dict(phase="complete",best_epoch=best_path.stem)

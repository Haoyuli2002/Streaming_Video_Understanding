"""Fit ESTimator on the Observe100 split using the existing one-second ViT cache."""
import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import random
from statistics import mean
from time import perf_counter

import torch

from estimator import EventAnticipator, cosine_error, detect_boundaries, est_rest_loss
from segmentation import match_boundaries, timelines

MANIFESTS = {"train": "events.json", "validation": "validation-events.json", "test": "test-events.json"}


@dataclass
class Video:
    features: torch.Tensor
    labels: torch.Tensor
    boundaries: list[int]


def pool_frames(features):
    """Represent every observed second by one vector, as in the paper's CEA."""
    if features.ndim == 4:
        return features.mean(dim=(1, 2), dtype=torch.float32)
    if features.ndim == 2:
        return features.float()
    raise ValueError(f"Expected T x H x W x D or T x D, got {tuple(features.shape)}")


def load_split(manifests, cache, split, device):
    rows = json.loads((manifests / MANIFESTS[split]).read_text())
    directory = cache / f"{split}-features"
    features = {
        row["event"]: pool_frames(torch.load(directory / (row["event"].replace("/", "_") + ".pt"),
                                             map_location="cpu", weights_only=True, mmap=True))
        for row in rows
    }
    videos = {}
    for uid, spans in sorted(timelines(rows, features).items()):
        seconds = torch.cat([features[key] for _, _, key in spans]).to(device)
        boundaries = [start - spans[0][0] for start, _, _ in spans[1:]]
        labels = seconds.new_zeros(len(seconds))
        labels[boundaries] = 1.
        videos[uid] = Video(seconds, labels, boundaries)
    return videos


def batches(videos, batch_size, seed):
    blocks_per_batch = min(4, batch_size)
    chunk = batch_size // blocks_per_batch
    blocks = [
        (video, first, min(first + chunk, len(video.features)))
        for video in videos.values() for first in range(1, len(video.features), chunk)
    ]
    random.Random(seed).shuffle(blocks)
    for i in range(0, len(blocks), blocks_per_batch):
        yield blocks[i:i+blocks_per_batch]


def regions(model, video, first, stop, rest_past):
    """Gather the current and preceding errors without crossing a video start."""
    features = video.features
    first_error = max(1, first-rest_past)
    errors = model.errors(features, first_error, stop)
    targets = torch.arange(first, stop, device=features.device)
    steps = targets[:, None] - torch.arange(rest_past, -1, -1, device=features.device)
    valid = steps >= 1
    return errors[(steps-first_error).clamp_min(0)], video.labels[steps.clamp_min(0)], valid


def train_epoch(model, optimizer, videos, args, epoch):
    model.train()
    sums = torch.zeros(3, device=args.device)
    points = 0
    for blocks in batches(videos, args.batch_size, args.seed + epoch):
        block_values = [regions(model, video, first, stop, args.rest_past) for video, first, stop in blocks]
        errors, labels, valid = (torch.cat(items) for items in zip(*block_values, strict=True))
        components = est_rest_loss(errors, labels, valid)
        optimizer.zero_grad(set_to_none=True)
        components[0].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
        count = len(errors)
        sums += torch.stack(components).detach() * count
        points += count
    return dict(zip(("loss", "est", "rest"), (sums/points).tolist(), strict=True))


@torch.no_grad()
def prediction_errors(model, videos):
    model.eval()
    output = {}
    for uid, video in videos.items():
        length = len(video.features)
        parts = [model.errors(video.features, i, min(i + 512, length)) for i in range(1, length, 512)]
        output[uid] = torch.cat(parts).tolist() if parts else []
    return output


def scores(videos, predictions):
    tolerances = (0, 1, 2)
    seconds = sum(len(v.features) for v in videos.values())
    count = sum(map(len, predictions.values()))
    positives = sum(len(video.boundaries) for video in videos.values())
    per_video = {}
    for uid, video in videos.items():
        cuts = predictions[uid]
        matched = [match_boundaries(cuts, video.boundaries, tol) for tol in tolerances]
        per_video[uid] = dict(seconds=len(video.features), predicted=cuts, reference=video.boundaries,
                              matched=matched,
                              f1=[2*m/max(1, len(cuts)+len(video.boundaries)) for m in matched])
    matched = [sum(row["matched"][i] for row in per_video.values()) for i in tolerances]
    return dict(f1=[2*m/max(1, count+positives) for m in matched],
                precision=[m/max(1, count) for m in matched], recall=[m/max(1, positives) for m in matched],
                macro_f1=[mean(row["f1"][i] for row in per_video.values()) for i in tolerances],
                predicted_cuts=count, gt_cuts=positives, cuts_per_minute=60*count/seconds,
                gt_cuts_per_minute=60*positives/seconds, per_video=per_video)


def obd_scores(videos, errors, queue_size, tau):
    return scores(videos, {uid: detect_boundaries(values, queue_size, tau) for uid, values in errors.items()})


def write_json(path, value):
    pending = path.with_suffix(".partial")
    pending.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    pending.replace(path)


def run(args):
    train, val, test = (load_split(args.manifests, args.cache, split, args.device) for split in MANIFESTS)
    if (train.keys() & val.keys()) or (train.keys() & test.keys()) or (val.keys() & test.keys()):
        raise ValueError("Video overlap between splits")
    dim = next(iter(train.values())).features.size(-1)
    model_args = dict(feature_dim=dim, width=args.width, history=args.history)
    model = EventAnticipator(**model_args).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    plan = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    source = Path(__file__).parent
    plan["source_sha256"] = {name: sha256((source/name).read_bytes()).hexdigest()
                             for name in ("estimator.py", "train_estimator.py", "segmentation.py")}
    plan["manifest_sha256"] = {split: sha256((args.manifests/name).read_bytes()).hexdigest()
                               for split, name in MANIFESTS.items()}
    plan.update(model=model_args, layers=3, heads=8, rest_alpha=0.5, obd_warmup=3,
                feature_source="One frozen Qwen3.5-4B spatially averaged vector per second",
                video_counts=[len(data) for data in (train, val, test)],
                boundary_counts=[sum(len(v.boundaries) for v in data.values()) for data in (train, val, test)],
                step_counts=[sum(len(v.features)-1 for v in data.values()) for data in (train, val, test)])
    if (args.cache / "sources.json").exists():
        plan["cache_sources"] = json.loads((args.cache / "sources.json").read_text())
    write_json(args.run / "plan.json", plan)
    best = None
    start = perf_counter()
    for epoch in range(1, args.epochs+1):
        loss = train_epoch(model, optimizer, train, args, epoch)
        errors = prediction_errors(model, val)
        metrics = obd_scores(val, errors, args.queue_size, args.tau)
        record = dict(epoch=epoch, train=loss, val=metrics, seconds=perf_counter()-start)
        checkpoint = args.run / f"epoch-{epoch:03d}.pt"
        torch.save(dict(model=model.state_dict(), model_args=model_args, epoch=epoch,
                        optimizer=optimizer.state_dict(), plan=plan), checkpoint.with_suffix(".partial"))
        checkpoint.with_suffix(".partial").replace(checkpoint)
        write_json(args.run / f"epoch-{epoch:03d}-validation.json", record)
        print(json.dumps({**loss, "epoch": epoch, "val_f1": metrics["f1"], "seconds": record["seconds"]}),
              flush=True)
        if best is None or metrics["macro_f1"][1] > best[0]:
            best = metrics["macro_f1"][1], checkpoint, errors

    _, checkpoint, val_errors = best
    model.load_state_dict(torch.load(checkpoint, map_location=args.device, weights_only=True)["model"])
    candidates = sorted({args.tau, 1., 1.25, 1.5, 1.75, 2., 2.5, 3.})
    val_sweep = {tau: obd_scores(val, val_errors, args.queue_size, tau) for tau in candidates}
    calibrated_tau = max(candidates, key=lambda tau: (val_sweep[tau]["macro_f1"][1], -abs(tau-args.tau)))
    write_json(args.run / "validation.json",
               dict(checkpoint=checkpoint.name, default_tau=args.tau, calibrated_tau=calibrated_tau,
                    sweep={tau: {k: v for k, v in report.items() if k != "per_video"}
                           for tau, report in val_sweep.items()}))
    test_errors = prediction_errors(model, test)
    adjacent = {uid: cosine_error(v.features[1:], v.features[:-1]).tolist() for uid, v in test.items()}
    fixed5 = {uid: list(range(5, len(v.features), 5)) for uid, v in test.items()}
    results = dict(
        checkpoint=checkpoint.name, default_tau=args.tau, calibrated_tau=calibrated_tau,
        estimator=obd_scores(test, test_errors, args.queue_size, args.tau),
        estimator_calibrated=obd_scores(test, test_errors, args.queue_size, calibrated_tau),
        adjacent_cosine_obd=obd_scores(test, adjacent, args.queue_size, args.tau),
        fixed5=scores(test, fixed5),
        errors=test_errors, seconds=perf_counter()-start,
    )
    write_json(args.run / "test.json", results)
    print(json.dumps({name: results[name]["f1"]
                      for name in ("estimator", "estimator_calibrated", "adjacent_cosine_obd", "fixed5")}),
          flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for path in ("manifests", "cache", "run"):
        parser.add_argument(f"--{path}", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"),
                        default="mps" if torch.backends.mps.is_available() else "cpu")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--history", type=int, default=8)
    parser.add_argument("--rest-past", type=int, default=9)
    parser.add_argument("--queue-size", type=int, default=21)
    parser.add_argument("--tau", type=float, default=1.5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.history, args.width) <= 0 or args.width % 8 or args.rest_past < 0:
        parser.error("Use positive epochs, batch size, history and width divisible by 8, and a nonnegative REST history.")
    if args.queue_size < 3 or not isfinite(args.tau) or args.tau < 0:
        parser.error("Use an OBD queue of at least three scores and a finite, nonnegative threshold.")
    if not isfinite(args.lr) or args.lr <= 0:
        parser.error("Use a finite, positive learning rate.")
    if (args.run / "plan.json").exists():
        parser.error("Use a new run directory.")
    args.run.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    run(args)


if __name__ == "__main__":
    main()

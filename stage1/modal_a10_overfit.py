"""Launch the LayerNorm experiment and verify the downloaded checkpoints."""
import argparse
from datetime import datetime, timezone
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import subprocess

import modal

from modal_a10_short import (CLOUD_STAGE, ENVIRONMENT, ROOT, SNAPSHOT, WORKLOAD_SOURCES,
                             WORKSPACE, prepare, workload_image)
from observe import examples, full_epoch_updates

CHECKPOINT_DIRECTORY = "/checkpoints"
OBSERVE10 = ROOT / "runs" / "observe10-352x192-bs2-ga8-5ep-warm10"
OBSERVE100_EPOCHS = 3
OBSERVE100_EFFECTIVE_BATCH = 32
EXTRA_SOURCES = ("a10_overfit.py", "generation.py")


def remote(volume, feature_volume=None):
    def fit(stage_path, bundle, snapshot, total, code_revision):
        import sys

        sys.path.insert(0, stage_path)
        from a10_overfit import train
        feature_root = "/vision-cache" if feature_volume is not None else None
        for kind, payload in train(bundle, snapshot, CHECKPOINT_DIRECTORY, total, code_revision,
                                   feature_root=feature_root):
            if feature_volume is not None and kind in ("feature_checkpoint", "validation", "test"):
                feature_volume.commit()
            if kind in ("checkpoint", "progress_checkpoint", "feature_checkpoint"):
                volume.commit()
            yield kind, payload
    return fit


def write_json(path, value):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    pending.replace(path)


def prepare_observe10(run):
    data = ROOT.parent / "datasets" / "OneStreamer" / "observe100"
    ids = json.loads((OBSERVE10 / "subset.json").read_text())
    source_plan = json.loads((OBSERVE10 / "plan.json").read_text())
    vision = json.loads((ROOT / "config.json").read_text())["vision"]
    if source_plan["vision"] != vision:
        raise ValueError("Observe10 feature cache uses a different vision configuration")
    if set(ids) != {"train", "test"}:
        raise ValueError("Observe10 requires train and test splits")

    events = {}
    for split, expected in (("train", (10, 102)), ("test", (2, 48))):
        events[split] = [e for e in examples(data / "events.jsonl.gz", data / "split.csv",
                                           data / "media", split) if e.uid in ids[split]]
        if (len(ids[split]), len(events[split])) != expected or {e.uid for e in events[split]} != set(ids[split]):
            raise ValueError(f"Unexpected Observe10 {split} selection")
    if {e.video.parent for e in events["train"]} & {e.video.parent for e in events["test"]}:
        raise ValueError("Train and test share a source video")

    bundle = run / "bundle"
    bundle.mkdir(parents=True)
    train = []
    for event in events["train"]:
        filename = f"{event.uid}_{event.index}.pt"
        (bundle / filename).hardlink_to(OBSERVE10 / "train_features" / filename)
        train.append(dict(event=f"{event.uid}/{event.index}", caption=event.caption,
                          file=filename, seconds=event.end - event.start))
    test = []
    for event in events["test"]:
        filename = f"{event.uid}.mp4"
        local = bundle / filename
        if not local.exists():
            local.hardlink_to(event.video)
        test.append(dict(event=f"{event.uid}/{event.index}", caption=event.caption,
                         file=filename, start_s=event.start, end_s=event.end))

    (bundle / "internvideo2-32.safetensors").hardlink_to(ROOT / "weights" / "internvideo2-32.safetensors")
    write_json(bundle / "events.json", train)
    write_json(bundle / "test-events.json", test)
    write_json(run / "subset.json", ids)
    return bundle


def prepare_observe100(run):
    data = ROOT.parent / "datasets" / "OneStreamer" / "observe100"
    bundle = run / "bundle"
    bundle.mkdir(parents=True)
    subsets, parents = {}, set()
    for split, expected in (("train", (80, 769)), ("validation", (10, 94)), ("test", (10, 106))):
        events = list(examples(data / "events.jsonl.gz", data / "split.csv", data / "media", split))
        ids = sorted({event.uid for event in events})
        sources = {event.video.parent for event in events}
        if (len(ids), len(events)) != expected or sources & parents:
            raise ValueError(f"Unexpected Observe100 {split} selection or source overlap")
        subsets[split] = ids
        parents |= sources
        rows = []
        for event in events:
            filename = f"{event.uid}.mp4"
            local = bundle / filename
            if not local.exists():
                local.hardlink_to(event.video)
            rows.append(dict(event=f"{event.uid}/{event.index}", caption=event.caption,
                             file=filename, start_s=event.start, end_s=event.end))
        write_json(bundle / ("events.json" if split == "train" else f"{split}-events.json"), rows)
    (bundle / "internvideo2-32.safetensors").hardlink_to(ROOT / "weights" / "internvideo2-32.safetensors")
    write_json(run / "subset.json", subsets)
    return bundle


def attach_vision_cache(bundle):
    """Seed missing entries from the compatible on-disk Observe10 cache, using hardlinks."""
    data = ROOT.parent / "datasets" / "OneStreamer" / "observe100"
    vision = json.loads((ROOT / "config.json").read_text())["vision"]
    identity = {"vision": vision, "labels_sha256": hashlib.sha256((data / "events.jsonl.gz").read_bytes()).hexdigest(),
                "split_sha256": hashlib.sha256((data / "split.csv").read_bytes()).hexdigest()}
    volume_key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]
    linked = 0
    if (OBSERVE10 / "train_features").is_dir():
        plan = json.loads((OBSERVE10 / "plan.json").read_text())
        if any(plan.get(k) != value for k, value in identity.items()):
            raise ValueError("Existing Observe10 cache belongs to another vision configuration or split")
        dest = bundle / "cached"
        dest.mkdir()
        for row in json.loads((bundle / "events.json").read_text()):
            name = row["event"].replace("/", "_") + ".pt"
            cached = OBSERVE10 / "train_features" / name
            if cached.is_file():
                (dest / name).hardlink_to(cached)
                linked += 1
    return dict(feature_volume=f"haoyu-observe100-vision-{volume_key}", linked_train_events=linked)


def verify_code_revision(reference, *, resume=False, segmentation=False):
    revision = subprocess.check_output(["git", "rev-parse", "--verify", f"{reference}^{{commit}}"],
                                       cwd=ROOT, text=True).strip()
    paths = ["config.json", *(f"stage1/{name}" for name in (*WORKLOAD_SOURCES, *EXTRA_SOURCES)),
             "stage1/modal_a10_short.py"]
    if segmentation:
        paths.append("stage1/segmentation.py")
    if not resume:
        paths.append("stage1/modal_a10_overfit.py")
    for path in paths:
        committed = subprocess.check_output(["git", "show", f"{revision}:{path}"], cwd=ROOT)
        if committed != (ROOT / path).read_bytes():
            raise ValueError(f"The working source differs from {revision[:12]}: {path}")
    return revision


def previous_observe100_run(destination):
    prefix = "modal-a10-observe100-ln-"
    if destination.parent != ROOT / "runs" or not destination.name.startswith(prefix):
        raise ValueError("Select an Observe100 run directory from this project")
    storage = json.loads((destination / "storage.json").read_text())
    volume = f"haoyu-stage1-a10-observe100-{destination.name.removeprefix(prefix)}"
    if storage != {"volume": volume, "environment": ENVIRONMENT}:
        raise ValueError("Observe100 run and checkpoint volume do not match")
    status_path = destination / "status.json"
    status = json.loads(status_path.read_text()) if status_path.exists() else {}
    return volume, status


def retry_phase(error):
    if isinstance(error, modal.exception.FunctionTimeoutError):
        return "timed_out"
    if isinstance(error, modal.exception.RemoteError) and "preemption" in str(error).lower():
        return "preempted"
    return None


def receive(stream, destination, app_id, attempt):
    manifest = destination / "checkpoint-manifest.json"
    checkpoints = {row["name"]: row for row in json.loads(manifest.read_text())} if manifest.exists() else {}
    status = {}
    with ((destination / "metrics.jsonl").open("a", encoding="utf-8") as metrics,
          (destination / "gpu.jsonl").open("a", encoding="utf-8") as gpu):
        for kind, payload in stream:
            if kind == "plan":
                write_json(destination / "plan.json", {**payload, "modal_app": app_id})
                print(json.dumps(payload), flush=True)
            elif kind == "metric":
                metrics.write(json.dumps({**payload, "attempt": attempt}, allow_nan=False) + "\n")
                metrics.flush()
                status = {**payload, "phase": "training"}
                if payload["step"] == 1 or payload["step"] % 5 == 0:
                    print(json.dumps(status), flush=True)
            elif kind == "gpu":
                gpu.write(json.dumps({**payload, "attempt": attempt}, allow_nan=False) + "\n")
                gpu.flush()
                print(json.dumps(payload), flush=True)
            elif kind == "status":
                status = payload
                print(json.dumps(status), flush=True)
            elif kind in ("evaluation", "test", "validation"):
                summary, rows = payload
                step = summary["step"]
                name = f"{kind}.json" if kind != "evaluation" else f"eval-{step:06}.json"
                write_json(destination / name, {"summary": summary, "events": rows})
                print(json.dumps(summary), flush=True)
            elif kind == "preflight":
                write_json(destination / "preflight.json", payload)
                print(json.dumps({"preflight": payload}), flush=True)
            elif kind == "checkpoint":
                checkpoints[payload["name"]] = payload
                write_json(manifest, list(checkpoints.values()))
                print(f"Committed {payload['name']} to the checkpoint volume", flush=True)
            elif kind == "progress_checkpoint":
                print(f"Committed resume checkpoint at step {payload['step']}", flush=True)
                write_json(destination / "durable-progress.json", payload)
            elif kind == "feature_checkpoint":
                print(json.dumps({"encoded": payload}), flush=True)
                write_json(destination / "feature-progress.json", payload)
            else:
                raise ValueError(f"Unknown result type {kind}")
            if kind in ("status", "metric"):
                write_json(destination / "status.json", {**status, "modal_app": app_id, "attempt": attempt})
    if status.get("phase") != "complete":
        raise RuntimeError("The training stream ended before completion")
    return list(checkpoints.values())


def download_checkpoints(volume, checkpoints, destination):
    for checkpoint in checkpoints:
        path = destination / checkpoint["name"]
        pending = path.with_suffix(".partial")
        digest = hashlib.sha256()
        received = 0
        with pending.open("wb") as file:
            for block in volume.read_file(f"/{path.name}"):
                file.write(block)
                digest.update(block)
                received += len(block)
        if received != checkpoint["size"] or digest.hexdigest() != checkpoint["sha256"]:
            raise ValueError(f"Checkpoint failed verification: {path.name}")
        pending.replace(path)
        print(f"Verified {path.name} ({received} bytes)", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verified-free", action="store_true", help="Run only after checking Spend limit is $0")
    parser.add_argument("--updates", type=int)
    dataset = parser.add_mutually_exclusive_group()
    dataset.add_argument("--observe10", action="store_true", help="Use the previous Observe10 train and test subset")
    dataset.add_argument("--observe100", action="store_true", help="Use all 80/10/10 videos for a three-epoch run")
    parser.add_argument("--segmentation", action="store_true", help="Joint Observe100 caption and per-second CUT training")
    parser.add_argument("--code-revision", help="Git commit matching uploaded source and configuration")
    parser.add_argument("--resume-run", type=Path, help="Reuse a stopped Observe100 run and checkpoint volume")
    args = parser.parse_args()
    if args.segmentation and not args.observe100:
        parser.error("--segmentation requires --observe100")
    if not args.verified_free:
        print("No GPU call requested.")
        return
    if args.resume_run and (not args.observe100 or args.code_revision):
        parser.error("--resume-run requires --observe100 and uses the original --code-revision")
    if args.observe100 and (args.updates is not None or not (args.code_revision or args.resume_run)):
        parser.error("Observe100 fixes updates at three epochs and requires --code-revision")
    total = (full_epoch_updates(769, OBSERVE100_EPOCHS, OBSERVE100_EFFECTIVE_BATCH)
             if args.observe100 else (200 if args.updates is None else args.updates))
    if not 1 <= total <= 200:
        parser.error("Choose between 1 and 200 optimizer updates for this run")
    workspace = modal.Workspace.from_context()
    workspace.hydrate()
    summary = workspace.billing.summary()
    if (workspace.name != WORKSPACE or summary.billed_cost != Decimal("0")
            or summary.metered_cost >= Decimal("27.50")):
        raise RuntimeError("Wrong workspace, existing charge, or insufficient free credit")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%SZ")
    name = "observe100" if args.observe100 else ("observe10" if args.observe10 else "overfit")
    joint_cache = None
    if args.resume_run:
        destination = args.resume_run.resolve()
        volume_name, last = previous_observe100_run(destination)
        if last.get("modal_app") in {app.app_id for app in modal.Environment.from_name(ENVIRONMENT).apps.list()}:
            raise RuntimeError("Observe100 already has a live Modal app")
        previous = json.loads((destination / "source-revision.json").read_text())["code_revision"]
        cache_path = destination / "joint-cache.json"
        joint_cache = json.loads(cache_path.read_text()) if cache_path.exists() else None
        if args.segmentation and joint_cache is None:
            parser.error("Cannot add segmentation to an existing caption-only checkpoint")
        revision = verify_code_revision(previous, resume=True, segmentation=joint_cache is not None)
        bundle = destination / "bundle"
        first_attempt = last.get("attempt", 0) + 1
    else:
        revision = verify_code_revision(args.code_revision, segmentation=args.segmentation) if args.code_revision else None
        destination = ROOT / "runs" / f"modal-a10-{name}-ln-{stamp}"
        bundle_builder = {"observe100": prepare_observe100, "observe10": prepare_observe10, "overfit": prepare}
        bundle = bundle_builder[name](destination)
        if args.segmentation:
            joint_cache = attach_vision_cache(bundle)
            write_json(destination / "joint-cache.json", joint_cache)
        volume_name = f"haoyu-stage1-a10-{name}-{stamp}"
        if revision:
            write_json(destination / "source-revision.json", {"code_revision": revision})
        write_json(destination / "storage.json", {"volume": volume_name, "environment": ENVIRONMENT})
        first_attempt = 1
    print(f"Run directory: {destination}", flush=True)
    extra = EXTRA_SOURCES + (("segmentation.py",) if joint_cache else ())
    image = workload_image(bundle, extra)
    app = modal.App(f"haoyu-stage1-a10-{name}-ln")
    volume = modal.Volume.from_name(volume_name, create_if_missing=not args.resume_run, environment_name=ENVIRONMENT)
    mounts = {CHECKPOINT_DIRECTORY: volume}
    feature_volume = None
    if joint_cache:
        feature_volume = modal.Volume.from_name(joint_cache["feature_volume"], create_if_missing=True,
                                                environment_name=ENVIRONMENT)
        mounts["/vision-cache"] = feature_volume
    fit = app.function(image=image, gpu="A10", cpu=4, memory=16384,
                       timeout=10800 if name != "overfit" else 3600, startup_timeout=180, min_containers=0,
                       max_containers=1, single_use_containers=True, block_network=True,
                       volumes=mounts, include_source=False, serialized=True,
                       is_generator=True)(remote(volume, feature_volume))
    with modal.enable_output(), app.run(environment_name=ENVIRONMENT, detach=args.observe100):
        print(f"A10 training app: {app.app_id}", flush=True)
        attempts = 8 if name != "overfit" else 1
        status_path = destination / "status.json"
        last = json.loads(status_path.read_text()) if status_path.exists() else {}
        write_json(status_path, {**last, "phase": "submitted", "attempt": first_attempt,
                                 "modal_app": app.app_id, "total": total})
        for attempt in range(first_attempt, first_attempt + attempts):
            try:
                checkpoints = receive(fit.remote_gen(CLOUD_STAGE, "/opt/benchmark-input", SNAPSHOT, total, revision),
                                      destination, app.app_id, attempt)
                break
            except (modal.exception.RemoteError, modal.exception.FunctionTimeoutError) as error:
                phase = retry_phase(error)
                if attempt == first_attempt + attempts - 1 or phase is None:
                    raise
                path = destination / "status.json"
                last = json.loads(path.read_text()) if path.exists() else {}
                write_json(path, {**last, "phase": phase, "attempt": attempt, "modal_app": app.app_id})
                print(f"Attempt {attempt} {phase}; restarting from the committed volume state.", flush=True)
    download_checkpoints(volume, checkpoints, destination)
    modal.Volume.objects.delete(volume_name, environment_name=ENVIRONMENT)


if __name__ == "__main__":
    main()

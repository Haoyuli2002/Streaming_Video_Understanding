"""Run a bounded A10 profile after verifying the workspace spend limit in Modal."""
import argparse
from datetime import datetime, timezone
from decimal import Decimal
import gzip
import json
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
CLOUD_STAGE = "/opt/stage1-project/stage1"
SNAPSHOT = "/opt/qwen3.5-4b"
WORKSPACE = "haoyulitum"
ENVIRONMENT = "main"
VIDEOS = ("E02.40145", "E02.20224")
WORKLOAD_SOURCES = ("backbone.py", "compressor.py", "observe.py", "train.py", "benchmark_a10.py")


def prepare(run):
    bundle = run / "bundle"
    bundle.mkdir(parents=True)
    source = ROOT / "runs" / "observe10-352x192-bs2-ga8-5ep-warm10" / "train_features"
    labels = ROOT.parent / "datasets" / "OneStreamer" / "observe100" / "events.jsonl.gz"
    with gzip.open(labels, "rt", encoding="utf-8") as file:
        rows = {r["uid"]: r for line in file if (r := json.loads(line))["uid"] in VIDEOS}
    subset = []
    for uid in VIDEOS:
        for i, event in enumerate(rows[uid]["events"]):
            filename = f"{uid}_{i}.pt"
            (bundle / filename).hardlink_to(source / filename)
            subset.append(dict(event=f"{uid}/{i}", file=filename, caption=event["caption"].strip(),
                               seconds=event["end_s"] - event["start_s"]))
    if len(subset) != 23 or sum(item["seconds"] for item in subset) != 519:
        raise ValueError("Unexpected Observe subset")
    init = ROOT / "weights" / "internvideo2-32.safetensors"
    (bundle / init.name).hardlink_to(init)
    (bundle / "events.json").write_text(json.dumps(subset, ensure_ascii=False))
    return bundle


def download_snapshot(revision, destination):
    from huggingface_hub import snapshot_download

    snapshot_download("Qwen/Qwen3.5-4B", revision=revision, local_dir=destination, max_workers=4,
                      allow_patterns=["*.safetensors", "*.json", "*.jinja", "*.txt"])


def make_remote():
    def cuda_profile(stage_path, bundle, snapshot, checkpoint_mode):
        import json
        import sys

        sys.path.insert(0, stage_path)
        from benchmark_a10 import run
        return json.dumps(run(bundle, snapshot, checkpoint_mode=checkpoint_mode))
    return cuda_profile


def workload_image(bundle, extra_files=()):
    cfg = json.loads((ROOT / "config.json").read_text())
    modal_deps = ROOT.parent / "modal_gpu" / "requirements-gpu.lock"
    image = (modal.Image.debian_slim(python_version="3.12")
             .apt_install("ffmpeg", "libgomp1")
             .pip_install_from_requirements(str(modal_deps))
             .env({"HF_HUB_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false"})
             .pip_install("nvidia-ml-py")
             .run_function(download_snapshot, env={"HF_HUB_OFFLINE":"0"},
                           args=(cfg["vision"]["revision"], SNAPSHOT),
                           timeout=420, cpu=4, memory=4096))
    image = image.add_local_file(ROOT / "config.json", "/opt/stage1-project/config.json")
    for filename in (*WORKLOAD_SOURCES, *extra_files):
        image = image.add_local_file(ROOT / "stage1" / filename, f"{CLOUD_STAGE}/{filename}")
    return image.add_local_dir(bundle, "/opt/benchmark-input")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verified-free", action="store_true", help="Run only after checking Spend limit is $0")
    checkpoint = parser.add_mutually_exclusive_group()
    checkpoint.add_argument("--no-decoder-checkpoint", action="store_true",
                            help="Measure the same two batch sizes with decoder recomputation disabled")
    checkpoint.add_argument("--checkpoint-linear-only", action="store_true",
                            help="Measure BS8, recomputing only the linear attention layers")
    args = parser.parse_args()
    if not args.verified_free:
        print("No GPU call requested.")
        return
    workspace = modal.Workspace.from_context()
    workspace.hydrate()
    if workspace.name != WORKSPACE:
        raise RuntimeError("Wrong Modal workspace")
    billed = workspace.billing.summary()
    if billed.billed_cost != Decimal("0") or billed.metered_cost >= Decimal("28"):
        raise RuntimeError("Unexpected charges or insufficient credit for this profile")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%SZ")
    destination = ROOT / "runs" / f"modal-a10-short-{stamp}"
    bundle = prepare(destination)
    print(f"benchmark directory: {destination}", flush=True)
    image = workload_image(bundle)
    app = modal.App("haoyu-stage1-a10-short")
    run = app.function(image=image, gpu="A10", cpu=4, memory=16384,
                       timeout=360, startup_timeout=180, retries=0, min_containers=0,
                       max_containers=1, single_use_containers=True, block_network=True,
                       include_source=False, serialized=True)(make_remote())
    with modal.enable_output(), app.run(environment_name=ENVIRONMENT, detach=False):
        app_id = app.app_id
        print(f"A10 benchmark app: {app_id}", flush=True)
        mode = "linear-only" if args.checkpoint_linear_only else "all"
        if args.no_decoder_checkpoint:
            mode = "none"
        report = json.loads(run.remote(CLOUD_STAGE, "/opt/benchmark-input", SNAPSHOT, mode))
    report["app"] = app_id
    path = destination / "result.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Saved {path}", flush=True)
    print(json.dumps(report["conditions"], indent=2), flush=True)


if __name__ == "__main__":
    main()

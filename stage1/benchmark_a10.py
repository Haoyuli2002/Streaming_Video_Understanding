"""Profile two microbatch sizes on cached Observe features at EBS 32."""
from functools import cache
import itertools
import json
from pathlib import Path
import random
import statistics
import threading
import time

from backbone import FrozenQwen
from compressor import Stage1
from train import CONFIG, TRAIN, gradient_norm, make_optimizer

import torch

EFFECTIVE_BATCH = 32
WARMUP = 2
MEASURED = 10
BLOCK = 2048


def full_batches(keys, count):
    """Consume consecutive deterministic passes, carrying over incomplete batches."""
    def events():
        for epoch in itertools.count():
            order = list(keys)
            random.Random(TRAIN["seed"] + epoch).shuffle(order)
            yield from order

    stream = events()
    return [list(itertools.islice(stream, EFFECTIVE_BATCH)) for _ in range(count)]


class GPUMonitor:
    """Record utilization and memory while complete optimizer updates run."""
    def __init__(self):
        import pynvml

        self.nvml = pynvml
        pynvml.nvmlInit()
        if pynvml.nvmlDeviceGetCount() != 1:
            raise RuntimeError("The A10 profile expects one visible physical GPU")
        self.device = pynvml.nvmlDeviceGetHandleByIndex(0)
        self.total = pynvml.nvmlDeviceGetMemoryInfo(self.device).total
        self.stop = threading.Event()
        self.samples = []
        self.failure = None

    def track(self):
        try:
            while not self.stop.is_set():
                util = self.nvml.nvmlDeviceGetUtilizationRates(self.device)
                memory = self.nvml.nvmlDeviceGetMemoryInfo(self.device)
                self.samples.append((time.monotonic(), util.gpu, memory.used))
                self.stop.wait(0.25)
        except Exception as error:
            self.failure = error

    def __enter__(self):
        self.thread = threading.Thread(target=self.track, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join()
        self.nvml.nvmlShutdown()

    def measurements(self, begin, end):
        samples = [(t, u, m) for t, u, m in self.samples if begin <= t <= end]
        if self.failure:
            raise RuntimeError("NVML sampling failed") from self.failure
        if not samples:
            raise RuntimeError("No GPU utilization samples in measured window")
        return {
            "gpu_utilization_mean_pct": statistics.mean(u for _, u, _ in samples),
            "gpu_utilization_median_pct": statistics.median(u for _, u, _ in samples),
            "gpu_utilization_samples": len(samples),
            "device_memory_gib": self.total / 2**30,
            "device_memory_peak_gib": max(m for _, _, m in samples) / 2**30,
        }


def pack_update(batch, batch_size, lengths, features):
    if len(batch) != EFFECTIVE_BATCH or EFFECTIVE_BATCH % batch_size:
        raise ValueError("A full optimizer update must contain exactly 32 events")
    order = sorted(batch, key=lambda event: (lengths[event], features[event].shape[0]))
    return [
        [(event, features[event]) for event in order[i:i + batch_size]]
        for i in range(0, len(order), batch_size)
    ]


def new_trainable_model(initializer, lr, *, segmentation=False, num_queries=32):
    torch.manual_seed(TRAIN["seed"])
    net = Stage1("A", BLOCK, temporal_pe=False, visual_layernorm=True, dropout=0.0,
                 num_queries=num_queries)
    net.encoder.init_internvideo2(initializer)
    if segmentation:
        from segmentation import SegmentationHead
        net.segmentation = SegmentationHead()
    net.cuda().train()
    return net, make_optimizer(net, lr, fused=True)


def update(net, optimizer, frozen, captions, microbatches, *, boundaries=None):
    optimizer.zero_grad(set_to_none=True)
    device = next(net.parameters()).device
    losses = []
    for batch in microbatches:
        ids, visual = zip(*batch, strict=True)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            prefixes = net.caption(net.encoder.batch([event.to(device) for event in visual]))
            per_event = frozen.batch_caption_loss(prefixes, [captions[k] for k in ids])
            value = per_event.sum() / EFFECTIVE_BATCH
        value.backward()
        losses.append(value.detach())
    caption_ce = torch.stack(losses).sum()
    if boundaries is not None:
        keys = [key for batch in microbatches for key, _ in batch]
        cut_ce = boundaries.backward(net.segmentation, keys)
    gradient_norm(net)
    optimizer.step()
    return caption_ce if boundaries is None else (caption_ce, cut_ce)


def measure(batch_size, fit_batches, features, captions, lengths, frozen, initializer):
    net, optimizer = new_trainable_model(initializer, TRAIN["lr"])
    packed = [pack_update(batch, batch_size, lengths, features) for batch in fit_batches]
    for batch in packed[:WARMUP]:
        update(net, optimizer, frozen, captions, batch)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    measured = packed[WARMUP:]
    with GPUMonitor() as monitor:
        start = time.monotonic()
        losses = [update(net, optimizer, frozen, captions, batch) for batch in measured]
        torch.cuda.synchronize()
        finish = time.monotonic()
    report = monitor.measurements(start, finish)
    elapsed = finish - start
    real_tokens = sum(lengths[k] for batch in fit_batches[WARMUP:] for k in batch)
    padded_tokens = sum(
        len(micro) * max(lengths[event] for event, _ in micro)
        for batch in measured for micro in batch
    )
    scores = torch.stack(losses)
    if not scores.isfinite().all() or any(p.grad is not None for p in frozen.parameters()):
        raise RuntimeError("Found non-finite loss or gradients on the frozen backbone")
    report.update(
        batch_size=batch_size, gradient_accumulation=EFFECTIVE_BATCH // batch_size,
        effective_batch=EFFECTIVE_BATCH, warmup_updates=WARMUP, measured_updates=len(measured),
        measured_seconds=elapsed, events_per_second=EFFECTIVE_BATCH * len(measured) / elapsed,
        input_tokens_per_second=real_tokens / elapsed,
        nonpadding_token_fraction=real_tokens / padded_tokens,
        torch_allocated_peak_gib=torch.cuda.max_memory_allocated() / 2**30,
        torch_reserved_peak_gib=torch.cuda.max_memory_reserved() / 2**30,
        mean_training_loss=scores.mean().item(),
    )
    return report


def load_frozen(snapshot, checkpoint_mode):
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    if torch.cuda.device_count() != 1 or "A10" not in torch.cuda.get_device_name(0):
        raise RuntimeError("Expected one NVIDIA A10")
    memory_gib = torch.cuda.get_device_properties(0).total_memory / 2**30
    print(json.dumps({"gpu": torch.cuda.get_device_name(0), "memory_gib": memory_gib}), flush=True)

    frozen = FrozenQwen(snapshot, "cuda", torch.bfloat16, CONFIG["memory"]["prompt"],
                        checkpoint_decoder=checkpoint_mode != "none")
    if checkpoint_mode == "linear-only":
        frozen.text.layers = torch.nn.ModuleList([
            layer if kind == "linear_attention" else layer.layer
            for layer, kind in zip(frozen.text.layers, frozen.text.config.layer_types, strict=True)
        ])
    frozen.ids = cache(frozen.ids)
    return frozen, dict(gpu=torch.cuda.get_device_name(0), vram_gib=memory_gib,
                        torch=str(torch.__version__), revision=CONFIG["vision"]["revision"],
                        checkpoint_decoder=checkpoint_mode != "none", checkpoint_mode=checkpoint_mode,
                        dropout=0., temporal_pe=False, visual_layernorm=True)


def park_vision(frozen, keep_vision):
    if keep_vision:
        frozen.vision.cpu()
    else:
        frozen.vision = None
        frozen.processor = None
    torch.cuda.empty_cache()


def describe_workload(frozen, features, captions, report, *, num_queries=32):
    prompt_tokens = len(frozen.before) + len(frozen.after) + num_queries
    lengths = {k: prompt_tokens + len(frozen.ids(caption)) for k, caption in captions.items()}
    feature_bytes = sum(x.numel() * x.element_size() for x in features.values())
    report.update(unique_events=len(features), cache_mib=feature_bytes / 2**20,
                  cache_device=str(next(iter(features.values())).device))
    return lengths


def load_workload(bundle, snapshot, checkpoint_mode, *, expected_events=23, keep_vision=False):
    bundle = Path(bundle)
    manifest = json.loads((bundle / "events.json").read_text())
    features, captions = {}, {}
    for row in manifest:
        event = row["event"]
        tensor = torch.load(bundle / row["file"], weights_only=True, map_location="cpu", mmap=True)
        if tensor.ndim != 4 or tensor.size(0) != row["seconds"] or tensor.size(-1) != 2560:
            raise RuntimeError(f"Incorrect cached feature shape for {event}")
        features[event] = tensor.to("cuda")
        captions[event] = row["caption"]
    if len(features) != expected_events:
        raise RuntimeError(f"Expected {expected_events} unique cached events")
    frozen, report = load_frozen(snapshot, checkpoint_mode)
    park_vision(frozen, keep_vision)
    lengths = describe_workload(frozen, features, captions, report)
    return features, captions, lengths, frozen, report


def run(bundle, snapshot, checkpoint_mode="all"):
    bundle = Path(bundle)
    features, captions, lengths, frozen, report = load_workload(bundle, snapshot, checkpoint_mode)
    fits = full_batches(list(features), WARMUP + MEASURED)
    report.update(conditions=[], sampled_events=fits, timings_exclude=["loading", "warmup"])
    print(json.dumps({k: v for k, v in report.items() if k != "sampled_events"}), flush=True)
    for batch_size in ((8,) if checkpoint_mode == "linear-only" else (4, 8)):
        print(f"Starting BS={batch_size} x GA={EFFECTIVE_BATCH // batch_size}", flush=True)
        try:
            result = measure(batch_size, fits, features, captions, lengths, frozen,
                             bundle / "internvideo2-32.safetensors")
        except torch.OutOfMemoryError as error:
            result = dict(batch_size=batch_size, gradient_accumulation=EFFECTIVE_BATCH // batch_size,
                          effective_batch=EFFECTIVE_BATCH, error=str(error))
        report["conditions"].append(result)
        print(json.dumps(result), flush=True)
        torch.cuda.empty_cache()
    return report

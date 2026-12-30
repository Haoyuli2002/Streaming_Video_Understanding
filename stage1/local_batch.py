"""Variable-length event batches for Qwen3.5 caption training on Apple Silicon."""
from pathlib import Path
import gc
import json
import resource
import threading
import time

import torch

from backbone import FrozenQwen
from compressor import Stage1
from mps_stats import MPSStats
from train import CONFIG, TRAIN, gradient_norm, make_optimizer


def frozen_model(qwen, vision_file, cached_lm=None):
    frozen = FrozenQwen(qwen, cached_lm or "cpu", torch.bfloat16, CONFIG["memory"]["prompt"],
                        vision_file, load_vision=cached_lm is None,
                        checkpoint_decoder=cached_lm == "mps")
    if frozen.vision is not None:
        frozen.vision.to(device="mps", dtype=torch.bfloat16)
    return frozen


def models(qwen, vision_file, init, block=2048, *, cached_lm=None, temporal_pe=True,
           visual_layernorm=True, dropout=0.1):
    torch.set_num_threads(5)
    torch.manual_seed(TRAIN["seed"])
    net = Stage1("A", block, temporal_pe=temporal_pe, visual_layernorm=visual_layernorm,
                 dropout=dropout)
    net.encoder.init_internvideo2(init)
    net.to("mps")
    frozen = frozen_model(qwen, vision_file, cached_lm)
    gc.collect()
    torch.mps.empty_cache()
    opt = make_optimizer(net, TRAIN["lr"], foreach=False)
    return net, frozen, opt


def caption_prefixes(net, features):
    inputs = [x.to("mps") for x in features]
    memory = net.encoder.batch(inputs) if len(inputs) > 1 else net.encoder(inputs[0])[None]
    return net.caption(memory)


def losses(net, frozen, features, captions):
    return frozen.batch_caption_loss(caption_prefixes(net, features), captions)


class Memory:
    """Sample MPS allocator independently of the macOS GPU activity counter."""
    def __init__(self):
        self.done = threading.Event()
        self.allocated = self.driver = 0

    def track(self):
        while not self.done.is_set():
            self.allocated = max(self.allocated, torch.mps.current_allocated_memory())
            self.driver = max(self.driver, torch.mps.driver_allocated_memory())
            self.done.wait(.2)

    def __enter__(self):
        self.worker = threading.Thread(target=self.track, daemon=True)
        self.worker.start()
        return self

    def __exit__(self, *exc):
        self.done.set()
        self.worker.join()

    def stats(self):
        return dict(mps_allocated_peak_GiB=self.allocated/2**30, mps_driver_peak_GiB=self.driver/2**30,
                    process_maxrss_GiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**30)


def probe(n, directory, qwen, vision_file, init):
    rows = json.loads((directory / 'data.json').read_text())[:n]
    assert len(rows) == n
    net, frozen, opt = models(qwen, vision_file, init)
    xs = [torch.load(directory / f'input{i}.pt', weights_only=True, mmap=True) for i in range(n)]
    print('loaded', n, [x.shape for x in xs], flush=True)
    old = net.encoder.queries.detach().clone()
    with Memory() as mem, MPSStats(directory / f'gpu-bs{n}.csv', 1) as gpu:
        scores = losses(net, frozen, xs, [r['caption'] for r in rows])
        print('forward', scores.detach().tolist(), flush=True)
        scores.mean().backward()
        norm = gradient_norm(net)
        assert not any(p.grad is not None for p in frozen.parameters())
        opt.step()
        torch.mps.synchronize()
    delta = (net.encoder.queries.detach() - old).norm().item()
    assert delta > 0 and torch.isfinite(scores).all()
    result = dict(batch=n, durations=[r['seconds'] for r in rows],
                  caption_ce=scores.mean().item(), grad_norm=float(norm), query_delta=delta,
                  **mem.stats(), **gpu.summary())
    (directory / f'bs{n}.json').write_text(json.dumps(result, indent=2))
    print(result, flush=True)


if __name__ == '__main__':
    import sys
    probe(int(sys.argv[1]), *map(Path,sys.argv[2:]))

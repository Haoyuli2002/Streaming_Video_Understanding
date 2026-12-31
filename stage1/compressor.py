"""BLIP-compatible query-only path, without its language or vision backbone."""

from pathlib import Path
import math

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def position(indices, width):
    freq = torch.arange(0, width, 2, device=indices.device, dtype=torch.float32)
    phase = indices.float()[:, None] * torch.exp(-math.log(10000.0) * freq / width)
    return torch.stack([phase.sin(), phase.cos()], dim=-1).flatten(1)[:, :width]


class Attention(nn.Module):
    def __init__(self, width, context, heads, dropout):
        super().__init__()
        self.heads = heads
        self.query = nn.Linear(width, width)
        self.key = nn.Linear(context, width)
        self.value = nn.Linear(context, width)
        self.dense = nn.Linear(width, width)
        self.norm = nn.LayerNorm(width, eps=1e-12)
        self.dropout = nn.Dropout(dropout)

    def split(self, x):
        return x.unflatten(-1, (self.heads, -1)).transpose(-3, -2)

    def part(self, q, context, valid=None):
        k, v = self.split(self.key(context)), self.split(self.value(context))
        # Accumulate softmax statistics in fp32, even under CUDA autocast.
        with torch.autocast(device_type=q.device.type, enabled=False):
            scores = (q.float() @ k.float().transpose(-2, -1)) / math.sqrt(q.size(-1))
            if valid is not None:
                # A fully padded later block gets zero weight in the log-sum-exp merge.
                scores = scores.masked_fill(~valid[:, None, None, :], -10000.0)
            mean = self.dropout(scores.softmax(-1)) @ v.float()
            return mean, scores.logsumexp(-1, keepdim=True)

    def forward(self, x, context, block, valid=None):
        q = self.split(self.query(x))
        # Merge conditional means by their partition functions. No local top-k.
        result = None
        for i, c in enumerate(context.split(block, dim=-2)):
            mask = None if valid is None else valid[:, i * block:(i + 1) * block]
            if torch.is_grad_enabled() and (context.size(-2) > block or valid is not None):
                part, log_z = checkpoint(self.part, q, c, mask, use_reentrant=False)
            else:
                part, log_z = self.part(q, c, mask)
            if result is None:
                result, log_total = part, log_z
            else:
                new_total = torch.logaddexp(log_total, log_z)
                result = result * (log_total - new_total).exp() + part * (log_z - new_total).exp()
                log_total = new_total
        out = result.transpose(-3, -2).flatten(-2)
        return self.norm(x + self.dropout(self.dense(out)))


class Layer(nn.Module):
    def __init__(self, width, context, heads, cross, dropout):
        super().__init__()
        self.attention = Attention(width, width, heads, dropout)
        self.cross = Attention(width, context, heads, dropout) if cross else None
        self.up = nn.Linear(width, 4 * width)
        self.down = nn.Linear(4 * width, width)
        self.norm = nn.LayerNorm(width, eps=1e-12)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, visual, block, valid=None):
        x = self.attention(x, x, x.size(-2))
        if self.cross is not None:
            x = self.cross(x, visual, block, valid)
        return self.norm(x + self.dropout(self.down(F.gelu(self.up(x)))))


def expand_queries(base, count, *, seed=42, relative_noise=0.01):
    """Keep the original bank and break symmetry in subsequent copies.

    Draw one bank at a time with a private generator. The 64-query run and
    the first 64 rows of the 128-query run therefore start identically.
    """
    if base.ndim != 2 or count < len(base) or count % len(base):
        raise ValueError("Expected a positive multiple of the base query count")
    if count == len(base):
        return base
    generator = torch.Generator(device="cpu").manual_seed(seed)
    std = base.float().std(dim=-1, keepdim=True, unbiased=False)
    banks = [base]
    for _ in range(1, count // len(base)):
        noise = torch.randn(base.shape, generator=generator, device="cpu").to(base.device)
        banks.append((base.float() + relative_noise * std * noise).to(base.dtype))
    return torch.cat(banks)


class Compressor(nn.Module):
    def __init__(
        self, *, visual=2560, context=1408, width=768, heads=12, depth=12, dropout=0.1, block=4096,
        project_time=False, temporal_pe=True, visual_layernorm=False, num_queries=32,
    ):
        super().__init__()
        self.block = block
        self.temporal_pe = temporal_pe
        self.adapter = nn.Linear(visual, context)
        self.vision_layernorm = nn.LayerNorm(context, eps=1e-12) if visual_layernorm else nn.Identity()
        self.time = nn.Linear(context, context, bias=False) if project_time else nn.Identity()
        if num_queries not in (32, 64, 96, 128):
            raise ValueError("Expected 32, 64, 96 or 128 learnable queries")
        self.queries = nn.Parameter(torch.empty(num_queries, width))
        self.norm = nn.LayerNorm(width, eps=1e-12)
        self.dropout = nn.Dropout(dropout)
        self.layers = nn.ModuleList(
            Layer(width, context, heads, i % 2 == 0, dropout) for i in range(depth)
        )
        # Preserve the RNG stream for the caption projector across query counts.
        with torch.no_grad():
            base = nn.init.normal_(self.queries[:32], std=0.02)
            if num_queries > 32:
                self.queries.copy_(expand_queries(base, num_queries))

    def lavis_mapping(self):
        names = {"queries": "query_tokens"}

        def pair(dst, src):
            for key in ("weight", "bias"):
                names[dst + "." + key] = "Qformer.bert." + src + "." + key

        pair("norm", "embeddings.LayerNorm")
        for i, layer in enumerate(self.layers):
            src = f"encoder.layer.{i}."
            dst = f"layers.{i}."
            for module, base in [("attention", "attention"), ("cross", "crossattention")]:
                if module == "cross" and layer.cross is None:
                    continue
                for item in ("query", "key", "value"):
                    pair(dst + module + "." + item, src + base + ".self." + item)
                pair(dst + module + ".dense", src + base + ".output.dense")
                pair(dst + module + ".norm", src + base + ".output.LayerNorm")
            pair(dst + "up", src + "intermediate_query.dense")
            pair(dst + "down", src + "output_query.dense")
            pair(dst + "norm", src + "output_query.LayerNorm")
        return names

    @torch.no_grad()
    def init_blip(self, path):
        # Load all query-path tensors strictly. Ignore unused text branches and task heads.
        state = torch.load(Path(path), map_location="cpu", weights_only=True)
        state = state.get("model", state)
        self._load_query_branch(state)

    @torch.no_grad()
    def init_internvideo2(self, path):
        """Use both native banks for Q96. Preserve the earlier Q32/64/128 ablation."""
        from safetensors.torch import load_file

        weights = load_file(path, device="cpu")
        if len(self.queries) == 96:
            main, extra = weights["query_tokens"], weights.get("extra_query_tokens")
            width = self.queries.shape[1]
            if main.shape != (1, 32, width) or extra is None or extra.shape != (1, 64, width):
                raise ValueError("Q96 requires InternVideo2 query_tokens and extra_query_tokens (32+64)")
            weights["query_tokens"] = torch.cat((main, extra), dim=1)
        self._load_query_branch({
            key: weights[key.replace("Qformer.", "qformer.")] for key in self.lavis_mapping().values()
        })

    def _load_query_branch(self, state):
        params = dict(self.named_parameters())
        mapping = self.lavis_mapping()
        assert set(mapping) == {
            k for k in params if not k.startswith(("adapter.", "vision_layernorm.", "time."))
        }
        for name, source in mapping.items():
            w = state[source]
            if name == "queries" and w.ndim == 3:
                w = w.squeeze(0)
            if name == "queries" and w.shape == (32, self.queries.shape[1]):
                w = expand_queries(w.float(), len(self.queries))
            if w.shape != params[name].shape:
                raise ValueError(f"Bad shape for {source}: {w.shape}")
            if not torch.isfinite(w).all():
                raise ValueError(f"Nonfinite initialization: {source}")
            params[name].copy_(w)

    def prepare_visual(self, frames):
        if frames.ndim != 4 or not frames.numel():
            raise ValueError("Expected non-empty [T,H,W,C] features")
        # Bound conversion workspace and avoid allocating a full fp32 video on CUDA.
        def project(chunk):
            projected = self.adapter(
                chunk if torch.is_autocast_enabled(chunk.device.type) else chunk.float()
            )
            return self.vision_layernorm(projected)

        visual = torch.cat([project(c) for c in frames.flatten(0, 2).split(self.block)])
        if not self.temporal_pe:
            return visual
        t = torch.arange(len(frames), device=frames.device)
        times = self.time(position(t, self.adapter.out_features))
        return (visual.view(len(t), -1, visual.size(-1)) + times[:, None]).flatten(0, 1)

    def uniform_batch(self, frames):
        """No padding or mask for matching [batch, seconds, H, W, channels] grids."""
        visual = self.vision_layernorm(self.adapter(
            frames if torch.is_autocast_enabled(frames.device.type) else frames.float()
        ))
        if self.temporal_pe:
            t = torch.arange(frames.size(1), device=frames.device)
            times = self.time(position(t, self.adapter.out_features))
            visual = visual + times[None, :, None, None, :]
        visual = visual.flatten(1, 3)
        x = self.dropout(self.norm(self.queries).expand(len(frames), -1, -1))
        for layer in self.layers:
            x = layer(x, visual, self.block)
        return x

    def batch(self, events):
        """One query bank per example. Mask padding, including fully padded trailing blocks."""
        visual_list = [self.prepare_visual(event) for event in events]
        lengths = torch.tensor([len(x) for x in visual_list], device=self.queries.device)
        visual = nn.utils.rnn.pad_sequence(visual_list, batch_first=True)
        del visual_list
        valid = torch.arange(visual.size(1), device=visual.device)[None] < lengths[:, None]
        x = self.dropout(self.norm(self.queries).expand(len(events), -1, -1))
        for layer in self.layers:
            x = layer(x, visual, self.block, valid)
        return x

    def forward(self, frames):
        """One unpadded event [T,H,W,2560] -> [num_queries,768] before projection."""
        visual = self.prepare_visual(frames)
        x = self.dropout(self.norm(self.queries))
        for layer in self.layers:
            x = layer(x, visual, self.block)
        return x


class VisualDecoder(nn.Module):
    """For B and A+B, reconstruct pre-adapter tokens using only positions and memory."""

    def __init__(self, latent=768, visual=2560, width=512, heads=8):
        super().__init__()
        self.width = width
        self.memory = nn.Linear(latent, width)
        self.read = nn.MultiheadAttention(width, heads, batch_first=True)
        self.out = nn.Linear(width, visual)

    def predict(self, memory, index, h, w):
        """Decode coordinates from projected memory alone, optionally in parallel windows."""
        d = self.width // 3
        coords = torch.cat(
            [
                position(index // (h * w), d),
                position((index // w) % h, d),
                position(index % w, self.width - 2 * d),
            ],
            -1,
        )
        if memory.ndim == 3:
            coords = coords.expand(len(memory), -1, -1)
        state = self.read(coords, memory, memory, need_weights=False)[0]
        return self.out(state)

    def reconstruct(self, z, shape, block=4096):
        """Materialize [T,H,W,C] (or a batch of equal-size grids) for inspection."""
        t, h, w = shape
        if min(t, h, w, block) < 1:
            raise ValueError("Expected positive grid dimensions and block size")
        memory = self.memory(z)
        index = torch.arange(t * h * w, device=z.device)
        parts = [self.predict(memory, idx, h, w) for idx in index.split(block)]
        return torch.cat(parts, dim=-2).unflatten(-2, (t, h, w))

    def part(self, memory, index, target, h, w):
        pred = self.predict(memory, index, h, w)
        return (1 - F.cosine_similarity(pred.float(), target.float(), dim=-1)).sum(dim=-1)

    def forward(self, z, frames, block, *, per_window=False):
        memory = self.memory(z)
        if frames.ndim not in (4, 5) or z.shape[:-2] != frames.shape[:-4]:
            raise ValueError("Expected one matching memory per visual grid")
        h, w = frames.shape[-3:-1]
        target = frames.detach().flatten(-4, -2)
        losses = []
        for i, chunk in enumerate(target.split(block, dim=-2)):
            idx = torch.arange(i * block, i * block + chunk.size(-2), device=z.device)
            if torch.is_grad_enabled():
                losses.append(checkpoint(self.part, memory, idx, chunk, h, w, use_reentrant=False))
            else:
                losses.append(self.part(memory, idx, chunk, h, w))
        means = torch.stack(losses).sum(dim=0) / target.size(-2)
        return means if per_window else means.mean()


class Stage1(nn.Module):
    def __init__(self, arm="A", block=4096, **kwargs):
        super().__init__()
        if arm not in ("A", "B", "A+B") or block < 1:
            raise ValueError((arm, block))
        self.encoder = Compressor(block=block, **kwargs)
        width = self.encoder.queries.size(-1)
        visual = self.encoder.adapter.in_features
        self.caption = nn.Linear(width, visual) if "A" in arm else None
        self.visual = VisualDecoder(width, visual) if "B" in arm else None

    def forward(self, frames, backbone, text):
        z = self.encoder(frames.detach())
        losses = {}
        if self.caption is not None:
            losses["caption"] = backbone.caption_loss(self.caption(z), text)
        if self.visual is not None:
            losses["visual"] = self.visual(z, frames, self.encoder.block)
        return losses


def encoder_checkpoint_options(checkpoint):
    """Recover the visual input path of a saved Stage 1 model."""
    weights = checkpoint["model"]
    plan = checkpoint.get("plan", {})
    if "window_seconds" in plan:
        raise ValueError("Windowed checkpoint requires windowed.load_windowed or train_windowed.py eval")
    norm = "encoder.vision_layernorm.weight" in weights
    num_queries = weights["encoder.queries"].shape[0]
    if plan.get("memory", {}).get("num_queries", num_queries) != num_queries:
        raise ValueError("Checkpoint query count disagrees with the stored query bank")
    if "visual_layernorm" in plan and plan["visual_layernorm"] != norm:
        raise ValueError("Vision LayerNorm setting does not match checkpoint tensors")
    return dict(
        num_queries=num_queries,
        project_time="encoder.time.weight" in weights,
        temporal_pe=plan.get("memory", {}).get("positions") != "none",
        visual_layernorm=norm,
    )


def load_encoder(path, device="cpu", block=4096):
    """For Stage 2, read only the encoder tensors out of an unmodified Stage 1 checkpoint."""
    checkpoint = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    weights = checkpoint["model"]
    encoder = Compressor(block=block, **encoder_checkpoint_options(checkpoint))
    encoder.load_state_dict(
        {k.removeprefix("encoder."): v for k, v in weights.items() if k.startswith("encoder.")},
        strict=True,
    )
    return encoder.to(device).eval().requires_grad_(False)

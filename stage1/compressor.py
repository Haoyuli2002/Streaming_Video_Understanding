"""InstructBLIP query-only path, without its language or vision backbone."""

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
        return x.reshape(len(x), self.heads, -1).transpose(0, 1)

    def part(self, q, context):
        k, v = self.split(self.key(context)), self.split(self.value(context))
        # Accumulate softmax statistics in fp32, even under CUDA autocast.
        with torch.autocast(device_type=q.device.type, enabled=False):
            scores = (q.float() @ k.float().transpose(1, 2)) / math.sqrt(q.size(-1))
            mean = self.dropout(scores.softmax(-1)) @ v.float()
            return mean, scores.logsumexp(-1, keepdim=True)

    def forward(self, x, context, block):
        q = self.split(self.query(x))
        # Merge conditional means by their partition functions. No local top-k.
        result = None
        for c in context.split(block):
            if torch.is_grad_enabled() and len(context) > block:
                part, log_z = checkpoint(self.part, q, c, use_reentrant=False)
            else:
                part, log_z = self.part(q, c)
            if result is None:
                result, log_total = part, log_z
            else:
                new_total = torch.logaddexp(log_total, log_z)
                result = result * (log_total - new_total).exp() + part * (log_z - new_total).exp()
                log_total = new_total
        out = result.transpose(0, 1).reshape(len(x), -1)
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

    def forward(self, x, visual, block):
        x = self.attention(x, x, len(x))
        if self.cross is not None:
            x = self.cross(x, visual, block)
        return self.norm(x + self.dropout(self.down(F.gelu(self.up(x)))))


class Compressor(nn.Module):
    def __init__(
        self, *, visual=2560, context=1408, width=768, heads=12, depth=12, dropout=0.1, block=4096
    ):
        super().__init__()
        self.block = block
        self.adapter = nn.Linear(visual, context)
        self.time = nn.Linear(context, context, bias=False)
        self.queries = nn.Parameter(torch.empty(32, width))
        self.norm = nn.LayerNorm(width, eps=1e-12)
        self.dropout = nn.Dropout(dropout)
        self.layers = nn.ModuleList(
            Layer(width, context, heads, i % 2 == 0, dropout) for i in range(depth)
        )
        nn.init.normal_(self.queries, std=0.02)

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
        params = dict(self.named_parameters())
        mapping = self.lavis_mapping()
        assert set(mapping) == {k for k in params if not k.startswith(("adapter.", "time."))}
        for name, source in mapping.items():
            w = state[source]
            if name == "queries" and w.ndim == 3:
                w = w.squeeze(0)
            if w.shape != params[name].shape:
                raise ValueError(f"Bad shape for {source}: {w.shape}")
            params[name].copy_(w)

    def forward(self, frames):
        """One unpadded event [T,H,W,2560] -> [32,768], before caption projection."""
        if frames.ndim != 4 or not frames.numel():
            raise ValueError("Expected non-empty [T,H,W,C] features")
        t = torch.arange(len(frames), device=frames.device)
        times = self.time(position(t, self.time.in_features))

        # Bound conversion workspace and avoid allocating a full fp32 video on CUDA.
        def project(chunk):
            return self.adapter(
                chunk if torch.is_autocast_enabled(chunk.device.type) else chunk.float()
            )

        visual = torch.cat([project(c) for c in frames.flatten(0, 2).split(self.block)])
        visual = (visual.view(len(t), -1, visual.size(-1)) + times[:, None]).flatten(0, 1)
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

    def part(self, memory, index, target, h, w):
        d = self.width // 3
        coords = torch.cat(
            [
                position(index // (h * w), d),
                position((index // w) % h, d),
                position(index % w, self.width - 2 * d),
            ],
            -1,
        )
        state = self.read(coords, memory, memory, need_weights=False)[0]
        return (1 - F.cosine_similarity(self.out(state).float(), target.float(), dim=-1)).sum()

    def forward(self, z, frames, block):
        memory = self.memory(z)
        _, h, w, _ = frames.shape
        target = frames.detach().flatten(0, 2)
        losses = []
        for begin in range(0, len(target), block):
            chunk = target[begin : begin + block]
            idx = torch.arange(begin, begin + len(chunk), device=z.device)
            losses.append(checkpoint(self.part, memory, idx, chunk, h, w, use_reentrant=False))
        return torch.stack(losses).sum() / len(target)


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


def load_encoder(path, device="cpu", block=4096):
    """For Stage 2, read only the encoder tensors out of an unmodified Stage 1 checkpoint."""
    weights = torch.load(path, weights_only=True, map_location="cpu", mmap=True)["model"]
    encoder = Compressor(block=block)
    encoder.load_state_dict(
        {k.removeprefix("encoder."): v for k, v in weights.items() if k.startswith("encoder.")},
        strict=True,
    )
    return encoder.to(device).eval().requires_grad_(False)

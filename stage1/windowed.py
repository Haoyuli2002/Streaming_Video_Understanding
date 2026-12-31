"""Shared k-second Q-Former, local visual reconstruction and one caption per Observe."""

from itertools import islice
import math

import torch
from torch.utils.checkpoint import checkpoint

from compressor import Stage1
from generation import generate_captions


class WindowedStage1(Stage1):
    """One feature grid per second. A window never reads from another window."""

    def __init__(
        self,
        *,
        window_seconds=2,
        window_batch=8,
        visual_weight=1.0,
        num_queries=32,
        block=2048,
        temporal_pe=True,
        **sizes,
    ):
        if any(type(n) is not int or n < 1 for n in (window_seconds, window_batch, block)):
            raise ValueError("Window, window batch and block sizes must be positive integers")
        if not math.isfinite(visual_weight) or visual_weight < 0:
            raise ValueError("Expected a finite nonnegative visual weight")
        super().__init__(
            "A+B",
            block,
            dropout=0.0,
            visual_layernorm=True,
            temporal_pe=temporal_pe,
            num_queries=num_queries,
            **sizes,
        )
        self.window_seconds = window_seconds
        self.window_batch = window_batch
        self.visual_weight = visual_weight

    def _windows(self, frames, reconstruct):
        # Checkpoint inputs may remain on the host. A group contains equal-length
        # windows from one event. The final partial window is always its own group.
        frames = frames.to(self.encoder.queries.device, non_blocking=True)
        z = self.encoder.batch(frames.unbind(0))
        if reconstruct:
            return z, self.visual(z, frames, self.encoder.block)
        return z, z.new_zeros(())

    def encode_event(self, frames, *, reconstruct=False):
        """Return [ceil(T/k), Q, D] and optional token-mean reconstruction loss."""
        if frames.ndim != 4 or not frames.numel() or frames.shape[-1] != self.encoder.adapter.in_features:
            raise ValueError("Expected nonempty [seconds, height, width, channels]")
        frames = frames.detach()
        k = self.window_seconds
        groups, weighted = [], []
        pos = 0
        while pos < len(frames):
            seconds = min(k, len(frames) - pos)
            count = min(self.window_batch, (len(frames) - pos) // seconds)
            span = count * seconds
            batch = frames[pos : pos + span].unflatten(0, (count, seconds))
            if torch.is_grad_enabled() and len(frames) > span:
                z, loss = checkpoint(
                    self._windows, batch, reconstruct, use_reentrant=False, preserve_rng_state=False
                )
            else:
                z, loss = self._windows(batch, reconstruct)
            groups.append(z)
            if reconstruct:
                # The grid is constant over one event. A one-second tail must
                # contribute exactly half as much as a full two-second window.
                weighted.append(loss * (span / len(frames)))
            pos += span
        return torch.cat(groups), torch.stack(weighted).sum() if reconstruct else None

    @torch.no_grad()
    def stream(self, seconds):
        """Consume one event lazily. Yield (relative start, exclusive end, [Q,D])."""
        iterator = iter(seconds)
        start = 0
        while chunk := list(islice(iterator, self.window_seconds)):
            memory, _ = self.encode_event(torch.stack(chunk))
            yield start, start + len(chunk), memory[0]
            start += len(chunk)
        if not start:
            raise ValueError("Empty event")

    def prefix(self, memory):
        if memory.ndim != 3 or not len(memory) or memory.shape[1:] != self.encoder.queries.shape:
            raise ValueError("Expected [windows, queries, width] from one event")
        # No repeated text, ground-truth visual targets or decoder outputs enter the LM.
        return self.caption(memory.flatten(0, 1))

    def forward(self, frames, backbone, text):
        z, visual = self.encode_event(frames, reconstruct=self.visual_weight > 0)
        caption = backbone.caption_loss(self.prefix(z), text)
        return {"caption": caption, "visual": visual if visual is not None else caption.new_zeros(())}

    def objective(self, losses):
        return losses["caption"] + self.visual_weight * losses["visual"]

    @torch.no_grad()
    def generate(self, memory, backbone, max_new_tokens=256):
        return generate_captions(backbone, self.prefix(memory)[None], max_new_tokens)[0]


def from_plan(plan):
    if plan.get("architecture") != "windowed_qformer_v1":
        raise ValueError("Expected a windowed Q-Former checkpoint")
    return WindowedStage1(
        window_seconds=plan["window_seconds"],
        window_batch=plan["window_batch"],
        visual_weight=plan["visual_weight"],
        num_queries=plan["memory"]["num_queries"],
        temporal_pe=plan["memory"]["positions"] != "none",
        block=plan["block"],
    )


def load_windowed(path, device="cpu"):
    """Read window boundaries and the whole projection/decoder path from a checkpoint."""
    state = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    model = from_plan(state["plan"])
    model.load_state_dict(state["model"], strict=True)
    return model.to(device).eval().requires_grad_(False)

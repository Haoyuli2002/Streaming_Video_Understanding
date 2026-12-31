"""One causal CUT/CONTINUE decision per completed one-second ViT frame pair."""
from collections import defaultdict
from dataclasses import dataclass

import torch
from torch import nn
import torch.nn.functional as F

from compressor import position

CONTINUE, CUT = 0, 1
ACTIONS = ("<CONTINUE>", "<CUT>")


class DecisionBlock(nn.Module):
    def __init__(self, width, heads, head_dim):
        super().__init__()
        self.heads = heads
        self.head_dim = head_dim
        inner = heads * head_dim
        self.attn_norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * inner)
        self.out = nn.Linear(inner, width)
        self.ffn_norm = nn.LayerNorm(width)
        self.ffn = nn.Linear(width, width)

    def forward(self, tokens):
        batch, length, _ = tokens.shape
        qkv = self.qkv(self.attn_norm(tokens)).view(batch, length, 3, self.heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind()
        attended = F.scaled_dot_product_attention(q, k, v)
        tokens = tokens + self.out(attended.transpose(1, 2).reshape(batch, length, -1))
        return tokens + F.gelu(self.ffn(self.ffn_norm(tokens)))


class SegmentationHead(nn.Module):
    def __init__(self, width=2560, heads=8, head_dim=64):
        super().__init__()
        self.types = nn.Parameter(torch.empty(3, width))
        self.decide = nn.Parameter(torch.empty(1, 1, width))
        for parameter in (self.types, self.decide):
            nn.init.normal_(parameter, std=0.02)
        self.blocks = nn.Sequential(*(DecisionBlock(width, heads, head_dim) for _ in range(2)))
        self.output = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, len(ACTIONS)))

    def inputs(self, mean, previous, current):
        return mean, previous, current

    def forward(self, mean, previous, current):
        """B x H x W x D for each input. All three groups have already arrived."""
        batch, h, w, width = current.shape
        y = position(torch.arange(h, device=current.device), width // 2)
        x = position(torch.arange(w, device=current.device), width - width // 2)
        spatial = torch.cat((y[:, None].expand(-1, w, -1), x.expand(h, -1, -1)), dim=-1)
        dtype = (torch.get_autocast_dtype(current.device.type) if torch.is_autocast_enabled(current.device.type)
                 else self.types.dtype)
        groups = torch.stack(self.inputs(mean, previous, current), dim=1).to(dtype)
        groups = groups + spatial.to(groups.dtype) * getattr(self, "spatial_scale", 1.) + self.types.to(groups.dtype)[:, None, None, :]
        tokens = torch.cat((groups.reshape(batch, 3*h*w, width), self.decide.to(groups.dtype).expand(batch, -1, -1)), dim=1)
        return self.output(self.blocks(tokens)[:, -1])


def timelines(rows, features):
    """Join cache entries by video and time; an event file boundary is never a reset at inference."""
    videos = defaultdict(list)
    if {r["event"] for r in rows} != features.keys():
        raise ValueError("Cache and event manifest disagree")
    for row in rows:
        key = row["event"]
        uid, _ = key.split("/")
        start, end = row["start_s"], row["end_s"]
        if int(start) != start or int(end) != end or not 0 <= start < end or len(features[key]) != end-start:
            raise ValueError(f"Incorrect one-second grid for {key}")
        videos[uid].append((int(start), int(end), key))
    for uid, spans in videos.items():
        spans.sort()
        for (_, end, previous), (start, _, key) in zip(spans, spans[1:]):
            if end != start or features[previous].shape[1:] != features[key].shape[1:]:
                raise ValueError(f"Discontinuous timeline or patch grid in {uid} at {start}")
    return videos


class BoundaryTraining:
    """Teacher-forced histories from the original timeline, even for shuffled caption batches."""
    def __init__(self, rows, features):
        self.features = features
        self.previous = {}
        for spans in timelines(rows, features).values():
            previous = None
            for _, _, key in spans:
                self.previous[key] = previous
                previous = key
        self.positives = sum(key is not None for key in self.previous.values())
        self.negatives = sum(len(frames)-1 for frames in features.values())
        if not self.positives or not self.negatives:
            raise ValueError("Boundary supervision needs both CUT and CONTINUE")
        self.cut_weight = self.negatives / self.positives

    def chunks(self, key, device, chunk_size):
        frames = self.features[key].to(device)
        previous = self.previous[key]
        if previous is not None:
            past = self.features[previous]
            mean = past.mean(dim=0, dtype=torch.float32).to(device=device, dtype=frames.dtype)
            yield mean[None], past[-1:].to(device), frames[:1], CUT
        running_sum = torch.zeros_like(frames[0], dtype=torch.float32)
        for start in range(1, len(frames), chunk_size):
            stop = min(start + chunk_size, len(frames))
            prev = frames[start-1:stop-1]
            sums = prev.cumsum(0, dtype=torch.float32) + running_sum
            count = torch.arange(start, stop, device=device)[:, None, None, None]
            yield (sums / count).to(frames.dtype), prev, frames[start:stop], CONTINUE
            running_sum = sums[-1]

    def backward(self, head, keys, chunk_size=4):
        """Normalize over all weighted decision seconds in this EBS, across all chunks."""
        device = next(head.parameters()).device
        denominator = sum(len(self.features[k])-1 + self.cut_weight * (self.previous[k] is not None)
                          for k in keys)
        total = torch.zeros((), device=device)
        for key in keys:
            for mean, prev, current, action in self.chunks(key, device, chunk_size):
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    logits = head(mean, prev, current)
                    labels = torch.full((len(current),), action, dtype=torch.long, device=device)
                    loss = F.cross_entropy(logits.float(), labels, reduction="sum")
                    loss = loss * ((self.cut_weight if action == CUT else 1.) / denominator)
                loss.backward()
                total += loss.detach()
        return total


@dataclass
class EventMemory:
    start: int
    end: int
    learnables: torch.Tensor


@torch.no_grad()
def stream_events(head, encoder, seconds, threshold=0.5):
    """Yield [start,end) and Q-Former learnables at predicted cuts and at EOF."""
    device = next(head.parameters()).device
    buffered = []
    previous_time = None
    for t, frame in seconds:
        if previous_time is not None and t != previous_time + 1:
            raise ValueError("Expected consecutive one-second features")
        current = frame.to(device)
        if buffered:
            mean = (running_sum / len(buffered)).to(current.dtype)
            logits = head(mean[None], previous[None], current[None])
            if logits.float().softmax(-1)[0, CUT].item() >= threshold:
                yield EventMemory(start, t, encoder(torch.stack(buffered).to(device)))
                buffered.clear()
        if not buffered:
            start = t
            running_sum = torch.zeros_like(current, dtype=torch.float32)
        buffered.append(frame)
        running_sum.add_(current)
        previous = current
        previous_time = t
    if buffered:
        yield EventMemory(start, previous_time + 1, encoder(torch.stack(buffered).to(device)))


def match_boundaries(predicted, reference, tolerance):
    """One-to-one, order-preserving matches of sorted internal boundaries."""
    i = j = matched = 0
    while i < len(predicted) and j < len(reference):
        if predicted[i] < reference[j] - tolerance:
            i += 1
        elif reference[j] < predicted[i] - tolerance:
            j += 1
        else:
            matched += 1
            i += 1
            j += 1
    return matched


@torch.no_grad()
def evaluate_boundaries(net, rows, features):
    predicted_count = reference_count = 0
    matched = [0, 0, 0]
    segments = {}
    device = next(net.parameters()).device
    for uid, spans in timelines(rows, features).items():
        seconds = ((start+i, frame) for start, _, key in spans for i, frame in enumerate(features[key]))
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            segments[uid] = [[event.start, event.end] for event in
                             stream_events(net.segmentation, net.encoder, seconds)]
        predicted = [a for a, _ in segments[uid][1:]]
        reference = [a for a, _, _ in spans[1:]]
        predicted_count += len(predicted)
        reference_count += len(reference)
        for tolerance in range(len(matched)):
            matched[tolerance] += match_boundaries(predicted, reference, tolerance)
    return dict(predicted_segments=segments, predicted_cuts=predicted_count, gt_cuts=reference_count,
                boundary_f1={str(t): 2*n / max(1, predicted_count + reference_count)
                             for t, n in enumerate(matched)})

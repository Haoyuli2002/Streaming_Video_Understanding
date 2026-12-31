"""Causal ESTimator event boundary detection from frozen visual features."""
from collections import deque
from math import isfinite, sqrt
from statistics import mean, pvariance

import torch
from torch import nn
import torch.nn.functional as F


def cosine_error(prediction, observed):
    """Equation 2 of Online Generic Event Boundary Detection (ICCV 2025)."""
    return ((1 - F.cosine_similarity(prediction.float(), observed.float(), dim=-1)) / 2).clamp(0, 1)


class EventAnticipator(nn.Module):
    def __init__(self, feature_dim=2560, width=256, heads=8, history=8):
        super().__init__()
        self.history = history
        self.input = nn.Linear(feature_dim, width)
        self.positions = nn.Embedding(history, width)
        nn.init.normal_(self.positions.weight, std=0.02)
        self.readout = nn.Parameter(torch.empty(1, 1, width))
        nn.init.normal_(self.readout, std=0.02)
        self.blocks = nn.ModuleList(
            nn.TransformerEncoderLayer(width, heads, dim_feedforward=4 * width, dropout=0.,
                                       activation="gelu", batch_first=True, norm_first=True)
            for _ in range(3)
        )
        self.output = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, feature_dim))
        self.register_buffer("lags", torch.arange(history), persistent=False)
        self.register_buffer("causal_mask", torch.ones(history+1, history+1, dtype=torch.bool).triu(1),
                             persistent=False)

    def forward(self, history, lengths):
        """Predict the next feature from right-padded, already observed features."""
        lengths = lengths[:, None]
        padding = self.lags >= lengths
        positions = (self.history - lengths + self.lags).clamp(max=self.history-1)
        tokens = self.input(history) + self.positions(positions)
        tokens = torch.cat((tokens, self.readout.expand(len(history), -1, -1)), dim=1)
        padding = F.pad(padding, (0, 1), value=False)
        for block in self.blocks:
            tokens = block(tokens, src_mask=self.causal_mask, src_key_padding_mask=padding)
        return self.output(tokens[:, -1])

    def errors(self, features, first, stop):
        """Evaluate t in [first, stop). Only the cosine comparison sees feature t."""
        steps = torch.arange(first, stop, device=features.device)
        start = (steps - self.history).clamp_min(0)
        lengths = steps - start
        indices = start[:, None] + torch.minimum(self.lags, lengths[:, None]-1)
        predicted = self(features[indices], lengths)
        return cosine_error(predicted, features[steps])


def _balanced_bce(probabilities, labels, valid):
    positives = (labels * valid).sum()
    negatives = valid.sum() - positives
    ratio = negatives / positives.clamp_min(1)
    positive_weight = torch.where((positives > 0) & (negatives > 0), ratio, 1.)
    weights = (1 + labels * (positive_weight-1)) * valid
    bce = F.binary_cross_entropy(probabilities.clamp(1e-6, 1-1e-6), labels, reduction="none")
    return (weights * bce).sum() / weights.sum().clamp_min(1)


def est_rest_loss(errors, labels, valid, alpha=0.5):
    """Rows contain chronological errors through the anchor in the last column."""
    sizes = valid.sum(dim=1)
    regional_errors = (errors * valid).sum(dim=1) / sizes
    est = _balanced_bce(errors, labels, valid) * sizes.float().mean()
    rest = _balanced_bce(regional_errors, labels[:, -1], valid[:, -1])
    return est + alpha * rest, est, rest


class OnlineBoundaryDiscriminator:
    """Threshold against past errors and append the current error after voting."""
    def __init__(self, queue_size=21, tau=1.5, warmup=3):
        if not 2 <= warmup <= queue_size or not isfinite(tau) or tau < 0:
            raise ValueError("Invalid OBD queue size, warmup, or threshold")
        self.history = deque(maxlen=queue_size)
        self.tau, self.warmup = tau, warmup

    def step(self, error):
        cut = False
        if len(self.history) >= self.warmup:
            cut = error > mean(self.history) + self.tau * sqrt(pvariance(self.history))
        self.history.append(error)
        return cut


def detect_boundaries(errors, queue_size=21, tau=1.5):
    """The first prediction corresponds to t=1; each returned time is causal."""
    detector = OnlineBoundaryDiscriminator(queue_size, tau)
    return [t for t, error in enumerate(errors, start=1) if detector.step(error)]

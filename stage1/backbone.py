"""Frozen Qwen3.5-4B. Load a normal HF snapshot or this project's split safetensors."""

import json
import math
from itertools import islice
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration, Qwen3_5Config
from transformers.models.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel, Qwen3_5VisionModel

from transformers.models.qwen3_vl.video_processing_qwen3_vl import Qwen3VLVideoProcessor

from observe import frames


def pad_frame_to_grid(image, grid=32):
    """Keep all source pixels and center them on the Qwen patch grid."""
    h, w = image.shape[:2]
    dh, dw = -h % grid, -w % grid
    if dh == dw == 0:
        return image
    return np.pad(image, ((dh // 2, dh - dh // 2), (dw // 2, dw - dw // 2), (0, 0)))


def resized_wh(width, height, target_wh):
    """Keep the original aspect ratio up to rounding on Qwen's merged patch grid."""
    scale = min(1., math.sqrt(math.prod(target_wh) / (width * height)))
    return tuple(max(1, round(side * scale / 32)) * 32 for side in (width, height))


class VisionPatchLinear(nn.Module):
    """Project each already patchified Qwen token with the frozen Conv3d weights."""

    def __init__(self, projection):
        super().__init__()
        if (projection.kernel_size != projection.stride or projection.padding != (0, 0, 0)
                or projection.dilation != (1, 1, 1) or projection.groups != 1):
            raise ValueError("Vision patch projection requires one convolution output per input patch")
        self.proj = projection

    def forward(self, patches):
        weight = self.proj.weight.flatten(1)
        return F.linear(patches.reshape(-1, weight.shape[1]).to(weight.dtype), weight, self.proj.bias)


class FrozenLinearCPU(torch.autograd.Function):
    """Use CPU fp32 GEMM without keeping a second fp32 copy of the entire frozen LM."""

    @staticmethod
    def forward(ctx, x, weight, bias):
        ctx.save_for_backward(weight)
        return F.linear(x.float(), weight.float(), None if bias is None else bias.float()).to(
            x.dtype
        )

    @staticmethod
    def backward(ctx, grad):
        (weight,) = ctx.saved_tensors
        return (grad.float() @ weight.float()).to(grad.dtype), None, None


def cpu_linear(x, module):
    return FrozenLinearCPU.apply(x, module.weight, module.bias)


class CheckpointedDecoderLayer(nn.Module):
    """Recompute a frozen, deterministic decoder layer even in eval mode."""

    def __init__(self, layer):
        super().__init__()
        self.layer = layer

    def forward(self, hidden_states, **kwargs):
        if not torch.is_grad_enabled() or not hidden_states.requires_grad:
            return self.layer(hidden_states, **kwargs)
        if self.layer.training or kwargs.get("use_cache") or kwargs.get("past_key_values") is not None:
            raise RuntimeError("Checkpointing requires a frozen eval decoder without a KV cache")
        # Backpropagate into the prefix. This layer has no dropout or trainable weights.
        return checkpoint(lambda x: self.layer(x, **kwargs), hidden_states,
                          use_reentrant=True, preserve_rng_state=False)


def load_split(path, vision_file, device, dtype, *, load_vision=True):
    from accelerate import init_empty_weights
    from safetensors.torch import load_file

    cfg = Qwen3_5Config.from_pretrained(path, local_files_only=True)
    with init_empty_weights():
        text = Qwen3_5TextModel(cfg.text_config)
        visual = Qwen3_5VisionModel(cfg.vision_config) if load_vision else None
    state = {}
    for part in ("text1", "text2"):
        state.update(load_file(path / (part + ".safetensors")))
    text.load_state_dict(state, strict=True, assign=True)
    if visual is not None:
        visual.load_state_dict(load_file(vision_file), strict=True, assign=True)
        visual.to(device=device, dtype=dtype)
    if not cfg.text_config.tie_word_embeddings:
        raise ValueError("Split cache requires tied embeddings")
    text.to(device=device, dtype=dtype)
    return visual, text, text.embed_tokens


class FrozenQwen(nn.Module):
    def __init__(self, path, device, dtype, prompt, vision_file=None, *, paired=True, vision_cfg=None,
                 load_vision=True, checkpoint_decoder=False):
        super().__init__()
        path = Path(path)
        if vision_file:
            self.vision, self.text, self.head = load_split(
                path, vision_file, device, dtype, load_vision=load_vision
            )
            proc_path = vision_file.parent
        else:
            if not load_vision:
                raise ValueError("Cache-only mode requires the split checkpoint")
            model = Qwen3_5ForConditionalGeneration.from_pretrained(
                path, local_files_only=True, dtype=dtype, attn_implementation="sdpa"
            ).to(device)
            self.vision, self.text, self.head = (
                model.model.visual,
                model.model.language_model,
                model.lm_head,
            )
            proc_path = path
        if self.text.config.hidden_size != 2560 or (
            self.vision is not None and self.vision.config.out_hidden_size != 2560
        ):
            raise ValueError("Expected Qwen3.5-4B, width 2560")
        if checkpoint_decoder:
            self.text.layers = nn.ModuleList(CheckpointedDecoderLayer(l) for l in self.text.layers)
        self.requires_grad_(False)
        self.eval()
        self.cpu_fallback = torch.device(device).type == "cpu" and dtype == torch.bfloat16
        if self.cpu_fallback:
            from functools import partial

            if self.vision is not None:
                self.vision.float()
            for module in self.text.modules():
                if isinstance(module, nn.Linear):
                    module.forward = partial(cpu_linear, module=module)
        self.dtype = dtype
        self.device = device
        self.paired = paired
        if self.vision is None:
            self.processor = None
        elif paired:
            # One two-frame video per second keeps spatial resizing independent of batch length.
            cfg = vision_cfg or json.loads((Path(__file__).resolve().parents[1] / "config.json").read_text())["vision"]
            self.target_wh = cfg.get("target_wh")
            self.pad_to_grid = cfg.get("pad_to_grid", False)
            if self.target_wh and self.pad_to_grid:
                raise ValueError("Select source-size padding or resizing, not both")
            if self.vision.config.temporal_patch_size != 2 or cfg["fps"] != 2:
                raise ValueError("Paired encoding expects temporal_patch_size=2 at 2 FPS")
            self.processor = Qwen3VLVideoProcessor(
                size={"shortest_edge": cfg["min_pixels"], "longest_edge": cfg["max_pixels"]}
            )
        else:
            self.processor = Qwen2VLImageProcessor.from_dict(
                json.loads((proc_path / "preprocessor_config.json").read_text())
            )
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        rendered = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        before, after = rendered.split(prompt)
        self.before = self.ids(before)
        self.after = self.ids(prompt + after)
        self.eos = self.tokenizer.eos_token_id
        if self.eos is None:
            raise ValueError("Missing EOS token")

    def ids(self, text):
        return torch.tensor(
            self.tokenizer.encode(text, add_special_tokens=False),
            device=self.device,
            dtype=torch.long,
        )

    @torch.no_grad()
    def encode(self, event, frame_batch):
        if self.vision is None:
            raise RuntimeError("Cannot encode a cache miss without a vision tower")
        if frame_batch < 1:
            raise ValueError("Expected at least one group per batch")
        fps = 2 if self.paired else 1
        stream = iter(frames(event, fps=fps))
        tokens = []
        grid = None
        while images := list(islice(stream, frame_batch * fps)):
            if self.paired:
                source_size = getattr(self, "pad_to_grid", False)
                if source_size:
                    images = [pad_frame_to_grid(image) for image in images]
                elif getattr(self, "target_wh", None):
                    h, w = images[0].shape[:2]
                    size = resized_wh(w, h, self.target_wh)
                    if size != (w, h):
                        images = [
                            np.asarray(Image.fromarray(x).resize(size, Image.Resampling.BICUBIC))
                            for x in images
                        ]
                if len(images) % 2:
                    images.append(images[-1])
                pairs = [np.stack(images[i:i+2]) for i in range(0, len(images), 2)]
                batch = self.processor(
                    videos=pairs, return_tensors="pt", input_data_format="channels_last",
                    do_sample_frames=False,
                    **({"do_resize": False} if source_size else {}),
                )
                pixels, thw = batch.pixel_values_videos, batch.video_grid_thw
                if source_size and tuple(thw[0, 1:].tolist()) != tuple(d // 16 for d in images[0].shape[:2]):
                    raise ValueError("Video processor changed source-size grid")
            else:
                batch = self.processor(
                    images=images, return_tensors="pt", input_data_format="channels_last"
                )
                pixels, thw = batch.pixel_values, batch.image_grid_thw
            t, h, w = thw[0].tolist()
            if t != 1 or len(thw) != len(images) // fps or not (thw == thw[0]).all():
                raise ValueError("Expected one consistent spatial grid per second")
            shape = (h // 2, w // 2)
            if grid is not None and grid != shape:
                raise ValueError("Grid changed within one event")
            grid = shape
            vision_device = next(self.vision.parameters(), self.before if hasattr(self, "before") else pixels).device
            out = self.vision(
                pixels.to(vision_device, self.vision.dtype), grid_thw=thw.to(vision_device)
            ).pooler_output
            tokens.append(out.reshape(len(thw), *grid, 2560))
        result = torch.cat(tokens)
        if len(result) != event.end - event.start:
            raise ValueError("Temporal group count mismatch")
        return result

    def caption_loss(self, prefix, caption):
        # Only caption and EOS positions. The previous token predicts each target.
        target = torch.cat([self.ids(caption), self.before.new_tensor([self.eos])])
        embedding = self.text.embed_tokens
        inputs = torch.cat(
            [
                embedding(self.before),
                prefix.to(self.before.device).to(self.dtype),
                embedding(self.after),
                embedding(target[:-1]),
            ]
        )
        # Do not use no_grad here. The frozen LM is differentiable w.r.t. the 32 inputs.
        hidden = self.text(inputs_embeds=inputs[None], use_cache=False).last_hidden_state
        hidden = hidden[0, -len(target) :]

        return self.target_loss(hidden, target)

    def batch_caption_loss(self, prefixes, captions):
        """Causal right padding. The loss covers only the real caption and EOS per row."""
        embedding = self.text.embed_tokens
        targets, inputs = [], []
        # Transfer once before taking row views. Avoid a combined MPS to CPU
        # dtype conversion on tensors with a nonzero storage offset.
        if isinstance(prefixes, torch.Tensor):
            prefixes = prefixes.to(self.before.device).to(self.dtype)
        else:
            # Each event has its own real prefix length. Pad only after the caption.
            prefixes = [p.to(self.before.device).to(self.dtype) for p in prefixes]
        for prefix, caption in zip(prefixes, captions, strict=True):
            target = torch.cat([self.ids(caption), self.before.new_tensor([self.eos])])
            inputs.append(torch.cat([
                embedding(self.before), prefix,
                embedding(self.after), embedding(target[:-1]),
            ]))
            targets.append(target)
        batch = nn.utils.rnn.pad_sequence(inputs, batch_first=True)
        hidden = self.text(inputs_embeds=batch, use_cache=False).last_hidden_state
        return torch.stack([
            self.target_loss(row[len(inp)-len(tgt):len(inp)], tgt)
            for row, inp, tgt in zip(hidden, inputs, targets, strict=True)
        ])

    def target_loss(self, hidden, target):
        def ce(x, y):
            if self.cpu_fallback:
                # A full 248k x 2560 FP32 copy would take 2.5 GB on unified memory.
                logits = torch.cat([
                    FrozenLinearCPU.apply(x, w, None)
                    for w in self.head.weight.split(16384, dim=0)
                ], dim=-1)
            else:
                logits = F.linear(x, self.head.weight)
            return F.cross_entropy(logits.float(), y, reduction="sum")

        parts = [
            checkpoint(ce, x, y, use_reentrant=False)
            for x, y in zip(hidden.split(128), target.split(128))
        ]
        return torch.stack(parts).sum() / len(target)

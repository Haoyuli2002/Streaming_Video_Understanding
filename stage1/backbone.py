"""Frozen Qwen3.5-4B. Load a normal HF snapshot or this project's split safetensors."""

import json
from itertools import islice
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration, Qwen3_5Config
from transformers.models.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel, Qwen3_5VisionModel

from observe import frames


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


def load_split(path, vision_file, device, dtype):
    from accelerate import init_empty_weights
    from safetensors.torch import load_file

    cfg = Qwen3_5Config.from_pretrained(path, local_files_only=True)
    with init_empty_weights():
        text = Qwen3_5TextModel(cfg.text_config)
        visual = Qwen3_5VisionModel(cfg.vision_config)
    state = {}
    for part in ("text1", "text2"):
        state.update(load_file(path / (part + ".safetensors")))
    text.load_state_dict(state, strict=True, assign=True)
    visual.load_state_dict(load_file(vision_file), strict=True, assign=True)
    if not cfg.text_config.tie_word_embeddings:
        raise ValueError("Split cache requires tied embeddings")
    visual.to(device=device, dtype=dtype)
    text.to(device=device, dtype=dtype)
    return visual, text, text.embed_tokens


class FrozenQwen(nn.Module):
    def __init__(self, path, device, dtype, prompt, vision_file=None):
        super().__init__()
        path = Path(path)
        if vision_file:
            self.vision, self.text, self.head = load_split(path, vision_file, device, dtype)
            proc_path = vision_file.parent
        else:
            model = Qwen3_5ForConditionalGeneration.from_pretrained(
                path, local_files_only=True, dtype=dtype, attn_implementation="sdpa"
            ).to(device)
            self.vision, self.text, self.head = (
                model.model.visual,
                model.model.language_model,
                model.lm_head,
            )
            proc_path = path
        if self.text.config.hidden_size != 2560 or self.vision.config.out_hidden_size != 2560:
            raise ValueError("Expected Qwen3.5-4B, width 2560")
        self.requires_grad_(False)
        self.eval()
        self.cpu_fallback = torch.device(device).type == "cpu" and dtype == torch.bfloat16
        if self.cpu_fallback:
            from functools import partial

            self.vision.float()
            for module in self.text.modules():
                if isinstance(module, nn.Linear):
                    module.forward = partial(cpu_linear, module=module)
        self.dtype = dtype
        self.device = device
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
        stream = iter(frames(event))
        tokens = []
        grid = None
        while images := list(islice(stream, frame_batch)):
            batch = self.processor(
                images=images, return_tensors="pt", input_data_format="channels_last"
            )
            thw = batch.image_grid_thw
            t, h, w = thw[0].tolist()
            if t != 1 or len(thw) != len(images) or not (thw == thw[0]).all():
                raise ValueError("Each frame must be an independent image with a consistent grid")
            shape = (h // 2, w // 2)
            if grid is not None and grid != shape:
                raise ValueError("Grid changed within one event")
            grid = shape
            out = self.vision(
                batch.pixel_values.to(self.device, self.vision.dtype), grid_thw=thw.to(self.device)
            ).pooler_output
            tokens.append(out.reshape(len(images), *grid, 2560))
        result = torch.cat(tokens)
        if len(result) != event.end - event.start:
            raise ValueError("Frame count mismatch")
        return result

    def caption_loss(self, prefix, caption):
        # Only caption and EOS positions. The previous token predicts each target.
        target = torch.cat([self.ids(caption), self.before.new_tensor([self.eos])])
        embedding = self.text.embed_tokens
        inputs = torch.cat(
            [
                embedding(self.before),
                prefix.to(self.dtype),
                embedding(self.after),
                embedding(target[:-1]),
            ]
        )
        # Do not use no_grad here. The frozen LM is differentiable w.r.t. the 32 inputs.
        hidden = self.text(inputs_embeds=inputs[None], use_cache=False).last_hidden_state
        hidden = hidden[0, -len(target) :]

        def ce(x, y):
            logits = (
                FrozenLinearCPU.apply(x, self.head.weight, None)
                if self.cpu_fallback
                else F.linear(x, self.head.weight)
            )
            return F.cross_entropy(logits.float(), y, reduction="sum")

        parts = [
            checkpoint(ce, x, y, use_reentrant=False)
            for x, y in zip(hidden.split(128), target.split(128))
        ]
        return torch.stack(parts).sum() / len(target)

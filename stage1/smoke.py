"""One real example, full 4B forward/backward. No optimizer update or checkpoint."""

import argparse
import json
from pathlib import Path

import torch
from backbone import FrozenQwen
from compressor import Stage1
from observe import examples

D = Path(__file__).resolve().parent
BASE = D.parent
CFG = json.loads((BASE / "config.json").read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blip", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--qwen", required=True, type=Path)
    parser.add_argument("--vision-file", type=Path, help="Only for the split safetensors cache")
    parser.add_argument("--labels", type=Path, default=BASE / CFG["data"]["labels"])
    parser.add_argument("--splits", type=Path, default=BASE / "data/split.csv")
    parser.add_argument("--uid", default="E02.4374")
    parser.add_argument("--index", type=int, default=5, help="Zero-based Observe index")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--media", type=Path)
    source.add_argument("--sample-map", type=Path)
    args = parser.parse_args()
    torch.manual_seed(31)
    torch.set_num_threads(5)
    media = args.media or args.sample_map.parent
    event = next(
        (
            e
            for e in examples(args.labels, args.splits, media, "train", args.sample_map)
            if e.uid == args.uid and e.index == args.index
        ),
        None,
    )
    if event is None:
        parser.error(f"No training Observe for {args.uid}/{args.index}")
    if not event.video.is_file():
        parser.error(f"Missing video: {event.video}")
    q = FrozenQwen(
        args.qwen,
        args.device,
        torch.bfloat16,
        CFG["memory"]["prompt"],
        args.vision_file,
    )
    print(event, flush=True)
    with torch.no_grad():
        features = q.encode(event, 1)
    assert features.shape[0] == event.end - event.start and features.shape[-1] == 2560
    print("vision", features.shape, flush=True)
    model = Stage1(block=1024)
    if args.blip:
        model.encoder.init_blip(args.blip)
    model.to(args.device)
    z = model.encoder(features)
    assert z.shape == (32, 768)
    z.retain_grad()
    loss = q.caption_loss(model.caption(z), event.caption)
    print("loss", loss.item(), flush=True)
    loss.backward()
    norms = {}
    for key, p in [
        ("z", z),
        ("query", model.encoder.queries),
        ("adapter", model.encoder.adapter.weight),
        ("time", model.encoder.time.weight),
        ("caption", model.caption.weight),
        ("cross", model.encoder.layers[0].cross.value.weight),
    ]:
        norms[key] = p.grad.norm().item()
        assert torch.isfinite(p.grad).all() and norms[key] > 0, key
    assert not any(p.grad is not None or p.requires_grad for p in q.parameters())
    print(
        json.dumps(
            dict(
                init=str(args.blip or "random"),
                memory=list(z.shape),
                loss=loss.item(),
                grad_norms=norms,
                qwen_frozen=True,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

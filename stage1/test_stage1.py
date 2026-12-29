"""CPU checks independent of model downloads or training media."""

import csv
import gzip
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

import torch
from torch import nn
import torch.nn.functional as F

from backbone import FrozenQwen, FrozenLinearCPU
from compressor import Stage1, Compressor
from observe import examples
from train import save, restore, group

SMALL = dict(width=16, heads=4, visual=12, context=10, depth=3, dropout=0.0)


class TinyFrozen(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(12, 5)
        self.requires_grad_(False)

    def encode(self, x, batch):
        return x.frames

    def caption_loss(self, x, text):
        return self.proj(x).square().mean() * float(text)


class Causal(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_tokens = nn.Embedding(10, 6)

    def forward(self, inputs_embeds, use_cache):
        return SimpleNamespace(last_hidden_state=inputs_embeds.cumsum(1))


class Checks(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(31)
        torch.set_num_threads(2)

    def test_observe_only(self):
        with tempfile.TemporaryDirectory() as root:
            d = Path(root)
            fields = ["uid", "split", "video_path", "line_1based", "events"]
            with (d / "s.csv").open("w", newline="") as f, gzip.open(d / "e.gz", "wt") as out:
                w = csv.writer(f)
                w.writerow(fields)
                for i, split in enumerate(["train", "validation", "test", "development"]):
                    w.writerow([f"E0{i}.1", split, "x.mp4", i + 1, 2])
                    row = dict(
                        uid=f"E0{i}.1",
                        task="event",
                        video_path="x.mp4",
                        fps=4,
                        summary="ignored",
                        events=[
                            dict(start_s=0, end_s=3, release_s=10, caption="short"),
                            dict(start_s=3, end_s=815, release_s=815, caption="long"),
                        ],
                    )
                    out.write(json.dumps(row) + "\n")
            rows = list(examples(d / "e.gz", d / "s.csv", d, "train"))
            self.assertEqual(
                [(e.start, e.end, e.caption) for e in rows], [(0, 3, "short"), (3, 815, "long")]
            )

    def test_chunked_gradient(self):
        x = torch.randn(31, 2, 3, 12)
        net = Compressor(**SMALL, block=1024)
        weight = torch.randn(32, 16)

        def run(block):
            net.block = block
            out = net(x)
            grads = torch.autograd.grad((out * weight).sum(), tuple(net.parameters()))
            return [out, *grads]

        for a, b in zip(run(1024), run(17)):
            torch.testing.assert_close(a, b, rtol=3e-4, atol=5e-5)
        self.assertEqual(net(torch.randn(812, 1, 1, 12)).shape, (32, 16))

    def test_loader(self):
        enc = Compressor(**SMALL)
        mapping = enc.lavis_mapping()
        state = {src: enc.state_dict()[dst] for dst, src in mapping.items()}
        state["query_tokens"] = state["query_tokens"][None]
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "test.pth"
            torch.save({"model": state}, path)
            new = Compressor(**SMALL)
            new.init_blip(path)
            for key in mapping:
                torch.testing.assert_close(new.state_dict()[key], enc.state_dict()[key])
            state.pop("Qformer.bert.encoder.layer.0.crossattention.self.key.weight")
            torch.save(state, path)
            with self.assertRaises(KeyError):
                new.init_blip(path)

    def test_train_driver_resume(self):
        import train
        from contextlib import redirect_stdout
        from io import StringIO
        from unittest.mock import patch

        def build(arm, block):
            return Stage1(arm, block, **{**SMALL, "dropout": 0.1})

        data = [SimpleNamespace(frames=torch.randn(i, 2, 2, 12), caption=i) for i in [1, 2, 4]]
        frozen = TinyFrozen()
        with tempfile.TemporaryDirectory() as root:
            d = Path(root)
            init = Compressor(**SMALL)
            source = {v: init.state_dict()[k] for k, v in init.lavis_mapping().items()}
            torch.save({"model": source}, d / "blip.pt")
            args = SimpleNamespace(
                mode="train",
                device="cpu",
                batch=2,
                arm="A",
                block=11,
                frame_batch=1,
                epochs=2,
                blip=d / "blip.pt",
                qwen=d,
                vision_file=None,
                checkpoint=None,
                lr=1e-4,
                labels=d / "blip.pt",
                splits=d / "blip.pt",
                sample_map=None,
                limit=None,
                run=d / "reference",
                save_every=1,
            )
            with patch.object(train, "manifest", return_value=data), patch.object(
                train, "Stage1", build
            ), patch("backbone.FrozenQwen", return_value=frozen), redirect_stdout(StringIO()):
                train.main(args)
                args.checkpoint = args.run / "step-000001.pt"
                args.run = d / "restart"
                args.blip = None
                train.main(args)
                args.mode = "eval"
                args.checkpoint = args.run / "epoch-002.pt"
                train.main(args)
            left, right = [
                torch.load(d / f / "epoch-002.pt", weights_only=True)
                for f in ("reference", "restart")
            ]
            self.assertEqual(right["step"], 4)
            for k, v in left["model"].items():
                torch.testing.assert_close(v, right["model"][k], atol=0, rtol=0)

    def test_caption_shift(self):
        q = FrozenQwen.__new__(FrozenQwen)
        nn.Module.__init__(q)
        q.text = Causal()
        q.head = nn.Linear(6, 10, bias=False)
        q.requires_grad_(False)
        q.before, q.after = torch.tensor([1]), torch.tensor([2, 3])
        q.ids = lambda text: torch.tensor([4, 5])
        q.eos = 6
        q.dtype = torch.float32
        q.cpu_fallback = False
        prefix = torch.randn(32, 6, requires_grad=True)
        loss = q.caption_loss(prefix, "caption")
        full = torch.cat(
            (
                q.text.embed_tokens(q.before),
                prefix,
                q.text.embed_tokens(torch.tensor([2, 3, 4, 5, 6])),
            )
        )
        logits = q.head(full.cumsum(0))
        labels = torch.tensor([-100] * 35 + [4, 5, 6])
        torch.testing.assert_close(loss, F.cross_entropy(logits[:-1], labels[1:]))
        loss.backward()
        self.assertGreater(float(prefix.grad.norm()), 0.0)
        self.assertTrue(all(p.grad is None for p in q.parameters()))

    def test_frozen_cpu_backward(self):
        w = torch.randn(11, 7)
        x = torch.randn(3, 7, requires_grad=True)
        y = FrozenLinearCPU.apply(x, w, None)
        y.square().sum().backward()
        torch.testing.assert_close(x.grad, 2 * F.linear(x, w) @ w)

    def test_arms_and_resume(self):
        frozen = TinyFrozen()
        batch = [SimpleNamespace(frames=torch.randn(t, 2, 2, 12), caption=t) for t in (1, 7)]
        for arm in ["A", "B", "A+B"]:
            net = Stage1(arm, 13, **SMALL)
            opt = torch.optim.AdamW(net.parameters(), lr=1e-4)
            loss = group(net, frozen, batch, 1, True)
            self.assertEqual(
                set(loss), {name for k, name in [("A", "caption"), ("B", "visual")] if k in arm}
            )
            self.assertTrue(
                all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
            )
            self.assertGreater(float(net.encoder.queries.grad.norm()), 0.0)
            self.assertTrue(all(p.grad is None for p in frozen.parameters()))
            if arm == "A":
                grads = [p.grad.clone() for p in net.parameters()]
                opt.zero_grad()
                for e in batch:
                    (net(e.frames, frozen, e.caption)["caption"] / len(batch)).backward()
                for p, g in zip(net.parameters(), grads):
                    torch.testing.assert_close(p.grad, g)
            before = net.encoder.queries.detach().clone()
            opt.step()
            self.assertFalse(torch.equal(net.encoder.queries, before))
            with tempfile.TemporaryDirectory() as root:
                path = Path(root) / "checkpoint.pt"
                plan = {"device": "cpu"}
                save(path, net, opt, 1, plan)
                resumed = Stage1(arm, 13, **SMALL)
                new_opt = torch.optim.AdamW(resumed.parameters())
                self.assertEqual(restore(path, resumed, new_opt, plan), 1)
                self.assertEqual(len(new_opt.state), len(opt.state))
                for a, b in zip(net.parameters(), resumed.parameters()):
                    torch.testing.assert_close(a, b)


if __name__ == "__main__":
    unittest.main()

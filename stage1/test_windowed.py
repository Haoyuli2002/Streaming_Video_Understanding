"""Small CPU equivalence, gradient, streaming and cached driver tests."""

import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch import nn
import torch.nn.functional as F

from compressor import encoder_checkpoint_options
from observe_feature_store import file_hash, store, read
import train_windowed as driver
import windowed
from windowed import WindowedStage1

SMALL = dict(width=16, heads=4, visual=12, context=10, depth=2)


class Frozen(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(12, 4).requires_grad_(False)
        self.calls = []

    def caption_loss(self, prefix, text):
        self.calls.append((prefix.detach().clone(), text))
        return self.proj(prefix).square().mean() * len(text)


class Windows(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        torch.set_num_threads(1)

    def test_stream_is_causal_preserves_tail_and_resets(self):
        model = WindowedStage1(**SMALL, window_seconds=2, window_batch=2)
        x = torch.randn(5, 2, 3, 12)
        arrivals = []

        def feed():
            for i, grid in enumerate(x):
                arrivals.append(i)
                yield grid

        stream = model.stream(feed())
        a = next(stream)
        self.assertEqual(arrivals, [0, 1])
        self.assertFalse(a[2].requires_grad)
        parts = [a, *stream]
        self.assertEqual([(i, j) for i, j, z in parts], [(0, 2), (2, 4), (4, 5)])
        self.assertEqual(next(model.stream(x[:1]))[:2], (0, 1))
        z, unused = model.encode_event(x)
        self.assertIsNone(unused)
        self.assertEqual(tuple(z.shape), (3, 32, 16))
        torch.testing.assert_close(torch.stack([m for _, _, m in parts]), z, atol=2e-6, rtol=2e-5)
        y = x.clone()
        y[2:4] += 9
        other, _ = model.encode_event(y)
        torch.testing.assert_close(other[[0, 2]], z[[0, 2]])
        self.assertGreater(float((other[1] - z[1]).detach().abs().max()), 0.01)
        self.assertFalse(torch.allclose(z[0], model.encode_event(x[:2].flip(0))[0][0]))

    def test_window_counts_and_invalid_settings(self):
        x = torch.randn(6, 1, 1, 12)
        for k, count in [(1, 6), (2, 3), (4, 2), (7, 1)]:
            model = WindowedStage1(**SMALL, num_queries=96, window_seconds=k)
            z, _ = model.encode_event(x)
            self.assertEqual(tuple(model.prefix(z).shape), (96 * count, 12))
        for kw in [
            dict(window_seconds=0),
            dict(window_seconds=2.5),
            dict(window_batch=0),
            dict(visual_weight=-0.1),
            dict(visual_weight=float("nan")),
        ]:
            with self.assertRaises(ValueError):
                WindowedStage1(**SMALL, **kw)
        with self.assertRaises(ValueError):
            model.encode_event(x[:0])
        with self.assertRaises(ValueError):
            list(model.stream([]))

    def test_batched_windows_match_reference_forward_and_backward(self):
        # A partial tail contributes 1/5 of the visual objective. No padded targets.
        model = WindowedStage1(**SMALL, window_seconds=2, window_batch=2, block=5, visual_weight=0.31)
        reference = copy.deepcopy(model)
        x = torch.randn(5, 2, 3, 12, requires_grad=True)
        lm = Frozen()
        losses = model(x, lm, "one caption")
        self.assertEqual(len(lm.calls), 1)
        self.assertEqual(lm.calls[0][1], "one caption")
        outputs, predictions = [], []
        for part in x.detach().split(2):
            z = reference.encoder(part)
            outputs.append(z)
            predictions.append(reference.visual.reconstruct(z, part.shape[:3], block=7))
        prefix = reference.caption(torch.cat(outputs))
        torch.testing.assert_close(lm.calls[0][0], prefix)
        expected = (1 - F.cosine_similarity(torch.cat(predictions), x.detach(), dim=-1)).mean()
        torch.testing.assert_close(losses["visual"], expected)
        correct = lm.caption_loss(prefix, "one caption") + 0.31 * expected
        torch.testing.assert_close(model.objective(losses), correct)
        model.objective(losses).backward()
        correct.backward()
        self.assertIsNone(x.grad)
        self.assertTrue(all(p.grad is None for p in lm.parameters()))
        for p, q in zip(model.parameters(), reference.parameters(), strict=True):
            self.assertIsNotNone(p.grad)
            torch.testing.assert_close(p.grad, q.grad, rtol=3e-4, atol=5e-6)

    def test_separate_gradients_and_generation_without_target(self):
        model = WindowedStage1(**SMALL, window_seconds=3)
        lm = Frozen()
        x = torch.randn(7, 2, 2, 12)
        losses = model(x, lm, "a")
        losses["visual"].backward()
        self.assertGreater(float(model.encoder.queries.grad.norm()), 0.0)
        self.assertGreater(float(model.visual.out.weight.grad.norm()), 0.0)
        self.assertIsNone(model.caption.weight.grad)
        model.zero_grad(set_to_none=True)
        model.visual_weight = 0.0
        with patch.object(model.visual, "forward", side_effect=AssertionError):
            losses = model(x, lm, "b")
        model.objective(losses).backward()
        self.assertGreater(float(model.encoder.queries.grad.norm()), 0.0)
        self.assertGreater(float(model.caption.weight.grad.norm()), 0.0)
        self.assertIsNone(model.visual.out.weight.grad)
        z = model.encode_event(x)[0]
        with patch.object(
            windowed, "generate_captions", return_value=[{"generated_caption": "ok"}]
        ) as decode:
            self.assertEqual(model.generate(z, lm, 9)["generated_caption"], "ok")
            decode.assert_called_once()
            frozen, actual, budget = decode.call_args.args
            self.assertIs(frozen, lm)
            self.assertEqual(budget, 9)
            torch.testing.assert_close(actual, lm.calls[0][0][None])

    def test_ragged_event_weights_and_optimizer_step(self):
        model = WindowedStage1(**SMALL, window_seconds=2)
        ref = copy.deepcopy(model)
        lm = Frozen()
        rows = [dict(event=i, start_s=0, end_s=t, caption="text" * t) for i, t in enumerate([1, 4, 7])]
        grids = [torch.randn(n, 2, 2, 12) for n in (1, 4, 7)]
        opt = torch.optim.SGD(model.parameters(), lr=0.01)
        metrics = driver.train_step(model, opt, lm, rows, lambda r: grids[r["event"]])
        self.assertEqual([len(x) for x, t in lm.calls], [32, 64, 128])
        values = [ref.objective(ref(x, lm, r["caption"])) for x, r in zip(grids, rows)]
        objective = torch.stack(values).mean()
        objective.backward()
        self.assertAlmostEqual(metrics["loss"], float(objective.detach()), places=5)
        with torch.no_grad():
            for p, q in zip(model.parameters(), ref.parameters(), strict=True):
                torch.testing.assert_close(p, q - 0.01 * q.grad, atol=2e-6, rtol=2e-5)

    def test_cached_driver_resume_and_evaluation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bundle, cache, out = root / "bundle", root / "features", root / "run"
            bundle.mkdir()
            cache.mkdir()
            (root / "init").touch()
            sources, records, hashes = {}, {}, {}
            for split, name, times in [
                ("train", "events.json", [1, 2, 4]),
                ("test", "test-events.json", [3, 5]),
            ]:
                (cache / split).mkdir()
                rows = []
                for i, t in enumerate(times):
                    uid = f"{split}{i}"
                    key = uid + "/0"
                    path = split + "/" + uid + "_0.bf16"
                    x = torch.randn(t, 2, 2, 12).bfloat16()
                    x.view(torch.int16).numpy().tofile(cache / path)
                    rows.append(
                        dict(
                            event=key,
                            parent_key=uid,
                            file=uid + ".mp4",
                            start_s=1,
                            end_s=t + 1,
                            caption="ref",
                        )
                    )
                    sources[uid] = dict(file=uid + ".mp4", grid=[2, 2], split=split, sha256=uid)
                    records[key] = dict(
                        path=path,
                        start=1,
                        end=t + 1,
                        shape=list(x.shape),
                        split=split,
                        source_sha256=uid,
                        size=x.numel() * 2,
                    )
                    hashes[key] = file_hash(cache / path)
                store(bundle / name, rows)
            store(bundle / "sources.json", sources)
            inputs = {name: file_hash(bundle / name) for name in driver.INPUTS}
            vision = {**driver.VISION, "width": 12}
            store(
                cache / "index.json",
                dict(version=1, vision=vision, dtype="bf16-le", events=records, inputs=inputs),
            )
            store(cache / "checksums.json", hashes)
            opts = [
                "--bundle",
                str(bundle),
                "--features",
                str(cache),
                "--device",
                "cpu",
                "--qwen",
                "dummy",
            ]
            train = [
                "train",
                "--run",
                str(out),
                "--ebs",
                "2",
                "--epochs",
                "2",
                "-k",
                "3",
                "--window-batch",
                "2",
                "--save-every",
                "1",
                "--no-temporal-pe",
                *opts,
            ]
            real_step = driver.train_step

            def stop_after_one(*args, **kwargs):
                if (out / "progress-000001.pt").exists():
                    raise InterruptedError
                return real_step(*args, **kwargs)

            def tiny(**kw):
                return WindowedStage1(**kw, **SMALL)

            def decode(frozen, prefix, max_new_tokens):
                return [
                    dict(generated_caption=str(prefix.size(1)), generated_tokens=1, finish_reason="eos")
                ]

            with (
                patch.object(driver, "VISION", vision),
                patch.object(windowed, "WindowedStage1", side_effect=tiny),
                patch("compressor.Compressor.init_internvideo2"),
                patch("backbone.FrozenQwen", return_value=Frozen()),
                patch.object(driver, "generate_captions", side_effect=decode),
            ):
                with patch.object(driver, "train_step", side_effect=stop_after_one), self.assertRaises(
                    InterruptedError
                ):
                    driver.main(driver.arguments(train + ["--init", str(root / "init")]))
                resume = train + ["--checkpoint", str(out / "progress-000001.pt")]
                with self.assertRaisesRegex(ValueError, "settings"):
                    driver.main(driver.arguments(resume + ["-k", "4"]))
                driver.main(driver.arguments(resume))
                steps = [json.loads(x) for x in (out / "metrics.jsonl").read_text().splitlines()]
                self.assertEqual([x["step"] for x in steps], [1, 2, 3])
                self.assertEqual([x["events"] for x in steps], [2, 2, 2])
                self.assertTrue((out / "epoch-01.json").exists() and (out / "epoch-02.json").exists())
                path = out / read(out / "latest.json")["checkpoint"]
                ckpt = torch.load(path, weights_only=True)
                with self.assertRaisesRegex(ValueError, "Windowed"):
                    encoder_checkpoint_options(ckpt)
                net = windowed.load_windowed(path)
                self.assertEqual(net.window_seconds, 3)
                self.assertFalse(net.encoder.temporal_pe)
                driver.main(
                    driver.arguments(
                        ["eval", *opts, "--run", str(root / "eval"), "--checkpoint", str(path)]
                    )
                )
                rows = [json.loads(x) for x in (root / "eval/test.jsonl").read_text().splitlines()]
                self.assertEqual([r["generated_caption"] for r in rows], ["32", "64"])
                self.assertEqual([r["windows"] for r in rows], [1, 2])
                self.assertEqual([r["prefix_tokens"] for r in rows], [32, 64])
                self.assertEqual(read(cache / "checksums.json"), hashes)


if __name__ == "__main__":
    unittest.main()

"""CPU checks independent of model downloads or training media."""

import csv
import gzip
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch import nn
import torch.nn.functional as F

from backbone import FrozenQwen, FrozenLinearCPU
from compressor import Stage1, Compressor, position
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

    def test_checkpointed_qwen_prefix_gradient(self):
        from backbone import CheckpointedDecoderLayer, Qwen3_5TextModel
        from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
        cfg = Qwen3_5TextConfig(
            hidden_size=32, vocab_size=64, intermediate_size=64,
            num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
            head_dim=16, linear_key_head_dim=8, linear_value_head_dim=8,
            linear_num_key_heads=2, linear_num_value_heads=2,
            layer_types=["linear_attention", "full_attention"],
            rope_parameters=dict(rope_type="default", rope_theta=10000., mrope_section=[2, 1, 1]))
        model = Qwen3_5TextModel(cfg).eval().requires_grad_(False)
        x = torch.randn(2, 35, 32, requires_grad=True)
        y = x.detach().clone().requires_grad_(True)
        z = model(inputs_embeds=x, use_cache=False).last_hidden_state
        z[:, -1].sum().backward()
        calls = []
        model.layers[0].register_forward_hook(lambda *args: calls.append(torch.is_grad_enabled()))
        model.layers = nn.ModuleList(CheckpointedDecoderLayer(layer) for layer in model.layers)
        other = model(inputs_embeds=y, use_cache=False).last_hidden_state
        other[:, -1].sum().backward()
        self.assertEqual(calls, [False, True])
        torch.testing.assert_close(other, z)
        torch.testing.assert_close(x.grad, y.grad)
        self.assertTrue(y.grad[:, :32].norm() > 0)
        self.assertTrue(all(p.grad is None for p in model.parameters()))

    def test_cache_only_resume_requires_all_events(self):
        from run_observe import check_cached_training
        with tempfile.TemporaryDirectory() as root:
            d = Path(root)
            (d/"plan.json").touch()
            (d/"latest.pt").touch()
            (d/"train_features").mkdir()
            events = [SimpleNamespace(uid="E1", index=i) for i in range(2)]
            (d/"train_features/E1_0.pt").touch()
            with self.assertRaises(FileNotFoundError):
                check_cached_training(d, events, False)
            (d/"train_features/E1_1.pt").touch()
            check_cached_training(d, events, False)
            with self.assertRaises(ValueError):
                check_cached_training(d, events, True)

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

    def test_pair_sampling_stays_inside_observe(self):
        from fractions import Fraction
        from unittest.mock import patch, MagicMock
        from observe import frames, Observe
        event = Observe("E00.1", 0, Path("clip.mp4"), 1, 3, "caption")
        with patch("av.open") as opened:
            video = opened.return_value.__enter__.return_value
            video.streams.video = [SimpleNamespace(start_time=0, time_base=Fraction(1, 4))]
            rgb = [MagicMock(pts=t) for t in range(14)]
            for f in rgb:
                f.to_ndarray.return_value = f.pts
            video.decode.return_value = rgb
            self.assertEqual(list(frames(event, fps=2)), [4, 6, 8, 10])
            self.assertEqual(list(frames(event, fps=1)), [4, 8])
            video.decode.return_value = rgb[:9] + rgb[12:]
            self.assertEqual(list(frames(event, fps=2)), [4, 6, 8, 8])

    def test_real_video_preprocessor_pairs(self):
        from unittest.mock import patch
        import numpy as np
        from transformers.models.qwen3_vl.video_processing_qwen3_vl import Qwen3VLVideoProcessor
        q = FrozenQwen.__new__(FrozenQwen)
        nn.Module.__init__(q)
        q.paired, q.device = True, "cpu"
        q.processor = Qwen3VLVideoProcessor(size={"shortest_edge": 4096, "longest_edge": 25165824})

        class Vision(nn.Module):
            dtype = torch.float32

            def forward(self, pixels, grid_thw):
                # Decode the temporal slots of the first patch in each spatial group.
                pairs = pixels.view(len(grid_thw), -1, 3, 2, 16, 16)[:, 0, 0, :, 0, 0]
                out = pairs.repeat_interleave(4, dim=0).repeat(1, 1280)
                return SimpleNamespace(pooler_output=out)

        q.vision = Vision()
        event = SimpleNamespace(start=2, end=5)
        images = [np.full((64,64,3), i*30, dtype=np.uint8) for i in range(6)]
        for n in (5, 6):
            with patch("backbone.frames", return_value=images[:n]) as source:
                out = q.encode(event, 2)
                source.assert_called_once_with(event, fps=2)
                self.assertEqual(out.shape, (3, 2, 2, 2560))
                slots = ((out[:,0,0,:2]+1)*127.5).round().int().tolist()
                self.assertEqual(slots, [[0,30], [60,90], [120,150 if n==6 else 120]])
                torch.testing.assert_close(out, q.encode(event, 1))

    def test_pair_resize(self):
        from backbone import resized_wh
        from train import CONFIG
        target = CONFIG["vision"]["target_wh"]
        for src, dst in [((960,540),(352,192)), ((540,960),(192,352)),
                         ((540,540),(256,256)), ((352,192),(352,192))]:
            self.assertEqual(resized_wh(*src, target), dst)

    def test_update_schedule(self):
        from train import TRAIN, lr_at, make_optimizer, warmup_updates
        from run_observe import epoch_batches
        events = [SimpleNamespace(start=0, end=i%11+1, index=i) for i in range(769)]
        batches = list(epoch_batches(events, 2, 8, 5))
        self.assertEqual(len(batches), 245)
        for epoch in range(5):
            part = batches[epoch*49:(epoch+1)*49]
            self.assertTrue(all(ep == epoch for ep,_ in part))
            self.assertEqual([len(row[1]) for row in part], [16]*48+[1])
            self.assertEqual(sorted(e.index for _,batch in part for e in batch), list(range(769)))
        self.assertNotEqual(batches[0][1], batches[49][1])
        self.assertEqual(batches[74:], list(epoch_batches(events, 2, 8, 5))[74:])
        self.assertEqual(warmup_updates(245),25)
        self.assertEqual(warmup_updates(35),4)
        rates = [lr_at(i,35,2e-5) for i in range(1,36)]
        for actual, expected in zip(rates[:4], [5.0075e-6,1.0005e-5,1.50025e-5,2e-5]):
            self.assertAlmostEqual(actual, expected, places=14)
        self.assertTrue(all(x > y > 0 for x,y in zip(rates[3:],rates[4:])))
        self.assertEqual([lr_at(i,35,2e-5,decay=False) for i in range(1,5)], rates[:4])
        self.assertEqual(lr_at(35,35,2e-5,decay=False), 2e-5)
        self.assertAlmostEqual(lr_at(1,1,2e-5), 2e-5)
        model = nn.Sequential(nn.Linear(4,4), nn.LayerNorm(4))
        opt = make_optimizer(model, TRAIN["lr"])
        self.assertEqual([g["weight_decay"] for g in opt.param_groups], [.05, 0.])
        self.assertEqual(opt.param_groups[0]["params"], [model[0].weight])
        self.assertEqual(len(opt.param_groups[1]["params"]), 3)

    def test_no_temporal_pe(self):
        enc = Compressor(**SMALL, temporal_pe=False).eval()
        f = torch.randn(4, 2, 2, 12)
        with patch("compressor.position", side_effect=AssertionError("PE must be bypassed")):
            torch.testing.assert_close(enc.prepare_visual(f), enc.adapter(f.flatten(0, 2)))
            torch.testing.assert_close(enc(f), enc.batch([f.flip(0), f[:2]])[0], atol=1e-5, rtol=1e-5)
            enc(f).square().sum().backward()
        self.assertIsNotNone(enc.adapter.weight.grad)
        self.assertIsNotNone(enc.queries.grad)

    def test_fixed_pair_positions(self):
        enc = Compressor(**SMALL)
        self.assertNotIn("time.weight", enc.state_dict())
        x = torch.randn(4,2,2,12)
        self.assertFalse(torch.allclose(enc(x), enc(x.flip(0))))
        self.assertIn("time.weight", Compressor(project_time=True, **SMALL).state_dict())

    def test_visual_layernorm_precedes_positions(self):
        enc = Compressor(**SMALL, visual_layernorm=True)
        frames = torch.randn(4, 2, 2, SMALL["visual"]).mul(0.1)
        times = position(torch.arange(4), SMALL["context"]).repeat_interleave(4, dim=0)
        normalized = enc.prepare_visual(frames) - times
        torch.testing.assert_close(normalized.mean(-1), torch.zeros(16), atol=1e-6, rtol=0)
        torch.testing.assert_close(normalized.var(-1, unbiased=False), torch.ones(16))
        (normalized * torch.randn_like(normalized)).sum().backward()
        self.assertGreater(enc.adapter.weight.grad.norm().item(), 0)
        self.assertGreater(enc.vision_layernorm.weight.grad.norm().item(), 0)

    def test_checkpoint_visual_path(self):
        from compressor import load_encoder
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "checkpoint.pt"
            samples = torch.randn(3, 2, 2, SMALL["visual"])
            for norm in (False, True):
                for pe in (False, True):
                    plan = {"memory": {} if pe else {"positions": "none"}}
                    if norm:
                        plan["visual_layernorm"] = True
                    net = Stage1("A", **SMALL, temporal_pe=pe, visual_layernorm=norm).eval()
                    torch.save(dict(model=net.state_dict(), plan=plan), path)
                    with patch("compressor.Compressor", side_effect=lambda **kw: Compressor(**SMALL, **kw)):
                        enc = load_encoder(path)
                    self.assertEqual(enc.temporal_pe, pe)
                    self.assertEqual(isinstance(enc.vision_layernorm, nn.LayerNorm), norm)
                    torch.testing.assert_close(enc(samples), net.encoder(samples), atol=0, rtol=0)

    def test_eval_driver_restores_no_temporal_pe(self):
        import train

        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "checkpoint.pt"
            for norm, sha_key in (
                (False, "internvideo2_sha256"),
                (True, "internvideo2_sha256"),
                (True, "initialization_sha256"),
            ):
                net = Stage1("A", **SMALL, temporal_pe=False, visual_layernorm=norm).eval()
                state = dict(model=net.state_dict(), step=100, plan=dict(
                    vision=train.CONFIG["vision"], memory={"positions": "none"},
                    **{sha_key: "test"},
                ))
                torch.save(state, path)
                frames = torch.randn(4, 2, 2, SMALL["visual"])
                def check_evaluation(model, *args):
                    self.assertFalse(model.encoder.temporal_pe)
                    torch.testing.assert_close(model.encoder(frames), net.encoder(frames), atol=0, rtol=0)
                    return {"caption": 0.0}

                args = SimpleNamespace(mode="eval", device="cpu", arm="A", block=4096,
                                       qwen=Path(root), vision_file=None, checkpoint=path, frame_batch=2)
                with patch.object(train, "manifest", return_value=[]), patch.object(
                    train, "Stage1", side_effect=lambda *a, **kw: Stage1(*a, **SMALL, **kw)
                ), patch("backbone.FrozenQwen", return_value=TinyFrozen()), patch.object(
                    train, "group", side_effect=check_evaluation
                ):
                    train.main(args)

    def test_new_run_cache_guard(self):
        from run_observe import check_cached_training
        with tempfile.TemporaryDirectory() as root:
            d = Path(root)
            (d/"train_features").mkdir()
            plan = {"vision":{"width":12,"fps":2}, "cached_vision_sha256":"same"}
            (d/"plan.json").write_text(json.dumps(plan))
            es = [SimpleNamespace(uid="E1",index=0,start=0,end=2)]
            file = d/"train_features/E1_0.pt"
            torch.save(torch.ones(2,1,1,12),file)
            check_cached_training(d,es,False,source_plan=plan)
            with self.assertRaises(ValueError):
                check_cached_training(d,es,False,source_plan={**plan,"cached_vision_sha256":"other"})
            torch.save(torch.full((2,1,1,12),float("nan")),file)
            with self.assertRaises(ValueError):
                check_cached_training(d,es,False,source_plan=plan)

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

    def test_real_batch_equivalence(self):
        net = Compressor(**SMALL, block=7)
        xs = [torch.randn(i, 2, 2, 12) for i in [3, 1, 6, 2]]
        expected = torch.stack([net(x) for x in xs])
        actual = net.batch(xs)
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
        weights = torch.randn_like(actual)
        def grads(x):
            return torch.autograd.grad((x*weights).sum(), tuple(net.parameters()))
        for a,b in zip(grads(actual), grads(expected)):
            torch.testing.assert_close(a,b,atol=2e-4,rtol=3e-4)
            self.assertTrue(torch.isfinite(a).all())

    def test_batched_caption_alignment(self):
        class Text(Causal):
            def forward(self, inputs_embeds, use_cache):
                return SimpleNamespace(last_hidden_state=inputs_embeds.cumsum(1))
        q = FrozenQwen.__new__(FrozenQwen)
        nn.Module.__init__(q)
        q.text, q.head = Text(), nn.Linear(6,10,bias=False)
        q.requires_grad_(False)
        q.before, q.after = torch.tensor([1]), torch.tensor([2,3])
        q.ids = lambda ids: torch.tensor(ids)
        q.eos, q.dtype, q.cpu_fallback = 6, torch.float32, False
        x = torch.randn(4,32,6,requires_grad=True)
        texts = [[1,2], [4], [1,3,7,9], [2,3,1]]
        separate = torch.stack([q.caption_loss(z,t) for z,t in zip(x,texts)])
        batch = q.batch_caption_loss(x,texts)
        torch.testing.assert_close(batch, separate)
        torch.testing.assert_close(torch.autograd.grad(batch.mean(),x)[0],
                                   torch.autograd.grad(separate.mean(),x)[0])
        ragged = [row[:n] for row, n in zip(x, [2, 32, 7, 16])]
        separate = torch.stack([q.caption_loss(z, t) for z, t in zip(ragged, texts)])
        batch = q.batch_caption_loss(ragged, texts)
        torch.testing.assert_close(batch, separate)
        torch.testing.assert_close(torch.autograd.grad(batch.mean(), x)[0],
                                   torch.autograd.grad(separate.mean(), x)[0])

    @unittest.skipUnless(torch.backends.mps.is_available(), "MPS required")
    def test_caption_cross_device_batch(self):
        q = FrozenQwen.__new__(FrozenQwen)
        nn.Module.__init__(q)
        q.text, q.head = Causal(), nn.Linear(6, 10, bias=False)
        q.bfloat16().requires_grad_(False)
        q.before, q.after = torch.tensor([1]), torch.tensor([2, 3])
        q.ids = lambda ids: torch.tensor(ids)
        q.eos, q.dtype, q.cpu_fallback = 6, torch.bfloat16, True
        x = torch.randn(4, 32, 6, requires_grad=True)
        y = x.detach().to("mps").requires_grad_(True)
        texts = [[1, 2], [4], [1, 3, 7, 9], [2, 3, 1]]
        expected = q.batch_caption_loss(x, texts)
        actual = q.batch_caption_loss(y, texts)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(torch.autograd.grad(actual.mean(), y)[0].cpu(),
                                   torch.autograd.grad(expected.mean(), x)[0])

    def test_generation_is_free_running(self):
        from generation import generate_captions
        # Two rows terminate at different positions. A third reaches the cap.
        calls = []
        token_steps = [[2, 1, 3], [3, 2, 3], [1, 3, 3]]
        class Decoder(nn.Module):
            def __init__(self):
                super().__init__()
                self.embed_tokens = nn.Embedding.from_pretrained(torch.eye(4))

            def forward(self, inputs_embeds, past_key_values, use_cache):
                assert use_cache and not torch.is_grad_enabled()
                i = len(calls)
                calls.append((inputs_embeds, past_key_values))
                hidden = self.embed_tokens(torch.tensor(token_steps[i]))[:, None]
                return SimpleNamespace(last_hidden_state=hidden, past_key_values=i+1)

        decoder = Decoder()
        f = SimpleNamespace(text=decoder, before=torch.tensor([1]), after=torch.tensor([2,3]),
                            dtype=torch.float32, head=decoder.embed_tokens, cpu_fallback=True,
                            eos=2, tokenizer=SimpleNamespace(decode=lambda seq, **kw: str(seq)))
        prefixes = torch.randn(3, 32, 4)
        out = generate_captions(f, prefixes, max_new_tokens=3)
        self.assertEqual([x["generated_caption"] for x in out], ["[]", "[1]", "[3, 3, 3]"])
        self.assertEqual([x["finish_reason"] for x in out], ["eos", "eos", "length"])
        self.assertEqual([c for _, c in calls], [None, 1, 2])
        self.assertEqual([x.shape[1] for x, _ in calls], [35, 1, 1])
        torch.testing.assert_close(calls[0][0][:,1:33], prefixes)
        self.assertEqual(calls[1][0].argmax(-1).flatten().tolist(), token_steps[0])

    @unittest.skipUnless(torch.backends.mps.is_available(), "MPS required")
    @torch.no_grad()
    def test_mps_generation_cache(self):
        from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel
        from generation import mps_decoder, generate_captions
        cfg = Qwen3_5TextConfig(
            vocab_size=128, hidden_size=128, intermediate_size=256,
            num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
            layer_types=["linear_attention", "full_attention"],
            linear_num_key_heads=1, linear_num_value_heads=2,
            rope_parameters=dict(rope_type="default", rope_theta=10000000.,
                                 partial_rotary_factor=0.25, mrope_section=[11,11,10]))
        text = Qwen3_5TextModel(cfg).eval().bfloat16()
        f = SimpleNamespace(text=text, head=text.embed_tokens,
                            before=torch.tensor([1]), after=torch.tensor([2,3]),
                            dtype=torch.bfloat16, eos=-1,
                            tokenizer=SimpleNamespace(decode=lambda seq, **kw: str(seq)))
        decoder = mps_decoder(f)
        from generation import choose_decoder, decode_batches
        self.assertIs(choose_decoder(decoder, "mps"), decoder)
        with patch("generation.generate_captions", return_value=[dict(generated_caption="ok")]):
            rows = list(decode_batches(decoder, ["one"], lambda k: torch.randn(32,128), 1,
                                       "mps", lambda **kwargs: None))
        self.assertEqual(rows[0][0][1]["generation_device"], "mps")
        self.assertEqual(f.head.weight.device.type, "cpu")
        self.assertEqual(decoder.text.embed_tokens.weight.device.type, "mps")
        self.assertIs(decoder.head, decoder.text.embed_tokens)
        result = generate_captions(decoder, torch.randn(8,32,128), max_new_tokens=3)
        self.assertEqual([r["generated_tokens"] for r in result], [3]*8)

    def test_generation_backfill_and_resume(self):
        from run_observe import evaluate_split, generate_test
        events = [SimpleNamespace(uid="c", index=i, start=0, end=3-i,
                                  caption=str(i), video=Path("c.mp4")) for i in range(3)]
        f = SimpleNamespace(before=[1], after=[2], ids=lambda x: [1], dtype=torch.bfloat16,
                            encode=lambda e, _: e.index,
                            batch_caption_loss=lambda p, gt: p+0.25)
        def decode(frozen, prefixes, progress):
            return [dict(generated_caption=f"pred-{int(i)}", generated_tokens=1, finish_reason="eos")
                    for i in prefixes]
        with tempfile.TemporaryDirectory() as tmp, patch("torch.mps.empty_cache"), \
                patch("run_observe.caption_prefixes", side_effect=lambda net, xs: torch.tensor(xs)) as encode, \
                patch("generation.generate_captions", side_effect=decode) as generate:
            path = Path(tmp)/"test.jsonl"
            path.write_text(json.dumps(dict(event="c/0", start=0, end=3, targets=2, caption_ce=9.0))+"\n")
            def evaluate():
                directory = path.parent/"test_prefixes"
                scores = evaluate_split(None, f, events, path.with_name("test_ntp.jsonl"),
                                        8, lambda **kw: None, prefix_dir=directory)
                return generate_test(f, scores, directory, path, 8, "cpu", lambda **kw: None)
            rows = evaluate()
            self.assertEqual([r["gt_caption"] for r in rows], ["0", "1", "2"])
            self.assertEqual([r["generated_caption"] for r in rows], ["pred-0", "pred-1", "pred-2"])
            self.assertEqual([r["ntp_loss"] for r in rows], [0.25, 1.25, 2.25])
            self.assertTrue(all(r["ntp_device"] == "cpu" for r in rows))
            self.assertEqual([r["caption_ce"] for r in rows], [r["ntp_loss"] for r in rows])
            generate.reset_mock()
            encode.reset_mock()
            self.assertEqual(evaluate(), rows)
            generate.assert_not_called()
            encode.assert_not_called()
            path.write_text(json.dumps(rows[1])+"\n")
            self.assertEqual(evaluate(), rows)
            encode.assert_not_called()
            self.assertEqual(generate.call_args.args[1].tolist(), [0., 2.])

    def test_generation_oom_and_cpu_recovery(self):
        from generation import decode_batches
        cpu, gpu = object(), object()
        calls = []
        def decode(model, prefixes, progress):
            calls.append((model, len(prefixes)))
            if model is gpu:
                raise RuntimeError("MPS backend out of memory")
            return [dict(generated_caption=str(int(i))) for i in prefixes]
        with patch("generation.choose_decoder", return_value=gpu), \
                patch("torch.mps.driver_allocated_memory", return_value=0), \
                patch("generation.release_mps"), patch("generation.generate_captions", side_effect=decode):
            batches = decode_batches(cpu, list(range(8)), torch.tensor, 8, "auto", lambda **k: None)
            rows = [r for batch in batches for r in batch]
        self.assertEqual([n for model,n in calls if model is gpu], [8,4,2,1])
        self.assertEqual([k for k,_ in rows], list(range(8)))
        self.assertTrue(all(r["generation_device"] == "cpu" for _,r in rows))

    def test_eval_batch_limits(self):
        from run_observe import key, eval_batches
        es = [SimpleNamespace(uid="c", index=i, start=0, end=d)
              for i, d in enumerate([200] + [10]*8 + [20]*4 + [40]*2)]
        tokens = {key(e): 100 for e in es}
        batches = list(eval_batches(es, 8, tokens))
        self.assertEqual(list(map(len, batches)), [8, 4, 2, 1])
        self.assertEqual(sum(batches, []), es[1:] + es[:1])
        tokens = {key(e): 300 for e in es}
        self.assertTrue(all(len(b) <= 2 for b in eval_batches(es, 8, tokens)))

    def test_eval_resume_and_retry(self):
        from run_observe import evaluate_split, key
        es = [SimpleNamespace(uid="c", index=i, start=0, end=12-i, caption=str(i))
              for i in range(10)]
        seen = []
        frozen = SimpleNamespace(before=[1], after=[2], ids=lambda x: [1]*int(x),
                                 encode=lambda e, _: e.index)
        def fake_loss(net, frozen, features, captions):
            self.assertFalse(torch.is_grad_enabled())
            self.assertEqual(list(map(str, features)), captions)
            seen.append(features)
            if len(features) > 4:
                raise RuntimeError("MPS backend out of memory")
            return torch.tensor(features, dtype=torch.float32)
        with tempfile.TemporaryDirectory() as tmp, patch("torch.mps.empty_cache"), \
                patch("run_observe.losses", side_effect=fake_loss):
            path = Path(tmp)/"test.jsonl"
            def evaluate(cap, progress=lambda **kw: None):
                return evaluate_split(None, frozen, es, path, cap, progress)
            baseline = evaluate(1)
            old = path.read_text().splitlines()[0]
            path.write_text(old+'\n{"event":')
            seen.clear()
            def interrupt(**info):
                if info["completed"] == 5:
                    raise InterruptedError()
            with self.assertRaises(InterruptedError):
                evaluate(8, interrupt)
            self.assertEqual(list(map(len, seen)), [8, 4])
            self.assertEqual(evaluate(2), baseline)
            self.assertCountEqual(sum(seen[1:], []), list(range(1,10)))
            self.assertEqual([json.loads(r) for r in path.read_text().splitlines()], baseline)
            self.assertEqual([r["targets"] for r in baseline], list(range(1,11)))
            seen.clear()
            self.assertEqual(evaluate(8), baseline)
            self.assertFalse(seen)
            path.write_text(old+'\n'+old+'\n')
            with self.assertRaises(ValueError):
                evaluate(8)

    def test_video_subset_skips_validation(self):
        from run_observe import dataset
        with tempfile.TemporaryDirectory() as root:
            data = Path(root)
            for name in ("A","B","C"):
                (data / name).mkdir()
                (data / name / "clip.mp4").touch()
            def clips(labels, splits, media, split):
                for uid in {"train":["A","C"],"test":["B"]}[split]:
                    for i in range(2):
                        yield SimpleNamespace(uid=uid, index=i, video=data / uid / "clip.mp4")
            with patch("run_observe.examples", side_effect=clips):
                chosen = dataset(data, {"train":["C"], "test":["B"]})
                self.assertEqual(list(chosen), ["train","test"])
                self.assertEqual([x.uid for x in chosen["train"]], ["C","C"])
                for bad in (["C","C"], ["B"], []):
                    with self.assertRaises(ValueError):
                        dataset(data, {"train":bad, "test":["B"]})

    def test_microbatch_whole_events(self):
        from run_observe import key, microbatches
        events = [SimpleNamespace(uid="clip", index=i, start=0, end=d)
                  for i, d in enumerate([8, 11, 12, 248])]
        tokens = {key(e): 100 for e in events}
        groups = list(microbatches(events, 4, tokens))
        self.assertEqual(list(map(len, groups)), [3, 1])
        self.assertEqual(sum(groups, []), events)
        tokens[key(events[2])] = 450
        groups = list(microbatches(events, 4, tokens))
        self.assertEqual(list(map(len, groups)), [2, 1, 1])
        self.assertEqual(sum(groups, []), events)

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

    def test_source_resolution_and_expanded_queries(self):
        import numpy as np
        from backbone import pad_frame_to_grid
        from compressor import encoder_checkpoint_options
        from safetensors.torch import save_file

        for h, w in [(540, 960), (960, 540), (540, 720), (536, 960), (540, 924)]:
            frame = np.ones((h, w, 3), np.uint8)
            padded = pad_frame_to_grid(frame)
            self.assertEqual(padded.shape, ((h+31)//32*32, (w+31)//32*32, 3))
            y, x = (-h % 32)//2, (-w % 32)//2
            np.testing.assert_array_equal(padded[y:y+h, x:x+w], frame)
            self.assertEqual(int(padded.sum()), frame.size)
        enc = Compressor(**SMALL)
        weights = {v.replace("Qformer.", "qformer."): enc.state_dict()[k].bfloat16()
                   for k, v in enc.lavis_mapping().items()}
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "iv2.safetensors"
            save_file(weights, path)
            banks = []
            heads = []
            for n in (32, 64, 128):
                torch.manual_seed(42)
                net = Stage1("A", num_queries=n, **SMALL)
                net.encoder.init_internvideo2(path)
                banks.append(net.encoder.queries.detach().clone())
                heads.append(net.caption.weight.detach())
                self.assertEqual(len(torch.unique(banks[-1], dim=0)), n)
                out = net.encoder.batch([torch.randn(i, 2, 2, 12) for i in (2, 5)])
                self.assertEqual(out.shape, (2, n, 16))
                net.caption(out).square().sum().backward()
                self.assertTrue((net.encoder.queries.grad.norm(dim=-1) > 0).all())
                ckpt = dict(model=net.state_dict(), plan={"memory":{"num_queries": n}})
                options = encoder_checkpoint_options(ckpt)
                self.assertEqual(options["num_queries"], n)
                Stage1("A", **options, **SMALL).load_state_dict(ckpt["model"], strict=True)
                ckpt["plan"]["memory"]["num_queries"] = n+1
                with self.assertRaises(ValueError):
                    encoder_checkpoint_options(ckpt)
            self.assertTrue(torch.equal(banks[0], weights["query_tokens"].float()))
            self.assertTrue(torch.equal(banks[0], banks[1][:32]))
            self.assertTrue(torch.equal(banks[1], banks[2][:64]))
            self.assertTrue(all(torch.equal(t, heads[0]) for t in heads))

    def test_internvideo2_query_only(self):
        from safetensors.torch import save_file

        enc = Compressor(**SMALL)
        mapping = enc.lavis_mapping()
        state = {
            v.replace("Qformer.", "qformer."): enc.state_dict()[k] for k, v in mapping.items()
        }
        state["query_tokens"] = state["query_tokens"].unsqueeze(0)
        state["extra_query_tokens"] = torch.randn(1, 64, SMALL["width"])
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "iv2.safetensors"
            save_file(state, path)
            new = Compressor(**SMALL)
            adapter = new.adapter.weight.detach().clone()
            new.init_internvideo2(path)
            torch.testing.assert_close(new.adapter.weight, adapter)
            for key in mapping:
                torch.testing.assert_close(new.state_dict()[key], enc.state_dict()[key])
            state["query_tokens"] = state["extra_query_tokens"].clone()
            save_file(state, path)
            with self.assertRaisesRegex(ValueError, "Bad shape"):
                new.init_internvideo2(path)
            state.pop("query_tokens")
            save_file(state, path)
            with self.assertRaises(KeyError):
                new.init_internvideo2(path)

    def test_train_driver_resume(self):
        import train
        from contextlib import redirect_stdout
        from io import StringIO
        from unittest.mock import patch

        def build(arm, block, **kwargs):
            return Stage1(arm, block, **{**SMALL, "dropout": 0.1}, **kwargs)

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

    def test_internvideo2_train_and_validate(self):
        import train
        from contextlib import redirect_stdout
        from io import StringIO
        from unittest.mock import patch
        from safetensors.torch import save_file
        from curves import history

        def build(arm, block, **kwargs):
            return Stage1(arm, block, **SMALL, **kwargs)

        def data(args):
            return [SimpleNamespace(frames=torch.ones(2, 1, 1, 12), caption=1, video=args.mode)]

        with tempfile.TemporaryDirectory() as root:
            d = Path(root)
            enc = Compressor(**SMALL)
            source = {v.replace("Qformer.", "qformer."): enc.state_dict()[k]
                      for k, v in enc.lavis_mapping().items()}
            init = d / "iv2.safetensors"
            save_file(source, init)
            args = SimpleNamespace(mode="train", device="cpu", batch=1, arm="A", block=11,
                                   frame_batch=1, epochs=1, blip=None, internvideo2=init,
                                   qwen=d, vision_file=None, checkpoint=None, lr=1e-4,
                                   labels=init, splits=init, sample_map=None, limit=None,
                                   run=d / "trial", save_every=1, eval_every=2, eval_limit=1)
            with patch.object(train, "manifest", side_effect=data), patch.object(
                train, "Stage1", build
            ), patch("backbone.FrozenQwen", return_value=TinyFrozen()), redirect_stdout(StringIO()):
                train.main(args)
            series = history(args.run)
            self.assertEqual(len(series), 2)
            self.assertEqual(set(series[0][1]), {"train", "val"})
            self.assertEqual(set(series[1][1]), {"train", "val", "batch"})
            self.assertTrue((args.run / "epoch-001.pt").exists())

    def test_paired_eval_and_curves(self):
        from train import paired_eval
        from curves import render
        net = Stage1("A", 11, **{**SMALL, "dropout": 0.3})
        frozen = TinyFrozen()
        sample = SimpleNamespace(frames=torch.randn(1, 2, 2, 12), caption=1)
        val = SimpleNamespace(frames=sample.frames, caption=2)
        r = paired_eval(net, frozen, [sample], [val], 1, 0)
        self.assertTrue(net.training)
        self.assertTrue(all(p.grad is None for p in net.parameters()))
        self.assertEqual(r["validation"], 2 * r["train_eval"])
        self.assertEqual(r, paired_eval(net, frozen, [sample], [val], 1, 0))
        with tempfile.TemporaryDirectory() as root:
            run = Path(root)
            (run / "plan.json").write_text(json.dumps(dict(arm="A", device="cpu")))
            rows = [r, dict(update=1, loss=dict(caption=2.1)), dict(r, step=2)]
            (run / "metrics.jsonl").write_text("\n".join(map(json.dumps, rows)))
            render(run)
            with (run / "loss.csv").open() as f:
                series = list(csv.DictReader(f))
            self.assertEqual([x["step"] for x in series], ["0", "1", "2"])
            self.assertEqual(series[1]["val"], "")
            self.assertEqual(series[1]["batch"], "2.1")
            self.assertTrue((run / "loss.png").is_file())

    def test_curves_with_cached_vit(self):
        from curves import render
        with tempfile.TemporaryDirectory() as root:
            run = Path(root)
            plan = dict(arm="A", device="mps", frozen_device="mps", vision_device=None,
                        eval_every=0, events={"train": 1}, updates_per_epoch=1,
                        memory={"positions": "none"})
            (run/"plan.json").write_text(json.dumps(plan))
            row = dict(update=1, epoch=1, events=["e"], loss={"caption":2.5})
            (run/"metrics.jsonl").write_text(json.dumps(row)+"\n")
            render(run)
            self.assertTrue((run/"loss.png").is_file())
            self.assertIn("1,1,True,2.5", (run/"epochs.csv").read_text())

    def test_system_gpu_log(self):
        from unittest.mock import patch
        from mps_stats import MPSStats
        import threading
        first = threading.Event()

        def value():
            first.set()
            return 25.0

        with tempfile.TemporaryDirectory() as root, patch("mps_stats.utilization", side_effect=value):
            path = Path(root) / "gpu.csv"
            with MPSStats(path, 2) as stats:
                self.assertTrue(first.wait(timeout=3))
            self.assertEqual(stats.summary()["system_gpu_mean_pct"], 25)
            with path.open() as f:
                self.assertEqual(next(csv.DictReader(f))["update"], "2")

    def test_mps_resume_rng(self):
        if not torch.backends.mps.is_available():
            self.skipTest("MPS unavailable")
        net = Stage1("A", **SMALL).to("mps")
        opt = torch.optim.AdamW(net.parameters(), lr=1e-4)
        plan = {"device": "mps"}
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "mps.pt"
            save(path, net, opt, 1, plan)
            expected = torch.rand(12, device="mps")
            restore(path, net, opt, plan)
            torch.testing.assert_close(torch.rand(12, device="mps"), expected)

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

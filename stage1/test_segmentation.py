import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import torch
from torch import nn

from benchmark_a10 import update
from segmentation import (BoundaryTraining, CONTINUE, CUT, SegmentationHead, evaluate_boundaries,
                          match_boundaries, stream_events, timelines)


def fixture():
    # Deliberately shuffled, uneven GT segments, and more than one source video.
    frames = {key: torch.arange(start, stop).view(-1, 1, 1, 1).expand(-1, 1, 2, 8).float()
              for key, start, stop in (("x/1", 3, 5), ("y/0", 10, 11), ("x/0", 0, 3))}
    rows = [dict(event=k, start_s=int(v[0, 0, 0, 0]), end_s=int(v[-1, 0, 0, 0])+1) for k,v in frames.items()]
    return rows, frames


class SegmentTests(unittest.TestCase):
    def test_histories_at_boundary_and_across_microchunks(self):
        rows, frames = fixture()
        supervision = BoundaryTraining(rows, frames)
        self.assertEqual((supervision.positives, supervision.negatives), (1, 3))
        decisions = []
        for key in ("x/0", "x/1", "y/0"):
            for mean, prev, cur, action in supervision.chunks(key, "cpu", 1):
                decisions.append((mean.flatten()[0].item(), prev.flatten()[0].item(), cur.flatten()[0].item(), action))
        self.assertEqual(decisions, [(0, 0, 1, CONTINUE), (.5, 1, 2, CONTINUE),
                                     (1, 2, 3, CUT), (3, 3, 4, CONTINUE)])
        rows[0]["start_s"] += 1
        rows[0]["end_s"] += 1
        with self.assertRaisesRegex(ValueError, "Discontinuous"):
            timelines(rows, frames)

    def test_head_matches_full_design_with_variable_aspect_ratio(self):
        head = SegmentationHead()
        self.assertEqual(len(head.blocks), 2)
        self.assertEqual(head.blocks[0].qkv.weight.shape, (3*8*64, 2560))
        self.assertEqual(head.blocks[0].ffn.weight.shape, (2560, 2560))
        with torch.no_grad():
            for h, w in [(6, 11), (11, 6), (8, 8)]:
                x = torch.randn(1, h, w, 2560).bfloat16()
                with patch.object(head.blocks, "forward", wraps=head.blocks.forward) as forward:
                    logits = head(x, x, x)
                    self.assertEqual(logits.shape, (1, 2))
                    self.assertEqual(forward.call_args.args[0].shape, (1, 3*h*w+1, 2560))
                    self.assertTrue(logits.isfinite().all())

    def test_stream_uses_own_cuts_and_compresses_on_cut_and_eof(self):
        class Scripted(SegmentationHead):
            def forward(self, mean, prev, current):
                calls.append((mean.flatten()[0].item(), prev.flatten()[0].item(), current.flatten()[0].item()))
                action = CUT if current.flatten()[0] == 2 else CONTINUE
                return torch.tensor([[10., -10.]]) if action == CONTINUE else torch.tensor([[-10., 10.]])

        calls = []
        head = Scripted(8, 2, 4)
        rows, features = fixture()
        frames = torch.cat((features["x/0"], features["x/1"]))
        result = list(stream_events(head, lambda x: x[:,0,0,0], enumerate(frames)))
        self.assertEqual([(r.start, r.end, r.learnables.tolist()) for r in result],
                         [(0, 2, [0, 1]), (2, 5, [2, 3, 4])])
        self.assertEqual(calls, [(0,0,1), (.5,1,2), (2,2,3), (2.5,3,4)])
        net = nn.Module()
        net.segmentation, net.encoder = head, nn.Identity()
        report = evaluate_boundaries(net, rows, features)
        self.assertEqual(report["boundary_f1"], {"0": 0., "1": 1., "2": 1.})
        self.assertEqual(report["predicted_segments"]["y"], [[10,11]])
        self.assertEqual(match_boundaries([1, 2, 3], [2], 1), 1)

    def test_heldout_cached_eval_accepts_modal_mount_and_reuses_features(self):
        from a10_overfit import evaluate_test
        from types import SimpleNamespace
        frozen = SimpleNamespace(vision=MagicMock(), before=[], after=[], ids=lambda text: [1],
                                 encode=MagicMock(return_value=torch.zeros(2, 1, 1, 2560)))
        net = nn.Module()
        net.encoder = nn.Identity()
        net.segmentation = SegmentationHead()
        rows = [dict(event="v/0", file="v.mp4", start_s=0, end_s=2, caption="two seconds")]
        with tempfile.TemporaryDirectory() as tmp, patch("a10_overfit.evaluate", return_value=(
                {}, [{"event": "v/0"}])):
            for _ in range(2):
                result, _ = evaluate_test(net, frozen, Path(tmp), rows, 72, split="validation",
                                          feature_root=tmp)
                self.assertEqual(result["segmentation"]["gt_cuts"], 0)
            frozen.encode.assert_called_once()

    def test_joint_update_and_checkpoint(self):
        from train import save, restore
        class Encoder(nn.Module):
            def batch(self, events):
                return torch.stack([x.mean((0,1,2)) for x in events])

        class Frozen:
            def batch_caption_loss(self, prefixes, captions):
                return prefixes.square().mean(-1)

        rows, features = fixture()
        boundaries = BoundaryTraining(rows, features)
        net = nn.Module()
        net.encoder, net.caption = Encoder(), nn.Linear(8, 4)
        net.segmentation = SegmentationHead(8, 2, 4)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
        keys = ["x/0", "x/1"]*16
        batches = [[(k, features[k]) for k in keys[i:i+8]] for i in range(0,32,8)]
        original = [layer.weight.detach().clone() for layer in (net.caption, net.segmentation.output[-1])]
        ce, cut = update(net, opt, Frozen(), dict.fromkeys(keys, "example"), batches, boundaries=boundaries)
        self.assertTrue(ce.isfinite() and cut.isfinite())
        for layer, before in zip((net.caption, net.segmentation.output[-1]), original, strict=True):
            self.assertFalse(torch.equal(before, layer.weight))
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "joint.pt"
            save(path, net, opt, 1, {"device":"cpu"})
            expected = net.segmentation.decide.detach().clone()
            net.segmentation.decide.data.zero_()
            self.assertEqual(restore(path, net, opt, {"device":"cpu"}), 1)
            torch.testing.assert_close(net.segmentation.decide, expected)


if __name__ == "__main__":
    unittest.main()

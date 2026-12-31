import copy
import json
from pathlib import Path
import tempfile
import unittest

import torch
from safetensors.torch import save_file
from compressor import Compressor, encoder_checkpoint_options, Stage1
from full_events import packed_encoder, microbatches, event_batches

SMALL = dict(width=16, heads=4, visual=12, context=10, depth=3, dropout=0.,
             temporal_pe=False, visual_layernorm=True, num_queries=96)


class FullEvents(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        torch.set_num_threads(1)

    def test_native_banks(self):
        net = Stage1("A", **SMALL)
        enc = net.encoder
        weights = {v.replace("Qformer.", "qformer."): enc.state_dict()[k].bfloat16()
                   for k, v in enc.lavis_mapping().items()}
        weights["query_tokens"] = torch.randn(1,32,16).bfloat16()
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "iv2.safetensors"
            save_file(weights, path)
            with self.assertRaisesRegex(ValueError, "extra_query_tokens"):
                enc.init_internvideo2(path)
            weights["extra_query_tokens"] = torch.randn(1,64,16).bfloat16()
            save_file(weights, path)
            enc.init_internvideo2(path)
            torch.testing.assert_close(enc.queries[:32],weights["query_tokens"][0].float())
            torch.testing.assert_close(enc.queries[32:],weights["extra_query_tokens"][0].float())
        opt = encoder_checkpoint_options(dict(model=net.state_dict(),plan={"memory":{"positions":"none"}}))
        self.assertEqual(opt["num_queries"],96)
        self.assertFalse(opt["temporal_pe"])

    def test_packed_matches_dense_and_long(self):
        for sizes, cap in [([1,4,2], 128), ([5], 3)]:
            enc = Compressor(**SMALL)
            ref = copy.deepcopy(enc)
            items = [torch.randn(n,2,2,12) for n in sizes]
            got = packed_encoder(enc, items, cap=cap, block=7)
            expected = ref.batch(items)
            torch.testing.assert_close(got, expected, rtol=2e-5, atol=3e-6)
            grad = torch.randn_like(got) / got.numel()
            expected.backward(grad)
            got.backward(grad)
            for p, r in zip(enc.parameters(), ref.parameters(), strict=True):
                torch.testing.assert_close(p.grad, r.grad, atol=2e-6, rtol=2e-4)
            self.assertTrue((enc.queries.grad.norm(dim=-1)>0).all())

    def test_all_exposures(self):
        keys = list(range(4286))
        batches = event_batches(keys, 20, 42)
        self.assertEqual((len(batches), len(batches[-1])), (2679,24))
        flat = [k for b in batches for k in b]
        for i in range(20):
            self.assertEqual(sorted(flat[4286*i:4286*(i+1)]),keys)
        sizes = [414120,10,19,5,22000,80000,512,12,100000]
        chunks = list(microbatches(range(len(sizes)),sizes,[150]*len(sizes)))
        self.assertEqual(sorted(k for row in chunks for k in row),list(range(len(sizes))))
        self.assertTrue(all(len(b)==1 or sum(sizes[k] for k in b)<=98304 for b in chunks))

    def test_cache_reuse_and_bf16_disk_roundtrip(self):
        from q96_worker import VisualCache
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path = root / "short.pt"
            x = torch.randn(1, 2, 2, 2560).bfloat16()
            torch.save(x, path)
            (root/"sources.json").write_text(json.dumps({"v":dict(grid=[2,2])}))
            (root/"paths.json").write_text(json.dumps({"v/0":str(path)}))
            cache = VisualCache(root, root, None)
            rows = [dict(event="v/0", start_s=1, end_s=2)]
            cache.ensure(rows)
            cache.ensure(rows)
            self.assertTrue(torch.equal(cache.get("v/0"), x))
            self.assertEqual((cache.reused,cache.computed,cache.tokens), (1,0,4))

    def test_preprocessing_no_frame_dropped_at_batch_boundary(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        import numpy as np
        from q96_worker import preprocess
        from transformers.models.qwen3_vl.video_processing_qwen3_vl import Qwen3VLVideoProcessor
        processor = Qwen3VLVideoProcessor(size={"shortest_edge": 4096, "longest_edge": 25165824})
        images = [np.full((62, 63, 3),i*4,dtype=np.uint8) for i in range(26)]
        model = SimpleNamespace(processor=processor)
        with patch("q96_worker.frames", return_value=iter(images)):
            batches = list(preprocess(model,None))
        self.assertEqual([len(thw) for _,thw in batches], [12,1])
        from backbone import pad_frame_to_grid
        reference = processor(videos=[np.stack([pad_frame_to_grid(img) for img in images[i:i+2]])
                                      for i in range(0,len(images),2)],
                              return_tensors="pt",input_data_format="channels_last",
                              do_sample_frames=False,do_resize=False)
        self.assertTrue(torch.equal(torch.cat([x for x,_ in batches]), reference.pixel_values_videos))
        self.assertTrue(torch.equal(torch.cat([t for _,t in batches]), reference.video_grid_thw))


if __name__ == "__main__":
    unittest.main()

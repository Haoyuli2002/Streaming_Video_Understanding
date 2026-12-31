import json
from pathlib import Path
import tempfile
import unittest

import torch

from observe_feature_store import SourceFeatureStore, file_hash, read, store


class FeatureTests(unittest.TestCase):
    def test_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            (root/"train").mkdir()
            (root/"test").mkdir()
            for f in ("events.json","test-events.json","sources.json"):
                store(root/f,[])
            inputs={k:file_hash(root/k) for k in ("events.json","test-events.json","sources.json")}
            vision={"fps":2,"pad_to_grid":True}
            features={"x/0":torch.randn(3,2,2,12).bfloat16(),"y/1":torch.randn(2,2,2,12).bfloat16()}
            events={k:dict(start=0,end=len(v),shape=list(v.shape),size=v.numel()*2,
                          split=split,path=split+"/"+k.replace("/","_")+".bf16")
                    for (k,v),split in zip(features.items(),("train","test"),strict=True)}
            store(root/"index.json",dict(version=1,vision=vision,dtype="bf16-le",events=events,inputs=inputs))
            store(root/"checksums.json",{})
            class Producer:
                cache={}
                def ensure(self,items):
                    for row in items:
                        key=row["event"]
                        new=root/(key.replace("/","_")+".tmp")
                        features[key].view(torch.int16).numpy().tofile(new)
                        self.cache[key]=new,tuple(features[key].shape)
            rows=[dict(event=k,start_s=0,end_s=len(t)) for k,t in features.items()]
            ro=SourceFeatureStore(root,root,vision)
            with self.assertRaises(FileNotFoundError):ro.ensure(rows)
            with self.assertRaises(ValueError):SourceFeatureStore(root,root,{"fps":1})
            rw=SourceFeatureStore(root,root,vision,producer=Producer())
            rw.ensure(rows[:1])
            self.assertTrue((root/"train-ready.json").exists())
            self.assertFalse((root/"ready.json").exists())
            rw.ensure(rows)
            self.assertEqual(read(root/"ready.json")["count"],2)
            fresh=SourceFeatureStore(root,root,vision)
            self.assertTrue(torch.equal(fresh.get("x/0"),features["x/0"]))
            with self.assertRaises(ValueError):fresh.ensure([dict(rows[0],end_s=1)])
            with fresh.path("y/1").open("r+b") as output:output.write(b"corrupt")
            with self.assertRaises(ValueError):fresh.get("y/1")

"""Portable cache of frozen source-resolution, paired Qwen3.5-4B event features."""
from pathlib import Path
import hashlib
import json
import math
import sys
import time

import torch


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def store(path, item):
    tmp = path.with_suffix(".writing")
    tmp.write_text(json.dumps(item, sort_keys=True))
    tmp.replace(path)


class SourceFeatureStore:
    """Read-only by default. Allow one designated producer to fill missing full events."""
    def __init__(self, base, bundle, vision, *, producer=None):
        self.base = Path(base)
        self.index = read(self.base / "index.json")
        self.records = self.index["events"]
        self.hashes = read(self.base / "checksums.json")
        self.producer = producer
        self.checked = set()
        if self.index["version"] != 1 or self.index["dtype"] != "bf16-le" or sys.byteorder != "little":
            raise ValueError("Unsupported feature format")
        if self.index["vision"] != vision:
            raise ValueError("Mismatched frozen vision configuration")
        for name, value in self.index["inputs"].items():
            if name not in ("sources.json", "events.json", "test-events.json") or file_hash(Path(bundle)/name) != value:
                raise ValueError(f"Dataset mismatch for {name}")

    def path(self, key):
        rec = self.records[key]
        uid, idx = key.split("/")
        if not idx.isdecimal() or not uid.replace(".", "").isalnum() or rec["split"] not in ("train", "test"):
            raise ValueError("Invalid event identifier")
        expected = f"{rec['split']}/{uid}_{idx}.bf16"
        if rec["path"] != expected or math.prod(rec["shape"])*2 != rec["size"]:
            raise ValueError(f"Invalid event record {key}")
        return self.base/expected

    def ensure(self, rows):
        pending = []
        for r in rows:
            key = r["event"]
            meta = self.records[key]
            if (r["start_s"], r["end_s"]) != (meta["start"], meta["end"]):
                raise ValueError(f"Time range mismatch for {key}")
            if key not in self.hashes:
                if self.producer is None:
                    raise FileNotFoundError(f"Unpublished feature {key}")
                pending.append(r)
        if not pending:
            return
        self.producer.ensure(pending)
        for row in pending:
            key = row["event"]
            dest = self.path(key)
            new = self.producer.cache[key][0]
            if new.stat().st_size != self.records[key]["size"]:
                raise ValueError(f"Incomplete block {key}")
            checksum = file_hash(new)
            if dest.exists():
                if file_hash(dest) != checksum:
                    raise ValueError(f"Conflicting feature {key}")
            else:
                # The producer's staging directory and the destination are on the same Volume.
                new.replace(dest)
            self.producer.cache[key] = dest, tuple(self.records[key]["shape"])
            self.hashes[key] = checksum
            self.checked.add(key)
        self.publish()

    def publish(self):
        if self.producer is None:
            raise PermissionError("Cache is mounted for reading")
        store(self.base/"checksums.json", self.hashes)
        counts = {s:sum(self.records[k]["split"]==s for k in self.hashes) for s in ("train","test")}
        counts.update(count=len(self.hashes), nbytes=sum(self.records[k]["size"] for k in self.hashes),
                      updated=time.time())
        store(self.base/"progress.json", counts)
        for split in ("train","test"):
            if counts[split] == sum(r["split"]==split for r in self.records.values()):
                store(self.base/f"{split}-ready.json",counts)
        if set(self.hashes) == set(self.records):
            store(self.base/"ready.json",counts)
        return counts

    def get(self, key):
        path = self.path(key)
        meta = self.records[key]
        if key not in self.hashes or path.stat().st_size != meta["size"]:
            raise ValueError(f"Missing or incomplete feature {key}")
        if key not in self.checked:
            if file_hash(path) != self.hashes[key]:
                raise ValueError(f"Bad feature checksum {key}")
            self.checked.add(key)
        return torch.from_file(str(path), shared=False, size=math.prod(meta["shape"]),
                               dtype=torch.bfloat16).reshape(meta["shape"])

"""OneStreamer Observe-only labels. All times are seconds on the individual video timeline."""

import csv, gzip, random, hashlib
import json
import re
from collections import Counter
from pathlib import Path
import argparse

ROOT = Path(__file__).resolve().parent
SOURCES = json.loads((ROOT / "files.json").read_text())["files"]
TS = re.compile(
    r"^\s*\[\s*(\d+(?:\.\d+)?)\s*(?:s|seconds?)\s*(?:[-–]\s*(\d+(?:\.\d+)?)\s*(?:s|seconds?))?\s*\]",
    re.I,
)


def source_rows(data_root):
    for source, spec in enumerate(SOURCES):
        file = Path(data_root) / spec["file"]
        if not file.exists():
            file = Path(data_root) / file.name
        h = hashlib.sha256()
        with file.open("rb") as stream:
            for buf in iter(lambda: stream.read(1024**2), b""):
                h.update(buf)
        if h.hexdigest() != spec["sha256"]:
            raise ValueError(f"{file} differs from files.json")
        with file.open("rb") as stream:
            for line, raw in enumerate(stream, 1):
                yield source, line, json.loads(raw)
        assert line == spec["records"]


def index_row(source, line, rec):
    items = []
    for i, t in enumerate(rec["timeline"]):
        if t["type"] != "observe":
            continue
        m = TS.match(t["text"])
        if m is None:
            raise ValueError((source, line, i))
        a, b = m.groups()
        start, end = (float(a), float(b)) if b else (None, float(a))
        if not t["text"][m.end() :].strip():
            raise ValueError(("empty target", source, line, i))
        items.append([start, end, t["at"], i])
    ranges = rec["video_ranges"]
    left, right = ranges[0][0], ranges[-1][1]
    spans = [v for v in items if v[0] is not None]
    gaps = [b[0] - a[1] for a, b in zip(spans, spans[1:])]
    valid = (
        len(ranges) == 1
        and len(spans) >= 2
        and len(spans) == len(items)
        and spans[0][0] == left
        and 0 <= right - spans[-1][1] <= 1
        and all(left <= s < e <= a <= right and (e - left) % 1 == 0 for s, e, a, _ in spans)
    )
    if not spans:
        pool = "points"
    elif valid and all(d == 0 for d in gaps):
        pool = "strict"
    elif valid and all(d in (0, 1) for d in gaps):
        pool = "gap1"
    else:
        pool = "review"
    return dict(
        source=source,
        line=line,
        video=rec["video_name"],
        pool=pool,
        ranges=ranges,
        observe=items,
        cuts_s=[e for _, e, _, _ in spans[:-1]] if pool == "strict" else [],
    )


DEVELOPMENT = {"-JGB7wOIn20", "-dr2qV0T_So", "--duyvmUn4U", "-7g1xPL4gJc", "-NakYhvbkxI"}


def build_labels(root, out):
    with gzip.open(out, "xt", encoding="utf-8", compresslevel=5) as f:
        for i, n, r in source_rows(root):
            idx = index_row(i, n, r)
            if idx["pool"] != "strict":
                continue
            if idx["ranges"][0][0] != 0:
                raise ValueError(f"Nonzero start at {i}/{n}")
            events = [
                dict(
                    start_s=int(a),
                    end_s=int(b),
                    release_s=release,
                    caption=TS.sub("", r["timeline"][j]["text"], count=1).strip(),
                )
                for a, b, release, j in idx["observe"]
            ]
            clip = dict(task="event", uid=f"E{i:02}.{n}", video_path=r["video_path"], events=events)
            print(json.dumps(clip, ensure_ascii=False, separators=(",", ":")), file=f)


def build_split(labels, out):
    cfg = json.loads((ROOT.parent / "config.json").read_text())["data"]
    rows = []
    with gzip.open(labels, "rt", encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            clip = json.loads(line)
            name = clip["video_path"]
            frames = sum(e["end_s"] - e["start_s"] for e in clip["events"])
            rows.append((Path(name).parent.name, clip["uid"], i, name, len(clip["events"]), frames))
    groups = {r[0] for r in rows}
    keys = sorted(groups - DEVELOPMENT)
    random.Random(cfg["split_seed"]).shuffle(keys)
    a, b, _ = cfg["split_ratios"]
    n = round(len(keys) * a)
    m = n + round(len(keys) * b)
    split = {key: "development" for key in DEVELOPMENT}
    for subset, group in [("train", keys[:n]), ("validation", keys[n:m]), ("test", keys[m:])]:
        split.update(dict.fromkeys(group, subset))
    counts = Counter()
    for row in rows:
        counts[split[row[0]]] += row[-2]
    expected = dict(train=193985, validation=10620, test=10783, development=63)
    if counts != expected or len(rows) != 21550:
        raise ValueError(f"Unexpected data version: {counts}")
    with out.open("x", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            ["split", "parent_key", "uid", "line_1based", "video_path", "events", "frames_1fps"]
        )
        for row in rows:
            w.writerow([split[row[0]], *row])
    print(dict(counts))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--metadata", type=Path, help="Directory containing the four original JSONL files"
    )
    source.add_argument("--labels", type=Path, help="Reuse previously prepared events.jsonl.gz")
    args = parser.parse_args()
    labels = args.labels or ROOT / "events.jsonl.gz"
    if args.metadata:
        build_labels(args.metadata, labels)
    build_split(labels, ROOT / "split.csv")

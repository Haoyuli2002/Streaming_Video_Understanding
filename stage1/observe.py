"""One training example per annotated Observe, with no segmentation or text history."""

import csv
import gzip
import json
from dataclasses import dataclass
from pathlib import Path
from fractions import Fraction


@dataclass(frozen=True, slots=True)
class Observe:
    uid: str
    index: int
    video: Path
    start: int
    end: int
    caption: str


def full_epoch_updates(event_count, epochs, effective_batch):
    """Keep full updates while carrying event tails across epochs."""
    return event_count * epochs // effective_batch


def examples(labels, splits, media, split, sample_map=None):
    """The optional mapping resolves the numbered files from the local ten-clip audit."""
    if split not in ("train", "validation", "test", "development"):
        raise ValueError(split)
    with splits.open(encoding="utf-8-sig") as f:
        rows = {r["uid"]: r for r in csv.DictReader(f) if r["split"] == split}
    if sample_map:
        local = {r["uid"]: r for r in json.loads(sample_map.read_text())}
        rows = {k: v for k, v in rows.items() if k in local}
    if not rows:
        raise ValueError(f"No clips in {split} at the selected source")
    with gzip.open(labels, "rt", encoding="utf-8") as f:
        for line, raw in enumerate(f, 1):
            clip = json.loads(raw)
            uid = clip["uid"]
            if uid not in rows:
                continue
            row = rows.pop(uid)
            name = clip["video_path"]
            if (
                clip["task"] != "event"
                or uid[:3] not in ("E00", "E01", "E02", "E03")
                or row["video_path"] != name
                or line != int(row["line_1based"])
                or len(clip["events"]) != int(row["events"])
            ):
                raise ValueError(f"Label/split mismatch for {uid}")
            path = media / name
            if sample_map:
                if local[uid]["video_path"] != name:
                    raise ValueError(f"Mismatched sample for {uid}")
                path = sample_map.parent / f"{local[uid]['index']}.mp4"
            for i, e in enumerate(clip["events"]):
                a, b = e["start_s"], e["end_s"]
                text = e["caption"].strip()
                if not (0 <= a < b and int(a) == a and int(b) == b and text):
                    raise ValueError(f"Invalid Observe {uid}/{i}")
                yield Observe(uid, i, path, int(a), int(b), text)
    if rows:
        raise ValueError(f"{len(rows)} clips not found in labels")


def frames(event, fps=1):
    """Sample within [start,end). Legacy image callers use 1 Hz, paired training uses 2 Hz."""
    if fps not in (1, 2):
        raise ValueError("Expected 1 or 2 FPS")
    period = Fraction(1, fps)
    import av

    with av.open(str(event.video)) as container:
        stream = container.streams.video[0]
        origin = stream.start_time or 0
        tick = Fraction(stream.time_base)
        if event.start:
            container.seek(origin + int(event.start / tick), stream=stream, backward=True)
        second = event.start
        last = None
        for frame in container.decode(stream):
            if frame.pts is None:
                raise ValueError(f"Missing PTS in {event.video}")
            t = (frame.pts - origin) * tick
            if t < event.start:
                continue
            if t >= event.end:
                break
            # At the left boundary prefer the first in-window frame if PTS is fractional.
            if last is None:
                last = frame
            while second < t:
                yield last.to_ndarray(format="rgb24")
                second += period
            last = frame
            if second == t:
                yield frame.to_ndarray(format="rgb24")
                second += period
            if second >= event.end:
                return
        if last is None or (last.pts - origin) * tick < event.end - 1:
            raise ValueError(
                f"Incomplete media for {event.uid}/{event.index} [{event.start},{event.end})"
            )
        while second < event.end:
            yield last.to_ndarray(format="rgb24")
            second += period

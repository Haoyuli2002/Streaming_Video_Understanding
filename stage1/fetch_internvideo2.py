"""Extract only the InternVideo2-Chat query branch, using HTTP byte ranges."""
import argparse
import concurrent.futures
import json
from pathlib import Path
import struct
import time
import urllib.request

import torch
from safetensors.torch import save_file

from compressor import Compressor

REPO = "OpenGVLab/InternVideo2_Chat_8B_InternLM2_5"
REV = "095df6f950d5cebcda3bb841aa0dab067f8255b0"


def read_range(url, start, end):
    span = f"{start}-{end - 1}"
    for attempt in range(4):
        try:
            request = urllib.request.Request(url, headers={"Range": f"bytes={span}"})
            with urllib.request.urlopen(request, timeout=60) as response:
                if response.status != 206 or not response.headers.get("Content-Range", "").startswith(
                    f"bytes {span}/"
                ):
                    raise ValueError(f"Range {span} unavailable: {response.headers.get('Content-Range')}")
                data = response.read(end - start)
                if len(data) != end - start:
                    raise IOError(f"Truncated range {span}")
                return data
        except OSError:
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def extract(path, *, include_extra=False):
    if path.exists():
        raise FileExistsError(path)
    with torch.device("meta"):
        model = Compressor()
    expected = model.state_dict()
    wanted = {s.replace("Qformer.", "qformer."): k for k, s in model.lavis_mapping().items()}
    if include_extra:
        wanted["extra_query_tokens"] = "extra"
        expected["extra"] = torch.empty(1, 64, 768, device="meta")
    output = {}
    ranges = []
    for i in range(1, 5):
        url = f"https://huggingface.co/{REPO}/resolve/{REV}/model-{i:05d}-of-00004.safetensors"
        raw = read_range(url, 0, 524288)
        offset = 8 + struct.unpack("<Q", raw[:8])[0]
        header = json.loads(raw[8:offset])
        spans = []
        for key in wanted.keys() & header.keys():
            a, b = header[key]["data_offsets"]
            if header[key]["dtype"] != "BF16":
                raise ValueError(key)
            spans.append((a + offset, b + offset, key, header[key]["shape"]))
        for start, end, key, shape in sorted(spans):
            if (
                ranges
                and ranges[-1][0] == url
                and ranges[-1][2] == start
                and end - ranges[-1][1] <= 24 * 1024**2
            ):
                ranges[-1][2] = end
            else:
                ranges.append([url, start, end, []])
            ranges[-1][3].append((start, end, key, shape))
    keys = [k for _, _, _, spans in ranges for _, _, k, _ in spans]
    if set(keys) != set(wanted) or len(keys) != len(wanted):
        raise ValueError(f"Unexpected checkpoint layout: {set(wanted) - set(keys)}")
    size = sum(b - a for _, a, b, _ in ranges)
    print(f"{len(keys)} tensors, {len(ranges)} ranges, {size} bytes", flush=True)

    def download(item):
        url, start, end, spans = item
        data = bytearray(read_range(url, start, end))
        for a, b, key, shape in spans:
            tensor = torch.frombuffer(
                data, dtype=torch.bfloat16, offset=a - start, count=(b - a) // 2
            ).view(shape)
            value = tensor[0] if key == "query_tokens" and shape[0] == 1 else tensor
            if value.shape != expected[wanted[key]].shape or not torch.isfinite(value).all():
                raise ValueError(key)
            output[key] = tensor.clone()
        print(f"Received {len(output)}/{len(keys)} tensors", flush=True)

    torch.set_num_threads(1)
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        list(pool.map(download, ranges))
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file(output, path, metadata={"repo": REPO, "revision": REV})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--include-extra", action="store_true", help="Include the native 64 extra queries for Q96")
    args = parser.parse_args()
    extract(args.output, include_extra=args.include_extra)

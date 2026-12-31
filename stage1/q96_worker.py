"""One A10, train on full Observe intervals, evaluate only after the final update."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import islice, repeat
from pathlib import Path
import gc
import hashlib
import json
import math
import shutil
import tempfile
import time
import traceback

import numpy as np
import torch

from a10_overfit import checkpoint_record, save_checkpoint, save_progress, swap_sources
from backbone import VisionPatchLinear, pad_frame_to_grid
from benchmark_a10 import GPUMonitor, load_frozen, new_trainable_model
from full_events import packed_encoder, event_batches, microbatches
from generation import generate_captions
from observe import Observe, frames
from train import CONFIG, TRAIN, gradient_norm, digest, restore


def read(path):
    return json.loads(path.read_text())


def store(path, item):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(item, allow_nan=False, ensure_ascii=False, indent=2))
    tmp.replace(path)


def bounded_map(fn, items, *, ahead=2):
    # Bound the CPU queue even for an 812 second video.
    it = iter(items)
    with ThreadPoolExecutor(1) as pool:
        pending = [pool.submit(fn, x) for x in islice(it, ahead)]
        for x in it:
            item = pending.pop(0).result()
            pending.append(pool.submit(fn, x))
            yield item
        for future in pending:
            yield future.result()


def preprocess(frozen, event):
    """Same paired video processor as FrozenQwen.encode, with asynchronous CPU preprocessing."""
    stream = iter(frames(event, fps=2))
    while images := list(islice(stream, 24)):
        if len(images) % 2:
            raise ValueError("Incomplete frame pair")
        padded = [pad_frame_to_grid(frame) for frame in images]
        pairs = [np.stack(padded[i:i+2]) for i in range(0, len(images), 2)]
        batch = frozen.processor(videos=pairs, return_tensors="pt", input_data_format="channels_last",
                                 do_sample_frames=False, do_resize=False)
        yield batch.pixel_values_videos, batch.video_grid_thw


class VisualCache:
    def __init__(self, bundle, scratch, model):
        self.base = scratch
        self.frozen = model
        self.previous = read(bundle/"paths.json")
        self.sources = read(bundle/"sources.json")
        self.cache = {}
        self.computed = self.reused = self.tokens = 0

    @torch.no_grad()
    def ensure(self, rows):
        missing = {r["event"]: r for r in rows if r["event"] not in self.cache}
        if not missing:
            return
        def produce():
            for key, row in missing.items():
                uid, index = key.split("/")
                t = row["end_s"] - row["start_s"]
                h, w = self.sources[uid]["grid"]
                previous = self.previous.get(key)
                if previous and Path(previous).is_file():
                    x = torch.load(previous, weights_only=True, map_location="cpu")
                    assert tuple(x.shape) == (t,h,w,2560) and x.dtype == torch.bfloat16
                    yield key, x, None
                    continue
                ev = Observe(uid,int(index),Path("/opt/media")/row["file"],row["start_s"],row["end_s"],"")
                for pixels, thw in preprocess(self.frozen, ev):
                    assert (thw == torch.tensor([1,h*2,w*2])).all()
                    yield key, pixels, thw
        # A single producer decodes the next frame pairs while CUDA encodes the previous pairs.
        iterator = produce()
        def advance(_):
            return next(iterator, None)
        current = None
        writer = None
        try:
            for batch in bounded_map(advance, repeat(None)):
                if batch is None:
                    break
                key, raw, thw = batch
                if current != key:
                    assert writer is None
                    row = missing[key]
                    t = row["end_s"]-row["start_s"]
                    h,w = self.sources[key.split("/")[0]]["grid"]
                    path = self.base/(key.replace("/","_")+".bf16")
                    writer = path.open("wb")
                    current, saved = key, 0
                if thw is None:
                    x = raw
                else:
                    values = self.frozen.vision(raw.to("cuda",self.frozen.dtype),grid_thw=thw.cuda()).pooler_output
                    x = values.reshape(len(thw),h,w,2560).cpu()
                assert x.dtype == torch.bfloat16
                x.contiguous().view(torch.int16).numpy().tofile(writer)
                saved += len(x)
                assert saved <= t
                if saved == t:
                    writer.close()
                    writer = None
                    assert path.stat().st_size == t*h*w*2560*2
                    self.cache[key] = (path,(t,h,w,2560))
                    self.tokens += t*h*w
                    self.reused += int(thw is None)
                    self.computed += int(thw is not None)
        finally:
            if writer:
                writer.close()
        assert all(k in self.cache for k in missing)

    def get(self, k):
        path, shape = self.cache[k]
        return torch.from_file(str(path),size=math.prod(shape),dtype=torch.bfloat16).reshape(shape)


def one_step(net,opt,frozen,keys,cache,texts,sizes,lengths,limit):
    opt.zero_grad(set_to_none=True)
    total = 0.
    groups = list(microbatches(keys,sizes,lengths,cap=limit[0],text_cap=limit[1],bs=limit[2]))
    for group in groups:
        with torch.autocast("cuda",dtype=torch.bfloat16):
            vectors = net.caption(packed_encoder(net.encoder,[cache.get(k) for k in group],cap=limit[0]))
            value = frozen.batch_caption_loss(vectors,[texts[k] for k in group]).sum()/len(keys)
        value.backward()
        total = total + value.detach()
        del vectors, value
    loss = total.item()
    if not math.isfinite(loss):
        raise FloatingPointError("Nonfinite NTP")
    norm = float(gradient_norm(net))
    if not math.isfinite(norm) or norm == 0:
        raise FloatingPointError("Missing or non-finite trainable gradients")
    if any(p.grad is not None for p in frozen.parameters()):
        raise RuntimeError("Frozen backbone received gradients")
    return dict(caption_ce=loss,grad_norm=norm,microbatches=len(groups),events=len(keys),limits=limit)


def safe_step(net,opt,frozen,keys,cache,texts,sizes,lengths,level):
    # Only retry BEFORE optimizer.step. Always replay the entire accumulation window.
    limits = [(98304,1840,8),(65536,1400,6),(49152,1000,4),(24576,720,2),(16384,512,1)]
    for i in range(level,len(limits)):
        try:
            result = one_step(net,opt,frozen,keys,cache,texts,sizes,lengths,limits[i])
        except torch.cuda.OutOfMemoryError:
            if i+1 == len(limits):
                raise
            print("REPACK",limits[i+1],flush=True)
        else:
            opt.step()
            opt.zero_grad(set_to_none=True)
            return result,i
        opt.zero_grad(set_to_none=True)
        gc.collect()
        torch.cuda.empty_cache()


def summarize(rows):
    counts = Counter(" ".join(r["generated_caption"].lower().split()) for r in rows)
    valid = [r for r in rows if r["within_video_source"]]
    return dict(events=len(rows),videos=len({r["event"].split("/")[0] for r in rows}),
                real_ce=sum(r["real_ce"] for r in rows)/len(rows),
                token_ce=sum(r["real_ce"]*r["targets"] for r in rows)/sum(r["targets"] for r in rows),
                within_video_n=len(valid),
                within_video_delta=sum(r["within_video_ce"]-r["real_ce"] for r in valid)/len(valid) if valid else None,
                unique=len(counts),duplicate_events=sum(n for n in counts.values() if n>1),
                truncated=sum(r["finish_reason"]=="length" for r in rows))


@torch.no_grad()
def evaluate(net,frozen,rows,cache,root,volume,report,step):
    net.eval()
    torch.cuda.empty_cache()
    keys = [r["event"] for r in rows]
    texts = {r["event"]:r["caption"] for r in rows}
    metadata = {r["event"]: {k:r[k] for k in ("start_s","end_s","cohort")} for r in rows}
    durations = {k:range(m["end_s"]-m["start_s"]) for k,m in metadata.items()}
    swaps = swap_sources(durations,cross=False)
    prefix_path = root/"test-prefixes.pt"
    if not prefix_path.exists():
        prefixes = {}
        for i in range(0,len(rows),16):
            group = rows[i:i+16]
            cache.ensure(group)
            for row in group:
                k = row["event"]
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    prefixes[k] = net.caption(packed_encoder(net.encoder,[cache.get(k)],cap=65536))[0].cpu()
                if not prefixes[k].isfinite().all():
                    raise FloatingPointError(k)
            report("test_prefixes", step=step, events=len(prefixes))
        tmp = root/"test-prefixes.partial"
        torch.save(prefixes,tmp)
        tmp.replace(prefix_path)
        volume.commit()
    prefixes = torch.load(prefix_path,map_location="cuda",weights_only=True)
    assert set(prefixes)==set(keys)
    path = root/"test-rows.json"
    records = read(path) if path.exists() else {}
    todo = [k for k in keys if k not in records]
    for i in range(0,len(todo),8):
        batch = todo[i:i+8]
        x = torch.stack([prefixes[k] for k in batch])
        y = torch.stack([prefixes[swaps[k]] for k in batch])
        truth = [texts[k] for k in batch]
        real = frozen.batch_caption_loss(x,truth).tolist()
        swapped = frozen.batch_caption_loss(y,truth).tolist()
        replies = generate_captions(frozen,x,max_new_tokens=256)
        for k,r,s,reply in zip(batch,real,swapped,replies,strict=True):
            records[k] = dict(event=k,gt_caption=texts[k],step=step,real_ce=r,targets=len(frozen.ids(texts[k]))+1,
                              within_video_source=swaps[k] if swaps[k]!=k else None,
                              within_video_ce=s if swaps[k]!=k else None,**metadata[k],**reply)
        store(path,records)
        report("test_captions",step=step,events=len(records))
        if i%48==0:
            volume.commit()
    results = [records[k] for k in keys]
    short = [r for r in results if r["end_s"]-r["start_s"]<=10]
    assert len(short)==147 and len(results)==474
    summary = dict(all_test=summarize(results),short147=summarize(short))
    store(root/"test.json",dict(summary=summary,events=results))
    return summary


def run(volume,bundle,snapshot,spec):
    bundle = Path(bundle)
    root = Path("/models/q96")
    root.mkdir(exist_ok=True)
    total = 2679
    start = time.monotonic()
    def report(phase, **data):
        status = dict(phase=phase,seconds=time.monotonic()-start,total=total,**data)
        store(root/"status.json",status)
        print("Q96",json.dumps(status),flush=True)
    if (root/"done.json").exists():
        return read(root/"done.json")
    report("loading")
    try:
        for name,value in spec["inputs"].items():
            assert digest(bundle/name)==value, name
        train = read(bundle/"events.json")
        test = read(bundle/"test-events.json")
        assert len(train)==4286 and len(test)==474
        assert not {r["parent_key"] for r in train} & {r["parent_key"] for r in test}
        rows = {r["event"]:r for r in train}
        batches = event_batches(list(rows),20,TRAIN["seed"])
        assert len(batches)==total and len(batches[-1])==24
        assert hashlib.sha256(json.dumps(batches).encode()).hexdigest()==spec["order"]
        frozen,execution = load_frozen(snapshot,"linear-only")
        frozen.vision.patch_embed = VisionPatchLinear(frozen.vision.patch_embed.proj)
        frozen.target_wh = None
        frozen.pad_to_grid = True
        torch.set_num_threads(2)
        init = bundle/"internvideo2-96.safetensors"
        plan = dict(**execution,device="cuda",arm="A",lr=2e-5,lr_schedule="constant",
                    effective_batch_events=32,last_batch_events=24,updates=total,epochs=20,drop_last_events=0,
                    validation=False,seed=TRAIN["seed"],events=len(rows),max_event_seconds=None,
                    memory={**CONFIG["memory"],"positions":"none","num_queries":96,"initialization":init.name,
                            "cache":"single view, 96 x 768 per full event"},
                    vision={**CONFIG["vision"],"target_wh":None,"pad_to_grid":True,"input_mode":"source frame pairs, pad only"},
                    query_initialization="InternVideo2-Chat 095df6f query_tokens + extra_query_tokens",
                    internvideo2_sha256=digest(init),max_new_tokens=256,**spec)
        net,opt = new_trainable_model(init,2e-5,num_queries=96)
        files = list(root.glob("step-*.pt"))+list(root.glob("progress-*.pt"))
        saved = max(files,key=lambda p:int(p.stem.split("-")[-1])) if files else None
        offset = 0
        if saved:
            previous = torch.load(saved,map_location="cpu",weights_only=True,mmap=True)["plan"]
            plan["vram_gib"] = previous["vram_gib"]
            offset = restore(saved,net,opt,plan)
        store(root/"plan.json",plan)
        report("preparing_training",step=offset,gpu=execution["gpu"],free_disk_gib=shutil.disk_usage("/tmp").free/2**30)
        volume.commit()
        milestones = {math.ceil(i*len(rows)/32):i for i in range(1,21)}
        # The checkpoint is the first optimizer state containing the full epoch.
        with tempfile.TemporaryDirectory() as work:
            cache = VisualCache(bundle,Path(work),frozen)
            texts = {k:r["caption"] for k,r in rows.items()}
            sizes = {k:(r["end_s"]-r["start_s"])*math.prod(cache.sources[k.split("/")[0]]["grid"]) for k,r in rows.items()}
            lengths = {k:96+len(frozen.before)+len(frozen.after)+len(frozen.ids(t)) for k,t in texts.items()}
            level = 0
            if offset==0:
                hardest = list(dict.fromkeys([max(sizes,key=sizes.get),max(lengths,key=lengths.get)]))
                report("preflight_encoding",step=0,events=hardest,visual_tokens=max(sizes.values()),max_text=max(lengths.values()))
                cache.ensure([rows[k] for k in hardest])
                torch.cuda.reset_peak_memory_stats()
                probe,level = safe_step(net,opt,frozen,hardest,cache,texts,sizes,lengths,level)
                probe.update(peak_gib=torch.cuda.max_memory_allocated()/2**30,keys=hardest)
                store(root/"preflight.json",probe)
                report("preflight_ok",step=0,**probe)
                volume.commit()
                del net,opt
                gc.collect()
                torch.cuda.empty_cache()
                net,opt = new_trainable_model(init,2e-5,num_queries=96)
            for step in range(offset+1,total+1):
                keys = batches[step-1]
                before = time.monotonic()
                cache.ensure([rows[k] for k in keys])
                dt = time.monotonic()-before
                torch.cuda.reset_peak_memory_stats()
                with GPUMonitor() as monitor:
                    begin = time.monotonic()
                    result,level = safe_step(net,opt,frozen,keys,cache,texts,sizes,lengths,level)
                    torch.cuda.synchronize()
                    end = time.monotonic()
                gpu = monitor.measurements(before,end)
                metric = dict(step=step,epoch=(step-1)*32//len(rows)+1,
                              cache_seconds=dt,train_seconds=end-begin,
                              cached_events=len(cache.cache),cached_tokens=cache.tokens,reused=cache.reused,
                              train_peak_gib=torch.cuda.max_memory_allocated()/2**30,
                              **result,**gpu)
                with (root/"metrics.jsonl").open("a") as f:
                    f.write(json.dumps(metric,allow_nan=False)+"\n")
                report("training",**metric)
                if step in milestones:
                    item = save_checkpoint(root,net,opt,step,plan)
                    store(root/f"epoch-{milestones[step]:02d}.json",dict(epoch=milestones[step],step=step,**item))
                    volume.commit()
                    print("CHECKPOINT",milestones[step],item,flush=True)
                elif step%32==0 or (step<=128 and step%8==0):
                    save_progress(root,net,opt,step,plan)
                    volume.commit()
                elif step==1:
                    volume.commit()
            assert all((root/f"step-{s:06}.pt").is_file() for s in milestones)
            del opt
            torch.cuda.empty_cache()
            report("testing",step=total)
            metrics = evaluate(net,frozen,test,cache,root,volume,report,total)
            final = dict(step=total,epochs=20,checkpoint=read(root/"epoch-20.json"),metrics=metrics)
            store(root/"done.json",final)
            report("complete",**final)
            volume.commit()
            return final
    except Exception as exc:
        report("failed",reason=repr(exc),detail=traceback.format_exc()[-3000:])
        volume.commit()
        raise

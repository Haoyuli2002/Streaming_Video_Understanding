"""Frozen InternVideo2-Chat event inference with the original 32 + 64 queries.

See runs/observe500-internvideo2-native-probe for the pinned, offline Modal
image and source selection. A window is a separate temporal unit. The global
and local views of an HD sample cover the same timestamps.
"""
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import zlib

PROMPT = "Describe the visual content of this video event in detail."
INSTRUCTION = ("Carefully watch the video and pay attention to the cause and sequence of events, "
               "the detail and movement of objects, and the action and pose of persons.")
ARMS = ("hd8", "whole_2fps", "chunk_2s")
MAX_NEW = 96


def windows(start, end):
    if not (0 <= start < end and start == int(start) and end == int(end)):
        raise ValueError("Expected increasing integer-second boundaries")
    return [(t, min(end, t+2)) for t in range(int(start), int(end), 2)]


def load():
    import torch
    os.chdir("/iv2")
    sys.path.insert(0, "/iv2")
    import peft
    assert peft.__version__ == '0.5.0'
    from checkpoint.modeling_videochat2 import InternVideo2_VideoChat2
    from checkpoint.tokenization_internlm2 import InternLM2Tokenizer
    from checkpoint.model_config import VideoChat2Config
    tok = InternLM2Tokenizer.from_pretrained("/iv2/checkpoint", local_files_only=True)
    config = VideoChat2Config.from_pretrained("/iv2/checkpoint", local_files_only=True)
    config.model_config.vision_encoder.use_checkpoint = False
    model, info = InternVideo2_VideoChat2.from_pretrained(
        "/iv2/checkpoint", config=config, torch_dtype=torch.bfloat16, local_files_only=True,
        output_loading_info=True, use_safetensors=True, low_cpu_mem_usage=False)
    print("WEIGHTS", {k:(len(v),v[:3]) for k,v in info.items()}, flush=True)
    missing = [k for k in info['missing_keys'] if k in dict(model.named_parameters())]
    if missing or info['unexpected_keys'] or info['mismatched_keys'] or info['error_msgs']:
        raise ValueError(f"Incomplete checkpoint: {missing[:5]} {info['mismatched_keys'][:3]}")
    model.requires_grad_(False).eval().to(device="cuda", dtype=torch.bfloat16)
    assert model.query_tokens.shape == (1,32,768)
    assert model.extra_query_tokens.shape == (1,64,768)
    assert model.extra_query_tokens.abs().max().item() > 0
    return model, tok, info


def pixels(row, root):
    import torch
    w,h = row['wh']
    raw = zlib.decompress((root/(row['key']+'.rgb.z')).read_bytes())
    assert hashlib.sha256(raw).hexdigest() == row['pixels_sha256']
    frames = torch.frombuffer(bytearray(raw),dtype=torch.uint8).reshape(-1,h,w,3)
    assert len(frames)==len(row['sampled_seconds'])
    return frames.permute(0,3,1,2).float()


def preprocess(x, hd):
    """Match the model card's fixed 2x1 HD grid. Single-view arms use the global image."""
    import torch
    from torch.nn.functional import interpolate
    frames = interpolate(x, size=(224,448),mode='bicubic', align_corners=False) / 255.
    frames = (frames - frames.new_tensor([.485,.456,.406])[None,:,None,None]) / frames.new_tensor(
        [.229,.224,.225])[None,:,None,None]
    global_view = interpolate(frames, size=(224,224),mode='bicubic',align_corners=False)
    views = [*frames.chunk(2,dim=-1),global_view] if hd else [global_view]
    return torch.stack(views).to(device='cuda',dtype=torch.bfloat16)


def encode(model, views):
    """One or more simultaneous views. Return unprojected memory, no LM KV or pixels."""
    z = model.encode_vision(views.permute(0,2,1,3,4),instruction=[INSTRUCTION]*len(views))
    assert tuple(z.shape)==(len(views),96,768) and z.isfinite().all()
    # The official tensor is a slice that omits instruction tokens. Preserve its
    # layout at projection time to reproduce the same BF16 matrix kernel.
    if not hasattr(model, "query_stride"):
        model.query_stride = z.stride()
    return z.contiguous().cpu()


def template(model, tok, n):
    import torch
    # Let the pinned chat() build the exact prompt and visual placeholders.
    # Do not let this call access actual frames or run the LM.
    from unittest.mock import patch
    with patch.object(model, 'generate_caption', return_value=torch.tensor([[tok.eos_token_id]])) as capture:
        model.chat(tok, '', PROMPT, media_type='video', media_tensor=torch.empty((1,n,0)),
                   instruction=INSTRUCTION, chat_history=[])
    args,kw=capture.call_args
    ids,attn=args[:2]
    mask=kw['video_idx']
    assert mask.sum().item()==96*n and torch.all(attn==1)
    return ids,mask


def rebuild(model, tok, z):
    ids, mask = template(model,tok,len(z))
    import torch
    q=torch.empty_strided(z.shape, model.query_stride, device="cuda", dtype=z.dtype)
    q.copy_(z)
    v = model.project_up(q)
    x = model.lm.get_input_embeddings()(ids)
    x[mask] = v.flatten(0,1).to(x.dtype)
    return x


def compare_official(model,tok,views,z,prefix):
    """Exercise the stock visual path for the first event, including its HD packing."""
    import torch
    ids, mask=template(model,tok,len(views))
    stock,stock_z,_=model.pad_text_embeds(ids,video=views[None],video_idx=mask,
        instruction=[INSTRUCTION]*len(views), return_visual=True)
    print("PARITY",model.query_stride,stock_z.stride(),"max error before/after projection",
          (stock_z-z.cuda()).abs().max().item(),(stock-prefix).abs().max().item(),flush=True)
    torch.testing.assert_close(z.cuda(),stock_z,atol=0,rtol=0)
    torch.testing.assert_close(prefix,stock,atol=0,rtol=0)
    return True


def ntp(model,tok,prefix,caption):
    import torch
    import torch.nn.functional as F
    target=tok(caption,add_special_tokens=False,return_tensors="pt").input_ids.cuda()
    assert target.numel()>0
    seq=torch.cat([prefix,model.lm.get_input_embeddings()(target)],dim=1)
    logits=model.lm(inputs_embeds=seq,use_cache=False,return_dict=True).logits
    logits=logits[0,prefix.size(1)-1:-1].float()
    loss=F.cross_entropy(logits,target[0])
    assert loss.isfinite()
    return loss.item()


def caption(model,tok,prefix,check=False):
    """Greedy decode through the unchanged InternLM forward path, one unpadded event.
    Supply a fresh cache from the prefix rather than an empty HF generation cache.
    """
    import torch
    end=tok.encode('<|im_end|>',add_special_tokens=False)
    stop={tok.eos_token_id}
    if len(end)==1 and end[0]!=tok.unk_token_id:
        stop.add(end[0])
    seen=[]
    extra={}
    inputs=prefix
    for i in range(MAX_NEW):
        outputs=model.lm(inputs_embeds=inputs,**extra,use_cache=True,return_dict=True)
        scores=outputs.logits[:,-1]
        if not scores.isfinite().all():
            raise ValueError('Nonfinite output logits')
        token=scores.argmax(-1,keepdim=True)
        if i==1 and check:
            recomputed=model.lm(inputs_embeds=torch.cat((prefix,inputs),dim=1),
                                use_cache=False,return_dict=True).logits[:,-1]
            print('KV_CHECK',token.item(),recomputed.argmax(-1).item(),flush=True)
            assert token.item()==recomputed.argmax(-1).item()
        seen.append(token.item())
        if seen[-1] in stop:
            break
        inputs=model.lm.get_input_embeddings()(token)
        extra={'past_key_values':outputs.past_key_values}
    text=tok.decode(seen,skip_special_tokens=True).split('<|im_end|>')[0].strip()
    if not text:
        raise ValueError(f"No caption produced for tokens {seen[:8]}")
    return text,len(seen),len(seen)==MAX_NEW and seen[-1] not in stop


def run(root):
    import torch
    from safetensors.torch import save,load as restore
    root=Path(root)
    t0=time.monotonic()
    torch.set_num_threads(4)
    torch.manual_seed(42)
    rows=json.loads((root/'events.json').read_text())
    model,tok,info=load()
    meta=dict(gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),model_load_s=time.monotonic()-t0,
              main_queries=32,extra_queries=64,weights=info,training=False,prompt=PROMPT,
              instruction=INSTRUCTION,max_new_tokens=MAX_NEW)
    print("LOADED",meta['gpu'],meta['model_load_s'],flush=True)
    with torch.inference_mode():
        banks={}
        for i,row in enumerate(rows):
            key=row['key']
            frames=pixels(row,root)
            hd=preprocess(frames[row['native8']],True)
            seq=preprocess(frames[row['two_fps']],False)
            assert seq.shape[1]==2*(row['end_s']-row['start_s'])
            banks['hd8.'+key]=encode(model,hd)
            if not i:
                test_prefix=rebuild(model,tok,banks['hd8.'+key])
                meta['stock_prefix_identical']=compare_official(model,tok,hd,banks['hd8.'+key],test_prefix)
            banks['whole_2fps.'+key]=encode(model,seq)
            chunks=[]
            for a,b in windows(row['start_s'],row['end_s']):
                lo=2*(a-row['start_s'])
                chunks.append(encode(model,seq[:,lo:lo+2*(b-a)]))
            banks['chunk_2s.'+key]=torch.cat(chunks,dim=0)
            print('ENCODED',key,[banks[m+'.'+key].shape[0] for m in ARMS],flush=True)
        del frames,hd,seq,chunks,test_prefix
        # The answer path can only read the serialized 768-dimensional memory.
        memory=save(banks)
        decoded=restore(memory)
        assert all(torch.equal(decoded[k],x) for k,x in banks.items())
        meta['memory_sha256']=hashlib.sha256(memory).hexdigest()
        meta['encode_complete_s']=time.monotonic()-t0
        del banks
        output=[]
        for mode in ARMS:
            for row in rows:
                z=decoded[mode+'.'+row['key']]
                other=decoded[mode+'.'+row['swap'].replace('/','_')]
                assert z.shape==other.shape
                prefix=rebuild(model,tok,z)
                # Decode first, then score the held-out reference separately.
                desc,tokens,truncated=caption(model,tok,prefix,check=not output)
                ce=ntp(model,tok,prefix,row['caption'])
                swapped=ntp(model,tok,rebuild(model,tok,other),row['caption'])
                reverse=ntp(model,tok,rebuild(model,tok,z.flip(0)),row['caption']) if mode=='chunk_2s' else None
                record=dict(event=row['event'],mode=mode,swap=row['swap'],reference=row['caption'],caption=desc,
                    start_s=row['start_s'],end_s=row['end_s'],visual_tokens=len(z)*96,output_tokens=tokens,
                    truncated=truncated,ntp=ce,swapped=swapped,delta=swapped-ce,reverse=reverse)
                output.append(record)
                print("CAPTION",mode,row['event'],round(ce,4),round(swapped-ce,4),desc[:90],flush=True)
        meta.update(seconds=time.monotonic()-t0,peak_gib=torch.cuda.max_memory_allocated()/2**30)
        return dict(meta=meta,results=output),memory

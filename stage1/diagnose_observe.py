"""Audit query diversity and caption conditioning for a completed two-video Observe run."""
import argparse
import collections
import csv
import json
from pathlib import Path
import random

import numpy as np
import torch
from torch.nn import functional as F
from accelerate import init_empty_weights
from safetensors.torch import load_file

from backbone import FrozenQwen, Qwen3_5VisionModel, Qwen3_5Config, Qwen3VLVideoProcessor
from compressor import Stage1, encoder_checkpoint_options
from run_observe import dataset, key, eval_batches, prefix_file
from train import digest

def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]

def table(path, rows):
    with path.open('w', newline='') as f:
        writer=csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)

def cpu(path):
    return torch.load(path, weights_only=True, map_location='cpu', mmap=True)

def stats(x, rows):
    """Uncentered cosines and relative RMS spread. Keep the 32 query positions aligned."""
    a=x.double()
    n=len(rows)
    y=a.flatten(1)
    assert torch.isfinite(y).all()
    z=F.normalize(y,dim=-1)
    i,j=torch.triu_indices(n,n,1)
    sim=(z@z.T)[i,j]
    same=torch.tensor([rows[l]['video']==rows[r]['video'] for l,r in zip(i,j)])
    length=torch.tensor([r['end']-r['start'] for r in rows])
    matched=length[i]==length[j]
    def avg(v):
        return v.mean().item() if v.numel() else None
    d=dict(event_cos=avg(sim),within=avg(sim[same]),cross=avg(sim[~same]),
           matched_duration=avg(sim[matched]),within_matched_duration=avg(sim[same&matched]),
           cross_matched_duration=avg(sim[~same&matched]),
           event_spread=(y.var(0,unbiased=False).mean()/y.square().mean()).sqrt().item(),
           centered_rms=y.var(0,unbiased=False).mean().sqrt().item(),rms=y.square().mean().sqrt().item())
    if a.ndim==3:
        t=F.normalize(a,dim=-1)
        u,v=torch.triu_indices(a.size(1),a.size(1),1)
        d.update(query_cos=avg((t@t.transpose(1,2))[:,u,v]),
                 query_spread=(a.var(1,unbiased=False).mean()/a.square().mean()).sqrt().item())
    return d

def trace(net,frames):
    enc=net.encoder
    visual=enc.prepare_visual(frames)
    values={'vit':frames.float().mean((0,1,2)), 'adapter':enc.adapter(frames.flatten(0,2).float()).mean(0),
            'temporal':visual.mean(0)}
    x=enc.norm(enc.queries)
    for i,layer in enumerate(enc.layers,1):
        x=layer.attention(x,x,x.size(-2))
        if i>1:
            values[f'{i:02}.self']=x
        if layer.cross is not None:
            hook=layer.cross.dense.register_forward_hook(
                lambda m,a,y: values.update({f'{i:02}.update':y}))
            x=layer.cross(x,visual,enc.block)
            hook.remove()
            values[f'{i:02}.cross']=x
        x=layer.norm(x+layer.down(F.gelu(layer.up(x))))
        values[f'{i:02}.out']=x
    values['projector']=net.caption(x)
    values['prefix']=values['projector'].bfloat16().float()
    return {k:v.cpu() for k,v in values.items()}

def extract(args,plan,events,rows,out):
    cfg=Qwen3_5Config.from_pretrained(args.qwen,local_files_only=True)
    from types import SimpleNamespace
    with init_empty_weights():
        vit=Qwen3_5VisionModel(cfg.vision_config)
    vit.load_state_dict(load_file(args.vision),strict=True,assign=True)
    v=plan['vision']
    tower=SimpleNamespace(vision=vit.eval().requires_grad_(False).to('mps',torch.bfloat16),
            paired=True, target_wh=v['target_wh'], processor=Qwen3VLVideoProcessor(
            size={'shortest_edge':v['min_pixels'],'longest_edge':v['max_pixels']}))
    feats=[]
    for i,e in enumerate(events):
        f=FrozenQwen.encode(tower,e,2).cpu()
        assert torch.isfinite(f).all() and f.size(0)==e.end-e.start
        feats.append(f)
        if i%8==7:
            print('ViT',i+1,flush=True)
    del tower,vit
    torch.mps.empty_cache()
    torch.save(feats,out/'vit.pt')

def layers(args,plan,events,rows,out):
    feats=cpu(out/'vit.pt')
    assert len(feats)==len(events)
    cached=torch.stack([cpu(prefix_file(args.run/'test_prefixes',key(e))) for e in events])
    results=[]
    checkpoints=[('init',None)]
    for name in ('epoch-001.pt','epoch-001-cpu.pt'):
        if (args.run/name).exists():
            checkpoints.append(('epoch1',name))
            break
    checkpoints.append(('final','latest.pt'))
    for label,file in checkpoints:
        torch.manual_seed(plan['training']['seed'])
        if file:
            st=cpu(args.run/file)
            assert st['step']==(plan['updates_per_epoch'] if label=='epoch1' else plan['updates']) and st['plan']==plan
            model=Stage1('A',plan['block'],**encoder_checkpoint_options(st))
            model.load_state_dict(st['model'],strict=True,assign=True)
            del st
        else:
            model=Stage1('A',plan['block'],temporal_pe=plan['memory']['positions']!='none',
                         visual_layernorm=plan.get('visual_layernorm',False))
            model.encoder.init_internvideo2(args.init)
        model.eval().requires_grad_(False).to('mps')
        traces,zeros=[],[]
        for f in feats:
            features=f.to('mps')
            traces.append(trace(model,features))
            if label=='final':
                zeros.append(trace(model,torch.zeros_like(features)))
        for layer in traces[0]:
            x=torch.stack([t[layer] for t in traces])
            d=dict(checkpoint=label,layer=layer,**stats(x,rows),duration_eta2=length_share(x,rows))
            if zeros:
                zero=torch.stack([t[layer] for t in zeros])
                d['zero_relative_l2']=float(((x-zero).square().mean()/x.square().mean()).sqrt())
            results.append(d)
        print(label,results[-1],flush=True)
        if label=='final':
            # Reproduce original padded batches exactly, including their ordering.
            token_lengths={key(e):r['targets'] for e,r in zip(events,rows)}
            order={key(e):i for i,e in enumerate(events)}
            matched,zeroes=torch.empty_like(cached),torch.empty_like(cached)
            for batch in eval_batches(events,2,token_lengths):
                idx=[order[key(e)] for e in batch]
                inputs=[feats[j].to('mps') for j in idx]
                for data,dest in [(inputs,matched),([torch.zeros_like(f) for f in inputs],zeroes)]:
                    z=model.encoder.batch(data) if len(data)>1 else model.encoder(data[0])[None]
                    dest[idx]=model.caption(z).bfloat16().cpu()
            err=(cached.float()-matched.float()).flatten(1).norm(dim=1)/cached.float().flatten(1).norm(dim=1)
            print('max prefix relative error',float(err.max()),flush=True)
            assert err.max()<.01
            torch.save(dict(real=cached,zero_visual=zeroes,error=err),out/'prefixes.pt')
            torch.save(torch.stack([t['12.out'] for t in traces]),out/'qformer.pt')
        del traces,zeros,model
        torch.mps.empty_cache()
    table(out/'layers.csv',results)

@torch.no_grad()
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ['run','data','qwen','vision','init']:
        parser.add_argument('--'+name,required=True,type=Path)
    parser.add_argument('stage', choices=['extract','layers','score','decoder'])
    args=parser.parse_args()
    torch.set_num_threads(4)
    torch.mps.set_per_process_memory_fraction(1.)
    plan=json.loads((args.run/'plan.json').read_text())
    out=args.run/'diagnostics'
    out.mkdir(exist_ok=True)
    events=dataset(args.data,plan['video_ids'])['test']
    rows=read(args.run/'test.jsonl')
    assert len(rows)==len(events)==48 and plan['arm']=='A'
    for e,r in zip(events,rows,strict=True):
        assert (key(e),e.caption,e.start,e.end)==(r['event'],r['gt_caption'],r['start'],r['end'])
    if args.stage=='extract':
        assert digest(args.vision)==plan['cached_vision_sha256']
        extract(args,plan,events,rows,out)
    elif args.stage=='layers':
        assert digest(args.init)==plan['internvideo2_sha256']
        layers(args,plan,events,rows,out)
    elif args.stage=='score':
        score(args,plan,events,rows,out)
    else:
        decoder(args,plan,events,rows,out)


def mappings(rows):
    # Reuse the earlier paired swaps, seed 31; 17 cross-video pairs and 7 same-video pairs.
    rng=random.Random(31)
    names=list(dict.fromkeys(r['video'] for r in rows))
    a,b=[[i for i,r in enumerate(rows) if r['video']==name] for name in names]
    assert (len(a),len(b))==(31,17)
    rng.shuffle(a)
    rng.shuffle(b)
    pairs=list(zip(a[:len(b)],b))+list(zip(a[len(b)::2],a[len(b)+1::2]))
    perm={x:y for l,r in pairs for x,y in [(l,r),(r,l)]}
    assert sorted(perm)==sorted(perm.values())==list(range(48))
    same={x:y for group in (a,b) for x,y in zip(group,group[1:]+group[:1])}
    # Explicit cross-video control. Reuse allowed, select the closest duration.
    duration=[r['end']-r['start'] for r in rows]
    cross={}
    for i,r in enumerate(rows):
        choices=[j for j,s in enumerate(rows) if r['video']!=s['video']]
        gap=min(abs(duration[j]-duration[i]) for j in choices)
        cross[i]=rng.choice([j for j in choices if abs(duration[j]-duration[i])==gap])
    return {'shuffled':perm,'same_video':same,'cross_video':cross}

def lm(args,plan):
    return FrozenQwen(args.qwen,'mps',torch.bfloat16,plan['memory']['prompt'],
                      args.vision,load_vision=False).eval()

def score(args,plan,events,rows,out):
    f=lm(args,plan)
    data=cpu(out/'prefixes.pt')
    x=data['real']
    maps=mappings(rows)
    conditions={'real':x, 'zero_visual':data['zero_visual'], 'zero_prefix':torch.zeros_like(x)}
    for name,p in maps.items():
        assert all(i!=j for i,j in p.items())
        conditions[name]=x[[p[i] for i in range(len(x))]]
    conditions['mean_prefix']=x.float().mean(0,keepdim=True).bfloat16().expand_as(x)
    tokens={key(e):len(f.ids(e.caption))+len(f.before)+len(f.after)+32 for e in events}
    batches=list(eval_batches(events,2,tokens))
    order={key(e):i for i,e in enumerate(events)}
    recs=[dict(event=r['event'],video=r['video'],start=r['start'],end=r['end'],targets=r['targets'],
               reference=r['ntp_loss'],**{name+'_source':rows[p[i]]['event'] for name,p in maps.items()})
          for i,r in enumerate(rows)]
    for name,bank in conditions.items():
        for batch in batches:
            idx=[order[key(e)] for e in batch]
            scores=f.batch_caption_loss(bank[idx],[e.caption for e in batch]).tolist()
            for j,value in zip(idx,scores,strict=True):
                assert np.isfinite(value)
                recs[j][name]=value
        if name=='real':
            err=max(abs(r[name]-r['reference']) for r in recs)
            print('max normal deviation',err,flush=True)
            assert err<.01
        for r in recs:
            if name!='real':
                r[name+'_delta']=r[name]-r['real']
        table(out/'controls.csv',recs)
        print(name,np.mean([r[name] for r in recs]),flush=True)
        torch.mps.empty_cache()
    groups={'all':recs,**{uid:[r for r in recs if r['video']==uid] for uid in plan_names(rows)}}
    for v in ['cross','same']:
        groups['shuffled_'+v]=[r for r in recs if (r['event'].split('/')[0]==r['shuffled_source'].split('/')[0])==(v=='same')]
    groups['cross_equal_duration']=[r for r in recs if (r['end']-r['start'])==(
        recs[order[r['cross_video_source']]]['end']-recs[order[r['cross_video_source']]]['start'])]
    summary=[]
    for group,subset in groups.items():
        for name in conditions:
            diff=np.array([r[name]-r['real'] for r in subset])
            summary.append(dict(group=group,condition=name,n=len(subset),event_mean=np.mean([r[name] for r in subset]),
                       token_mean=np.average([r[name] for r in subset],weights=[r['targets'] for r in subset]),
                       delta=diff.mean(),mean_abs_delta=abs(diff).mean(),median_delta=np.median(diff),
                       higher=int((diff>0).sum()),lower=int((diff<0).sum())))
    table(out/'ntp_summary.csv',summary)

def plan_names(rows):
    return list(dict.fromkeys(r['video'] for r in rows))


def length_share(x,rows):
    # Descriptive, not cross-validated. Includes any correlations of duration with video/topic.
    t=torch.tensor([r['end']-r['start'] for r in rows])
    x=x.double().flatten(1)
    ss=((x-x.mean(0))**2).sum()
    within=sum(((x[t==s]-x[t==s].mean(0))**2).sum() for s in t.unique())
    return float(1-within/ss)

def probe_repr(x,rows):
    # Discriminate the source video after fixing duration, without training a probe.
    # Among 5 s events, compare each anchor to all distinct same/other-source events.
    a=F.normalize(x.double().flatten(1),dim=-1)
    d=stats(x,rows)
    d['duration_eta2']=length_share(x,rows)
    ids=[i for i,r in enumerate(rows) if r['end']-r['start']==5]
    scores=a@a.T
    ranks=[]
    for i in ids:
        same=[j for j in ids if j!=i and rows[j]['video']==rows[i]['video']]
        other=[j for j in ids if rows[j]['video']!=rows[i]['video']]
        gaps=scores[i,same,None]-scores[i,other][None,:]
        ranks.append(float((gaps.gt(0).double()+.5*gaps.eq(0).double()).mean()))
    d['same_video_rank_5s']=np.mean(ranks)
    return d

def pe_probe(args,plan,events,rows,out):
    from compressor import position
    state=cpu(args.run/'latest.pt')
    assert state['step']==plan['updates'] and state['plan']==plan
    encoder_options=encoder_checkpoint_options(state)
    if not encoder_options['temporal_pe']:
        raise ValueError('PE scaling probes require an encoder trained with PE')
    model=Stage1('A',plan['block'],**encoder_options)
    model.load_state_dict(state['model'],strict=True,assign=True)
    del state
    model.eval().requires_grad_(False).to('mps')
    enc=model.encoder
    feats=cpu(out/'vit.pt')
    records=[]
    prefix={}
    for scale in [1.,.1,0.]:
        hook=enc.time.register_forward_hook(lambda m,a,y:scale*y)
        storage=collections.defaultdict(list)
        for f in feats:
            features=f.to('mps')
            adapted=enc.adapter(features.float())
            visual=enc.vision_layernorm(adapted)
            # Use the same time branch and scale hook as the Q-Former input.
            times=enc.time(position(torch.arange(len(f),device=features.device),visual.size(-1)))
            for l,y in trace(model,features).items():
                if l in ('vit','adapter','temporal','01.update','01.cross','01.out','03.out',
                         '05.out','07.out','09.out','11.out','12.out','projector','prefix'):
                    storage[l].append(y)
            storage['rms'].append([float(t.square().mean().sqrt()) for t in (adapted,visual,times)])
        hook.remove()
        rms=np.mean(storage.pop('rms'),axis=0)
        for l,bank in storage.items():
            x=torch.stack(bank)
            if l=='prefix':
                prefix[scale]=x.bfloat16()
            records.append(dict(scale=scale,layer=l,adapter_token_rms=rms[0],
                                visual_token_rms=rms[1],time_token_rms=rms[2],
                                **probe_repr(x,rows)))
        print('PE',scale,records[-1],flush=True)
    table(out/'pe_layers.csv',records)
    # Keep every patch and its multiplicity fixed. Only change the PE pattern.
    # 30 is divisible by both 5 and 6, so each timestamp has uniform weight.
    ids=[next(i for i,r in enumerate(rows) if r['video']==v and r['end']-r['start']==5)
         for v in plan_names(rows)]
    probes=[]
    for i in [*ids,None]:
        frame=feats[i][0] if i is not None else torch.zeros_like(feats[0][0])
        frames=frame.to('mps')[None].expand(30,-1,-1,-1).contiguous()
        for n in (5,6):
            def cycle(m,a,y):
                return y[:n].repeat(30//n,1)
            handle=enc.time.register_forward_hook(cycle)
            z=model.caption(enc(frames)).bfloat16().cpu()
            handle.remove()
            probes.append((rows[i]['event'] if i is not None else 'zero',n,z))
    torch.save(probes,out/'duration_probes.pt')
    del model,enc,features
    torch.mps.empty_cache()
    return prefix

def decoder(args,plan,events,rows,out):
    variants=pe_probe(args,plan,events,rows,out)
    f=lm(args,plan)
    data=cpu(out/'prefixes.pt')
    x=data['real']
    from generation import generate_captions
    probes=cpu(out/'duration_probes.pt')
    sentences=generate_captions(f,torch.stack([z for k,n,z in probes]),max_new_tokens=24)
    table(out/'duration_probes.csv',[dict(event=k,pe_period=n,**s)
        for (k,n,z),s in zip(probes,sentences,strict=True)])
    print('Duration probes:',[s['generated_caption'] for s in sentences],flush=True)
    batches=list(eval_batches(events,2,{key(e):r['targets'] for e,r in zip(events,rows)}))
    order={key(e):i for i,e in enumerate(events)}
    record=[dict(event=r['event'],real=r['ntp_loss']) for r in rows]
    perm=mappings(rows)['shuffled']
    print('PE scale 1 vs test max relative deviation',
          float((variants[1.].float()-x.float()).flatten(1).norm(dim=1).div(x.float().flatten(1).norm(dim=1)).max()))
    for scale in [.1,0.]:
        for cond in ('real','shuffled'):
            name=f'pe_{scale}_{cond}'
            for batch in batches:
                idx=[order[key(e)] for e in batch]
                src=idx if cond=='real' else [perm[i] for i in idx]
                scores=f.batch_caption_loss(variants[scale][src],[e.caption for e in batch]).tolist()
                for i,s in zip(idx,scores):
                    record[i][name]=s
            print('PE NTP',name,np.mean([r[name] for r in record]),flush=True)
            table(out/'pe_ntp.csv',record)

    # Same prompt for every row, no target tokens. Trace the position predicting the first word.
    activations=collections.defaultdict(list)
    handles=[]
    for i,layer in enumerate(f.text.layers,1):
        def observe(m,a,y,i=i):
            activations[i].append(y[:,-1].float().cpu())
        handles.append(layer.register_forward_hook(observe))
    embed=f.text.embed_tokens
    probs=[]
    for batch in x.split(4):
        inp=torch.cat([embed(f.before).expand(len(batch),-1,-1),batch.to('mps'),
                       embed(f.after).expand(len(batch),-1,-1)],dim=1)
        h=f.text(inputs_embeds=inp,use_cache=False).last_hidden_state[:,-1]
        activations['norm'].append(h.float().cpu())
        probs.append(F.linear(h,f.head.weight).float().softmax(-1).cpu())
    for handle in handles:
        handle.remove()
    result=[dict(layer=i,**probe_repr(torch.cat(a),rows)) for i,a in activations.items()]
    table(out/'llm_layers.csv',result)
    p=torch.cat(probs)
    i,j=torch.triu_indices(len(rows),len(rows),1)
    tv=torch.cat([.5*(p[a]-p[b]).abs().sum(1) for a,b in zip(i.split(12),j.split(12))])
    t=torch.tensor([r['end']-r['start'] for r in rows])
    same=t[i]==t[j]
    cross=torch.tensor([rows[a]['video']!=rows[b]['video'] for a,b in zip(i,j)])
    summary={name:dict(n=int(mask.sum()),mean_tv=float(tv[mask].mean())) for name,mask in
            [('all',i>=0),('equal_duration',same),('equal_duration_cross_video',same&cross),
             ('different_duration',~same)]}
    summary['first_token']=dict(collections.Counter(f.tokenizer.decode([i]) for i in p.argmax(1).tolist()))
    print(summary,flush=True)
    (out/'first_token.json').write_text(json.dumps(summary,indent=2))

if __name__=='__main__':
    main()

#!/usr/bin/env python3
"""Process-isolated independent renderer/head cold-plug test."""
from __future__ import annotations
import argparse, hashlib, json, random
from pathlib import Path
import torch
import torch.nn.functional as F
import experiment as base

def fingerprint(state):
    h=hashlib.sha256()
    for k in sorted(state):
        t=state[k].detach().cpu().contiguous(); h.update(k.encode()); h.update(str(t.dtype).encode()); h.update(str(tuple(t.shape)).encode()); h.update(t.numpy().tobytes())
    return h.hexdigest()

def load(p):
    try: return torch.load(p,map_location='cpu',weights_only=True)
    except TypeError: return torch.load(p,map_location='cpu')

def export_spec(args):
    ck=load(args.checkpoint)
    if ck.get('regime')!='abi': raise SystemExit('Expected ABI checkpoint')
    c=ck['config']; spec={'schema_version':1,'abi':{k:v.detach().cpu() for k,v in ck['abi'].items()},'abi_fingerprint':fingerprint(ck['abi']),'config':{'modulus':int(c['modulus']),'max_steps':int(c['max_steps']),'train_n':int(c['train_n']),'batch_size':int(c['batch_size']),'steps':int(c['abi_head_steps']),'lr':float(c['lr']),'weight_decay':float(c['weight_decay']),'grad_clip':float(c['grad_clip'])}}
    args.out.parent.mkdir(parents=True,exist_ok=True); torch.save(spec,args.out); print(f'Wrote ABI-only head spec: {args.out}'); print(f"ABI fingerprint: {spec['abi_fingerprint']}")

def train(args):
    spec=load(args.spec)
    if any(k in spec for k in ('frontends','reasoners','heads')): raise SystemExit('Refusing to train: historical state leaked into spec')
    if fingerprint(spec['abi'])!=spec['abi_fingerprint']: raise SystemExit('ABI fingerprint mismatch')
    device=torch.device(args.device)
    if device.type=='cuda' and not torch.cuda.is_available(): raise SystemExit('CUDA unavailable')
    c=spec['config']; base.seed_everything(args.seed); amp,dtype,scaler_enabled=base.choose_amp(device,args.amp)
    abi=base.FrozenABI(int(spec['abi']['answer_codebook'].shape[1]),int(c['modulus']),int(c['max_steps'])+1).to(device); abi.load_state_dict(spec['abi']); abi.eval()
    rng=random.Random(args.seed+11003); answers=torch.tensor([rng.randrange(int(c['modulus'])) for _ in range(int(c['train_n']))],device=device)
    head=base.RendererHead(abi.d_abi,int(c['modulus'])).to(device); opt=torch.optim.AdamW(head.parameters(),lr=float(c['lr']),weight_decay=float(c['weight_decay'])); scaler=torch.amp.GradScaler('cuda',enabled=scaler_enabled)
    steps=args.steps if args.steps is not None else int(c['steps']); bs=int(c['batch_size']); params=list(head.parameters())
    print(json.dumps({'seed':args.seed,'steps':steps,'batch_size':bs,'device':str(device),'amp_dtype':str(dtype) if amp else 'off','params':base.count_params(head)},indent=2))
    head.train()
    for step in range(1,steps+1):
        idx=torch.randint(answers.numel(),(bs,),device=device); y=answers[idx]; target=abi.answer(y); noisy=F.normalize(target+0.03*torch.randn_like(target),dim=-1)
        with base.autocast_ctx(device,amp,dtype): loss=F.cross_entropy(head(noisy).float(),y)
        base.train_step(loss,opt,params,scaler,float(c['grad_clip']))
        if base.log_every(step,steps): print(f'[head] step {step}/{steps} loss={loss.item():.4f}')
    out={'schema_version':1,'abi_fingerprint':spec['abi_fingerprint'],'model':{'d_abi':abi.d_abi,'modulus':int(c['modulus'])},'training':{'seed':args.seed,'train_n':int(c['train_n']),'batch_size':bs,'steps':steps,'lr':float(c['lr']),'weight_decay':float(c['weight_decay']),'grad_clip':float(c['grad_clip']),'final_loss':float(loss.item())},'state_dict':{k:v.detach().cpu() for k,v in head.state_dict().items()}}
    args.out.parent.mkdir(parents=True,exist_ok=True); torch.save(out,args.out); print(f'Wrote independently trained head: {args.out}')

@torch.no_grad()
def evaluate(args):
    ck=load(args.checkpoint); new=load(args.head); fp=fingerprint(ck['abi'])
    if new['abi_fingerprint']!=fp: raise SystemExit('ABI fingerprint mismatch')
    c=ck['config']; device=torch.device(args.device)
    if device.type=='cuda' and not torch.cuda.is_available(): raise SystemExit('CUDA unavailable')
    amp,dtype,_=base.choose_amp(device,args.amp); stoi,_=base.build_vocab(int(c['modulus']))
    data=base.make_dataset(args.eval_n or int(c['eval_n']),seed=args.eval_seed if args.eval_seed is not None else int(c['seed'])+29,stoi=stoi,modulus=int(c['modulus']),max_steps=int(c['max_steps']),min_steps=int(c['min_steps']),max_seq_len=int(c['max_seq_len'])).to(device)
    abi=base.FrozenABI(int(c['d_abi']),int(c['modulus']),1+int(c['max_steps'])).to(device); abi.load_state_dict(ck['abi']); abi.eval()
    fronts,reasons,old_heads=base.make_module_banks(base.Config(**c),len(stoi),device)
    for i in range(2): fronts[i].load_state_dict(ck['frontends'][i]); reasons[i].load_state_dict(ck['reasoners'][i]); fronts[i].eval(); reasons[i].eval()
    head=base.RendererHead(int(c['d_abi']),int(c['modulus'])).to(device); head.load_state_dict(new['state_dict']); head.eval()
    exact=0
    for start in range(0,data.n,int(c['batch_size'])):
        sl=slice(start,min(start+int(c['batch_size']),data.n)); exact+=int((head(abi.answer(data.answers[sl])).argmax(-1)==data.answers[sl]).sum())
    combos=[]
    for i,f in enumerate(fronts):
        for j,r in enumerate(reasons):
            acc=base.eval_combo(f,r,head,data,int(c['batch_size']),device,amp,dtype); combos.append({'frontend':i,'reasoner':j,'accuracy':acc}); print(f'[head coldplug] E{i} R{j} H_new: {acc:.4f}')
    result={'test':'independent_head_coldplug','checkpoint':str(args.checkpoint),'head_checkpoint':str(args.head),'abi_fingerprint':fp,'eval_n':data.n,'exact_abi_accuracy':exact/data.n,'combinations':combos,'coldplug_mean':sum(x['accuracy'] for x in combos)/len(combos),'coldplug_std':float(torch.tensor([x['accuracy'] for x in combos]).std(unbiased=False))}
    result['delta_from_exact_abi']=result['exact_abi_accuracy']-result['coldplug_mean']; result['worst_combo_delta']=result['exact_abi_accuracy']-min(x['accuracy'] for x in combos)
    args.out.parent.mkdir(parents=True,exist_ok=True); args.out.write_text(json.dumps(result,indent=2)); print(json.dumps(result,indent=2))

def main():
    ap=argparse.ArgumentParser(); sub=ap.add_subparsers(dest='cmd',required=True)
    p=sub.add_parser('export-spec'); p.add_argument('--checkpoint',type=Path,required=True); p.add_argument('--out',type=Path,required=True)
    p=sub.add_parser('train'); p.add_argument('--spec',type=Path,required=True); p.add_argument('--out',type=Path,required=True); p.add_argument('--seed',type=int,default=57007); p.add_argument('--steps',type=int); p.add_argument('--device',default='cuda'); p.add_argument('--amp',choices=['auto','bf16','fp16','off'],default='auto')
    p=sub.add_parser('eval'); p.add_argument('--checkpoint',type=Path,required=True); p.add_argument('--head',type=Path,required=True); p.add_argument('--out',type=Path,required=True); p.add_argument('--eval-n',type=int); p.add_argument('--eval-seed',type=int); p.add_argument('--device',default='cuda'); p.add_argument('--amp',choices=['auto','bf16','fp16','off'],default='auto')
    a=ap.parse_args(); export_spec(a) if a.cmd=='export-spec' else train(a) if a.cmd=='train' else evaluate(a)
if __name__=='__main__': main()

"""Train/evaluate a left-to-right calculator frontend against a frozen ABI."""
from __future__ import annotations
import argparse, json, random
from pathlib import Path
import torch
import torch.nn.functional as F
import sys
PROJECT_ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "latent_abi_experiment"))
import experiment as base

OPS={'+':1,'-':2,'*':3}

def vocab():
    tokens=['<pad>','<unk>']+[str(i) for i in range(16)]+['+','-','*']
    return {x:i for i,x in enumerate(tokens)},tokens

def make_data(n,seed,max_steps):
    rng=random.Random(seed); stoi,_=vocab(); rows=[]; masks=[]; op_rows=[]; val_rows=[]; answers=[]
    for _ in range(n):
        start=rng.randrange(16); length=rng.randint(2,max_steps); ops=[(rng.choice([1,2,3]),rng.randrange(16)) for _ in range(length)]
        pieces=[str(start)];
        for op,value in ops: pieces += [{1:'+',2:'-',3:'*'}[op],str(value)]
        ids=[stoi[x] for x in pieces]; rows.append(ids+[0]*(2*max_steps+1-len(ids))); masks.append([False]*len(ids)+[True]*(2*max_steps+1-len(ids)))
        ro=[base.SET_OP]+[op for op,_ in ops]; rv=[start]+[v for _,v in ops]
        while len(ro)<1+max_steps: ro.append(base.PAD_OP); rv.append(0)
        state=start
        for op,value in ops:
            state={1:(state+value)%16,2:(state-value)%16,3:(state*value)%16}[op]
        op_rows.append(ro); val_rows.append(rv); answers.append(state)
    return (torch.tensor(rows),torch.tensor(masks),torch.tensor(op_rows),torch.tensor(val_rows),torch.tensor(answers))

def main():
    p=argparse.ArgumentParser(); p.add_argument('--abi',type=Path,required=True); p.add_argument('--reasoner',type=Path,required=True); p.add_argument('--head',type=Path,required=True); p.add_argument('--out',type=Path,required=True); p.add_argument('--save-model',type=Path); p.add_argument('--seed',type=int,default=77007); p.add_argument('--steps',type=int,default=3500); p.add_argument('--device',default='cuda'); args=p.parse_args()
    dev=torch.device(args.device); assert dev.type!='cuda' or torch.cuda.is_available()
    ck=torch.load(args.abi,map_location='cpu',weights_only=True); c=ck['config']; stoi,_=vocab(); abi=base.FrozenABI(256,16,6).to(dev); abi.load_state_dict(ck['abi']); abi.eval()
    train=make_data(100000,args.seed+11,c['max_steps']); test=make_data(10000,36,c['max_steps']); train=tuple(x.to(dev) for x in train); test=tuple(x.to(dev) for x in test)
    model=base.LanguageFrontend(len(stoi),2*c['max_steps']+1,1+c['max_steps'],256,d_model=c['frontend_d_model']).to(dev); opt=torch.optim.AdamW(model.parameters(),lr=c['lr'],weight_decay=c['weight_decay']); scaler=torch.amp.GradScaler('cuda',enabled=False)
    for step in range(args.steps):
        idx=torch.randint(train[4].shape[0],(c['batch_size'],),device=dev); target=abi.program(train[2][idx],train[3][idx])
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=dev.type=='cuda' and torch.cuda.is_bf16_supported()): loss=(1-(model(train[0][idx],train[1][idx]).float()*target).sum(-1)).mean()
        base.train_step(loss,opt,list(model.parameters()),scaler,c['grad_clip'])
    model.eval(); correct=0; cos=0.0
    if args.save_model:
        args.save_model.parent.mkdir(parents=True,exist_ok=True)
        torch.save({'schema_version':1,'abi_fingerprint':None,'model':{'d_model':c['frontend_d_model'],'max_seq_len':2*c['max_steps']+1,'n_slots':1+c['max_steps'],'vocab':stoi,'semantics':'strict left-to-right'},'training':{'seed':args.seed,'steps':args.steps},'state_dict':model.state_dict()},args.save_model)
    rck=torch.load(args.reasoner,map_location='cpu',weights_only=True); hck=torch.load(args.head,map_location='cpu',weights_only=True)
    from abi_framework.arithmetic import CanonicalGRU
    reasoner=CanonicalGRU(256).to(dev); reasoner.load_state_dict(rck['state_dict']); reasoner.eval(); head=base.RendererHead(256,16).to(dev); head.load_state_dict(hck['state_dict']); head.eval()
    with torch.no_grad():
      for start in range(0,test[4].shape[0],c['batch_size']):
        sl=slice(start,min(start+c['batch_size'],test[4].shape[0])); slots=model(test[0][sl],test[1][sl]); cos+=float((slots.float()*abi.program(test[2][sl],test[3][sl])).sum(-1).mean(-1).sum()); pred=head(reasoner(slots)).argmax(-1); correct+=int((pred==test[4][sl]).sum())
    result={'test':'calculator_frontend_left_to_right','seed':args.seed,'steps':args.steps,'accuracy':correct/test[4].shape[0],'abi_cosine':cos/test[4].shape[0],'semantics':'strict left-to-right'}; args.out.parent.mkdir(parents=True,exist_ok=True); args.out.write_text(json.dumps(result,indent=2)); print(json.dumps(result,indent=2))
if __name__=='__main__': main()

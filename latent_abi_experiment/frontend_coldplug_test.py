#!/usr/bin/env python3
"""Process-isolated independent language frontend cold-plug test."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

import torch
import torch.nn.functional as F

import experiment as base


def abi_fingerprint(state):
    h = hashlib.sha256()
    for key in sorted(state):
        t = state[key].detach().cpu().contiguous()
        h.update(key.encode()); h.update(str(t.dtype).encode()); h.update(str(tuple(t.shape)).encode())
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def load(path: Path):
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")


def export_spec(checkpoint: Path, out: Path) -> None:
    ckpt = load(checkpoint)
    if ckpt.get("regime") != "abi":
        raise SystemExit(f"Expected ABI checkpoint, got regime={ckpt.get('regime')!r}")
    cfg = ckpt["config"]
    spec = {
        "schema_version": 1,
        "abi": {k: v.detach().cpu() for k, v in ckpt["abi"].items()},
        "abi_fingerprint": abi_fingerprint(ckpt["abi"]),
        "config": {
            "modulus": int(cfg["modulus"]), "min_steps": int(cfg["min_steps"]),
            "max_steps": int(cfg["max_steps"]), "max_seq_len": int(cfg["max_seq_len"]),
            "frontend_d_model": int(cfg["frontend_d_model"]),
            "train_n": int(cfg["train_n"]), "batch_size": int(cfg["batch_size"]),
            "steps": int(cfg["abi_frontend_steps"]), "lr": float(cfg["lr"]),
            "weight_decay": float(cfg["weight_decay"]), "grad_clip": float(cfg["grad_clip"]),
        },
        "stoi": base.build_vocab(int(cfg["modulus"]))[0],
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(spec, out)
    print(f"Wrote ABI-only frontend spec: {out}")
    print(f"ABI fingerprint: {spec['abi_fingerprint']}")
    print(f"Top-level keys: {sorted(spec)}")


def make_abi(spec, device):
    c = spec["config"]
    abi = base.FrozenABI(int(spec["abi"]["op_code"].shape[1]), int(c["modulus"]), 1 + int(c["max_steps"]))
    abi.load_state_dict(spec["abi"])
    return abi.to(device).eval()


def train(args) -> None:
    spec = load(args.spec)
    if any(k in spec for k in ("frontends", "reasoners", "heads")):
        raise SystemExit("Refusing to train: frontend spec contains historical module state")
    if abi_fingerprint(spec["abi"]) != spec["abi_fingerprint"]:
        raise SystemExit("ABI specification fingerprint mismatch")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but unavailable")
    c = spec["config"]
    seed = args.seed
    base.seed_everything(seed)
    amp, amp_dtype, scaler_enabled = base.choose_amp(device, args.amp)
    abi = make_abi(spec, device)
    stoi = spec["stoi"]
    data = base.make_dataset(int(c["train_n"]), seed=seed + 11003, stoi=stoi,
                             modulus=int(c["modulus"]), max_steps=int(c["max_steps"]),
                             min_steps=int(c["min_steps"]), max_seq_len=int(c["max_seq_len"])).to(device)
    torch.manual_seed(seed + 22003)
    frontend = base.LanguageFrontend(len(stoi), int(c["max_seq_len"]), 1 + int(c["max_steps"]),
                                     abi.d_abi, d_model=int(c["frontend_d_model"])).to(device)
    opt = torch.optim.AdamW(frontend.parameters(), lr=float(c["lr"]), weight_decay=float(c["weight_decay"]))
    scaler = torch.amp.GradScaler("cuda", enabled=scaler_enabled)
    steps = args.steps if args.steps is not None else int(c["steps"])
    batch_size = args.batch_size if args.batch_size is not None else int(c["batch_size"])
    print(json.dumps({"abi_fingerprint": spec["abi_fingerprint"], "seed": seed,
                      "steps": steps, "batch_size": batch_size, "device": str(device),
                      "amp_dtype": str(amp_dtype) if amp else "off",
                      "params": base.count_params(frontend)}, indent=2))
    frontend.train()
    for step in range(1, steps + 1):
        b = base.random_batch(data, batch_size)
        target = abi.program(b.op_ids, b.value_ids)
        with base.autocast_ctx(device, amp, amp_dtype):
            loss = base.cosine_loss(frontend(b.tokens, b.pad_mask), target)
        base.train_step(loss, opt, list(frontend.parameters()), scaler, float(c["grad_clip"]))
        if base.log_every(step, steps):
            print(f"[frontend] step {step:5d}/{steps} loss={loss.item():.4f}")
    out = {"schema_version": 1, "abi_fingerprint": spec["abi_fingerprint"],
           "model": {"d_model": int(c["frontend_d_model"]), "max_seq_len": int(c["max_seq_len"]),
                     "n_slots": 1 + int(c["max_steps"])},
           "training": {"seed": seed, "train_n": int(c["train_n"]), "batch_size": batch_size,
                        "steps": steps, "final_loss": float(loss.item())},
           "state_dict": {k: v.detach().cpu() for k, v in frontend.state_dict().items()}}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, args.out)
    print(f"Wrote independently trained frontend: {args.out}")


@torch.no_grad()
def evaluate(args) -> None:
    ckpt = load(args.checkpoint)
    new = load(args.frontend)
    if new["abi_fingerprint"] != abi_fingerprint(ckpt["abi"]):
        raise SystemExit("Frontend/checkpoint ABI fingerprint mismatch")
    cfg = ckpt["config"]
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but unavailable")
    amp, amp_dtype, _ = base.choose_amp(device, args.amp)
    stoi, _ = base.build_vocab(int(cfg["modulus"]))
    data = base.make_dataset(args.eval_n or int(cfg["eval_n"]), seed=args.eval_seed if args.eval_seed is not None else int(cfg["seed"])+29,
                             stoi=stoi, modulus=int(cfg["modulus"]), max_steps=int(cfg["max_steps"]),
                             min_steps=int(cfg["min_steps"]), max_seq_len=int(cfg["max_seq_len"])).to(device)
    abi = base.FrozenABI(int(cfg["d_abi"]), int(cfg["modulus"]), 1 + int(cfg["max_steps"])).to(device)
    abi.load_state_dict(ckpt["abi"]); abi.eval()
    frontend = base.LanguageFrontend(len(stoi), int(cfg["max_seq_len"]), 1 + int(cfg["max_steps"]), int(cfg["d_abi"]), d_model=int(cfg["frontend_d_model"])).to(device)
    frontend.load_state_dict(new["state_dict"]); frontend.eval()
    reasons, heads = [], []
    for rs, hs in zip(ckpt["reasoners"], ckpt["heads"]):
        r = base.Reasoner(int(cfg["d_abi"]), kind="deep" if len(ckpt["reasoners"]) == 2 and len(rs) else "deep")
        # Historical variant 1 is recurrent; infer from parameter-free checkpoint config is unavailable,
        # so construct according to bank index used by experiment.py.
        if len(reasons) == 1:
            r = base.Reasoner(int(cfg["d_abi"]), kind="recurrent")
        r.load_state_dict(rs); reasons.append(r.to(device).eval())
        h = base.RendererHead(int(cfg["d_abi"]), int(cfg["modulus"])); h.load_state_dict(hs); heads.append(h.to(device).eval())
    combos=[]
    for i,r in enumerate(reasons):
        for k,h in enumerate(heads):
            acc=base.eval_combo(frontend,r,h,data,int(cfg["batch_size"]),device,amp,amp_dtype)
            combos.append({"reasoner":i,"head":k,"accuracy":acc}); print(f"[frontend coldplug] E_new R{i} H{k}: {acc:.4f}")
    canonical=[]
    for i,r in enumerate(reasons):
        for k,h in enumerate(heads):
            correct=0
            for start in range(0,data.n,int(cfg["batch_size"])):
                sl=slice(start,min(start+int(cfg["batch_size"]),data.n)); z=r(abi.program(data.op_ids[sl],data.value_ids[sl])); pred=h(z).argmax(-1); correct += int((pred==data.answers[sl]).sum())
            canonical.append({"reasoner":i,"head":k,"accuracy":correct/data.n})
    cos=base.eval_frontend_abi_cosine(frontend,abi,data,int(cfg["batch_size"]),device,amp,amp_dtype)
    result={"checkpoint":str(args.checkpoint),"frontend_checkpoint":str(args.frontend),"abi_fingerprint":abi_fingerprint(ckpt["abi"]),"eval_n":data.n,"frontend_abi_cosine":cos,"coldplug_combinations":combos,"canonical_abi_combinations":canonical}
    result["coldplug_mean"]=sum(x["accuracy"] for x in combos)/len(combos)
    result["canonical_mean"]=sum(x["accuracy"] for x in canonical)/len(canonical)
    result["frontend_coldplug_delta"]=result["canonical_mean"]-result["coldplug_mean"]
    result["worst_combo_delta"]=max(x["accuracy"]-y["accuracy"] for x,y in zip(canonical,combos))
    args.out.parent.mkdir(parents=True,exist_ok=True); args.out.write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))


def main():
    ap=argparse.ArgumentParser(); sub=ap.add_subparsers(dest="cmd",required=True)
    p=sub.add_parser("export-spec"); p.add_argument("--checkpoint",type=Path,required=True); p.add_argument("--out",type=Path,required=True)
    p=sub.add_parser("train"); p.add_argument("--spec",type=Path,required=True); p.add_argument("--out",type=Path,required=True); p.add_argument("--seed",type=int,default=27007); p.add_argument("--steps",type=int); p.add_argument("--batch-size",type=int); p.add_argument("--device",default="cuda"); p.add_argument("--amp",choices=["auto","bf16","fp16","off"],default="auto")
    p=sub.add_parser("eval"); p.add_argument("--checkpoint",type=Path,required=True); p.add_argument("--frontend",type=Path,required=True); p.add_argument("--out",type=Path,required=True); p.add_argument("--eval-n",type=int); p.add_argument("--eval-seed",type=int); p.add_argument("--device",default="cuda"); p.add_argument("--amp",choices=["auto","bf16","fp16","off"],default="auto")
    a=ap.parse_args(); {"export-spec":export_spec,"train":train,"eval":evaluate}[a.cmd](a if a.cmd != "export-spec" else a.checkpoint, a.out) if False else (export_spec(a.checkpoint,a.out) if a.cmd=="export-spec" else train(a) if a.cmd=="train" else evaluate(a))
if __name__=="__main__": main()

"""Probe information decodability from a frozen reasoner's final vector."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
import sys
ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "latent_abi_experiment"))
import experiment as base
from abi_framework.arithmetic import ArithmeticDomain, make_programs


def labels(op_ids, value_ids, domain):
    n = op_ids.shape[0]
    out = {"answer": None, "start": value_ids[:, 0], "length": (op_ids[:, 1:] != 0).sum(1)}
    state = value_ids[:, 0].clone(); states = [state.clone()]
    for k in range(1, domain.n_slots):
        op, value = op_ids[:, k], value_ids[:, k]
        state = torch.where(op == 1, (state + value) % 16, state)
        state = torch.where(op == 2, (state - value) % 16, state)
        state = torch.where(op == 3, (state * value) % 16, state)
        states.append(state.clone())
    out["answer"] = state
    for k in range(domain.n_slots):
        out[f"state_{k}"] = states[k]
        out[f"operator_{k}"] = op_ids[:, k]
        out[f"literal_{k}"] = value_ids[:, k]
    for op in (1, 2, 3):
        out[f"operator_count_{op}"] = (op_ids[:, 1:] == op).sum(1)
    return out


class MLP(nn.Module):
    def __init__(self, width, classes):
        super().__init__(); self.net = nn.Sequential(nn.Linear(width, 128), nn.GELU(), nn.Linear(128, classes))
    def forward(self, x): return self.net(x)


def probe(xtr, ytr, xte, yte, mask_tr, mask_te, kind, steps, batch, seed, device):
    torch.manual_seed(seed)
    ytr, yte = ytr.to(device), yte.to(device)
    tr = mask_tr.nonzero(as_tuple=False).flatten(); te = mask_te.nonzero(as_tuple=False).flatten()
    classes = int(torch.max(torch.cat([ytr[tr], yte[te]])).item()) + 1
    model = (nn.Linear(xtr.shape[1], classes) if kind == "linear" else MLP(xtr.shape[1], classes)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    for _ in range(steps):
        idx = tr[torch.randint(tr.numel(), (min(batch, tr.numel()),), device=device)]
        loss = F.cross_entropy(model(xtr[idx]), ytr[idx])
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    with torch.no_grad():
        pred = model(xte[te]).argmax(-1); acc = float((pred == yte[te]).float().mean())
    counts = torch.bincount(yte[te], minlength=classes).float(); chance = float(counts.max() / counts.sum())
    return {"accuracy": acc, "majority_chance": chance, "n_test": int(te.numel()), "classes": classes}


def main():
    p = argparse.ArgumentParser(); p.add_argument("--reasoner", type=Path, default=Path("abi_framework/runs/reasoner256_seed67017.pt")); p.add_argument("--abi", type=Path, default=Path("abi_framework/runs/abi256.pt")); p.add_argument("--out", type=Path, default=Path("abi_framework/runs/reasoner256_probes.json")); p.add_argument("--train-n", type=int, default=50000); p.add_argument("--test-n", type=int, default=10000); p.add_argument("--steps", type=int, default=250); p.add_argument("--device", default="cuda"); args = p.parse_args()
    device = torch.device(args.device)
    ck = torch.load(args.abi, map_location="cpu", weights_only=True); abi = base.FrozenABI(256, 16, 6).to(device).eval(); abi.load_state_dict(ck["abi"])
    reasoner = __import__("abi_framework.arithmetic", fromlist=["CanonicalGRU"]).CanonicalGRU(256).to(device); reasoner.load_state_dict(torch.load(args.reasoner, map_location="cpu", weights_only=True)["state_dict"]); reasoner.eval()
    domain = ArithmeticDomain(); tr = make_programs(domain, args.train_n, 67018); te = make_programs(domain, args.test_n, 36)
    with torch.no_grad():
        xtr = reasoner(abi.program(tr[0].to(device), tr[1].to(device))).float(); xte = reasoner(abi.program(te[0].to(device), te[1].to(device))).float()
    ytr, yte = labels(tr[0], tr[1], domain), labels(te[0], te[1], domain)
    results = {}
    specs = ["answer", "start", "length", "operator_count_1", "operator_count_2", "operator_count_3"] + [f"operator_{k}" for k in range(1, 6)] + [f"literal_{k}" for k in range(1, 6)] + [f"state_{k}" for k in range(1, 6)]
    for name in specs:
        mask_tr = torch.ones(args.train_n, dtype=torch.bool); mask_te = torch.ones(args.test_n, dtype=torch.bool)
        if name.startswith(("operator_", "literal_")) and not name.startswith("operator_count"):
            k = int(name.rsplit("_", 1)[1]); mask_tr = tr[0][:, k] != 0; mask_te = te[0][:, k] != 0
        results[name] = {kind: probe(xtr, ytr[name], xte, yte[name], mask_tr.to(device), mask_te.to(device), kind, args.steps, 512, 9000 + i, device) for i, kind in enumerate(("linear", "mlp"))}
    output = {"test": "reasoner_final_vector_probes", "reasoner": str(args.reasoner), "train_n": args.train_n, "test_n": args.test_n, "results": results}
    args.out.parent.mkdir(parents=True, exist_ok=True); args.out.write_text(json.dumps(output, indent=2) + "\n"); print(json.dumps(output, indent=2))
if __name__ == "__main__": main()

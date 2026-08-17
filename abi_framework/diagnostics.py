"""Reusable ABI lower-bound, geometry, and capacity diagnostics."""
from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from .arithmetic import ArithmeticDomain, CanonicalGRU, FrozenArithmeticABI, make_programs


def geometry(width: int, seed: int) -> dict:
    domain = ArithmeticDomain()
    abi = FrozenArithmeticABI(width, domain, seed)
    vectors = []
    metadata = []
    for op in (1, 2, 3):
        for value in range(domain.modulus):
            op_id = torch.tensor([[op]])
            value_id = torch.tensor([[value]])
            vectors.append(abi.program(op_id, value_id)[0, 0])
            metadata.append((op, value))
    matrix = torch.stack(vectors) @ torch.stack(vectors).T
    groups = {
        "different_operator_same_value": lambda a, b: a[0] != b[0] and a[1] == b[1],
        "same_operator_different_value": lambda a, b: a[0] == b[0] and a[1] != b[1],
        "different_operator_different_value": lambda a, b: a[0] != b[0] and a[1] != b[1],
    }
    result = {"width": width, "seed": seed}
    for name, predicate in groups.items():
        values = [float(matrix[i, j]) for i, j in itertools.combinations(range(len(metadata)), 2) if predicate(metadata[i], metadata[j])]
        t = torch.tensor(values)
        result[name] = {"n": len(values), "mean": float(t.mean()), "std": float(t.std(unbiased=False)), "p01": float(torch.quantile(t, .01)), "p50": float(torch.quantile(t, .5)), "p99": float(torch.quantile(t, .99))}
    return result


def train_width(width: int, steps: int, seed: int, device: torch.device, batch_size: int, curriculum: bool = False, mode: str = "full", lr: float = 3e-4, intermediate: bool = False, trace_weight: float = 1.0, save_model: Path | None = None) -> dict:
    domain = ArithmeticDomain()
    abi = FrozenArithmeticABI(width, domain, seed=314159, mode=mode).to(device).eval()
    train_sets = [make_programs(domain, 100_000, seed + 11 + i, max_steps=m) for i, m in enumerate((2, 3, 4, 5))]
    train = train_sets[-1]
    test = make_programs(domain, 10_000, 36)
    train = tuple(x.to(device) for x in train); test = tuple(x.to(device) for x in test)
    torch.manual_seed(seed + 22_003)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed + 22_003)
    model = CanonicalGRU(width).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=.01)
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    for step in range(steps):
        source = train_sets[min((step * 4) // max(steps, 1), 3)] if curriculum else train
        source = tuple(x.to(device) for x in source)
        index = torch.randint(source[2].shape[0], (batch_size,), device=device)
        op_ids, value_ids = source[0][index], source[1][index]
        # Short curriculum examples are padded to the fixed ABI slot width.
        slots = abi.program(op_ids, value_ids)
        target = abi.answer(source[2][index])
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            prediction, trace = model(slots, return_trace=True) if intermediate else (model(slots), None)
            cosine_loss = (1 - (F.normalize(prediction.float(), dim=-1) * target).sum(-1)).mean()
            loss = cosine_loss + F.cross_entropy(abi.decode(prediction) * 12, source[2][index])
            if intermediate:
                state = source[1][index][:, 0].clone()
                states = [state.clone()]
                for slot in range(1, domain.n_slots):
                    op = source[0][index, slot]; value = source[1][index, slot]
                    state = torch.where(op == 1, (state + value) % domain.modulus, state)
                    state = torch.where(op == 2, (state - value) % domain.modulus, state)
                    state = torch.where(op == 3, (state * value) % domain.modulus, state)
                    states.append(state.clone())
                trace_states = torch.stack(states, dim=1)
                trace_target = abi.answer(trace_states.reshape(-1)).reshape(trace_states.shape[0], trace_states.shape[1], -1)
                trace_mask = source[0][index] != 0
                trace_loss = (1 - (F.normalize(trace.float(), dim=-1) * trace_target).sum(-1))[trace_mask].mean()
                loss = loss + trace_weight * trace_loss
        optimizer.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); optimizer.step()
    with torch.no_grad():
        correct = 0
        cosine = 0.0
        for start in range(0, test[2].shape[0], batch_size):
            sl = slice(start, min(start + batch_size, test[2].shape[0]))
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                prediction = model(abi.program(test[0][sl], test[1][sl]))
            correct += int((abi.decode(prediction).argmax(-1) == test[2][sl]).sum())
            cosine += float((F.normalize(prediction, dim=-1) * abi.answer(test[2][sl])).sum())
    result = {"width": width, "steps": steps, "curriculum": curriculum, "intermediate": intermediate, "trace_weight": trace_weight, "mode": mode, "lr": lr, "seed": seed, "accuracy": correct / test[2].shape[0], "answer_abi_cosine": cosine / test[2].shape[0], "parameters": sum(p.numel() for p in model.parameters())}
    if save_model:
        save_model.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"model": {"arch": "gru", "width": width, "hidden_mult": 2, "layers": 3}, "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "training": result}, save_model)
    return result


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("enumerate"); p.add_argument("--out", type=Path)
    p = sub.add_parser("geometry"); p.add_argument("--widths", nargs="+", type=int, default=[16, 32, 64, 128]); p.add_argument("--seed", type=int, default=314159); p.add_argument("--out", type=Path)
    p = sub.add_parser("sweep"); p.add_argument("--widths", nargs="+", type=int, default=[16, 32, 64, 128]); p.add_argument("--steps", type=int, default=1500); p.add_argument("--batch-size", type=int, default=192); p.add_argument("--seed", type=int, default=81007); p.add_argument("--lr", type=float, default=3e-4); p.add_argument("--device", default="cuda"); p.add_argument("--curriculum", action="store_true"); p.add_argument("--intermediate", action="store_true"); p.add_argument("--trace-weight", type=float, default=1.0); p.add_argument("--mode", choices=["full", "no_position", "no_operator", "no_value"], default="full"); p.add_argument("--save-model", type=Path); p.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.command == "enumerate":
        result = {"domain": "modular_arithmetic", "counts": ArithmeticDomain().enumerate_program_counts()}
    elif args.command == "geometry":
        result = {"test": "abi_geometry_sweep", "results": [geometry(w, args.seed) for w in args.widths]}
    else:
        device = torch.device(args.device)
        if device.type == "cuda" and not torch.cuda.is_available(): raise SystemExit("CUDA requested but unavailable")
        result = {"test": "canonical_reasoner_width_sweep", "device": str(device), "results": [train_width(w, args.steps, args.seed + i, device, args.batch_size, args.curriculum, args.mode, args.lr, args.intermediate, args.trace_weight, args.save_model) for i, w in enumerate(args.widths)]}
    text = json.dumps(result, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True); args.out.write_text(text + "\n")
    print(text)

if __name__ == "__main__": main()

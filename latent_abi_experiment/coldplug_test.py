#!/usr/bin/env python3
"""Cold-plug conformance test for the latent ABI experiment.

The test is intentionally split into three separate processes:

  1) export-spec
       Historical ABI checkpoint -> ABI-only specification.
       The exported file contains no frontend, reasoner, or renderer weights.

  2) train
       ABI-only specification -> newly initialized reasoner checkpoint.
       This process never opens the historical model checkpoint and trains only on
       canonical ABI program tensors and canonical ABI answer tensors.

  3) eval
       Historical ABI checkpoint + new reasoner -> zero-shot cold-plug metrics.
       No fine-tuning or adapter fitting occurs in this phase.

Primary metric:

    coldplug_delta = oracle_reasoner_accuracy - mean_full_coldplug_accuracy

where oracle_reasoner_accuracy uses canonical ABI input and the frozen ABI answer
codebook, while mean_full_coldplug_accuracy averages E_i -> R_new -> H_k across
all historical frontend/head combinations.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

import experiment as base


# -----------------------------------------------------------------------------
# Serialization / ABI identity
# -----------------------------------------------------------------------------


def torch_load(path: Path):
    """Load tensor-only checkpoints on both older and newer PyTorch releases."""
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")


def abi_fingerprint(state: Dict[str, torch.Tensor]) -> str:
    """Stable SHA256 over ABI tensor names, metadata, and bytes."""
    h = hashlib.sha256()
    for key in sorted(state):
        t = state[key].detach().cpu().contiguous()
        h.update(key.encode("utf-8"))
        h.update(str(t.dtype).encode("ascii"))
        h.update(str(tuple(t.shape)).encode("ascii"))
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def make_abi_from_spec(spec: Dict[str, object], device: torch.device) -> base.FrozenABI:
    abi = base.FrozenABI(
        d_abi=int(spec["d_abi"]),
        modulus=int(spec["modulus"]),
        n_slots=int(spec["n_slots"]),
    )
    abi.load_state_dict(spec["abi"])
    abi = abi.to(device)
    abi.eval()
    for p in abi.parameters():
        p.requires_grad_(False)
    return abi


def export_spec(checkpoint_path: Path, out_path: Path) -> None:
    ckpt = torch_load(checkpoint_path)
    if ckpt.get("regime") != "abi":
        raise SystemExit(f"Expected an ABI checkpoint, got regime={ckpt.get('regime')!r}")

    cfg = ckpt["config"]
    abi_state = {k: v.detach().cpu() for k, v in ckpt["abi"].items()}
    spec = {
        "schema_version": 1,
        "d_abi": int(cfg["d_abi"]),
        "modulus": int(cfg["modulus"]),
        "n_slots": 1 + int(cfg["max_steps"]),
        "min_steps": int(cfg["min_steps"]),
        "max_steps": int(cfg["max_steps"]),
        "abi": abi_state,
        "abi_fingerprint": abi_fingerprint(abi_state),
        # Optimization defaults are metadata, not historical module state. They let
        # R_new use the same nominal budget as the original ABI reasoners.
        "training_defaults": {
            "train_n": int(cfg["train_n"]),
            "batch_size": int(cfg["batch_size"]),
            "steps": int(cfg["abi_reasoner_steps"]),
            "lr": float(cfg["lr"]),
            "weight_decay": float(cfg["weight_decay"]),
            "grad_clip": float(cfg["grad_clip"]),
        },
    }

    forbidden = {"frontends", "reasoners", "heads"}
    assert not (forbidden & set(spec)), "ABI spec accidentally contains module weights"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(spec, out_path)
    print(f"Wrote ABI-only spec: {out_path}")
    print(f"ABI fingerprint: {spec['abi_fingerprint']}")
    print(f"Top-level keys: {sorted(spec.keys())}")


# -----------------------------------------------------------------------------
# Canonical program data: no language tensors are constructed during training.
# -----------------------------------------------------------------------------


@dataclass
class ProgramTensors:
    op_ids: torch.Tensor       # [N, K]
    value_ids: torch.Tensor    # [N, K]
    answers: torch.Tensor      # [N]

    @property
    def n(self) -> int:
        return int(self.answers.shape[0])

    def to(self, device: torch.device) -> "ProgramTensors":
        return ProgramTensors(
            self.op_ids.to(device),
            self.value_ids.to(device),
            self.answers.to(device),
        )


def make_program_dataset(
    n_examples: int,
    *,
    seed: int,
    modulus: int,
    min_steps: int,
    max_steps: int,
) -> ProgramTensors:
    """Generate only the canonical program semantics required by the ABI."""
    rng = random.Random(seed)
    op_rows: List[List[int]] = []
    value_rows: List[List[int]] = []
    answers: List[int] = []

    for _ in range(n_examples):
        start = rng.randrange(modulus)
        n_steps = rng.randint(min_steps, max_steps)
        ops: List[Tuple[int, int]] = []
        for _step in range(n_steps):
            op = rng.choice([base.ADD_OP, base.SUB_OP, base.MUL_OP])
            value = rng.randrange(modulus)
            ops.append((op, value))

        row_ops = [base.SET_OP] + [op for op, _ in ops]
        row_vals = [start] + [value for _, value in ops]
        while len(row_ops) < 1 + max_steps:
            row_ops.append(base.PAD_OP)
            row_vals.append(0)

        op_rows.append(row_ops)
        value_rows.append(row_vals)
        answers.append(base.execute_program(start, ops, modulus))

    return ProgramTensors(
        op_ids=torch.tensor(op_rows, dtype=torch.long),
        value_ids=torch.tensor(value_rows, dtype=torch.long),
        answers=torch.tensor(answers, dtype=torch.long),
    )


def random_program_batch(data: ProgramTensors, batch_size: int) -> ProgramTensors:
    idx = torch.randint(0, data.n, (batch_size,), device=data.answers.device)
    return ProgramTensors(data.op_ids[idx], data.value_ids[idx], data.answers[idx])


# -----------------------------------------------------------------------------
# New reasoner architectures
# -----------------------------------------------------------------------------


class GRUReasoner(nn.Module):
    """Architecturally independent ABI reasoner: GRU + learned attention pooling."""

    def __init__(self, d_abi: int, hidden_mult: int = 2, layers: int = 3, dropout: float = 0.0):
        super().__init__()
        hidden = hidden_mult * d_abi
        self.in_norm = nn.LayerNorm(d_abi)
        self.in_proj = nn.Linear(d_abi, hidden)
        self.gru = nn.GRU(
            input_size=hidden,
            hidden_size=hidden,
            num_layers=layers,
            batch_first=True,
            dropout=dropout if layers > 1 else 0.0,
        )
        self.pool_query = nn.Parameter(torch.randn(hidden) * 0.02)
        self.out_norm = nn.LayerNorm(hidden)
        self.to_out = nn.Linear(hidden, d_abi, bias=False)

    def forward(self, program_slots: torch.Tensor) -> torch.Tensor:
        x = F.gelu(self.in_proj(self.in_norm(program_slots)))
        x, _ = self.gru(x)
        scores = (x * self.pool_query[None, None, :]).sum(dim=-1) / math.sqrt(x.shape[-1])
        pooled = (scores.softmax(dim=-1)[..., None] * x).sum(dim=1)
        return F.normalize(self.to_out(self.out_norm(pooled)), dim=-1)


class Transformer6Reasoner(nn.Module):
    """A deeper, independently initialized transformer implementation of the ABI."""

    def __init__(self, d_abi: int, nhead: int = 4, layers: int = 6, dropout: float = 0.0):
        super().__init__()
        self.answer_query = nn.Parameter(torch.randn(1, d_abi) * 0.02)
        self.core = base.make_encoder_stack(d_abi, nhead, 4 * d_abi, layers=layers, dropout=dropout)
        self.out_norm = nn.LayerNorm(d_abi)
        self.to_out = nn.Linear(d_abi, d_abi, bias=False)

    def forward(self, program_slots: torch.Tensor) -> torch.Tensor:
        q = self.answer_query[None, :, :].expand(program_slots.shape[0], -1, -1)
        x = self.core(torch.cat([q, program_slots], dim=1))
        return F.normalize(self.to_out(self.out_norm(x[:, 0, :])), dim=-1)


def build_new_reasoner(
    arch: str,
    d_abi: int,
    *,
    hidden_mult: int = 2,
    layers: Optional[int] = None,
) -> Tuple[nn.Module, Dict[str, object]]:
    if arch == "gru":
        n_layers = 3 if layers is None else layers
        model = GRUReasoner(d_abi, hidden_mult=hidden_mult, layers=n_layers)
        meta = {"arch": arch, "d_abi": d_abi, "hidden_mult": hidden_mult, "layers": n_layers}
    elif arch == "transformer6":
        n_layers = 6 if layers is None else layers
        model = Transformer6Reasoner(d_abi, layers=n_layers)
        meta = {"arch": arch, "d_abi": d_abi, "layers": n_layers}
    elif arch in {"deep", "recurrent"}:
        model = base.Reasoner(d_abi, kind=arch)
        meta = {"arch": arch, "d_abi": d_abi}
    else:
        raise ValueError(f"Unknown reasoner architecture: {arch}")
    return model, meta


def rebuild_new_reasoner(meta: Dict[str, object]) -> nn.Module:
    return build_new_reasoner(
        str(meta["arch"]),
        int(meta["d_abi"]),
        hidden_mult=int(meta.get("hidden_mult", 2)),
        layers=int(meta["layers"]) if "layers" in meta else None,
    )[0]


# -----------------------------------------------------------------------------
# Training R_new against only the ABI spec
# -----------------------------------------------------------------------------


def resolve(value, default):
    return default if value is None else value


def train_new_reasoner(args: argparse.Namespace) -> None:
    spec = torch_load(args.spec)
    forbidden = {"frontends", "reasoners", "heads"}
    leaked = forbidden & set(spec)
    if leaked:
        raise SystemExit(f"Refusing to train: ABI spec contains forbidden historical state: {sorted(leaked)}")

    actual_fp = abi_fingerprint(spec["abi"])
    if actual_fp != spec["abi_fingerprint"]:
        raise SystemExit("ABI specification fingerprint mismatch")

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but torch.cuda.is_available() is False")

    defaults = spec["training_defaults"]
    train_n = int(resolve(args.train_n, defaults["train_n"]))
    batch_size = int(resolve(args.batch_size, defaults["batch_size"]))
    steps = int(resolve(args.steps, defaults["steps"]))
    lr = float(resolve(args.lr, defaults["lr"]))
    weight_decay = float(resolve(args.weight_decay, defaults["weight_decay"]))
    grad_clip = float(resolve(args.grad_clip, defaults["grad_clip"]))

    base.seed_everything(args.seed)
    amp_enabled, amp_dtype, use_scaler = base.choose_amp(device, args.amp)
    abi = make_abi_from_spec(spec, device)

    train = make_program_dataset(
        train_n,
        seed=args.seed + 11003,
        modulus=int(spec["modulus"]),
        min_steps=int(spec["min_steps"]),
        max_steps=int(spec["max_steps"]),
    ).to(device)

    # Seed again immediately before construction so the architecture initialization
    # is independent of dataset generation details.
    torch.manual_seed(args.seed + 22003)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed + 22003)
    reasoner, model_meta = build_new_reasoner(
        args.arch,
        int(spec["d_abi"]),
        hidden_mult=args.hidden_mult,
        layers=args.layers,
    )
    reasoner = reasoner.to(device)

    params = list(reasoner.parameters())
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    print("=== Cold reasoner training ===")
    print(json.dumps({
        "spec": str(args.spec),
        "abi_fingerprint": spec["abi_fingerprint"],
        "arch": model_meta,
        "seed": args.seed,
        "train_n": train_n,
        "batch_size": batch_size,
        "steps": steps,
        "lr": lr,
        "weight_decay": weight_decay,
        "grad_clip": grad_clip,
        "device": str(device),
        "amp_dtype": str(amp_dtype) if amp_enabled else "off",
        "params": base.count_params(reasoner),
    }, indent=2))

    reasoner.train()
    final = {}
    for step in range(1, steps + 1):
        b = random_program_batch(train, batch_size)
        with torch.no_grad():
            program = abi.program(b.op_ids, b.value_ids)
            answer_target = abi.answer(b.answers)

        with base.autocast_ctx(device, amp_enabled, amp_dtype):
            pred = reasoner(program)
            coss = base.cosine_loss(pred, answer_target)
            logits = abi.decode_answer_logits(pred)
            ce = F.cross_entropy(logits.float(), b.answers)
            loss = coss + ce

        base.train_step(loss, optimizer, params, scaler, grad_clip)
        final = {"loss": float(loss.item()), "ce": float(ce.item()), "cosine_loss": float(coss.item())}
        if base.log_every(step, steps):
            print(
                f"[cold {args.arch}] step {step:5d}/{steps} "
                f"loss={loss.item():.4f} ce={ce.item():.4f} cosloss={coss.item():.4f}"
            )

    out = {
        "schema_version": 1,
        "abi_fingerprint": spec["abi_fingerprint"],
        "model": model_meta,
        "state_dict": {k: v.detach().cpu() for k, v in reasoner.state_dict().items()},
        "training": {
            "seed": args.seed,
            "train_n": train_n,
            "batch_size": batch_size,
            "steps": steps,
            "lr": lr,
            "weight_decay": weight_decay,
            "grad_clip": grad_clip,
            "final": final,
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, args.out)
    print(f"Wrote independently trained reasoner: {args.out}")
    if device.type == "cuda":
        alloc = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
        reserv = torch.cuda.max_memory_reserved(device) / (1024 ** 3)
        print(f"Peak CUDA memory: allocated={alloc:.2f} GiB reserved={reserv:.2f} GiB")


# -----------------------------------------------------------------------------
# Cold-plug evaluation
# -----------------------------------------------------------------------------


@torch.no_grad()
def eval_reasoner_oracle_stats(
    reasoner: nn.Module,
    abi: base.FrozenABI,
    data: base.DatasetTensors,
    batch_size: int,
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
) -> Dict[str, float]:
    reasoner.eval()
    correct = 0
    total = 0
    cos_sum = 0.0
    for start in range(0, data.n, batch_size):
        sl = slice(start, min(start + batch_size, data.n))
        program = abi.program(data.op_ids[sl], data.value_ids[sl])
        target = abi.answer(data.answers[sl])
        with base.autocast_ctx(device, amp_enabled, amp_dtype):
            z = reasoner(program)
        pred = abi.decode_answer_logits(z).argmax(dim=-1)
        correct += int((pred == data.answers[sl]).sum().item())
        total += int(pred.numel())
        cos_sum += float((F.normalize(z.float(), dim=-1) * F.normalize(target.float(), dim=-1)).sum().item())
    return {
        "accuracy": correct / max(total, 1),
        "answer_abi_cosine": cos_sum / max(total, 1),
    }


@torch.no_grad()
def eval_canonical_to_head(
    reasoner: nn.Module,
    head: nn.Module,
    abi: base.FrozenABI,
    data: base.DatasetTensors,
    batch_size: int,
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
) -> float:
    reasoner.eval(); head.eval()
    correct = 0
    total = 0
    for start in range(0, data.n, batch_size):
        sl = slice(start, min(start + batch_size, data.n))
        program = abi.program(data.op_ids[sl], data.value_ids[sl])
        with base.autocast_ctx(device, amp_enabled, amp_dtype):
            z = reasoner(program)
            logits = head(z)
        pred = logits.float().argmax(dim=-1)
        correct += int((pred == data.answers[sl]).sum().item())
        total += int(pred.numel())
    return correct / max(total, 1)


@torch.no_grad()
def eval_frontend_to_oracle_decoder(
    frontend: nn.Module,
    reasoner: nn.Module,
    abi: base.FrozenABI,
    data: base.DatasetTensors,
    batch_size: int,
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
) -> float:
    frontend.eval(); reasoner.eval()
    correct = 0
    total = 0
    for start in range(0, data.n, batch_size):
        sl = slice(start, min(start + batch_size, data.n))
        with base.autocast_ctx(device, amp_enabled, amp_dtype):
            slots = frontend(data.tokens[sl], data.pad_mask[sl])
            z = reasoner(slots)
        pred = abi.decode_answer_logits(z).argmax(dim=-1)
        correct += int((pred == data.answers[sl]).sum().item())
        total += int(pred.numel())
    return correct / max(total, 1)


@torch.no_grad()
def eval_head_exact_abi(
    head: nn.Module,
    abi: base.FrozenABI,
    data: base.DatasetTensors,
    batch_size: int,
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
) -> float:
    head.eval()
    correct = 0
    total = 0
    for start in range(0, data.n, batch_size):
        sl = slice(start, min(start + batch_size, data.n))
        z = abi.answer(data.answers[sl])
        with base.autocast_ctx(device, amp_enabled, amp_dtype):
            logits = head(z)
        pred = logits.float().argmax(dim=-1)
        correct += int((pred == data.answers[sl]).sum().item())
        total += int(pred.numel())
    return correct / max(total, 1)


def mean(xs: Sequence[float]) -> float:
    return sum(xs) / max(len(xs), 1)


def std_population(xs: Sequence[float]) -> float:
    if not xs:
        return 0.0
    m = mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / len(xs))


def evaluate_coldplug(args: argparse.Namespace) -> None:
    historical = torch_load(args.checkpoint)
    if historical.get("regime") != "abi":
        raise SystemExit(f"Expected historical ABI checkpoint; got regime={historical.get('regime')!r}")
    cold = torch_load(args.reasoner)

    cfg = base.Config(**historical["config"])
    historical_fp = abi_fingerprint(historical["abi"])
    if historical_fp != cold["abi_fingerprint"]:
        raise SystemExit(
            "ABI mismatch: new reasoner was trained against a different ABI.\n"
            f"historical={historical_fp}\nnew={cold['abi_fingerprint']}"
        )

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but torch.cuda.is_available() is False")
    amp_enabled, amp_dtype, _ = base.choose_amp(device, args.amp)

    base.seed_everything(cfg.seed)
    stoi, itos = base.build_vocab(cfg.modulus)
    eval_n = cfg.eval_n if args.eval_n is None else args.eval_n
    eval_seed = cfg.seed + 29 if args.eval_seed is None else args.eval_seed
    eval_data = base.make_dataset(
        eval_n,
        seed=eval_seed,
        stoi=stoi,
        modulus=cfg.modulus,
        max_steps=cfg.max_steps,
        min_steps=cfg.min_steps,
        max_seq_len=cfg.max_seq_len,
    ).to(device)

    abi = base.FrozenABI(cfg.d_abi, cfg.modulus, 1 + cfg.max_steps).to(device)
    abi.load_state_dict(historical["abi"])
    abi.eval()

    # Historical modules are loaded only in the evaluation process, after R_new is
    # fully trained and immutable.
    fronts, old_reasons, heads = base.make_module_banks(cfg, len(itos), device)
    for i, state in enumerate(historical["frontends"]):
        fronts[i].load_state_dict(state)
    for i, state in enumerate(historical["reasoners"]):
        old_reasons[i].load_state_dict(state)
    for i, state in enumerate(historical["heads"]):
        heads[i].load_state_dict(state)

    for m in [*fronts, *old_reasons, *heads]:
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)

    reasoner = rebuild_new_reasoner(cold["model"]).to(device)
    reasoner.load_state_dict(cold["state_dict"])
    reasoner.eval()
    for p in reasoner.parameters():
        p.requires_grad_(False)

    oracle = eval_reasoner_oracle_stats(
        reasoner, abi, eval_data, cfg.batch_size, device, amp_enabled, amp_dtype
    )

    frontend_cosines = [
        base.eval_frontend_abi_cosine(f, abi, eval_data, cfg.batch_size, device, amp_enabled, amp_dtype)
        for f in fronts
    ]
    head_exact_abi = [
        eval_head_exact_abi(h, abi, eval_data, cfg.batch_size, device, amp_enabled, amp_dtype)
        for h in heads
    ]

    frontend_to_oracle = [
        eval_frontend_to_oracle_decoder(
            f, reasoner, abi, eval_data, cfg.batch_size, device, amp_enabled, amp_dtype
        )
        for f in fronts
    ]
    canonical_to_head = [
        eval_canonical_to_head(
            reasoner, h, abi, eval_data, cfg.batch_size, device, amp_enabled, amp_dtype
        )
        for h in heads
    ]

    full_combos: List[Dict[str, object]] = []
    for i, front in enumerate(fronts):
        for k, head in enumerate(heads):
            acc = base.eval_combo(
                front, reasoner, head, eval_data, cfg.batch_size, device, amp_enabled, amp_dtype
            )
            full_combos.append({"frontend": i, "head": k, "accuracy": acc})
            print(f"[coldplug eval] E{i} R_new H{k}: {acc:.4f}")

    full_acc = [float(x["accuracy"]) for x in full_combos]
    full_mean = mean(full_acc)
    full_std = std_population(full_acc)
    delta = oracle["accuracy"] - full_mean
    worst_delta = oracle["accuracy"] - min(full_acc)

    historical_oracle = [
        base.eval_oracle_reasoner(r, abi, eval_data, cfg.batch_size, device, amp_enabled, amp_dtype)
        for r in old_reasons
    ]

    result = {
        "checkpoint": str(args.checkpoint),
        "reasoner_checkpoint": str(args.reasoner),
        "abi_fingerprint": historical_fp,
        "cold_reasoner_model": cold["model"],
        "cold_reasoner_training": cold["training"],
        "eval_n": eval_n,
        "eval_seed": eval_seed,
        "oracle_reasoner": oracle,
        "historical_oracle_reasoner_accuracy": historical_oracle,
        "frontend_abi_cosine": frontend_cosines,
        "head_exact_abi_accuracy": head_exact_abi,
        "frontend_to_new_reasoner_to_abi_decoder_accuracy": frontend_to_oracle,
        "canonical_abi_to_new_reasoner_to_head_accuracy": canonical_to_head,
        "full_coldplug_combinations": full_combos,
        "full_coldplug_mean": full_mean,
        "full_coldplug_std": full_std,
        "coldplug_delta": delta,
        "worst_combo_delta": worst_delta,
        "criteria": {
            "max_abs_mean_delta": args.max_mean_delta,
            "max_worst_combo_delta": args.max_worst_delta,
            "mean_pass": abs(delta) <= args.max_mean_delta,
            "worst_pass": worst_delta <= args.max_worst_delta,
        },
    }
    result["criteria"]["overall_pass"] = bool(
        result["criteria"]["mean_pass"] and result["criteria"]["worst_pass"]
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as f:
        json.dump(result, f, indent=2)

    print("\n===== COLD-PLUG SUMMARY =====")
    print(f"new reasoner arch              : {cold['model']}")
    print(f"oracle reasoner accuracy       : {oracle['accuracy']:.4f}")
    print(f"oracle answer ABI cosine       : {oracle['answer_abi_cosine']:.4f}")
    print(f"historical oracle accuracies   : {historical_oracle}")
    print(f"frontend ABI cosine            : {frontend_cosines}")
    print(f"head exact-ABI accuracy        : {head_exact_abi}")
    print(f"E_i -> R_new -> ABI decoder    : {frontend_to_oracle}")
    print(f"ABI -> R_new -> H_k            : {canonical_to_head}")
    print(f"full coldplug mean             : {full_mean:.4f}")
    print(f"full coldplug std              : {full_std:.4f}")
    print(f"coldplug delta oracle-full     : {delta:+.4f}")
    print(f"worst combo delta              : {worst_delta:+.4f}")
    print(f"conformance pass               : {result['criteria']['overall_pass']}")
    print(f"Wrote results to               : {args.out}")


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("export-spec", help="Export ABI-only spec from the historical ABI checkpoint")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)

    p = sub.add_parser("train", help="Train R_new using only an ABI-only spec")
    p.add_argument("--spec", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--arch", choices=["gru", "transformer6", "deep", "recurrent"], default="gru")
    p.add_argument("--hidden-mult", type=int, default=2, help="GRU hidden width multiplier")
    p.add_argument("--layers", type=int, default=None, help="Override architecture layer count")
    p.add_argument("--seed", type=int, default=17007)
    p.add_argument("--train-n", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--weight-decay", type=float, default=None)
    p.add_argument("--grad-clip", type=float, default=None)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--amp", choices=["auto", "bf16", "fp16", "off"], default="auto")

    p = sub.add_parser("eval", help="Cold-plug R_new into frozen historical endpoints")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--reasoner", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--eval-n", type=int, default=None, help="Default: historical profile eval_n")
    p.add_argument("--eval-seed", type=int, default=None, help="Default: historical seed + 29")
    p.add_argument("--max-mean-delta", type=float, default=0.01)
    p.add_argument("--max-worst-delta", type=float, default=0.02)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--amp", choices=["auto", "bf16", "fp16", "off"], default="auto")

    args = ap.parse_args()
    if args.command == "export-spec":
        export_spec(args.checkpoint, args.out)
    elif args.command == "train":
        train_new_reasoner(args)
    elif args.command == "eval":
        evaluate_coldplug(args)
    else:
        raise AssertionError(args.command)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Latent ABI swapability experiment.

Three regimes with identical module shapes:
  1. paired: independently co-adapted frontend/reasoner/head triplets.
  2. crossplay: a bank of modules trained by random cross-composition.
  3. abi: modules trained independently against a frozen continuous ABI.

The main metric is reasoner swap penalty:
    native accuracy - accuracy after replacing only the reasoner.

The experiment is fully synthetic and requires only PyTorch.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------- Synthetic language -----------------------------

START_TEMPLATES = [
    "start with {n}",
    "begin with {n}",
    "initially the value is {n}",
    "take {n} as the starting value",
]
OP_TEMPLATES = {
    1: [
        "add {n}",
        "increase the value by {n}",
        "plus {n}",
        "raise it by {n}",
    ],
    2: [
        "subtract {n}",
        "decrease the value by {n}",
        "minus {n}",
        "lower it by {n}",
    ],
    3: [
        "multiply by {n}",
        "times {n}",
        "scale the value by {n}",
        "take the value times {n}",
    ],
}
CONNECTORS = ["then", "next", "after that", "now"]
QUERY_TEMPLATES = [
    "what is the result",
    "what value do you get",
    "give the final value",
    "what is the final number",
]

PAD_OP = 0
ADD_OP = 1
SUB_OP = 2
MUL_OP = 3
SET_OP = 4
NUM_OPS = 5


def tokenize_text(text: str) -> List[str]:
    for p in ".,?;:":
        text = text.replace(p, f" {p} ")
    return text.lower().split()


def build_vocab(modulus: int) -> Tuple[Dict[str, int], List[str]]:
    texts: List[str] = []
    for n in range(modulus):
        for t in START_TEMPLATES:
            texts.append(t.format(n=n))
        for ts in OP_TEMPLATES.values():
            for t in ts:
                texts.append(t.format(n=n))
    texts += CONNECTORS + QUERY_TEMPLATES
    tokens = {"<pad>", "<unk>"}
    for text in texts:
        tokens.update(tokenize_text(text))
    itos = sorted(tokens)
    # Stable, convenient PAD index.
    itos.remove("<pad>")
    itos.insert(0, "<pad>")
    stoi = {tok: i for i, tok in enumerate(itos)}
    return stoi, itos


def render_program(start: int, ops: Sequence[Tuple[int, int]], rng: random.Random) -> str:
    chunks = [rng.choice(START_TEMPLATES).format(n=start)]
    for op, value in ops:
        chunks.append(rng.choice(CONNECTORS))
        chunks.append(rng.choice(OP_TEMPLATES[op]).format(n=value))
    chunks.append(rng.choice(QUERY_TEMPLATES))
    return " . ".join(chunks) + " ?"


def execute_program(start: int, ops: Sequence[Tuple[int, int]], modulus: int) -> int:
    x = start
    for op, value in ops:
        if op == ADD_OP:
            x = (x + value) % modulus
        elif op == SUB_OP:
            x = (x - value) % modulus
        elif op == MUL_OP:
            x = (x * value) % modulus
        else:
            raise ValueError(op)
    return x


@dataclass
class DatasetTensors:
    tokens: torch.Tensor       # [N, T] long
    pad_mask: torch.Tensor     # [N, T] bool, True means pad
    op_ids: torch.Tensor       # [N, K] long
    value_ids: torch.Tensor    # [N, K] long
    answers: torch.Tensor      # [N] long

    def to(self, device: torch.device) -> "DatasetTensors":
        return DatasetTensors(
            tokens=self.tokens.to(device),
            pad_mask=self.pad_mask.to(device),
            op_ids=self.op_ids.to(device),
            value_ids=self.value_ids.to(device),
            answers=self.answers.to(device),
        )

    @property
    def n(self) -> int:
        return int(self.tokens.shape[0])


def make_dataset(
    n_examples: int,
    *,
    seed: int,
    stoi: Dict[str, int],
    modulus: int,
    max_steps: int,
    min_steps: int,
    max_seq_len: int,
) -> DatasetTensors:
    rng = random.Random(seed)
    token_rows: List[List[int]] = []
    masks: List[List[bool]] = []
    op_rows: List[List[int]] = []
    value_rows: List[List[int]] = []
    answers: List[int] = []
    unk = stoi["<unk>"]

    for _ in range(n_examples):
        start = rng.randrange(modulus)
        n_steps = rng.randint(min_steps, max_steps)
        ops: List[Tuple[int, int]] = []
        for _step in range(n_steps):
            op = rng.choice([ADD_OP, SUB_OP, MUL_OP])
            value = rng.randrange(modulus)
            ops.append((op, value))

        text = render_program(start, ops, rng)
        toks = [stoi.get(tok, unk) for tok in tokenize_text(text)]
        if len(toks) > max_seq_len:
            raise RuntimeError(f"max_seq_len={max_seq_len} too small; got {len(toks)} tokens")
        pad_n = max_seq_len - len(toks)
        token_rows.append(toks + [0] * pad_n)
        masks.append([False] * len(toks) + [True] * pad_n)

        # K = 1 + max_steps. Slot 0 is SET/start; remaining slots are operations.
        row_ops = [SET_OP] + [op for op, _ in ops]
        row_vals = [start] + [value for _, value in ops]
        while len(row_ops) < 1 + max_steps:
            row_ops.append(PAD_OP)
            row_vals.append(0)
        op_rows.append(row_ops)
        value_rows.append(row_vals)
        answers.append(execute_program(start, ops, modulus))

    return DatasetTensors(
        tokens=torch.tensor(token_rows, dtype=torch.long),
        pad_mask=torch.tensor(masks, dtype=torch.bool),
        op_ids=torch.tensor(op_rows, dtype=torch.long),
        value_ids=torch.tensor(value_rows, dtype=torch.long),
        answers=torch.tensor(answers, dtype=torch.long),
    )


# ------------------------------- Frozen latent ABI ------------------------------


class FrozenABI(nn.Module):
    """Fixed continuous codebook defining the interface semantics.

    A program slot is a normalized sum of independent frozen code vectors:
      op_code[operator] + value_code[literal] + position_code[slot]

    The reasoner output is a normalized frozen answer_code[value].
    """

    def __init__(self, d_abi: int, modulus: int, n_slots: int, seed: int = 314159):
        super().__init__()
        g = torch.Generator(device="cpu")
        g.manual_seed(seed)

        def codes(n: int) -> torch.Tensor:
            x = torch.randn(n, d_abi, generator=g)
            return F.normalize(x, dim=-1)

        self.register_buffer("op_code", codes(NUM_OPS))
        self.register_buffer("value_code", codes(modulus))
        self.register_buffer("position_code", codes(n_slots))
        self.register_buffer("answer_codebook", codes(modulus))
        self.d_abi = d_abi
        self.modulus = modulus
        self.n_slots = n_slots

    def program(self, op_ids: torch.Tensor, value_ids: torch.Tensor) -> torch.Tensor:
        # [B,K,D]
        pos = torch.arange(self.n_slots, device=op_ids.device)
        x = (
            self.op_code[op_ids]
            + self.value_code[value_ids]
            + 0.5 * self.position_code[pos][None, :, :]
        )
        return F.normalize(x, dim=-1)

    def answer(self, answer_ids: torch.Tensor) -> torch.Tensor:
        return self.answer_codebook[answer_ids]

    def decode_answer_logits(self, z: torch.Tensor, temperature: float = 12.0) -> torch.Tensor:
        z = F.normalize(z.float(), dim=-1)
        cb = F.normalize(self.answer_codebook.float(), dim=-1)
        return temperature * z @ cb.t()


# ----------------------------------- Modules -----------------------------------


def make_encoder_stack(d_model: int, nhead: int, ff: int, layers: int, dropout: float) -> nn.TransformerEncoder:
    layer = nn.TransformerEncoderLayer(
        d_model=d_model,
        nhead=nhead,
        dim_feedforward=ff,
        dropout=dropout,
        activation="gelu",
        batch_first=True,
        norm_first=True,
    )
    return nn.TransformerEncoder(layer, num_layers=layers, norm=nn.LayerNorm(d_model), enable_nested_tensor=False)


class LanguageFrontend(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        max_seq_len: int,
        n_slots: int,
        d_abi: int,
        d_model: int = 192,
        nhead: int = 4,
        layers: int = 2,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos_emb = nn.Parameter(torch.randn(max_seq_len, d_model) * 0.02)
        self.encoder = make_encoder_stack(d_model, nhead, 4 * d_model, layers, dropout)
        self.slot_queries = nn.Parameter(torch.randn(n_slots, d_model) * 0.02)
        self.cross_attn = nn.MultiheadAttention(d_model, nhead, batch_first=True, dropout=dropout)
        self.out_norm = nn.LayerNorm(d_model)
        self.to_abi = nn.Linear(d_model, d_abi, bias=False)

    def forward(self, tokens: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
        t = tokens.shape[1]
        x = self.token_emb(tokens) + self.pos_emb[:t][None, :, :]
        x = self.encoder(x, src_key_padding_mask=pad_mask)
        q = self.slot_queries[None, :, :].expand(tokens.shape[0], -1, -1)
        slots, _ = self.cross_attn(q, x, x, key_padding_mask=pad_mask, need_weights=False)
        slots = self.out_norm(slots)
        return F.normalize(self.to_abi(slots), dim=-1)


class Reasoner(nn.Module):
    def __init__(
        self,
        d_abi: int,
        nhead: int = 4,
        kind: str = "deep",
        dropout: float = 0.0,
    ):
        super().__init__()
        self.kind = kind
        self.answer_query = nn.Parameter(torch.randn(1, d_abi) * 0.02)
        if kind == "deep":
            self.core = make_encoder_stack(d_abi, nhead, 4 * d_abi, layers=4, dropout=dropout)
            self.repeats = 1
        elif kind == "recurrent":
            self.core = make_encoder_stack(d_abi, nhead, 4 * d_abi, layers=2, dropout=dropout)
            self.repeats = 3
        else:
            raise ValueError(f"unknown reasoner kind: {kind}")
        self.out_norm = nn.LayerNorm(d_abi)
        self.to_out = nn.Linear(d_abi, d_abi, bias=False)

    def forward(self, program_slots: torch.Tensor) -> torch.Tensor:
        q = self.answer_query[None, :, :].expand(program_slots.shape[0], -1, -1)
        x = torch.cat([q, program_slots], dim=1)
        for _ in range(self.repeats):
            x = self.core(x)
        return F.normalize(self.to_out(self.out_norm(x[:, 0, :])), dim=-1)


class RendererHead(nn.Module):
    def __init__(self, d_abi: int, modulus: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_abi, 2 * d_abi),
            nn.GELU(),
            nn.LayerNorm(2 * d_abi),
            nn.Linear(2 * d_abi, modulus),
        )

    def forward(self, answer_state: torch.Tensor) -> torch.Tensor:
        return self.net(answer_state)


# --------------------------------- Utilities ----------------------------------


@dataclass
class Config:
    profile: str
    seed: int
    variants: int
    modulus: int
    min_steps: int
    max_steps: int
    max_seq_len: int
    d_abi: int
    frontend_d_model: int
    batch_size: int
    train_n: int
    eval_n: int
    paired_steps: int
    crossplay_steps: int
    abi_frontend_steps: int
    abi_reasoner_steps: int
    abi_head_steps: int
    lr: float
    weight_decay: float
    grad_clip: float


def profile_config(name: str, seed: int, variants: int) -> Config:
    base = dict(
        profile=name,
        seed=seed,
        variants=variants,
        modulus=16,
        min_steps=2,
        max_steps=5,
        max_seq_len=64,
        d_abi=128,
        frontend_d_model=192,
        lr=3e-4,
        weight_decay=0.01,
        grad_clip=1.0,
    )
    if name == "smoke":
        return Config(**base, batch_size=32, train_n=256, eval_n=128,
                      paired_steps=4, crossplay_steps=6, abi_frontend_steps=4,
                      abi_reasoner_steps=5, abi_head_steps=3)
    if name == "quick":
        return Config(**base, batch_size=128, train_n=20000, eval_n=3000,
                      paired_steps=1200, crossplay_steps=2200, abi_frontend_steps=1200,
                      abi_reasoner_steps=1800, abi_head_steps=400)
    if name == "full":
        return Config(**base, batch_size=192, train_n=100000, eval_n=10000,
                      paired_steps=4000, crossplay_steps=8000, abi_frontend_steps=3500,
                      abi_reasoner_steps=5500, abi_head_steps=1200)
    raise ValueError(name)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


def choose_amp(device: torch.device, requested: str) -> Tuple[bool, torch.dtype, bool]:
    if device.type != "cuda" or requested == "off":
        return False, torch.float32, False
    if requested == "bf16":
        return True, torch.bfloat16, False
    if requested == "fp16":
        return True, torch.float16, True
    # auto
    if torch.cuda.is_bf16_supported():
        return True, torch.bfloat16, False
    return True, torch.float16, True


def random_batch(data: DatasetTensors, batch_size: int) -> DatasetTensors:
    idx = torch.randint(0, data.n, (batch_size,), device=data.tokens.device)
    return DatasetTensors(
        tokens=data.tokens[idx],
        pad_mask=data.pad_mask[idx],
        op_ids=data.op_ids[idx],
        value_ids=data.value_ids[idx],
        answers=data.answers[idx],
    )


def cosine_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return (1.0 - (F.normalize(pred.float(), dim=-1) * F.normalize(target.float(), dim=-1)).sum(dim=-1)).mean()


def train_step(
    loss: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    params: Iterable[nn.Parameter],
    scaler: torch.amp.GradScaler,
    grad_clip: float,
) -> None:
    optimizer.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(list(params), grad_clip)
    scaler.step(optimizer)
    scaler.update()


def autocast_ctx(device: torch.device, enabled: bool, dtype: torch.dtype):
    return torch.autocast(device_type=device.type, dtype=dtype, enabled=enabled)


@torch.no_grad()
def eval_combo(
    frontend: LanguageFrontend,
    reasoner: Reasoner,
    head: RendererHead,
    data: DatasetTensors,
    batch_size: int,
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
) -> float:
    frontend.eval(); reasoner.eval(); head.eval()
    correct = 0
    total = 0
    for start in range(0, data.n, batch_size):
        sl = slice(start, min(start + batch_size, data.n))
        with autocast_ctx(device, amp_enabled, amp_dtype):
            slots = frontend(data.tokens[sl], data.pad_mask[sl])
            z = reasoner(slots)
            logits = head(z)
        pred = logits.float().argmax(dim=-1)
        correct += int((pred == data.answers[sl]).sum().item())
        total += int(pred.numel())
    return correct / max(total, 1)


@torch.no_grad()
def eval_oracle_reasoner(
    reasoner: Reasoner,
    abi: FrozenABI,
    data: DatasetTensors,
    batch_size: int,
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
) -> float:
    reasoner.eval()
    correct = 0
    total = 0
    for start in range(0, data.n, batch_size):
        sl = slice(start, min(start + batch_size, data.n))
        slots = abi.program(data.op_ids[sl], data.value_ids[sl])
        with autocast_ctx(device, amp_enabled, amp_dtype):
            z = reasoner(slots)
        pred = abi.decode_answer_logits(z).argmax(dim=-1)
        correct += int((pred == data.answers[sl]).sum().item())
        total += int(pred.numel())
    return correct / max(total, 1)


@torch.no_grad()
def eval_frontend_abi_cosine(
    frontend: LanguageFrontend,
    abi: FrozenABI,
    data: DatasetTensors,
    batch_size: int,
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
) -> float:
    frontend.eval()
    total_cos = 0.0
    total_slots = 0
    for start in range(0, data.n, batch_size):
        sl = slice(start, min(start + batch_size, data.n))
        target = abi.program(data.op_ids[sl], data.value_ids[sl])
        with autocast_ctx(device, amp_enabled, amp_dtype):
            pred = frontend(data.tokens[sl], data.pad_mask[sl])
        cos = (F.normalize(pred.float(), dim=-1) * F.normalize(target.float(), dim=-1)).sum(dim=-1)
        total_cos += float(cos.sum().item())
        total_slots += int(cos.numel())
    return total_cos / max(total_slots, 1)


def make_module_banks(cfg: Config, vocab_size: int, device: torch.device) -> Tuple[List[LanguageFrontend], List[Reasoner], List[RendererHead]]:
    fronts: List[LanguageFrontend] = []
    reasons: List[Reasoner] = []
    heads: List[RendererHead] = []
    for i in range(cfg.variants):
        torch.manual_seed(cfg.seed + 1000 + i)
        fronts.append(LanguageFrontend(
            vocab_size=vocab_size,
            max_seq_len=cfg.max_seq_len,
            n_slots=1 + cfg.max_steps,
            d_abi=cfg.d_abi,
            d_model=cfg.frontend_d_model,
        ).to(device))
        torch.manual_seed(cfg.seed + 2000 + i)
        kind = "deep" if i % 2 == 0 else "recurrent"
        reasons.append(Reasoner(cfg.d_abi, kind=kind).to(device))
        torch.manual_seed(cfg.seed + 3000 + i)
        heads.append(RendererHead(cfg.d_abi, cfg.modulus).to(device))
    return fronts, reasons, heads


def make_optimizer(modules: Sequence[nn.Module], cfg: Config) -> torch.optim.Optimizer:
    params: List[nn.Parameter] = []
    for m in modules:
        params.extend([p for p in m.parameters() if p.requires_grad])
    return torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)


def log_every(step: int, total: int) -> bool:
    if total <= 20:
        return step == total
    interval = max(1, total // 10)
    return step == 1 or step == total or step % interval == 0


def train_paired(
    cfg: Config,
    fronts: List[LanguageFrontend],
    reasons: List[Reasoner],
    heads: List[RendererHead],
    train: DatasetTensors,
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
    use_scaler: bool,
) -> None:
    for i in range(cfg.variants):
        optimizer = make_optimizer([fronts[i], reasons[i], heads[i]], cfg)
        scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
        params = list(fronts[i].parameters()) + list(reasons[i].parameters()) + list(heads[i].parameters())
        fronts[i].train(); reasons[i].train(); heads[i].train()
        for step in range(1, cfg.paired_steps + 1):
            b = random_batch(train, cfg.batch_size)
            with autocast_ctx(device, amp_enabled, amp_dtype):
                z = fronts[i](b.tokens, b.pad_mask)
                z = reasons[i](z)
                logits = heads[i](z)
                loss = F.cross_entropy(logits.float(), b.answers)
            train_step(loss, optimizer, params, scaler, cfg.grad_clip)
            if log_every(step, cfg.paired_steps):
                print(f"[paired {i}] step {step:5d}/{cfg.paired_steps} loss={loss.item():.4f}")


def train_crossplay(
    cfg: Config,
    fronts: List[LanguageFrontend],
    reasons: List[Reasoner],
    heads: List[RendererHead],
    train: DatasetTensors,
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
    use_scaler: bool,
) -> None:
    modules: List[nn.Module] = [*fronts, *reasons, *heads]
    optimizer = make_optimizer(modules, cfg)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    params = [p for m in modules for p in m.parameters()]
    for m in modules:
        m.train()

    # Randomly changing partner combinations prevents pairwise private dialects.
    for step in range(1, cfg.crossplay_steps + 1):
        i = random.randrange(cfg.variants)
        j = random.randrange(cfg.variants)
        k = random.randrange(cfg.variants)
        b = random_batch(train, cfg.batch_size)
        with autocast_ctx(device, amp_enabled, amp_dtype):
            z = fronts[i](b.tokens, b.pad_mask)
            z = reasons[j](z)
            logits = heads[k](z)
            loss = F.cross_entropy(logits.float(), b.answers)
        train_step(loss, optimizer, params, scaler, cfg.grad_clip)
        if log_every(step, cfg.crossplay_steps):
            print(f"[crossplay] step {step:5d}/{cfg.crossplay_steps} combo={i}{j}{k} loss={loss.item():.4f}")


def train_anchored_abi(
    cfg: Config,
    fronts: List[LanguageFrontend],
    reasons: List[Reasoner],
    heads: List[RendererHead],
    abi: FrozenABI,
    train: DatasetTensors,
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
    use_scaler: bool,
) -> None:
    # Frontends: text -> exact frozen program ABI. Each is trained independently.
    for i, front in enumerate(fronts):
        optimizer = make_optimizer([front], cfg)
        scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
        params = list(front.parameters())
        front.train()
        for step in range(1, cfg.abi_frontend_steps + 1):
            b = random_batch(train, cfg.batch_size)
            target = abi.program(b.op_ids, b.value_ids)
            with autocast_ctx(device, amp_enabled, amp_dtype):
                pred = front(b.tokens, b.pad_mask)
                loss = cosine_loss(pred, target)
            train_step(loss, optimizer, params, scaler, cfg.grad_clip)
            if log_every(step, cfg.abi_frontend_steps):
                print(f"[abi frontend {i}] step {step:5d}/{cfg.abi_frontend_steps} loss={loss.item():.4f}")

    # Reasoners: exact frozen program ABI -> exact frozen answer ABI. No frontend/head gradients.
    for i, reason in enumerate(reasons):
        optimizer = make_optimizer([reason], cfg)
        scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
        params = list(reason.parameters())
        reason.train()
        for step in range(1, cfg.abi_reasoner_steps + 1):
            b = random_batch(train, cfg.batch_size)
            program = abi.program(b.op_ids, b.value_ids)
            answer_target = abi.answer(b.answers)
            with autocast_ctx(device, amp_enabled, amp_dtype):
                pred = reason(program)
                # Exact geometry + functional classification against the frozen ABI codebook.
                coss = cosine_loss(pred, answer_target)
                logits = abi.decode_answer_logits(pred)
                ce = F.cross_entropy(logits.float(), b.answers)
                loss = coss + ce
            train_step(loss, optimizer, params, scaler, cfg.grad_clip)
            if log_every(step, cfg.abi_reasoner_steps):
                print(f"[abi reasoner {i}] step {step:5d}/{cfg.abi_reasoner_steps} loss={loss.item():.4f} ce={ce.item():.4f}")

    # Renderers: frozen answer ABI -> answer class, trained independently and with small input noise.
    for i, head in enumerate(heads):
        optimizer = make_optimizer([head], cfg)
        scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
        params = list(head.parameters())
        head.train()
        for step in range(1, cfg.abi_head_steps + 1):
            b = random_batch(train, cfg.batch_size)
            target = abi.answer(b.answers)
            noisy = F.normalize(target + 0.03 * torch.randn_like(target), dim=-1)
            with autocast_ctx(device, amp_enabled, amp_dtype):
                logits = head(noisy)
                loss = F.cross_entropy(logits.float(), b.answers)
            train_step(loss, optimizer, params, scaler, cfg.grad_clip)
            if log_every(step, cfg.abi_head_steps):
                print(f"[abi head {i}] step {step:5d}/{cfg.abi_head_steps} loss={loss.item():.4f}")


def evaluate_bank(
    regime: str,
    cfg: Config,
    fronts: List[LanguageFrontend],
    reasons: List[Reasoner],
    heads: List[RendererHead],
    abi: FrozenABI,
    eval_data: DatasetTensors,
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
) -> Dict[str, object]:
    combos: List[Dict[str, object]] = []
    for i in range(cfg.variants):
        for j in range(cfg.variants):
            for k in range(cfg.variants):
                acc = eval_combo(fronts[i], reasons[j], heads[k], eval_data, cfg.batch_size,
                                 device, amp_enabled, amp_dtype)
                combos.append({"frontend": i, "reasoner": j, "head": k, "accuracy": acc})
                print(f"[{regime} eval] E{i} R{j} H{k}: {acc:.4f}")

    # Primary direct-swap metric: hold E_i and H_i fixed, replace R_i by another R_j.
    native = []
    swapped = []
    for i in range(cfg.variants):
        for row in combos:
            if row["frontend"] == i and row["head"] == i:
                if row["reasoner"] == i:
                    native.append(float(row["accuracy"]))
                else:
                    swapped.append(float(row["accuracy"]))

    all_acc = torch.tensor([float(x["accuracy"]) for x in combos])
    result: Dict[str, object] = {
        "regime": regime,
        "native_mean": sum(native) / max(len(native), 1),
        "reasoner_swapped_mean": sum(swapped) / max(len(swapped), 1),
        "reasoner_swap_penalty": (sum(native) / max(len(native), 1)) - (sum(swapped) / max(len(swapped), 1)),
        "all_combinations_mean": float(all_acc.mean().item()),
        "all_combinations_std": float(all_acc.std(unbiased=False).item()),
        "combinations": combos,
    }

    if regime == "abi":
        result["frontend_abi_cosine"] = [
            eval_frontend_abi_cosine(f, abi, eval_data, cfg.batch_size, device, amp_enabled, amp_dtype)
            for f in fronts
        ]
        result["oracle_reasoner_accuracy"] = [
            eval_oracle_reasoner(r, abi, eval_data, cfg.batch_size, device, amp_enabled, amp_dtype)
            for r in reasons
        ]
    return result


def save_checkpoint(path: Path, regime: str, cfg: Config, fronts, reasons, heads, abi: FrozenABI) -> None:
    torch.save({
        "regime": regime,
        "config": asdict(cfg),
        "frontends": [m.state_dict() for m in fronts],
        "reasoners": [m.state_dict() for m in reasons],
        "heads": [m.state_dict() for m in heads],
        "abi": abi.state_dict(),
    }, path)


def save_swap_csv(path: Path, results: Sequence[Dict[str, object]]) -> None:
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["regime", "native_mean", "reasoner_swapped_mean", "reasoner_swap_penalty", "all_combinations_mean", "all_combinations_std"])
        for r in results:
            w.writerow([
                r["regime"], r["native_mean"], r["reasoner_swapped_mean"], r["reasoner_swap_penalty"],
                r["all_combinations_mean"], r["all_combinations_std"],
            ])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--regime", choices=["paired", "crossplay", "abi", "all"], default="all")
    ap.add_argument("--profile", choices=["smoke", "quick", "full"], default="quick")
    ap.add_argument("--variants", type=int, default=2, help="module variants; >=2 required for swap tests")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--amp", choices=["auto", "bf16", "fp16", "off"], default="auto")
    ap.add_argument("--out", type=Path, default=Path("runs/latent_abi"))
    args = ap.parse_args()

    if args.variants < 2:
        raise SystemExit("--variants must be >=2 to measure swapping")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but torch.cuda.is_available() is False")

    cfg = profile_config(args.profile, args.seed, args.variants)
    seed_everything(cfg.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    stoi, itos = build_vocab(cfg.modulus)

    print("=== Latent ABI experiment ===")
    print(json.dumps(asdict(cfg), indent=2))
    print(f"device={device}, torch={torch.__version__}, vocab={len(itos)}")
    if device.type == "cuda":
        print(f"gpu={torch.cuda.get_device_name(device)}")

    amp_enabled, amp_dtype, use_scaler = choose_amp(device, args.amp)
    print(f"amp_enabled={amp_enabled}, amp_dtype={amp_dtype}, grad_scaler={use_scaler}")

    train = make_dataset(
        cfg.train_n, seed=cfg.seed + 11, stoi=stoi, modulus=cfg.modulus,
        max_steps=cfg.max_steps, min_steps=cfg.min_steps, max_seq_len=cfg.max_seq_len,
    ).to(device)
    eval_data = make_dataset(
        cfg.eval_n, seed=cfg.seed + 29, stoi=stoi, modulus=cfg.modulus,
        max_steps=cfg.max_steps, min_steps=cfg.min_steps, max_seq_len=cfg.max_seq_len,
    ).to(device)

    abi = FrozenABI(cfg.d_abi, cfg.modulus, 1 + cfg.max_steps).to(device)
    regimes = [args.regime] if args.regime != "all" else ["paired", "crossplay", "abi"]
    results: List[Dict[str, object]] = []

    for regime in regimes:
        print(f"\n===== REGIME: {regime} =====")
        fronts, reasons, heads = make_module_banks(cfg, len(itos), device)
        print("params:", {
            "frontend_each": count_params(fronts[0]),
            "reasoner_0": count_params(reasons[0]),
            "reasoner_1": count_params(reasons[1]),
            "head_each": count_params(heads[0]),
        })

        if regime == "paired":
            train_paired(cfg, fronts, reasons, heads, train, device, amp_enabled, amp_dtype, use_scaler)
        elif regime == "crossplay":
            train_crossplay(cfg, fronts, reasons, heads, train, device, amp_enabled, amp_dtype, use_scaler)
        elif regime == "abi":
            train_anchored_abi(cfg, fronts, reasons, heads, abi, train, device, amp_enabled, amp_dtype, use_scaler)
        else:
            raise AssertionError(regime)

        res = evaluate_bank(regime, cfg, fronts, reasons, heads, abi, eval_data, device, amp_enabled, amp_dtype)
        results.append(res)
        save_checkpoint(args.out / f"{regime}.pt", regime, cfg, fronts, reasons, heads, abi)
        with (args.out / f"{regime}_results.json").open("w") as f:
            json.dump(res, f, indent=2)

        # Release the regime bank before constructing the next one.
        del fronts, reasons, heads
        if device.type == "cuda":
            torch.cuda.empty_cache()

    save_swap_csv(args.out / "swap_summary.csv", results)
    with (args.out / "results.json").open("w") as f:
        json.dump({"config": asdict(cfg), "results": results}, f, indent=2)

    print("\n===== SUMMARY =====")
    for r in results:
        print(
            f"{r['regime']:>10s}: native={r['native_mean']:.4f} "
            f"swapped={r['reasoner_swapped_mean']:.4f} "
            f"penalty={r['reasoner_swap_penalty']:+.4f} "
            f"combo_std={r['all_combinations_std']:.4f}"
        )
        if r["regime"] == "abi":
            print(f"            frontend ABI cosine={r['frontend_abi_cosine']}")
            print(f"            oracle reasoner acc={r['oracle_reasoner_accuracy']}")
    print(f"\nWrote results to {args.out}")


if __name__ == "__main__":
    main()

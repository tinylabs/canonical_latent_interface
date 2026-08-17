#!/usr/bin/env python3
"""Interact with a trained latent-ABI arithmetic stack.

Example:
  python interact.py --text "start with 7 then add 3 then multiply by 2 what is the result"
"""
from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from pathlib import Path

import torch

import coldplug_test as cp
import experiment as base


class InvalidInput(ValueError):
    pass


@dataclass
class ParsedProgram:
    start: int
    ops: list[tuple[int, int]]

    @property
    def answer(self) -> int:
        return base.execute_program(self.start, self.ops, 16)

    def canonical_text(self) -> str:
        names = {base.ADD_OP: "add", base.SUB_OP: "subtract", base.MUL_OP: "multiply by"}
        chunks = [f"start with {self.start}"]
        for op, value in self.ops:
            phrase = f"{names[op]} {value}" if op != base.MUL_OP else f"multiply by {value}"
            chunks.extend(["then", phrase])
        chunks.append("what is the result")
        return " . ".join(chunks) + " ?"


def _number(token: str) -> int | None:
    if not re.fullmatch(r"\d+", token):
        return None
    value = int(token)
    return value if 0 <= value < 16 else None


def parse_program(text: str) -> ParsedProgram:
    tokens = [t for t in base.tokenize_text(text) if t not in {".", "?", ",", ";", ":"}]
    if not tokens:
        raise InvalidInput("empty input")

    starts = [
        (["start", "with"], 2),
        (["begin", "with"], 2),
        (["initially", "the", "value", "is"], 4),
        (["take"], 1),
    ]
    start = None
    pos = 0
    for prefix, number_at in starts:
        if tokens[:len(prefix)] == prefix:
            if prefix == ["take"]:
                if len(tokens) < 4 or tokens[2:5] != ["as", "the", "starting"] or tokens[5:6] != ["value"]:
                    continue
                number_at = 1
                end = 6
            else:
                end = len(prefix) + 1
            if len(tokens) <= number_at:
                continue
            start = _number(tokens[number_at])
            if start is not None:
                pos = end
                break
    if start is None:
        raise InvalidInput("expected a supported starting-value phrase with a number from 0 to 15")

    queries = [
        ["what", "is", "the", "result"],
        ["what", "value", "do", "you", "get"],
        ["give", "the", "final", "value"],
        ["what", "is", "the", "final", "number"],
    ]
    query = next((q for q in queries if tokens[-len(q):] == q), None)
    if query is None:
        raise InvalidInput("expected a supported final-result question")
    body_end = len(tokens) - len(query)
    if body_end <= pos:
        raise InvalidInput("program must contain 2 to 5 operations")

    ops = []
    add_phrases = [(["add"], base.ADD_OP), (["increase", "the", "value", "by"], base.ADD_OP), (["plus"], base.ADD_OP), (["raise", "it", "by"], base.ADD_OP)]
    sub_phrases = [(["subtract"], base.SUB_OP), (["decrease", "the", "value", "by"], base.SUB_OP), (["minus"], base.SUB_OP), (["lower", "it", "by"], base.SUB_OP)]
    mul_phrases = [(["multiply", "by"], base.MUL_OP), (["times"], base.MUL_OP), (["scale", "the", "value", "by"], base.MUL_OP), (["take", "the", "value", "times"], base.MUL_OP)]
    phrases = add_phrases + sub_phrases + mul_phrases
    while pos < body_end:
        if tokens[pos] in {"then", "next", "now"}:
            pos += 1
        elif tokens[pos:pos + 2] == ["after", "that"]:
            pos += 2
        matched = False
        for phrase, op in phrases:
            if tokens[pos:pos + len(phrase)] == phrase and pos + len(phrase) < body_end:
                value = _number(tokens[pos + len(phrase)])
                if value is None:
                    raise InvalidInput("literals must be integers from 0 to 15")
                ops.append((op, value))
                pos += len(phrase) + 1
                matched = True
                break
        if not matched:
            raise InvalidInput(f"unrecognized or malformed operation near: {' '.join(tokens[pos:body_end])}")
    if not 2 <= len(ops) <= 5:
        raise InvalidInput("program must contain 2 to 5 operations")
    return ParsedProgram(start, ops)


def load(path: Path):
    return cp.torch_load(path)


def make_tokens(text: str, stoi, max_seq_len: int, device: torch.device):
    tokens = [stoi.get(tok, stoi["<unk>"]) for tok in base.tokenize_text(text)]
    if len(tokens) > max_seq_len:
        raise ValueError(f"input has {len(tokens)} tokens; maximum is {max_seq_len}")
    pad = max_seq_len - len(tokens)
    return (
        torch.tensor([tokens + [0] * pad], dtype=torch.long, device=device),
        torch.tensor([[False] * len(tokens) + [True] * pad], dtype=torch.bool, device=device),
    )


def load_stack(args):
    historical = load(args.checkpoint)
    cfg = base.Config(**historical["config"])
    abi_fp = cp.abi_fingerprint(historical["abi"])
    frontend_ckpt = load(args.frontend)
    reasoner_ckpt = load(args.reasoner)
    head_ckpt = load(args.head)
    for name, ckpt in [("frontend", frontend_ckpt), ("reasoner", reasoner_ckpt), ("head", head_ckpt)]:
        if ckpt.get("abi_fingerprint") != abi_fp:
            raise SystemExit(f"{name} ABI fingerprint mismatch")

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but unavailable")
    amp, amp_dtype, _ = base.choose_amp(device, args.amp)
    stoi, _ = base.build_vocab(cfg.modulus)

    abi = base.FrozenABI(cfg.d_abi, cfg.modulus, 1 + cfg.max_steps).to(device)
    abi.load_state_dict(historical["abi"])
    frontend = base.LanguageFrontend(
        len(stoi), cfg.max_seq_len, 1 + cfg.max_steps, cfg.d_abi,
        d_model=cfg.frontend_d_model,
    ).to(device)
    frontend.load_state_dict(frontend_ckpt["state_dict"])
    reasoner = cp.rebuild_new_reasoner(reasoner_ckpt["model"]).to(device)
    reasoner.load_state_dict(reasoner_ckpt["state_dict"])
    head = base.RendererHead(cfg.d_abi, cfg.modulus).to(device)
    head.load_state_dict(head_ckpt["state_dict"])
    for module in (abi, frontend, reasoner, head):
        module.eval()
    return cfg, stoi, device, amp, amp_dtype, frontend, reasoner, head, abi


@torch.no_grad()
def answer(text, stack):
    cfg, stoi, device, amp, amp_dtype, frontend, reasoner, head, abi = stack
    parsed = parse_program(text)
    tokens, pad_mask = make_tokens(parsed.canonical_text(), stoi, cfg.max_seq_len, device)
    with base.autocast_ctx(device, amp, amp_dtype):
        slots = frontend(tokens, pad_mask)
        answer_state = reasoner(slots)
        logits = head(answer_state)
    probabilities = logits.float().softmax(dim=-1)[0]
    prediction = int(probabilities.argmax())
    abi_prob = float(abi.decode_answer_logits(answer_state).softmax(-1)[0, prediction])
    return parsed, prediction, float(probabilities[prediction]), abi_prob


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/latent_abi_full/abi.pt"))
    parser.add_argument("--frontend", type=Path, default=Path("runs/frontend_coldplug_seed27007/e_new.pt"))
    parser.add_argument("--reasoner", type=Path, default=Path("runs/coldplug_gru_curriculum_67007/r_new.pt"))
    parser.add_argument("--head", type=Path, default=Path("runs/head_coldplug_seed57007/h_new.pt"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--amp", choices=["auto", "bf16", "fp16", "off"], default="auto")
    parser.add_argument("--text", help="Answer one program and exit; omit for interactive mode")
    args = parser.parse_args()
    stack = load_stack(args)
    print(f"Loaded ABI stack on {args.device}; fingerprint {cp.abi_fingerprint(load(args.checkpoint)['abi'])[:12]}...")

    def respond(text):
        parsed, prediction, confidence, abi_confidence = answer(text, stack)
        status = "OK" if prediction == parsed.answer else "MISMATCH"
        print(
            f"model_answer={prediction}  validated_answer={parsed.answer}  status={status} "
            f"head_confidence={confidence:.3f}  abi_confidence={abi_confidence:.3f}"
        )

    if args.text:
        try:
            respond(args.text)
        except InvalidInput as exc:
            print(f"INVALID: {exc}")
        return
    print("Enter arithmetic programs, or type 'quit' to exit.")
    while True:
        try:
            text = input("> ").strip()
        except EOFError:
            break
        if text.lower() in {"quit", "exit"}:
            break
        if not text:
            continue
        try:
            respond(text)
        except InvalidInput as exc:
            print(f"INVALID: {exc}")


if __name__ == "__main__":
    main()

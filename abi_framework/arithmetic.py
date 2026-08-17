"""Small, self-contained arithmetic domain adapter for ABI diagnostics."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable
import random

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class ArithmeticDomain:
    modulus: int = 16
    min_steps: int = 2
    max_steps: int = 5
    ops: tuple[int, ...] = (1, 2, 3)  # add, subtract, multiply

    @property
    def n_slots(self) -> int:
        return 1 + self.max_steps

    @property
    def n_classes(self) -> int:
        return self.modulus

    def execute(self, start: int, operations: Iterable[tuple[int, int]]) -> int:
        value = start
        for op, literal in operations:
            if op == 1:
                value = (value + literal) % self.modulus
            elif op == 2:
                value = (value - literal) % self.modulus
            elif op == 3:
                value = (value * literal) % self.modulus
            else:
                raise ValueError(op)
        return value

    def enumerate_program_counts(self) -> dict[str, int]:
        # Each operation slot has 3 operator choices and 16 literal choices.
        programs = sum(self.modulus * (len(self.ops) * self.modulus) ** n for n in range(self.min_steps, self.max_steps + 1))
        return {
            "valid_programs": programs,
            "final_answer_equivalence_classes": self.modulus,
            "final_answer_lower_bound_bits": self.modulus.bit_length() - 1,
            "reachable_execution_states": self.modulus,
            "execution_state_lower_bound_bits": self.modulus.bit_length() - 1,
        }


class FrozenArithmeticABI(nn.Module):
    """Random frozen slot codebook used by the exploratory capacity sweep."""

    def __init__(self, width: int, domain: ArithmeticDomain, seed: int = 314159, mode: str = "full"):
        super().__init__()
        g = torch.Generator().manual_seed(seed)

        def codes(n: int) -> torch.Tensor:
            return F.normalize(torch.randn(n, width, generator=g), dim=-1)

        self.domain = domain
        self.mode = mode
        self.register_buffer("op_code", codes(5))
        self.register_buffer("value_code", codes(domain.modulus))
        self.register_buffer("position_code", codes(domain.n_slots))
        self.register_buffer("answer_code", codes(domain.modulus))

    def program(self, op_ids: torch.Tensor, value_ids: torch.Tensor) -> torch.Tensor:
        positions = torch.arange(self.domain.n_slots, device=op_ids.device)
        op = self.op_code[op_ids] if self.mode != "no_operator" else 0.0
        value = self.value_code[value_ids] if self.mode != "no_value" else 0.0
        position = 0.5 * self.position_code[positions] if self.mode != "no_position" else 0.0
        return F.normalize(op + value + position, dim=-1)

    def answer(self, answers: torch.Tensor) -> torch.Tensor:
        return self.answer_code[answers]

    def decode(self, states: torch.Tensor) -> torch.Tensor:
        return F.normalize(states.float(), dim=-1) @ F.normalize(self.answer_code.float(), dim=-1).T


def make_programs(domain: ArithmeticDomain, n: int, seed: int, max_steps: int | None = None):
    rng = random.Random(seed)
    limit = domain.max_steps if max_steps is None else max_steps
    op_rows, value_rows, answers = [], [], []
    for _ in range(n):
        start = rng.randrange(domain.modulus)
        length = rng.randint(domain.min_steps, limit)
        operations = [(rng.choice(domain.ops), rng.randrange(domain.modulus)) for _ in range(length)]
        ops = [4] + [op for op, _ in operations]
        values = [start] + [value for _, value in operations]
        while len(ops) < 1 + domain.max_steps:
            ops.append(0); values.append(0)
        op_rows.append(ops); value_rows.append(values); answers.append(domain.execute(start, operations))
    op_ids = torch.tensor(op_rows, dtype=torch.long)
    value_ids = torch.tensor(value_rows, dtype=torch.long)
    answers = torch.tensor(answers, dtype=torch.long)
    return op_ids, value_ids, answers


class CanonicalGRU(nn.Module):
    def __init__(self, width: int, hidden_mult: int = 2):
        super().__init__()
        hidden = hidden_mult * width
        self.input_norm = nn.LayerNorm(width)
        self.input = nn.Linear(width, hidden)
        self.gru = nn.GRU(hidden, hidden, num_layers=3, batch_first=True)
        self.query = nn.Parameter(torch.randn(hidden) * 0.02)
        self.norm = nn.LayerNorm(hidden)
        self.output = nn.Linear(hidden, width, bias=False)

    def forward(self, slots: torch.Tensor, return_trace: bool = False):
        x = F.gelu(self.input(self.input_norm(slots)))
        x, _ = self.gru(x)
        scores = (x * self.query[None, None]).sum(-1) / (x.shape[-1] ** 0.5)
        pooled = (scores.softmax(-1)[..., None] * x).sum(1)
        final = F.normalize(self.output(self.norm(pooled)), dim=-1)
        if return_trace:
            trace = F.normalize(self.output(self.norm(x)), dim=-1)
            return final, trace
        return final

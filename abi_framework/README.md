# Latent ABI Diagnostics Framework

This root-level package contains reusable diagnostics for testing whether a fixed latent ABI is sufficient for a reasoning domain.

The historical arithmetic experiment under `latent_abi_experiment/` is treated as an input/reference implementation; this package does not modify its checkpoints or training definitions.

## Current commands

From the repository root:

```bash
python -m abi_framework.diagnostics enumerate
python -m abi_framework.diagnostics geometry --out runs/abi_geometry.json
python -m abi_framework.diagnostics sweep --widths 16 32 64 128 --steps 1500 --out runs/abi_width_sweep.json

# Compute-matched curriculum sweep
python -m abi_framework.diagnostics sweep --widths 16 32 64 128 \
  --steps 5500 --curriculum --out abi_framework/runs/width_sweep_curriculum_5500.json

# Causal field ablations
python -m abi_framework.diagnostics sweep --widths 128 --steps 5500 \
  --curriculum --mode no_operator
python -m abi_framework.diagnostics sweep --widths 128 --steps 5500 \
  --curriculum --mode no_value
python -m abi_framework.diagnostics sweep --widths 128 --steps 5500 \
  --curriculum --mode no_position
```

The current sweep measures canonical ABI-to-reasoner capacity. It intentionally does not claim full frontend or cold-plug sufficiency; those are separate diagnostics to add through a domain adapter.

## Current arithmetic results

The 5,500-step curriculum width sweep produced:

| Width | Canonical reasoner accuracy |
|---:|---:|
| 16 | 13.82% |
| 32 | 19.85% |
| 64 | 24.85% |
| 128 | 26.81% |

At width 128, same-budget field ablations produced:

| ABI layout | Accuracy |
|---|---:|
| Full | 26.15% |
| No position channel | 26.31% |
| No operator channel | 12.34% |
| No literal channel | 12.68% |

These are exploratory canonical-reasoner results, not full cold-plug results. They show that operator and literal information are causally necessary, while the current reasoner can infer sequence order from slot order without the explicit position channel. The low absolute accuracy is budget/architecture dependent; the historical high-competence curriculum results used a different transformer training setup.

After correcting the curriculum-label bug and matching the validated GRU recipe, the compute-matched 22,000-step sweep produced:

| Width | Accuracy | Answer ABI cosine |
|---:|---:|---:|
| 16 | 31.01% | 0.421 |
| 32 | 48.52% | 0.595 |
| 64 | 57.82% | 0.649 |
| 128 | 95.93% | 0.921 |

The corresponding width-128 causal ablations at 22,000 steps were:

| ABI layout | Accuracy |
|---|---:|
| Full | 95.93% |
| No position channel | 91.04% |
| No operator channel | 13.00% |
| No literal channel | 13.07% |

This is evidence of a sharp capacity/optimization transition near the full 128-dimensional configuration in this architecture and budget. It is not yet a formal minimum-width result: each width currently has one seed, and widths below 128 may need different optimization or architecture settings.

A width-256 run with the same 22,000-step recipe reached `86.21%` accuracy with answer-ABI cosine `0.854`, below the width-128 result despite having approximately 5.0M versus 1.25M reasoner parameters. More width therefore did not produce a statistical improvement under the fixed budget; larger models likely require retuned optimization or additional seeds before drawing a capacity conclusion.

Retuning confirmed that conclusion. Width 256 trials gave:

| Learning rate | Seed | Accuracy |
|---:|---:|---:|
| 1e-4 | 67017 | 91.80% |
| 1e-4 | 67027 | 93.40% |
| 6e-4 | 67017 | 97.83% |
| 6e-4 | 67027 | 95.81% |

Thus width 256 can outperform width 128 (`95.93%`) when optimization is tuned. The result is strongly sensitive to both learning rate and seed; capacity comparisons must be compute- and optimization-matched, with multiple seeds per configuration.

Combining width 256, learning rate `6e-4`, 44,000 steps, length curriculum, and intermediate execution-state supervision produced:

| Seed | Accuracy | Answer ABI cosine |
|---:|---:|---:|
| 67017 | 99.79% | 0.9963 |
| 67027 | 99.93% | 0.9973 |
| 67037 | 99.96% | 0.9986 |

Mean accuracy was `99.893%`, sample standard deviation `0.091` percentage points, and the minimum was `99.79%`. These are canonical ABI-to-reasoner results; the next validation is full frontend/reasoner/head cold plugging for these high-competence checkpoints.

The full independent producer/consumer matrix has already been run in the historical experiment: all 27 combinations of `E0/E1/E_new`, `R0/R1/R_new`, and `H0/H1/H_new` were evaluated. The fully independent transformer stack reached `90.57%`, while the independently trained GRU stack reached `91.73%` on the generated held-out distribution.

The initial 22,000-step framework sweep is recorded in `runs/width_sweep_curriculum_22000.json`. Its low result was caused by a framework bug: the curriculum cross-entropy labels were read from the full training tensor instead of the active curriculum stage. After fixing that bug and aligning the GRU architecture, Python-RNG data generation, seed offsets, and CUDA bfloat16 AMP, the width-128 reproduction in `runs/width128_curriculum_22000_reproduced.json` reached `96.05%` canonical accuracy with answer-ABI cosine `0.9106`. This matches and exceeds the previously observed 90%+ regime. A proper minimum-width claim still requires multiple seeds per width using this corrected implementation.

## Local calculator web GUI

The calculator frontend uses strict left-to-right evaluation. Start the local browser UI from the project root:

```bash
latent_abi_experiment/.venv/bin/python abi_framework/web_gui.py \
  --frontend calculator=abi_framework/runs/calculator_frontend256_seed77007.pt \
  --device cuda
```

Then open `http://127.0.0.1:8765`. Multiple compatible calculator frontends can be exposed in the selector by repeating `--frontend`, for example `--frontend seed2=path/to/frontend.pt`.

The calculator checkpoint can be produced with `calculator_frontend.py --save-model PATH`; only checkpoints containing the calculator vocabulary are compatible with this GUI.

## Extension contract

Future domains should provide:

- an exact semantic executor;
- state/program enumeration or sampling;
- a frozen ABI constructor;
- canonical training and held-out evaluation tensors;
- optional producer and consumer module factories.

The framework can then report theoretical state-count lower bounds, ABI geometry, capacity curves, structure ablations, and independent cold-plug matrices without changing domain code.

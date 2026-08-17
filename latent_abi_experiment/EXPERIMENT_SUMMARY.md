# Latent ABI Experiment Summary

Date: 2026-08-14

## Scope

This experiment tested whether independently trained computational modules can interoperate through a fixed latent semantic interface.

The task was synthetic modular arithmetic over integers modulo 16. Programs contained 2–5 operations chosen from addition, subtraction, and multiplication. The language frontend received randomized English paraphrases and produced a canonical program representation. A reasoner transformed that representation into a canonical answer representation, and a renderer converted the answer representation into one of 16 answer classes.

Chance accuracy was 6.25%.

The ABI used:

- `d_abi = 128`
- normalized continuous vectors
- typed program slots containing operator, literal, and position codes
- frozen answer code vectors
- no adapters at the primary cold-plug boundary

## Core hypothesis

> Independently trained modules that conform to the same fixed latent semantic ABI can be cold-swapped with little or no degradation.

This was treated as a limited-domain interoperability hypothesis, not as evidence for a general-purpose LLM ABI.

## Historical regime results

The original full-profile comparison produced:

| Regime | Native accuracy | Reasoner-swapped accuracy | Swap penalty | Combination std |
|---|---:|---:|---:|---:|
| Paired | 22.91% | 10.48% | +12.44 pp | 6.08 pp |
| Cross-play | 22.45% | 22.33% | +0.13 pp | 0.43 pp |
| Anchored ABI | 30.52% | 30.45% | +0.06 pp | 1.02 pp |

Interpretation:

- Same-shaped hidden tensors alone did not provide an interface; paired modules developed private latent dialects.
- Cross-play suppressed private dialects without an externally fixed representation.
- The frozen ABI also produced near-zero swap penalty while retaining above-chance competence.

## Independent reasoner cold plug

The cold-plug protocol was split into three independent processes:

1. Export an ABI-only specification.
2. Train a new reasoner using only canonical ABI data.
3. Evaluate the new reasoner with frozen historical frontend and renderer endpoints.

The training process never opened the historical checkpoint. ABI fingerprints were checked in every stage.

### Five-seed nominal-budget replication

At the original 5,500-step budget:

| Architecture | Mean oracle accuracy | Mean cold-plug delta | Mean worst delta | Pass rate |
|---|---:|---:|---:|---:|
| Transformer6 | 28.96% | +0.02 pp | +0.23 pp | 5/5 |
| GRU | 70.63% | +0.10 pp | +0.31 pp | 5/5 |

The compatibility result was stable even when competence varied substantially.

## Localizing the low initial accuracy

### Reasoner ceiling

Feeding exact canonical ABI program vectors directly into the historical reasoners gave:

| Reasoner | ABI-decoder accuracy | Historical-head accuracy |
|---|---:|---:|
| Deep transformer | 29.51% | 29.63% |
| Recurrent transformer | 31.57% | 31.76% |

The frontend was therefore not responsible for the original low accuracy, and the renderer added almost no loss.

### Frontend ceiling

An independently trained frontend achieved mean ABI cosine `0.99967`. Its cold-plug degradation against historical endpoints was only `0.235` percentage points.

### Renderer ceiling

An independently trained renderer achieved `100%` accuracy on exact canonical answer ABI vectors.

### Difficulty breakdown

Historical reasoners were especially weak on additive programs:

| Composition | Deep transformer | Recurrent transformer |
|---|---:|---:|
| Add-only | 13.8% | 14.8% |
| Subtract-only | 15.8% | 15.8% |
| Mixed add/subtract | 13.7% | 13.9% |
| Multiply-only | 82.2% | 81.3% |
| Mixed with multiplication | 28.5% | 31.8% |

Balancing answer classes reduced multiplication-only accuracy to approximately 41%, but additive programs remained around 14–16%. This showed that answer imbalance explained part, but not all, of the multiplication advantage.

### ABI geometry

The ABI codebook did not show a special collapse for addition or subtraction. Single-slot vectors had comparable operator and literal separability. Changing one operation in a complete program produced whole-program cosine values around `0.92`, indicating that the reasoner had to detect relatively small state changes, but no operator pair was uniquely indistinguishable.

## Improving reasoner competence

### Intermediate-state supervision

Matched canonical reasoners were trained with and without supervision at intermediate execution states:

| Objective | Oracle accuracy |
|---|---:|
| Final answer only | 29.81% |
| Final answer + intermediate states | 42.84% |

This showed that final-answer-only optimization was a significant bottleneck.

### Curriculum learning

A curriculum that increased maximum program length from 2 to 3 to 4 to 5 operations improved final-answer-only training to:

```text
49.97% oracle accuracy at 5,500 steps
```

### Compute scaling

Using the same transformer and curriculum:

| Steps | Oracle accuracy |
|---:|---:|
| 5,500 | 49.97% |
| 11,000 | 57.34% |
| 22,000 | 91.46% |

Compute and optimization budget were therefore decisive. The low initial accuracy was not an inherent capability ceiling of the task or ABI.

## High-competence cold-plug results

### Transformer reasoner

At 22,000 curriculum steps, seed 47007 achieved:

- oracle accuracy: `91.47%`
- cold-plug mean: `90.95%`
- cold-plug delta: `+0.52 pp`
- worst-combination delta: `+0.78 pp`

Seed 47017 independently achieved:

- oracle accuracy: `85.80%`
- cold-plug mean: `85.14%`
- cold-plug delta: `+0.66 pp`
- worst-combination delta: `+1.02 pp`

Both passed the predefined thresholds.

### GRU reasoner

A substantially different 3-layer GRU trained with the same curriculum achieved:

- oracle accuracy: `92.22%`
- cold-plug mean: `91.81%`
- cold-plug delta: `+0.41 pp`
- worst-combination delta: `+0.67 pp`

This shows that high-competence ABI interoperability is not specific to transformer reasoners.

## Independent renderer and full-stack tests

### Independent renderer

The separately trained `H_new` decoded exact answer ABI vectors with `100%` accuracy. With the competent transformer reasoner:

- canonical ABI → `R_new` → `H_new`: `91.53%`
- `E0` → `R_new` → `H_new`: `91.22%`
- `E1` → `R_new` → `H_new`: `90.96%`

The independently trained renderer remained compatible with a competent independently trained reasoner.

### Fully independent transformer stack

The stack `E_new → R_new → H_new` achieved:

```text
90.57% accuracy
```

The corresponding combinations with historical endpoints were approximately 90.6–91.2%. All three independently trained modules used the same ABI fingerprint and required no adapters or surrounding fine-tuning.

## What is established

For this synthetic modular arithmetic task, the evidence supports the following claim:

> A frozen latent ABI can support independently trained language frontends, reasoning blocks, and renderers that compose at high competence with less than one percentage point of average zero-shot degradation.

The evidence includes:

- private-dialect failure under paired training
- near-zero swap penalties under cross-play and anchored ABI training
- independent frontend cold plug
- independent reasoner cold plug
- independent renderer cold plug
- a fully independent high-competence stack
- high-competence results from both transformer and GRU reasoners

## What is not established

This does not yet establish:

- a general-purpose latent ABI for large language models
- transfer across qualitatively different reasoning domains
- robustness to arbitrary natural language outside the trained synthetic grammar
- broad calibration or reliable uncertainty estimation
- that the current random codebook is an optimal ABI design

The current high-competence replications are still limited in number, and the independent renderer/frontend experiments use the same synthetic task and frozen endpoint family.

## CLI and validity handling

The interactive utility is implemented in `interact.py` and defaults to the independently trained `E_new → R_GRU → H_new` stack.

The supported task grammar requires:

- integer literals from 0 to 15
- 2–5 operations
- add, subtract, and multiply phrases from the training grammar
- a supported final-result question

The utility now validates input, computes the exact modulo-16 answer for supported programs, and reports:

- model answer
- validated answer
- `OK` or `MISMATCH`
- renderer confidence
- ABI-codebook confidence

The confidence values are not calibrated correctness probabilities. Invalid inputs should be rejected by the validator rather than forced into one of the 16 valid answer classes.

## Next step

The next major experiment is to repeat the ABI protocol on a qualitatively different synthetic reasoning domain, such as:

1. variable binding and symbolic substitution
2. propositional inference
3. graph reachability

The same separation between competence and compatibility should be preserved in every new domain.

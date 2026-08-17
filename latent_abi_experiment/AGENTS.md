# AGENTS.md — Latent Neural ABI Experiment

## Mission

Test whether a transformer-style system can be split at a fixed latent boundary such that independently trained computational blocks can be cold-swapped with little or no degradation, provided every block conforms to the same latent semantic API/ABI.

The core claim under test is:

> Independent conformance to a fixed latent contract can yield zero-shot computational interoperability across separately trained modules.

This repository currently evaluates that claim on a synthetic compositional arithmetic task. Do not generalize the result beyond this domain without additional experiments.

---

## Hardware / execution constraints

Primary target hardware:

- NVIDIA RTX 4070 Ti
- 12 GB VRAM
- CUDA PyTorch
- AMP enabled (`--amp auto`)

Keep proposed default experiments runnable on this hardware. Prefer sequential model-bank evaluation over keeping unnecessary module banks resident simultaneously.

---

## Current architecture

The system is split into three computational components:

```text
natural-language program
        |
        v
   frontend E_i
        |
        v
===========================
 fixed latent program ABI
===========================
        |
        v
    reasoner R_j
        |
        v
===========================
 fixed latent answer ABI
===========================
        |
        v
    renderer H_k
        |
        v
    answer class
```

The fixed ABI currently uses:

- `d_abi = 128`
- normalized continuous code vectors
- program slots containing operator, literal value, and slot-position information
- frozen answer code vectors
- arithmetic modulo 16
- 2–5 operations per program
- operations: add, subtract, multiply
- randomized English paraphrases at the frontend

Chance answer accuracy is `1 / 16 = 6.25%`.

The current historical reasoners are intentionally different:

- `R0`: 4-layer transformer
- `R1`: 2-layer transformer core recurrently applied 3 times

The cold-plug suite also supports:

- `gru`: 3-layer GRU + learned attention pooling
- `transformer6`: independently initialized 6-layer transformer

---

## Key files

- `experiment.py` — original paired / cross-play / anchored-ABI experiment
- `coldplug_test.py` — independent conformance and zero-shot cold-plug test
- `run_4070ti.sh` — standard experiment runner
- `run_replicates.sh` — original multi-seed replication runner
- `run_coldplug.sh` — three-process cold-plug runner
- `runs/latent_abi_full/abi.pt` — historical anchored-ABI checkpoint used in the completed cold-plug test

Expected original experiment outputs:

- `results.json`
- `swap_summary.csv`
- `{regime}_results.json`
- `{regime}.pt`

Expected cold-plug outputs:

- `abi_spec.pt`
- `r_new.pt`
- `results.json`

---

## Experimental regimes

### 1. Paired baseline

Train separate systems end-to-end:

```text
E0 -> R0 -> H0
E1 -> R1 -> H1
```

The interfaces have the same tensor shape but no interoperability objective.

Purpose: test whether same-shaped hidden states are sufficient for interchangeability. They are not expected to be.

### 2. Cross-play

Randomly compose frontend, reasoner, and head variants during training:

```text
E_i -> R_j -> H_k
```

with `i`, `j`, and `k` sampled independently.

Purpose: suppress private pairwise dialects without imposing an externally anchored representation.

### 3. Anchored ABI

Train each component independently against a frozen semantic codebook:

```text
frontend: English -> canonical program ABI
reasoner: canonical program ABI -> canonical answer ABI
head:     canonical answer ABI -> answer class
```

No gradients flow through neighboring module types during their ABI-specific training.

---

## Primary metrics

### Original swap penalty

For native and reasoner-swapped compositions:

```text
native  = E_i -> R_i -> H_i
swapped = E_i -> R_j -> H_i, j != i
```

Define:

```text
reasoner_swap_penalty = native_accuracy - swapped_accuracy
```

Lower is better. A near-zero penalty means the reasoner is interchangeable at that boundary.

Also track:

```text
all_combinations_std
```

Lower variance across arbitrary module compositions indicates stronger modularity.

### Cold-plug metric

For a newly trained reasoner `R_new`:

```text
oracle_accuracy = canonical ABI -> R_new -> frozen ABI decoder
coldplug_mean   = mean(E_i -> R_new -> H_k) over all historical E_i/H_k
```

Define:

```text
coldplug_delta = oracle_accuracy - coldplug_mean
```

Also compute:

```text
worst_combo_delta = oracle_accuracy - min(E_i -> R_new -> H_k)
```

Current conformance thresholds:

- `abs(coldplug_delta) <= 0.01`
- `worst_combo_delta <= 0.02`

---

## Observed results

### Quick profile

```text
    paired: native=0.1802 swapped=0.1242 penalty=+0.0560 combo_std=0.0359
 crossplay: native=0.1175 swapped=0.1240 penalty=-0.0065 combo_std=0.0110
       abi: native=0.2493 swapped=0.2495 penalty=-0.0002 combo_std=0.0060
            frontend ABI cosine=[0.9985471055772569, 0.9981740078396267]
            oracle reasoner acc=[0.254, 0.23633333333333334]
```

Interpretation:

- Paired training produced a measurable private-dialect swap penalty.
- Cross-play eliminated the penalty but had weak overall capability in this short run.
- Anchored ABI eliminated the penalty while performing substantially above chance.
- Frontend-to-ABI translation was already nearly exact.
- Reasoning competence, not frontend alignment, was the main capability bottleneck.

### Full profile

```text
    paired: native=0.2291 swapped=0.1048 penalty=+0.1244 combo_std=0.0608
 crossplay: native=0.2245 swapped=0.2233 penalty=+0.0013 combo_std=0.0043
       abi: native=0.3052 swapped=0.3045 penalty=+0.0006 combo_std=0.0102
            frontend ABI cosine=[0.9997804359436036, 0.9995292198181153]
            oracle reasoner acc=[0.2951, 0.3157]
```

Interpretation:

- The paired reasoner swap penalty increased to `12.44` percentage points.
- This is approximately a 54% relative loss from paired native accuracy.
- Cross-play retained near-zero swap penalty.
- Anchored ABI retained near-zero swap penalty and had the highest task accuracy of the three regimes in this run.
- Mean historical ABI oracle reasoner accuracy is `30.54%`, essentially identical to the full ABI pipeline accuracy (`30.52%`).
- The language interface therefore imposed approximately zero measurable capability tax in this experiment.

Do not treat the absolute accuracy difference between regimes as causal evidence for the ABI until training compute and optimization budgets are matched more carefully.

---

## Completed independent cold-plug result

A new `transformer6` reasoner was trained in a separate process against only the exported ABI specification.

Historical ABI fingerprint:

```text
39d5ead54a8fc8895f5b08c7a95f597dfb6cb5699c499475e9c4e4547668b865
```

Cold reasoner configuration:

```text
architecture: transformer6
d_abi:        128
layers:       6
seed:         17007
train_n:      100000
batch_size:   192
steps:        5500
lr:           0.0003
weight_decay: 0.01
grad_clip:    1.0
```

### Cold-plug metrics

```text
oracle_reasoner_accuracy: 0.2841
answer_abi_cosine:        0.4662539548

historical oracle reasoners:
  R0: 0.2951
  R1: 0.3157

frontend ABI cosine:
  E0: 0.9997804359
  E1: 0.9995292198

head exact-ABI accuracy:
  H0: 1.0
  H1: 1.0

frontend -> R_new -> ABI decoder:
  E0: 0.2837
  E1: 0.2857

canonical ABI -> R_new -> historical head:
  H0: 0.2815
  H1: 0.2749

full cold-plug combinations:
  E0 -> R_new -> H0: 0.2807
  E0 -> R_new -> H1: 0.2728
  E1 -> R_new -> H0: 0.2818
  E1 -> R_new -> H1: 0.2744

full_coldplug_mean: 0.277425
full_coldplug_std:  0.0038861131
coldplug_delta:     0.006675
worst_combo_delta:  0.0113

overall_pass: true
```

This passes both predefined criteria:

```text
abs(coldplug_delta) <= 0.01
worst_combo_delta   <= 0.02
```

Current evidence therefore supports the following limited-domain claim:

> A reasoner trained independently against the frozen latent contract can be inserted into historical frontend/head combinations without adapters or surrounding fine-tuning, with less than 1 percentage point mean degradation relative to its canonical-ABI oracle path.

This is evidence of interoperability on the synthetic arithmetic domain. It is not yet evidence for a general-purpose LLM latent ABI.

---

## Non-negotiable experimental invariants

These invariants are critical. Do not weaken them when modifying the code.

### Cold-plug process isolation

The cold-plug experiment must remain split into three independent processes:

1. `export-spec`
2. `train`
3. `eval`

The `train` process must never open the historical model checkpoint.

It may receive only an ABI-spec artifact containing:

- ABI tensors
- ABI/task metadata
- ABI fingerprint
- optional nominal training-budget metadata

It must not receive:

- historical frontend weights
- historical reasoner weights
- historical head/renderer weights
- historical hidden activations
- gradients through historical components

The current implementation explicitly refuses an ABI spec containing top-level `frontends`, `reasoners`, or `heads`. Preserve or strengthen this check.

### No adapters for the primary test

The primary cold-plug result must use:

```text
E_i -> R_new -> H_k
```

with:

- zero learned adapter at either ABI boundary
- zero calibration/fitting against historical endpoints
- zero surrounding fine-tuning

Adapter experiments are allowed only as separate secondary baselines and must never replace the identity-interface test.

### ABI identity

Preserve the SHA256 ABI fingerprint check when exporting, training, and evaluating. Fail hard on fingerprint mismatch.

### Do not optimize against the cold-plug evaluation set

The historical endpoint evaluation dataset must remain held out from `R_new` training and model selection. If hyperparameter sweeps are added, introduce a distinct validation set and preserve a final untouched test set.

### Report competence and compatibility separately

A small cold-plug delta from an incompetent model is not sufficient evidence.

Always report both:

- intrinsic/oracle task competence
- interface degradation

The intended long-term target is high competence plus low swap penalty.

---

## Reproduction commands

### Full original experiment

```bash
python experiment.py \
  --regime all \
  --profile full \
  --device cuda \
  --amp auto \
  --out runs/latent_abi_full
```

### Existing transformer6 cold-plug protocol

```bash
./run_coldplug.sh \
  runs/latent_abi_full/abi.pt \
  runs/coldplug_t6 \
  transformer6
```

### GRU cold-plug protocol

```bash
./run_coldplug.sh \
  runs/latent_abi_full/abi.pt \
  runs/coldplug_gru \
  gru
```

`run_coldplug.sh` must continue to launch each stage as a separate Python process.

---

# Next steps

Work through these roughly in priority order. Preserve all raw result JSON files and record git commit, seed, architecture, ABI fingerprint, and command line for every reported run.

## P0 — Replicate cold-plug interoperability across architectures and seeds

### P0.1 Run the GRU cold-plug test

The strongest immediate test is architectural separation from transformers.

Run at least the same nominal training budget as the completed `transformer6` test.

Primary question:

```text
Does GRU oracle competence survive zero-shot insertion through the same historical latent ABI?
```

Required metrics:

- oracle accuracy
- answer ABI cosine
- full cold-plug mean/std
- coldplug delta
- worst combo delta
- every E_i/H_k combination
- frontend-only boundary decomposition
- renderer-only boundary decomposition

Do not reject the ABI solely because GRU oracle accuracy is lower than transformer accuracy. The compatibility question is whether composed performance tracks that architecture's own oracle performance.

### P0.2 Multi-seed cold-plug replication

Run at least 5 seeds for each of:

- `transformer6`
- `gru`

Prefer 10 seeds if runtime is practical.

Report:

```text
mean oracle accuracy
mean cold-plug accuracy
mean coldplug_delta
std coldplug_delta
95% confidence interval for coldplug_delta
mean worst_combo_delta
pass rate under predefined criteria
```

Do not select only successful seeds.

### P0.3 Add ABI classification margin metrics

Absolute answer-vector cosine was only `0.4663` for the successful `transformer6` cold plug. This suggests that functional ABI compatibility may depend on decision regions rather than exact vector matching.

For each example compute:

```text
target_cos = cos(z, answer_code[y])
wrong_cos  = max_{j != y} cos(z, answer_code[j])
abi_margin = target_cos - wrong_cos
```

Report at least:

- mean / median target cosine
- mean / median nearest-wrong cosine
- mean / median margin
- margin accuracy (`margin > 0`)
- margin quantiles: p01, p05, p25, p50, p75, p95, p99
- margin conditional on correct vs incorrect predictions
- same metrics for historical reasoners and each new cold-plug architecture

Also evaluate whether historical renderer failures correlate with small ABI margins.

### P0.4 Bootstrap uncertainty on endpoint degradation

For cold-plug evaluation, add paired bootstrap confidence intervals over examples for:

```text
oracle_accuracy - coldplug_accuracy
```

This is preferable to comparing independent binomial intervals because oracle and cold-plug predictions are evaluated on the same examples.

Keep the existing point metrics unchanged for backward comparability.

---

## P1 — Strengthen causal evidence that the ABI, not training artifacts, produces interoperability

### P1.1 Compute-matched original regimes

The current paired, cross-play, and ABI regimes use different step counts and optimization dynamics.

Add a compute-controlled comparison where feasible:

- approximately equal optimizer updates per trainable parameter/module
- same train dataset size
- same evaluation set
- same model-family parameter budgets
- same AMP / optimizer configuration

Retain the existing experiment as the historical baseline; add a new profile rather than silently changing old settings.

Key question:

```text
Does anchored ABI retain near-zero swap penalty when optimization budgets are matched?
```

### P1.2 Train higher-competence reasoners

Current oracle reasoning accuracy is only ~28–32% on a 16-way task.

The desired stronger demonstration is:

```text
oracle accuracy >= 80%
abs(coldplug_delta) <= 1 percentage point
worst_combo_delta <= 2 percentage points
```

Explore, while staying within 12 GB VRAM:

- more reasoning steps
- curriculum by operation count
- larger reasoner width
- recurrent/iterative reasoner depth
- intermediate latent state supervision derived from known arithmetic execution
- improved optimizer schedule
- balanced operation/program sampling

When adding intermediate supervision, ensure it is defined only in terms of canonical task/ABI semantics and does not expose historical module internals.

### P1.3 Symmetric independent frontend cold plug

Freeze the historical ABI, reasoners, and heads.

In a separate process train `E_new` only against:

```text
language -> canonical program ABI
```

Then cold-plug:

```text
E_new -> R_i -> H_k
```

with zero downstream tuning.

Report:

- frontend ABI cosine
- exact/slot semantic decoding accuracy if available
- full downstream accuracy against every historical `R_i/H_k`
- degradation relative to feeding canonical program ABI into the same `R_i/H_k`

### P1.4 Symmetric independent renderer/head cold plug

Train `H_new` only against canonical answer ABI vectors.

Then evaluate:

```text
E_i -> R_j -> H_new
```

without training `H_new` on historical reasoner outputs.

This matters because the current cold-plug decomposition suggests the renderer side contributes more degradation than the frontend side.

### P1.5 Full independently developed stack

After `E_new`, `R_new`, and `H_new` can each independently conform to the same frozen ABI, train all three in separate processes with no cross-module gradients, ideally from separate seeds and architecture choices.

Then evaluate:

```text
E_new -> R_new -> H_new
```

and all cross-combinations with historical modules.

This is a stronger analogue of independently developed software components conforming to an ABI.

---

## P2 — Test whether the ABI survives task and architecture changes

### P2.1 New reasoning domains

Add synthetic tasks where the canonical semantics are exactly known. Recommended order:

1. variable binding / symbolic substitution
2. propositional inference
3. graph reachability
4. comparison/sorting over small sets
5. finite-state execution / toy programs

For every new task preserve the same experimental structure:

```text
paired vs cross-play vs anchored ABI
then independent cold-plug test
```

Do not mix task-generalization claims with ABI-interoperability claims. Measure them separately.

### P2.2 More reasoner architecture diversity

Candidate reasoners:

- GRU / LSTM
- small state-space model
- recurrent transformer with variable iterations
- MLP-Mixer-like sequence model
- small MoE reasoner

The external ABI shape and semantics must remain unchanged for a valid cold-plug comparison.

### P2.3 Vary reasoner parameter count

Test whether ABI compatibility survives large capacity differences.

For example:

```text
small  ~0.25x historical reasoner params
medium ~1x
large  ~2-4x
```

Report competence and compatibility independently.

---

## P3 — Characterize what the latent ABI actually represents

### P3.1 Boundary perturbation curves

Evaluate robustness to controlled perturbations without retraining:

```text
z' = normalize(z + sigma * epsilon)
```

Sweep `sigma` and plot/report accuracy for:

- canonical ABI -> reasoner
- frontend-produced ABI -> reasoner
- reasoner answer state -> renderer

Compare historical and cold-plug modules.

### P3.2 Coordinate-system controls

The hypothesis depends on a fixed basis/contract.

As negative controls, apply at evaluation time:

- random orthogonal rotation of the ABI
- random dimension permutation
- sign flips
- anisotropic rescaling before renormalization

without compensating downstream modules.

Performance should degrade strongly if modules genuinely depend on the standardized coordinate system.

Then test compensated transforms (`Q` on producer side and `Q^-1` on consumer side) as a sanity check.

### P3.3 Codebook geometry / equivalence regions

Because successful interoperability occurs with relatively modest answer-code cosine, study the geometry of accepted output regions.

Measure:

- class centroids of reasoner outputs
- within-class covariance
- distance to canonical code vectors
- cross-architecture representation similarity
- historical-head decision boundaries around canonical answer vectors

Do not infer semantic meaning from probes alone; prioritize causal perturbations and downstream functional equivalence.

### P3.4 ABI bandwidth ablation

Sweep `d_abi`, for example:

```text
32, 64, 96, 128, 192, 256
```

Measure:

- oracle capability
- frontend ABI fidelity
- cold-plug degradation
- cross-combination variance

Goal: estimate the minimum bandwidth required for competence and interoperability.

---

## P4 — Versioning and backward compatibility

### P4.1 ABI v2 without changing v1 modules

Create a second ABI version with an explicit version identifier.

Possible controlled changes:

- new frozen prototypes
- additional typed slot
- added metadata field
- wider latent dimension

Do not overwrite ABI v1.

Test:

- v1 module with v1 ABI: must remain unchanged
- v2 module with v2 ABI: normal conformance
- v2 module with v1 ABI: should fail unless explicitly designed as backward compatible

### P4.2 Learned-then-frozen ABI

The current ABI codebook is random and frozen.

Test a codebook that is first learned from a separate canonical semantic objective and then frozen permanently before module development.

Critical rule: once frozen, new module training must not update the ABI.

Compare swapability and competence against the random frozen codebook.

---

## Recommended acceptance criteria for stronger claims

### Minimal interoperability result

```text
oracle accuracy materially above chance
abs(mean coldplug_delta) <= 0.01
worst_combo_delta <= 0.02
multiple independent seeds
```

### Strong synthetic ABI result

Target:

```text
oracle accuracy >= 0.80
mean coldplug_delta <= 0.01
worst_combo_delta <= 0.02
>= 5 seeds
>= 3 substantially different reasoner architectures
independently trained frontend and renderer also cold-plug successfully
```

### Generality evidence

Before claiming a general latent computational ABI, require successful independent cold-plug results on multiple qualitatively different reasoning tasks.

---

## Reporting requirements

Every new experiment should persist a machine-readable JSON containing at least:

```text
experiment type
UTC timestamp if convenient
git commit SHA if repository is under git
ABI schema version
ABI fingerprint
architecture metadata
parameter count
seed
training examples
optimizer steps
batch size
optimizer / LR / weight decay
AMP dtype
peak VRAM if available
eval dataset seed and size
oracle accuracy
ABI cosine metrics
ABI margin metrics
all endpoint-combination accuracies
coldplug mean/std
coldplug delta
worst-combination delta
pass/fail thresholds and result
```

Never overwrite a prior result directory by default. Prefer run directories encoding architecture and seed.

Suggested pattern:

```text
runs/coldplug_transformer6_seed17007/
runs/coldplug_transformer6_seed17017/
runs/coldplug_gru_seed17007/
```

---

## Implementation guidance for Codex

When making changes:

1. Preserve existing CLI behavior unless there is a clear reason to change it.
2. Prefer additive commands/options over mutating historical experiment definitions.
3. Keep historical result files reproducible.
4. Add assertions that enforce experimental isolation rather than relying on comments.
5. Keep evaluation deterministic for a given seed where practical.
6. Avoid importing or constructing language/frontend data in the independent reasoner-training path.
7. Do not allow endpoint checkpoint paths in the `train` subcommand.
8. Keep ABI fingerprint verification mandatory.
9. Make failure modes explicit; exit nonzero on conformance-contract violations.
10. Print enough run metadata to reconstruct every experiment.
11. Keep defaults safe for 12 GB VRAM.
12. When introducing a larger experiment, provide a smaller smoke profile first.

---

## Immediate Codex work queue

If no other instruction is provided, do the following next:

1. Add ABI margin diagnostics and paired-bootstrap confidence intervals to `coldplug_test.py` without breaking existing JSON fields.
2. Add a multi-seed cold-plug runner that executes both `gru` and `transformer6` sequentially and writes an aggregate CSV/JSON.
3. Run/prepare the GRU replication protocol with the same nominal budget as the completed transformer6 cold plug.
4. Add a compute-matched experiment profile for paired/cross-play/ABI as a new profile; do not change the historical `full` profile.
5. Add an independent-frontend cold-plug command using a process-isolation pattern analogous to `R_new`.
6. Add an independent-head cold-plug command.
7. Only after the above, focus on improving oracle reasoner accuracy toward >=80% while preserving ABI compatibility.

For each step, retain the original result metrics so comparisons remain possible.

---

## Current bottom line

Observed results show three distinct phenomena:

1. Same-shaped hidden tensors alone are not an API: paired modules developed a large swap penalty (`+0.1244` on the full profile).
2. Cross-play can suppress private latent dialects (`+0.0013` full-profile swap penalty) even without an externally anchored codebook.
3. A frozen semantic ABI supports independent cold-plug development: the separately trained 6-layer transformer reasoner achieved `0.2841` oracle accuracy and `0.277425` mean historical-endpoint accuracy, for a `0.006675` mean cold-plug delta and `0.0113` worst-combination delta, passing the predeclared thresholds.

The next objective is not merely to reproduce a near-zero swap penalty. It is to demonstrate the conjunction:

```text
high reasoning competence
+ independent module development
+ architecture diversity
+ zero-shot interchangeability
+ reproducibility across seeds and tasks
```

That conjunction is the strongest test of the neural-ABI hypothesis.

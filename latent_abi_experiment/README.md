# Latent ABI swapability experiment

This tests the hypothesis:

> A reasoning block can be replaced at a fixed latent boundary with little degradation if the boundary is treated as a semantic neural ABI rather than only a same-shaped hidden tensor.

The experiment uses a synthetic compositional arithmetic language so the semantic state is known exactly. Programs contain 2-5 operations (`add`, `subtract`, `multiply`) evaluated modulo 16, rendered through randomized English paraphrases.

## Three regimes

1. **paired** — two independently initialized `frontend -> reasoner -> head` systems are trained end-to-end. Their boundary tensors have the same shape, but no interoperability objective. This is the private-dialect baseline.
2. **crossplay** — banks of frontends, reasoners, and heads are randomly cross-composed on every update. No external ABI target is provided.
3. **abi** — every module is trained independently against a **frozen continuous codebook**:
   - frontend: English -> canonical program slots
   - reasoner: canonical program slots -> canonical answer state
   - renderer/head: canonical answer state -> answer class

Reasoner variants intentionally differ internally: variant 0 is a 4-layer transformer; variant 1 is a 2-layer transformer core recurrently applied 3 times. Their external ABI is identical.

## Primary falsifiable metric

For each system `i`, evaluate:

- native: `E_i -> R_i -> H_i`
- swapped: `E_i -> R_j -> H_i`, where `j != i`

Then compute:

`reasoner_swap_penalty = native_accuracy - swapped_accuracy`

The hypothesis predicts:

- paired: large positive swap penalty
- crossplay: materially smaller penalty
- abi: near-zero penalty, provided the frontend and reasoners individually satisfy the ABI

Also inspect `all_combinations_std`; lower variance across arbitrary module compositions means stronger modularity.

## Hardware target

Defaults are intentionally small for a 12 GB GPU:

- ABI width: 128
- frontend width: 192, 2 transformer layers
- reasoner: 4 layers, or 2 layers repeated 3x
- 2 variants per module type
- sequence length: 64
- quick batch size: 128
- AMP enabled automatically on CUDA

Only one regime bank is resident at a time. The project has no dataset download and depends only on PyTorch.

## Run

Install a CUDA-enabled PyTorch build appropriate for your system, then:

```bash
pip install -r requirements.txt
./run_4070ti.sh
```

Or directly:

```bash
python experiment.py \
  --regime all \
  --profile quick \
  --device cuda \
  --amp auto \
  --out runs/latent_abi_quick
```

For a minimal correctness check:

```bash
python experiment.py --regime all --profile smoke --device cpu --amp off --out runs/smoke
```

For a larger training budget:

```bash
python experiment.py --regime all --profile full --device cuda --amp auto --out runs/latent_abi_full
```

## Outputs

Each run writes:

- `results.json` — all metrics and combination accuracies
- `swap_summary.csv` — compact native/swapped comparison
- `{regime}_results.json` — per-regime metrics
- `{regime}.pt` — module and ABI checkpoints

For the anchored ABI regime, two diagnostics matter before interpreting swap results:

- `frontend_abi_cosine` should be high.
- `oracle_reasoner_accuracy` (exact ABI -> reasoner -> frozen ABI decoder) should be high.

If either is poor, a large composed swap penalty is not evidence against modularity; it means a module did not learn the contract.

## Strong success criterion

The strongest result is not merely good cross-play. It is:

1. Train `E_0`, `H_0`, and ABI.
2. Freeze them completely.
3. Train a new reasoner from a new seed or architecture using only canonical ABI examples.
4. Insert it as `E_0 -> R_new -> H_0` with **zero adapter or surrounding fine-tuning**.
5. Measure relative degradation against `E_0 -> R_0 -> H_0`.

The provided `abi` regime approximates this by training all ABI modules independently with no neighboring-module gradients.

## Suggested extensions after the first run

- Train a third reasoner in a separate process/checkpoint after the original system is frozen.
- Replace the arithmetic task with variable binding, graph reachability, or propositional inference.
- Increase paraphrase diversity while keeping canonical program state fixed.
- Add a narrow read-only literal/source-memory channel for exact-string tasks.
- Replace the frozen random codebook with learned-but-frozen ABI prototypes, then test backward compatibility across versions.

## Replication across random seeds

A single seed is not enough to claim interoperability. Run three independent seeds sequentially:

```bash
./run_replicates.sh
```

This writes `runs/replicates/aggregate.csv` with the mean and standard deviation of the reasoner swap penalty. The key comparison is whether the ABI regime's swap penalty stays near zero across seeds while the paired baseline remains materially positive.

## Cold-plug ABI conformance test

`coldplug_test.py` implements the stronger independent-conformance test in three separate processes:

1. `export-spec`: extracts only the frozen ABI tensors and task contract from the historical `abi.pt` checkpoint.
2. `train`: trains a fresh `R_new` using only canonical ABI program/answer tensors. It refuses specs containing frontend, historical reasoner, or renderer weights.
3. `eval`: loads the finished `R_new` together with the frozen historical frontends/renderers and performs zero-shot cold insertion with no adapter or fine-tuning.

For the full-profile checkpoint:

```bash
./run_coldplug.sh runs/latent_abi_full/abi.pt runs/coldplug_gru gru
```

The default `gru` reasoner is intentionally architecturally different from the original transformer reasoners. You can also test an independently initialized deeper transformer:

```bash
./run_coldplug.sh runs/latent_abi_full/abi.pt runs/coldplug_t6 transformer6
```

The primary outputs in `results.json` are:

- `oracle_reasoner.accuracy`: canonical ABI -> `R_new` -> frozen ABI decoder.
- `full_coldplug_mean`: mean accuracy over every historical `E_i -> R_new -> H_k` combination.
- `coldplug_delta`: oracle accuracy minus full cold-plug mean.
- `worst_combo_delta`: oracle accuracy minus the weakest endpoint combination.
- `criteria.overall_pass`: default criterion is `abs(coldplug_delta) <= 0.01` and worst-combination degradation `<= 0.02`.

The report also decomposes endpoint effects with `E_i -> R_new -> ABI decoder` and `ABI -> R_new -> H_k`, so a failure can be localized to the frontend boundary, renderer boundary, or the new reasoner itself.

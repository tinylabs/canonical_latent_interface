# Latent ABI experiments

This project tests whether a reasoning model can communicate with a language frontend through a fixed semantic latent interface: a latent ABI.

The central experiment uses synthetic modular arithmetic. A program starts with a value from 0–15, applies 2–5 additions, subtractions, or multiplications, and evaluates modulo 16. The frontend maps text to ABI slots, the reasoning block maps ABI slots to an answer state, and an output head maps that state to an answer.

```text
text frontend → canonical ABI slots → reasoning block → answer state → output head
```

The ABI is a frozen continuous codebook containing operator, literal, position, and answer vectors. This lets us test module replacement and information loss independently of ordinary hidden-state compatibility.

## Repository layout

- `latent_abi_experiment/` — historical end-to-end swapability and cold-plug experiment.
- `abi_framework/` — reusable diagnostics, capacity sweeps, calculator frontend, probes, and web GUI.
- `latent_abi_experiment/AGENTS.md` — experiment-specific operating instructions.
- `abi_framework/README.md` — detailed framework commands and recorded results.
- `latent_abi_experiment/README.md` — detailed historical experiment documentation.

Generated checkpoints, run reports, caches, and virtual environments are excluded by the root [`.gitignore`](.gitignore).

## Requirements

The experiments use Python and PyTorch. A CUDA-enabled PyTorch installation is recommended; the experiments have been run on an NVIDIA RTX 4070 Ti.

The historical experiment includes its dependency list:

```bash
python -m pip install -r latent_abi_experiment/requirements.txt
```

Check GPU access with:

```bash
nvidia-smi
latent_abi_experiment/.venv/bin/python -c "import torch; print(torch.cuda.is_available())"
```

Use the project virtual environment if available. Otherwise replace `latent_abi_experiment/.venv/bin/python` below with `python`.

## Run the historical experiment

The quick profile runs all three regimes: paired private interfaces, crossplay, and frozen-ABI training.

```bash
cd latent_abi_experiment
./run_4070ti.sh
```

Or run directly from the repository root:

```bash
latent_abi_experiment/.venv/bin/python latent_abi_experiment/experiment.py \
  --regime all --profile full --device cuda --amp auto \
  --out latent_abi_experiment/runs/latent_abi_full
```

For a CPU smoke test:

```bash
latent_abi_experiment/.venv/bin/python latent_abi_experiment/experiment.py \
  --regime all --profile smoke --device cpu --amp off \
  --out latent_abi_experiment/runs/smoke
```

The main metric is the accuracy drop when independently trained frontends, reasoners, and heads are swapped. A small ABI swap penalty indicates that the modules learned a shared contract rather than private hidden-state conventions.

## Framework diagnostics

The framework can enumerate the domain, inspect ABI geometry, and train width/structure sweeps:

```bash
latent_abi_experiment/.venv/bin/python -m abi_framework.diagnostics enumerate

latent_abi_experiment/.venv/bin/python -m abi_framework.diagnostics geometry \
  --widths 32 64 128 256 --out abi_framework/runs/abi_geometry.json

latent_abi_experiment/.venv/bin/python -m abi_framework.diagnostics sweep \
  --widths 64 128 256 --steps 22000 --curriculum --intermediate \
  --device cuda --out abi_framework/runs/width_sweep.json
```

The framework also supports causal ABI-field ablations with `--mode no_operator`, `--mode no_value`, or `--mode no_position`.

## Calculator frontend

The calculator frontend uses strict left-to-right semantics. It intentionally does not implement conventional operator precedence:

```text
1 + 2 * 3 = 9
```

Train and save a calculator frontend checkpoint:

```bash
latent_abi_experiment/.venv/bin/python abi_framework/calculator_frontend.py \
  --abi abi_framework/runs/abi256.pt \
  --reasoner abi_framework/runs/reasoner256_seed67017.pt \
  --head abi_framework/runs/head256_seed57007/h_new.pt \
  --out abi_framework/runs/calculator_frontend256.json \
  --save-model abi_framework/runs/calculator_frontend256.pt \
  --device cuda
```

## Web GUI

Start the local calculator GUI with a named frontend:

```bash
latent_abi_experiment/.venv/bin/python abi_framework/web_gui.py \
  --frontend calculator=abi_framework/runs/calculator_frontend256_seed77007.pt \
  --device cuda
```

Open [http://127.0.0.1:8765](http://127.0.0.1:8765). To expose multiple compatible calculator frontends in the selector, repeat `--frontend`:

```bash
--frontend seed1=path/to/frontend1.pt \
--frontend seed2=path/to/frontend2.pt
```

If the browser is outside the machine running the server, bind explicitly with `--host 0.0.0.0` and use the machine’s reachable address.

## Information probes

To measure what survives in the reasoning block’s final vector:

```bash
latent_abi_experiment/.venv/bin/python abi_framework/probes.py \
  --reasoner abi_framework/runs/reasoner256_seed67017.pt \
  --abi abi_framework/runs/abi256.pt \
  --device cuda \
  --out abi_framework/runs/reasoner256_probes.json
```

The probes train frozen-representation linear and MLP classifiers for final answers, intermediate states, literals, operators, program length, and start values. Probe accuracy above the majority baseline indicates that the corresponding information is decodable from the reasoning output.

## Current headline results

The strongest canonical 256-dimensional reasoner runs used a 44,000-step curriculum with intermediate execution-state supervision:

| Seed | Accuracy |
|---:|---:|
| 67017 | 99.79% |
| 67027 | 99.93% |
| 67037 | 99.96% |

The independent 256-ABI frontend/reasoner/head combinations reached roughly 99.5–99.6% in the tested matrix. These results are for the limited synthetic arithmetic domain and do not establish general reasoning ability.

The latest final-vector probes found approximately 99.8% final-answer decodability, 79% decodability for the penultimate execution state, and near-chance recovery of original literals, start values, and program length. This suggests the reasoner preserves some recent intermediate state information while compressing away most source details.

## Extending to another domain

Add a domain adapter that provides:

1. An exact semantic executor.
2. Program generation or enumeration.
3. A frozen ABI constructor and decoder.
4. Canonical training and held-out tensors.
5. Optional frontend, reasoner, and output-head factories.

Then reuse the framework’s geometry, capacity, ablation, cold-plug, and representation-probe diagnostics.

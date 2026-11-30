# SpiderTrace

[![Unitary Foundation](https://img.shields.io/badge/Supported%20By-UNITARY%20FOUNDATION-brightgreen.svg?style=for-the-badge)](https://unitary.foundation)

SpiderTrace is a research project on neural decoders for quantum error correction, supported by the Unitary Foundation. It asks how much each design choice in a graph neural network (GNN) decoder is really worth. Each choice is measured as a change in logical error rate on a stored test set, under a protocol that survives GPU run-to-run noise, and then translated into units of training data.

The repository has two parts:

1. **The `spidertrace` package:** a small engine that traces how Pauli X, Y and Z errors propagate through Clifford circuits, and renders each step as a ZX diagram (via PyZX). See [The `spidertrace` package](#the-spidertrace-package).
2. **The decoder study:** a GNN decoder for the rotated surface code that reads the detector error model (DEM) matching graph, plus the tools to compare design choices fairly: stored test sets, matching baselines on the same shots, repeated runs and a decision rule. See [The decoder study](#the-decoder-study).

**Status.** The study is in progress, so this README describes the code and the method, not the results. Every run and its current interpretation are logged in [`results/LOG.md`](results/LOG.md). The decoder code currently lives in scripts at the repository root; packaging it as part of the library is planned.

---

## The `spidertrace` package

### Scope

Supported:

- Gates: `H`, `CNOT`, `CZ`
- Errors: single-qubit `X`, `Y`, `Z` on any number of qubits (Y also arises from propagation)
- Output: a per-gate trace of the Pauli frame, plus ZX diagrams of each step

Not supported:

- State simulation
- Non-Clifford gates (T, arbitrary rotations), `S`, `SWAP`, measurement and reset

Propagation is conjugation, `P → U P U†`, with global phases ignored. The engine does not decode or correct errors.

### Installation

```bash
git clone https://github.com/Hope-Alemayehu/SpiderTrace.git
cd SpiderTrace
pip install -e .          # installs spidertrace + pyzx
```

This installs one command, `spidertrace`, which runs the built-in ZX example (see [ZX diagram output](#zx-diagram-output)).

### Python API

```python
from spidertrace import Gate, PauliError, propagate_errors, save_complete_visualization

circuit = [Gate("H", (0,)), Gate("CNOT", (0, 1)), Gate("CZ", (0, 1))]
errors  = [PauliError(0, "X")]

trace = propagate_errors(circuit, errors)     # list[TraceStep], one per gate
for step in trace:
    print(step.gate.name, step.errors_after)  # errors_after: {qubit: "X" | "Y" | "Z"}

save_complete_visualization(circuit, errors, trace, "my_circuit")  # PNGs
```

`propagate_errors` keeps at most one Pauli per qubit. When a gate cancels a Pauli, that qubit is dropped from the dict.

### Propagation rules

**H**: `X ↔ Z`, `Y → Y`

**CNOT** (control `c`, target `t`). The rule is implemented in the symplectic (x, z) form: `x_t ^= x_c`, `z_c ^= z_t`.

| Input | Output |
|---|---|
| X_c | X_c X_t |
| Z_t | Z_c Z_t |
| X_t | X_t |
| Z_c | Z_c |
| X_c Z_t | Y_c Y_t |

Y inputs are handled by the same rule, e.g. `Y_c → Y_c X_t`.

**CZ** (symmetric). The full 16-entry conjugation table is in [engine.py](spidertrace/engine.py). The main cases:

| Input | Output |
|---|---|
| X_c | X_c Z_t |
| X_t | Z_c X_t |
| Z_c / Z_t | unchanged |
| Y_c | Y_c Z_t |
| Y_t | Z_c Y_t |
| X_c X_t | Y_c Y_t |

### ZX diagram output

[zx_visual.py](spidertrace/zx_visual.py) produces:

1. the clean circuit
2. the circuit with the initial errors
3. one diagram after each gate

```bash
spidertrace                            # built-in example: H(0), CNOT(0,1), X on q0
python -m spidertrace.display_all_zx   # the same, without installing the command
python -m tests.test_custom            # interactive circuit builder (stdin prompts)
```

---

## The decoder study

### The question

GNN decoders can beat matching decoders, but only with a lot of training data, and design choices are often compared by single runs whose differences are smaller than the run-to-run noise. This study takes one GNN on the matching graph and changes one thing at a time:

- **The backbone:** plain message passing vs residual connections, LayerNorm, or both
- **The readout:** pooling over all nodes vs fired nodes only
- **Auxiliary training targets** built from Pauli propagation: none, the fired faults' Paulis where they occurred (Raw), or the same Paulis propagated to the end of the circuit (ZX)
- **The data:** a fixed training set reused every epoch vs fresh shots every epoch, and the size of the training set
- **The code size:** distance 3, 5 and 7

Each change is reported as a logical error rate (LER per shot) with its spread over runs, whether it passes the decision rule, how it compares with MWPM and correlated matching on the same shots, and, where the scaling curves allow it, what the change is worth in training data.

### Pipeline ([qec_zx_dataset.py](qec_zx_dataset.py))

- **Circuit**: Stim rotated surface-code memory-Z circuit, `rounds = d`, with uniform circuit-level depolarizing noise `p`. Noise is applied after Clifford gates, before each round on data qubits, before measurement and after reset.
- **Single source of truth**: each shot comes from one call to the (non-decomposed) DEM sampler with `return_errors=True`. The detector pattern, logical label and both aux targets therefore come from the same set of fired DEM errors. `raw_target` and `zx_target` have identical shape `(num_qubits, 4)` (one-hot over I/X/Y/Z) and differ only in whether propagation is applied.
- **Propagation seam**: `ZXPropagator` has two implementations:
  - `ReferenceZXPropagator`: Stim `FlipSimulator`. This is the default in `build_fault_tables`, and it is what the training runs use.
  - `SpiderTraceAdapter`: drives `spidertrace.engine.propagate_errors` over the circuit's gate layers. It handles `R`/`MR` resets as `X→I, Y→Z, Z→Z`. `python qec_zx_dataset.py` validates it against the reference on single-qubit data faults at layer boundaries. To use it, pass `propagator=SpiderTraceAdapter(circ)` to `build_fault_tables` or `make_dataloader`.
- **Decoding graph** (`build_dem_graph`): a fixed graph derived from the decomposed DEM, i.e. the graph MWPM decodes on. It has one node per detector plus a single boundary node. Parallel mechanisms are XOR-merged. Edge weight is `-log(p/(1-p))`. Only the `fired` feature changes from shot to shot.
  - Node features: `[fired, x, y, t, is_boundary]`
  - Edge features: `[w_norm, dx, dy, dt, is_boundary_edge, flips_obs]`
- **Graph variants** ([graph_variants.py](graph_variants.py)): optional rewrites of that graph (per-round boundary nodes, sublattice types) for the ablation. The default graph is unchanged.

### Model ([gnn_models.py](gnn_models.py))

- **Backbone**: a linear node encoder, then message-passing layers (`GINEConv`, hidden size 96, 2-layer MLP, dropout 0.1; 4 layers by default), then a readout that pools the node states into one vector.
- **Heads**:
  - Flip head: predicts whether the logical observable flipped
  - Aux head (Raw/ZX only): predicts each qubit's Pauli (I/X/Y/Z); used only in training
- **Loss**: `BCE(flip) + λ · mean per-qubit CE(aux)`.

At inference every model predicts the logical flip from the syndrome graph alone.

The backbone options, all set from `qec_run.py`:

| Flag | Choices | Default |
|---|---|---|
| `--residual` | each layer adds to the node state: `x = x + relu(norm(conv(x)))` | off: `x = relu(norm(conv(x)))` |
| `--norm` | `none`, `layer` (LayerNorm after each layer) | `none` |
| `--readout` | `add-mean-max`, `mean-max`, `fired` (pool fired nodes only) | `add-mean-max` |
| `--head` | `linear`, `mlp` | `linear` |
| `--depth` | number of message-passing layers | 4 |
| `--boundary`, `--sublattice-types` | graph variants | the original graph |

### Training and evaluation ([qec_run.py](qec_run.py))

`qec_run.py` is the experiment runner. Every run writes a timestamped JSON with its provenance: git commit, dirty flag, full config, seeds and library versions.

- **Arms**: `--arms A Raw ZX` (any subset). Raw and ZX sweep the same λ grid (`--lambdas`), and λ is selected by validation LER.
- **Training data**: `--train-shots N` sets the training-set size (sets are nested: a smaller set is the start of a larger one). `--fresh-train` draws `N` new shots every epoch instead of reusing one set ([fresh_data.py](fresh_data.py)).
- **Recipe**: `--lr`, `--lr-schedule constant|cosine`, `--lr-min`, `--grad-clip`, `--epochs`, `--patience`. The weights restored at the end are those of the best validation-loss epoch.
- **Stored test sets**: `--eval-set data/eval_d{3,5,7}_p0.003_seed12347_200k.npz` scores every model on the same stored shots, made once by [export_eval_set.py](export_eval_set.py). On load, plain MWPM must reproduce the error count stored in the file, which fingerprints the set. Stim's seeded sampling is not portable across platforms, so the stored files are the canonical test sets.
- **Baselines on the same shots**: MWPM and correlated matching (PyMatching, `enable_correlations=True`).
- **Paired comparisons**: each model, and each baseline, records the indices of the test shots it got wrong, so runs from separate processes can be compared shot by shot. Each run can save its best weights and test-set probabilities for later analysis.
- **Repeated runs**: identical trainings on a GPU do not give identical models, so every configuration is run 3 times and two configurations are compared with a cross-run decision rule: every run of one beats every run of the other on the stored test set, and the mean gap is larger than the run-to-run range of either (implemented in [analysis/phase3_s3_details.py](analysis/phase3_s3_details.py)). Runs that never trained (a constant output) are reported separately.
- **Guards**: `--expect-mwpm-errors K` stops a run before training unless MWPM makes exactly `K` errors on the 7,500-shot test split, so a run on a platform that draws different shots fails early. `--resume` continues an interrupted run from its checkpoint.

### Running

```bash
pip install stim pymatching torch torch_geometric scipy matplotlib   # tested: stim 1.16.0, pymatching 2.4.0, torch 2.10–2.11, PyG 2.7

python qec_zx_dataset.py                         # pipeline smoke test + SpiderTrace adapter validation
python gnn_models.py --dry-run                   # short d=3 sanity check of all three arms

# one configuration, 3 runs: residual + LayerNorm, fresh data, cosine schedule, stored test set
python qec_run.py --d 5 --p 0.003 --shots 50000 --split-seed 12345 \
    --train-shots 300000 --fresh-train --arms A --seeds 0 1 2 \
    --residual --norm layer \
    --epochs 60 --patience 60 --lr 1e-3 --lr-schedule cosine --lr-min 1e-5 --grad-clip 1.0 \
    --eval-set data/eval_d5_p0.003_seed12347_200k.npz --expect-mwpm-errors 36 \
    --device cuda --outdir results/my_run

python export_eval_set.py --d 5 --p 0.003 --shots 200000 --out eval.npz   # make a stored test set
python evaluate_mwpm_circuit.py                  # MWPM baseline, circuit-level noise
```

The value 36 for `--expect-mwpm-errors` is the fingerprint of the d=5, p=0.003 split as Colab and Kaggle draw it (see [Known issues](#known-issues)). [`results/LOG.md`](results/LOG.md) records the exact command of every run.

### Tests

```bash
MPLBACKEND=Agg pytest -v --durations=15
```

The tests cover the propagation engine (H, CNOT and CZ, including Y inputs), ZX visual generation, the consistency of the ZX targets with the logical label, the correlated-matching baseline, the backbone and training options, checkpoint resume, fresh-data batching and the stored-test-set outputs. `tests/test_custom.py` is an interactive script and is skipped. `tests/conftest.py` forces the Agg backend so no test opens a plot window.

### Earlier versions (legacy)

- **The original three-arm comparison** (`gnn_models.py --mcnemar`, `validate_dem_graph.py`): GNN-A vs GNN-Raw vs GNN-ZX with λ selected by validation loss and metrics on the validation split. `qec_run.py` replaced it.
- **The MLP baseline** ([generate_dataset.py](generate_dataset.py), [train.py](train.py), [evaluate_mwpm.py](evaluate_mwpm.py), [plot_result.py](plot_result.py)): an MLP on data-qubit noise only (`rounds = 2`), with ZX features from SpiderTrace. Kept for reference.

---

## Project structure

```
SpiderTrace/
├── spidertrace/              # the package
│   ├── circuit.py            #   Gate
│   ├── error.py              #   PauliError
│   ├── engine.py             #   propagate_errors, TraceStep, gate rules
│   ├── zx_visual.py          #   ZX diagram generation (PyZX)
│   └── display_all_zx.py     #   example: all diagrams for one circuit (the `spidertrace` command)
├── tests/                    # pytest suite; test_custom.py is interactive
│
├── qec_zx_dataset.py         # circuit-level pipeline, DEM graph, SpiderTraceAdapter + validation
├── graph_variants.py         # optional variants of the DEM graph
├── gnn_models.py             # GNN backbone, heads, training loop
├── qec_run.py                # provenance-recording experiment runner
├── fresh_data.py             # fresh training shots every epoch
├── export_eval_set.py        # stored test sets
├── evaluate_mwpm_circuit.py  # MWPM baseline, circuit-level noise
├── compile_results.py        # groups run JSONs with identical settings
├── analysis/                 # scripts that analyse saved runs and models
│
├── validate_dem_graph.py     # legacy: GNN-A on the DEM graph vs MWPM
├── generate_dataset.py       # legacy: .npz dataset (data-noise only)
├── train.py                  # legacy: MLP baselines
├── evaluate_mwpm.py          # legacy: MWPM on .npz data
├── plot_result.py            # legacy: figures from MLP results
├── verify_dataset.py, data_npz.py   # legacy: .npz sanity checks
├── data/                     # stored test sets (eval_*.npz) and legacy .npz data
├── results/                  # run JSONs and LOG.md
├── figures/
└── pyproject.toml
```

## Known issues

- `qec_zx_dataset.build_fault_tables` compiles its DEM sampler without a seed, and the `seed` argument of `sample_tuples` is unused. As a result, `gnn_models.build_loaders` does not produce reproducible datasets. `qec_run.py` works around this by compiling a seeded sampler itself.
- Run JSONs written before commit 20758be used unseeded model initialisation, so re-running them will not reproduce the exact numbers.
- The 7,500-shot test split (`--split-seed`) is reproducible only on the platforms that made it: with the same stim version, Colab and Kaggle draw the same shots, but a local Windows PC draws different ones. The stored test sets in `data/` avoid this for the main evaluation; run training in the cloud and keep `--expect-mwpm-errors` as a guard.
- GPU training is not deterministic: two runs with the same seed and code give different models. Compare configurations over several runs, never over one.
- The restored weights are chosen by validation loss, which for Raw/ZX includes the `λ·aux` term. The selection criterion therefore varies with λ.

## Acknowledgments

Built on [PyZX](https://github.com/Quantomatic/pyzx), [Stim](https://github.com/quantumlib/Stim) and [PyMatching](https://github.com/oscarhiggott/PyMatching).

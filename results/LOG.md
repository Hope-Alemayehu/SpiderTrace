# Experiment Log

## Run 1: smoke test
- **Date:** 2026-09-24
- **Commit:** 3b70134 (clean)
- **Command:** `python qec_run.py --d 3 --p 0.01 --shots 10000 --seeds 0 1 --lambdas 0.01 0.1 --epochs 30 --device cpu`
- **Setup:** d=3, p=0.01, 10k shots, seeds 0 1, λ ∈ {0.01, 0.1}, 30 epochs, CPU
- **JSON:** results/run_20260924T055329Z_d3_p0.01.json

| Arm | Test LER |
|---|---|
| GNN-A | 0.178 ± 0.041 |
| GNN-Raw | 0.122 ± 0.024 |
| GNN-ZX | 0.118 ± 0.018 |

- **McNemar (ZX vs Raw):** seed 0 p = 1.0, seed 1 p = 0.23. Not significant.
- **Notes:**
    - GNN-A did not learn (test LER at the trivial baseline of ~0.18). 
    - GNN-Raw and GNN-ZX learned something and performed similarly, with no significant difference between them. 
    - All arms only started learning around epoch 20 to 25, so 30 epochs and 10k shots were too small a budget. 
    - Next run: 50k shots, 100 epochs, 3 seeds, on GPU.

**MWPM baseline:** 0.0576 (50k shots, trivial baseline 0.184)

## Run 2: d=3, p=0.01, full budget
- **Date:** 2026-09-24
- **Commit:** 893a5a3 (clean)
- **Where:** Colab, T4 GPU
- **Commands** (one per seed):
  `python qec_run.py --d 3 --p 0.01 --shots 50000 --seeds <0|1|2> --lambdas 0.01 0.1 0.5 --epochs 100 --device cuda --outdir $RESULTS`
- **Setup:** d=3, p=0.01, 50k shots, seeds 0 1 2, λ ∈ {0.01, 0.1, 0.5}, 100 epochs, split_seed 12345 (7,500 test shots)
- **JSON:**
  - results/run_20260924T082552Z_d3_p0.01.json (seed 0)
  - results/run_20260924T090326Z_d3_p0.01.json (seed 1)
  - results/run_20260924T093727Z_d3_p0.01.json (seed 2)
- **Combined with:** `compile_results.py`

| Arm | Test LER (mean ± std, 3 seeds) | Per seed |
|---|---|---|
| MWPM | 0.0545 | same 7,500 test shots (see note) |
| GNN-Raw | 0.0570 ± 0.0025 | 0.0580, 0.0541, 0.0589 |
| GNN-ZX | 0.0581 ± 0.0013 | 0.0568, 0.0593, 0.0583 |
| GNN-A | 0.0592 ± 0.0005 | 0.0587, 0.0596, 0.0595 |

- **Trivial baseline (never flip):** 0.184
- **Statistical uncertainty per LER:** about ±0.003 (7,500 test shots)
- **McNemar pooled (ZX vs Raw):** ZX right & Raw wrong = 213, Raw right & ZX wrong = 238, p = 0.258. Not significant. (Caveat: all seeds use the same test shots, so pooling overcounts.)
- **MWPM note:** Recomputed after the run on the exact same test split, on Colab, commit d640f39 (`make_datasets(3, 0.01, 50000, 12345)` + `mwpm_on_test`). Flip rate 0.1840 matches, confirming the same test set. A separate 50k-shot MWPM run gave 0.0576 (results/mwpm_d3_p0.01.json); the 0.003 gap is sampling noise, since this test set happens to be slightly easier than average. No ZX vs MWPM McNemar for this run (GNN models weren't saved).
- **Notes:**
  - All three arms perform close to MWPM but slightly behind it on the same shots (1 to 2 standard errors). They are statistically indistinguishable from each other.
  - Comparing against MWPM on different shots (0.0576) made the GNNs look like they matched or beat it. On the same shots they don't. Always compare on the same test set.
  - Raw has the lowest GNN mean, but not significantly. After seed 0 alone ZX looked best; across 3 seeds the ranking changed. One seed is not enough.
  - With 50k shots, models started learning around epoch 4 to 6 (vs 20 to 25 in Run 1).
  - Ceiling effect: d=3, p=0.01 is too easy to separate the arms.
  - Both aux arms often picked λ = 0.5, the largest value tried. Add λ = 1.0 next.
  - Next: Run 3 at d=5, p=0.003, on commit d640f39 (MWPM on the test split and ZX vs MWPM McNemar built in).

## Run 3: d=5, p=0.003, DEM graph
- **Date:** 2026-09-24
- **Commit:** d640f39 (clean)
- **Where:** Colab, GPU
- **Command:** `python qec_run.py --d 5 --p 0.003 --shots 50000 --seeds 0 --lambdas 0.01 0.1 0.5 1.0 --epochs 100 --device cuda --outdir /content/drive/MyDrive/SpiderTrace_results`
- **Setup:** d=5, p=0.003, 50k shots, seed 0, λ ∈ {0.01, 0.1, 0.5, 1.0}, 100 epochs, split_seed 12345 (7,500 test shots), aux over all 64 qubit slots, plain aux CE
- **JSON:** results/run_20260924T131514Z_d5_p0.003.json

| Arm | Test LER | Selected λ | Val LER |
|---|---|---|---|
| MWPM | 0.0048 | n/a | same 7,500 test shots |
| GNN-A | 0.0115 | n/a | 0.0128 |
| GNN-Raw | 0.0121 | 0.1 | 0.0117 |
| GNN-ZX | 0.0121 | 0.1 | 0.0107 |

- **Trivial baseline (never flip):** about 0.159 (flip rate in the 50k-shot MWPM run)
- **Statistical uncertainty per LER:** about ±0.0013 (7,500 test shots)
- **McNemar (ZX vs Raw):** 11 vs 11 discordant, p = 1.0. Identical LER.
- **McNemar (ZX vs MWPM):** ZX right & MWPM wrong = 12, MWPM right & ZX wrong = 67, p = 2e-10. MWPM is significantly better.
- **Notes:**
  - All three arms are within one standard error of each other. GNN-A has the lowest LER, though not significantly.
  - The GNNs are about 2.5× worse than MWPM on the same shots, even though they decode on the same (decomposed) DEM graph.
  - λ = 1.0 was worst for both aux arms (test 0.0132 for Raw and 0.0139 for ZX).
  - Val-LER λ selection is noisy. Val LER ranges only 0.0107–0.0147 across the grid (about 80–110 errors in 7,500 shots), and the val ranking doesn't match the test ranking.
  - The aux head most likely collapsed to predicting I everywhere: ~95% of the 64 slots are I, and the loss is unweighted. This JSON has no aux diagnostics, so the collapse isn't confirmed.
  - The model init was unseeded (fixed in 20758be), so the numbers aren't exactly reproducible.
  - Next: Run 4 with the aux head fixed.

## Run 4: d=5, p=0.003, aux head fixed
- **Date:** 2026-09-28
- **Commit:** 44ce02d (clean)
- **Where:** Kaggle, GPU
- **Command:** `python qec_run.py --d 5 --p 0.003 --shots 50000 --seeds 0 --lambdas 0.01 0.1 0.5 1.0 --epochs 100 --device cuda --outdir /kaggle/working/results --aux-data-qubits-only --aux-class-weight inv-freq`
- **Setup:** as in Run 3 (seed 0, split_seed 12345, 7,500 test shots). The aux head predicts data qubits only (25 slots instead of 64), and the aux loss is class-weighted by inverse Pauli frequency, taken from the training split. The model seed now controls the initial weights.
- **Aux class weights for I/X/Y/Z:** Raw ≈ 0.26 / 11.0 / 17.5 / 19.0, ZX ≈ 0.27 / 8.8 / 17.2 / 11.6
- **Compare against:** Run 3. This is not perfectly controlled: Run 3 used unseeded initial weights and a different platform (Colab).
- **JSON:** results/run_20260928T035724Z_d5_p0.003.json

| Arm | Test LER | Selected λ | Val LER | Aux non-I recall | Aux non-I precision (X / Y / Z) |
|---|---|---|---|---|---|
| MWPM | 0.0048 | n/a | n/a | n/a | n/a |
| GNN-A | 0.0132 | n/a | 0.0131 | n/a | n/a |
| GNN-Raw | 0.0121 | 0.01 | 0.0111 | 0.563 | 0.088 / 0.062 / 0.029 |
| GNN-ZX | 0.0127 | 0.1 | 0.0117 | 0.539 | 0.100 / 0.097 / 0.058 |

- **Statistical uncertainty per LER:** about ±0.0013 (7,500 test shots)
- **McNemar (ZX vs Raw):** 11 vs 15 discordant, p = 0.56. Not significant.
- **McNemar (ZX vs MWPM):** ZX right & MWPM wrong = 14, MWPM right & ZX wrong = 73, p = 9e-11
- **λ grid, test LER (0.01 / 0.1 / 0.5 / 1.0):** Raw 0.0121 / 0.0243 / 0.0176 / 0.0251; ZX 0.0133 / 0.0127 / 0.0163 / 0.0261
- **Notes:**
  - **Sanity checks pass:**
    - Commit 44ce02d, clean.
    - MWPM is 0.0048, the same test set as Run 3.
    - Neither aux head collapsed to identity. The fraction predicted I is 45% for Raw and 57% for ZX, against 95% and 94% I in the targets.
  - **ZX vs Raw:** no detectable difference (p = 0.56). ZX is nominally worse by 0.0006.
  - **Does aux help at all:** no. The aux task learns something but doesn't transfer to LER.
    - Against this run's GNN-A (0.0132), Raw and ZX are 0.0011 and 0.0005 lower. Against Run 3's GNN-A (0.0115), both are higher.
    - Every gap is within ±0.0013.
    - GNN-A itself moved 0.0017 between Runs 3 and 4 with the same settings for that arm. That shift is larger than any gap between arms.
  - **λ:** Raw was pinned at 0.01, the lowest value tried; the weighted aux loss hurts Raw badly at λ ≥ 0.1 (0.018–0.025). ZX tolerates λ = 0.1 but degrades at 1.0 (0.026).
  - **Aux accuracy:** non-I recall is about 0.55 for both arms, but precision is only 3–10%.
    - The head over-predicts X/Y/Z. That is what the heavy class weights reward when the per-qubit frame can't be identified from the syndrome.
    - ZX has higher precision than Raw on every Pauli, so its targets are slightly more learnable, but that doesn't improve LER.
  - **Overall:** this run agrees with Runs 2–3. Aux supervision gives no measurable LER gain, and all GNN arms are about 2.5× worse than MWPM on the same graph.

### Run 4: salvaged from printed output (JSON lost)
- **Status:** these numbers were copied from printed console output. Their JSON files were lost, so they are not file-backed. Do not pool them with file-backed results.
- **Setup (all):** commit 44ce02d, d=5, p=0.003, `--aux-data-qubits-only --aux-class-weight inv-freq`
- **Not captured:** selected λ for every arm and seed.
- "Aux non-I acc" is the same quantity as "aux non-I recall" in the table above (`aux_acc_nonidentity`). "Pred-I" is the fraction of aux predictions that are I.

| Platform, seed | GNN-A | GNN-Raw (aux non-I acc, pred-I) | GNN-ZX (aux non-I acc, pred-I) | MWPM | McNemar ZX vs Raw | McNemar ZX vs MWPM |
|---|---|---|---|---|---|---|
| Kaggle, seed 1 | 0.0123 | 0.0115 (0.5534, 0.440) | 0.0113 (0.6602, 0.643) | 0.0048 | p = 1.0 | p = 8.396e-09 |
| Colab, seed 0 | 0.0131 | 0.0127 (0.7591, 0.681) | 0.0121 (0.6195, 0.600) | 0.0048 | p = 0.5572 | p = 3.808e-10 |
| Colab, seed 1 (partial) | not captured | not captured | 0.0125 (0.4535, 0.519) | 0.0048 | p = 0.3915 | p = 7.864e-11 |

## 2026-10-06: ZX target consistency check (no training)
- **Commit:** 0992fc7 (clean). `qec_zx_dataset.py` is unchanged since 10d3835.
- **Check:** `tests/test_zx_target_consistency.py`. Run `python tests/test_zx_target_consistency.py` for the report below, or `pytest tests/test_zx_target_consistency.py`. Seeded DEM sampler (seed 12345), 5,000 shots per config.
- **Rule:** a correctly propagated end-of-circuit frame must reproduce the logical label. In this memory-Z circuit the label is the parity of X or Y components of the final frame on the observable qubits. `raw_target` is not a propagated frame, so its match rate is a comparison only.

| Config | ZX match | Raw match | Shots whose zx_target is wrong |
|---|---|---|---|
| d=3, p=0.003 | 0.9776 | 0.9958 | 0.0920 |
| d=5, p=0.003 (Runs 3, 4) | 0.9514 | 0.9772 | 0.3448 |
| d=3, p=0.01 (Runs 1, 2) | 0.9274 | 0.9818 | 0.2744 |

- "Shots whose zx_target is wrong" counts shots whose stored target differs from the target built by injecting each fault exactly at its noise instruction. This includes differences the label check cannot see.
- **DEM walk** (every DEM error's representative fault):
  - d=3, p=0.003: 219 errors. 9 have label-inconsistent ZX frames (total probability 0.0233). 99 have frames that differ from exact-position injection (total probability 0.0975).
  - d=5, p=0.003: 1,677 errors. 47 label-inconsistent (0.0511). 811 differ from exact-position injection (0.4404).
  - Label-inconsistent at d=3 (index, probability, tick_offset, gate, fault): 9, 0.012277, 0, X_ERROR, X1 | 35, 0.005781, 0, X_ERROR, X5 | 6, 0.002398, 2, DEPOLARIZE2, Y2 | 39, 0.000801, 9, DEPOLARIZE2, Y2 | 50, 0.000801, 4, DEPOLARIZE2, Y11 | 82, 0.000601, 11, DEPOLARIZE2, Y11 | 70, 0.000200, 11, DEPOLARIZE2, Y11 Y5 | 83, 0.000200, 11, DEPOLARIZE2, Y11 Z5 | 94, 0.000200, 11, DEPOLARIZE2, X11 Y5.
- **Cause (confirmed):** `ReferenceZXPropagator.propagate` injects each fault at the start of its tick layer, but in this circuit every noise instruction comes after the gate, reset or measurement it models, in the same layer.
  - `qec_zx_dataset.py:106-109`: with `tick_offset == 0` the fault is injected before the first instruction, and the leading `R` erases it. Post-reset X faults on data qubits get an identity frame.
  - `qec_zx_dataset.py:110-117`: with `tick_offset > 0` the fault is injected right after the TICK, so it is wrongly propagated through the operation it followed. Wrong final frames come only from `CX` here (and `R` at tick 0). Faults after `MR` get wrong detector signatures, but the next reset clears their frame either way, so the stored target is unaffected.
  - These are one root cause. Tick 0 is the case where the preceding operation is a reset.
  - Evidence: a replica of the injection reproduces every stored frame. Injecting exactly at the noise instruction reproduces the detector and observable flips of all 219 (d=3) and 1,677 (d=5) DEM errors, while layer-start injection gets 207 and 1,557 of them wrong. Every wrong frame follows a same-layer `R` (7 at d=3, 21 at d=5) or `CX` (92 at d=3, 790 at d=5).
- **SpiderTraceAdapter:** by code reading it uses the same convention (`qec_zx_dataset.py:136-138`, `:190-192`). Not executed. Its "0/7367 mismatches" validation (e2240d5) compared two implementations with the same injection convention.
- **Affected results:** every GNN-ZX result in Runs 1 to 4 (commits 3b70134, 893a5a3, d640f39, 44ce02d) and the ZX rows of the two runs in `results/diagnostic/` (7d0a835) used the affected `zx_target`. All of these commits contain 10d3835. `raw_target` is not propagated, so GNN-Raw and GNN-A are not affected.
- **Not yet known:** whether correct targets change any ZX result. The propagator is not fixed. The three xfail tests will XPASS (and fail, since they are strict) once it is.

## 2026-10-06: ZX target fix (no training)
- **Commit:** d92b05a (parent 2836225). Training code (`qec_run.py`, `gnn_models.py`, `train.py`) is unchanged.
- **Fix:** `ReferenceZXPropagator` and `SpiderTraceAdapter` now inject each fault right after its own noise instruction in the flattened circuit (`ZXPropagator.position`, from the error location's stack frames), not at the start of its tick layer. `validate_adapter` now compares the two propagators on every DEM error plus random positions, and `validate_divergence_rate` compares them on the same seeded shots instead of the old fixed baseline (0.856), which had been measured with the buggy reference.
- **Check:** `pytest tests/test_zx_target_consistency.py` gives 9 passed, with the xfail markers removed. The adapter matches the reference on all 219 (d=3) and 1,677 (d=5) DEM faults.

| Config | ZX match before | ZX match after | Raw match | Wrong ZX shots before | Wrong ZX shots after |
|---|---|---|---|---|---|
| d=3, p=0.003 | 0.9776 | 1.0000 | 0.9958 | 0.0920 | 0.0000 |
| d=5, p=0.003 (Runs 3, 4) | 0.9514 | 1.0000 | 0.9772 | 0.3448 | 0.0000 |
| d=3, p=0.01 (Runs 1, 2) | 0.9274 | 1.0000 | 0.9818 | 0.2744 | 0.0000 |

- DEM walk: label-inconsistent ZX frames 9 to 0 (d=3) and 47 to 0 (d=5). Frames differing from the exact-position reference 99 to 0 and 811 to 0.
- "Before" values are recomputed with a replica of the old injection and equal the consistency-check entry above.
- **Not rerun:** Runs 1 to 4 and `results/diagnostic/` keep the old targets, so their GNN-ZX numbers are not comparable with runs from this commit on.

## Run 5: first look after ZX fix (d=3, 1 seed)
- **Status:** first look, not a result. One seed, at d=3, where the arms sit near the MWPM ceiling.
- **Date:** 2026-10-06
- **Commit:** 224b571 (clean). It contains the ZX target fix (d92b05a).
- **Where:** Colab, GPU
- **Command:** `python qec_run.py --d 3 --p 0.01 --shots 50000 --seeds 0 --lambdas 0.01 0.1 0.5 1.0 --epochs 100 --device cuda --outdir /content/drive/MyDrive/SpiderTrace_results/fixed_d3 --aux-data-qubits-only --aux-class-weight inv-freq`
- **Setup:** d=3, p=0.01, 50k shots, seed 0, λ ∈ {0.01, 0.1, 0.5, 1.0}, 100 epochs, split_seed 12345 (7,500 test shots), both aux flags, fixed ZX targets
- **JSON:** results/run_20261006T102236Z_d3_p0.01.json

| Arm | Test LER | Selected λ |
|---|---|---|
| MWPM | 0.0545 | n/a |
| GNN-A | 0.0592 | n/a |
| GNN-Raw | 0.0597 | 0.1 |
| GNN-ZX | 0.0589 | 0.1 |

- **McNemar (ZX vs Raw):** ZX right & Raw wrong = 56, Raw right & ZX wrong = 50, p = 0.627.
- **McNemar (ZX vs MWPM):** ZX right & MWPM wrong = 82, MWPM right & ZX wrong = 115, p = 0.022.
- **Aux diagnostics:**

| Arm | Non-I target density | Non-I recall | collapsed_to_identity |
|---|---|---|---|
| GNN-Raw | 0.0984 | 0.7552 | false |
| GNN-ZX | 0.1222 | 0.7169 | false |

- **Notes:**
  - Within the ZX arm, test LER ranges from 0.0589 to 0.0677 across λ, so model-to-model noise is larger than the differences between arms.
  - First look only: one seed, d=3 ceiling. Not a result.

## Run 6: data scaling, GNN-A at 35k shots (100 epochs)
- **Date:** 2026-10-17
- **Commit:** 8ac71cb (clean)
- **Where:** Colab, GPU
- **Command:** `python qec_run.py --d 5 --p 0.003 --shots 50000 --split-seed 12345 --train-shots 35000 --arms A --seeds 0 --epochs 100 --device cuda --expect-mwpm-errors 36 --outdir /content/drive/MyDrive/SpiderTrace_results/data_scaling`
- **Setup:** GNN-A only, d=5, p=0.003, seed 0, up to 100 epochs. Base split of 50k shots with split_seed 12345: 35,000 train (the base train split, no extra shots), 7,500 val, 7,500 test. This is the same test set as Runs 3 to 5: `--expect-mwpm-errors 36` passed.
- **JSON:** results/run_20261017T045025Z_d5_p0.003.json

| Arm | Test LER | Test errors | Val LER |
|---|---|---|---|
| MWPM | 0.0048 | 36 | n/a |
| GNN-A | 0.0124 | 93 | 0.0119 |

- **Statistical uncertainty per LER:** about ±0.0013 (7,500 test shots)
- **McNemar (A vs MWPM):** A right & MWPM wrong = 13, MWPM right & A wrong = 70, p = 1.3e-10. MWPM is significantly better.
- **Training:** epochs_run 100 (the cap), best_epoch 98, wall time 1,130 s (18.8 min, 11.3 s per epoch).
- **Loss:**
  - Final epoch (100): train 0.0369, val 0.0385.
  - Best epoch (98, the restored weights): train 0.0350, val 0.0353.
- **Notes:**
  - The best epoch is 98 of 100, so the model was still improving at the cap. Run 7 lifts the cap.
  - Loss spikes: train loss jumps from 0.0392 to 0.0907 at epoch 77, and val loss jumps at epochs 31 (0.0971 to 0.1296), 60 (0.0468 to 0.0645) and 94 (0.0388 to 0.0542).

## Run 7: data scaling, GNN-A at 35k shots (up to 300 epochs)
- **Date:** 2026-10-17
- **Commit:** 8ac71cb (clean)
- **Where:** Colab, GPU (same host as Run 6)
- **Command:** `python qec_run.py --d 5 --p 0.003 --shots 50000 --split-seed 12345 --train-shots 35000 --arms A --seeds 0 --epochs 300 --device cuda --expect-mwpm-errors 36 --outdir /content/drive/MyDrive/SpiderTrace_results/data_scaling`
- **Setup:** as Run 6, but with up to 300 epochs. `--expect-mwpm-errors 36` passed.
- **JSON:** results/run_20261017T051442Z_d5_p0.003.json

| Arm | Test LER | Test errors | Val LER |
|---|---|---|---|
| MWPM | 0.0048 | 36 | n/a |
| GNN-A | 0.0127 | 95 | 0.0121 |

- **Statistical uncertainty per LER:** about ±0.0013 (7,500 test shots)
- **McNemar (A vs MWPM):** A right & MWPM wrong = 12, MWPM right & A wrong = 71, p = 2.4e-11. MWPM is significantly better.
- **Training:** epochs_run 116 (early stop, 10 epochs without val-loss improvement), best_epoch 106, wall time 1,310 s (21.8 min, 11.3 s per epoch).
- **Loss:**
  - Final epoch (116): train 0.0342, val 0.0395.
  - Best epoch (106, the restored weights): train 0.0341, val 0.0347.
- **Notes:**
  - Run 7 is not a continuation of Run 6. Same commit, seed and host, but train loss already differs at epoch 1 (4.2572 vs 4.2598), most likely from nondeterministic GPU kernels. The two runs differ in the epoch cap and in run-to-run noise.
  - Loss spikes: val loss jumps at epochs 40 (0.0770 to 0.1015) and 48 (0.0657 to 0.0861), and train loss rises from 0.0342 to 0.0434 at epoch 109.

## Interpretation (Runs 6 and 7)
- **Allowing 300 epochs did not help.** The model early-stopped at epoch 116 (best epoch 106) with test LER 0.0127, against 0.0124 at 100 epochs. That is 95 vs 93 errors, within noise. Both lie inside the range of earlier GNN-A results at 35k shots (0.0115 in Run 3, 0.0132 in Run 4).
- **The model is not overfitting.** At the restored (best) epoch, train and val loss are nearly equal, about 0.035: 0.0350 vs 0.0353 in Run 6 and 0.0341 vs 0.0347 in Run 7. The model cannot fit its training data better. This points to a capacity or optimization limit (78k parameters, a single linear head, constant lr 1e-3 with visible loss spikes), not to data shortage.
- **Caveat:** train loss is averaged over each epoch with dropout 0.1 active, while val loss is measured in eval mode. Equal train and val loss is therefore approximate evidence of no generalization gap, not proof.
- **Pending:** Run 8 (300k training shots, Kaggle) tests whether more data helps.
- **Planned next if Run 8 is flat:** lr decay and an MLP head at 35k.
- **Update after Run 8:** more training data clearly helped. On the same test shots, errors fell from 93 (Run 6, 35k) to 65 (Run 8, 300k), with a paired McNemar p = 0.00062 (see Run 8). The earlier reading "not data shortage" was wrong. Equal train and val loss showed that the model was not memorizing its training set, not that the data was sufficient. Run 7 showed that more steps on the same 35k did not help, so the gain comes from the extra data.
  - Caveat: the step counts are not matched. Run 7 stopped on its own after its best epoch 106 (about 14.5k gradient steps), while Run 8's best epoch 37 is at about 43k steps. The evidence is that the 35k run stopped improving by its own criterion, not a comparison at equal steps.

## Run 8: data scaling, GNN-A at 300k shots (100 epochs)
- **Date:** 2026-10-17
- **Commit:** 8ac71cb (clean). This predates the backbone options (5307ef0), so Run 8 uses the original unnormalized backbone: no norm, add-mean-max readout, the same model as Runs 6 and 7.
- **Where:** Kaggle, GPU
- **Command:** `python qec_run.py --d 5 --p 0.003 --shots 50000 --split-seed 12345 --train-shots 300000 --arms A --seeds 0 --epochs 100 --device cuda --expect-mwpm-errors 36 --outdir /kaggle/working/results`
- **Setup:** GNN-A only, d=5, p=0.003, seed 0, up to 100 epochs. 300,000 train shots: the 35,000 base train shots plus 265,000 extra shots from extra_train_seed 12346. Val (7,500) and test (7,500) are the base split with split_seed 12345, the same test set as Runs 3 to 7: `--expect-mwpm-errors 36` passed, and MWPM gets exactly the same test shots wrong as in Run 6.
- **JSON:** results/run_20261017T061603Z_d5_p0.003.json

| Arm | Test LER | Test errors | Val LER |
|---|---|---|---|
| MWPM | 0.0048 | 36 | n/a |
| GNN-A | 0.0087 | 65 | 0.0072 |

- **Statistical uncertainty per LER:** about ±0.0011 (7,500 test shots)
- **McNemar (A vs MWPM):** A right & MWPM wrong = 8, MWPM right & A wrong = 37, p = 1.5e-5. MWPM is still significantly better.
- **Training:** epochs_run 47 (early stop, 10 epochs without val-loss improvement), best_epoch 37, wall time 3,523 s (58.7 min, 75.0 s per epoch).
- **Loss:**
  - Final epoch (47): train 0.0230, val 0.0237.
  - Best epoch (37, the restored weights): train 0.0247, val 0.0209.
- **Paired comparison with Run 6** (35k train shots, same model, seed and test shots), from test_wrong_idx in both JSONs:

| | Shots |
|---|---|
| Wrong in Run 6 | 93 |
| Wrong in Run 8 | 65 |
| Fixed by Run 8 (wrong in Run 6, right in Run 8) | 46 |
| Newly wrong in Run 8 (right in Run 6, wrong in Run 8) | 18 |
| Wrong in both | 47 |

  - Exact binomial McNemar: p = 0.00062 (18 vs 46 of 64 discordant shots).
  - For scale, Run 6 vs Run 7 (same data, differing only by the epoch cap and GPU nondeterminism) gives 19 fixed vs 21 newly wrong. On the same data, two runs disagree on about 40 shots, split evenly; Run 8's split of 46 vs 18 is far from even.
- **Notes:**
  - Learning started at epoch 3 instead of about 13: val loss first drops below 0.40 at epoch 3 (0.1483), against epoch 16 in Run 6 and epoch 13 in Run 7. Per gradient step the onset is not earlier: 3 epochs at 300k are about 3.5k steps (1,172 per epoch), against about 2.2k (Run 6) and 1.8k (Run 7) at 35k (137 per epoch).
  - No loss spikes: no epoch-to-epoch jump above 1.3x in train or val loss, unlike Runs 6 and 7.
  - At the best epoch val loss (0.0209) is below train loss (0.0247). Train loss is measured with dropout active, so this is not a sign of a problem.
  - GNN-A is now 1.8x MWPM on the same shots (65 vs 36 errors), down from 2.6x in Run 6 (93 vs 36).

## Run 9: normalized backbone at 35k shots (100 epochs)
- **Date:** 2026-10-17
- **Commit:** 4f2e17f (clean). It contains the backbone options (5307ef0).
- **Where:** Colab, GPU
- **Command:** `python qec_run.py --d 5 --p 0.003 --shots 50000 --split-seed 12345 --train-shots 35000 --arms A --seeds 0 --epochs 100 --device cuda --expect-mwpm-errors 36 --norm layer --readout mean-max --outdir /content/drive/MyDrive/SpiderTrace_results/data_scaling`
- **Setup:** as Run 6 (GNN-A only, d=5, p=0.003, seed 0, 35,000 train shots, up to 100 epochs, same test set: `--expect-mwpm-errors 36` passed, and MWPM gets exactly the same test shots wrong as in Run 6). The only change is the backbone: LayerNorm after each GINEConv (before the ReLU) and a mean+max readout instead of add+mean+max. 78,725 parameters, against 78,053 in Run 6.
- **JSON:** results/run_20261017T070707Z_d5_p0.003.json

| Arm | Test LER | Test errors | Val LER |
|---|---|---|---|
| MWPM | 0.0048 | 36 | n/a |
| GNN-A | 0.0147 | 110 | 0.0133 |

- **Statistical uncertainty per LER:** about ±0.0014 (7,500 test shots)
- **McNemar (A vs MWPM):** A right & MWPM wrong = 13, MWPM right & A wrong = 87, p = 1.3e-14. MWPM is significantly better.
- **Training:** epochs_run 100 (the cap), best_epoch 100, wall time 1,120 s (18.7 min, 11.2 s per epoch).
- **Loss:**
  - Final epoch (100), which is also the best epoch: train 0.0383, val 0.0379.
  - Epoch 1: train 0.433, val 0.439 (Run 6: train 4.257, val 0.454).
- **Paired comparison with Run 6** (same data, seed and test shots; old backbone), from test_wrong_idx in both JSONs:

| | Shots |
|---|---|
| Wrong in Run 6 | 93 |
| Wrong in Run 9 | 110 |
| Fixed by Run 9 (wrong in Run 6, right in Run 9) | 10 |
| Newly wrong in Run 9 (right in Run 6, wrong in Run 9) | 27 |
| Wrong in both | 83 |

  - Exact binomial McNemar: p = 0.0076 (10 vs 27 of 37 discordant shots).
- **Notes:**
  - Val loss stays between 0.430 and 0.442 for epochs 1 to 16 and first drops below 0.40 at epoch 18 (Run 6: epoch 16).
  - After that it descends slowly, between 0.169 and 0.099 over epochs 22 to 55, then from 0.083 at epoch 60 to 0.054 at epoch 64. At epochs 40, 55 and 60, Run 9's val loss is 0.126, 0.104 and 0.083, against 0.087, 0.051 and 0.065 in Run 6.
  - Loss spikes: val loss jumps at epochs 58 (0.0853 to 0.1109) and 89 (0.0404 to 0.0759). No train-loss jump above 1.3x.

## Interpretation (Run 9)
- **The hypothesis** was that the unnormalized backbone's huge initial logits cause the early plateau and limit learning. Initial BCE did drop, from about 126 to 0.67 in the local check at initialization (2026-10-17, local CPU, 256 locally drawn d=5 shots; not from a run JSON). In Run 9 the epoch-1 train loss is 0.433 against 4.257 in Run 6. But the plateau remained: val loss stayed near the trivial 0.44 until about epoch 16, then a second slow phase around 0.10 to 0.13 lasted until about epoch 60.
- **So the early plateau is not caused by initial scale.**
- **At equal budget (35k shots, 100 epochs) Run 9 is significantly worse than Run 6:** 110 vs 93 errors, paired p = 0.0076. best_epoch was 100, so it was still improving. It learns more slowly; it has not been shown to be worse at convergence.
- **Caveats:** one seed per backbone. Run 9 changed two things at once (LayerNorm and readout) and kept lr 1e-3, which was not retuned for the normalized backbone.
- **Decision:** keep the default backbone for now. The `--norm` and `--readout` options stay in the code, off by default.
- **Next:** Run 10, 1M training shots, default backbone, on Kaggle.

## Run 10: data scaling, GNN-A at 600k shots (100 epochs)
- **Date:** 2026-10-19
- **Commit:** not recorded in the JSON. Provenance has `git_available: false` and `git_commit`, `git_dirty` and `git_dirty_files` all null: the script was run by full path (`/kaggle/working/SpiderTrace/qec_run.py`) from `/kaggle/working`, outside the repo, so git was not reachable. Commit recovered from the notebook's clone output: [TBD: commit hash]. Whether the tree was dirty is unknown. The provenance config contains `norm` and `readout`, so the code was at 5307ef0 or later.
- **Where:** Kaggle, GPU
- **Command:** `python /kaggle/working/SpiderTrace/qec_run.py --d 5 --p 0.003 --shots 50000 --split-seed 12345 --train-shots 600000 --arms A --seeds 0 --epochs 100 --device cuda --expect-mwpm-errors 36 --outdir /kaggle/working/results`
- **Setup:** GNN-A only, default backbone (norm none, add-mean-max readout, 78,053 parameters), d=5, p=0.003, seed 0, up to 100 epochs. 600,000 train shots: the 35,000 base train shots plus 565,000 extra shots from extra_train_seed 12346. Val (7,500) and test (7,500) are the base split with split_seed 12345, the same test set as Runs 3 to 9: `--expect-mwpm-errors 36` passed, and MWPM gets exactly the same test shots wrong as in Runs 6 and 8. Run 9's interpretation planned 1M train shots; this run used 600k.
- **JSON:** results/run_20261019T064106Z_d5_p0.003.json

| Arm | Test LER | Test errors | Val LER |
|---|---|---|---|
| MWPM | 0.0048 | 36 | n/a |
| GNN-A | 0.0071 | 53 | 0.0064 |

- **Statistical uncertainty per LER:** about ±0.0010 (7,500 test shots)
- **McNemar (A vs MWPM):** A right & MWPM wrong = 13, MWPM right & A wrong = 30, p = 0.014. MWPM is still significantly better.
- **Training:** epochs_run 55 (early stop, 10 epochs without val-loss improvement), best_epoch 45, wall time 8,001 s (133.4 min, 145.5 s per epoch).
- **Loss:**
  - Final epoch (55): train 0.0197, val 0.0214.
  - Best epoch (45, the restored weights): train 0.0208, val 0.0180.
- **Paired comparisons** (same model, seed and test shots), from test_wrong_idx in the JSONs:

| | vs Run 8 (300k) | vs Run 6 (35k) |
|---|---|---|
| Wrong in the earlier run | 65 | 93 |
| Wrong in Run 10 | 53 | 53 |
| Fixed by Run 10 (wrong before, right in Run 10) | 30 | 58 |
| Newly wrong in Run 10 (right before, wrong in Run 10) | 18 | 18 |
| Wrong in both | 35 | 35 |
| Exact binomial McNemar p | 0.11 | 4.7e-6 |

  - Against Run 8 the difference is not significant: 30 vs 18 of 48 discordant shots. For scale, Runs 6 and 7 (same data) disagree on 40 shots, split 19 vs 21. The split here leans toward Run 10 but not enough to rule out chance.
  - Against Run 6 the improvement is clear.
- **Notes:**
  - Val loss is 0.170 after epoch 1, already well below the trivial 0.44. One epoch at 600k is 2,344 gradient steps; the best epoch 45 is at about 105k steps.
  - No loss spikes: no epoch-to-epoch jump above 1.3x in train or val loss.
  - At the best epoch val loss (0.0180) is below train loss (0.0208), as in Run 8; train loss is measured with dropout active.

## Data scaling summary (GNN-A, default backbone)
All four runs use the same model, seed 0, up to 100 epochs, and the same 7,500 test shots, on which MWPM makes 36 errors. Run 11 is also scored on the big test set (200,000 fresh shots, seed 12347), on which MWPM makes 664 errors.

| Run | Train shots | Test errors | Test LER | Ratio to MWPM (36 errors) | Paired p vs previous row | Big test errors (LER) | Big-test ratio to MWPM (664 errors) |
|---|---|---|---|---|---|---|---|
| Run 6 | 35,000 | 93 | 0.0124 | 2.58 | n/a | n/a | n/a |
| Run 8 | 300,000 | 65 | 0.0087 | 1.81 | 0.00062 | n/a | n/a |
| Run 10 | 600,000 | 53 | 0.0071 | 1.47 | 0.11 | n/a | n/a |
| Run 11 | 1,000,000 | 37 | 0.0049 | 1.03 | 0.023 | 1,021 (0.0051) | 1.54 |

- Single-seed results: each row is one training run.
- The ratio to MWPM on the 7,500-shot set is noisy. MWPM makes only 36 errors there, so the ratio's denominator alone carries a relative uncertainty of about 1/sqrt(36), roughly 17%.
- The 7,500-shot ratios also understate the gap: 36 errors is high for MWPM. At its big-test LER (0.00332) it would make about 25 errors on 7,500 shots. For Run 11 the ratio is 1.03 on the 7,500-shot set and 1.54 on the big test.
- On the 7,500-shot set, the steps from 35k to 300k (p = 0.00062) and from 600k to 1M (p = 0.023) are significant. The step from 300k to 600k is in the same direction but not significant.
- From Run 11 on, the big-test numbers are the headline.

## Run 11: data scaling, GNN-A at 1M shots, with the big test set (100 epochs)
- **Date:** 2026-10-19
- **Commit:** 70ce245 (clean)
- **Where:** Kaggle, GPU
- **Command:** `python qec_run.py --d 5 --p 0.003 --shots 50000 --split-seed 12345 --train-shots 1000000 --arms A --seeds 0 --epochs 100 --device cuda --expect-mwpm-errors 36 --big-test-shots 200000 --outdir /kaggle/working/results`
- **Setup:** GNN-A only, default backbone (norm none, add-mean-max readout, 78,053 parameters), d=5, p=0.003, seed 0, up to 100 epochs. 1,000,000 train shots: the 35,000 base train shots plus 965,000 extra shots from extra_train_seed 12346. Val (7,500) and test (7,500) are the base split with split_seed 12345, the same test set as Runs 3 to 10: `--expect-mwpm-errors 36` passed, and MWPM gets exactly the same test shots wrong as in Run 10. Not resumed (no checkpoint record in the JSON).
- **Big test set:** 200,000 fresh shots from seed 12347, scored after training and never used for training, selection or early stopping. Built in 38.2 s; MWPM decoded it in 2.5 s and GNN-A in 27.8 s.
- **JSON:** results/run_20261019T100602Z_d5_p0.003.json

**Primary test set (7,500 shots)**

| Arm | Test LER | Test errors | Val LER |
|---|---|---|---|
| MWPM | 0.0048 | 36 | n/a |
| GNN-A | 0.0049 | 37 | 0.0057 |

- **Statistical uncertainty per LER:** about ±0.0008 (7,500 test shots)
- **McNemar (A vs MWPM):** A right & MWPM wrong = 11, MWPM right & A wrong = 12, p = 1.0. No detectable difference on this set.
- **Paired comparison with Run 10** (600k train shots, same model, seed and test shots), from test_wrong_idx in both JSONs:

| | Shots |
|---|---|
| Wrong in Run 10 | 53 |
| Wrong in Run 11 | 37 |
| Fixed by Run 11 (wrong in Run 10, right in Run 11) | 30 |
| Newly wrong in Run 11 (right in Run 10, wrong in Run 11) | 14 |
| Wrong in both | 23 |

  - Exact binomial McNemar: p = 0.023 (14 vs 30 of 44 discordant shots).

**Big test set (200,000 shots, seed 12347)**

| Arm | Test LER | Test errors |
|---|---|---|
| MWPM | 0.00332 (±0.00013) | 664 |
| GNN-A | 0.00511 (±0.00016) | 1,021 |

- **Ratio GNN-A / MWPM:** 1.54 (1,021 vs 664 errors).
- **McNemar (A vs MWPM):** A right & MWPM wrong = 184, MWPM right & A wrong = 541, p = 1.3e-41. MWPM is clearly better. Both are wrong on 480 shots.

- **Training:** epochs_run 41 (early stop, 10 epochs without val-loss improvement), best_epoch 31, wall time 9,913 s (165.2 min, 241.8 s per epoch, 3,907 gradient steps per epoch).
- **Loss:**
  - Final epoch (41): train 0.0233, val 0.0242.
  - Best epoch (31, the restored weights): train 0.0184, val 0.0161.
- **Notes:**
  - Instability: at epoch 32 both losses jumped, train from 0.0184 to 0.0207 and val from 0.0161 to 0.0239, and the run did not recover. Val loss came back to 0.0172 at epoch 35 but never below 0.0161 again, and train loss never got back below 0.0204. Early stopping therefore restored epoch 31. An earlier jump at epoch 4 (val 0.0425 to 0.0624) did recover.
  - Likely cause, not confirmed: the constant lr of 1e-3 with no gradient clipping.

## Interpretation (Run 11)
- **The primary set shows parity, the big test does not.** On the 7,500-shot set GNN-A and MWPM are level (37 vs 36 errors, p = 1.0). On the big test MWPM is clearly better (1,021 vs 664 errors, about 1.54x, p = 1.3e-41).
- **The 7,500-shot set is too small to resolve this.** GNN-A's 37 errors match its big-test rate (0.00511 × 7,500 is about 38). MWPM's 36 is well above its big-test rate (0.00332 × 7,500 is about 25). The apparent parity comes from MWPM doing unusually badly on this particular set.
- **From now on the big test is the headline number.** The 7,500-shot set stays the primary split for continuity and paired comparisons with earlier runs.
- **More data still helped:** 53 to 37 errors from 600k to 1M on the primary set, paired p = 0.023.
- **Next:** Run 12, same as Run 11 plus lr decay and gradient clipping.

## Phase 3, S1 (C0 vs C2)
- **Date:** 2026-11-16
- **Commit:** 5110582 (clean), branch arch-exploration. Both configs ran back to back in one Kaggle session (same host), torch 2.11.0+cu130.
- **Where:** Kaggle, GPU
- **Command (C0):** `python qec_run.py --d 5 --p 0.003 --shots 50000 --split-seed 12345 --train-shots 300000 --arms A --seeds 0 1 --epochs 100 --patience 10 --lr 1e-3 --lr-schedule constant --big-test-shots 200000 --expect-mwpm-errors 36 --device cuda --outdir /kaggle/working/results/C0`
- **Command (C2):** the same plus `--readout fired`, with `--outdir /kaggle/working/results/C2`.
- **Setup:** first session of the Phase 3 architecture ablation. GNN-A only, d=5, p=0.003, seeds 0 and 1, up to 100 epochs, patience 10, constant lr 1e-3, no gradient clipping. 300,000 train shots (the 35,000 base train shots plus 265,000 extra shots from extra_train_seed 12346), as in Run 8. Same primary test set as Runs 3 to 11 (`--expect-mwpm-errors 36` passed) and same big test set as Run 11 (200,000 shots, seed 12347, 664 MWPM errors). Not resumed.
  - C0: default backbone (norm none, add-mean-max readout, linear head), 78,053 parameters.
  - C2: readout is mean and max over fired detectors only; a shot with no fired detector gets a learned "empty" vector instead. The boundary node is never fired, so it is never pooled. 78,149 parameters.
- **JSON:** C0 results/run_20261116T154357Z_d5_p0.003.json, C2 results/run_20261116T183801Z_d5_p0.003.json
- **Analysis:** analysis/phase3_results/phase3_compare.md (from analysis/phase3_compare.py) and analysis/phase3_results/s1_details.json (from analysis/phase3_s1_details.py).

**Big test set (200,000 shots, seed 12347)**

| Config | Seed | Errors | LER | Ratio to MWPM (664 errors) | Fixed vs C0 | Newly wrong vs C0 | McNemar p vs C0 |
|---|---|---|---|---|---|---|---|
| MWPM | | 664 | 0.003320 (±0.00013) | 1 | | | |
| C0 | 0 | 1,348 | 0.006740 (±0.00018) | 2.03 | | | |
| C0 | 1 | 1,429 | 0.007145 (±0.00019) | 2.15 | | | |
| C2 | 0 | 1,477 | 0.007385 (±0.00019) | 2.22 | 321 | 450 | 3.8e-6 |
| C2 | 1 | 1,379 | 0.006895 (±0.00019) | 2.08 | 444 | 394 | 0.090 |

- **Pooled over seeds:** 765 fixed vs 844 newly wrong, p = 0.052. Both seeds are scored on the same shots, so the pooled test overstates significance and is not used for the decision.
- **McNemar vs MWPM** (A right & MWPM wrong / MWPM right & A wrong): C0 seed 0 184 / 868, p = 1.1e-106; C0 seed 1 189 / 954, p = 2.7e-123; C2 seed 0 178 / 991, p = 3.9e-137; C2 seed 1 204 / 919, p = 9.3e-109.
- **Decision** (rule fixed before the runs: fewer errors than C0 and p < 0.05 at every seed): **C2 does not beat C0.** At seed 0 it is significantly worse (1,477 vs 1,348 errors, p = 3.8e-6). At seed 1 it has fewer errors (1,379 vs 1,429), but not significantly (p = 0.090).
- **Seed-to-seed spread within one config** (big test, from test_wrong_idx):
  - C0 seed 0 vs seed 1: 1,348 vs 1,429 errors, 332 vs 413 of 745 discordant shots, p = 0.0034.
  - C2 seed 0 vs seed 1: 1,477 vs 1,379 errors, 446 vs 348 of 794 discordant shots, p = 0.00057.
  - Two trainings of the same config differ about as much as C2 differs from C0.

**Primary test set (7,500 shots)**

| Config | Seed | Test errors | Test LER | Val LER | McNemar vs MWPM (A right & MWPM wrong / MWPM right & A wrong) | McNemar vs C0 (fixed / newly wrong) |
|---|---|---|---|---|---|---|
| MWPM | | 36 | 0.0048 | n/a | | |
| C0 | 0 | 58 | 0.0077 | 0.0075 | 10 / 32, p = 0.00094 | |
| C0 | 1 | 54 | 0.0072 | 0.0067 | 13 / 31, p = 0.0096 | |
| C2 | 0 | 64 | 0.0085 | 0.0075 | 7 / 35, p = 1.5e-5 | 12 / 18, p = 0.36 |
| C2 | 1 | 60 | 0.0080 | 0.0069 | 9 / 33, p = 0.00027 | 17 / 23, p = 0.43 |

- **Statistical uncertainty per LER:** about ±0.0010 (7,500 test shots)
- **Comparison with Run 8** (same settings at seed 0, commit 8ac71cb, torch 2.11.0+cu128): Run 8 made 65 primary errors, C0 seed 0 makes 58; 21 fixed vs 14 newly wrong, p = 0.31.

**Training**

| Config | Seed | epochs_run | best_epoch | Wall time | Val loss, epoch 1 | Val loss, epoch 3 | Val loss, epoch 10 | Best val loss (train loss at that epoch) |
|---|---|---|---|---|---|---|---|---|
| C0 | 0 | 69 | 59 | 5,204 s (86.7 min, 75.4 s per epoch) | 0.426 | 0.143 | 0.0401 | 0.0183 (0.0219) |
| C0 | 1 | 71 | 61 | 5,269 s (87.8 min, 74.2 s per epoch) | 0.390 | 0.104 | 0.0393 | 0.0184 (0.0206) |
| C2 | 0 | 48 | 38 | 3,534 s (58.9 min, 73.6 s per epoch) | 0.106 | 0.0708 | 0.0379 | 0.0204 (0.0233) |
| C2 | 1 | 92 | 82 | 6,723 s (112.0 min, 73.1 s per epoch) | 0.134 | 0.0612 | 0.0441 | 0.0177 (0.0197) |

- All four models stopped early (10 epochs without val-loss improvement); none reached the 100-epoch cap.
- **Loss spikes** (epoch-to-epoch jump above 1.3x in train or val loss):
  - C0 seed 0: epoch 15, train 0.0390 to 0.0666 (1.71x) and val 0.0313 to 0.0987 (3.15x); epoch 29, val 0.0270 to 0.0369 (1.37x).
  - C0 seed 1: epoch 35, val 0.0235 to 0.0345 (1.47x). No train-loss spike.
  - C2 seed 0: epoch 34, val 0.0242 to 0.0324 (1.34x); epoch 40, train 0.0230 to 0.0408 (1.77x) and val 0.0221 to 0.0457 (2.06x).
  - C2 seed 1: epoch 9, train 0.0403 to 0.1024 (2.54x) and val 0.0359 to 0.0527 (1.47x); epoch 85, train 0.0208 to 0.0362 (1.74x) and val 0.0180 to 0.0284 (1.58x).
  - Both C2 runs ended right after a spike: best epochs 38 and 82, spikes at 40 and 85, and no later epoch improved on the best val loss. In both C0 runs the last spike (epochs 29 and 35) came more than 20 epochs before the best epoch.
- **Faster start for C2:**
  - Epoch-1 val loss is 0.106 and 0.134 for C2, against 0.426 and 0.390 for C0. C0 starts near the trivial 0.44.
  - First epoch with val loss below 0.05: C2 epochs 7 and 4, C0 epochs 10 and 9.
  - By epoch 10 the curves are level (C2 0.0379 and 0.0441, C0 0.0401 and 0.0393).
- **Session time:** C0 started at 12:46 UTC and C2's JSON was written at 18:38 UTC, 5.9 h for both configs. The big test was built in 39.6 s (C0) and 35.9 s (C2). MWPM decoded it in 7.3 s and 9.9 s, and GNN-A scored it in about 28 s per seed.

**Zero-fired shots**
- Big test: 15,307 of 200,000 shots (7.65%) have no fired detector. None of them has a true flip, and no model predicts a flip on any of them (0 of 15,307 for both seeds of both configs).
- Primary test set: 567 shots, also 0 true flips and 0 predicted flips for all four models.
- For C2 the prediction on these shots is a single learned constant (the empty vector through the head); for C0 it comes from the graph with every fired bit 0.

## Interpretation (Phase 3, S1)
- **Data:**
  - Fired-only pooling did not help at 300k shots. It is significantly worse at seed 0, better but not significantly at seed 1, and fails the decision rule.
  - The spread between two seeds of the same config (C0: 1,348 vs 1,429 errors, p = 0.0034) is as large as the C2 vs C0 difference. A per-seed McNemar test compares two trained models, not two architectures. With two seeds, an architecture effect smaller than this spread cannot be told apart from training noise.
  - C2 learns much faster in the first epochs, but the gap is gone by epoch 10.
- **Hypotheses, not tested here:**
  - C2's faster start comes from removing the add pool over 121 mostly unfired nodes. At initialization C2's logit is about -1, against about +147 for C0 (local check, 2026-11-16, not from a run JSON).
  - C2's poor seed-0 result is partly training instability rather than the readout itself, since the run ended right after its largest spike. The data cannot separate the two.
- **Phase 1 consistency:** C2 never pools the boundary hub, yet it did not lose clearly. This does not contradict the Phase 1 finding that the label information sits on the hub's edges. The hub is one hop from every detector that has a boundary edge, so its information can still reach the fired nodes through message passing. S1 does not test the hub directly.
- **Decision:** C2 does not enter the combined config. The `--readout fired` option stays in the code, off by default.
- **Next:** S2. See the Phase 3 plan; the spikes under constant lr 1e-3 (all four models, one to two each) bear on what to run.

## Phase 3, S2 (training recipe)
- **Date:** 2026-11-17
- **Where:** Kaggle, GPU, one session, torch 2.11.0+cu130. Three runs back to back: the C0 rerun started at 02:38 UTC, and the C0_recipe JSON was written at 09:52 UTC (7.2 h).
- **Runs:**
  - **C0 rerun:** commit 5110582 (clean). Identical command to the S1 C0, outdir `/kaggle/working/results/C0`. The JSON was not downloaded from the Kaggle session. It was recovered from the notebook output, where a `!cat` cell had printed it in full. Its MWPM wrong-shot lists match the S1 runs exactly on both test sets.
  - **C2 rerun (partial):** identical command to the S1 C2 (`--readout fired`, outdir `/kaggle/working/results/C2`). The commit is 5110582 per the session plan; the log does not print it. The JSON (run_20261117T072706Z) was deleted on Kaggle. Only the printed log survives: per-epoch losses rounded to 4 decimals, the primary-set LER mean over seeds, and big-test errors for seed 0. No test_wrong_idx, so no paired statistics.
  - **C0_recipe:** commit 9b2a066 (clean). The same command as C0 plus `--lr-schedule cosine --lr-min 1e-5 --grad-clip 1.0`, outdir `/kaggle/working/results/C0_recipe`. 9b2a066 only adds analysis and result files on top of 5110582, so the training code is identical; only the flags differ.
- **Command (C0_recipe):** `python qec_run.py --d 5 --p 0.003 --shots 50000 --split-seed 12345 --train-shots 300000 --arms A --seeds 0 1 --epochs 100 --patience 10 --lr 1e-3 --lr-schedule cosine --lr-min 1e-5 --grad-clip 1.0 --big-test-shots 200000 --expect-mwpm-errors 36 --device cuda --outdir /kaggle/working/results/C0_recipe`
- **Setup:** as S1. GNN-A, default backbone (78,053 parameters), d=5, p=0.003, seeds 0 and 1, 300,000 train shots, up to 100 epochs, patience 10, the same primary test set (`--expect-mwpm-errors 36` passed) and the same big test (200,000 shots, seed 12347, 664 MWPM errors). None resumed.
- **Files:**
  - C0 rerun: results/run_20261117T044139Z_d5_p0.003.json (recovered from the notebook output)
  - C0_recipe: results/run_20261117T095238Z_d5_p0.003.json
  - C2 rerun: analysis/kaggle_logs/c2_rerun_log_20261117T072706Z.txt (log only)
- **Analysis:** analysis/phase3_results/s2_details.json (from analysis/phase3_s2_details.py). The S1 runs are referred to below as "C0, Nov 16" and "C2, Nov 16".

**Big test set (200,000 shots, seed 12347)**

| Run | Seed | Errors | LER | Ratio to MWPM (664 errors) | McNemar vs MWPM (A right & MWPM wrong / MWPM right & A wrong) |
|---|---|---|---|---|---|
| C0, Nov 16 | 0 | 1,348 | 0.006740 | 2.03 | 184 / 868, p = 1.1e-106 |
| C0, Nov 16 | 1 | 1,429 | 0.007145 | 2.15 | 189 / 954, p = 2.7e-123 |
| C0 rerun | 0 | 1,647 | 0.008235 | 2.48 | 182 / 1,165, p = 1.1e-175 |
| C0 rerun | 1 | 1,658 | 0.008290 | 2.50 | 191 / 1,185, p = 2.3e-175 |
| C0_recipe | 0 | 1,479 | 0.007395 | 2.23 | 192 / 1,007, p = 1.0e-133 |
| C0_recipe | 1 | 1,206 | 0.006030 | 1.82 | 188 / 730, p = 5.2e-76 |
| C2 rerun (partial) | 0 | 1,425 | 0.00713 | 2.15 | p = 6.3e-123 (counts not printed) |

- Statistical uncertainty per LER: about ±0.00018 to ±0.00020 (200,000 shots).
- The C2 rerun log prints the big test for seed 0 only.

**Paired McNemar, C0_recipe vs constant-lr C0, same seed** (fixed = constant-lr C0 wrong and C0_recipe right; newly wrong = the reverse)

| Reference | Seed | Set | Fixed | Newly wrong | Wrong in both | p |
|---|---|---|---|---|---|---|
| C0, Nov 16 | 0 | big | 314 | 445 | 1,034 | 2.2e-6 |
| C0, Nov 16 | 1 | big | 473 | 250 | 956 | 8.6e-17 |
| C0 rerun | 0 | big | 434 | 266 | 1,213 | 2.3e-10 |
| C0 rerun | 1 | big | 720 | 268 | 938 | 2.2e-48 |
| C0, Nov 16 | 0 | primary | 15 | 22 | 43 | 0.32 |
| C0, Nov 16 | 1 | primary | 19 | 12 | 35 | 0.28 |
| C0 rerun | 0 | primary | 14 | 15 | 50 | 1.0 |
| C0 rerun | 1 | primary | 31 | 13 | 34 | 0.0096 |

- Against the Nov 16 C0, C0_recipe is significantly worse at seed 0 and significantly better at seed 1 on the big test.
- Against the C0 rerun it is significantly better at both seeds.
- On the primary set, only seed 1 against the C0 rerun is significant.

**Primary test set (7,500 shots, MWPM 36 errors)**

| Run | Seed | Test errors | Test LER | Val LER | McNemar vs MWPM (A right & MWPM wrong / MWPM right & A wrong) |
|---|---|---|---|---|---|
| C0, Nov 16 | 0 | 58 | 0.0077 | 0.0075 | 10 / 32, p = 0.00094 |
| C0, Nov 16 | 1 | 54 | 0.0072 | 0.0067 | 13 / 31, p = 0.0096 |
| C0 rerun | 0 | 64 | 0.0085 | 0.0085 | 11 / 39, p = 9.0e-5 |
| C0 rerun | 1 | 65 | 0.0087 | 0.0084 | 12 / 41, p = 8.2e-5 |
| C0_recipe | 0 | 65 | 0.0087 | 0.0076 | 8 / 37, p = 1.5e-5 |
| C0_recipe | 1 | 47 | 0.0063 | 0.0063 | 10 / 21, p = 0.071 |

- Statistical uncertainty per LER: about ±0.0010 (7,500 test shots).
- C2 rerun (partial): test LER 0.0077 ± 0.0007 over 2 seeds as printed (C2, Nov 16: 0.0085 and 0.0080). McNemar vs MWPM at seed 0: p = 1.1e-4 (counts not printed).

**GPU run-to-run nondeterminism (same commit, same command, same seeds)**
- **C0 rerun vs C0, Nov 16** (fixed = Nov 16 wrong and rerun right):
  - Seed 0: 1,647 vs 1,348 big-test errors; 301 fixed vs 600 newly wrong, p = 1.2e-23. Primary set: 64 vs 58; 20 vs 26, p = 0.46.
  - Seed 1: 1,658 vs 1,429 big-test errors; 342 fixed vs 571 newly wrong, p = 3.3e-14. Primary set: 65 vs 54; 16 vs 27, p = 0.13.
- **C2 rerun vs C2, Nov 16** (partial, no paired statistics): seed 0 has 1,425 vs 1,477 big-test errors. Epochs run are 59 and 74 against 48 and 92.
- The data, the seed and the code are identical, so the differences come from nondeterministic GPU kernels. The reruns diverge from the first epoch: epoch-1 val loss is 0.4300 vs 0.4263 at seed 0 and 0.3756 vs 0.3902 at seed 1. On the big test, the same-seed reruns differ by 229 to 299 errors. That is more than the C2 vs C0 difference in S1 (129 errors at seed 0, 50 at seed 1).
- **Seed spread within one run** (big test, seed 0 vs seed 1):

| Run | Seed 0 errors | Seed 1 errors | Only seed 0 wrong | Only seed 1 wrong | p |
|---|---|---|---|---|---|
| C0, Nov 16 | 1,348 | 1,429 | 332 | 413 | 0.0034 |
| C0 rerun | 1,647 | 1,658 | 364 | 375 | 0.71 |
| C0_recipe | 1,479 | 1,206 | 532 | 259 | 1.5e-22 |

**Training**

| Run | Seed | epochs_run | best_epoch | Wall time | Epoch-1 val loss | Best val loss (train loss at that epoch) | Val spikes (>1.3x) |
|---|---|---|---|---|---|---|---|
| C0, Nov 16 | 0 | 69 | 59 | 5,204 s | 0.426 | 0.0183 (0.0219) | epoch 15 (3.15x), epoch 29 (1.37x) |
| C0, Nov 16 | 1 | 71 | 61 | 5,269 s | 0.390 | 0.0184 (0.0206) | epoch 35 (1.47x) |
| C0 rerun | 0 | 48 | 38 | 3,538 s | 0.430 | 0.0210 (0.0263) | none |
| C0 rerun | 1 | 50 | 40 | 3,691 s | 0.376 | 0.0215 (0.0249) | none |
| C0_recipe | 0 | 48 | 38 | 3,589 s | 0.104 | 0.0189 (0.0219) | none |
| C0_recipe | 1 | 66 | 56 | 4,951 s | 0.110 | 0.0168 (0.0175) | none |
| C2, Nov 16 | 0 | 48 | 38 | 3,534 s | 0.106 | 0.0204 (0.0233) | epoch 34 (1.34x), epoch 40 (2.06x) |
| C2, Nov 16 | 1 | 92 | 82 | 6,723 s | 0.134 | 0.0177 (0.0197) | epoch 9 (1.47x), epoch 85 (1.58x) |
| C2 rerun (log) | 0 | 59 | 49 | not printed | 0.1199 | 0.0191 | epoch 10 (1.49x), epoch 34 (1.30x) |
| C2 rerun (log) | 1 | 74 | 64 | not printed | 0.1188 | 0.0177 | epoch 9 (2.01x) |

- All runs stopped early (10 epochs without val-loss improvement). For the C2 rerun, best_epoch is the epoch with the lowest printed val loss.
- **Train-loss spikes (>1.3x):**
  - C0 rerun and C0_recipe: none.
  - C2 rerun: seed 0 epoch 7 (0.0494 to 0.0759, 1.54x); seed 1 epoch 9 (0.0395 to 0.0584, 1.48x) and epoch 69 (0.0197 to 0.0310, 1.57x; val 1.28x, below the threshold).
  - The Nov 16 runs are listed in the S1 entry.
- The C2 rerun's seed-0 epoch-34 val spike is 0.0233 to 0.0304 in the printed 4-decimal values, a ratio of 1.305. It is at the threshold within rounding.
- **Gradient norms** (measured before clipping; 1,172 steps per epoch):
  - C0_recipe seed 0: epoch 1 mean 32.5, max 9,355, 91.4% of steps clipped. From epoch 2 on, the mean of the per-epoch means is 0.48, the largest norm 13.8, and 7.1% of steps are clipped. The last epoch has 0.9% clipped. Over the whole run, 8.8% of steps are clipped.
  - C0_recipe seed 1: epoch 1 mean 19.9, max 4,419, 93.3% clipped. From epoch 2 on: mean 0.39, largest norm 35.0, 4.1% clipped. The last epoch has 1.0% clipped. Over the whole run, 5.4% clipped.
  - C0 rerun, C2 rerun and the Nov 16 runs: not recorded (no --grad-clip).
- **lr at early stop (C0_recipe):**
  - Cosine is over the 100-epoch cap, from 1e-3 towards lr_min 1e-5.
  - Seed 0 stopped at epoch 48 with lr 5.52e-4 (55% of the initial lr); the best epoch 38 ran at 7.02e-4.
  - Seed 1 stopped at epoch 66 with lr 2.80e-4 (28%); the best epoch 56 ran at 4.28e-4.
  - The recorded values match the cosine formula. Neither run got near the low-lr end of the schedule, because early stopping ended both before epoch 70.

**Zero-fired shots:** 15,307 big-test shots; 0 true flips and 0 predicted flips for every seed of the C0 rerun and C0_recipe, as in S1.

## Interpretation (Phase 3, S2)
- **What the recipe changed (data):**
  - No loss spikes in either C0_recipe seed.
  - The first epoch is much better: val loss 0.104 and 0.110 against 0.38 to 0.43 for constant-lr C0.
  - In epoch 1 clipping was active on more than 90% of steps, with gradient norms up to 9,355. After that it clipped 4 to 7% of steps. So the clip mainly tames the very large early gradients. That is consistent with the large initial logits of the unnormalized backbone (about +147 at initialization, local check from Phase 2).
- **What it did not show (data):**
  - The C0 rerun at constant lr also had no spikes, so a run without spikes is not by itself evidence for the recipe. Spikes vary from run to run.
  - The recipe did not narrow the seed spread: 1,479 vs 1,206 errors, p = 1.5e-22, the widest of the three C0 variants.
  - C0_recipe is better than the C0 rerun at both seeds, but against the Nov 16 C0 it is worse at seed 0 and better at seed 1.
  - Cosine never reached its low-lr phase, so the recipe tested here is in practice "clip plus a mild lr decay".
- **Nondeterminism and the decision rule (data, then consequence):**
  - Rerunning the same commit, command and seed on Kaggle changed big-test errors by 229 to 299, with per-seed McNemar p = 1.2e-23 and 3.3e-14.
  - A per-seed McNemar test on one pair of runs therefore measures two particular trained models. It cannot attribute a difference to the config, and with differences this large it will find "significant" effects in either direction. The S1 C2 vs C0 comparison (129 and 50 errors) is within this run-to-run noise. The S1 decision on C2 stands as "no evidence of a benefit", not as evidence of harm.
  - The rule "fewer errors and p < 0.05 at every seed" is not a valid test of a config effect under this noise.
- **Hypothesis, not tested:** much of the run-to-run spread enters through early stopping. The reruns stopped at different points (C0 rerun at epochs 48 and 50 against 69 and 71) and are scored at different best epochs. A schedule that reaches a low lr before stopping, or a fixed epoch budget without early stopping, might reduce it.
- **Next:** decide on a new comparison protocol before more ablation sessions. For example: several independent runs per config, comparing big-test error counts across runs rather than shots within one pair, or deterministic GPU training if it can be made to work with the PyG scatter ops.

## Phase 3, S3 (recipe v2: C0 and C4)
- **Date:** 2026-11-22 to 2026-11-23
- **Where:** Kaggle, GPU, torch 2.11.0+cu130. Two runs back to back: C0 started at 16:37 UTC and its JSON was written at 20:27 UTC; C4 started at 20:27 UTC and its JSON was written at 00:35 UTC.
- **Runs:**
  - **C0, recipe v2:** commit 76da5a7 (clean). Default backbone (norm none, no residual, 78,053 parameters). Outdir `/kaggle/working/results/C0_recipe_v2`.
  - **C4, recipe v2:** commit 76da5a7 (clean). Same command plus `--residual --norm layer` (78,821 parameters). Outdir `/kaggle/working/results/C4_recipe_v2`. C4 changes two things at once, the residual connections and LayerNorm.
  - 76da5a7 only adds analysis and result files on top of 9b2a066 (and so on top of 5110582), so the training code is the same as in S1 and S2.
- **Recipe v2:** cosine over a 60-epoch cap, from lr 1e-3 to lr_min 1e-5, `--grad-clip 1.0`, patience 60. Patience equals the cap, so early stopping cannot fire: every run trains all 60 epochs and the cosine schedule runs to its end. As before, the model is scored at the epoch with the lowest val loss (best_epoch).
- **Command (C4):** `python qec_run.py --d 5 --p 0.003 --shots 50000 --split-seed 12345 --train-shots 300000 --arms A --seeds 0 1 2 --epochs 60 --patience 60 --lr 1e-3 --lr-schedule cosine --lr-min 1e-5 --grad-clip 1.0 --residual --norm layer --big-test-shots 200000 --expect-mwpm-errors 36 --device cuda --outdir /kaggle/working/results/C4_recipe_v2`. The C0 command is the same without `--residual --norm layer`, with outdir `C0_recipe_v2`.
- **Setup:** GNN-A, d=5, p=0.003, seeds 0, 1 and 2, 300,000 train shots. Same primary test set (`--expect-mwpm-errors 36` passed) and same big test (200,000 shots, seed 12347, 664 MWPM errors). The MWPM wrong-shot lists match S2 and Run 11 exactly on both test sets. Neither run was resumed.
- **Runs per config:** three seeds, so three independent training runs per config. Under the S2 finding, "seed" is a label for a run rather than a controlled variable.
- **Files:**
  - C0, recipe v2: results/run_20261122T202714Z_d5_p0.003.json
  - C4, recipe v2: results/run_20261123T003558Z_d5_p0.003.json
- **Analysis:** analysis/phase3_results/s3_details.json (from analysis/phase3_s3_details.py). "C0_recipe" below is the S2 run (results/run_20261117T095238Z_d5_p0.003.json).

**Big test set (200,000 shots, seed 12347)**

| Run | Seed | Errors | LER | Ratio to MWPM (664 errors) | McNemar vs MWPM (A right & MWPM wrong / MWPM right & A wrong) |
|---|---|---|---|---|---|
| C0, recipe v2 | 0 | 1,272 | 0.006360 | 1.92 | 184 / 792, p = 2.0e-90 |
| C0, recipe v2 | 1 | 1,249 | 0.006245 | 1.88 | 195 / 780, p = 2.1e-83 |
| C0, recipe v2 | 2 | 1,184 | 0.005920 | 1.78 | 191 / 711, p = 4.6e-71 |
| C4, recipe v2 | 0 | 968 | 0.004840 | 1.46 | 176 / 480, p = 1.8e-33 |
| C4, recipe v2 | 1 | 972 | 0.004860 | 1.46 | 193 / 501, p = 2.0e-32 |
| C4, recipe v2 | 2 | 986 | 0.004930 | 1.48 | 175 / 497, p = 1.3e-36 |

| Run | Mean errors ± SD across 3 runs | Range | Mean ratio to MWPM |
|---|---|---|---|
| C0, recipe v2 | 1,235 ± 45.6 | 1,184 to 1,272 (88) | 1.86 |
| C4, recipe v2 | 975.3 ± 9.5 | 968 to 986 (18) | 1.47 |

- SD is the sample SD (n-1) over the three runs. Statistical uncertainty per LER: about ±0.00016 to ±0.00018 (200,000 shots).

**Primary test set (7,500 shots, MWPM 36 errors)**

| Run | Seed | Test errors | Test LER | Ratio to MWPM | Val LER | McNemar vs MWPM (A right & MWPM wrong / MWPM right & A wrong) |
|---|---|---|---|---|---|---|
| C0, recipe v2 | 0 | 54 | 0.0072 | 1.50 | 0.0076 | 8 / 26, p = 0.0029 |
| C0, recipe v2 | 1 | 54 | 0.0072 | 1.50 | 0.0068 | 11 / 29, p = 0.0064 |
| C0, recipe v2 | 2 | 51 | 0.0068 | 1.42 | 0.0067 | 11 / 26, p = 0.020 |
| C4, recipe v2 | 0 | 41 | 0.0055 | 1.14 | 0.0055 | 9 / 14, p = 0.40 |
| C4, recipe v2 | 1 | 36 | 0.0048 | 1.00 | 0.0051 | 15 / 15, p = 1.0 |
| C4, recipe v2 | 2 | 38 | 0.0051 | 1.06 | 0.0059 | 8 / 10, p = 0.81 |

- Across runs: C0 53.0 ± 1.7 errors (51 to 54), mean ratio 1.47; C4 38.3 ± 2.5 errors (36 to 41), mean ratio 1.06.
- Statistical uncertainty per LER: about ±0.0008 to ±0.0010 (7,500 test shots).

**C4 vs C0 under recipe v2**
- **Decision rule (from S3 on):** config B beats config A only if every B run beats every A run on the big test (3 runs each), and the mean gap is larger than the run-to-run range within either config. Per-seed McNemar is reported but is not decisive.
- **Applied to C4 vs C0: C4 beats C0.**
  - Every C4 run beats every C0 run: the worst C4 run has 986 errors and the best C0 run has 1,184.
  - The mean gap is 259.7 errors. The run-to-run range is 88 for C0 and 18 for C4, so the gap is larger than both.
- **Same seed, paired McNemar** (reported, not decisive; fixed = C0 wrong and C4 right; newly wrong = the reverse):

| Seed | Set | Fixed | Newly wrong | Wrong in both | p |
|---|---|---|---|---|---|
| 0 | big | 554 | 250 | 718 | 2.8e-27 |
| 1 | big | 557 | 280 | 692 | 6.0e-22 |
| 2 | big | 471 | 273 | 713 | 3.7e-13 |
| 0 | primary | 23 | 10 | 31 | 0.035 |
| 1 | primary | 30 | 12 | 24 | 0.0079 |
| 2 | primary | 23 | 10 | 28 | 0.035 |

- **Cross-run comparison** (the three C4 runs against the three C0 runs, as independent samples; seeds are not matched):
  - Big test: every C4 run has fewer errors than every C0 run (C4 at most 986, C0 at least 1,184). The mean difference is 259.7 errors. Exact Mann-Whitney U = 0: one-sided p = 0.05, two-sided p = 0.10, which are the smallest values possible with 3 runs against 3. Welch t-test, two-sided: p = 0.0080.
  - Big test, all 9 cross pairs (each C4 run against each C0 run, paired McNemar): C4 has fewer errors in all 9, with p between 2.8e-27 and 3.7e-13.
  - Primary set: every C4 run is below every C0 run (C4 at most 41, C0 at least 51); mean difference 14.7 errors; Mann-Whitney one-sided p = 0.05, two-sided p = 0.10; Welch two-sided p = 0.0019. In the 9 cross pairs C4 has fewer errors in all 9, with p < 0.05 in 7 (the other two: 0.053 and 0.13).

**C0 recipe v2 vs C0_recipe (S2)**
- **What differs:** the epoch cap (60 vs 100) and patience (60 vs 10). In S2, early stopping ended the runs at epochs 48 and 66, with lr still at 55% and 28% of the initial value. In recipe v2 every run reached epoch 60 with lr 1.07e-5 (1.1% of the initial value). Same commit lineage, flags otherwise identical.
- **Same seed, paired McNemar** (fixed = C0_recipe wrong and C0 recipe v2 right):

| Seed | Set | C0_recipe errors | Recipe v2 errors | Fixed | Newly wrong | Wrong in both | p |
|---|---|---|---|---|---|---|---|
| 0 | big | 1,479 | 1,272 | 476 | 269 | 1,003 | 3.1e-14 |
| 1 | big | 1,206 | 1,249 | 320 | 363 | 886 | 0.11 |
| 0 | primary | 65 | 54 | 24 | 13 | 41 | 0.099 |
| 1 | primary | 47 | 54 | 9 | 16 | 38 | 0.23 |

- **Across runs, big test:** C0_recipe 1,342.5 ± 193.0 (2 runs, range 273); C0 recipe v2 1,235 ± 45.6 (3 runs, range 88).
- **Run-to-run disagreement on the big test** (shots wrong in only one of two runs of the same config):

| Run | Pair | Only first wrong | Only second wrong | p |
|---|---|---|---|---|
| C0_recipe | seed 0 vs 1 | 532 | 259 | 1.5e-22 |
| C0, recipe v2 | seed 0 vs 1 | 366 | 343 | 0.41 |
| C0, recipe v2 | seed 0 vs 2 | 362 | 274 | 5.5e-4 |
| C0, recipe v2 | seed 1 vs 2 | 377 | 312 | 0.015 |
| C4, recipe v2 | seed 0 vs 1 | 216 | 220 | 0.89 |
| C4, recipe v2 | seed 0 vs 2 | 201 | 219 | 0.41 |
| C4, recipe v2 | seed 1 vs 2 | 238 | 252 | 0.56 |

- **Nondeterminism at epoch 1:** C0 recipe v2 and C0_recipe have the same seeds and the same lr in epoch 1 (1e-3). The largest epoch-1 gradient norm is the same in both (9,354.8 at seed 0; 4,419.2 and 4,419.3 at seed 1), yet epoch-1 val loss is 0.124 vs 0.104 at seed 0 and 0.121 vs 0.110 at seed 1. The runs diverge within the first epoch, as in S2.

**Training**

| Run | Seed | epochs_run | best_epoch | Wall time | Epoch-1 val loss | Best val loss (train loss at that epoch) | lr at best epoch | Final lr (epoch 60) | Val spikes (>1.3x) |
|---|---|---|---|---|---|---|---|---|---|
| C0, recipe v2 | 0 | 60 | 56 | 4,480 s | 0.124 | 0.0187 (0.0179) | 2.69e-5 | 1.07e-5 | none |
| C0, recipe v2 | 1 | 60 | 46 | 4,523 s | 0.121 | 0.0172 (0.0179) | 1.55e-4 | 1.07e-5 | none |
| C0, recipe v2 | 2 | 60 | 52 | 4,590 s | 0.115 | 0.0182 (0.0162) | 6.40e-5 | 1.07e-5 | epoch 6 (0.0422 to 0.1018, 2.41x) |
| C4, recipe v2 | 0 | 60 | 45 | 4,896 s | 0.164 | 0.0156 (0.0130) | 1.74e-4 | 1.07e-5 | epoch 18 (0.0175 to 0.0245, 1.40x), epoch 31 (0.0163 to 0.0223, 1.37x) |
| C4, recipe v2 | 1 | 60 | 42 | 4,885 s | 0.170 | 0.0143 (0.0126) | 2.35e-4 | 1.07e-5 | none |
| C4, recipe v2 | 2 | 60 | 55 | 4,892 s | 0.149 | 0.0151 (0.0110) | 3.42e-5 | 1.07e-5 | none |

- **Train-loss spikes (>1.3x):** none in any of the six runs.
- **lr:** the recorded lr matches the per-epoch cosine formula with T_max = 60 in every run. All best epochs (42 to 56) fall in the second half of the schedule, at lr between 2.7e-5 and 2.4e-4.
- **Gradient norms** (measured before clipping; 1,172 steps per epoch):

| Run | Seed | Epoch 1: mean, max, clipped | From epoch 2: mean of epoch means, max, clipped | Last epoch clipped |
|---|---|---|---|---|
| C0, recipe v2 | 0 | 32.0, 9,355, 82.5% | 0.44, 18.9, 5.1% | 0.2% |
| C0, recipe v2 | 1 | 19.3, 4,419, 92.3% | 0.36, 15.8, 3.1% | 0.6% |
| C0, recipe v2 | 2 | 17.0, 2,665, 92.6% | 0.48, 32.8, 6.7% | 0.9% |
| C4, recipe v2 | 0 | 353.5, 2,239, 100% | 0.96, 572, 7.2% | 0.6% |
| C4, recipe v2 | 1 | 249.8, 2,386, 100% | 0.64, 208, 6.0% | 0.2% |
| C4, recipe v2 | 2 | 269.5, 2,078, 100% | 0.58, 123, 5.7% | 0.4% |

**Zero-fired shots:** 15,307 big-test shots; 0 true flips and 0 predicted flips for every run.

**Context: C4 at 300k against the 1M baseline.** Run 11 (1,000,000 train shots, default backbone, constant lr, no clipping, seed 0, a single run) has 1,021 big-test errors (ratio 1.54). The three C4 runs have 968, 972 and 986. Paired McNemar against Run 11 (fixed = Run 11 wrong and C4 right): 395 vs 342 (p = 0.055), 410 vs 361 (p = 0.084), 410 vs 375 (p = 0.22). The three C0 recipe v2 runs are all worse than Run 11 (p between 8.8e-19 and 5.7e-9). Run 11 is one run, and it differs from C4 in data, recipe and architecture.

## Interpretation (Phase 3, S3)
- **C4 vs C0 (data):**
  - C4 passes the decision rule: every C4 run beats every C0 run on the big test, and the mean gap (259.7 errors) is larger than the range within either config (88 and 18).
  - Under recipe v2, all three C4 runs beat all three C0 runs on both test sets. On the big test the gap is 259.7 errors on average (1.47x MWPM against 1.86x), and the closest pair is still 198 errors apart (986 vs 1,184).
  - Every one of the 9 cross pairs on the big test is significant in favour of C4. The same-seed McNemar agrees at every seed on both sets.
  - With 3 runs per config, the exact rank test cannot go below one-sided p = 0.05, and it reaches that bound.
  - On the primary set C4 is level with MWPM (36 to 41 errors against 36; no seed significant). On the big test it is still clearly worse than MWPM (p ≤ 2.0e-32 at every seed).
- **C4 vs C0 (what it does not show):**
  - C4 changes two things (residual connections and LayerNorm). These runs cannot say which one matters, or whether both are needed.
  - The C4 runs are not more stable in training: epoch-1 val loss is worse (0.149 to 0.170 against 0.115 to 0.124), every epoch-1 step was clipped, and later gradient norms reach 123 to 572 against 16 to 33 for C0. One C4 run has two val spikes.
- **Recipe v2 vs the S2 recipe (data):**
  - At seed 0 recipe v2 is significantly better (1,272 vs 1,479, p = 3.1e-14). At seed 1 it is slightly worse, not significantly (1,249 vs 1,206, p = 0.11).
  - The spread between runs is much smaller: range 88 errors over 3 runs against 273 over 2, and the seed-0 vs seed-1 disagreement is balanced (366 vs 343, p = 0.41) against 532 vs 259 (p = 1.5e-22) in S2. C4 under recipe v2 has the smallest spread so far (range 18; no seed pair significant).
  - The full schedule cannot be separated from removing early stopping: recipe v2 changes both at once.
- **Nondeterminism (data):** epoch 1 still diverges between same-seed runs (0.124 vs 0.104 val loss at seed 0). Recipe v2 did not make training deterministic, and no same-seed rerun under recipe v2 exists yet, so its run-to-run noise has not been measured directly.
- **Against the noise scale from S2 (consequence):** the C4 gap (259.7 errors on average) is about the size of the S2 same-seed rerun differences (229 to 299 errors). Those were measured under constant lr with early stopping, so they are not the noise scale for recipe v2. Within recipe v2 the run-to-run ranges (88 for C0, 18 for C4) are well below the gap. The decision rule compares against these within-config ranges, not against the S2 numbers.
  - The range term of the rule uses only 3 runs per config. With so few runs, the range can understate the true run-to-run spread.
- **Hypotheses, not tested:**
  - Training to a low lr without early stopping shrinks the run-to-run spread. This is consistent with the S2 hypothesis and with the ranges above, but different seeds also differ by nondeterminism, so a same-seed rerun under recipe v2 is needed to measure it.
  - The C4 gain comes from LayerNorm controlling the large activations of the unnormalized backbone, rather than from the residual connections. The gradient norms above do not support a simple version of this (C4's are larger), so it needs the two parts ablated separately.
  - C4 at 300k matching Run 11 at 1M suggests the architecture and recipe are worth at least as much as a 3.3x data increase here. Run 11 is one run under the old recipe, so this is a lead, not a result.
- **Next:** adopt recipe v2 and C4 as the new baseline; ablate residual and LayerNorm separately (3 runs each); one same-seed rerun under recipe v2 to measure its nondeterminism; then C4 at 1M shots.

## 2026-11-23: canonical stored eval set and the correlated-matching baseline (no training)
- **Why:** stim's seeded sampling is not portable across platforms. The same seed and stim version gave different big-test shots on Windows (MWPM 690 errors) and on Kaggle Linux (664). The canonical big test is therefore stored once and loaded with `--eval-set`.
- **File:** data/eval_d5_p0.003_seed12347_200k.npz (2,325,806 bytes). sha256 `4b9504da61a4404c3a07bed770cb33c6568a8c014f45d20562e6d5fabc292772`.
- **Provenance (file header):**
  - Exported with `export_eval_set.py` on Kaggle Linux (Linux-6.18.55+-x86_64-with-glibc2.39), 2026-11-23 12:41 UTC.
  - Commit 73a2e41 (clean), stim 1.16.0, pymatching 2.4.0.
  - d=5, p=0.003, rounds 5, 200,000 shots, sampler seed 12347, sampled in chunks of 10,000, exactly as `--big-test-shots 200000`. 120 detectors, 1,677 DEM errors.
- **Same shots as the earlier big tests:** MWPM's wrong-shot list on the stored shots is identical to the big-test MWPM list in the Phase 3 S3 JSONs (C0 and C4, recipe v2). Paired comparisons between this file and runs since Run 11 are valid.
- **MWPM:** 664 errors (LER 0.00332), stored in the file and reproduced on Windows with identical wrong shots.
- **Correlated matching:** 475 errors (LER 0.002375), 0.715x MWPM. This is PyMatching 2.4.0's two-pass correlated matching on the decomposed DEM, with `enable_correlations=True` set on both the Matching and the decode. Paired with MWPM: it fixes 350 of MWPM's errors and adds 161 new ones, p = 4e-17. Decoded on Windows. Future Kaggle runs record it themselves in the `correlated_matching` block.
- **C4 and C0 (recipe v2, S3) against correlated matching** (paired, same shots):

| Run | Seed | Errors | Ratio to correlated matching (475) | GNN right & corr wrong / corr right & GNN wrong | p |
|---|---|---|---|---|---|
| C4 | 0 | 968 | 2.04 | 186 / 679 | 1.3e-66 |
| C4 | 1 | 972 | 2.05 | 197 / 694 | 1.5e-65 |
| C4 | 2 | 986 | 2.08 | 175 / 686 | 3.6e-72 |
| C0 | 0 | 1,272 | 2.68 | 192 / 989 | 1.1e-129 |
| C0 | 1 | 1,249 | 2.63 | 199 / 973 | 9.2e-123 |
| C0 | 2 | 1,184 | 2.49 | 198 / 907 | 7.8e-109 |

- **Loader check on Windows:** `--eval-set` loading first failed on this Windows machine at the strict DEM fingerprint check. The file records sha256 `a48a3ea9...` of `str(dem)` on Kaggle Linux; Windows builds `cf79d2f6...` from the same commit and stim version. Every other check passes here:
  - the stored detector and observable bits are exactly the effect of the stored errors under the Windows DEM, so all 1,677 mechanisms have the same order and targets;
  - MWPM reproduces 664 errors with identical wrong shots.
  - So the difference is in the printed probability digits (`str(dem)` prints full float precision, for example `0.0075628575999998`), most likely last-digit rounding differences between platforms. This is not confirmed: the file stores only the hash.
  - **Loader change:** a fingerprint mismatch is now a warning, not a failure, but only when the bit-consistency and MWPM checks both pass. If either fails, loading still fails, and the error says the fingerprint also differs. The loader prints each check's result, and runs record them in `big_test.eval_set.checks`. On Windows the canonical file now loads with `dem_fingerprint FAIL` (warning) and the three other checks passing.
- **From now on:** every run uses `--eval-set data/eval_d5_p0.003_seed12347_200k.npz` in place of `--big-test-shots 200000`.

## Phase 3, S4 (auxiliary targets and fresh training data, on C4)
- **Date:** 2026-11-23 to 2026-11-24
- **Where:** Kaggle, GPU, torch 2.11.0+cu130, stim 1.16.0. Two separate sessions.
- **Runs:**
  - **aux_C4_v2:** commit 986a728 (clean), started 10:21 UTC. Raw and ZX arms, seeds 0 1 2. 986a728 only adds analysis and result files on top of 76da5a7 (the S3 C4 commit), so the training code is the S3 code.
  - **C4_fresh_v2:** commit ed15ffa (clean), started 19:41 UTC. A arm, seeds 0 1 2, `--fresh-train`.
- **Commands:**
  - aux: `python qec_run.py --d 5 --p 0.003 --shots 50000 --split-seed 12345 --train-shots 300000 --arms Raw ZX --seeds 0 1 2 --lambdas 0.1 --aux-data-qubits-only --aux-class-weight inv-freq --residual --norm layer --epochs 60 --patience 60 --lr 1e-3 --lr-schedule cosine --lr-min 1e-5 --grad-clip 1.0 --big-test-shots 200000 --expect-mwpm-errors 36 --device cuda --outdir /kaggle/working/results/aux_C4_v2`
  - fresh: `python qec_run.py --d 5 --p 0.003 --shots 50000 --split-seed 12345 --train-shots 300000 --fresh-train --arms A --seeds 0 1 2 --residual --norm layer --epochs 60 --patience 60 --lr 1e-3 --lr-schedule cosine --lr-min 1e-5 --grad-clip 1.0 --eval-set data/eval_d5_p0.003_seed12347_200k.npz --expect-mwpm-errors 36 --device cuda --outdir /kaggle/working/results/C4_fresh_v2`
- **Setup:** both on the C4 backbone (residual + LayerNorm) with recipe v2, as S3 C4.
  - **aux:** λ fixed at 0.1 (no grid), aux head on the 25 data qubits, inverse-frequency class weights from the training split. Raw weights I/X/Y/Z 0.26 / 10.98 / 17.19 / 18.92, ZX 0.27 / 7.59 / 17.05 / 11.59. 107,721 parameters with the aux head (78,821 without; the head is used in training only). Same fixed 300,000 training shots as S3 (35,000 base + 265,000 from seed 12346).
  - **fresh:** 300,000 new shots every epoch, epoch e from sampler seed 13,345,000 + e (13,345,001 to 13,345,060), recorded in `provenance.fresh_train`. No fixed training set.
- **Test sets:** the same primary set (`--expect-mwpm-errors 36` passed) and the same 200,000 big-test shots. The aux run sampled its big test on Kaggle (seed 12347); its MWPM wrong-shot list equals the stored eval set's. The fresh run loaded the stored eval set with all four checks passing, including the strict DEM fingerprint (Kaggle Linux). Its JSON records correlated matching as 475 errors, the same wrong shots as the canonical value.
- **Compared against:** the S3 C4 runs (results/run_20261123T003558Z_d5_p0.003.json), "C4" below. Same code, recipe, backbone and test shots.
- **Files:**
  - aux: results/run_20261123T184608Z_d5_p0.003.json
  - fresh: results/run_20261123T232850Z_d5_p0.003.json, with results/run_20261123T232850Z_d5_p0.003_weights/ (3 files, 327,787 bytes each) and results/run_20261123T232850Z_d5_p0.003_bigtest_probs.npz (2,024,720 bytes)

**Big test set (200,000 shots, MWPM 664 errors, correlated matching 475)**

| Run | Seed 0 | Seed 1 | Seed 2 | Mean | Range | Ratio to MWPM | Ratio to corr. matching |
|---|---|---|---|---|---|---|---|
| C4 (S3) | 968 | 972 | 986 | 975.3 | 18 | 1.47 | 2.05 |
| C4 + aux raw | 1,133 | 1,165 | 1,060 | 1,119.3 | 105 | 1.69 | 2.36 |
| C4 + aux ZX | 1,036 | 1,161 | 1,112 | 1,103.0 | 125 | 1.66 | 2.32 |
| C4 + fresh data | 921 | 823 | 848 | 864.0 | 98 | 1.30 | 1.82 |

- Paired against MWPM, every run of every arm is significantly worse (fresh: 168 / 425, 176 / 335, 159 / 343; p from 1.8e-12 to 1.2e-26). The same holds against correlated matching (fresh: p from 1.8e-38 to 3.3e-56).
- Zero-fired shots: 15,307; 0 true and 0 predicted flips for every run, as before.

**Decision rule** (every B run beats every A run on the big test, and the mean gap exceeds the range within either config)
- **Fresh data beats C4.** The worst fresh run (921) is below the best C4 run (968). The mean gap of 111.3 exceeds both ranges (98 and 18). It passes, but the gap only just exceeds the fresh runs' own range.
- **C4 beats both aux arms.** The worst C4 run (986) is below the best Raw (1,060) and ZX (1,036) runs. Gaps 144.0 (Raw) and 127.7 (ZX), above all ranges. The auxiliary target makes the model worse.
- **ZX vs Raw: no difference.** Gap 16.3 errors, ranges 105 and 125; neither config's runs all beat the other's.
- **Same-seed paired McNemar** (reported, not decisive; fixed = first wrong & second right):

| Second vs first | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| fresh vs C4 | 285 / 238, p = 0.044 | 284 / 135, p = 2.7e-13 | 299 / 161, p = 1.2e-10 |
| ZX vs C4 | 264 / 332, p = 0.006 | 267 / 456, p = 2.0e-12 | 286 / 412, p = 2.1e-6 |
| Raw vs C4 | 238 / 403, p = 7.4e-11 | 252 / 445, p = 2.5e-13 | 233 / 307, p = 0.0017 |
| ZX vs Raw | 380 / 283, p = 1.9e-4 | 325 / 321, p = 0.91 | 306 / 358, p = 0.048 |

The ZX vs Raw rows go in both directions across seeds, which is what run-to-run noise looks like.

**Primary test set (7,500 shots, MWPM 36 errors, correlated matching 21)**

| Run | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| C4 (S3) | 41 | 36 | 38 |
| C4 + aux raw | 52 | 53 | 45 |
| C4 + aux ZX | 47 | 50 | 49 |
| C4 + fresh data | 40 | 30 | 35 |

- Fresh vs MWPM: 7 / 11 (p = 0.48), 9 / 3 (p = 0.15), 5 / 4 (p = 1.0). Level with MWPM on this set; seed 1 has fewer errors than MWPM, not significantly. As before, this set is too small to resolve the gap the big test shows.
- ZX vs MWPM: p = 0.013, 0.020, 0.019 (worse). ZX vs Raw: p = 0.42, 0.73, 0.54.

**Aux heads (test set, selected λ 0.1; not collapsed)**
- Raw: non-identity recall 0.917 / 0.917 / 0.915. Of the slots it predicts as non-identity, 43.0% / 43.5% / 44.3% have the exact Pauli right. The true non-identity density is 0.051, and it predicts non-identity on 0.109 / 0.107 / 0.105 of slots.
- ZX: recall 0.892 / 0.888 / 0.892, precision 40.4% / 38.5% / 39.2%, true density 0.069, predicted 0.152 / 0.158 / 0.156.
- So the heads learn real structure (precision about 6 to 9x the base rate) and over-predict non-identity about 2x, as the class weights push them to.

**Training**

| Run | Seed | best_epoch (of 60) | Epoch-1 val loss | Best val loss (train loss at that epoch) | Val spikes (>1.3x) | s / epoch |
|---|---|---|---|---|---|---|
| C4 (S3) | 0 / 1 / 2 | 45 / 42 / 55 | 0.164 / 0.170 / 0.149 | 0.0156 (0.0130) / 0.0143 (0.0126) / 0.0151 (0.0110) | 18, 31 / none / none | 81.6 / 81.4 / 81.5 |
| C4 + aux raw | 0 / 1 / 2 | 51 / 48 / 43 | 0.180 / 0.181 / 0.178 | 0.0450 (0.0410) / 0.0450 (0.0407) / 0.0429 (0.0420) | none | 83.0 / 83.2 / 83.2 |
| C4 + aux ZX | 0 / 1 / 2 | 46 / 42 / 48 | 0.198 / 0.173 / 0.207 | 0.0509 (0.0502) / 0.0535 (0.0512) / 0.0519 (0.0501) | none | 83.2 / 83.2 / 83.1 |
| C4 + fresh data | 0 / 1 / 2 | 60 / 58 / 60 | 0.174 / 0.152 / 0.154 | 0.0150 (0.0142) / 0.0136 (0.0139) / 0.0130 (0.0135) | none / 7 / none | 74.8 / 74.7 / 74.7 |

- The aux losses include λ times the aux cross-entropy, so they are not comparable with the A-arm losses.
- **Fresh data:**
  - Train loss at the best epoch is now level with val loss (C4 on the fixed set: train 0.011 to 0.013 below val 0.014 to 0.016).
  - The best epochs sit at the end of the schedule (58 to 60), so the runs were still improving when the cosine schedule ended.
  - Epochs are 8% faster than C4's (batches built from detector bits, no PyG objects or collation).
- **GNN inference on the big test:** 29.7 to 30.8 s per run (fresh), 30.1 to 30.3 s (aux).

**Saved models (fresh run): checked on another machine**
- The weights and probabilities came from the Kaggle output bundle. The individual downloads are identical to the bundle's files. The bundle's JSON has the same content as results/run_20261123T232850Z_d5_p0.003.json; only the whitespace differs.
- Reloading each seed's weights on Windows CPU (`torch.load(..., weights_only=True)`) and predicting the stored eval set reproduces the run's wrong-shot list exactly (921, 823, 848). The probabilities agree with the saved GPU values to within 3e-6.
- **Ensembles of the 3 fresh runs:** averaging the saved probabilities gives 826 errors, majority vote 819. The best single run makes 823. Ensemble vs that run: 79 fixed, 82 newly wrong, p = 0.87.

## Interpretation (Phase 3, S4)
- **Fresh data (data):**
  - Fresh data passes the rule on top of C4: 975 → 864 mean errors, 1.47x → 1.30x MWPM, at slightly lower GPU time per epoch.
  - The fixed 300,000-shot set was limiting the C4 model: its train/val gap closes with fresh shots, and the best epoch moves to the end of the schedule.
  - Run-to-run spread is larger than C4's (range 98 vs 18). The pass is narrow on the range term.
- **Auxiliary targets (data):**
  - Neither auxiliary target helps. Both make the C4 model clearly worse (by 128 and 144 errors), and the ZX-propagated target is no better than the raw one.
  - This is the first post-fix ZX test at d=5, and the core SpiderTrace hypothesis is not supported in this setting.
  - The heads are alive (precision 6 to 9x the base rate), so this is not a collapsed-head artefact.
- **Hypotheses, not tested:**
  - λ = 0.1 may be too large for this backbone. No λ grid was run, so "aux hurts" holds for λ = 0.1 only.
  - The aux head reads 25 per-qubit targets from one pooled graph vector. It may compete with the flip head for the same 288 dimensions. A node-level aux head (targets read from node states) would not.
  - Fresh data plus a longer schedule (best epochs at the end) may improve further.
- **Ensembles (data):** 3-run ensembles land at the best single run's level (819 to 826 vs 823), not below it. They remove the risk of a bad run rather than improving on the best.
- **Next:**
  - Make fresh data part of the baseline recipe.
  - Residual-only and LayerNorm-only with fresh data (3 runs each).
  - Optionally, a longer schedule (for example 100 epochs) with fresh data.
  - Drop the auxiliary target unless a λ grid or a node-level head is tried.

## Phase 3, S5 (35k training graphs: C0, C4, C4 + aux ZX)
- **Date:** 2026-11-24
- **Where:** Kaggle, GPU, torch 2.11.0+cu130, torch_geometric 2.8.1, stim 1.16.0, PyMatching 2.4.0. One session; runs started 05:54 (C4), 06:32 (C4 + ZX) and 07:11 (C0) UTC.
- **Commit:** ba42925 (clean) for all three.
- **Purpose:**
  - Does the C4 backbone (residual + LayerNorm) help at a small fixed training set too, and by how much compared with 300k?
  - Does the auxiliary ZX target help when data is scarce, where extra supervision would matter most?
- **Commands** (common part: `python qec_run.py --d 5 --p 0.003 --shots 50000 --split-seed 12345 --train-shots 35000 --seeds 0 1 2 --epochs 60 --patience 60 --lr 1e-3 --lr-schedule cosine --lr-min 1e-5 --grad-clip 1.0 --eval-set data/eval_d5_p0.003_seed12347_200k.npz --expect-mwpm-errors 36 --device cuda`):
  - C0: `--arms A --outdir /kaggle/working/results/base_v2_35k`
  - C4: `--arms A --residual --norm layer --outdir /kaggle/working/results/resln_v2_35k`
  - C4 + ZX: `--arms ZX --lambdas 0.1 --aux-data-qubits-only --aux-class-weight inv-freq --residual --norm layer --outdir /kaggle/working/results/aux_zx_35k`
- **Setup:**
  - Recipe v2, as S3 and S4. Training set: the 35,000 base shots of the split (seed 12345), no extra shots. Val 7,500, test 7,500.
  - Parameters: C0 78,053, C4 78,821, C4 + ZX 107,721 (aux head used in training only).
  - ZX class weights I/X/Y/Z 0.27 / 7.61 / 17.30 / 11.65, from the 35k training split (S4 at 300k: 0.27 / 7.59 / 17.05 / 11.59).
- **Test sets:** the same primary set (`--expect-mwpm-errors 36` passed; correlated matching 21). All three runs loaded the stored eval set with all four checks passing, sha256 4b9504da...2772; MWPM 664, correlated matching 475.
- **Compared against:** S3 C0 and S3 C4 at 300k (results/run_20261122T202714Z_d5_p0.003.json, results/run_20261123T003558Z_d5_p0.003.json). Same code path, recipe and test shots; only the training-set size differs.
- **Files** (each with a `_weights/` folder of 3 files and a `_bigtest_probs.npz`):
  - C0: results/run_20261124T074644Z_d5_p0.003.json
  - C4: results/run_20261124T063211Z_d5_p0.003.json
  - C4 + ZX: results/run_20261124T071047Z_d5_p0.003.json

**Big test set (200,000 shots, MWPM 664 errors, correlated matching 475)**

| Run | Train graphs | Seed 0 | Seed 1 | Seed 2 | Mean | Range | Ratio to MWPM | Ratio to corr. matching |
|---|---|---|---|---|---|---|---|---|
| C0 | 35k | 2,491 | 2,502 | 2,371 | 2,454.7 | 131 | 3.70 | 5.17 |
| C4 | 35k | 2,191 | 2,245 | 2,150 | 2,195.3 | 95 | 3.31 | 4.62 |
| C4 + aux ZX | 35k | 2,160 | 2,190 | 2,431 | 2,260.3 | 271 | 3.40 | 4.76 |
| C0 (S3) | 300k | 1,272 | 1,249 | 1,184 | 1,235.0 | 88 | 1.86 | 2.60 |
| C4 (S3) | 300k | 968 | 972 | 986 | 975.3 | 18 | 1.47 | 2.05 |

- Paired against MWPM, every 35k run is significantly worse (fixed / newly wrong: C0 192 / 2,019, 182 / 2,020, 188 / 1,895; C4 177 / 1,704, 178 / 1,759, 172 / 1,658; ZX 165 / 1,661, 176 / 1,702, 174 / 1,941; every p below 1e-300).
- Zero-fired shots: 15,307; 0 true and 0 predicted flips for every run, as before.

**Decision rule**
- **C4 beats C0 at 35k.** The worst C4 run (2,245) is below the best C0 run (2,371). The mean gap of 259.3 exceeds both ranges (131 and 95). It passes.
- **Same gap as at 300k:** 259.3 errors at 35k, 259.7 at 300k (S3). As a share of C0's errors: 10.6% at 35k, 21.0% at 300k.
- **Same data effect for both backbones:** going from 35k to 300k removes 1,219.7 errors (C0) and 1,220.0 (C4).
- **C4 + ZX vs C4 at 35k: no decision either way.** ZX's mean is 65.0 errors higher. Two ZX runs (2,160, 2,190) are level with C4's best runs, and the third (2,431) is the worst of the six. The gap is below both ranges (95 and 271). At 300k (S4), C4 beat ZX by 127.7.
- **Same-seed paired McNemar** (reported, not decisive; fixed = first wrong & second right):

| Second vs first | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| C4 vs C0 (35k) | 787 / 487, p = 3.9e-17 | 799 / 542, p = 2.4e-12 | 786 / 565, p = 2.0e-9 |
| ZX vs C4 (35k) | 520 / 489, p = 0.34 | 544 / 489, p = 0.093 | 461 / 742, p = 5.1e-16 |

**Primary test set (7,500 shots, MWPM 36 errors, correlated matching 21)**

| Run | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| C0, 35k | 98 | 96 | 87 |
| C4, 35k | 75 | 84 | 77 |
| C4 + aux ZX, 35k | 75 | 80 | 85 |

- All worse than MWPM: C0 p = 4.7e-12, 2.7e-11, 1.7e-9; C4 p = 1.2e-6, 4.5e-9, 2.8e-7; ZX p = 1.5e-7, 1.0e-7, 4.8e-9.
- C0 at 35k is at the level of Run 6 (same data, old recipe, 100 epochs, 1 run: 93 errors).

**Aux head (ZX, test set, λ 0.1; not collapsed)**
- Non-identity recall 0.826 / 0.826 / 0.822. Precision 27.0% / 28.0% / 27.0%, against a true non-identity density of 0.069 (about 4x the base rate).
- It predicts non-identity on 0.210 / 0.202 / 0.209 of slots, about 3x the true density.
- At 300k (S4): recall 0.888 to 0.892, precision 38.5% to 40.4%, predicted 0.152 to 0.158. The head is weaker with less data, but it still learns.

**Training**

| Run | Seed | best_epoch (of 60) | Epoch-1 val loss | Best val loss (train loss at that epoch) | Val spikes (>1.3x) | s / epoch |
|---|---|---|---|---|---|---|
| C0, 35k | 0 / 1 / 2 | 56 / 55 / 50 | 0.455 / 0.440 / 0.456 | 0.0408 (0.0344) / 0.0355 (0.0331) / 0.0340 (0.0335) | none / 19 / 18 | 11.0 / 11.0 / 11.0 |
| C4, 35k | 0 / 1 / 2 | 50 / 59 / 59 | 0.680 / 0.504 / 0.726 | 0.0333 (0.0308) / 0.0348 (0.0301) / 0.0332 (0.0304) | 16 / 2, 5, 8, 28 / 4, 7, 12 | 11.7 / 11.7 / 11.8 |
| C4 + aux ZX, 35k | 0 / 1 / 2 | 49 / 42 / 59 | 1.475 / 1.446 / 1.035 | 0.0807 (0.0773) / 0.0822 (0.0737) / 0.0856 (0.0765) | none / none / 2 | 11.8 / 11.8 / 11.8 |

- The ZX losses include λ times the aux cross-entropy, so they are not comparable with the A-arm losses.
- All runs ran the full 60 epochs. C4's val loss spikes early (epochs 2 to 16, plus 28 in seed 1), but each run recovers.
- **GNN inference on the big test:** 29.2 to 29.3 s (C0), 30.4 to 30.8 s (C4), 30.5 to 30.9 s (ZX).

## Interpretation (Phase 3, S5)
- **Backbone (data):**
  - C4 beats C0 at 35k as well as at 300k, by the same absolute amount (about 260 errors).
  - Over this range the backbone effect and the data effect add up: each backbone drops by about 1,220 errors from 35k to 300k.
  - In relative terms the backbone matters more with more data (10.6% → 21.0% of C0's errors), because the total shrinks while the gap stays the same.
- **"Less data needed" (C2b): not shown yet.** Two sizes per backbone cannot say how many graphs C0 needs to match C4.
  - Under an assumption, not a measurement: if C0's errors fall linearly in log(training graphs) between its 35k and 300k means, C0 would need about 55,000 graphs to match C4 at 35k, and about 474,000 (an extrapolation) to match C4 at 300k. Both are about 1.6x the data. Values from `gml_final/numbers.md` key `scaling.v2_loglinear_equiv_graphs`. (Superseded by S6: the 100k runs tested this assumption and it held; that key was replaced by `scaling.v2_loglinear_check_100k`, `scaling.v2_loglinear_fit` and `scaling.v2_equiv_data_factor`.)
  - The 100k runs test the log-linear assumption directly.
- **Auxiliary ZX target at low data (data):**
  - No gain at 35k either. The hypothesis that extra supervision pays off when data is scarce is not supported.
  - Unlike at 300k, it is also not clearly harmful: one bad run out of three decides the mean, and the same-seed McNemar goes both ways (seeds 0 and 1 not significant, seed 2 strongly against ZX).
  - The head learns less at 35k (precision 27% vs about 39%), so the extra target is noisier exactly where it was meant to help.
- **Hypotheses, not tested:**
  - λ = 0.1 is still the only weight tried.
  - The early val spikes in C4 at 35k (none at 300k in seeds 1 and 2) may come from the small training set and the full lr of 1e-3 at the start of the cosine schedule.
- **Next:**
  - C0 and C4 at 100k (3 runs each): a third point on the scaling curve, and a direct check of the log-linear assumption.
  - Residual-only and LayerNorm-only at 300k: which half of C4 matters.

## 2026-11-24: smoothing inside the trained models (analysis, no training)
- **Question:** C4 was motivated by the Phase 1 oversmoothing diagnosis, which was measured at initialisation (d=3) and on one trained d=3 default model. Do the trained d=5 models differ the way that motivation predicts?
- **Where:** local Windows CPU, torch 2.14.1+cpu (as recorded in the output JSON; corrected 2026-11-27 from "2.11.0"). Code at 083700f plus the new, uncommitted `analysis/p4_trained_smoothing.py`.
- **Command:** `python analysis/p4_trained_smoothing.py` (defaults: 4,000 shots, probe on the first 1,000). Wall time 306 s.
- **Models:** the saved weights of S5 C0 and S5 C4 (35k) and of S4 C4 + fresh data (the final model), seeds 0 1 2. Plus C0 and C4 before training, built as `run_arm` builds them (`_seed_all(seed)`, then `build_model`). The CUDA runs built their models on CPU from the same torch seed, so these should be their starting weights; this is not checked.
- **Shots:** the first 4,000 shots of the stored eval set (5.02 fired detectors per shot on average, 318 with none). The file loaded with the strict DEM fingerprint failing and the bit and MWPM checks passing (Windows; the warning path from 4f759ad).
- **Check:** every reloaded trained model gives exactly its run's wrong-shot list on these shots (C0 46 / 45 / 46, C4 39 / 48 / 37, final 21 / 17 / 15).
- **Metrics:** as in Phase 1 (`analysis/p3_oversmoothing.py`), on x_k, the node states layer k passes on (k = 4 is what the readout pools), eval mode. For C4, x_k = x_{k-1} + relu(LN(conv_k(x_{k-1}))). Each metric is averaged over shots, then over seeds.
- **Output:** analysis/phase3_results/p4_trained_smoothing.json. The ledger keys `smooth.*` in `gml_final/numbers.md` are computed from it.

**Layer 4, mean of 3 seeds**

| Metric | C0, untrained | C0, trained 35k | C4, untrained | C4, trained 35k | C4 + fresh (final) |
|---|---|---|---|---|---|
| Cosine, all node pairs | 0.994 | 0.517 | 0.981 | 0.493 | 0.246 |
| Cosine, fired vs unfired detectors | 0.994 | 0.491 | 0.974 | -0.033 | -0.104 |
| Pairs with cosine > 0.99 | 0.735 | 0.153 | 0.281 | 0.000 | 0.000 |
| Dirichlet energy (scale-free) | 3.14 | 10.9 | 0.026 | 2.02 | 6.53 |
| Effective rank (of 96) | 1.04 | 1.42 | 5.11 | 4.48 | 3.75 |
| Mean norm: fired / unfired / boundary | 58.3 / 55.0 / 372.7 | 0.82 / 0.67 / 16.8 | 19.8 / 19.8 / 19.8 | 6.26 / 2.29 / 7.92 | 5.43 / 1.34 / 12.7 |
| Linear probe for the fired bit (balanced accuracy) | 0.758 | 0.665 | 1.000 | 1.000 | 1.000 |

**Linear probe for the fired bit, layers 0 to 4**
- C0 untrained: 1.000, 0.999, 0.918, 0.831, 0.758
- C0 trained 35k: 1.000, 0.997, 0.913, 0.801, 0.665 (seeds at layer 4: 0.676, 0.661, 0.658)
- C4 untrained, C4 trained 35k, final: 1.000 at every layer for every seed

**Cosine fired vs unfired, layers 1 to 4:** C0 trained 0.106, 0.297, 0.596, 0.491. C4 trained 0.147, 0.012, -0.023, -0.033.

## Interpretation (smoothing inside the trained models)
- **At initialisation, C0 oversmooths at d=5 as at d=3:** layer-4 cosine 0.994, 74% of pairs above 0.99, rank 1.04. Norms grow about 14x (fired) to 16x (unfired) for detectors and about 107x at the boundary node from layer 0 to layer 4.
- **After training, C0 is no longer oversmoothed in the classic sense:** cosine 0.52, and the Dirichlet energy is high (10.9), not near 0. "The trained default oversmooths" is not supported.
- **What persists in trained C0:**
  - Its states stay near rank 1 (1.42).
  - The boundary node's norm is about 25x an unfired detector's.
  - The fired bit becomes hard to read linearly with depth (probe 1.00 → 0.66), and fired and unfired detectors become more alike (cosine 0.11 at layer 1, 0.49 at layer 4).
- **C4 keeps the local signal:** fired and unfired states are about orthogonal from layer 2 on, the probe stays at 1.00, the rank stays about 4.5, and the boundary norm is about 3.5x an unfired detector's.
- **C4 at initialisation** also has high cosine (0.98) but no norm blow-up and rank 5. What it prevents at the start is the blow-up and the rank collapse, not high cosine.
- **Caveats:**
  - The probe at 1.00 for C4 is partly by construction: the skip path carries the encoder output, which contains the fired bit, to every layer.
  - A linear probe only measures linear readability; C0 may still carry the fired bit non-linearly.
  - The link to errors is correlational: a large representational difference comes with a 10.6% error difference at 35k (S5).
- **Wording for C2:** "Residual + LayerNorm keeps each detector's own signal through depth, which the default backbone loses; the classic oversmoothing seen at initialisation is mostly undone by training in both."

## Phase 3, S6 (100k training graphs: C0 and C4)
- **Date:** 2026-11-24
- **Where:** Kaggle, GPU, torch 2.11.0+cu130, torch_geometric 2.8.1, stim 1.16.0, PyMatching 2.4.0. One session; C4 started 09:00 UTC, C0 10:34 UTC.
- **Commit:** ba42925 (clean) for both.
- **Purpose:** a third training-set size, to test the assumption written down in S5. That assumption was that errors fall linearly in log(training graphs) between 35k and 300k, which gives about 1.6x data equivalence for C4.
- **Commands** (common part as S5, with `--train-shots 100000`):
  - C0: `--arms A --outdir /kaggle/working/results/base_v2_100k`
  - C4: `--arms A --residual --norm layer --outdir /kaggle/working/results/resln_v2_100k`
- **Setup:** recipe v2. Training set: the 35,000 base shots plus the first 65,000 extra shots (seed 12346, the same extra stream as the 300k runs). So the 35k, 100k and 300k training sets are nested. Val 7,500, test 7,500. C0 has 78,053 parameters, C4 78,821.
- **Test sets:** the same primary set (`--expect-mwpm-errors 36` passed). Both runs loaded the stored eval set with all four checks passing (sha256 4b9504da...2772).
- **Files** (each with a `_weights/` folder of 3 files and a `_bigtest_probs.npz`):
  - C0: results/run_20261124T120138Z_d5_p0.003.json
  - C4: results/run_20261124T103415Z_d5_p0.003.json

**C0 seed 0 failed to train**
- Epoch 1: train loss 1.619, gradient norm max 9,152 (64% of steps clipped). From epoch 2 to 60, train loss stayed at 0.430 to 0.431, val loss at 0.439 to 0.443, val recall 0.000. Best epoch 2.
- The saved model outputs the same probability, 0.160, on all 200,000 big-test shots and never predicts a flip. Its 30,353 big-test errors are exactly the shots with a true flip; 1,110 on the primary set.
- Epoch-1 gradient spikes are not unique to this run. C0 seeds 1 and 2 had 4,067 and 2,035, and C4 2,304 / 2,414 / 2,179 (every step clipped). All of those recovered.
- **Tally on the big test so far:** C0 under recipe v2, 1 failed run of 9 (S3, S5, S6). C4-backbone runs, 0 of 21 (S3 C4; S4 aux Raw, aux ZX and fresh; S5 C4 and C4 + ZX; S6 C4). The ledger flags failed runs as `<run>.failed_runs`.

**Big test set (200,000 shots, MWPM 664 errors, correlated matching 475)**

| Run | Train graphs | Seed 0 | Seed 1 | Seed 2 | Mean | Range | Ratio to MWPM | Ratio to corr. matching |
|---|---|---|---|---|---|---|---|---|
| C0 | 100k | (30,353, failed) | 1,913 | 1,867 | 1,890.0 (2 runs) | 46 | 2.85 | 3.98 |
| C4 | 100k | 1,631 | 1,626 | 1,503 | 1,586.7 | 128 | 2.39 | 3.34 |

- Paired against MWPM, every trained run is significantly worse (fixed / newly wrong: C0 seeds 1 and 2, 179 / 1,428 and 199 / 1,402; C4 196 / 1,163, 192 / 1,154, 200 / 1,039; p below 1e-136).
- Zero-fired shots: 15,307; 0 predicted flips for every run, including the failed one.

**Decision rule, C4 vs C0 at 100k**
- **As written (all 3 runs): not passed.** Every C4 run beats every C0 run, but the failed run makes C0's range 28,486, larger than the mean gap of 9,791.
- **Without the failed run: passes.** The worst C4 run (1,631) is below the best remaining C0 run (1,867). Gap 303.3, ranges 46 (2 runs) and 128. Both versions are in the ledger: `rule.resln_v2_100k_vs_base_v2_100k` and `..._excl_failed`.
- **Same-seed paired McNemar** (C4 vs C0, fixed = C0 wrong & C4 right): seed 0 29,305 / 583 (failed run); seed 1 787 / 500, p = 1.2e-15; seed 2 831 / 467, p = 3.6e-24.

**Primary test set (7,500 shots, MWPM 36 errors)**
- C0: 1,110 (failed) / 79 / 73. C4: 64 / 61 / 63.
- All trained runs are worse than MWPM: C0 p = 1.0e-7, 2.0e-6; C4 p = 2.3e-4, 8.0e-4, 2.7e-4.

**Training**

| Run | Seed | best_epoch (of 60) | Epoch-1 val loss | Best val loss (train loss at that epoch) | Val spikes (>1.3x) | s / epoch |
|---|---|---|---|---|---|---|
| C0, 100k | 0 / 1 / 2 | 2 / 52 / 54 | 0.439 / 0.381 / 0.429 | 0.4392 (0.4314) / 0.0281 (0.0256) / 0.0272 (0.0239) | none / 8 / none | 27.8 / 28.1 / 28.1 |
| C4, 100k | 0 / 1 / 2 | 43 / 34 / 37 | 0.449 / 1.337 / 0.508 | 0.0223 (0.0222) / 0.0244 (0.0224) / 0.0214 (0.0208) | none / none / 9 | 30.1 / 30.2 / 30.2 |

- **GNN inference on the big test:** 30.1 to 30.2 s (C0), 31.8 to 31.9 s (C4).

**Scaling, recipe v2, fixed training sets** (means; C0 at 100k without the failed run)

| Train graphs | C0 | C4 | Gap |
|---|---|---|---|
| 35k (S5) | 2,454.7 | 2,195.3 | 259.3 |
| 100k (S6) | 1,890.0 | 1,586.7 | 303.3 |
| 300k (S3) | 1,235.0 | 975.3 | 259.7 |

- **The S5 assumption holds:** interpolating each backbone's 35k and 300k means in log(training graphs) predicts 1,858.7 (C0) and 1,599.2 (C4) at 100k; observed 1,890.0 and 1,586.7 (+31.3 and -12.5).
- **Least-squares fit, errors = a + b ln(N), through the three means:**
  - C0: b = -567.9 errors per e-fold of data; residuals -10.7, +20.9, -10.2.
  - C4: b = -567.8; residuals +4.3, -8.3, +4.1.
  - The two lines are parallel: C4 shifts the curve and leaves the slope unchanged.
- **Data equivalence:** on C0's fitted line, C0 needs 1.61x, 1.64x and 1.61x the training graphs to match C4's mean at 35k, 100k and 300k. The 300k value extrapolates C0's line slightly beyond 300k.
- Ledger keys: `scaling.v2_big`, `scaling.v2_loglinear_check_100k`, `scaling.v2_loglinear_fit`, `scaling.v2_equiv_data_factor`.

## Interpretation (Phase 3, S6)
- **C2b is measured, not assumed:** over 35k to 300k fixed training graphs, residual + LayerNorm is worth about 1.6x the training data. The curves are straight in log(data) and parallel, so the factor is the same at every size tested.
- **Data dominates the backbone:** an e-fold more data removes about 568 errors for either backbone. The backbone change removes about 260 to 300, about half an e-fold of data (0.46 to 0.53), hence the factor of about 1.6.
- **Stability (data, small numbers):** one C0 run collapsed to a constant output and never trained; no C4-backbone run has. This fits the S5 smoothing analysis (C0's norms blow up at initialisation, C4's do not), but 1 failure in 9 runs is too few to estimate a failure rate.
- **The decision rule's range term is not robust to a failed run.** One collapsed run hides a clear effect. Proposal: report failed runs separately (defined as predicting no flip on every shot) and apply the rule to the runs that trained, with the failure count stated. A replacement seed would restore 3 runs at 100k.
- **Next:**
  - Optional: C0 at 100k, seed 3, as a replacement (about 30 min GPU).
  - Residual-only and LayerNorm-only at 300k (session C), as planned.

## Phase 3, S7 (d=3: does the exchange rate transfer?)
- **Date:** 2026-11-25 (one Kaggle commit run, CPU only; the GPU quota was used up).
- **Where:** Kaggle CPU, torch 2.11.0+cpu, stim 1.16.0, PyMatching 2.4.0. Runs started 11:01 (C0 35k), 12:36 (C4 35k) and 14:14 UTC (C0 100k).
- **Commit:** 0a7cf19. The runs record `git_dirty: True`; the only listed file is the untracked d=3 eval set the same cell had just exported (`?? data/eval_d3_p0.003_seed12347_200k.npz`). The code is the committed code.
- **Purpose:** test whether C4's data factor (about 1.6x at d=5, S6) holds at another code distance.
- **Setup:** d=3, p=0.003, recipe v2, seeds 0 1 2. Same split seeds as d=5 (split 12345, extra training shots 12346), so the training sets are nested (35k inside 100k). 25 nodes and 156 directed edges per graph (d=5: 121 and 1,004). C0 has 78,053 parameters, C4 78,821. `--device cpu`. The cell is in this session's chat: a `%%bash` loop with a time guard that starts a run only if its projected time fits in 11 h.
- **Not run:** C4 at 100k and both 300k runs. The time guard skipped them: the three runs above took 7.2 h, and C4 at 100k was projected past the 11 h budget.
- **Test sets:**
  - Primary set: 7,500 d=3 shots from the split, MWPM 49 errors, correlated matching 52. Every run has the same MWPM wrong-shot list.
  - Big test: a new stored set, data/eval_d3_p0.003_seed12347_200k.npz (200,000 shots, seed 12347, sha256 9432be419dab168d2e9e962f29c21671d9e777601630da26e3cf938c6766d568), exported at the start of this run by `export_eval_set.py --d 3 --p 0.003 --shots 200000 --expect-mwpm-errors 1327`. All four checks pass on Kaggle; locally (Windows) the bit and MWPM checks pass and the strict fingerprint fails, as for the d=5 set. MWPM 1,327 errors, correlated matching 1,370; 13,078 shots with a true flip.
  - An earlier interactive export on 2026-11-25 (sha256 40350e75...) had the same seed, shot count and MWPM count; the file differs only because the header stores its export time. That copy was not used for any run.
- **Files** (each with a `_weights/` folder of 3 files and a `_bigtest_probs.npz`):
  - C0 35k: results/run_20261125T123552Z_d3_p0.003.json
  - C4 35k: results/run_20261125T141354Z_d3_p0.003.json
  - C0 100k: results/run_20261125T181032Z_d3_p0.003.json

**Big test set (200,000 d=3 shots, MWPM 1,327 errors, correlated matching 1,370)**

| Run | Train graphs | Seed 0 | Seed 1 | Seed 2 | Mean | Range | Ratio to MWPM |
|---|---|---|---|---|---|---|---|
| C0 | 35k | 1,529 | 1,518 | 1,557 | 1,534.7 | 39 | 1.16 |
| C4 | 35k | 1,458 | 1,448 | 1,409 | 1,438.3 | 49 | 1.08 |
| C0 | 100k | 1,342 | 1,341 | 1,382 | 1,355.0 | 41 | 1.02 |

- No run failed to train (`d3_*.failed_runs` all empty).
- **Correlated matching is worse than MWPM at d=3** (1,370 vs 1,327), unlike d=5 (475 vs 664).

**Decision rule, C4 vs C0 at 35k: passes.** The worst C4 run (1,458) is below the best C0 run (1,518). Gap 96.3, ranges 39 and 49 (`rule.d3_resln_v2_35k_vs_d3_base_v2_35k`).

**Primary test set (7,500 shots, MWPM 49 errors):** C0 35k 60 / 59 / 57; C4 35k 51 / 53 / 55; C0 100k 46 / 42 / 49. At 100k, C0 is level with MWPM on this set.

**Training**

| Run | best_epoch (of 60) | Epoch-1 val loss | Best val loss (train loss at that epoch) | Epoch-1 gradient norm max | s / epoch (CPU) |
|---|---|---|---|---|---|
| C0, 35k | 52 / 50 / 57 | 0.258 / 0.171 / 0.187 | 0.0219 (0.0234) / 0.0217 (0.0221) / 0.0224 (0.0231) | 665 / 142 / 137 | 29.3 / 30.5 / 31.1 |
| C4, 35k | 54 / 51 / 56 | 0.210 / 0.207 / 0.191 | 0.0236 (0.0231) / 0.0231 (0.0213) / 0.0223 (0.0214) | 233 / 538 / 494 | 30.0 / 31.6 / 32.4 |
| C0, 100k | 44 / 50 / 55 | 0.112 / 0.098 / 0.121 | 0.0199 (0.0212) / 0.0197 (0.0207) / 0.0207 (0.0214) | 676 / 85 / 109 | 76.0 / 78.4 / 78.1 |

- **GNN inference on the big test:** 48.5 to 51.6 s per run (CPU).

**Data factor at d=3 (provisional)**
- C0's slope from its 35k and 100k means: -171.1 errors per e-fold of data (d=5: -567.9).
- C4's gap at 35k, 96.3 errors, is 0.56 e-folds, a factor of 1.76x (`d3.data_factor`).
- This **assumes** C4's curve is parallel to C0's between 35k and 100k. At d=5 that was measured; here it needs C4 at 100k.

## Interpretation (Phase 3, S7)
- **C4 helps at d=3 too:** it passes the rule at 35k, and the provisional data factor (1.76x) is close to d=5's 1.6x. Consistent with transfer, not yet a test of it.
- **d=3 saturates near MWPM.** C0 at 100k is within 2% of MWPM (1,355 vs 1,327, `d3.default_100k_over_mwpm`). The remaining gap is about 28 errors, so the d=3 curve must flatten soon after 100k, and a factor measured near that floor would mean little. Drop d=3 at 300k; the d=3 factor is measurable between 35k and 100k only.
- **Correlated matching does not help at d=3.** Its gain at d=5 (28% fewer errors than MWPM) comes from correlations that matter more at the larger distance; worth a sentence in the paper, not an investigation.
- **Device:** the d=3 runs are on CPU and the d=5 runs on GPU, so the d=3 run spread has no GPU nondeterminism in it. d=3 is a separate check, not pooled with d=5.
- **Next:**
  - C4 at d=3, 100k (one CPU run, about 4 h, no GPU quota): turns the 1.76x into a two-curve comparison.
  - Session C at d=5 when the GPU quota resets.

## Phase 3, S8 (d=3: C4 at 100k)
- **Date:** 2026-11-26. Kaggle CPU, torch 2.11.0+cpu, started 06:28 UTC.
- **Commit:** 6e93395 (clean). The d=3 eval set now comes from the repo (committed in S7), not from a fresh export.
- **Command:** as S7 C0 100k, plus `--residual --norm layer`: `python qec_run.py --d 3 --p 0.003 --shots 50000 --split-seed 12345 --train-shots 100000 --arms A --seeds 0 1 2 --residual --norm layer --epochs 60 --patience 60 --lr 1e-3 --lr-schedule cosine --lr-min 1e-5 --grad-clip 1.0 --eval-set data/eval_d3_p0.003_seed12347_200k.npz --device cpu --outdir /kaggle/working/results/d3_resln_v2_100k`
- **Checks:**
  - The cell verified the eval-set sha256 (9432be41...d568) before running.
  - The run's four eval-set checks all pass. MWPM reproduces 1,327 on the big test and 49 on the primary set.
  - The split is 35,000 base + 65,000 extra, the same as S7 C0 100k.
- **File:** results/run_20261126T102141Z_d3_p0.003.json, with `_weights/` (3 files) and `_bigtest_probs.npz`.

**Big test set (200,000 d=3 shots, MWPM 1,327 errors, correlated matching 1,370)**

| Run | Train graphs | Seed 0 | Seed 1 | Seed 2 | Mean | Range | Ratio to MWPM |
|---|---|---|---|---|---|---|---|
| C0 (S7) | 35k | 1,529 | 1,518 | 1,557 | 1,534.7 | 39 | 1.16 |
| C4 (S7) | 35k | 1,458 | 1,448 | 1,409 | 1,438.3 | 49 | 1.08 |
| C0 (S7) | 100k | 1,342 | 1,341 | 1,382 | 1,355.0 | 41 | 1.02 |
| C4 | 100k | 1,275 | 1,311 | 1,283 | 1,289.7 | 36 | 0.97 |

- No run failed to train.
- **Decision rule, C4 vs C0 at 100k: passes.** The worst C4 run (1,311) is below the best C0 run (1,341). Gap 65.3, ranges 41 and 36 (`rule.d3_resln_v2_100k_vs_d3_base_v2_100k`).

**Against the classical decoders** (paired per run, exact binomial; fixed = decoder wrong & GNN right)

| Run | vs MWPM: fixed / newly wrong, p | vs correlated matching: fixed / newly wrong, p |
|---|---|---|
| C4 100k, seed 0 | 332 / 280, p = 0.039 | 512 / 417, p = 0.0020 |
| C4 100k, seed 1 | 285 / 269, p = 0.52 | 526 / 467, p = 0.066 |
| C4 100k, seed 2 | 324 / 280, p = 0.080 | 517 / 430, p = 0.0052 |
| C0 100k (S7), seeds 0 / 1 / 2 | 392 / 407, 330 / 344, 312 / 367; p = 0.62, 0.62, 0.038 | (not tabulated) |

- **C4 at 100k has fewer errors than MWPM in every run:** mean 37.3 fewer (2.8%). Paired, only seed 0 is significant on its own (p = 0.039). By the cross-run rule against MWPM's single value, the gap (37.3) only just exceeds the C4 range (36).
- **C0 at 100k is level with MWPM:** p = 0.62 and 0.62; seed 2 is worse (p = 0.038).

**Primary test set (7,500 shots, MWPM 49):** C4 100k 40 / 48 / 40.

**Training:** best_epoch 43 / 26 / 53. Epoch-1 val loss 0.169 / 0.047 / 0.052. Best val loss (train loss at that epoch) 0.0193 (0.0207) / 0.0196 (0.0237) / 0.0193 (0.0197). 75.2 / 76.6 / 78.0 s per epoch (CPU). Big-test inference 49.7 to 51.7 s per run.

**Data factor at d=3** (`d3.data_factor`)
- C0's line through its 35k and 100k means: -171.1 errors per e-fold of data. C4's: -141.6.
- C4's gap is 96.3 at 35k and 65.3 at 100k. On C0's line, that is 1.76x the data at 35k and 1.46x at 100k.

## Interpretation (Phase 3, S8)
- **C4 helps at d=3 at both sizes** (rule passed at 35k and 100k), so the direction of the effect transfers from d=5.
- **The size of the effect does not stay constant at d=3.** The curves converge: C4's slope is flatter (-142 vs -171 per e-fold), and its data factor falls from 1.76x to 1.46x. At d=5 the curves were parallel over 35k to 300k (S6). A plausible reading, not tested: at d=3 both models are close to the best accuracy reachable, where every change is worth less. With two sizes per curve, straightness at d=3 is not tested.
- **At d=3 and 100k shots, the matching-graph GNN reaches MWPM's level:** C4 is below MWPM in all 3 runs, but significantly so in only 1 of 3 paired tests. State it as "level with, nominally below MWPM", not "beats MWPM". It beats correlated matching more clearly (2 of 3 runs significant), but correlated matching is weaker than MWPM at d=3.
- **For the paper (P1):** the exchange rate is constant across data sizes at d=5 (1.6x), and is 1.5x to 1.8x and shrinking with data at d=3. The d=5 result stays the headline; d=3 bounds it.
- **Next:** session C at d=5 (residual-only, LayerNorm-only) when the GPU quota resets.

## 2026-11-27: smoothing inside the trained d=3 models (analysis, no training)
- **Question:** does the mechanism seen at d=5 (the default loses each detector's fired signal with depth; C4 keeps it) also appear at d=3, where C4's effect is smaller (gap 96 vs 259 at 35k)?
- **Where:** local Windows CPU, torch 2.14.1+cpu. The JSON records commit 519b427 with uncommitted tracked changes. The run used `analysis/p4_trained_smoothing.py` with its new `--d` option, which was uncommitted at the time and was then committed unchanged in 0f482f0.
- **Command:** `python analysis/p4_trained_smoothing.py --d 3` (defaults: 4,000 shots, probe on the first 1,000). Wall time 43 s.
- **Models:** the saved weights of S7 C0 35k, C4 35k, C0 100k and S8 C4 100k, seeds 0 1 2, plus both architectures before training (built as `run_arm` builds them).
- **Shots:** the first 4,000 shots of the stored d=3 eval set (sha256 9432be41...d568). These have 0.87 fired detectors per shot on average, and 2,401 have none (d=5: 5.02 and 318). So the probe sees far fewer fired detectors than at d=5.
- **Checks:**
  - Every reloaded trained model gives exactly its run's wrong-shot list on these shots (22 to 27 wrong each).
  - Rerunning the d=5 analysis after the `--d` change gives per-layer metrics identical to the committed d=5 JSON.
- **Output:** analysis/phase3_results/p4_trained_smoothing_d3.json. Ledger keys `smooth_d3.*`.

**Layer 4, mean of 3 seeds (d=3)**

| Metric | C0, untrained | C0, trained 35k | C0, trained 100k | C4, untrained | C4, trained 35k | C4, trained 100k |
|---|---|---|---|---|---|---|
| Cosine, all node pairs | 0.995 | 0.880 | 0.848 | 0.981 | 0.769 | 0.585 |
| Cosine, fired vs unfired | 0.997 | 0.698 | 0.696 | 0.976 | 0.229 | 0.001 |
| Pairs with cosine > 0.99 | 0.892 | 0.522 | 0.350 | 0.307 | 0.000 | 0.008 |
| Effective rank (of 96) | 1.06 | 1.32 | 1.50 | 5.26 | 3.59 | 2.76 |
| Linear probe for the fired bit | 0.872 | 0.886 | 0.849 | 1.000 | 1.000 | 1.000 |

**Linear probe, layers 0 to 4:** C0 trained 35k 1.000, 1.000, 0.953, 0.933, 0.886; C0 trained 100k 1.000, 0.999, 0.958, 0.919, 0.849. C4 (untrained and both trained): 1.000 at every layer.

## Interpretation (smoothing inside the trained d=3 models)
- **The same mechanism at d=3:**
  - The trained C0 states stay near rank 1 (1.3 to 1.5), and the fired bit fades with depth (layer-4 probe 0.85 to 0.89).
  - Fired and unfired detectors converge in C0 (cosine 0.70 at layer 4), while C4 keeps them apart (0.23 and 0.00).
  - C4 keeps the probe at 1.00.
- **Milder than at d=5:** C0's layer-4 probe is 0.85 to 0.89 at d=3 against 0.665 at d=5. That matches the smaller backbone gap at d=3. A plausible reading, not tested: the d=3 graph has 25 nodes, so 4 layers reach most of it and less of the local signal is lost.
- **One difference:** trained C0 at d=3 keeps more classic smoothing than at d=5 (layer-4 cosine 0.85 to 0.88, with 35% to 52% of pairs above 0.99; d=5: 0.52 and 15%).
- **Caveats as at d=5:**
  - The C4 probe at 1.00 is partly by construction (the skip path).
  - A linear probe tests linear readability only.
  - The link to errors is correlational.
  - The d=3 probe also rests on fewer fired detectors (0.87 per shot).

## Phase 3, S9 (session C: which half of C4 matters; replacement seed at 100k)
- **Date:** 2026-11-28. One Kaggle GPU commit run; runs started 04:45 (residual only), 08:41 (LayerNorm only) and 12:44 UTC (seed 3).
- **Where:** Kaggle GPU, torch 2.11.0+cu130, stim 1.16.0, PyMatching 2.4.0.
- **Commit:** 10cc3bc (clean) for all three.
- **Purpose:**
  - C2c: is the C4 gain carried by the residual connections, by LayerNorm, or by both?
  - The prediction written before the runs was that residual-only would get most of the gain, since it keeps the local signal (smoothing analysis, 2026-11-24).
  - Also a replacement for C0 100k seed 0, which failed to train (S6).
- **Commands** (common part: `python qec_run.py --d 5 --p 0.003 --shots 50000 --split-seed 12345 --arms A --epochs 60 --patience 60 --lr 1e-3 --lr-schedule cosine --lr-min 1e-5 --grad-clip 1.0 --eval-set data/eval_d5_p0.003_seed12347_200k.npz --expect-mwpm-errors 36 --device cuda`):
  - Residual only: `--train-shots 300000 --seeds 0 1 2 --residual --outdir .../res_only_v2`
  - LayerNorm only: `--train-shots 300000 --seeds 0 1 2 --norm layer --outdir .../ln_only_v2`
  - C0 seed 3: `--train-shots 100000 --seeds 3 --outdir .../base_v2_100k_s3`
- **Setup:** recipe v2. The 300k runs use the same fixed 300,000 training shots as S3 C0 and C4. Seed 3 uses the same 100,000 as S6. Parameters: residual only 78,053 (as C0), LayerNorm only 78,821 (as C4).
- **Checks:** the cell verified the d=5 eval-set sha256 before running; all four eval-set checks pass in every run; `--expect-mwpm-errors 36` passed; no run failed to train.
- **Files** (each with `_weights/` and `_bigtest_probs.npz`):
  - Residual only: results/run_20261128T084107Z_d5_p0.003.json
  - LayerNorm only: results/run_20261128T124402Z_d5_p0.003.json
  - C0 100k seed 3: results/run_20261128T131251Z_d5_p0.003.json

**Big test set (200,000 shots, MWPM 664, correlated matching 475), fixed 300k training set**

| Run | Seed 0 | Seed 1 | Seed 2 | Mean | Range |
|---|---|---|---|---|---|
| C0 (S3) | 1,272 | 1,249 | 1,184 | 1,235.0 | 88 |
| Residual only | 1,096 | 1,154 | 1,244 | 1,164.7 | 148 |
| LayerNorm only | 1,286 | 1,090 | 1,263 | 1,213.0 | 196 |
| C4 = both (S3) | 968 | 972 | 986 | 975.3 | 18 |

- Every run is significantly worse than MWPM (residual only, fixed / newly wrong: 195 / 627, 196 / 686, 203 / 783; LayerNorm only: 181 / 803, 197 / 623, 193 / 792; p below 1e-50).

**Decision rule**
- **Residual only vs C0: not passed.** Gap 70.3, but the runs overlap (worst residual-only 1,244 vs best C0 1,184); ranges 148 and 88.
- **LayerNorm only vs C0: not passed.** Gap 22.0, ranges 196 and 88.
- **Residual only vs LayerNorm only: no decision** (gap 48.3, ranges 148 and 196).
- **C4 beats each half:** vs residual only, gap 189.3 (ranges 148 and 18); vs LayerNorm only, gap 237.7 (ranges 196 and 18). Every C4 run beats every run of either half.

**On the data scale** (`exchange.halves_300k`): each half's gap to C0 at 300k, converted with C0's fitted slope (-567.9 errors per e-fold, S6):

| Model | Gap to C0 | e-folds of data | Data factor |
|---|---|---|---|
| Residual only | 70.3 | 0.124 | 1.13x |
| LayerNorm only | 22.0 | 0.039 | 1.04x |
| Both (C4) | 259.7 | 0.457 | 1.58x |
| Sum of the two halves | | 0.163 | (1.18x) |

**Training**

| Run | Seed | best_epoch | Epoch-1 val loss | Best val loss (train) | Epoch-1 gradient norm max | Val spikes | s / epoch |
|---|---|---|---|---|---|---|---|
| Residual only | 0 / 1 / 2 | 52 / 45 / 35 | 0.111 / 0.081 / 0.117 | 0.0177 (0.0153) / 0.0191 (0.0150) / 0.0196 (0.0176) | 15,032 / 7,337 / 13,848 | 17 / none / none | 77.4 |
| LayerNorm only | 0 / 1 / 2 | 52 / 51 / 54 | 0.441 / 0.437 / 0.501 | 0.0189 (0.0153) / 0.0167 (0.0136) / 0.0182 (0.0164) | 1,068 / 997 / 710 | none | 79.4 to 79.9 |

- Residual only learns fastest at the start (epoch-1 val loss 0.08 to 0.12, against about 0.44 for C0 and LayerNorm only) and has the two largest epoch-1 gradient spikes (15,032 and 13,848) of the 39 d=5 training runs whose JSONs record them (next largest: 9,355, S2 and S3 C0).

**Replacement seed, C0 at 100k:** seed 3 makes 1,884 big-test errors (primary 71; best epoch 41; 26.6 s per epoch). With it, C0 at 100k has three trained runs: 1,913 / 1,867 / 1,884, mean 1,888.0, range 46 (seed 0 still listed as failed).
- C4 vs C0 at 100k with these three runs passes the rule: gap 301.3, ranges 46 and 128 (`rule.resln_v2_100k_vs_base_v2_100k_all_excl_failed`).
- The ledger merges both records as `base_v2_100k_all`.
- Refitting S6 with this mean: C0's slope is -567.9 per e-fold (unchanged to the first decimal); data factors 1.61x / 1.64x / 1.61x at 35k / 100k / 300k (unchanged to two decimals); 100k check +29.3 instead of +31.3.

## Interpretation (Phase 3, S9)
- **The prediction failed.** Residual only is the larger half, but it gives 1.13x of the 1.58x, and neither half alone passes the rule against C0.
- **The two parts are super-additive.** Together they are worth almost 3x the sum of their separate effects in e-folds (0.457 vs 0.163). The finding is the combination, not a dominant half.
- **Consequence for the mechanism (P3):** residual only keeps the residual skip path, yet gains little, so "keeping the local signal" cannot be the whole explanation. See the smoothing analysis of the halves below.
- **Seed 3 completes the 100k point;** the S6 conclusions do not change.

## Phase 3, S10 (d=7: three of four runs)
- **Date:** 2026-11-28. A second Kaggle GPU commit run, in parallel with S9; runs started 12:47 (C0 35k), 14:19 (C4 35k) and 15:58 UTC (C0 100k).
- **Commit:** 10cc3bc (clean). torch 2.11.0+cu130.
- **Purpose:** test whether C4's data factor transfers to d=7, a code far from MWPM's level. Prediction (paper plan, 2026-11-27): parallel curves and about 1.6x.
- **Setup:** d=7, p=0.003, recipe v2, seeds 0 1 2, same split seeds as d=3 and d=5 (training sets nested). The d=7 graph has 337 nodes and 3,116 directed edges. C0 78,053 parameters, C4 78,821.
- **Test sets:**
  - Primary: 7,500 d=7 shots, MWPM 8 errors, correlated matching 10.
  - Big test: the stored set data/eval_d7_p0.003_seed12347_200k.npz (sha256 11c7597c...4f26, committed in 10cc3bc). MWPM 295 errors, correlated matching 155. The cell verified the sha256; all four checks pass on Kaggle.
- **Not run:** C4 at 100k. The time guard projected it past the 11.5 h budget after the first three runs.
- **Files** (each with `_weights/` and `_bigtest_probs.npz`):
  - C0 35k: results/run_20261128T141915Z_d7_p0.003.json
  - C4 35k: results/run_20261128T155843Z_d7_p0.003.json
  - C0 100k: results/run_20261128T194650Z_d7_p0.003.json

**Big test set (200,000 d=7 shots, MWPM 295, correlated matching 155)**

| Run | Train graphs | Seed 0 | Seed 1 | Seed 2 | Mean | Range | Ratio to MWPM |
|---|---|---|---|---|---|---|---|
| C0 | 35k | 14,893 | 10,003 | 7,880 | 10,925.3 | 7,013 | 26.7 to 50.5 |
| C4 | 35k | 6,222 | 5,533 | 4,676 | 5,477.0 | 1,546 | 15.9 to 21.1 |
| C0 | 100k | 5,013 | 4,654 | 5,073 | 4,913.3 | 419 | 15.8 to 17.2 |

- No run failed to train. Every run is far worse than MWPM and correlated matching (p below the double-precision floor).
- **Correlated matching is strong at d=7:** 155 errors, 47% fewer than MWPM (d=5: 28% fewer; d=3: 3% more).
- **C0 at 35k is very unstable:** 7,880 to 14,893 errors across seeds; best val loss 0.0917 to 0.2008.

**Decision rule, C4 vs C0 at 35k: not passed, on the range term only.** Every C4 run beats every C0 run (worst C4 6,222 vs best C0 7,880), but C0's range (7,013) exceeds the mean gap (5,448.3).

**Primary test set (7,500 shots, MWPM 8):** C0 35k 552 / 341 / 268; C4 35k 218 / 179 / 164; C0 100k 162 / 159 / 168.

**Training**

| Run | best_epoch | Epoch-1 val loss | Best val loss (train) | Epoch-1 gradient norm max | s / epoch |
|---|---|---|---|---|---|
| C0, 35k | 59 / 55 / 59 | 0.567 / 0.567 / 0.573 | 0.2008 (0.2068) / 0.1507 (0.1676) / 0.0917 (0.1037) | 41,206 / 19,299 / 43,924 | 28.7 |
| C4, 35k | 60 / 60 / 59 | 2.631 / 2.128 / 2.230 | 0.0926 (0.0998) / 0.0733 (0.0805) / 0.0687 (0.0743) | 5,887 / 5,771 / 5,299 | 31.1 |
| C0, 100k | 51 / 60 / 59 | 0.567 / 0.573 / 0.581 | 0.0611 (0.0715) / 0.0576 (0.0585) / 0.0631 (0.0661) | 39,995 / 18,132 / 33,053 | 71.4 to 78.6 |

- Best epochs sit at the end of the schedule (55 to 60) in most runs: the d=7 models are still improving at 60 epochs.

**Provisional data factor at d=7** (`d7.data_factor`): C0's line through its 35k and 100k means has a slope of -5,726.7 errors per e-fold. C4's gap at 35k (5,448.3) is then 0.95 e-folds, a factor of 2.59x. This assumes the C4 curve is parallel to C0's; it needs C4 at 100k.

## Interpretation (Phase 3, S10)
- **C4 helps at d=7 by a large margin** (every C4 run beats every C0 run at 35k), but the rule as written does not pass because C0 is so unstable at 35k.
- **The provisional factor (2.6x) is larger than at d=5 (1.6x).** If it holds with C4 at 100k, the backbone matters more on bigger graphs, the alternative written into the prediction. Not concluded yet: two C0 points, one C4 point, and a very noisy C0 at 35k.
- **d=7 is far from MWPM's level** (C0 at 100k is 16.7x MWPM), as intended. Unlike d=3, no floor effect is expected here.
- **Next:** C4 at d=7, 100k (one GPU run, about 4.5 h; cell written 2026-11-30).

## 2026-11-30: smoothing inside the two halves (residual only, LayerNorm only; analysis, no training)
- **Question:** S9 showed that neither half of C4 helps much alone. What does each half do inside the network that the combination does both of?
- **Where:** local Windows CPU, torch 2.14.1+cpu. The JSON records commit 10cc3bc with uncommitted tracked changes (the new `--set` option of `analysis/p4_trained_smoothing.py`). Wall time 258 s.
- **Command:** `python analysis/p4_trained_smoothing.py --set halves` (4,000 d=5 big-test shots, probe on the first 1,000).
- **Models:** S9 residual-only and LayerNorm-only, seeds 0 1 2, trained on the fixed 300k set; and both architectures before training. The C0 and C4 models at 300k fixed have no saved weights (saving started with S4), so the comparison uses the 35k models and the final model from the 2026-11-24 analysis, which were trained on different data.
- **Check:** every reloaded trained model gives exactly its run's wrong-shot list on these shots.
- **Output:** analysis/phase3_results/p4_trained_smoothing_d5_halves.json. Ledger keys `smooth_halves.*`.

**Layer 4, mean of 3 seeds** (C0 and C4 rows from `smooth.*`)

| Model | Linear probe for the fired bit | Effective rank | Unfired detector norm | Boundary norm |
|---|---|---|---|---|
| C0, untrained | 0.758 | 1.04 | 55.0 | 372.7 |
| Residual only, untrained | 1.000 | 1.05 | 105.5 | 716.9 |
| LayerNorm only, untrained | 0.848 | 3.90 | 7.1 | 7.0 |
| C4, untrained | 1.000 | 5.11 | 19.8 | 19.8 |
| C0, trained 35k | 0.665 | 1.42 | 0.67 | 16.8 |
| Residual only, trained 300k | 1.000 | 2.89 | 2.19 | 29.1 |
| LayerNorm only, trained 300k | 0.628 | 1.39 | 0.46 | 0.3 |
| C4, trained 35k | 1.000 | 4.48 | 2.29 | 7.92 |

**Probe, layers 0 to 4:** LayerNorm only trained 1.000, 1.000, 0.957, 0.867, 0.628. Residual only, trained and untrained: 1.000 at every layer.

## Interpretation (smoothing inside the two halves)
- **Residual only keeps the fired signal** (probe 1.00 at every layer, as in C4), yet gains only 1.13x. So keeping the local signal is not sufficient.
- **LayerNorm only loses it** with depth, much as C0 does (probe 0.63 at layer 4), and gains only 1.04x.
- **At initialisation each half fails differently.** Residual only blows up even more than C0 (boundary norm 717 vs 373, rank 1.05), and two of its runs have the largest epoch-1 gradient spikes of any d=5 run (S9). LayerNorm only keeps the scale under control (norms about 7) but has no skip path.
- **Reading, correlational:** the residual path keeps each detector's own signal, and LayerNorm keeps the residual stream from blowing up at the start. C4 has both properties, and only C4 helps much. This replaces the earlier one-factor wording ("C4 keeps the local signal").
- **Caveats:** the halves were trained on 300k fixed graphs, and the C0 and C4 models compared here on 35k; the boundary-to-detector norm ratio after training does not track performance (final model 9.5x, C4 at 35k 3.5x); a direct test would be an intervention, for example residual only with learning-rate warmup.

## Phase 3, S11 (d=7 complete; d=7 seeds 3 4 5 at 35k; default GNN + fresh data at d=5)
- **Date:** runs 2026-11-30 on Kaggle GPU (T4), torch 2.11.0+cu130; files copied in 2026-12-01.
- **Commits:** C4 d=7 100k at 10cc3bc (clean); the other three at 07891f5 (clean).
- **Purpose:**
  - d=7: the missing fourth cell (C4 at 100k, cut from S10 by the time guard), and seeds 3 4 5 at 35k, where C0 was too unstable for the range term.
  - d=5: the default-backbone cell of backbone x data (PLAN open question: does fresh data give the same 1.22x on the default?). Prediction written before the run: if fresh data is worth the same e-folds on the default as on C4, the mean is about 1,124 errors (`exchange.fresh_on_default.predicted_mean_if_same_factor`, 1,123.6).
- **Commands:**
  - C4 d=7 100k: `python qec_run.py --d 7 --p 0.003 --shots 50000 --split-seed 12345 --train-shots 100000 --arms A --seeds 0 1 2 --residual --norm layer --epochs 60 --patience 60 --lr 1e-3 --lr-schedule cosine --lr-min 1e-5 --grad-clip 1.0 --eval-set data/eval_d7_p0.003_seed12347_200k.npz --device cuda --outdir /kaggle/working/results/d7_resln_v2_100k`
  - d=7 35k, seeds 3 4 5: as S10 with `--train-shots 35000 --seeds 3 4 5`, outdirs `d7_base_v2_35k_s345` and (with `--residual --norm layer`) `d7_resln_v2_35k_s345`
  - Default + fresh, d=5: `python qec_run.py --d 5 --p 0.003 --shots 50000 --split-seed 12345 --eval-set data/eval_d5_p0.003_seed12347_200k.npz --expect-mwpm-errors 36 --train-shots 300000 --fresh-train --seeds 0 1 2 --arms A --epochs 60 --patience 60 --lr 1e-3 --lr-schedule cosine --lr-min 1e-5 --grad-clip 1.0 --device cuda --outdir /kaggle/working/results/base_fresh_v2` (the C4_fresh_v2 command without `--residual --norm layer`)
- **Files** (each with `_weights/` and `_bigtest_probs.npz`):
  - C4 d=7 100k: results/run_20261130T092753Z_d7_p0.003.json
  - C0 d=7 35k, seeds 3 4 5: results/run_20261130T085908Z_d7_p0.003.json
  - C4 d=7 35k, seeds 3 4 5: results/run_20261130T104031Z_d7_p0.003.json
  - Default + fresh, d=5: results/run_20261130T141117Z_d5_p0.003.json
- **Ledger:** the 35k seeds are pooled with S10's seeds 0 1 2 as one record per configuration (`d7_base_v2_35k_all`, `d7_resln_v2_35k_all`, same pattern as `base_v2_100k_all`). `d7.data_factor` now uses the pooled records; its `records` field names them.

**d=7 big test (200,000 shots, MWPM 295, correlated matching 155)**

| Run | Train graphs | Errors per seed | Mean (runs that trained) | Range | Ratio to MWPM |
|---|---|---|---|---|---|
| C0 | 35k | 14,893 / 10,003 / 7,880 / 6,580 / 8,262 / 50,522 (seed 5 failed) | 9,523.6 | 8,313 | 22.3 to 50.5 (trained) |
| C4 | 35k | 6,222 / 5,533 / 4,676 / 5,279 / 5,643 / 5,444 | 5,466.2 | 1,546 | 15.9 to 21.1 |
| C0 | 100k | 5,013 / 4,654 / 5,073 | 4,913.3 | 419 | 15.8 to 17.2 |
| C4 | 100k | 3,310 / 3,223 / 2,541 | 3,024.7 | 769 | 8.6 to 11.2 |

- **C0 seed 5 at 35k failed to train:** its 50,522 big-test errors are exactly the true flips, it has val recall 0 at every epoch, and best_epoch is 10. Epoch-1 gradient norm max 37,114 (seeds 3 and 4: 11,407 and 26,542). It is left out of the mean and the rule, as at d=5.
- Every run is far worse than MWPM and correlated matching (C4 100k: 107 to 114 MWPM errors fixed, 2,353 to 3,129 newly wrong).
- **Primary test set (7,500 shots, MWPM 8):** C4 100k 119 / 114 / 99; C0 35k seeds 3 4 5: 241 / 293 / 1,958; C4 35k seeds 3 4 5: 187 / 210 / 191.
- **Training:** C4 100k best epochs 55 / 47 / 58, 75 to 84 s per epoch.

**Decision rule, d=7**
- **100k: passes.** The worst C4 run (3,310) is below the best C0 run (4,654). Gap 1,888.7, ranges 419 and 769 (`rule.d7_resln_v2_100k_vs_d7_base_v2_100k`).
- **35k, all seeds: not passed, on the range term only, as in S10.** Every C4 run beats every trained C0 run (worst C4 6,222 vs best C0 6,580), but C0's range (8,313) exceeds the gap (4,057.4) (`rule.d7_resln_v2_35k_all_vs_d7_base_v2_35k_all`).

**Data factor, d=7** (`d7.data_factor`)
- C0 line through its 35k and 100k means: -4,391.5 errors per e-fold. C4 line: -2,325.6. **The curves are not parallel** (slopes differ by 1.9x).
- C4's gap is 4,057.4 at 35k (0.92 e-folds, **2.52x**) and 1,888.7 at 100k (0.43 e-folds, **1.54x**).
- S10's provisional 2.59x used C0 at 35k with seeds 0 1 2 only.

**d=5: default GNN + fresh data (big test, MWPM 664, correlated matching 475)**

| Run | Errors per seed | Mean | Range | LER |
|---|---|---|---|---|
| Default, fixed 300k (S3) | 1,272 / 1,249 / 1,184 | 1,235.0 | 88 | 0.62% |
| Default, fresh 300k per epoch | 1,344 / 1,098 / 1,051 | 1,164.3 | 293 | 0.58% |
| C4, fixed 300k (S3) | 968 / 972 / 986 | 975.3 | 18 | 0.49% |
| C4, fresh 300k per epoch (final) | 921 / 823 / 848 | 864.0 | 98 | 0.43% |

- **Fresh vs fixed, default backbone: not passed.** Seed 0 (1,344) is worse than every fixed run; gap 70.7, ranges 88 and 293 (`rule.base_fresh_v2_vs_base_v2`). On the default's slope the gap is 0.12 e-folds, 1.13x (`exchange.fresh_on_default`), not significant.
- **Prediction:** 1,123.6; observed 1,164.3 (+40.7), inside the fresh runs' range (293). Consistent with the prediction, but the run spread is too large to confirm or reject it.
- **Backbone under fresh data: passes.** The worst C4 fresh run (921) is below the best default fresh run (1,051); gap 300.3, ranges 293 and 98 (`rule.final_vs_base_fresh_v2`). With fixed data the gap was 259.7.
- No run failed. Epoch-1 gradient norm max 9,238 / 4,103 / 2,104; best val loss 0.0188 / 0.0162 / 0.0152 (seed 0 is the worst run on the big test too). Default d=5 recipe-v2 runs: 1 of 13 failed (`stability.d5_recipe_v2`).

## Interpretation (Phase 3, S11)
- **The backbone wins at d=7 at both sizes** (every C4 run beats every C0 run; the rule passes at 100k).
- **The d=7 factor is not constant: 2.5x at 35k, 1.5x at 100k.** The S10 reading "larger at d=7 (2.6x), so the backbone matters more on bigger codes" does not hold at 100k, where the factor is close to d=5's 1.6x. The 35k value is inflated by C0's instability there (one failure; the rest span 6,580 to 14,893).
- **Unlike d=3, this is not a floor effect:** both backbones are 8.6x to 17.2x above MWPM at 100k. A possible reason, not tested: C0 at 35k varies widely across seeds (best val loss 0.082 to 0.201 among the runs that trained; C4 0.069 to 0.098).
- **Caveat:** two sizes per backbone, so each slope is a two-point line, and C0 at 35k is noisy. A third size (300k) would show whether the curves become parallel.
- **Stability across distances:** the default failed 1 of 13 runs at d=5 and 1 of 9 at d=7; residual + LayerNorm 0 of 21 and 0 of 9.
- **Fresh data on the default has no measurable effect;** on C4 it passes narrowly (1.22x). The data cannot say whether fresh data helps the default less, or the same amount hidden by the default's larger spread. The backbone effect holds under fresh data.

## Phase 3, S12 (ZX-gated links at 35k: C4, C4 + ZX links, C4 + shuffled links)
- **Date:** 2026-12-11
- **Where:** Kaggle, GPU (T4), torch 2.11.0+cu130, torch_geometric 2.8.1, stim 1.16.0, PyMatching 2.4.0. One session; runs started 09:36 (C4), 10:15 (ZXG) and 11:14 (shuffled) UTC.
- **Commit:** 5fb2797 (clean) for all three.
- **The arm (ZXG):**
  - C4 plus the fault links that `decompose_errors` cuts: cross-sublattice detector pairs that one fault of the non-decomposed DEM flips together (d=5: 352 links next to the 502 DEM edges).
  - Links carry the same edge features as DEM edges (weights on the DEM scale) plus an `is_link` column. A per-node, per-layer sigmoid gate, initialised at 0.5, scales the sum of link messages (`GatedLinkGINE`; 97 parameters per layer).
  - Flip loss only, no auxiliary target. The structure is static (from the DEM), so it is known at test time.
- **Control (shuffled):** the same number of links with the same feature values, each moved to a non-partner detector in the other sublattice at the same time gap and the nearest free spatial distance (RNG seed 0). At d=5 every link keeps its time gap; shuffled links are longer in space (mean 0.45 vs 0.27, normalised coordinates).
- **Purpose:** do the links help, and is any gain from the fault structure rather than from extra edges? Correlated matching gets its gain over MWPM (475 vs 664) from exactly these correlations. 35k first, because it is cheap; the real test is 300k fresh data (sessions B and C).
- **Commands** (common part: the S5 command with `--arms A --residual --norm layer`, i.e. `python qec_run.py --d 5 --p 0.003 --shots 50000 --split-seed 12345 --train-shots 35000 --seeds 0 1 2 --epochs 60 --patience 60 --lr 1e-3 --lr-schedule cosine --lr-min 1e-5 --grad-clip 1.0 --eval-set data/eval_d5_p0.003_seed12347_200k.npz --expect-mwpm-errors 36 --device cuda --arms A --residual --norm layer`):
  - C4: `--outdir /kaggle/working/results/c4_35k`
  - ZXG: `--zx-links zx --link-gate --outdir /kaggle/working/results/zxg_35k`
  - Shuffled: `--zx-links shuffled --link-gate --outdir /kaggle/working/results/zxg_shuffled_35k`
- **Setup:** recipe v2, as S5. Parameters: C4 78,821; ZXG and shuffled 79,593 (one more edge input column and the gates).
- **Test sets:** the primary set (`--expect-mwpm-errors 36` passed; correlated matching 21). All three runs loaded the stored eval set with all four checks passing, sha256 4b9504da...2772; MWPM 664, correlated matching 475.
- **Compared against:** S5 C4 at 35k (results/run_20261124T063211Z_d5_p0.003.json), same command at ba42925. C4 is rerun here so all three share the session and commit.
- **Files** (each with a `_weights/` folder of 3 files and a `_bigtest_probs.npz`):
  - C4: results/run_20261211T101534Z_d5_p0.003.json
  - ZXG: results/run_20261211T111416Z_d5_p0.003.json
  - Shuffled: results/run_20261211T121254Z_d5_p0.003.json

**Big test set (200,000 shots, MWPM 664 errors, correlated matching 475)**

| Run | Seed 0 | Seed 1 | Seed 2 | Mean | Range | Ratio to MWPM |
|---|---|---|---|---|---|---|
| C4 | 2,195 | 2,204 | 2,164 | 2,187.7 | 40 | 3.29 |
| C4 + ZX links (ZXG) | 2,376 | 2,003 | 2,340 | 2,239.7 | 373 | 3.37 |
| C4 + shuffled links | 2,329 | 2,154 | 2,213 | 2,232.0 | 175 | 3.36 |
| C4 (S5) | 2,191 | 2,245 | 2,150 | 2,195.3 | 95 | 3.31 |

- The C4 rerun is level with S5 (mean 2,187.7 vs 2,195.3).
- Paired against MWPM, every run is significantly worse (fixed / newly wrong: C4 166 / 1,697, 174 / 1,714, 182 / 1,682; ZXG 195 / 1,907, 180 / 1,519, 205 / 1,881; shuffled 183 / 1,848, 176 / 1,666, 179 / 1,728; every p below 1e-260).
- Zero-fired shots: 15,307; 0 true and 0 predicted flips for every run.

**Decision rule**
- **ZXG vs C4: no decision.** ZXG's mean is 52.0 errors higher. ZXG seed 1 (2,003) is the best of the nine runs, but seeds 0 and 2 are worse than every C4 run. The gap is below both ranges (40 and 373).
- **Shuffled vs C4: no decision.** Gap 44.3, below the shuffled range (175).
- **ZXG vs shuffled: no decision.** Gap 7.7; the runs interleave.
- **Same-seed paired McNemar** (reported, not decisive; fixed = first wrong & second right). It goes both ways across seeds:

| Second vs first | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| ZXG vs C4 | 392 / 573, p = 6.2e-9 | 509 / 308, p = 2.0e-12 | 473 / 649, p = 1.7e-7 |
| Shuffled vs C4 | 406 / 540, p = 1.5e-5 | 398 / 348, p = 0.073 | 332 / 381, p = 0.072 |
| ZXG vs shuffled | 488 / 535, p = 0.15 | 402 / 251, p = 3.7e-9 | 448 / 575, p = 8.0e-5 |

**Link gates (test split, mean per layer, layers 1 to 4)**

| Run | Seed | All linked nodes | Linked nodes that fired |
|---|---|---|---|
| ZXG | 0 | 0.053 / 0.120 / 0.283 / 0.523 | 0.001 / 0.003 / 0.814 / 0.052 |
| ZXG | 1 | 0.260 / 0.279 / 0.544 / 0.312 | 0.011 / 0.011 / 0.052 / 0.223 |
| ZXG | 2 | 0.156 / 0.053 / 0.471 / 0.111 | 0.005 / 0.001 / 0.228 / 0.900 |
| Shuffled | 0 | 0.050 / 0.064 / 0.335 / 0.502 | 0.001 / 0.033 / 0.233 / 0.093 |
| Shuffled | 1 | 0.079 / 0.115 / 0.199 / 0.473 | 0.001 / 0.085 / 0.073 / 0.510 |
| Shuffled | 2 | 0.126 / 0.025 / 0.375 / 0.342 | 0.001 / 0.004 / 0.158 / 0.634 |

- In layers 1 and 2 the gate at fired linked nodes is nearly closed (0.001 to 0.085) in all six runs, true and shuffled links alike.
- In layers 3 and 4 it varies by seed (0.05 to 0.90), again with no pattern that separates true from shuffled links.

**Primary test set (7,500 shots, MWPM 36 errors, correlated matching 21)**

| Run | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| C4 | 77 | 76 | 83 |
| ZXG | 82 | 77 | 82 |
| Shuffled | 80 | 82 | 78 |

- All worse than MWPM (p between 1.3e-8 and 2.8e-7).

**Training**

| Run | Seed | best_epoch (of 60) | Epoch-1 val loss | Best val loss (train loss at that epoch) | Val spikes (>1.3x best so far) | s / epoch |
|---|---|---|---|---|---|---|
| C4 | 0 / 1 / 2 | 50 / 59 / 52 | 0.781 / 0.618 / 0.590 | 0.0327 (0.0318) / 0.0312 (0.0256) / 0.0335 (0.0299) | 11 / 9 / 15, 16, 32 | 11.9 / 12.0 / 12.0 |
| ZXG | 0 / 1 / 2 | 56 / 53 / 54 | 0.580 / 0.581 / 0.422 | 0.0334 (0.0305) / 0.0306 (0.0266) / 0.0352 (0.0350) | 3, 7 / 3, 4, 10 / 4 | 18.2 / 18.1 / 18.1 |
| Shuffled | 0 / 1 / 2 | 49 / 47 / 53 | 0.874 / 0.556 / 0.858 | 0.0337 (0.0307) / 0.0312 (0.0286) / 0.0327 (0.0326) | 4 / 5 / 3, 6, 9 | 18.1 / 18.1 / 18.2 |

- All runs ran the full 60 epochs; none failed.
- The links cost 1.52x per epoch on the T4 (CPU: 1.49x). GNN inference on the big test: 30.8 to 31.5 s (C4), 47.7 to 48.1 s (ZXG and shuffled).

## Interpretation (Phase 3, S12)
- **No effect of the fault links at 35k (data).** ZXG is not distinguishable from C4 or from the shuffled control. The ZXG vs shuffled gap (7.7) is the comparison that isolates the fault structure, and it is nothing.
- **The gates do not separate true from shuffled links (data).** Both kinds are shut at fired nodes in the first two layers and used erratically in the last two. Nothing in the gates suggests the model reads the fault structure.
- **The links add spread (data):** ranges of 373 (ZXG) and 175 (shuffled) against 40 for C4. With this spread, three seeds cannot resolve an effect of about 50 errors in either direction.
- **Hypotheses, not tested:**
  - 35k may be too little data for the model to learn which links matter; at 35k the training set limits every arm (C4 2,188 here, 864 with fresh data at 300k in S4). Sessions B and C (ZXG and shuffled, 300k fresh, against S4 C4 + fresh 864.0) test this.
  - Closing the gate at fired nodes in layers 1 and 2 may be the model suppressing a message that is noisy early, before node states carry enough context.
- **Next:** sessions B and C. If ZXG vs shuffled is still no decision at 300k fresh, drop the arm.

## Phase 3, S13 (ZX-gated links with fresh data: ZXG and the shuffled control, 300k shots per epoch)
- **Date:** 2026-12-11
- **Where:** Kaggle, GPU (T4), torch 2.11.0+cu130, torch_geometric 2.8.1, stim 1.16.0, PyMatching 2.4.0. Two notebooks run as committed versions at the same time: shuffled started 13:01 UTC, ZXG 13:30 UTC.
- **Commit:** 5fb2797 (clean) for both.
- **Purpose:** the real test of the ZX-gated links (S12 describes the arm and the control). At 35k (S12) the training set limits every arm; here each epoch sees 300,000 new shots, as S4's C4 + fresh. Stop rule written in S12: if ZXG vs shuffled is still no decision, drop the arm.
- **Commands:** the S4 C4_fresh_v2 command with the link flags:
  - ZXG: `python qec_run.py --d 5 --p 0.003 --shots 50000 --split-seed 12345 --train-shots 300000 --fresh-train --arms A --seeds 0 1 2 --residual --norm layer --zx-links zx --link-gate --epochs 60 --patience 60 --lr 1e-3 --lr-schedule cosine --lr-min 1e-5 --grad-clip 1.0 --eval-set data/eval_d5_p0.003_seed12347_200k.npz --expect-mwpm-errors 36 --device cuda --outdir /kaggle/working/results/zxg_fresh`
  - Shuffled: the same with `--zx-links shuffled --outdir /kaggle/working/results/zxg_shuffled_fresh`
- **Setup:**
  - Recipe v2. Fresh data as S4: epoch e samples 300,000 shots with seed 13,345,000 + e (13,345,001 to 13,345,060), recorded in `provenance.fresh_train`; the same seeds as S4's C4 + fresh.
  - Parameters: 79,593 for both (C4 78,821).
  - The configs differ from S4's C4 + fresh only in `zx_links`, `link_gate` and `outdir`.
- **Test sets:** the primary set (`--expect-mwpm-errors 36` passed; correlated matching 21). Both runs loaded the stored eval set with all four checks passing, sha256 4b9504da...2772; MWPM 664, correlated matching 475.
- **Compared against:** S4 C4 + fresh (results/run_20261123T232850Z_d5_p0.003.json): commit ed15ffa, 2026-11-23, the same library versions, fresh-data seeds and eval set, but a different session and commit. ZXG vs shuffled has no such caveat.
- **Files** (each with a `_weights/` folder of 3 files and a `_bigtest_probs.npz`):
  - ZXG: results/run_20261211T191514Z_d5_p0.003.json
  - Shuffled: results/run_20261211T184817Z_d5_p0.003.json

**Big test set (200,000 shots, MWPM 664 errors, correlated matching 475)**

| Run | Seed 0 | Seed 1 | Seed 2 | Mean | Range | Ratio to MWPM | Ratio to corr. matching |
|---|---|---|---|---|---|---|---|
| C4 + fresh (S4) | 921 | 823 | 848 | 864.0 | 98 | 1.30 | 1.82 |
| C4 + ZX links + fresh (ZXG) | 817 | 772 | 769 | 786.0 | 48 | 1.18 | 1.65 |
| C4 + shuffled links + fresh | 866 | 854 | 918 | 879.3 | 64 | 1.32 | 1.85 |

- ZXG's mean of 786.0 is the lowest GNN result so far (previous lowest: C4 + fresh, 864.0).
- Paired against MWPM, every run is still significantly worse (fixed / newly wrong: ZXG 241 / 394, 240 / 348, 254 / 359, p = 1.4e-9, 9.7e-6, 2.6e-5; shuffled 166 / 368, 164 / 354, 159 / 413; C4 + fresh 168 / 425, 176 / 335, 159 / 343). ZXG fixes 240 to 254 MWPM errors per seed; C4 and shuffled fix 159 to 176.
- Zero-fired shots: 15,307; 0 true and 0 predicted flips for every run.

**Decision rule**
- **ZXG beats shuffled: passes.** The worst ZXG run (817) is below the best shuffled run (854). The mean gap of 93.3 exceeds both ranges (48 and 64).
- **ZXG vs C4 + fresh: not passed, on the range term only.** Every ZXG run is below every C4 run (817 < 823), but the gap of 78.0 is below C4's range (98, set by its seed 0 at 921).
- **Shuffled vs C4 + fresh: no decision.** Gap 15.3; the runs interleave.
- **Same-seed paired McNemar** (reported, not decisive; fixed = first wrong & second right):

| Second vs first | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| ZXG vs shuffled | 264 / 215, p = 0.028 | 241 / 159, p = 4.8e-5 | 348 / 199, p = 1.9e-10 |
| ZXG vs C4 + fresh | 320 / 216, p = 8.1e-6 | 232 / 181, p = 0.014 | 268 / 189, p = 2.6e-4 |
| Shuffled vs C4 + fresh | 222 / 167, p = 0.0061 | 149 / 180, p = 0.098 | 152 / 222, p = 3.5e-4 |

**Where the errors fall, by the classical decoders' failures** (analysis chosen after the results; it tests the mechanism stated before the runs, that correlated matching's gain comes from these links)
- Of the 200,000 shots: MWPM wrong 664, correlated matching wrong 475. K = MWPM wrong and correlated matching right: 350 shots. Both wrong: 314. Correlated matching wrong and MWPM right: 161.

| Run | Seed | Total | On K (of 350) | Both wrong (of 314) | Corr. wrong, MWPM right (of 161) | Elsewhere |
|---|---|---|---|---|---|---|
| C4 + fresh | 0 / 1 / 2 | 921 / 823 / 848 | 233 / 228 / 240 | 263 / 260 / 265 | 17 / 17 / 19 | 408 / 318 / 324 |
| ZXG | 0 / 1 / 2 | 817 / 772 / 769 | 170 / 166 / 157 | 253 / 258 / 253 | 34 / 29 / 29 | 360 / 319 / 330 |
| Shuffled | 0 / 1 / 2 | 866 / 854 / 918 | 240 / 231 / 239 | 258 / 269 / 266 | 22 / 15 / 23 | 346 / 339 / 390 |

- Mean errors on K: C4 233.7 (67% of K), shuffled 236.7 (68%), ZXG 164.3 (47%). Every ZXG seed (157 to 170) is below every C4 and shuffled seed (228 to 240).
- ZXG minus shuffled, by region: K -72.3, both wrong -9.7, correlated-matching failures +10.7, elsewhere -22.0 (total -93.3). ZXG minus C4: K -69.3, both wrong -8.0, correlated-matching failures +13.0, elsewhere -13.7 (total -78.0).

**Link gates (test split, mean per layer, layers 1 to 4)**

| Run | Seed | All linked nodes | Linked nodes that fired |
|---|---|---|---|
| ZXG | 0 | 0.111 / 0.602 / 0.234 / 0.358 | 0.004 / 0.004 / 0.083 / 0.805 |
| ZXG | 1 | 0.005 / 0.427 / 0.558 / 0.399 | 0.000 / 0.131 / 0.796 / 0.298 |
| ZXG | 2 | 0.003 / 0.605 / 0.093 / 0.128 | 0.000 / 0.026 / 0.044 / 0.684 |
| Shuffled | 0 | 0.003 / 0.114 / 0.377 / 0.409 | 0.000 / 0.005 / 0.080 / 0.207 |
| Shuffled | 1 | 0.000 / 0.013 / 0.278 / 0.289 | 0.000 / 0.000 / 0.209 / 0.124 |
| Shuffled | 2 | 0.102 / 0.006 / 0.086 / 0.689 | 0.000 / 0.036 / 0.158 / 0.070 |

- Layer 2, all linked nodes: ZXG 0.43 to 0.61, shuffled 0.006 to 0.11.
- Layer 4, fired linked nodes: ZXG 0.30 to 0.81, shuffled 0.07 to 0.21.
- Layer 1 at fired nodes is closed in both (0.004 or less), as at 35k.

**Primary test set (7,500 shots, MWPM 36 errors, correlated matching 21)**

| Run | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| C4 + fresh (S4) | 40 | 30 | 35 |
| ZXG | 30 | 29 | 31 |
| Shuffled | 36 | 37 | 36 |

- ZXG has fewer errors than MWPM on every seed, but not significantly (fixed / newly wrong 14 / 8, 15 / 8, 15 / 10; p = 0.29, 0.21, 0.42). Shuffled: p = 1 for every seed.

**Training**

| Run | Seed | best_epoch (of 60) | Epoch-1 val loss | Best val loss (train loss at that epoch) | Val spikes (>1.3x best so far) | s / epoch |
|---|---|---|---|---|---|---|
| C4 + fresh (S4) | 0 / 1 / 2 | 60 / 58 / 60 | 0.174 / 0.152 / 0.154 | 0.0150 (0.0142) / 0.0136 (0.0139) / 0.0130 (0.0135) | none / 7 / none | 74.8 / 74.7 / 74.7 |
| ZXG | 0 / 1 / 2 | 54 / 53 / 58 | 0.143 / 0.158 / 0.341 | 0.0131 (0.0134) / 0.0148 (0.0136) / 0.0129 (0.0133) | none / none / none | 113.9 / 114.1 / 113.0 |
| Shuffled | 0 / 1 / 2 | 53 / 58 / 53 | 0.161 / 0.156 / 0.270 | 0.0131 (0.0149) / 0.0143 (0.0145) / 0.0140 (0.0155) | 18 / none / 7 | 114.5 / 114.3 / 114.3 |

- All runs ran the full 60 epochs; none failed. Epoch-1 gradient norm max: ZXG 1,721 / 2,012 / 2,583; shuffled 1,682 / 1,985 / 2,576 (C4 + fresh 2,252 / 2,381 / 2,217).
- The links cost 1.52x per epoch, as at 35k; each run took about 5.7 h. GNN inference on the big test: 45.7 to 46.5 s (ZXG), 47.4 to 48.4 s (shuffled), 29.7 to 30.8 s (C4 + fresh).
- Best val loss does not order the runs as the big test does (ZXG seed 1 has the highest best val loss of the ZXG runs and the second-lowest big-test count).

## Interpretation (Phase 3, S13)
- **The fault structure helps; extra edges do not (data).** ZXG beats the shuffled control by the rule, and shuffled is level with C4. The S12 stop rule does not apply: the arm stays.
- **The gain is where the hypothesis put it (data, analysis chosen after the results).** Most of ZXG's lead (72 of 93 errors over shuffled) is on the 350 shots that correlated matching fixes over MWPM, 0.18% of the test set. ZXG also makes more of correlated matching's own mistakes (30.7 vs 17.7 to 20.0 of 161), so it moves toward correlated matching's behaviour, not just towards fewer errors.
- **The gates separate true from shuffled links at 300k fresh (data)**, unlike at 35k: true links stay open in layer 2 and at fired nodes in layer 4, shuffled ones are mostly closed. Layer 1 is closed at fired nodes for both.
- **Data is what turned the effect on (hypothesis, not a measured curve).** At 35k (S12): no effect and no gate separation. At 300k fresh: both. Two training regimes only.
- **ZXG vs C4 is unresolved on the range term,** and it compares across sessions and commits. The gap still covers 39% of C4 + fresh's distance to MWPM (78.0 of 200.0 errors). On K, ZXG gets 53% right against 33% for C4; correlated matching gets all of K right by definition.
- **Still behind both classical decoders** on the big test (1.18x MWPM, 1.65x correlated matching).
- **Next:**
  - C4 + fresh rerun at 5fb2797, ideally with seeds 3 4 5 as well: a same-commit reference, and enough runs to settle the range term against C4 (about 3.7 h per 3 seeds).
  - d=7 (1,224 links, correlated matching 155 vs MWPM 295): whether the gain grows with the share of correlated faults.
  - Hypothesis, not tested: whether the gate is needed (`--zx-links zx` without `--link-gate`).

## Phase 3, S14 (pre-registered: ZXG vs C4 with fresh data, same commit, 6 runs each)
- **Written:** 2026-12-12, before any S14 run started. Nothing below is changed after the runs.
- **Question:** does C4 + ZX-gated links (ZXG) beat C4 at 300k fresh shots per epoch when both come from the same commit?
- **Why:** in S13, ZXG vs C4 was not passed on the range term (gap 78.0, C4 range 98), and C4 came from a different commit (ed15ffa) and session.
- **Runs** (all commit 5fb2797 clean, Kaggle GPU (T4), the S13 command, `--eval-set data/eval_d5_p0.003_seed12347_200k.npz --expect-mwpm-errors 36`):
  - **C4 + fresh, seeds 0 to 5 (new).** Notebook 1, two invocations: seeds 0 1 2 (`--outdir .../c4_fresh_s012`), then seeds 3 4 5 (`.../c4_fresh_s345`).
  - **ZXG, seeds 3 4 5 (new).** Notebook 2, `--zx-links zx --link-gate` (`.../zxg_fresh_s345`).
  - **ZXG, seeds 0 1 2 (reused):** S13, results/run_20261211T191514Z_d5_p0.003.json. The commit and command are the same; only the session differs.
  - The S4 C4 file (ed15ffa) is NOT pooled into S14.
- **Expected cost:** C4 about 7.6 h (74.8 s per epoch), ZXG about 5.7 h (114 s per epoch); the two notebooks run at the same time.

**Primary rule (unchanged from earlier sessions)**
- ZXG beats C4 when every trained ZXG run has fewer big-test errors than every trained C4 run AND the mean gap exceeds the range of both configs. The same rule, with the names swapped, decides whether C4 beats ZXG.
- With 6 runs per config, the rule is stricter than with 3: for normally spread counts, the expected range grows from about 1.69 to about 2.53 standard deviations. It is kept as it is, because it is conservative.
- Even if the effect is real, "no decision" is a likely outcome: in S13 the C4 range alone (98) was larger than the gap (78).

**Failed runs**
- A run with more than 10x MWPM's big-test errors (more than 6,640) counts as failed. It is reported separately, and the rule is applied to the runs that trained, with the failure count stated (as proposed in S6).
- If a config has fewer than 5 trained runs, replacement seed 6 (then 7) is run for that config before anything is decided.

**Secondary (reported, not decisive)**
- One-sided exact Mann-Whitney on the run counts. With 6 vs 6 runs, complete separation gives p = 1/924 = 0.0011.
- Same-seed exact McNemar for seeds 0 to 5 (fixed / newly wrong shots).
- Errors on K, the shots that correlated matching fixes over MWPM (the S13 analysis).

**Outcomes, decided in advance**
1. **ZXG passes vs C4:** claim "links from the fault structure improve the GNN at d=5 (same commit, 6 runs each)". Next: the gate ablation (`--zx-links zx` without `--link-gate`), then d=7.
2. **C4 passes vs ZXG:** the claim that ZXG beats C4 is dropped. ZXG vs shuffled (S13) still stands as a result about structure vs extra edges.
3. **No decision:** reported as "not resolved at 6 runs". No more seeds are added to this comparison after looking at the results. Next: d=7, where correlated faults are a larger share (correlated matching 155 vs MWPM 295) and the effect, if real, should be larger.

**Procedure**
- No analysis until all 9 new runs are in.
- Checks before the rule is applied:
  - provenance shows 5fb2797 clean;
  - all four eval-set checks pass, and `--expect-mwpm-errors 36` passes;
  - every run reaches 60 epochs;
  - parameter counts are C4 78,821 and ZXG 79,593;
  - library versions are recorded. If torch, PyG, stim or PyMatching differ from S13, this is stated as a caveat on the pooled ZXG seeds 0 to 2.
- Analysis command:
  `.venv/Scripts/python analysis/zxg_compare_multi.py C4=<c4_s012 json>+<c4_s345 json> ZXG=results/run_20261211T191514Z_d5_p0.003.json+<zxg_s345 json> SHUF=results/run_20261211T184817Z_d5_p0.003.json`
  SHUF (S13, seeds 0 to 2) is included for reference only; S14 decides nothing about it.

## Phase 3, S14 results (ZXG vs C4 with fresh data, same commit, 6 runs each)
- **Date:** runs 2026-12-12 to 2026-12-13; analysed 2026-12-13, after all runs were in, with the rule written above before any run started.
- **Where:** Kaggle, GPU (T4), torch 2.11.0+cu130, torch_geometric 2.8.1, stim 1.16.0, PyMatching 2.4.0 (the same versions and platform as S13). Two notebooks run as committed versions at the same time:
  - C4: seeds 0 1 2 started 20:29 UTC, seeds 3 4 5 started 00:15 UTC, last JSON written 04:01 UTC (7.5 h).
  - ZXG: seeds 3 4 5 started 20:29 UTC, JSON written 02:06 UTC (5.6 h).
- **Commit:** 5fb2797 (clean) for all runs.
- **Commands:** as written in the S14 rule above. The configs differ from S13's ZXG only in `zx_links`, `link_gate`, `seeds` and `outdir`, and from S4's C4 + fresh only in `outdir` (and `zx_links` none, `link_gate` false, keys S4 did not have). The fresh-data seeds are the same in every run (13,345,001 to 13,345,060).
- **Checks (all passed, as listed in the rule):** 5fb2797 clean in provenance; all four eval-set checks pass, sha256 4b9504da...2772, MWPM 664; `--expect-mwpm-errors 36` passed; every run ran 60 epochs; parameters C4 78,821, ZXG 79,593; no failed run. The library versions equal S13's, so the pooled ZXG seeds 0 to 2 carry no version caveat.
- **Files** (each with a `_weights/` folder of 3 files and a `_bigtest_probs.npz`):
  - C4 seeds 0 1 2: results/run_20261213T001505Z_d5_p0.003.json
  - C4 seeds 3 4 5: results/run_20261213T040114Z_d5_p0.003.json
  - ZXG seeds 3 4 5: results/run_20261213T020632Z_d5_p0.003.json
  - ZXG seeds 0 1 2 (S13): results/run_20261211T191514Z_d5_p0.003.json
- **Analysis:** `.venv/Scripts/python analysis/zxg_compare_multi.py C4=results/run_20261213T001505Z_d5_p0.003.json+results/run_20261213T040114Z_d5_p0.003.json ZXG=results/run_20261211T191514Z_d5_p0.003.json+results/run_20261213T020632Z_d5_p0.003.json SHUF=results/run_20261211T184817Z_d5_p0.003.json`

**Big test set (200,000 shots, MWPM 664 errors, correlated matching 475)**

| Run | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Seed 5 | Mean | Range | Ratio to MWPM | Ratio to corr. matching |
|---|---|---|---|---|---|---|---|---|---|---|
| C4 + fresh (5fb2797) | 878 | 867 | 846 | 864 | 888 | 917 | 876.7 | 71 | 1.32 | 1.85 |
| ZXG | 817 | 772 | 769 | 816 | 836 | 823 | 805.5 | 67 | 1.21 | 1.70 |
| Shuffled (S13, reference only) | 866 | 854 | 918 | | | | 879.3 | 64 | 1.32 | 1.85 |

- Paired against MWPM, every run is still significantly worse (fixed / newly wrong: C4 155 / 369 to 171 / 371, p from 4.7e-16 to 7.5e-26; ZXG 220 / 372 to 254 / 359, p from 2.6e-5 to 4.1e-11). ZXG fixes 220 to 254 MWPM errors per seed; C4 fixes 155 to 171.
- Zero-fired shots: 15,307; 0 true and 0 predicted flips for every run.

**Primary rule: ZXG beats C4, passes.**
- The worst ZXG run (836) is below the best C4 run (846).
- The mean gap of 71.2 exceeds both ranges (C4 71, ZXG 67).
- Pre-registered outcome 1. Both terms pass narrowly: the runs are 10 errors apart, and the gap clears C4's range by 0.2.

**Secondary (reported, not decisive)**
- One-sided exact Mann-Whitney, 6 vs 6 runs: p = 0.0011 (complete separation, the smallest p possible).
- Same-seed exact McNemar, ZXG vs C4 (fixed = C4 wrong & ZXG right / newly wrong): ZXG is better on every seed.

| Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Seed 5 |
|---|---|---|---|---|---|
| 272 / 211, p = 0.0063 | 269 / 174, p = 7.4e-6 | 278 / 201, p = 5.0e-4 | 212 / 164, p = 0.015 | 292 / 240, p = 0.027 | 346 / 252, p = 1.4e-4 |

- C4 vs shuffled (6 vs 3 runs, reference only): gap 2.7, no decision. With a same-commit C4, extra edges in the wrong places still do nothing.

**Where the errors fall** (the S13 regions: K = MWPM wrong and correlated matching right, 350 shots; both wrong, 314; correlated matching wrong and MWPM right, 161)

| Run | Seeds 0 to 5 on K (of 350) | Mean on K | Both wrong (mean, of 314) | Corr. wrong, MWPM right (mean, of 161) | Elsewhere (mean) |
|---|---|---|---|---|---|
| C4 | 244 / 228 / 234 / 227 / 239 / 227 | 233.2 (67% of K) | 266.7 | 16.7 | 360.2 |
| ZXG | 170 / 166 / 157 / 180 / 156 / 169 | 166.3 (48% of K) | 255.7 | 31.7 | 351.8 |

- ZXG minus C4, by region: K -66.8, both wrong -11.0, correlated-matching failures +15.0, elsewhere -8.3 (total -71.2). 94% of the gap is on K.
- Every ZXG seed on K (156 to 180) is below every C4 seed (227 to 244).

**Primary test set (7,500 shots, MWPM 36 errors, correlated matching 21)**

| Run | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Seed 5 |
|---|---|---|---|---|---|---|
| C4 | 36 | 34 | 35 | 33 | 39 | 42 |
| ZXG | 30 | 29 | 31 | 31 | 33 | 27 |

**Training**

| Run | Seed | best_epoch (of 60) | Epoch-1 val loss | Best val loss (train loss at that epoch) | s / epoch |
|---|---|---|---|---|---|
| C4 | 0 / 1 / 2 | 60 / 53 / 60 | 0.159 / 0.143 / 0.170 | 0.0140 (0.0141) / 0.0143 (0.0149) / 0.0138 (0.0135) | 74.4 / 74.3 / 74.3 |
| C4 | 3 / 4 / 5 | 53 / 53 / 53 | 0.143 / 0.221 / 0.328 | 0.0141 (0.0145) / 0.0143 (0.0151) / 0.0149 (0.0160) | 74.4 / 74.4 / 74.4 |
| ZXG | 3 / 4 / 5 | 58 / 45 / 57 | 0.263 / 0.158 / 0.167 | 0.0140 (0.0135) / 0.0129 (0.0142) / 0.0139 (0.0129) | 111.0 / 111.0 / 110.8 |

- ZXG seeds 0 to 2: see S13. No run had a val spike (more than 1.3x the best so far). Epoch-1 gradient norm max: C4 2,135 to 2,383; ZXG seeds 3 to 5 2,140 to 2,374.
- GNN inference on the big test: C4 29.9 to 30.8 s, ZXG seeds 3 to 5 45.3 to 47.8 s.

**Link gates, ZXG seeds 3 to 5 (test split, mean per layer, layers 1 to 4)**

| Seed | All linked nodes | Linked nodes that fired |
|---|---|---|
| 3 | 0.006 / 0.605 / 0.035 / 0.704 | 0.000 / 0.001 / 0.024 / 0.364 |
| 4 | 0.028 / 0.622 / 0.089 / 0.634 | 0.000 / 0.189 / 0.712 / 0.070 |
| 5 | 0.000 / 0.587 / 0.081 / 0.815 | 0.000 / 0.082 / 0.548 / 0.167 |

- Layer 2, all linked nodes: 0.59 to 0.62 (S13 seeds: 0.43 to 0.61). Layer 1 is closed at fired nodes in all six seeds.
- At fired linked nodes, the open layer varies by seed (layer 3 for seeds 1, 4 and 5, layer 4 for seeds 0, 2 and 3). The largest of layers 3 and 4 is 0.36 to 0.81 across the six seeds (shuffled, S13: 0.21 or less).

## Interpretation (Phase 3, S14)
- **The ZX links beat C4 (data, pre-registered).** Same commit, versions and fresh data, 6 runs each. The primary rule passes narrowly; every secondary measure agrees (Mann-Whitney p = 0.0011, McNemar in ZXG's favour on all six seeds).
- **The gain is where the mechanism puts it (data).** 66.8 of the 71.2-error gap is on K, the shots where correlated matching beats MWPM. Outside K the two are within 4.3 errors. ZXG also makes more of correlated matching's own mistakes (31.7 vs 16.7 of 161), as in S13: it moves toward correlated matching's behaviour.
- **The S13 cross-commit comparison was not misleading.** The same-commit C4 (876.7, range 846 to 917) is in line with S4's C4 + fresh (864.0, range 823 to 921).
- **Where the links come from.** The runs read the links from Stim's non-decomposed DEM (graph_variants.zx_link_pairs). pauli_webs.py (written 2026-12-12) derives the same links from Pauli webs with SpiderTrace's pushing rules; tests/test_pauli_webs.py checks they are identical at d=3 and d=5. So the result holds for links derived with SpiderTrace.
- **Still behind both classical decoders** (1.21x MWPM, 1.70x correlated matching).
- **Next (as decided in the rule):**
  - Gate ablation: `--zx-links zx` without `--link-gate`. To compare against ZXG under the same rule it needs 6 seeds (about 11.4 h; two notebooks). Write its rule first.
  - d=7 (1,224 links; correlated matching 155 vs MWPM 295): whether the gain grows with the share of correlated faults. Time one epoch first.
  - Hypothesis, not tested: a factor-graph input with one node per error mechanism (the full DEM, hyperedges included; 1,101 of 1,677 mechanisms at d=5 flip 3 or 4 detectors).

## Phase 3, S15 (pre-registered: training length, and does the final model reach MWPM at d=5?)
- **Written:** 2026-12-13, before any S15 run started. Nothing below is changed after the runs.
- **Question:** does training the final model (ZXG: C4 + gated ZX links, 300k fresh shots per epoch) for longer reduce its big-test errors, and does it reach MWPM's 664 at d=5?
- **Why:**
  - In the six 60-epoch ZXG runs (S13 + S14), the last-epoch training loss (0.0126 to 0.0131) is about the validation loss (0.0129 to 0.0148), and best epochs are 45 to 58 of 60. The model is not overfitting the fresh data; it looks limited by training length or size.
  - At d=3, C4 at 100k fixed graphs is already nominally below MWPM (S8: 1,289.7 vs 1,327, significant in 1 of 3 runs). At d=5 the final model is 1.21x MWPM.
  - The fixed-set trend line (S6, -568 errors per e-fold of data) cannot be extended past 300k: from 300k to 1M it would predict about 290 errors, below correlated matching. The curve beyond 60 epochs has to be measured.
- **Runs** (all commit 5fb2797 clean, Kaggle GPU (T4), the S14 ZXG command with only `--epochs E --patience E` changed, `--eval-set data/eval_d5_p0.003_seed12347_200k.npz --expect-mwpm-errors 36`):
  - **E = 20, seeds 0 1 2 (new).** Notebook 1, first invocation (`--outdir .../s15_e20`).
  - **E = 180, seed 0 (new).** Notebook 1, second invocation (`.../s15_e180_s0`).
  - **E = 180, seed 1 (new).** Notebook 2 (`.../s15_e180_s1`).
  - **E = 180, seed 2 (new).** Notebook 3 (`.../s15_e180_s2`).
  - **E = 60, seeds 0 to 5 (reused):** S13 results/run_20261211T191514Z_d5_p0.003.json and S14 results/run_20261213T020632Z_d5_p0.003.json. Same commit and command.
  - Each length is a complete cosine schedule (1e-3 to 1e-5 over E epochs), not a checkpoint of a longer run. The fresh-data seed schedule is base + e, so every length sees the same shots in its first epochs: 6M, 18M and 54M distinct training shots in total.
- **Expected cost:** about 112 s per epoch: E = 20 about 40 min per seed, E = 180 about 5.7 h per seed; about 19.5 GPU hours in total. Notebook 1 about 8 h, notebooks 2 and 3 about 5.8 h each.

**Rule 1: longer vs shorter (primary rule, unchanged)**
- E = 180 beats E = 60 when every trained 180 run has fewer big-test errors than every trained 60 run AND the mean gap exceeds the range of both. The same rule with the names swapped decides whether 60 beats 180.
- E = 60 vs E = 20 is decided the same way and reported; it is the expected direction and is not the question.

**Rule 2: reaching MWPM (applied to each length)**
- A length PASSES MWPM when every trained run has fewer than 664 big-test errors, the gap (664 minus the mean) exceeds that length's range, AND in every run the stored exact McNemar test against MWPM favours the GNN (more shots GNN-right/MWPM-wrong than the reverse) with two-sided p < 0.05.
- MWPM is AHEAD when every run has more than 664 errors and the gap exceeds the range. Anything else is LEVEL (not decided).
- This is stricter than the d=3 statement in S8, where only 1 of 3 runs was significant.

**Rule 3: the shape (descriptive, decides nothing)**
- Slope between consecutive lengths, in errors per e-fold of epochs: (mean_b - mean_a) / ln(E_b / E_a).
- FLATTENING when the 60 to 180 slope is less than half the size of the 20 to 60 slope.
- If the 60 to 180 slope is negative and the 180 mean is still above 664, the projected length to reach MWPM is 180 x exp((mean_180 - 664) / |slope|). Reported as a projection, not a result.

**Failed runs**
- As in S14: a run with more than 6,640 big-test errors (10x MWPM) counts as failed, is reported separately, and the rules use the trained runs. If a length has fewer than 3 trained runs, replacement seed 3 is run for that length before anything is decided.

**Secondary (reported, not decisive)**
- One-sided exact Mann-Whitney on the run counts (3 vs 6 runs: complete separation gives p = 1/84 = 0.012).
- Same-seed McNemar 180 vs 60 on seeds 0 1 2.
- Errors on K (the 350 shots correlated matching fixes) and on the 123 blind-spot shots, computed as in S14.
- Best epochs, last-epoch training and validation loss, seconds per epoch.

**Expectation (written before the runs; not a rule)**
- E = 180 beats E = 60: training loss is about validation loss at 60 epochs and best epochs sit near the end.
- E = 180 does not reach MWPM: that needs about 142 fewer errors than at 60 epochs.

**Outcomes, decided in advance**
1. **180 beats 60 and passes MWPM:** claim "the final GNN reaches MWPM at d=5 with 3x the training length (54M distinct shots)". Next: the same length at d=7.
2. **180 beats 60, MWPM still ahead or level:** report the gap and the rule 3 projection. Next: if not flattening, E = 540 (3 runs, about 17 h each, `--resume` across two sessions); if flattening, model size at E = 180 (depth 8, which the code supports; width needs a new `--hidden` option).
3. **No decision, 180 vs 60:** training length is not what limits the model at this size. Next: model size at E = 60 (depth 8; width).
4. **60 beats 180:** reported as found. Not expected with fresh data; the first suspect is the stretched learning-rate schedule.
- In every outcome, no seeds are added to S15 after looking at the results.

**Procedure**
- No analysis until all 6 new runs are in.
- Checks before the rules are applied:
  - provenance shows 5fb2797 clean;
  - all four eval-set checks pass, and `--expect-mwpm-errors 36` passes;
  - every run reaches its E (20 or 180) epochs;
  - parameters are 79,593 (ZXG);
  - the recorded fresh-data seed schedule has E entries, and its first 60 equal S14's;
  - library versions equal S14's; if not, that is stated as a caveat on the reused 60-epoch runs.
- Analysis commands (same arguments for both):
  - Rule 1 and the secondary run tests: `.venv/Scripts/python analysis/zxg_compare_multi.py E20=<e20 json> E60=results/run_20261211T191514Z_d5_p0.003.json+results/run_20261213T020632Z_d5_p0.003.json E180=<e180_s0 json>+<e180_s1 json>+<e180_s2 json>`
  - Rules 2 and 3: `.venv/Scripts/python analysis/s15_mwpm_and_shape.py` with the same three arguments.

## Phase 3, S15 results (training length 20 / 60 / 180 epochs; does the final model reach MWPM at d=5?)
- **Date:** runs 2026-12-13 to 2026-12-14; analysed 2026-12-14, after all 6 new runs were in, with the rules written above before any run started.
- **Where:** Kaggle, GPU (T4), torch 2.11.0+cu130, torch_geometric 2.8.1, stim 1.16.0, PyMatching 2.4.0 (the same versions as S13 and S14, so the reused 60-epoch runs carry no version caveat). Three notebooks, run as committed versions; at most two at the same time.
- **Commit:** 5fb2797 (clean) for all runs.
- **Commands:** as written in the S15 rule above (the S14 ZXG command with `--epochs E --patience E`).
- **Checks (all passed, as listed in the rule):**
  - 5fb2797 clean in provenance;
  - all four eval-set checks pass, sha256 4b9504da...2772, MWPM 664; `--expect-mwpm-errors 36` passed;
  - every run reached its E (20 or 180 epochs);
  - parameters 79,593 in every run;
  - the fresh-data seed schedule has E entries (13,345,001 onward), and its first min(E, 60) entries equal S14's;
  - no failed run.
- **Files** (each with a `_weights/` folder and a `_bigtest_probs.npz`):
  - E = 20, seeds 0 1 2: results/run_20261213T192903Z_d5_p0.003.json
  - E = 180, seed 0: results/run_20261214T011003Z_d5_p0.003.json
  - E = 180, seed 1: results/run_20261213T232033Z_d5_p0.003.json
  - E = 180, seed 2: results/run_20261214T132612Z_d5_p0.003.json
  - E = 60 (reused): S13 results/run_20261211T191514Z_d5_p0.003.json, S14 results/run_20261213T020632Z_d5_p0.003.json
- **Analysis:** the two commands in the rule above, with E20, E60 and E180 set to these files.

**Big test set (200,000 shots, MWPM 664 errors, correlated matching 475)**

| Length | Seeds | Errors per seed | Mean | Range | Ratio to MWPM | Ratio to corr. matching |
|---|---|---|---|---|---|---|
| E = 20 | 0 1 2 | 1,106 / 1,192 / 1,254 | 1,184.0 | 148 | 1.78 | 2.49 |
| E = 60 (S13 + S14) | 0 to 5 | 817 / 772 / 769 / 816 / 836 / 823 | 805.5 | 67 | 1.21 | 1.70 |
| E = 180 | 0 1 2 | 634 / 622 / 672 | 642.7 | 50 | 0.97 | 1.35 |

**Rule 1: longer vs shorter (primary)**
- **E = 180 beats E = 60, passes.** The worst 180 run (672) is below the best 60 run (769), 97 errors apart. The mean gap of 162.8 exceeds both ranges (60: 67, 180: 50).
- E = 60 beats E = 20, passes (gap 378.5; ranges 148 and 67). E = 180 beats E = 20, passes (gap 541.3).

**Rule 2: reaching MWPM**
- **E = 180: LEVEL (not decided).** Two runs are below 664 and one above (672); the mean is 21.3 below MWPM, less than the range (50); McNemar against MWPM (fixed = MWPM wrong & GNN right / newly wrong) does not favour the GNN significantly in any run: seed 0 275 / 245, p = 0.20; seed 1 290 / 248, p = 0.077; seed 2 289 / 297, p = 0.77.
- E = 20 and E = 60: MWPM AHEAD.
- Against correlated matching, every 180 run is still significantly worse (seed 0 193 / 352, p = 9.4e-12; seed 1 191 / 338, p = 1.7e-10; seed 2 192 / 389, p = 2.2e-16).

**Rule 3: the shape (descriptive)**
- 20 to 60 epochs: -378.5 errors, -344.5 per e-fold of epochs.
- 60 to 180 epochs: -162.8 errors, -148.2 per e-fold of epochs.
- **FLATTENING:** 148.2 is less than half of 344.5 (172.3). The projection to MWPM does not apply (the 180 mean is already below 664).

**Pre-registered outcome: 2** (180 beats 60; MWPM level). The rule's next step for "flattening": model size at E = 180 (depth 8, which the code supports; width needs a new `--hidden` option).

**Secondary (reported, not decisive)**
- One-sided exact Mann-Whitney: 180 vs 60 (3 vs 6 runs) p = 0.0119, complete separation; 60 vs 20 p = 0.0119; 180 vs 20 (3 vs 3) p = 0.05.
- Same-seed exact McNemar, 180 vs 60 (fixed = 60 wrong & 180 right / newly wrong): 180 is better on every seed.

| Seed 0 | Seed 1 | Seed 2 |
|---|---|---|
| 307 / 124, p = 5.4e-19 | 274 / 124, p = 4.1e-14 | 255 / 158, p = 2.1e-6 |

**Where the errors fall** (the S13 regions: K = MWPM wrong and correlated matching right, 350 shots; both wrong, 314; correlated matching wrong and MWPM right, 161; elsewhere = both classical decoders right. Blind spot = the 123 shots that all six 60-epoch runs get wrong and both classical decoders get right, a subset of "elsewhere")

| Length | K, per seed (of 350) | K mean | Both wrong (mean, of 314) | Corr. wrong, MWPM right (mean, of 161) | Elsewhere (mean) | Blind spot (per seed, of 123) |
|---|---|---|---|---|---|---|
| E = 20 | 186 / 198 / 201 | 195.0 | 260.0 | 32.7 | 696.3 | 114 / 113 / 110 |
| E = 60 | 170 / 166 / 157 / 180 / 156 / 169 | 166.3 | 255.7 | 31.7 | 351.8 | 123 in every run (by construction) |
| E = 180 | 143 / 129 / 126 | 132.7 | 246.7 | 36.3 | 227.0 | 90 / 91 / 93 |

- 180 minus 60, by region: K -33.6, both wrong -9.0, correlated-matching failures +4.6, elsewhere -124.8 (total -162.8). 77% of the gain is on shots both classical decoders get right; 21% is on K.
- Blind spot: the 60-epoch numbers are selected to be 123, so the 180-epoch drop (to 90 to 93) is partly selection. The 20-epoch runs, which were not used to choose the set, get 110 to 114 of them wrong.

**Primary test set (7,500 shots, MWPM 36 errors, correlated matching 21)**

| Length | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| E = 20 | 45 | 50 | 51 |
| E = 180 | 25 | 24 | 27 |

**Training**

| Length | Seed | best_epoch (of E) | Epoch-1 val loss | Best val loss | Last-epoch train / val loss | s / epoch |
|---|---|---|---|---|---|---|
| E = 20 | 0 / 1 / 2 | 20 / 18 / 19 | 0.141 / 0.154 / 0.165 | 0.0172 / 0.0186 / 0.0180 | 0.0193 / 0.0172; 0.0197 / 0.0188; 0.0197 / 0.0181 | 113.1 / 113.4 / 113.3 |
| E = 180 | 0 / 1 / 2 | 167 / 165 / 167 | 0.162 / 0.151 / 0.140 | 0.0106 / 0.0102 / 0.0112 | 0.0108 / 0.0107; 0.0103 / 0.0102; 0.0115 / 0.0114 | 112.8 / 113.6 / 112.7 |

- At 180 epochs the last-epoch training loss equals the validation loss to within 0.0002, and the best epoch is 165 to 167 of 180: no overfitting, with 54M distinct training shots.
- GPU time: about 1.9 h for E = 20 (3 seeds) and 5.6 to 5.7 h per E = 180 seed; about 19 h in total, as expected.

## Interpretation (Phase 3, S15)
- **Training length was the main limit at 60 epochs (data, pre-registered).** Three times the epochs (and distinct shots) cut 162.8 errors, every 180 run below every 60 run, McNemar in favour on every seed. This is a larger step than the ZX links (71.2).
- **The final model is level with MWPM at d=5 (data, pre-registered), not better.** Mean 642.7 vs 664; two of three runs are nominally below MWPM, but no run is significantly better and one is above. The expectation written before the runs ("does not reach MWPM") was too pessimistic: the 142 errors needed were exceeded by the mean, but not by the rule.
- **The gain is mostly not where the links act.** 124.8 of the 162.8 fewer errors are on shots both classical decoders get right (the GNN's own mistakes), and 33.6 on K. Longer training mostly removes GNN-specific errors; the links mostly removed errors on correlated faults (S14). Correlated matching remains clearly ahead (1.35x).
- **Diminishing returns (rule 3, descriptive).** The slope per e-fold of epochs fell from 344.5 to 148.2. Another 3x (540 epochs, about 17 h per seed) would, at a slope that keeps halving, give roughly 70 fewer errors; not measured.
- **Next (as decided in the rule, outcome 2, flattening):** model size at E = 180: depth 8 first (no code change), then width (needs a `--hidden` option). Write the rule first. Claims stay "level with MWPM"; "beats MWPM" needs a new pre-registered test.

## Phase 3, OS1 pre-stated (2026-12-14): is the blind spot over-squashing at the boundary node? (exploratory, CPU only)

Context: the proposal feedback asked whether 4 layers cover the whole graph. They do: the d=5 graph's diameter is 4 (gml_final ledger `graph.d5`), so the old "4 layers see 4 hops" explanation of the blind spot (103 shots all 3 final runs get wrong, both MWPM and correlated matching right) is ruled out. The new hypothesis is over-squashing: the one boundary node touches 72 of 120 detectors, and many 4-hop paths exist only through it. Two checks, written before running `analysis/p5_oversquashing.py`. No training; the 3 saved final-model runs (S15, 180 epochs) on CPU. Exploratory: the blind-spot set was chosen from these runs' own errors.

Terms: "hub-dependent pair" = two detectors more than 4 hops apart once the boundary node is removed (or unreachable), on the model's own graph (decoding graph plus ZX links). Controls = shots every final run, MWPM and correlated matching get right, with the same number of fired detectors as a blind-spot shot (5 per blind-spot shot, fixed seed).

- **Check 1 (structure of the shots).** Over-squashing predicts that blind-spot shots have more fired-detector pairs that are hub-dependent, and a larger share of fired detectors next to the boundary node, than controls. Test: one-sided Mann-Whitney, blind spot > controls, p < 0.05, on the number of hub-dependent fired pairs.
- **Check 2 (the trained models).** Sensitivity S(i, j) = norm of d h_i / d fired_j, where h_i is node i's state after layer 4 (the standard over-squashing measure, Topping et al. 2022). Over-squashing predicts:
  - (a) at the same hop distance (3 or 4), hub-dependent pairs have lower mean log S than pairs with a local path, in every run;
  - (b) on hub-dependent fired pairs, mean log S is lower on blind-spot shots than on controls, in every run.
- **Reading:** supported if check 1 and both parts of check 2 hold; contradicted if check 1 fails and (b) fails; anything else is mixed. The slides follow the outcome: if contradicted or mixed, the blind-spot cause is stated as unexplained or partly explained.

## Phase 3, OS1 results (2026-12-14): the blind spot is not over-squashing at the boundary node

`analysis/p5_oversquashing.py` -> `analysis/phase3_results/p5_oversquashing.json`; CPU, 335 s. Sets: 103 blind-spot shots, 511 controls (5 per blind shot with the same fired count; 12.2 vs 12.1 fired on average), 219 ambiguous. Reloaded models reproduce the stored runs' wrong/right on the first 20 shots; the replica's logits match the model's; finite-difference sensitivities match autograd to 7 digits.

| | Blind spot | Controls | One-sided p (blind > controls) |
|---|---|---|---|
| Hub-dependent fired pairs per shot | 4.39 | 5.71 | 0.991 |
| Share of fired pairs hub-dependent | 0.056 | 0.077 | 0.995 |
| Share of fired detectors next to the boundary | 0.540 | 0.588 | 0.999 |

- **Check 1 fails, in the opposite direction:** blind-spot shots depend on the boundary node less than controls, and their fired detectors sit more in the interior.
- **Check 2(a) holds in every run:** at the same hop distance, sensitivity over hub-dependent pairs is lower than over local pairs (log10 gap at 2 / 3 / 4 hops: seed 0 -0.28 / -1.03 / -2.18; seed 1 -0.67 / -1.25 / -2.11; seed 2 -0.42 / -0.67 / -3.82). At 3 hops that is 10.6x, 17.9x and 4.7x lower. The trained models do over-squash through the boundary node.
- **Check 2(b) fails in every run:** mean log10 S over hub-dependent fired pairs, blind vs controls: -2.52 vs -2.57 (p 0.38), -2.45 vs -2.72 (p 0.96), -2.75 vs -3.64 (p 0.98). Blind-spot shots are not hit harder.
- **Reading (as pre-stated): contradicted.** The boundary node is a bottleneck in general, but it does not explain the blind spot. Range was already ruled out (diameter 4). The blind spot's cause is open: busy syndromes in the interior of the graph. Candidates not yet tested: capacity (depth 8 or width at 180 epochs, the S15 next step) and data (busy shots are 11% of the training stream).
- Caveat: mean log sensitivities include exact zeros clipped at 1e-12 (inactive ReLU paths), which pull some means down (seed 2 at 4 hops); the direction is the same at every distance and run.

## Phase 3, D7 (exploratory, 2026-12-21): the final model at d=7, one seed, 60 epochs; 180-epoch run stopped at epoch 110

No rule was written before these runs, so nothing here is a decision. Commit 5fb2797 (clean), Kaggle GPU, the S15 final-model command at `--d 7` (fresh 300k shots per epoch, residual + LayerNorm, gated ZX links: 1,224 links at d=7, cosine schedule). Big test: the stored d=7 set (200,000 shots, MWPM 295, correlated matching 155).

- **60 epochs, seed 0** (`results/run_20261219T185129Z_d7_p0.003.json`): **1,135 errors**, 3.85x MWPM (McNemar 109 fixed vs 949 newly wrong, p 7e-168). At d=5 the same model at 60 epochs was 1.21x MWPM (805.5 vs 664). Earlier d=7 GNNs without links on a fixed 100k set made 2,541 to 3,310 (S11); that comparison changes data and links at once, so it says nothing about the links alone.
- **Where the errors are** (classical outcomes recomputed on the stored set):

| Region | Shots | GNN wrong |
|---|---|---|
| Correlated matching right, MWPM wrong | 193 | 106 |
| Both classical wrong | 102 | 80 |
| Correlated matching wrong only | 53 | 16 |
| Both classical right | 199,652 | **933** |

  The GNN's own errors (both classical right) have 23.1 fired detectors on average against 15.5 for all shots; all of them have 10 or more. The busy-syndrome blind spot of d=5 (OS1) is the main failure at d=7. Note that at d=7 the graph's diameter is 6 (`graph.d7`), so 4 layers reach only 86% of detector pairs: unlike d=5, range is not ruled out here. Untested.
- **180 epochs, seed 0: stopped by the 12-hour limit after epoch 110** (343 s per epoch, 10.5 h). Validation loss was still falling (mean of the last 10 epochs 0.0153, the 10 before 0.0161; best 0.01387 at epoch 107). The checkpoint (`checkpoint_57cf0cb384e9`, kept in the downloaded zip) resumes it; the remaining 70 epochs take about 6.7 GPU hours.
- **Resume with fresh data is now tested** (`tests/test_checkpoint_resume.py::test_fresh_train_resume_matches_uninterrupted_run`): the final-model command at d=3 on CPU, crashed after 2 of 4 epochs and resumed, matches an uninterrupted run exactly.

## Phase 3, NT1 pre-stated (2026-12-21): the final model at other noise levels, no retraining

Written before any test set at another p was sampled or decoded.

- **Question:** the 3 final d=5 runs (S15, 180 epochs, trained at p=0.003 only) are level with MWPM at p=0.003. Is that still true at p=0.002 and p=0.004, without retraining?
- **Test sets:** new 200,000-shot d=5 sets at p=0.002 and p=0.004, sampled by `export_eval_set.py` with the canonical sampler seed 12347, on this Windows machine (so not the same shots Kaggle would draw; that does not matter here, every decoder sees the same file). Stored as `data/eval_d5_p0.002_seed12347_200k.npz` and `data/eval_d5_p0.004_seed12347_200k.npz`.
- **What each decoder is given:** MWPM and correlated matching get the true model at the test p (their DEM is built at that p, as at p=0.003). The GNN gets the same: its graph's edge weights are built from the DEM at the test p (primary). Its weights are not touched. As a secondary check, the GNN is also run on the p=0.003 graph (the one it was trained on); reported, not used for the reading.
- **Reading, at each p separately (the S15 Rule 2, unchanged):** the GNN PASSES MWPM when every run has fewer errors than MWPM, the gap (MWPM minus the mean) exceeds the range of the 3 runs, and in every run the exact McNemar test against MWPM favours the GNN with two-sided p < 0.05. MWPM is AHEAD when every run has more errors than MWPM and the gap exceeds the range. Anything else is LEVEL.
- **Expectation:** LEVEL at p=0.002 (fewer fired detectors, the GNN's strong region). AHEAD at p=0.004: shots are busier there, and busy shots are where the GNN fails (OS1, D7).
- Script: `analysis/p6_noise_transfer.py` -> `analysis/phase3_results/p6_noise_transfer.json`, CPU only.

## Phase 3, G1 (pre-registered 2026-12-21): GIN vs GCN at d=5, 60 epochs

Written before any GCN run started. Nothing below is changed after the runs.

- **Question (reviewer 3):** why GIN and not a simpler GCN? Does the GINE layer beat a GCN layer when everything else is kept the same?
- **GIN (existing, not rerun):** the 6 ZXG runs of S14, 60 epochs, 300k fresh shots per epoch, commit 5fb2797: 817 / 772 / 769 / 816 / 836 / 823, mean 805.5, range 67 (`results/run_20261211T191514Z_d5_p0.003.json` seeds 0 to 2, `results/run_20261213T020632Z_d5_p0.003.json` seeds 3 to 5). 79,593 parameters.
- **GCN (new, 3 runs, seeds 0 1 2, one seed per Kaggle notebook):** the S14 ZXG command plus `--conv gcn`. Every layer is `GCNConv` with the matching weight -log(p/(1-p)) as its edge weight; residual + LayerNorm, the ZX links and their per-node gate (`gnn_models.GatedLinkGCN`), add/mean/max pooling and the linear head are unchanged. 39,269 parameters.
- **What differs, by design:** GCN reads one number per edge (the weight), so it does not see dx, dy, dt, boundary-edge or flips-the-observable (`tests/test_gcn_conv.py` checks that changing them leaves its output unchanged). It averages with degree normalisation where GINE sums, and it has one linear map per layer where GINE has a 2-layer MLP, so it has half the parameters. The comparison is GIN vs GCN as standard layers, not at equal size.
- **Caveat:** the GCN runs come from a newer commit and other sessions than the GIN runs. The default (GINE) code path is unchanged (the existing test suites pass), but this is not the same-commit design of S14.

**Rule**
- **GIN passes** when every GIN run has fewer big-test errors than every GCN run AND the mean gap exceeds the range of both configs (the S14 rule). The same rule with the names swapped decides whether GCN beats GIN. Anything else: no decision.
- **Failed run:** more than 10x MWPM (6,640 errors). Reported separately; the rule is applied to the runs that trained, with the failure count stated. A failed GCN run is not replaced.
- **Secondary (reported, not decisive):** one-sided exact Mann-Whitney on the run counts (6 vs 3: complete separation gives p = 1/84 = 0.012); same-seed McNemar for seeds 0 to 2; the GCN-vs-MWPM McNemar per run.
- **Expected:** GIN passes.
- **Analysis:** `.venv/Scripts/python analysis/zxg_compare_multi.py GIN=results/run_20261211T191514Z_d5_p0.003.json+results/run_20261213T020632Z_d5_p0.003.json GCN=<s0 json>+<s1 json>+<s2 json>`

## Phase 3, NT1 results (2026-12-21): level with MWPM at p=0.002 and p=0.004 by the rule; better at lower noise, worse at higher

`analysis/p6_noise_transfer.py` -> `analysis/phase3_results/p6_noise_transfer.json`; CPU, 71 min. Before anything else, the script reproduced each final run's stored p=0.003 wrong shots exactly (634 / 622 / 672). Both new eval sets pass all four checks (sha256: p=0.002 2f61f76e...317c, p=0.004 077051d8...4b87).

| p | Mean fired detectors | GNN errors (seeds 0 / 1 / 2) | Mean | Range | MWPM | Corr. matching | GNN / MWPM |
|---|---|---|---|---|---|---|---|
| 0.002 | 3.48 | 148 / 144 / 176 | 156.0 | 32 | 193 | 137 | 0.81 |
| 0.003 (trained, S15) | | 634 / 622 / 672 | 642.7 | 50 | 664 | 475 | 0.97 |
| 0.004 | 6.76 | 1,612 / 1,589 / 1,773 | 1,658.0 | 184 | 1,494 | 1,127 | 1.11 |

- **p=0.002: LEVEL.** Every run is below MWPM and the gap (37) exceeds the range (32), but the third term fails: McNemar favours the GNN in every run, significantly in two (92 fixed / 47 newly wrong, p 1.7e-4; 101 / 52, p 9.2e-5) but not in seed 2 (90 / 73, p 0.21). One run short of PASSES.
- **p=0.004: LEVEL.** Every run is above MWPM, but the gap (164) is smaller than the range (184), so the AHEAD term fails. Every run is significantly worse than MWPM on its own (547 / 665, p 7.7e-4; 600 / 695, p 0.009; 549 / 828, p 5.6e-14).
- **Expectation:** right at p=0.002 (LEVEL), wrong at p=0.004 (expected AHEAD; the rule says LEVEL because seed 2 is far from the other two).
- **Direction:** relative to MWPM, the GNN gets better as noise falls (1.11 -> 0.97 -> 0.81 MWPM from p=0.004 to 0.002). Busier shots are its weak point, as in OS1 and D7. Correlated matching stays best at every p.
- **Secondary (the training-p graph):** identical to within 1 error at both p (0.004: 1,611 / 1,590 / 1,773). The edge weights are z-scored, and every fault's probability scales with p in this noise model, so the graph barely changes with p. The test probes the model, not the edge features.

## Phase 3, EN1 pre-registered (2026-12-21): does the 3-run ensemble beat MWPM on fresh shots?

Written and committed before the test set was sampled. Nothing below is changed after the run.

- **Why:** on the stored big test set, averaging the 3 final runs' flip probabilities gave 578 errors against MWPM's 664 (290 fixed / 204 newly wrong, p = 1.3e-4; `case.final_prob_average_vs_mwpm`). That was found after the runs, on the set the runs were compared on, so it is a lead, not a result (S15: "beats MWPM" needs a new pre-registered test).
- **Test set:** 200,000 new d=5, p=0.003 shots, `export_eval_set.py --big-test-seed 20261221`, on this machine: `data/eval_d5_p0.003_seed20261221_200k.npz`. The seed is used by nothing else: training used 12345 (split), 12346 (extra) and 13,345,001 to 13,345,180 (fresh epochs); the big test 12347.
- **Ensemble (fixed in advance):** the 3 final runs (S15, 180 epochs, seeds 0, 1, 2), weights unchanged. Each gives sigmoid(logit) per shot; the ensemble predicts a flip when the mean of the three is > 0.5. Nothing is tuned on the new shots.
- **Check before the test:** the same code must reproduce, on the stored set, each run's saved big-test probabilities (max difference below 1e-4) and the 578 ensemble errors; otherwise the script stops.
- **Primary rule (one comparison):** the ensemble BEATS MWPM when it makes fewer errors than MWPM on the new shots AND the exact two-sided McNemar test against MWPM has p < 0.05 with more shots fixed than newly wrong. MWPM BEATS the ensemble under the same rule with the roles swapped. Anything else: LEVEL.
- **Secondary (reported, not decisive):** each single run against MWPM (S15 Rule 2 on the 3 runs); the ensemble against correlated matching; the ensemble against its best single run.
- **Expected:** BEATS MWPM (the stored-set effect was 13% fewer errors at p = 1.3e-4; on fresh shots it may shrink).
- **Caveat stated now:** the ensemble costs 3x the inference of one model. A pass supports "an ensemble of 3 GNNs beats MWPM at d=5, p=0.003", not "the GNN beats MWPM".
- Script: `analysis/p7_ensemble_fresh.py` -> `analysis/phase3_results/p7_ensemble_fresh.json`, CPU.

## Phase 3, EN1 results (2026-12-21): the ensemble does NOT beat MWPM on fresh shots (LEVEL); single runs are behind MWPM there

`analysis/p7_ensemble_fresh.py` -> `analysis/phase3_results/p7_ensemble_fresh.json`; CPU, 29 min. Check passed: recomputed probabilities match the saved ones on the stored set (max difference 1.2e-6 / 3.6e-6 / 1.7e-6) and the ensemble makes 578 errors there, as before. New set: `data/eval_d5_p0.003_seed20261221_200k.npz`, sha256 4cf36ee3...bbb9, all four checks pass.

| Decoder | Stored set (seed 12347) | Fresh set (seed 20261221) |
|---|---|---|
| MWPM | 664 | **600** |
| Correlated matching | 475 | 464 |
| Final runs, seeds 0 / 1 / 2 | 634 / 622 / 672 (mean 642.7) | 632 / 630 / 665 (mean 642.3) |
| 3-run ensemble (mean probability > 0.5) | 578 (exploratory) | **605** |

- **Primary: LEVEL.** Ensemble vs MWPM: 214 fixed / 219 newly wrong, p = 0.85. The pre-registered pass needed fewer errors and p < 0.05; the ensemble makes 5 more errors than MWPM. **Expectation (BEATS MWPM) was wrong:** the stored-set lead (578 vs 664) did not replicate.
- **Secondary, single runs (S15 Rule 2): AHEAD (MWPM ahead).** Every run is above 600, and the gap (42.3) exceeds the range (35). Per run: 217 / 249 (p 0.15), 236 / 266 (p 0.20), 220 / 285 (p 0.004).
- **Why the two sets disagree:** the GNN's error counts are the same on both sets (642.7 vs 642.3); MWPM's are not (664 vs 600). The stored set happened to be a hard draw for MWPM (the difference, 64, is about 1.8 standard deviations of a difference of two such counts). So the S15 verdict "level with MWPM" leaned on a favourable MWPM count. Pooled over both sets (400,000 shots): GNN runs 1,285 on average against MWPM 1,264, 1.02x MWPM.
- **Other secondary:** ensemble vs correlated matching 188 / 329 (p 5.8e-10, matching better); ensemble vs its best single run (seed 1) 115 / 90, p = 0.09 (not significant).
- **Consequence for the claims:** the final model is "about level with MWPM at d=5 (1.02x over 400,000 shots; 0.97x on the first test set, 1.07x on fresh shots)", not "level, nominally below". The ensemble claim is dropped.

## Phase 3, G1 results (2026-12-22): GIN PASSES against GCN; GCN makes about 2.8x the errors

Runs: `results/run_20261221T110920Z_d5_p0.003.json` (seed 0) and `results/run_20261221T140117Z_d5_p0.003.json` (seeds 1, 2), both at commit 6498d96, clean tree, torch_geometric 2.8.1, `--conv gcn`, all four eval-set checks pass, MWPM reproduced (664).

**Deviation from the pre-registration:** seeds 1 and 2 ran in one Kaggle call (`--seeds 1 2`), not one notebook each. `qec_run.py` resets the seed before each run and the fresh training shots depend on the epoch, not on which seeds share the call; the GIN runs were made the same way (3 seeds per call). Decided before either result was seen.

| Config | Params | Seeds | Big-test errors | Mean | Range | Failed |
|---|---|---|---|---|---|---|
| GIN (GINE), S14 | 79,593 | 0 to 5 | 817 / 772 / 769 / 816 / 836 / 823 | 805.5 | 67 | 0 |
| GCN | 39,269 | 0, 1, 2 | 2,184 / 2,344 / 2,323 | 2,283.7 | 160 | 0 |

- **Primary: GIN PASSES.** Every GIN run (worst 836) is below every GCN run (best 2,184); the mean gap (1,478.2) exceeds both ranges (67, 160). Expectation (GIN passes) was right; the size of the gap was not expected.
- **Secondary:** Mann-Whitney one-sided, 6 vs 3, complete separation: p = 0.0119. Same-seed McNemar, GCN vs GIN (fixed / newly wrong): seed 0 226 / 1,593; seed 1 200 / 1,772; seed 2 174 / 1,728 (all p < 1e-250). GCN vs MWPM per run: 189 / 1,709, 178 / 1,858, 186 / 1,845 (all p < 1e-300).
- **Training was normal:** smooth loss, final validation loss 0.037 to 0.039 on all three seeds; no divergence. The link gate is nearly shut in layer 1 on all three seeds (0.004, 0.027, 0.003); later layers use the links.
- **What the test can and cannot say:** GCN differs from GINE in three ways at once: (1) it reads one scalar per edge, not the six edge features (no dx, dy, dt, boundary or flips-the-observable); (2) it aggregates with degree normalisation (a weighted average) where GINE sums; (3) one linear map per layer instead of a 2-layer MLP (half the parameters). The test does not separate them. Not equal-size by design (see the pre-registration).
- **Setup caveat:** the GCN edge weight is the matching weight -log(p/(1-p)), which is larger for rarer faults, so rarer faults get slightly louder messages. This was the specified design; a variant with the fault probability as the weight is untested.
- **Next (not run):** GINE with the edge features zeroed (isolates (1)); GCN with probability edge weights.

## Phase 3, NT2 pre-stated (2026-12-22): the final model at p=0.001, no retraining (descriptive only)

Written and committed before the p=0.001 test set was sampled. Nothing below is changed after the run.

- **Question:** one more point for the noise sweep of NT1 (p=0.002, 0.003, 0.004): how do the 3 final d=5 runs (S15, 180 epochs, trained at p=0.003 only) do at p=0.001, without retraining?
- **Test set:** 200,000 new d=5, p=0.001 shots, same circuit type as the other sets (rotated surface code memory, 5 rounds), `export_eval_set.py --d 5 --p 0.001 --big-test-seed 20261222`, on this machine: `data/eval_d5_p0.001_seed20261222_200k.npz`. The seed is used by nothing else (training: 12345, 12346, 13,345,001 to 13,345,180; tests: 12347 at p=0.002/0.003/0.004, 20261221 for EN1).
- **What each decoder is given (as NT1):** MWPM and correlated matching get the DEM at p=0.001. The GNN's graph and ZX links are built from the p=0.001 DEM (primary); its weights are not touched. Secondary: the GNN on the p=0.003 graph it was trained on.
- **Descriptive only, not pass/fail:** at p=0.001 errors are rare. Expected roughly 20 to 30 MWPM errors on 200k shots (MWPM was 193 at p=0.002, and errors scale about as p^3 at d=5). With counts this small, S15 Rule 2 and McNemar cannot separate the decoders unless the difference is large, so no PASSES / LEVEL / AHEAD reading is made. Reported: each run's errors, the mean, MWPM, correlated matching, the GNN/MWPM ratio, and the McNemar counts (b = MWPM wrong and GNN right, c = GNN wrong and MWPM right) for the run whose error count is closest to the 3-run mean (ties: the lower seed).
- **Check before the test:** the same code must reproduce each run's stored p=0.003 big-test wrong shots exactly; otherwise the script stops.
- Script: `analysis/p8_noise_p0001.py` -> `analysis/phase3_results/p8_noise_p0001.json`, CPU.

## Phase 3, NT2 results (2026-12-22): at p=0.001 the GNN makes 17.7 errors against MWPM's 24 (0.74x); too few to separate (descriptive)

`analysis/p8_noise_p0001.py` -> `analysis/phase3_results/p8_noise_p0001.json`; CPU, 44 min. Check passed: the 3 runs reproduce their stored p=0.003 wrong shots exactly (634 / 622 / 672). New set `data/eval_d5_p0.001_seed20261222_200k.npz`, sha256 af500425...0ee655, all four checks pass; 1.76 fired detectors per shot on average.

| Decoder | Errors at p=0.001 (200,000 shots) |
|---|---|
| GNN, seeds 0 / 1 / 2 (p=0.001 graph) | 18 / 17 / 18 (mean 17.7) |
| MWPM | 24 |
| Correlated matching | 16 |

- **GNN / MWPM: 0.74x** (GNN / correlated matching: 1.10x).
- **Run closest to the mean: seed 0** (18; tie with seed 2, lower seed taken as stated). Against MWPM: b = 11 (MWPM wrong, GNN right), c = 5 (GNN wrong, MWPM right), exact McNemar p = 0.21. Other runs: 11 / 4 (p 0.12), 11 / 5 (p 0.21).
- **Too few to separate:** 15 to 16 discordant shots per run; no run differs significantly from MWPM. The direction favours the GNN, as at p=0.002. Descriptive only, as pre-stated; no rule reading.
- **Secondary:** on the p=0.003 graph the GNN was trained on, identical counts (18 / 17 / 18, same McNemar counts); as in NT1, the graph's p barely matters.
- **Sweep, GNN mean / MWPM:** 0.74x at p=0.001, 0.81x at 0.002, 0.97x at 0.003 (stored set), 1.11x at 0.004. The ratio rises with noise: the GNN is relatively strongest on quiet shots.

## Phase 3, LF1 pre-registered (2026-12-28): do the ZX links help at the final training length, and is it more than extra compute?

Written and committed before any new LF1 run started and before the sealed test set was sampled. Nothing below is changed after the runs.

- **Question:** at d=5, p=0.003 and the final training length, does giving the GNN the cross-sublattice fault links that DEM decomposition removes reduce logical errors? If so, does the gain come from the fault structure, and does it survive an equal-compute comparison?
- **Why:** S14 showed the links help at 60 epochs (805.5 vs 876.7). The final model trains for 180, and no-links was never run at that length. Links also cost 1.52x per epoch, so S14 does not rule out extra compute.
- **What the links are:** exactly the cross-sublattice detector pairs of Stim's non-decomposed DEM. `pauli_webs.py` derives the same pairs from Pauli webs (`tests/test_pauli_webs.py`). A pass supports "restoring correlations the decomposition removed", not "ZX adds information to the DEM".

**Runs** (all at commit 5fb2797, clean, Kaggle T4; torch 2.11.0, torch_geometric 2.8.1, stim 1.16.0, PyMatching 2.4.0; 300,000 fresh shots per epoch, S15 recipe)

| Arm | Flags | Epochs | Seeds | New runs | Expected hours |
|---|---|---|---|---|---|
| links | `--zx-links zx --link-gate` | 180 | 0 to 4 | 3, 4 (0 to 2 reused from S15) | 11 |
| shuffled | `--zx-links shuffled --link-gate` | 180 | 0 to 4 | 5 | 28 |
| nolinks | none | 180 | 0 to 4 | 5 | 19 |
| nolinks_long | none | 273 | 0 to 4 | 5 | 28 |

- 273 epochs is 180 x 112.8 / 74.4 seconds per epoch: the GPU time of the links arm. It also sees 1.52x more distinct shots (81.9M vs 54M), so H3 favours the no-links arm on data.
- **Known before writing this:** the three reused links runs make 634 / 622 / 672 errors on the stored set. Their sealed-set results are unknown.

**Sealed test set:** 10 files of 200,000 shots, `export_eval_set.py` sampler seeds 20270001 to 20270010, 2,000,000 shots in total. No training, split or earlier test uses these seeds. No GNN is scored on it until all 20 runs are in. `analysis/p9_links_final.py score` enforces this and refuses to run twice.

**Each run also prints errors on the old stored set (seed 12347).** Those numbers decide nothing, and no run is added, dropped or changed because of them, except by the failure rule.

**Failed runs:** a run with more than 6,640 stored-set errors (10x MWPM) failed to train. It is reported, and the next unused seed (5, then 6) is run for that arm. A run that crashes or times out is rerun with the same seed. The analysis uses the 5 lowest-numbered trained seeds of each arm.

**Primary tests:** exact one-sided permutation test on the 5 vs 5 error counts, alpha = 0.025 each, in this fixed order. A test counts only if every test before it passed, which keeps the overall chance of a false pass at 0.025 or less.
- **H1:** links has fewer errors than nolinks.
- **H2:** links has fewer errors than shuffled.
- **H3:** links has fewer errors than nolinks_long.

This replaces the earlier range rule, whose range term gets harder to pass as runs are added. For every test, report the percentage of errors removed with a 95% confidence interval (Welch, over runs), whether or not it passes.

**What will be claimed**

| Passed | Claim |
|---|---|
| None | No advantage of the links shown at 180 epochs. S14 stands for 60 epochs only. |
| H1 | The links arm beats no links, but the gain is not shown to come from the fault structure. |
| H1, H2 | The fault structure helps at equal data and epochs. An advantage at equal GPU time is not shown. |
| H1, H2, H3 | The fault structure improves the GNN at d=5, p=0.003, beyond extra edges and extra GPU time. |

"Not passed" is reported as "not shown", never as "no effect".

**Power (simulated, normal run-to-run spread):** the spread has been 3 to 4% of the mean. For a true gain of 8% (the S14 size), a single test passes 81 to 96% of the time. At 5% it passes 43 to 66%, and at 3% only 18 to 28%. A small real gain in H3 can easily be missed.

**Secondary (reported, not decisive):** each arm against MWPM and correlated matching (ratios, McNemar per run); errors by region (K, both wrong, correlated wrong only, both right) and by fired count (under 10, 10 or more); Tesseract on the sealed set as a near-optimal reference.

**Expected:** H1 and H2 pass. H3 is uncertain: on the S15 slopes, 1.52x more training alone is worth about 60 to 145 stored-set errors, and the S14 link gain was 71.

**Scope:** d=5, p=0.003, uniform circuit-level depolarizing noise, memory-Z, this backbone. No claim about other distances or noise models follows.

- **Analysis:** `python analysis/p9_links_final.py check --runs results/lf1/*.json` at any time (prints no error counts), then `score` once.

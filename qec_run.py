#!/usr/bin/env python3
"""
qec_run.py -- fair, provenance-recording experiment runner for the ZX-supervised
GNN decoder comparison (GNN-A vs GNN-Raw vs GNN-ZX).

WHY THIS FILE EXISTS (the contract it enforces):
  1. No number is ever produced without its provenance written next to it
     (git commit + dirty flag, full config, seeds, library versions, timestamp).
  2. All three arms are treated IDENTICALLY. Option A: Raw and ZX sweep the same
     lambda grid and each picks best-by-validation; GNN-A collapses to a single
     point because it has no aux head. No arm gets a search advantage.
  3. lambda is selected on the VALIDATION split. The reported LER is on a held-out
     TEST split that is NEVER used for selection or early stopping.
  4. The test split is fixed by --split-seed, INDEPENDENT of the model seed, so
     every arm and every seed sees the identical test set. This is what makes the
     comparison fair and makes McNemar a valid paired test.
  5. McNemar (ZX vs Raw) runs on that shared test set.

  >>> The ONLY repo-dependent part is the ADAPTER SECTION below (4 functions).
      Everything else is complete and codebase-independent. I wrote the adapters
      from the audit description, NOT your real source -- treat them as guesses and
      confirm each call against your actual gnn_models.py / qec_zx_dataset.py.
      A Claude Code prompt to do exactly that is provided separately.
"""

import argparse
import json
import platform
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

# scipy is optional; used only for the exact McNemar binomial test.
try:
    from scipy.stats import binomtest  # type: ignore
    _HAVE_SCIPY = True
except Exception:
    _HAVE_SCIPY = False


# ======================================================================================
# ADAPTER SECTION  --  the only repo-dependent code. Confirm every line against your source.
# ======================================================================================
#
# The harness needs exactly four things from your repo. Contracts are specified precisely;
# the bodies below have been verified line-by-line against gnn_models.py and
# qec_zx_dataset.py at commit 4758764. See ADAPTER NOTES at the bottom of this section
# for the two places where the repo does not natively satisfy the contract.

# qec_zx_dataset.build_fault_tables() is expensive: it calls
# explain_detector_error_model_errors() and propagates EVERY DEM error through a
# FlipSimulator. run_arm() calls make_datasets() once per (arm, seed) with the same
# split_seed, so without caching that cost is paid 3 x len(seeds) times. Caching also
# guarantees the test split is object-identical across arms and seeds, which is what
# makes McNemar's pairing valid.
_DATASET_CACHE = {}
_NUM_QUBITS_CACHE = {}


def _num_qubits_for(d):
    """Qubit count of the rotated surface-code circuit at distance d.

    The models are constructed with `num_qubits` (the aux head is
    Linear(backbone.out_dim, num_qubits * 4)), but the harness only passes `d`. The
    count is independent of p -- noise instructions add no qubits -- so any p
    gives the right answer.
    """
    if d not in _NUM_QUBITS_CACHE:
        from qec_zx_dataset import build_circuit
        _NUM_QUBITS_CACHE[d] = build_circuit(d, 0.001).num_qubits
    return _NUM_QUBITS_CACHE[d]


_DATA_QUBITS_CACHE = {}

# Which dataset field each aux arm regresses. Mirrors gnn_models' aux_key.
AUX_KEY = {"Raw": "raw_target", "ZX": "zx_target"}


def _data_qubits_for(d):
    """Indices of the DATA qubits (the ones the final destructive M reads out).

    The aux target carries one slot per qubit index in the circuit, but most of
    those slots are dead: ancilla slots are ~99% identity (resets wipe them) and
    some indices are never used at all (26 slots at d=3 for 9 data + 8 real
    ancilla qubits). Restricting the aux head to data qubits removes the dead
    slots. Checked against the code distance: a rotated surface code of distance
    d has exactly d*d data qubits.
    """
    if d not in _DATA_QUBITS_CACHE:
        from qec_zx_dataset import build_circuit, _data_qubits
        circ = build_circuit(d, 0.001)
        dq = sorted(_data_qubits(circ))
        assert len(dq) == d * d, (
            f"expected {d*d} data qubits at d={d}, found {len(dq)}: {dq}")
        assert dq and dq[-1] < circ.num_qubits, "data qubit index out of range"
        _DATA_QUBITS_CACHE[d] = dq
    return _DATA_QUBITS_CACHE[d]


def compute_aux_class_weights(train_ds, aux_key, num_qubits, qubit_idx=None,
                              scheme="inv-freq"):
    """Per-Pauli (I,X,Y,Z) weights for the aux cross-entropy.

    Computed from the TRAINING split ONLY -- never val or test -- so no
    information leaks into selection or reporting.

    scheme "inv-freq": weight_c proportional to 1 / frequency_c, normalised so
    that sum_c freq_c * weight_c == 1. That normalisation keeps the EXPECTED
    aux loss at roughly the same scale as the unweighted version, so the same
    lambda grid keeps meaning roughly the same thing.

    Returns (weights, frequencies) as plain lists of 4 floats.
    """
    if scheme != "inv-freq":
        raise ValueError(f"unknown aux class-weight scheme {scheme!r}")
    counts = np.zeros(4, dtype=np.int64)
    for g in train_ds:
        idx = getattr(g, aux_key).view(-1, 4).argmax(dim=-1).numpy()
        if qubit_idx is not None:
            idx = idx[qubit_idx]
        counts += np.bincount(idx, minlength=4)
    return aux_class_weights_from_counts(counts)


def aux_class_weights_from_counts(counts):
    """The inv-freq weights and frequencies of compute_aux_class_weights, from the
    Pauli class counts (I, X, Y, Z). Shared with the --fresh-train path."""
    counts = np.asarray(counts, dtype=np.int64)
    total = int(counts.sum())
    freq = counts / max(total, 1)
    # A class absent from the training split is treated as if it occurred once,
    # so its weight stays finite instead of blowing up to infinity.
    freq_eff = np.maximum(freq, 1.0 / max(total, 1))
    w = 1.0 / freq_eff
    norm = float((freq * w).sum())
    if norm > 0:
        w = w / norm
    return [float(x) for x in w], [float(x) for x in freq]


def aux_diagnostics(model, dataset, device, num_qubits):
    """Is the aux head alive, or has it collapsed to predicting identity?

    Reported on the TEST split for the selected lambda. Reporting only -- never
    used for lambda selection or early stopping. Returns None for GNN-A, which
    has no aux head (as opposed to a collapsed one).
    """
    import torch
    from torch_geometric.loader import DataLoader

    if not getattr(model, "has_aux", False):
        return None

    model = model.to(device)
    model.eval()
    qubit_idx = getattr(model, "aux_index", None)
    conf = np.zeros((4, 4), dtype=np.int64)     # rows = true, cols = predicted
    loader = DataLoader(dataset, batch_size=hparam_batch_size(), shuffle=False)
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            _, aux_logits = model(batch)
            B = aux_logits.size(0)
            true = getattr(batch, model.aux_key).view(B, num_qubits, 4).argmax(-1)
            if qubit_idx is not None:
                true = true.index_select(1, qubit_idx)
            pred = aux_logits.argmax(-1)
            t = true.reshape(-1).cpu().numpy()
            p = pred.reshape(-1).cpu().numpy()
            np.add.at(conf, (t, p), 1)

    total = int(conf.sum())
    correct = int(np.trace(conf))
    ident_total = int(conf[0, :].sum())
    nonid_total = total - ident_total
    nonid_correct = int(np.trace(conf)) - int(conf[0, 0])
    pred_ident = int(conf[:, 0].sum())
    recall = [float(conf[c, c] / conf[c, :].sum()) if conf[c, :].sum() else None
              for c in range(4)]
    frac_pred_identity = pred_ident / total if total else 0.0
    return {
        "aux_slots": int(getattr(model, "aux_slots", num_qubits)),
        "n_entries": total,
        "target_nonidentity_density": (nonid_total / total) if total else 0.0,
        "aux_acc_overall": (correct / total) if total else 0.0,
        "aux_acc_identity": (int(conf[0, 0]) / ident_total) if ident_total else 0.0,
        "aux_acc_nonidentity": (nonid_correct / nonid_total) if nonid_total else 0.0,
        "frac_pred_identity": frac_pred_identity,
        "per_class_recall": {"I": recall[0], "X": recall[1],
                             "Y": recall[2], "Z": recall[3]},
        "confusion_true_by_pred": conf.tolist(),
        "collapsed_to_identity": bool(frac_pred_identity > 0.999),
    }


def _model_type(model):
    """Map a model instance back to its arm key, for train_model's config dict."""
    if not getattr(model, "has_aux", False):
        return "A"
    return "Raw" if model.aux_key == "raw_target" else "ZX"


def make_datasets(d, p, shots, split_seed, val_frac=0.15, test_frac=0.15,
                  train_shots=None, extra_train_seed=None):
    """Train / val / test datasets for one (d, p), optionally with a resized train split.

    With train_shots=None this is exactly the base split below: `shots` draws from
    the sampler seeded with split_seed, permuted by split_seed.

    With train_shots=N, val and test are the base val and test objects themselves,
    so they are identical to the default run's. Only train changes, and the train
    sets are nested across N:
      * N <= base train size: the first N base train shots.
      * N >  base train size: all base train shots, then N - base extra shots from
        a second sampler seeded with extra_train_seed (default split_seed + 1).
        The extra shots come in fixed-size chunks (_fresh_shots), so a smaller
        N's extras are an exact prefix of a larger N's.
    extra_train_seed must differ from split_seed: the same seed would redraw the
    base pool, test shots included, into train.
    """
    base = _make_base_datasets(d, p, shots, split_seed, val_frac, test_frac)
    if train_shots is None:
        return base
    if train_shots < 1:
        raise ValueError(f"train_shots must be >= 1, got {train_shots}")
    extra_seed = resolve_extra_train_seed(split_seed, extra_train_seed)
    if extra_seed == split_seed:
        raise ValueError(
            f"extra_train_seed ({extra_seed}) equals split_seed: the extra train shots "
            "would repeat the base pool, test shots included.")

    key = (d, p, shots, split_seed, val_frac, test_frac, train_shots, extra_seed)
    if key in _DATASET_CACHE:
        return _DATASET_CACHE[key]
    train_base, val_ds, test_ds = base
    if train_shots <= len(train_base):
        train_ds = train_base[:train_shots]
    else:
        train_ds = train_base + _fresh_shots(
            d, p, train_shots - len(train_base), extra_seed)
    out = (train_ds, val_ds, test_ds)
    _DATASET_CACHE[key] = out
    return out


def resolve_extra_train_seed(split_seed, extra_train_seed):
    """The sampler seed for extra train shots: split_seed + 1 unless given."""
    return split_seed + 1 if extra_train_seed is None else extra_train_seed


def resolve_big_test_seed(split_seed, big_test_seed):
    """The sampler seed for the big test set: split_seed + 2 unless given."""
    return split_seed + 2 if big_test_seed is None else big_test_seed


# Fresh shots (extra train shots, the big test set) are drawn from ONE seeded
# sampler in sample() calls of this fixed size. The sampler's output depends only
# on its seed and the sequence of call sizes, so drawing n shots is an exact prefix
# of drawing more than n.
_FRESH_SHOT_CHUNK = 10000


def _fresh_shots(d, p, n, seed):
    """n shots from a sampler seeded with `seed`, as PyG Data objects.

    Same circuit, fault tables and DEM construction as _make_base_datasets, so
    the shots come from the same distribution with the same graph and targets.
    """
    from qec_zx_dataset import (
        build_circuit, build_fault_tables, sample_tuples, to_pyg_list,
    )
    circ = build_circuit(d, p)
    tables, _unseeded = build_fault_tables(circ)
    dem = circ.detector_error_model(decompose_errors=False, flatten_loops=True)
    assert dem.num_errors == tables.num_errors, (
        "DEM error-column alignment broken: reseeded sampler does not match "
        f"fault tables ({dem.num_errors} vs {tables.num_errors})."
    )
    sampler = dem.compile_sampler(seed=seed)
    out = []
    while len(out) < n:
        out.extend(to_pyg_list(sample_tuples(circ, tables, sampler, _FRESH_SHOT_CHUNK)))
    return out[:n]


def _fresh_samples(d, p, n, seed):
    """The raw sampler arrays behind _fresh_shots(d, p, n, seed): (dets, obs, errs).

    Same DEM, same seeded sampler and the same sequence of sample() calls (chunks
    of _FRESH_SHOT_CHUNK, with the same arguments sample_tuples passes), so row i
    is the sample behind _fresh_shots(...)[i]. Needs only stim, not torch. Used by
    export_eval_set.py to store the big test set.
    """
    from qec_zx_dataset import build_circuit
    dem = build_circuit(d, p).detector_error_model(decompose_errors=False,
                                                   flatten_loops=True)
    sampler = dem.compile_sampler(seed=seed)
    chunks, have = [], 0
    while have < n:
        chunk = sampler.sample(shots=_FRESH_SHOT_CHUNK, return_errors=True,
                               recorded_errors_to_replay=None)
        chunks.append(chunk)
        have += _FRESH_SHOT_CHUNK
    return tuple(np.concatenate([c[i] for c in chunks])[:n] for i in range(3))


def _shots_from_samples(d, p, dets, obs, errs):
    """PyG shots built from stored sampler arrays, by the same code as _fresh_shots."""
    from qec_zx_dataset import (
        build_circuit, build_fault_tables, to_pyg_list, tuples_from_samples,
    )
    circ = build_circuit(d, p)
    tables, _unseeded = build_fault_tables(circ)
    if errs.shape[1] != tables.num_errors:
        raise RuntimeError(f"eval set has {errs.shape[1]} error columns, this circuit's "
                           f"DEM has {tables.num_errors}.")
    out = []
    for s in range(0, len(dets), _FRESH_SHOT_CHUNK):   # bounded peak memory
        sl = slice(s, s + _FRESH_SHOT_CHUNK)
        out.extend(to_pyg_list(tuples_from_samples(circ, tables, dets[sl], obs[sl], errs[sl])))
    return out


# --------------------------------------------------------------------------------------
# Stored evaluation set (--eval-set, export_eval_set.py). Stim's seeded sampling is not
# portable across platforms (the same seed and stim version gave different shots on
# Windows and on Kaggle Linux), so the canonical big test set is sampled once and
# stored. The file holds the raw sampler output, so loading rebuilds the shots through
# exactly the code path of _fresh_shots.
#
# .npz contents (no pickled objects):
#   detectors   uint8 (n, ceil(num_detectors / 8))  bit-packed, little-endian bit order
#   observables uint8 (n, num_observables)
#   errors      uint8 (n, ceil(num_errors / 8))     bit-packed: which DEM errors fired
#                                                   (rebuilds the aux targets exactly)
#   mwpm_wrong_idx int64 (k,)                       MWPM's wrong shots at export time
#   meta        0-d str                             JSON header: format, d, p, rounds,
#                                                   n_shots, seed, sampler chunk size,
#                                                   DEM sha256, MWPM error count,
#                                                   provenance (commit, platform, versions)
# --------------------------------------------------------------------------------------
EVAL_SET_FORMAT = "spidertrace-eval-set-v1"


def _dem_sha256(d, p):
    """Fingerprint of the sampling DEM: loading checks the circuit is the same."""
    import hashlib
    from qec_zx_dataset import build_circuit
    dem = build_circuit(d, p).detector_error_model(decompose_errors=False,
                                                   flatten_loops=True)
    return hashlib.sha256(str(dem).encode()).hexdigest()


def _check_samples_consistent(d, p, dets, obs, errs):
    """The stored detector and observable bits must equal the XOR of the stored
    fired DEM errors' effects: catches a corrupted or mismatched file."""
    from scipy import sparse
    from qec_zx_dataset import build_circuit
    dem = build_circuit(d, p).detector_error_model(decompose_errors=False,
                                                   flatten_loops=True)
    rows_d, cols_d, rows_o, cols_o = [], [], [], []
    i = 0
    for inst in dem.flattened():
        if inst.type != "error":
            continue
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                rows_d.append(i); cols_d.append(t.val)
            elif t.is_logical_observable_id():
                rows_o.append(i); cols_o.append(t.val)
        i += 1
    E = sparse.csr_matrix(errs.astype(np.int32))
    D = sparse.csr_matrix((np.ones(len(rows_d), np.int32), (rows_d, cols_d)),
                          shape=(i, dem.num_detectors))
    O = sparse.csr_matrix((np.ones(len(rows_o), np.int32), (rows_o, cols_o)),
                          shape=(i, dem.num_observables))
    ok_d = np.array_equal((E @ D).toarray() % 2, dets.astype(np.int32))
    ok_o = np.array_equal((E @ O).toarray() % 2, obs.astype(np.int32))
    if not (ok_d and ok_o):
        raise RuntimeError("eval set is inconsistent: its detector/observable bits are "
                           "not the effect of its stored DEM errors.")


def _mwpm_wrong_from_samples(d, p, dets, obs):
    """MWPM (plain) wrong-shot indices on raw sampler arrays."""
    import pymatching
    from qec_zx_dataset import build_circuit
    dem = build_circuit(d, p).detector_error_model(decompose_errors=True)
    pred = pymatching.Matching.from_detector_error_model(dem).decode_batch(
        dets.astype(np.uint8))
    return np.flatnonzero(pred[:, 0] != obs[:, 0])


def write_eval_set(path, d, p, n, seed, extra_meta=None):
    """Sample the big test set exactly as --big-test-shots does and store it."""
    t0 = time.perf_counter()
    dets, obs, errs = _fresh_samples(d, p, n, seed)
    sample_s = time.perf_counter() - t0
    _check_samples_consistent(d, p, dets, obs, errs)
    wrong = _mwpm_wrong_from_samples(d, p, dets, obs)
    meta = {"format": EVAL_SET_FORMAT, "d": d, "p": p, "rounds": d, "n_shots": int(n),
            "seed": int(seed), "sampler_chunk": _FRESH_SHOT_CHUNK,
            "num_detectors": int(dets.shape[1]), "num_observables": int(obs.shape[1]),
            "num_errors": int(errs.shape[1]), "dem_sha256": _dem_sha256(d, p),
            "mwpm_n_errors": int(wrong.size), "sample_time_s": sample_s,
            **(extra_meta or {})}
    np.savez_compressed(
        path,
        detectors=np.packbits(dets.astype(bool), axis=1, bitorder="little"),
        observables=obs.astype(np.uint8),
        errors=np.packbits(errs.astype(bool), axis=1, bitorder="little"),
        mwpm_wrong_idx=wrong.astype(np.int64),
        meta=np.array(json.dumps(meta)))
    return meta


def read_eval_set(path, d, p):
    """Load and verify a stored eval set (see load_eval_set_arrays), then build its
    shots as PyG graphs. Returns (shots, meta, file_sha256, checks)."""
    dets, obs, errs, meta, file_sha, checks = load_eval_set_arrays(path, d, p)
    return _shots_from_samples(d, p, dets, obs, errs), meta, file_sha, checks


def load_eval_set_arrays(path, d, p):
    """Load a stored eval set for (d, p) and verify it, without torch.
    Returns (dets, obs, errs, meta, file_sha256, checks), arrays as bool, checks a
    dict of check name -> passed.

    Fails loudly unless: the format, (d, p) and shot count match, the detector and
    observable bits are the effect of the stored errors under this code's DEM, and
    plain MWPM on the stored shots reproduces the stored MWPM error count and wrong
    shots.

    The strict DEM fingerprint (sha256 of str(dem)) is checked too, but a mismatch
    is only a warning when both content checks pass: str(dem) prints every
    probability to full float precision, and the last digits differ between
    platforms (the canonical file, exported on Kaggle Linux, fails it on Windows at
    the same commit and stim version while every other check passes). The bit check
    already pins the DEM's mechanisms, their order and their targets.
    """
    import warnings
    import hashlib
    path = Path(path)
    file_sha = hashlib.sha256(path.read_bytes()).hexdigest()
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
        if meta.get("format") != EVAL_SET_FORMAT:
            raise RuntimeError(f"{path}: not an eval set of format {EVAL_SET_FORMAT}.")
        if (meta["d"], meta["p"]) != (d, p):
            raise RuntimeError(f"{path} is for d={meta['d']}, p={meta['p']}; this run "
                               f"is d={d}, p={p}.")
        unpack = lambda a, k: np.unpackbits(a, axis=1, count=k,
                                            bitorder="little").astype(bool)
        dets = unpack(z["detectors"], meta["num_detectors"])
        errs = unpack(z["errors"], meta["num_errors"])
        obs = z["observables"].astype(bool)
        stored_wrong = z["mwpm_wrong_idx"]
    if len(dets) != meta["n_shots"]:
        raise RuntimeError(f"{path}: {len(dets)} shots stored, header says {meta['n_shots']}.")
    checks = {"format_d_p_shots": True,
              "dem_fingerprint": meta["dem_sha256"] == _dem_sha256(d, p)}
    failures = []
    try:
        _check_samples_consistent(d, p, dets, obs, errs)
        checks["bits_consistent"] = True
    except (RuntimeError, ValueError) as e:   # ValueError: DEM shape differs
        checks["bits_consistent"] = False
        failures.append(f"eval set is inconsistent with this code's DEM ({e})")
    wrong = _mwpm_wrong_from_samples(d, p, dets, obs)
    checks["mwpm_reproduced"] = bool(wrong.size == meta["mwpm_n_errors"]
                                     and np.array_equal(wrong, stored_wrong))
    if not checks["mwpm_reproduced"]:
        failures.append(
            f"MWPM on the stored eval set makes {wrong.size} errors, the file records "
            f"{meta['mwpm_n_errors']}; the decoder or the file differs from export time")
    print(f"[eval set] checks on {path.name}: " + ", ".join(
        f"{k} {'pass' if v else 'FAIL'}" for k, v in checks.items()))
    if failures:
        if not checks["dem_fingerprint"]:
            failures.append("the strict DEM fingerprint also differs")
        raise RuntimeError(f"{path}: refusing to score against it: " + "; ".join(failures))
    if not checks["dem_fingerprint"]:
        warnings.warn(
            f"{path}: the strict DEM fingerprint (sha256 of str(dem)) differs from this "
            "machine's, but the bit-consistency and MWPM checks both pass. Treated as "
            "platform rounding in the printed probabilities; loading anyway.")
    return dets, obs, errs, meta, file_sha, checks


def _make_base_datasets(d, p, shots, split_seed, val_frac=0.15, test_frac=0.15):
    """Build train / val / test datasets for one (d, p).

    CONTRACT:
      * Returns (train_ds, val_ds, test_ds) as objects your DataLoader can consume
        (from the audit these are PyG graphs built by qec_zx_dataset.py).
      * The split MUST be deterministic in `split_seed` and INDEPENDENT of the model
        seed, so the test set is identical across arms/seeds. Do the split here, not
        inside training.
      * Every graph must carry the fields the models read: syndrome node features,
        the flip label, and BOTH aux targets ("raw_target" and "zx_target") so the
        same dataset feeds all three arms.

    There is no `build_dataset` in qec_zx_dataset.py. The real pipeline is the
    four-step sequence below. `to_pyg_list` emits Data objects carrying x /
    edge_index / edge_attr / y / raw_target / zx_target, so one dataset feeds all
    three arms as the contract requires.
    """
    from qec_zx_dataset import (
        build_circuit, build_fault_tables, sample_tuples, to_pyg_list,
    )

    key = (d, p, shots, split_seed, val_frac, test_frac)
    if key in _DATASET_CACHE:
        return _DATASET_CACHE[key]

    circ = build_circuit(d, p)                  # rotated surface code, rounds=d
    tables, _unseeded = build_fault_tables(circ)
    _NUM_QUBITS_CACHE[d] = tables.num_qubits

    # DETERMINISM FIX (see ADAPTER NOTE 1): build_fault_tables() returns a sampler
    # from `dem.compile_sampler()` with NO seed (qec_zx_dataset.py:240), so its
    # shots come from OS entropy and are not reproducible -- and would differ on
    # every call, breaking the "identical test set across arms/seeds" contract.
    # Rebuild the DEM with the IDENTICAL arguments used there and compile a seeded
    # sampler. Same construction => same error ordering, so sampler error-column i
    # still corresponds to tables.raw_pauli[i] / tables.zx_pauli[i].
    dem = circ.detector_error_model(decompose_errors=False, flatten_loops=True)
    assert dem.num_errors == tables.num_errors, (
        "DEM error-column alignment broken: reseeded sampler does not match "
        f"fault tables ({dem.num_errors} vs {tables.num_errors})."
    )
    sampler = dem.compile_sampler(seed=split_seed)

    full = to_pyg_list(sample_tuples(circ, tables, sampler, shots))

    rng = np.random.default_rng(split_seed)
    idx = rng.permutation(len(full))
    n_test = int(round(test_frac * len(full)))
    n_val = int(round(val_frac * len(full)))
    test_idx = idx[:n_test]
    val_idx = idx[n_test:n_test + n_val]
    train_idx = idx[n_test + n_val:]
    take = lambda sel: [full[i] for i in sel]
    out = (take(train_idx), take(val_idx), take(test_idx))
    _DATASET_CACHE[key] = out
    return out


def build_model(kind, d, aux_qubits=None, **hparams):
    """Instantiate one arm. kind in {"A", "Raw", "ZX"}.

    CONTRACT: a fresh, untrained model. GNN-A has no aux head; Raw/ZX share a class
    and differ only by which aux target they regress.

    Class names were correct. Signature is (num_qubits, dropout=0.1) -- NOT (d) --
    so `d` is translated here. gnn_models.MODEL_REGISTRY already maps the arm keys.
    `hparams` go to the model unchanged; norm= and readout= configure the shared
    GNNBackbone identically for every arm.
    """
    from gnn_models import MODEL_REGISTRY
    if kind not in MODEL_REGISTRY:
        raise ValueError(f"unknown arm {kind!r}")
    # GNN-A has no aux head, so it never takes aux_qubits: it is bit-identical
    # whether or not the aux flags are set.
    if aux_qubits is not None and kind != "A":
        hparams["aux_qubits"] = aux_qubits
    return MODEL_REGISTRY[kind](_num_qubits_for(d), **hparams)


def _seed_all(seed):
    """Seed every RNG that affects a run: torch (weight init, loader shuffling),
    numpy, and CUDA. Called by run_arm BEFORE the model is built and again at the
    start of train()."""
    import torch
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train(model, train_ds, val_ds, lambda_aux, epochs, seed, device,
          aux_class_weight=None, checkpoint=None, ckpt_key=None,
          lr=1e-3, lr_schedule="constant", lr_min=1e-5, grad_clip=None, patience=10):
    """Train one model with early stopping on the VALIDATION split.

    CONTRACT:
      * Seed all RNGs from `seed` at the START (torch, numpy, cuda) so a run is
        reproducible from (seed, config) alone.
      * Early-stop / checkpoint-select on VAL only. Never touch test here.
      * For kind "A", lambda_aux is ignored (no aux head).
      * Returns (model, train_info): the trained model (best-val checkpoint
        restored) and a record of the run for the JSON: epochs run, the epoch
        whose weights were restored, wall time, and the per-epoch loss curves.
      * With a RunCheckpoint, the training state is saved after every epoch
        under `ckpt_key`. A model that already finished is loaded instead of
        retrained, and an interrupted one continues after its last saved epoch.
        wall_time_s then sums the time spent in every process.
      * lr / lr_schedule / lr_min / grad_clip / patience go to train_model (see
        its docstring). Their defaults are the original training.

    Real signature is train_model(model, train_loader, val_loader, config: Dict)
    returning (history, best_state) -- a config dict, not kwargs, and no `device`
    parameter (it reads the device off the model's parameters, so the model must be
    moved first). The best-val state_dict is returned, not loaded, so we restore it
    here to satisfy the contract. lambda_aux is correctly ignored for GNN-A:
    compute_loss() gates the aux term on `model.has_aux`.
    """
    import torch
    from torch_geometric.loader import DataLoader   # confirmed: gnn_models.py:44
    from gnn_models import train_model

    _seed_all(seed)

    # train_model does `device = next(model.parameters()).device` -- move first.
    model = model.to(device)

    if checkpoint is not None:
        done = checkpoint.load_done(ckpt_key)
        if done is not None:
            model.load_state_dict(done["best_state"])
            print(f"  [{_model_type(model):>3}] {ckpt_key} finished before the resume: "
                  "loaded its weights from the checkpoint")
            return model, done["train_info"]

    if hasattr(train_ds, "set_fresh_epoch"):
        # --fresh-train: a fresh_data.FreshTrainSource yields its own batches,
        # new shots every epoch (train_model tells it the epoch).
        train_loader = train_ds
    else:
        train_loader = DataLoader(train_ds, batch_size=hparam_batch_size(), shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=hparam_batch_size(), shuffle=False)

    config = {
        "epochs": epochs,
        "lambda_aux": lambda_aux,
        "patience": patience,       # default 10, train_model's own default
        "lr": lr,
        "lr_schedule": lr_schedule,
        "lr_min": lr_min,
        "grad_clip": grad_clip,
        "pos_weight": None,         # -> 1.0, the plain-BCE / LER-optimal choice
        "model_type": _model_type(model),   # required: used in train_model's logging
        "balanced_sampler": False,  # logging only; we shuffle at the natural prior
        # None -> unweighted aux CE, i.e. the original behaviour.
        "aux_class_weight": aux_class_weight,
    }
    t0 = time.perf_counter()
    prior_s = 0.0          # training time spent in earlier processes (resume)
    resumed_after = None
    if checkpoint is not None:
        state = checkpoint.load_progress(ckpt_key)
        if state is not None:
            config["resume_state"] = state
            prior_s = state["elapsed_s"]
            resumed_after = state["epoch"]
        config["on_epoch_end"] = lambda st: checkpoint.save_progress(
            ckpt_key, st, prior_s + time.perf_counter() - t0)
    history, best_state = train_model(model, train_loader, val_loader, config)
    wall_time_s = prior_s + time.perf_counter() - t0
    model.load_state_dict(best_state)
    train_info = {
        "epochs_run": len(history["val_loss"]),
        "best_epoch": history["best_epoch"],   # 1-based; 0 = initial weights
        "wall_time_s": wall_time_s,            # train_model only, not eval
        "n_train": len(train_ds),
        "val_loss": history["val_loss"],
        "train_loss": history["train_loss"],
        "optim": {"lr": lr, "lr_schedule": lr_schedule, "lr_min": lr_min,
                  "grad_clip": grad_clip, "patience": patience},
        "lr": history["lr"],                   # lr used in each epoch
    }
    for k in ("grad_norm_mean", "grad_norm_max", "clipped_frac"):
        if k in history:                       # only with grad_clip
            train_info[k] = history[k]
    if resumed_after is not None:
        train_info["resumed_after_epoch"] = resumed_after
    if checkpoint is not None:
        checkpoint.save_done(ckpt_key, best_state, train_info)
    return model, train_info


def predict_flips(model, dataset, device, return_prob=False):
    """Run the trained model over a dataset and return per-example predictions.

    CONTRACT:
      * Returns (y_pred, y_true) as int numpy arrays of shape (N,), aligned to
        `dataset` order. y_pred is the thresholded logical-flip prediction.
      * Computing predictions HERE (rather than trusting a repo evaluate()) keeps
        the harness in control of the metric and gives McNemar its per-example mask.

    Confirmed: forward(data) -> (flip_logit, aux_logits), aux None for GNN-A, so
    out[0] is right. Label field is `data.y` (long, shape (1,) per graph -> (B,)).
    `logit > 0` is exactly equivalent to the repo's `sigmoid(logit) > 0.5`.

    With return_prob=True, also returns sigmoid(logit) per example as float32 (the
    predictions are still thresholded on the logit, so they are unchanged).
    """
    import torch
    from torch_geometric.loader import DataLoader

    model = model.to(device)
    model.eval()
    loader = DataLoader(dataset, batch_size=hparam_batch_size(), shuffle=False)
    preds, trues, probs = [], [], []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            out = model(batch)
            logit = out[0] if isinstance(out, (tuple, list)) else out  # flip head first
            logit = logit.reshape(-1)
            preds.append((logit > 0).long().cpu().numpy())
            trues.append(batch.y.reshape(-1).long().cpu().numpy())
            if return_prob:
                probs.append(torch.sigmoid(logit.float()).cpu().numpy())
    pred = np.concatenate(preds).astype(int), np.concatenate(trues).astype(int)
    if return_prob:
        return (*pred, np.concatenate(probs).astype(np.float32))
    return pred


def link_gate_stats(model, dataset, device, max_graphs=20000):
    """Mean gate g_i of each GatedLinkGINE layer (--link-gate) over the nodes that
    receive link edges, on the first max_graphs graphs of `dataset`: over all such
    nodes, and over the fired ones only. Reporting only; never used for selection.
    Returns None for a model without link gates."""
    import torch
    from torch_geometric.loader import DataLoader
    from gnn_models import GatedLinkGCN, GatedLinkGINE

    convs = [c for c in model.backbone.convs
             if isinstance(c, (GatedLinkGINE, GatedLinkGCN))]
    if not convs:
        return None
    col = model.backbone.link_col
    model = model.to(device)
    model.eval()
    loader = DataLoader(dataset[:max_graphs], batch_size=hparam_batch_size(), shuffle=False)
    s_all = np.zeros(len(convs))
    s_fired = np.zeros(len(convs))
    n_all = n_fired = 0
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            model(batch)
            linked = torch.zeros(batch.num_nodes, dtype=torch.bool, device=batch.x.device)
            linked[batch.edge_index[1, batch.edge_attr[:, col] > 0.5]] = True
            fired = linked & (batch.x[:, 0] > 0.5)
            for i, c in enumerate(convs):
                g = c.last_gate.view(-1)
                s_all[i] += float(g[linked].sum())
                s_fired[i] += float(g[fired].sum())
            n_all += int(linked.sum())
            n_fired += int(fired.sum())
    return {"n_graphs": min(len(dataset), max_graphs),
            "mean_gate_linked_nodes": (s_all / max(n_all, 1)).round(4).tolist(),
            "mean_gate_fired_linked_nodes": (s_fired / max(n_fired, 1)).round(4).tolist()}


def hparam_batch_size():
    return 256  # matches build_loaders()' default in gnn_models.py

# --------------------------------------------------------------------------------------
# ADAPTER NOTES -- where the repo does not natively satisfy the contract above.
#
# 1. Dataset sampling was NOT reproducible. qec_zx_dataset.sample_tuples() accepts a
#    `seed` argument and never uses it; the shots come from the sampler built at
#    qec_zx_dataset.py:240 by `dem.compile_sampler()` with no seed. gnn_models'
#    build_loaders() sets torch/numpy seeds before calling it, but stim's sampler has
#    its own RNG and ignores both -- so every call drew different shots and the
#    per-seed "reproducible" runs in gnn_models were not reproducible. make_datasets()
#    above works around this by compiling a seeded sampler itself. The underlying bug
#    is still in qec_zx_dataset.py and affects anything else calling that pipeline.
#
# 2. Early stopping is on val loss, which for Raw/ZX INCLUDES the lambda*aux term
#    (gnn_models.compute_loss). The stopping objective therefore changes with lambda,
#    so runs at different lambda are not stopped on a common scale. Lambda selection
#    in this harness uses val LER, which is unaffected, but the per-run checkpoint
#    choice is not lambda-neutral. Changing it would require editing train_model.
# --------------------------------------------------------------------------------------

# ======================================================================================
# END ADAPTER SECTION.  Nothing below here is repo-dependent.
# ======================================================================================


def logical_error_rate(y_pred, y_true):
    """LER = fraction of shots where the predicted flip disagrees with truth."""
    y_pred = np.asarray(y_pred).astype(int)
    y_true = np.asarray(y_true).astype(int)
    return float(np.mean(y_pred != y_true))


def mcnemar(correct_a, correct_b):
    """Paired McNemar test. correct_a/correct_b are boolean arrays over the SAME
    test examples. Returns the 2x2 discordant counts and a two-sided p-value
    (exact binomial when scipy is present, normal approx otherwise)."""
    a = np.asarray(correct_a).astype(bool)
    b = np.asarray(correct_b).astype(bool)
    assert a.shape == b.shape, "McNemar requires aligned per-example results"
    b01 = int(np.sum(a & ~b))   # A right, B wrong
    b10 = int(np.sum(~a & b))   # A wrong, B right
    n = b01 + b10
    if n == 0:
        p = 1.0
    elif _HAVE_SCIPY:
        p = float(binomtest(min(b01, b10), n, 0.5, alternative="two-sided").pvalue)
    else:
        # continuity-corrected normal approximation
        stat = (abs(b01 - b10) - 1) ** 2 / n if n > 0 else 0.0
        # survival of chi-square with 1 dof = erfc(sqrt(stat/2))
        from math import erfc, sqrt
        p = float(erfc(sqrt(stat / 2.0)))
    return {"discordant_a_right_b_wrong": b01,
            "discordant_a_wrong_b_right": b10,
            "n_discordant": n,
            "p_value": p,
            "method": "exact_binomial" if _HAVE_SCIPY else "normal_approx"}


def provenance(config):
    """Everything needed to reproduce this run, written next to the results."""
    def git(*args):
        try:
            return subprocess.check_output(["git", *args], text=True,
                                           stderr=subprocess.DEVNULL).strip()
        except Exception:
            return None
    dirty = git("status", "--porcelain")
    commit = git("rev-parse", "HEAD")
    # git("...") returns None when git could not be run at all, and "" when the
    # tree is genuinely clean. Distinguish them: an unreachable git must NOT be
    # recorded as a clean tree.
    git_available = commit is not None and dirty is not None
    if not git_available:
        print("WARNING: git could not be reached from this process. This run's "
              "provenance CANNOT record the commit or whether the tree was dirty "
              "(both recorded as null). Do not trust this file for reproducibility.")
    versions = {"python": sys.version.split()[0], "numpy": np.__version__}
    for mod in ("torch", "torch_geometric", "stim", "pymatching"):
        try:
            versions[mod] = __import__(mod).__version__
        except Exception:
            versions[mod] = None
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_available": git_available,
        "git_commit": commit,
        "git_dirty": bool(dirty) if git_available else None,
        "git_dirty_files": (dirty.splitlines() if dirty else []) if git_available else None,
        "argv": sys.argv,
        "config": config,
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "library_versions": versions,
        "scipy_available_for_mcnemar": _HAVE_SCIPY,
    }


# --------------------------------------------------------------------------------------
# Per-epoch checkpointing. Every run saves its training state to
# <outdir>/checkpoint_<tag>/ after each epoch, so a crash loses at most the epoch in
# progress, and `--resume` continues from there. The directory is deleted once the
# final JSON is written, so a run that finishes leaves the same files as before.
#
# Contents of the directory:
#   partial.json      provenance at start, config, resumes, finished models (training
#                     record and val/test LER) and the model in progress (its curves)
#   progress_<key>.pt full training state of the model in progress (see
#                     gnn_models._training_state), rewritten after every epoch
#   done_<key>.pt     best weights and training record of each finished model
# <key> names one model: arm, model seed and lambda.
# --------------------------------------------------------------------------------------
# Config keys allowed to differ between a run and its resume.
_RESUME_FREE_KEYS = ("resume", "device", "outdir")
_TAG_DEFAULTS_OMITTED = {"conv": "gine"}


def checkpoint_tag(config):
    """Short hash of every config value that determines the run's results."""
    import hashlib
    key = {k: v for k, v in config.items() if k not in _RESUME_FREE_KEYS}
    # Options added after runs that may still be resumed: at their default they
    # leave the tag unchanged, so an older checkpoint is still found.
    for k, default in _TAG_DEFAULTS_OMITTED.items():
        if k in key and key[k] == default:
            del key[k]
    return hashlib.sha1(json.dumps(key, sort_keys=True).encode()).hexdigest()[:12]


def _replace_atomically(path, write):
    """write(tmp_path), then rename over `path`: a crash mid-write never leaves a
    truncated checkpoint, only the previous complete one."""
    import os
    tmp = path.with_name(path.name + ".tmp")
    write(tmp)
    os.replace(tmp, path)


class RunCheckpoint:
    def __init__(self, outdir, config, prov, resume):
        tag = checkpoint_tag(config)
        self.dir = Path(outdir) / f"checkpoint_{tag}"
        self.partial_path = self.dir / "partial.json"
        if resume:
            if not self.partial_path.exists():
                raise RuntimeError(
                    f"--resume: no checkpoint for this configuration at {self.dir}. "
                    "A resume must repeat the original command (only --device and "
                    "--outdir may change).")
            self.partial = json.loads(self.partial_path.read_text())
            start = self.partial["provenance_at_start"]["git_commit"]
            if start and prov["git_commit"] and start != prov["git_commit"]:
                raise RuntimeError(
                    f"--resume: the checkpoint was written at commit {start}, this "
                    f"process runs {prov['git_commit']}. Check out {start} to resume.")
            if not (start and prov["git_commit"]):
                print("WARNING: git commit unknown at the start or at this resume; "
                      "cannot check that the code is unchanged.")
            self.partial["resumes"].append({
                "timestamp_utc": prov["timestamp_utc"],
                "git_commit": prov["git_commit"], "git_dirty": prov["git_dirty"],
                "hostname": prov["hostname"]})
            print(f"[checkpoint] resuming from {self.dir} "
                  f"({len(self.partial['done'])} models finished)")
        else:
            if self.dir.exists():
                raise RuntimeError(
                    f"A checkpoint for this configuration already exists at {self.dir}. "
                    "Pass --resume to continue it, or delete the directory to start over.")
            self.dir.mkdir(parents=True)
            self.partial = {
                "status": "in progress: partial results, not a finished run",
                "tag": tag,
                "config": {k: v for k, v in config.items() if k not in _RESUME_FREE_KEYS},
                "provenance_at_start": prov, "resumes": [],
                "done": {}, "in_progress": None}
        self._write_partial()

    @staticmethod
    def model_key(kind, seed, lam):
        return f"{kind}_seed{seed}_lam{lam}"

    def _write_partial(self):
        text = json.dumps(self.partial, indent=2)
        _replace_atomically(self.partial_path, lambda p: p.write_text(text))

    def _save_pt(self, name, obj):
        import torch
        _replace_atomically(self.dir / name, lambda p: torch.save(obj, p))

    def _load_pt(self, name):
        import torch
        path = self.dir / name
        if not path.exists():
            return None
        # weights_only=False: the state holds the numpy RNG state and the history.
        return torch.load(path, map_location="cpu", weights_only=False)

    def load_done(self, key):
        return self._load_pt(f"done_{key}.pt")

    def load_progress(self, key):
        return self._load_pt(f"progress_{key}.pt")

    def save_progress(self, key, state, elapsed_s):
        self._save_pt(f"progress_{key}.pt", {**state, "elapsed_s": elapsed_s})
        h = state["history"]
        self.partial["in_progress"] = {
            "model": key, "epochs_done": state["epoch"],
            "best_epoch": h["best_epoch"], "elapsed_s": elapsed_s,
            "train_loss": h["train_loss"], "val_loss": h["val_loss"]}
        self._write_partial()

    def save_done(self, key, best_state, train_info):
        self._save_pt(f"done_{key}.pt", {"best_state": best_state,
                                         "train_info": train_info})
        (self.dir / f"progress_{key}.pt").unlink(missing_ok=True)
        self.partial["done"][key] = {"train": train_info}
        self.partial["in_progress"] = None
        self._write_partial()

    def record_eval(self, key, train_info, val_ler, test_ler):
        # Rebuilt in full: robust to a crash between save_done's two writes.
        self.partial["done"][key] = {"train": train_info, "val_ler": val_ler,
                                     "test_ler": test_ler}
        self._write_partial()

    def resume_record(self):
        """For the final JSON: None unless this run was resumed."""
        if not self.partial["resumes"]:
            return None
        return {"tag": self.partial["tag"],
                "provenance_at_start": self.partial["provenance_at_start"],
                "resumes": self.partial["resumes"]}

    def finish(self):
        import shutil
        shutil.rmtree(self.dir)


def run_arm(kind, d, p, shots, split_seed, model_seeds, lambdas, epochs, device,
            aux_data_qubits_only=False, aux_class_weight="none",
            train_shots=None, extra_train_seed=None,
            norm="none", readout="add-mean-max", checkpoint=None, big_test_ds=None,
            train_opts=None, head="linear", residual=False, depth=None,
            boundary="global", sublattice_types=False, fresh=None,
            zx_links="none", link_gate=False, conv="gine"):
    """Run one arm across all seeds, sweeping lambda per seed (Option A) and
    selecting best-by-validation. Returns the full grid plus the selected-lambda
    test results, and keeps the per-example correctness mask on the shared test set
    for McNemar (keyed by model_seed).

    aux_data_qubits_only / aux_class_weight apply IDENTICALLY to Raw and ZX (only
    their target field differs) and are no-ops for GNN-A, which has no aux head.
    Their defaults reproduce the original behaviour exactly.

    train_shots / extra_train_seed resize the train split only (see
    make_datasets); None keeps the base split.

    norm / readout / head / residual / depth configure the shared model
    (gnn_models) and apply IDENTICALLY to every arm. Their defaults are the
    original model.

    boundary / sublattice_types select a variant of the decoding graph
    (graph_variants.transform), applied IDENTICALLY to train, val, test and the
    big test set, for every arm. Defaults: the original graph, unchanged objects.
    big_test_ds must be passed in the DEFAULT graph; it is transformed here.

    zx_links ("none", "zx", "shuffled") adds the cross-sublattice fault links
    (graph_variants) to every graph; link_gate reads them through
    gnn_models.GatedLinkGINE instead of as ordinary GINEConv edges. Both apply
    IDENTICALLY to every arm. With the defaults neither enters graph_args or
    model_args, so the default run is the original one.

    conv ("gine", "gcn") picks the message-passing layer (gnn_models.GNNBackbone).
    "gcn" also passes the d/p matching-weight statistics the GCN layer needs to
    recover the raw edge weight. With the default, model_args is unchanged.

    train_opts: optimisation options passed to train() (lr, lr_schedule, lr_min,
    grad_clip, patience), applied IDENTICALLY to every arm; None or {} keeps
    train()'s defaults, the original training.

    checkpoint: a RunCheckpoint, passed through to train(). big_test_ds: optional
    extra test set; each seed's SELECTED model is also scored on it. Selection
    never looks at it.

    Returns (summary, test_correct, test_truth, big, saved), where big maps each
    seed to (correct_mask, y_true, eval_time_s, zero_fired_stats, prob) on
    big_test_ds ({} without one; prob = sigmoid of the flip logit, float32), and
    saved maps each seed to the selected model's {"selected_lambda", "state_dict"}
    (best-val weights, on CPU)."""
    import graph_variants
    data_args = dict(train_shots=train_shots, extra_train_seed=extra_train_seed)
    if link_gate and zx_links == "none":
        raise ValueError("link_gate needs zx_links 'zx' or 'shuffled'")
    graph_args = dict(boundary=boundary, sublattice_types=sublattice_types)
    if zx_links != "none":
        graph_args["zx_links"] = zx_links
    node_in, edge_in = graph_variants.feature_dims(sublattice_types, zx_links)
    model_args = dict(norm=norm, readout=readout, head=head, residual=residual,
                      num_layers=depth, node_in_dim=node_in, edge_in_dim=edge_in)
    if zx_links != "none":
        # is_link is always the LAST edge column (graph_variants.build_spec).
        model_args.update(link_gate=link_gate, link_col=edge_in - 1)
    if conv != "gine":
        from qec_zx_dataset import build_circuit
        w_mean, w_std = graph_variants._dem_weight_stats(build_circuit(d, p))
        model_args.update(conv=conv, w_mean=float(w_mean), w_std=float(w_std))

    def variant(ds):
        return graph_variants.transform(ds, d, p, **graph_args)

    if big_test_ds is not None:
        big_test_ds = variant(big_test_ds)
    # GNN-A has no aux head: its lambda grid is a single no-op point.
    arm_lambdas = [0.0] if kind == "A" else list(lambdas)

    grid = []            # every (seed, lambda) -> val/test metrics
    selected = []        # per seed: the best-by-val lambda and its TEST ler
    test_correct = {}    # seed -> boolean per-example correctness on shared test set
    test_truth = {}      # seed -> y_true on shared test set (sanity: identical across arms)
    big = {}             # seed -> (correct_mask, y_true, eval_time_s) on big_test_ds
    saved = {}           # seed -> selected model's weights (see Returns)

    num_qubits = _num_qubits_for(d)
    aux_qubits = _data_qubits_for(d) if aux_data_qubits_only else None

    # Class weights come from the TRAINING split only. The split is fixed by
    # split_seed, so they are identical across seeds -> compute once per arm.
    # Each arm weights its OWN target's class frequencies: same rule, applied to
    # each arm's own data, which is the fairness that matters here.
    # fresh = {"n_per_epoch", "seed_base"} with --fresh-train: every model of this
    # arm trains on the same seed schedule (new shots each epoch) instead of the
    # fixed training split. Val and test are unchanged.
    fresh_source = None
    if fresh is not None:
        from fresh_data import FreshTrainSource
        _, val0, _ = make_datasets(d, p, shots, split_seed, **data_args)
        fresh_source = FreshTrainSource(
            d, p, fresh["n_per_epoch"], fresh["seed_base"],
            template=variant([val0[0]])[0], batch_size=hparam_batch_size(),
            aux_key=AUX_KEY[kind] if kind != "A" else None, chunk=_FRESH_SHOT_CHUNK)

    aux_weights = aux_freq = None
    if kind != "A" and aux_class_weight != "none":
        if fresh_source is not None:
            # --fresh-train: from epoch 1's fresh shots, the first training data.
            aux_weights, aux_freq = aux_class_weights_from_counts(
                fresh_source.class_counts(1, aux_qubits))
        else:
            train_ds0, _, _ = make_datasets(d, p, shots, split_seed, **data_args)
            aux_weights, aux_freq = compute_aux_class_weights(
                train_ds0, AUX_KEY[kind], num_qubits, aux_qubits,
                scheme=aux_class_weight)
        print(f"[{kind}] aux class freq (I,X,Y,Z) = "
              f"{[round(f, 4) for f in aux_freq]} -> weights "
              f"{[round(w, 3) for w in aux_weights]}")

    for seed in model_seeds:
        # Split is fixed by split_seed, so the test set is identical across arms & seeds.
        train_ds, val_ds, test_ds = (variant(x) for x in
                                     make_datasets(d, p, shots, split_seed, **data_args))
        if fresh_source is not None:
            train_ds = fresh_source

        best = None  # (val_ler, lambda, test_ler, correct_mask, y_true, aux, model, zf)
        for lam in arm_lambdas:
            # Seed BEFORE building the model so `seed` controls the initial
            # weights too. Previously the model was constructed from whatever
            # RNG state the process happened to be in, so initial weights were
            # not reproducible from (seed, config). train() seeds again at its
            # start, so the RNG state entering the data loaders is unchanged.
            _seed_all(seed)
            model = build_model(kind, d=d, aux_qubits=aux_qubits, **model_args)
            n_params = sum(t.numel() for t in model.parameters())
            key = RunCheckpoint.model_key(kind, seed, lam)
            model, train_info = train(model, train_ds, val_ds, lambda_aux=lam,
                                      epochs=epochs, seed=seed, device=device,
                                      aux_class_weight=aux_weights,
                                      checkpoint=checkpoint, ckpt_key=key,
                                      **(train_opts or {}))

            # Selection metric: LER on VAL. Reported metric: LER on TEST.
            vp, vt = predict_flips(model, val_ds, device)
            val_ler = logical_error_rate(vp, vt)
            tp, tt = predict_flips(model, test_ds, device)
            test_ler = logical_error_rate(tp, tt)
            if checkpoint is not None:
                checkpoint.record_eval(key, train_info, val_ler, test_ler)

            grid.append({"seed": seed, "lambda": lam,
                         "val_ler": val_ler, "test_ler": test_ler,
                         "train": train_info})

            if best is None or val_ler < best[0]:
                # Aux diagnostics on TEST for this lambda: reporting only, never
                # used for selection (selection above is val LER).
                aux = aux_diagnostics(model, test_ds, device, num_qubits)
                best = (val_ler, lam, test_ler, (tp == tt), tt, aux, model,
                        zero_fired_stats(test_ds, tp, tt))

        val_ler, lam, test_ler, correct_mask, y_true, aux, best_model, zf = best
        # The selected model's best-val weights, for saving next to the JSON.
        saved[seed] = {"selected_lambda": lam,
                       "aux_qubits": (list(aux_qubits) if aux_qubits is not None
                                      and kind != "A" else None),
                       "state_dict": {k: v.detach().cpu().clone()
                                      for k, v in best_model.state_dict().items()}}
        if big_test_ds is not None:
            t0 = time.perf_counter()
            bp, bt, bprob = predict_flips(best_model, big_test_ds, device, return_prob=True)
            big[seed] = ((bp == bt), bt, time.perf_counter() - t0,
                         zero_fired_stats(big_test_ds, bp, bt), bprob)
        # test_wrong_idx: positions in the shared test split that this model got
        # wrong. Lets runs in separate processes (e.g. different train sizes) be
        # compared with a paired McNemar later.
        selected.append({"seed": seed, "selected_lambda": lam,
                         "val_ler": val_ler, "test_ler": test_ler,
                         "aux": aux,
                         "test_wrong_idx": np.flatnonzero(~correct_mask).tolist(),
                         "zero_fired_test": zf})
        if link_gate:
            # Reporting only, on the TEST split: how open each layer's gate is.
            selected[-1]["link_gate_test"] = link_gate_stats(best_model, test_ds, device)
            print(f"[{kind}] seed {seed} mean link gate per layer (linked nodes): "
                  f"{selected[-1]['link_gate_test']['mean_gate_linked_nodes']}")
        test_correct[seed] = correct_mask
        test_truth[seed] = y_true

    test_lers = np.array([s["test_ler"] for s in selected], dtype=float)
    summary = {
        "arm": kind,
        "test_ler_mean": float(np.mean(test_lers)),
        "test_ler_std": float(np.std(test_lers, ddof=1)) if len(test_lers) > 1 else 0.0,
        "n_seeds": len(test_lers),
        "selected_per_seed": selected,
        "lambda_grid": grid,
        # aux configuration actually used by this arm (None for GNN-A)
        "aux_slots": (len(aux_qubits) if aux_qubits is not None else num_qubits)
                     if kind != "A" else None,
        "aux_class_weights": aux_weights,
        "aux_class_freq_train": aux_freq,
        # backbone actually built for this arm (identical across seeds and lambdas)
        "model": {**model_args, "n_params": n_params},
        "graph": graph_args,
    }
    return summary, test_correct, test_truth, big, saved


_FIRED_COUNT_CACHE = {}


def zero_fired_stats(ds, pred, y_true):
    """Shots with no fired detector: how many, how many the model calls a flip,
    and how many truly flip (reporting only)."""
    key = id(ds)
    if key not in _FIRED_COUNT_CACHE or _FIRED_COUNT_CACHE[key][0] is not ds:
        counts = np.array([int(g.x[:, 0].sum()) for g in ds])
        _FIRED_COUNT_CACHE[key] = (ds, counts)
    zero = _FIRED_COUNT_CACHE[key][1] == 0
    return {"n": int(zero.sum()), "pred_flip": int(np.asarray(pred)[zero].sum()),
            "true_flip": int(np.asarray(y_true)[zero].sum())}

# Paired McNemar tests reported per run: (results key, arm a, arm b), b = None = MWPM.
_PAIRS = [("mcnemar_zx_vs_raw", "ZX", "Raw"),
          ("mcnemar_zx_vs_mwpm", "ZX", None),
          ("mcnemar_a_vs_mwpm", "A", None)]


def paired_mcnemar(arms, seeds, correctness, mwpm_correct, label=""):
    """McNemar per seed (primary = first seed) for each pair whose arms were run,
    on one shared test set. correctness: arm -> {seed -> mask}."""
    out = {}
    primary = str(seeds[0])
    for key, a, b in _PAIRS:
        if a not in arms or (b is not None and b not in arms):
            continue
        out[key] = {}
        for seed in seeds:
            out[key][str(seed)] = mcnemar(
                correctness[a][seed],
                mwpm_correct if b is None else correctness[b][seed])
        out[key]["_primary_seed"] = primary
        print(f"[McNemar {a} vs {b or 'MWPM'}{label}, seed {primary}] "
              f"p = {out[key][primary]['p_value']:.4g}")
    return out


def mwpm_on_test(d, p, test_ds):
    """Decode the shared test split with MWPM. Deterministic, so computed once per run."""
    import pymatching
    from qec_zx_dataset import build_circuit

    circ = build_circuit(d, p)
    dem = circ.detector_error_model(decompose_errors=True)
    matching = pymatching.Matching.from_detector_error_model(dem)

    # Nodes 0..num_detectors-1 are detectors, then the boundary node(s) (x[:, 4]
    # = 1; one in the default graph, several with --boundary per-round).
    # Column 0 of x is the 'fired' bit, so this rebuilds each shot's syndrome.
    dets = np.stack([g.x[g.x[:, 4] == 0, 0].numpy() for g in test_ds]).astype(np.uint8)
    assert dets.shape[1] == circ.num_detectors, "syndrome length mismatch"
    y_true = np.array([int(g.y.item()) for g in test_ds])

    pred = matching.decode_batch(dets)[:, 0].astype(int)
    ler = float(np.mean(pred != y_true))
    return ler, (pred == y_true), y_true


def correlated_matching_on_test(d, p, test_ds):
    """Decode a test set with PyMatching's two-pass correlated matching.

    Set-up per PyMatching 2.4.0 (checked against its source and docstrings): the
    DEM must be the DECOMPOSED one, the same as plain MWPM above, because
    correlated matching reads each hyperedge's decomposition into graphlike parts
    (the '^' separators). enable_correlations=True is required both when the
    Matching is built and when decoding (decoding with it alone raises). Algorithm:
    Fowler, arXiv:1310.0863. Deterministic.

    Returns (ler, correct_mask, y_true, decode_time_s).
    """
    import pymatching
    from qec_zx_dataset import build_circuit

    circ = build_circuit(d, p)
    dem = circ.detector_error_model(decompose_errors=True)
    matching = pymatching.Matching.from_detector_error_model(dem, enable_correlations=True)
    dets = np.stack([g.x[g.x[:, 4] == 0, 0].numpy() for g in test_ds]).astype(np.uint8)
    assert dets.shape[1] == circ.num_detectors, "syndrome length mismatch"
    y_true = np.array([int(g.y.item()) for g in test_ds])
    t0 = time.perf_counter()
    pred = matching.decode_batch(dets, enable_correlations=True)[:, 0].astype(int)
    decode_s = time.perf_counter() - t0
    return float(np.mean(pred != y_true)), (pred == y_true), y_true, decode_s


def decoder_block(ler, correct, n_test=None, decode_time_s=None):
    """JSON record of a non-learned decoder on one test set."""
    wrong = np.flatnonzero(~np.asarray(correct, dtype=bool))
    out = {"test_ler": ler}
    if n_test is not None:
        out["n_test"] = n_test
    out.update({"n_errors": int(wrong.size), "test_wrong_idx": wrong.tolist()})
    if decode_time_s is not None:
        out["decode_time_s"] = decode_time_s
    return out


def paired_mcnemar_vs_reference(arms, seeds, correctness, ref_correct, ref_name,
                                label=""):
    """McNemar per seed of EVERY arm run against one reference decoder, keyed
    mcnemar_<arm>_vs_<ref_name> (a = the arm, b = the reference)."""
    out = {}
    primary = str(seeds[0])
    for a in arms:
        key = f"mcnemar_{a.lower()}_vs_{ref_name}"
        out[key] = {str(seed): mcnemar(correctness[a][seed], ref_correct) for seed in seeds}
        out[key]["_primary_seed"] = primary
        print(f"[McNemar {a} vs {ref_name}{label}, seed {primary}] "
              f"p = {out[key][primary]['p_value']:.4g}")
    return out


def save_run_models(outpath, saved, results, big_probs=None, big_y_true=None):
    """Write the selected models and their big-test probabilities next to the JSON.

      <run>_weights/<arm>_seed<seed>.pt   best-val state_dict of the model each seed
                                          selected, with what is needed to rebuild it
                                          (arm, seed, lambda, backbone and graph args,
                                          aux_qubits): build_model(arm, d=d,
                                          aux_qubits=..., **model minus n_params)
      <run>_bigtest_probs.npz             only with a big test: one float32 array of
                                          sigmoid(flip logit) per "<arm>_seed<seed>",
                                          y_true, and a JSON header (meta)
    Called before the checkpoint is deleted, so nothing is lost if it fails.
    """
    import torch
    outpath = Path(outpath)
    cfg = results["provenance"]["config"]
    wdir = outpath.with_name(outpath.stem + "_weights")
    wdir.mkdir()
    sizes = {}
    for kind, per_seed in saved.items():
        arm = results["arms"][kind]
        for seed, rec in per_seed.items():
            f = wdir / f"{kind}_seed{seed}.pt"
            torch.save({"arm": kind, "seed": seed, "d": cfg["d"], "p": cfg["p"],
                        "selected_lambda": rec["selected_lambda"],
                        "model": arm["model"], "graph": arm["graph"],
                        "aux_slots": arm["aux_slots"], "aux_qubits": rec["aux_qubits"],
                        "run_json": outpath.name,
                        "git_commit": results["provenance"]["git_commit"],
                        "state_dict": rec["state_dict"]}, f)
            sizes[f.name] = f.stat().st_size
    print(f"[saved] {len(sizes)} models to {wdir} "
          f"({sum(sizes.values()) / 1e6:.2f} MB)")
    if big_probs:
        f = outpath.with_name(outpath.stem + "_bigtest_probs.npz")
        bt = results["big_test"]
        meta = {"run_json": outpath.name, "n_test": bt["n_test"], "seed": bt["seed"],
                "eval_set_sha256": bt.get("eval_set", {}).get("sha256"),
                "keys": sorted(big_probs), "prob": "sigmoid(flip logit), float32; "
                "the prediction is prob > 0.5 (logit > 0)"}
        np.savez_compressed(f, y_true=np.asarray(big_y_true, dtype=np.uint8),
                            meta=np.array(json.dumps(meta)), **big_probs)
        print(f"[saved] big-test probabilities to {f} ({f.stat().st_size / 1e6:.2f} MB)")


def main():
    ap = argparse.ArgumentParser(description="Fair, provenance-recording GNN decoder runner (Option A).")
    ap.add_argument("--d", type=int, required=True)
    ap.add_argument("--p", type=float, required=True)
    ap.add_argument("--shots", type=int, default=50000)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--split-seed", type=int, default=12345,
                    help="Fixes the train/val/test split; independent of model seeds.")
    ap.add_argument("--lambdas", type=float, nargs="+", default=[0.01, 0.05, 0.1, 0.5, 1.0])
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--outdir", default="results")
    # ---- aux-head options. Defaults reproduce the ORIGINAL behaviour exactly. ----
    ap.add_argument("--aux-data-qubits-only", action="store_true",
                    help="restrict the aux head to DATA qubits (d*d slots) instead "
                         "of every qubit index. Applies to Raw and ZX identically; "
                         "no-op for GNN-A. Default: off (all slots, as before).")
    ap.add_argument("--aux-class-weight", choices=["none", "inv-freq"],
                    default="none",
                    help="per-Pauli weighting of the aux cross-entropy, computed "
                         "from the TRAINING split only. 'inv-freq' stops the head "
                         "collapsing to predicting identity everywhere. "
                         "Default: none (unweighted, as before).")
    # ---- run-shape options. Defaults reproduce the ORIGINAL behaviour exactly. ----
    ap.add_argument("--arms", nargs="+", choices=["A", "Raw", "ZX"],
                    default=["A", "Raw", "ZX"],
                    help="which arms to train. McNemar tests run only for the pairs "
                         "present. Default: all three, as before.")
    ap.add_argument("--train-shots", type=int, default=None,
                    help="resize the TRAIN split to this many shots; val and test "
                         "stay the --shots / --split-seed split, unchanged. Up to the "
                         "base train size it takes the first N base train shots; "
                         "beyond it, adds fresh shots from --extra-train-seed. Train "
                         "sets are nested across N. Default: the base split, as before.")
    ap.add_argument("--extra-train-seed", type=int, default=None,
                    help="sampler seed for train shots beyond the base split. Must "
                         "differ from --split-seed. Default: split seed + 1.")
    ap.add_argument("--expect-mwpm-errors", type=int, default=None,
                    help="stop before training unless MWPM makes exactly this many "
                         "errors on the test split: a fingerprint that the test set "
                         "is the expected one. Default: no check.")
    # ---- backbone options (all arms). Defaults reproduce the ORIGINAL backbone. ----
    from gnn_models import CONV_CHOICES, HEAD_CHOICES, NORM_CHOICES, READOUT_CHOICES
    from graph_variants import BOUNDARY_CHOICES, ZX_LINK_CHOICES
    ap.add_argument("--norm", choices=NORM_CHOICES, default="none",
                    help="normalization after each GINEConv: 'layer' = LayerNorm "
                         "before the ReLU. Applies to every arm. Default: none, as before.")
    ap.add_argument("--readout", choices=READOUT_CHOICES, default="add-mean-max",
                    help="graph pooling: 'mean-max' drops the add pool, which on this "
                         "fixed-size graph is num_nodes x the mean pool; 'fired' pools "
                         "(mean, max) over fired detectors only, with a learned vector "
                         "for shots with none. Applies to every arm. Default: "
                         "add-mean-max, as before.")
    ap.add_argument("--head", choices=HEAD_CHOICES, default="linear",
                    help="flip head: 'mlp' = out_dim -> 128 -> 64 -> 1 with ReLU (the aux "
                         "head stays linear). Applies to every arm. Default: linear, as before.")
    ap.add_argument("--residual", action="store_true",
                    help="residual message passing, x = x + relu(norm(conv(x))). "
                         "Applies to every arm. Default: off, as before.")
    ap.add_argument("--depth", type=int, default=None,
                    help="number of GINEConv layers. Default: 4 (gnn_models.NUM_MP_LAYERS), "
                         "as before.")
    # ---- graph variants (all arms). Defaults reproduce the ORIGINAL graph. ----
    ap.add_argument("--sublattice-types", action="store_true",
                    help="add a node feature marking the label-carrying detector "
                         "sublattice and an edge feature marking its boundary edges "
                         "(graph_variants). Applies to every arm. Default: off, as before.")
    ap.add_argument("--boundary", choices=BOUNDARY_CHOICES, default="global",
                    help="'per-round' replaces the single boundary node by one per "
                         "detector round (graph_variants). Applies to every arm. "
                         "Default: global, as before.")
    ap.add_argument("--zx-links", choices=ZX_LINK_CHOICES, default="none",
                    help="'zx' adds one edge per cross-sublattice detector pair that a "
                         "single fault of the non-decomposed DEM flips together (the "
                         "links decompose_errors cuts); 'shuffled' is its control, the "
                         "same number of links moved to non-partner detectors at the "
                         "same time gap (graph_variants). Applies to every arm. "
                         "Default: none, as before.")
    ap.add_argument("--conv", choices=CONV_CHOICES, default="gine",
                    help="message-passing layer: 'gcn' = GCNConv with the matching "
                         "weight -log(p/(1-p)) as its only edge input (no dx/dy/dt, "
                         "boundary or observable features). Everything else (residual, "
                         "norm, ZX links and gate, pooling, head) is unchanged. "
                         "Default: gine, as before.")
    ap.add_argument("--link-gate", action="store_true",
                    help="read the --zx-links edges through a learned per-node gate "
                         "(gnn_models.GatedLinkGINE) instead of as ordinary edges. "
                         "Needs --zx-links zx or shuffled. Default: off.")
    # ---- resume and extra evaluation. Defaults reproduce the ORIGINAL results. ----
    ap.add_argument("--resume", action="store_true",
                    help="continue an interrupted run from its per-epoch checkpoint "
                         "in --outdir. Repeat the original command exactly (only "
                         "--device and --outdir may change) and add --resume.")
    ap.add_argument("--big-test-shots", type=int, default=None,
                    help="also score each arm's selected model and MWPM on this many "
                         "fresh test shots from --big-test-seed, reported under "
                         "'big_test'. The 7,500-shot test split stays the primary one "
                         "and is unchanged. Default: off.")
    ap.add_argument("--big-test-seed", type=int, default=None,
                    help="sampler seed for the big test set. Must differ from "
                         "--split-seed and the extra-train seed. Default: split seed + 2.")
    # ---- optimisation (all arms). Defaults reproduce the ORIGINAL training. ----
    ap.add_argument("--lr", type=float, default=1e-3,
                    help="Adam learning rate (the peak lr with --lr-schedule cosine). "
                         "Default: 1e-3, as before.")
    ap.add_argument("--lr-schedule", choices=["constant", "cosine"], default="constant",
                    help="'cosine' decays the lr from --lr to --lr-min over --epochs, "
                         "stepped once per epoch. Default: constant, as before.")
    ap.add_argument("--lr-min", type=float, default=1e-5,
                    help="final lr of the cosine schedule (unused with constant). "
                         "Default: 1e-5.")
    ap.add_argument("--grad-clip", type=float, default=None,
                    help="clip the global gradient norm to this value before each "
                         "optimizer step; records per-epoch grad-norm statistics. "
                         "Default: no clipping, as before.")
    ap.add_argument("--patience", type=int, default=10,
                    help="early-stopping patience in epochs (val loss). With a cosine "
                         "schedule, set it high enough that the low-lr phase is "
                         "reached. Default: 10, as before.")
    # ---- evaluation and outputs (results above are unchanged by these). ----
    ap.add_argument("--eval-set", default=None,
                    help="score the big test on a stored eval set (.npz from "
                         "export_eval_set.py) instead of sampling it here. Replaces "
                         "--big-test-shots / --big-test-seed. The file is verified on "
                         "load: plain MWPM must reproduce its stored error count. "
                         "Default: off.")
    ap.add_argument("--fresh-train", action="store_true",
                    help="train on NEW shots every epoch: epoch e draws --train-shots "
                         "shots from a sampler seeded with base + e (see "
                         "--fresh-train-seed). Val and test are unchanged. The seed "
                         "schedule is recorded in provenance.fresh_train. Requires "
                         "--train-shots. Default: off (one fixed training split).")
    ap.add_argument("--fresh-train-seed", type=int, default=None,
                    help="base of the --fresh-train seed schedule (epoch e uses base + "
                         "e). Must keep every epoch's seed clear of the split, "
                         "extra-train, big-test and eval-set seeds. Default: "
                         "1,000,000 + 1000 * split seed.")
    ap.add_argument("--no-save-models", action="store_true",
                    help="do not write the selected models' best-val weights "
                         "(<run>_weights/) and big-test probabilities "
                         "(<run>_bigtest_probs.npz) next to the JSON. Default: write them.")
    args = ap.parse_args()
    if args.lr <= 0:
        ap.error("--lr must be > 0")
    if args.lr_schedule == "cosine" and not 0 <= args.lr_min <= args.lr:
        ap.error("--lr-min must satisfy 0 <= --lr-min <= --lr")
    if args.grad_clip is not None and args.grad_clip <= 0:
        ap.error("--grad-clip must be > 0")
    if args.patience < 1:
        ap.error("--patience must be >= 1")
    if args.depth is not None and args.depth < 1:
        ap.error("--depth must be >= 1")
    if args.link_gate and args.zx_links == "none":
        ap.error("--link-gate needs --zx-links zx or shuffled")
    train_opts = dict(lr=args.lr, lr_schedule=args.lr_schedule, lr_min=args.lr_min,
                      grad_clip=args.grad_clip, patience=args.patience)
    arch_args = dict(norm=args.norm, readout=args.readout, head=args.head,
                     residual=args.residual, depth=args.depth, boundary=args.boundary,
                     sublattice_types=args.sublattice_types,
                     zx_links=args.zx_links, link_gate=args.link_gate, conv=args.conv)
    if args.extra_train_seed is not None and args.train_shots is None:
        ap.error("--extra-train-seed only applies with --train-shots")
    big_seed = None
    if args.eval_set is not None:
        if args.big_test_shots is not None or args.big_test_seed is not None:
            ap.error("--eval-set replaces --big-test-shots / --big-test-seed: "
                     "give one or the other")
        if not Path(args.eval_set).is_file():
            ap.error(f"--eval-set: no such file {args.eval_set}")
    if args.big_test_seed is not None and args.big_test_shots is None:
        ap.error("--big-test-seed only applies with --big-test-shots")
    if args.big_test_shots is not None:
        if args.big_test_shots < 1:
            ap.error("--big-test-shots must be >= 1")
        big_seed = resolve_big_test_seed(args.split_seed, args.big_test_seed)
        extra_seed = resolve_extra_train_seed(args.split_seed, args.extra_train_seed)
        if big_seed in (args.split_seed, extra_seed):
            ap.error(f"--big-test-seed {big_seed} must differ from the split seed "
                     f"({args.split_seed}) and the extra-train seed ({extra_seed}): "
                     "the big test set would repeat train or test shots.")
    fresh = None
    if args.fresh_train_seed is not None and not args.fresh_train:
        ap.error("--fresh-train-seed only applies with --fresh-train")
    if args.fresh_train:
        from fresh_data import fresh_seed_schedule, resolve_fresh_seed_base
        if args.train_shots is None or args.train_shots < 1:
            ap.error("--fresh-train needs --train-shots N (shots per epoch)")
        if args.extra_train_seed is not None:
            ap.error("--extra-train-seed does not apply with --fresh-train, which has "
                     "its own seed schedule (--fresh-train-seed)")
        fresh_base = resolve_fresh_seed_base(args.split_seed, args.fresh_train_seed)
        schedule = fresh_seed_schedule(fresh_base, args.epochs)
        reserved = {args.split_seed: "split",
                    resolve_extra_train_seed(args.split_seed, None): "extra-train"}
        if big_seed is not None:
            reserved[big_seed] = "big-test"
        clash = sorted(set(schedule) & set(reserved))
        if clash:
            ap.error(f"--fresh-train seed schedule {schedule[0]}..{schedule[-1]} "
                     f"includes the {reserved[clash[0]]} seed {clash[0]}; choose "
                     "another --fresh-train-seed")
        fresh = {"n_per_epoch": args.train_shots, "seed_base": fresh_base}
    arms = [k for k in ("A", "Raw", "ZX") if k in args.arms]   # canonical order
    # With --fresh-train the fixed split is only used for val and test (identical
    # objects either way), so the large fixed training set is never built.
    data_args = dict(train_shots=None if fresh else args.train_shots,
                     extra_train_seed=args.extra_train_seed)

    config = vars(args).copy()
    prov = provenance(config)
    if fresh is not None:
        prov["fresh_train"] = {
            "shots_per_epoch": args.train_shots, "seed_base": fresh_base,
            "seed_rule": "epoch e (1-based) uses sampler seed seed_base + e",
            "seeds_per_epoch": schedule,
            "sampling": "dem.compile_sampler(seed) on the non-decomposed DEM, "
                        f"sample() calls of {_FRESH_SHOT_CHUNK} shots, the same draw "
                        "as _fresh_shots(d, p, shots_per_epoch, seed)",
            "order": "sample order, no shuffling (fresh shots are i.i.d.)",
            "same_schedule_for": "every arm, model seed and lambda",
            "aux_class_weights_from": "epoch 1's shots",
            "reproducibility": "stim's seeded sampling is platform-dependent: "
                               "reproducible on the same kind of machine",
        }

    results = {"provenance": prov, "arms": {}}

    # MWPM on the SAME test shots as the GNNs. No training, no seeds: computed once,
    # BEFORE training so a wrong test set (--expect-mwpm-errors) fails fast. It uses
    # no torch or numpy global RNG, and every model is seeded right before it is
    # built, so running it first does not change any GNN result.
    train_ds, val_ds, test_ds = make_datasets(args.d, args.p, args.shots,
                                              args.split_seed, **data_args)
    mwpm_ler, mwpm_correct, mwpm_truth = mwpm_on_test(args.d, args.p, test_ds)
    mwpm_wrong = np.flatnonzero(~mwpm_correct)
    results["mwpm"] = {"test_ler": mwpm_ler, "n_test": len(test_ds),
                       "n_errors": int(mwpm_wrong.size),
                       "test_wrong_idx": mwpm_wrong.tolist()}
    print(f"[MWPM] test LER = {mwpm_ler:.4f} ({mwpm_wrong.size} errors) on "
          f"{len(test_ds)} test shots")
    if (args.expect_mwpm_errors is not None
            and mwpm_wrong.size != args.expect_mwpm_errors):
        raise RuntimeError(
            f"MWPM made {mwpm_wrong.size} errors on the test split, expected "
            f"{args.expect_mwpm_errors}. This is not the expected test set (seeded "
            "stim sampling can differ between machines). Stopping before training.")

    # Correlated matching on the same test shots: a second, stronger non-learned
    # baseline. Like MWPM it uses no torch or numpy global RNG.
    corr_ler, corr_correct, corr_truth, corr_s = correlated_matching_on_test(
        args.d, args.p, test_ds)
    assert np.array_equal(corr_truth, mwpm_truth)
    results["correlated_matching"] = decoder_block(corr_ler, corr_correct, len(test_ds),
                                                   corr_s)
    print(f"[correlated matching] test LER = {corr_ler:.4f} "
          f"({results['correlated_matching']['n_errors']} errors) on {len(test_ds)} "
          f"test shots")

    n_base_train = len(make_datasets(args.d, args.p, args.shots, args.split_seed)[0])
    results["splits"] = {
        "n_train": len(train_ds), "n_val": len(val_ds), "n_test": len(test_ds),
        "n_train_base": min(len(train_ds), n_base_train),
        "n_train_extra": max(0, len(train_ds) - n_base_train),
        "extra_train_seed": (None if args.train_shots is None else
                             resolve_extra_train_seed(args.split_seed,
                                                      args.extra_train_seed)),
    }
    if fresh is not None:
        # No fixed training split: train_ds above is only the base pool's unused
        # train part. Every epoch trains on shots_per_epoch fresh shots instead.
        results["splits"] = {
            "n_train": args.train_shots, "n_val": len(val_ds), "n_test": len(test_ds),
            "n_train_base": 0, "n_train_extra": 0, "extra_train_seed": None,
            "fresh_train_per_epoch": args.train_shots}
        print(f"[splits] train: {args.train_shots} fresh shots per epoch (seeds "
              f"{schedule[0]}..{schedule[-1]}), val {len(val_ds)}, test {len(test_ds)}")
    else:
        print(f"[splits] train {len(train_ds)} (base {results['splits']['n_train_base']}"
              f" + extra {results['splits']['n_train_extra']}), val {len(val_ds)}, "
              f"test {len(test_ds)}")

    # Big test set: fresh shots from their own sampler seed, never used for training,
    # selection or early stopping. Built and decoded by MWPM before training, so a
    # memory problem shows up before hours of training rather than after.
    big_ds = None
    eval_set_record = None
    if args.eval_set is not None:
        t0 = time.perf_counter()
        big_ds, es_meta, es_sha, es_checks = read_eval_set(args.eval_set, args.d, args.p)
        gen_s = time.perf_counter() - t0
        big_seed = es_meta["seed"]
        extra_seed = resolve_extra_train_seed(args.split_seed, args.extra_train_seed)
        if big_seed in (args.split_seed, extra_seed):
            raise RuntimeError(
                f"--eval-set was sampled with seed {big_seed}, which equals the split "
                f"seed ({args.split_seed}) or the extra-train seed ({extra_seed}): it "
                "would repeat train or test shots.")
        if fresh is not None and big_seed in schedule:
            raise RuntimeError(
                f"--eval-set was sampled with seed {big_seed}, which is in the "
                f"--fresh-train seed schedule {schedule[0]}..{schedule[-1]}: training "
                "would include the eval shots. Choose another --fresh-train-seed.")
        eval_set_record = {"path": str(args.eval_set), "sha256": es_sha,
                           "checks": es_checks, "meta": es_meta}
        print(f"[eval set] loaded {len(big_ds)} shots (seed {big_seed}) from "
              f"{args.eval_set}; MWPM check passed ({es_meta['mwpm_n_errors']} errors)")
    elif args.big_test_shots is not None:
        t0 = time.perf_counter()
        big_ds = _fresh_shots(args.d, args.p, args.big_test_shots, big_seed)
        gen_s = time.perf_counter() - t0
    if big_ds is not None:
        t0 = time.perf_counter()
        big_mwpm_ler, big_mwpm_correct, big_mwpm_truth = mwpm_on_test(
            args.d, args.p, big_ds)
        big_mwpm_s = time.perf_counter() - t0
        big_mwpm_wrong = np.flatnonzero(~big_mwpm_correct)
        print(f"[big test] {len(big_ds)} shots from seed {big_seed}, built in "
              f"{gen_s:.1f} s. MWPM LER = {big_mwpm_ler:.5f} "
              f"({big_mwpm_wrong.size} errors), decoded in {big_mwpm_s:.1f} s")
        big_corr_ler, big_corr_correct, big_corr_truth, big_corr_s = \
            correlated_matching_on_test(args.d, args.p, big_ds)
        assert np.array_equal(big_corr_truth, big_mwpm_truth)
        print(f"[big test] correlated matching LER = {big_corr_ler:.5f} "
              f"({int((~big_corr_correct).sum())} errors), decoded in {big_corr_s:.1f} s")

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    checkpoint = RunCheckpoint(outdir, config, prov, args.resume)

    correctness = {}  # arm -> {seed -> mask}
    truths = {}       # arm -> {seed -> y_true}
    big = {}          # arm -> {seed -> (mask, y_true, eval_time_s, zero_fired, prob)} on big test
    saved = {}        # arm -> {seed -> selected model's weights}
    for kind in arms:
        summary, test_correct, test_truth, big[kind], saved[kind] = run_arm(
            kind, args.d, args.p, args.shots, args.split_seed,
            args.seeds, args.lambdas, args.epochs, args.device,
            aux_data_qubits_only=args.aux_data_qubits_only,
            aux_class_weight=args.aux_class_weight, **data_args, **arch_args,
            checkpoint=checkpoint, big_test_ds=big_ds, train_opts=train_opts,
            fresh=fresh)
        results["arms"][kind] = summary
        correctness[kind] = test_correct
        truths[kind] = test_truth
        print(f"[{kind}] test LER = {summary['test_ler_mean']:.4f} "
              f"+/- {summary['test_ler_std']:.4f} over {summary['n_seeds']} seeds")
        aux0 = summary["selected_per_seed"][0].get("aux")
        if aux0 is not None:
            print(f"[{kind}] aux head: non-identity acc = "
                  f"{aux0['aux_acc_nonidentity']:.4f}  predicts 'I' for "
                  f"{aux0['frac_pred_identity']:.3f} of {aux0['aux_slots']} slots"
                  f"  -> {'COLLAPSED' if aux0['collapsed_to_identity'] else 'alive'}")

    # Sanity: every arm, at every seed, must have seen MWPM's test set (hence each
    # other's) for the paired McNemar tests to be valid.
    for kind in arms:
        for seed in args.seeds:
            if not np.array_equal(truths[kind][seed], mwpm_truth):
                raise RuntimeError(
                    f"Test set of {kind} at seed {seed} differs from MWPM's. The split "
                    "is not independent of model seed -- McNemar would be invalid.")

    # McNemar per seed on the shared test set (primary = first seed), for each
    # pair whose arms were run.
    results.update(paired_mcnemar(arms, args.seeds, correctness, mwpm_correct))
    results.update(paired_mcnemar_vs_reference(arms, args.seeds, correctness,
                                               corr_correct, "corr"))

    # Big test set: secondary, reported separately; the primary results above are
    # computed exactly as without it.
    if big_ds is not None:
        bt = {"n_test": len(big_ds), "seed": big_seed, "build_time_s": gen_s,
              "mwpm": {"test_ler": big_mwpm_ler, "n_errors": int(big_mwpm_wrong.size),
                       "test_wrong_idx": big_mwpm_wrong.tolist(),
                       "decode_time_s": big_mwpm_s},
              "arms": {}}
        bt["correlated_matching"] = decoder_block(big_corr_ler, big_corr_correct,
                                                  decode_time_s=big_corr_s)
        if eval_set_record is not None:
            bt["eval_set"] = eval_set_record
        big_correct = {}
        big_probs = {}    # "<arm>_seed<seed>" -> float32 probabilities
        for kind in arms:
            bt["arms"][kind] = {}
            big_correct[kind] = {}
            for seed in args.seeds:
                mask, y_true, eval_s, zf, prob = big[kind][seed]
                big_probs[f"{kind}_seed{seed}"] = prob
                if not np.array_equal(y_true, big_mwpm_truth):
                    raise RuntimeError(f"Big test set of {kind} at seed {seed} differs "
                                       "from MWPM's.")
                wrong = np.flatnonzero(~mask)
                bt["arms"][kind][str(seed)] = {
                    "test_ler": float(np.mean(~mask)), "n_errors": int(wrong.size),
                    "test_wrong_idx": wrong.tolist(), "eval_time_s": eval_s,
                    "zero_fired": zf}
                big_correct[kind][seed] = mask
            first = bt["arms"][kind][str(args.seeds[0])]
            print(f"[big test] [{kind}] LER = {first['test_ler']:.5f} "
                  f"({first['n_errors']} errors), seed {args.seeds[0]}")
        bt.update(paired_mcnemar(arms, args.seeds, big_correct, big_mwpm_correct,
                                 label=", big test"))
        bt.update(paired_mcnemar_vs_reference(arms, args.seeds, big_correct,
                                              big_corr_correct, "corr",
                                              label=", big test"))
        results["big_test"] = bt

    resumed = checkpoint.resume_record()
    if resumed is not None:
        results["checkpoint"] = resumed

    # Write ONE timestamped, provenance-carrying artifact. Never overwrites.
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    outpath = outdir / f"run_{stamp}_d{args.d}_p{args.p}.json"
    outpath.write_text(json.dumps(results, indent=2))
    print(f"\nWrote {outpath}")
    if not args.no_save_models:
        save_run_models(outpath, saved, results,
                        big_probs if big_ds is not None else None,
                        big_mwpm_truth if big_ds is not None else None)
    # Only now is the checkpoint redundant: the JSON holds everything it did.
    checkpoint.finish()
    print("This file is now the source of truth: it carries its own git commit, "
          "config, seeds, and library versions. The number cannot exist without them.")


if __name__ == "__main__":
    main()
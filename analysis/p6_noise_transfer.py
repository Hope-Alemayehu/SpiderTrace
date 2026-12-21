"""The final d=5 model at other noise levels, without retraining (NT1, CPU only).

    python analysis/p6_noise_transfer.py

Pre-stated in results/LOG.md ("Phase 3, NT1 pre-stated") before any test set at
another p was sampled or decoded.

The 3 final runs (S15, 180 epochs, trained at p=0.003) are run on 200,000-shot d=5
test sets at p=0.002 and p=0.004 (export_eval_set.py, sampler seed 12347). MWPM and
correlated matching get the DEM at the test p. The GNN gets the graph built at the
test p (primary) and, as a secondary check, the p=0.003 graph it was trained on.
The graph is static per (d, p) and only the fired bits change per shot
(graph_variants.transform), so shots are built straight from the detector bits.

First, the same code is run on the stored p=0.003 set and must reproduce each run's
stored big-test wrong shots exactly; otherwise the script stops.

Writes analysis/phase3_results/p6_noise_transfer.json.
"""
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import pymatching  # noqa: E402
import torch  # noqa: E402
from torch_geometric.data import Batch, Data  # noqa: E402

import graph_variants as gv  # noqa: E402
import qec_run  # noqa: E402
from qec_zx_dataset import build_circuit  # noqa: E402

D = 5
P_TRAIN = 0.003
P_TEST = [0.002, 0.004]
EVAL = "data/eval_d5_p{p}_seed12347_200k.npz"
FINAL = ["results/run_20261214T011003Z_d5_p0.003.json",
         "results/run_20261213T232033Z_d5_p0.003.json",
         "results/run_20261214T132612Z_d5_p0.003.json"]
CHUNK = 2000
OUT = HERE / "phase3_results" / "p6_noise_transfer.json"


def load_model(run_json):
    f = REPO / run_json
    r = json.loads(f.read_text())
    seed = int(next(iter(r["big_test"]["arms"]["A"])))
    ck = torch.load(f.with_name(f.stem + "_weights") / f"A_seed{seed}.pt", weights_only=False)
    assert ck["graph"] == {"boundary": "global", "sublattice_types": False, "zx_links": "zx"}
    hp = {k: v for k, v in ck["model"].items() if k != "n_params"}
    model = qec_run.build_model("A", d=D, **hp)
    model.load_state_dict(ck["state_dict"])
    stored = np.array(sorted(r["big_test"]["arms"]["A"][str(seed)]["test_wrong_idx"]))
    return model.eval(), seed, stored


def gnn_wrong(model, spec, dets, y):
    nd = spec.num_detectors
    wrong = []
    with torch.no_grad():
        for s in range(0, len(dets), CHUNK):
            graphs = []
            for row in dets[s:s + CHUNK]:
                x = spec.static_x.clone()
                x[:nd, 0] = torch.from_numpy(row.astype(np.float32))
                graphs.append(Data(x=x, edge_index=spec.edge_index, edge_attr=spec.edge_attr))
            out = model(Batch.from_data_list(graphs))
            logit = (out[0] if isinstance(out, (tuple, list)) else out).reshape(-1)
            pred = (logit > 0).numpy().astype(int)
            wrong.append(np.flatnonzero(pred != y[s:s + CHUNK]) + s)
    return np.concatenate(wrong)


def classical_wrong(p, dets, y):
    dem = build_circuit(D, p).detector_error_model(decompose_errors=True)
    mw = pymatching.Matching.from_detector_error_model(dem).decode_batch(dets.astype(np.uint8))
    cm = pymatching.Matching.from_detector_error_model(dem, enable_correlations=True)
    co = cm.decode_batch(dets.astype(np.uint8), enable_correlations=True)
    return np.flatnonzero(mw[:, 0] != y), np.flatnonzero(co[:, 0] != y)


def rule2(gnn_errors, mwpm_errors, mcn):
    """S15 Rule 2: PASSES / AHEAD (MWPM ahead) / LEVEL."""
    e = np.array(gnn_errors)
    gap, rng = mwpm_errors - e.mean(), e.max() - e.min()
    if (e < mwpm_errors).all() and gap > rng and all(
            m["discordant_a_right_b_wrong"] > m["discordant_a_wrong_b_right"]
            and m["p_value"] < 0.05 for m in mcn):
        return "PASSES"
    if (e > mwpm_errors).all() and -gap > rng:
        return "AHEAD"
    return "LEVEL"


def mask(idx, n):
    m = np.ones(n, bool)
    m[idx] = False
    return m          # True = right


def main():
    t0 = time.time()
    torch.set_num_threads(max(1, torch.get_num_threads()))
    models = [load_model(f) for f in FINAL]
    specs = {p: gv.build_spec(D, p, zx_links="zx") for p in [P_TRAIN] + P_TEST}
    res = {"pre_stated": "results/LOG.md, Phase 3, NT1 pre-stated", "runs": FINAL,
           "seeds": [s for _, s, _ in models], "levels": {}}

    # Check: this code reproduces the stored p=0.003 big-test wrong shots exactly.
    dets, obs, *_ = qec_run.load_eval_set_arrays(REPO / EVAL.format(p=P_TRAIN), D, P_TRAIN)
    y = obs[:, 0].astype(int)
    for model, seed, stored in models:
        w = gnn_wrong(model, specs[P_TRAIN], dets, y)
        if not np.array_equal(w, stored):
            sys.exit(f"seed {seed}: {len(w)} wrong here vs {len(stored)} stored; stopping")
        print(f"seed {seed}: reproduces the stored p=0.003 result ({len(w)} errors), "
              f"{time.time() - t0:.0f}s")
    res["reproduces_p0.003"] = True

    for p in P_TEST:
        path = REPO / EVAL.format(p=p)
        dets, obs, _, meta, sha, checks = qec_run.load_eval_set_arrays(path, D, p)
        y = obs[:, 0].astype(int)
        n = len(y)
        w_mw, w_co = classical_wrong(p, dets, y)
        assert len(w_mw) == meta["mwpm_n_errors"]
        lvl = {"eval_set": str(path.relative_to(REPO)), "sha256": sha, "n_shots": n,
               "mean_fired": float(dets.sum(1).mean()),
               "mwpm_errors": int(len(w_mw)), "corr_errors": int(len(w_co))}
        for graph_p, key in [(p, "gnn_test_p_graph"), (P_TRAIN, "gnn_train_p_graph")]:
            errs, mcn, both_right_wrong = [], [], []
            for model, seed, _ in models:
                w = gnn_wrong(model, specs[graph_p], dets, y)
                errs.append(int(len(w)))
                mcn.append(qec_run.mcnemar(mask(w, n), mask(w_mw, n)))
                both_right_wrong.append(int(len(np.setdiff1d(w, np.union1d(w_mw, w_co)))))
            lvl[key] = {"graph_p": graph_p, "errors": errs, "mean": float(np.mean(errs)),
                        "range": int(max(errs) - min(errs)),
                        "ratio_to_mwpm": float(np.mean(errs) / len(w_mw)),
                        "ratio_to_corr": float(np.mean(errs) / len(w_co)),
                        "mcnemar_vs_mwpm": mcn,
                        "wrong_where_both_classical_right": both_right_wrong,
                        "reading": rule2(errs, len(w_mw), mcn)}
            print(f"p={p} {key}: {errs} mean {np.mean(errs):.1f} | MWPM {len(w_mw)} "
                  f"corr {len(w_co)} -> {lvl[key]['reading']}  ({time.time() - t0:.0f}s)")
        res["levels"][str(p)] = lvl

    res["runtime_s"] = time.time() - t0
    OUT.write_text(json.dumps(res, indent=1))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()

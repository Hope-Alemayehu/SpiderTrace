"""The final d=5 model at p=0.001, without retraining (NT2, CPU only, descriptive).

    python analysis/p8_noise_p0001.py

Pre-stated in results/LOG.md ("Phase 3, NT2 pre-stated") before the test set was
sampled. Same method as NT1 (analysis/p6_noise_transfer.py, whose functions are reused
unchanged): the 3 final runs (S15, 180 epochs, trained at p=0.003) are run on a
200,000-shot d=5 test set at p=0.001 (export_eval_set.py --big-test-seed 20261222).
MWPM and correlated matching get the p=0.001 DEM; the GNN gets the graph and ZX links
built at p=0.001 (primary) and, as a secondary check, the p=0.003 graph it was trained on.

Descriptive only: no PASSES / LEVEL / AHEAD reading (errors are too rare). Reported:
errors per run, mean, MWPM, correlated matching, GNN/MWPM ratio, and the McNemar counts
b (MWPM wrong, GNN right) and c (GNN wrong, MWPM right) for the run whose error count is
closest to the 3-run mean (ties: the lower seed).

First, the same code must reproduce each run's stored p=0.003 big-test wrong shots
exactly; otherwise the script stops.

Writes analysis/phase3_results/p8_noise_p0001.json.
"""
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import graph_variants as gv  # noqa: E402
import qec_run  # noqa: E402
from p6_noise_transfer import (D, FINAL, P_TRAIN, classical_wrong, gnn_wrong,  # noqa: E402
                               load_model, mask)

P_TEST = 0.001
STORED = "data/eval_d5_p0.003_seed12347_200k.npz"
EVAL = "data/eval_d5_p0.001_seed20261222_200k.npz"
OUT = HERE / "phase3_results" / "p8_noise_p0001.json"


def main():
    t0 = time.time()
    models = [load_model(f) for f in FINAL]
    specs = {p: gv.build_spec(D, p, zx_links="zx") for p in (P_TRAIN, P_TEST)}
    res = {"pre_stated": "results/LOG.md, Phase 3, NT2 pre-stated", "runs": FINAL,
           "seeds": [s for _, s, _ in models], "descriptive_only": True}

    # Check: this code reproduces the stored p=0.003 big-test wrong shots exactly.
    dets, obs, *_ = qec_run.load_eval_set_arrays(REPO / STORED, D, P_TRAIN)
    y = obs[:, 0].astype(int)
    for model, seed, stored in models:
        w = gnn_wrong(model, specs[P_TRAIN], dets, y)
        if not np.array_equal(w, stored):
            sys.exit(f"STOP: seed {seed}: {len(w)} wrong here vs {len(stored)} stored")
        print(f"seed {seed}: reproduces the stored p=0.003 result ({len(w)} errors), "
              f"{time.time() - t0:.0f}s", flush=True)
    res["reproduces_p0.003"] = True

    path = REPO / EVAL
    dets, obs, _, meta, sha, checks = qec_run.load_eval_set_arrays(path, D, P_TEST)
    y = obs[:, 0].astype(int)
    n = len(y)
    w_mw, w_co = classical_wrong(P_TEST, dets, y)
    if len(w_mw) != meta["mwpm_n_errors"]:
        sys.exit(f"STOP: MWPM {len(w_mw)} here vs {meta['mwpm_n_errors']} stored in the set")
    lvl = {"eval_set": EVAL, "sha256": sha, "checks": checks, "n_shots": n,
           "mean_fired": float(dets.sum(1).mean()),
           "mwpm_errors": int(len(w_mw)), "corr_errors": int(len(w_co))}
    print(f"p={P_TEST}: MWPM {len(w_mw)}, corr {len(w_co)}, mean fired "
          f"{lvl['mean_fired']:.2f} ({time.time() - t0:.0f}s)", flush=True)
    for graph_p, key in [(P_TEST, "gnn_test_p_graph"), (P_TRAIN, "gnn_train_p_graph")]:
        errs, mcn = [], []
        for model, seed, _ in models:
            w = gnn_wrong(model, specs[graph_p], dets, y)
            errs.append(int(len(w)))
            mcn.append(qec_run.mcnemar(mask(w, n), mask(w_mw, n)))
        mean = float(np.mean(errs))
        k = min(range(len(errs)), key=lambda i: (abs(errs[i] - mean), res["seeds"][i]))
        m = mcn[k]
        lvl[key] = {"graph_p": graph_p, "errors": errs, "mean": mean,
                    "range": int(max(errs) - min(errs)),
                    "ratio_to_mwpm": mean / len(w_mw) if len(w_mw) else None,
                    "ratio_to_corr": mean / len(w_co) if len(w_co) else None,
                    "mcnemar_vs_mwpm": mcn,
                    "mean_closest_seed": res["seeds"][k],
                    "mean_closest_b_mwpm_wrong_gnn_right": m["discordant_a_right_b_wrong"],
                    "mean_closest_c_gnn_wrong_mwpm_right": m["discordant_a_wrong_b_right"],
                    "mean_closest_p": m["p_value"]}
        print(f"p={P_TEST} {key}: {errs} mean {mean:.1f} | MWPM {len(w_mw)} corr {len(w_co)}"
              f" | seed {res['seeds'][k]} vs MWPM b={m['discordant_a_right_b_wrong']}"
              f" c={m['discordant_a_wrong_b_right']} p={m['p_value']:.3g}"
              f" ({time.time() - t0:.0f}s)", flush=True)
    res["level"] = lvl
    res["runtime_s"] = time.time() - t0
    OUT.write_text(json.dumps(res, indent=1))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()

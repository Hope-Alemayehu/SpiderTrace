"""Does the 3-run ensemble beat MWPM on fresh shots? (EN1, CPU only)

    python -u analysis/p7_ensemble_fresh.py

Pre-registered in results/LOG.md ("Phase 3, EN1 pre-registered") and committed
before the test set was sampled.

Ensemble: the 3 final d=5 runs (S15, 180 epochs), weights unchanged; flip when the
mean of their sigmoid(logit) is > 0.5. Test set: data/eval_d5_p0.003_seed20261221_200k.npz
(export_eval_set.py --big-test-seed 20261221).

Check first: on the stored big test set this code must reproduce every run's saved
probabilities (max abs difference < 1e-4) and the 578 ensemble errors.

Writes analysis/phase3_results/p7_ensemble_fresh.json.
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
from torch_geometric.data import Batch, Data  # noqa: E402

import graph_variants as gv  # noqa: E402
import qec_run  # noqa: E402
from p6_noise_transfer import FINAL, classical_wrong, load_model, mask, rule2  # noqa: E402

D, P = 5, 0.003
STORED = "data/eval_d5_p0.003_seed12347_200k.npz"
FRESH = "data/eval_d5_p0.003_seed20261221_200k.npz"
CHUNK = 2000
OUT = HERE / "phase3_results" / "p7_ensemble_fresh.json"


def probs(model, spec, dets):
    nd = spec.num_detectors
    out = []
    with torch.no_grad():
        for s in range(0, len(dets), CHUNK):
            graphs = []
            for row in dets[s:s + CHUNK]:
                x = spec.static_x.clone()
                x[:nd, 0] = torch.from_numpy(row.astype(np.float32))
                graphs.append(Data(x=x, edge_index=spec.edge_index, edge_attr=spec.edge_attr))
            o = model(Batch.from_data_list(graphs))
            logit = (o[0] if isinstance(o, (tuple, list)) else o).reshape(-1)
            out.append(torch.sigmoid(logit.float()).numpy())
    return np.concatenate(out)


def mc(wrong_a, wrong_b, n):
    """McNemar with a = first decoder: 'a_right_b_wrong' = fixed by a over b."""
    return qec_run.mcnemar(mask(wrong_a, n), mask(wrong_b, n))


def main():
    t0 = time.time()
    models = [load_model(f) for f in FINAL]
    spec = gv.build_spec(D, P, zx_links="zx")
    res = {"pre_registered": "results/LOG.md, Phase 3, EN1 pre-registered",
           "runs": FINAL, "seeds": [s for _, s, _ in models]}

    # ---- check on the stored set ----
    dets, obs, *_ = qec_run.load_eval_set_arrays(REPO / STORED, D, P)
    y = obs[:, 0].astype(int)
    P_stored = []
    for (model, seed, _), f in zip(models, FINAL):
        pr = probs(model, spec, dets)
        with np.load(REPO / f.replace(".json", "_bigtest_probs.npz")) as z:
            assert np.array_equal(z["y_true"].astype(int), y)
            diff = float(np.abs(pr - z[f"A_seed{seed}"]).max())
        print(f"seed {seed}: max |prob - saved| = {diff:.2e} ({time.time() - t0:.0f}s)", flush=True)
        if diff >= 1e-4:
            sys.exit(f"seed {seed}: probabilities do not match the saved ones; stopping")
        P_stored.append(pr)
    ens_stored = int(((np.mean(P_stored, 0) > 0.5).astype(int) != y).sum())
    print(f"stored set: ensemble errors {ens_stored}", flush=True)
    if ens_stored != 578:
        sys.exit(f"ensemble makes {ens_stored} errors on the stored set, expected 578; stopping")
    res["check"] = {"stored_ensemble_errors": ens_stored, "passed": True}

    # ---- the test ----
    dets, obs, _, meta, sha, checks = qec_run.load_eval_set_arrays(REPO / FRESH, D, P)
    y = obs[:, 0].astype(int)
    n = len(y)
    w_mw, w_co = classical_wrong(P, dets, y)
    assert len(w_mw) == meta["mwpm_n_errors"]
    Pf = [probs(m, spec, dets) for m, _, _ in models]
    single = [np.flatnonzero((p > 0.5).astype(int) != y) for p in Pf]
    w_en = np.flatnonzero((np.mean(Pf, 0) > 0.5).astype(int) != y)
    m_en = mc(w_en, w_mw, n)
    fixed, newly, pv = (m_en["discordant_a_right_b_wrong"], m_en["discordant_a_wrong_b_right"],
                        m_en["p_value"])
    if len(w_en) < len(w_mw) and fixed > newly and pv < 0.05:
        reading = "ENSEMBLE BEATS MWPM"
    elif len(w_mw) < len(w_en) and newly > fixed and pv < 0.05:
        reading = "MWPM BEATS ENSEMBLE"
    else:
        reading = "LEVEL"
    best = int(np.argmin([len(w) for w in single]))
    single_mc = [mc(w, w_mw, n) for w in single]
    res.update({
        "eval_set": FRESH, "sha256": sha, "n_shots": n, "checks": checks,
        "mwpm_errors": int(len(w_mw)), "corr_errors": int(len(w_co)),
        "ensemble_errors": int(len(w_en)), "ensemble_vs_mwpm": m_en, "reading": reading,
        "single_run_errors": [int(len(w)) for w in single],
        "single_runs_vs_mwpm": single_mc,
        "single_runs_rule2": rule2([len(w) for w in single], len(w_mw), single_mc),
        "ensemble_vs_corr": mc(w_en, w_co, n),
        "ensemble_vs_best_single": {"best_seed": res["seeds"][best],
                                    **mc(w_en, single[best], n)},
        "runtime_s": time.time() - t0})
    print(f"fresh set: MWPM {len(w_mw)}, corr {len(w_co)}, single runs "
          f"{res['single_run_errors']}, ensemble {len(w_en)}; ensemble vs MWPM "
          f"{fixed} fixed / {newly} newly wrong, p {pv:.3g} -> {reading}", flush=True)
    OUT.write_text(json.dumps(res, indent=1))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()

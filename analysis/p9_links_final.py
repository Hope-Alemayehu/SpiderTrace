"""Final links experiment (LF1): checks the runs, then scores them once on the sealed set.

Pre-registered in results/LOG.md ("Phase 3, LF1 pre-registered").

    # any time: are the runs valid, and which are missing? Prints no error counts.
    python analysis/p9_links_final.py check --runs results/lf1/*.json

    # once, when every run is in. Refuses to open the sealed set before that.
    python analysis/p9_links_final.py score --runs results/lf1/*.json --device cuda

    # afterwards, optional and slow (CPU): the near-optimal reference
    python analysis/p9_links_final.py tesseract --workers 4

--runs takes every run JSON of the experiment, in any order; the arm is read from
each run's own config. The three reused S15 runs are added automatically.

Four arms, 5 trained runs each, d=5, p=0.003, 300k fresh shots per epoch:
    links         true ZX links, 180 epochs
    shuffled      shuffled links, 180 epochs
    nolinks       no links, 180 epochs
    nolinks_long  no links, 273 epochs (the GPU time of the links arm)

Primary tests, in this order, each only if the one before it passed (so the chance
of any false pass is at most ALPHA):
    H1  links < nolinks        the links help
    H2  links < shuffled       it is the fault structure, not extra edges
    H3  links < nolinks_long   it is not only extra compute
Each is an exact one-sided permutation test on the runs' error counts.
"""
import argparse
import json
import sys
import time
from itertools import combinations
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402

D, P = 5, 0.003
COMMIT = "5fb2797"
N_RUNS = 5                      # trained runs per arm
SEEDS_ALLOWED = range(0, 7)     # 0 to 4 planned, 5 and 6 only to replace failed runs
ALPHA = 0.025                   # one-sided
FAIL_ERRORS = 6640              # 10x MWPM on the stored set: the run failed to train
STORED = "data/eval_d5_p0.003_seed12347_200k.npz"
SEALED = "data/sealed/eval_d5_p0.003_seed{seed}_200k.npz"
SEALED_SEEDS = list(range(20270001, 20270011))      # 10 files x 200,000 shots
REUSED = ["results/run_20261214T011003Z_d5_p0.003.json",
          "results/run_20261213T232033Z_d5_p0.003.json",
          "results/run_20261214T132612Z_d5_p0.003.json"]
OUT = HERE / "phase3_results" / "p9_links_final.json"

ARMS = {                        # (zx_links, link_gate, epochs, parameters)
    "links": ("zx", True, 180, 79593),
    "shuffled": ("shuffled", True, 180, 79593),
    "nolinks": ("none", False, 180, 78821),
    "nolinks_long": ("none", False, 273, 78821),
}
TESTS = [("H1", "nolinks"), ("H2", "shuffled"), ("H3", "nolinks_long")]
COMMON = {"d": D, "p": P, "shots": 50000, "split_seed": 12345, "arms": ["A"],
          "train_shots": 300000, "fresh_train": True, "fresh_train_seed": None,
          "expect_mwpm_errors": 36, "residual": True, "norm": "layer",
          "readout": "add-mean-max", "head": "linear", "depth": None,
          "boundary": "global", "sublattice_types": False, "lr": 1e-3,
          "lr_schedule": "cosine", "lr_min": 1e-5, "grad_clip": 1.0}
VERSIONS = {"torch": "2.11.0+cu130", "torch_geometric": "2.8.1", "stim": "1.16.0",
            "pymatching": "2.4.0"}
CLAIMS = {
    0: "H1 not passed: no advantage of the links shown at 180 epochs. The S14 result at 60 "
       "epochs stands; do not extend it to the final training length.",
    1: "H1 passed, H2 not: the links arm beats no links, but the gain is not shown to come "
       "from the fault structure rather than from extra edges.",
    2: "H1 and H2 passed, H3 not: the fault structure helps at equal training data and "
       "epochs; an advantage at equal GPU time is not shown.",
    3: "All three passed: the fault structure improves the GNN at d=5, p=0.003, beyond extra "
       "edges and beyond extra GPU time.",
}


# ------------------------------------------------------------------ runs
def arm_of(cfg):
    for name, (links, gate, epochs, _) in ARMS.items():
        if (cfg["zx_links"], cfg["link_gate"], cfg["epochs"]) == (links, gate, epochs):
            return name
    return None


def read_runs(files):
    """{arm: {seed: run}} plus a list of problems. Prints nothing about errors."""
    runs, problems, notes = {a: {} for a in ARMS}, [], []
    for f in files:
        f = Path(f)
        r = json.loads(f.read_text(encoding="utf-8"))
        cfg, prov = r["provenance"]["config"], r["provenance"]
        arm = arm_of(cfg)
        if arm is None:
            problems.append(f"{f.name}: not one of the four arms (zx_links={cfg['zx_links']}, "
                            f"link_gate={cfg['link_gate']}, epochs={cfg['epochs']})")
            continue
        for k, v in COMMON.items():
            if cfg.get(k) != v:
                problems.append(f"{f.name}: {k} is {cfg.get(k)!r}, must be {v!r}")
        if cfg["patience"] < cfg["epochs"]:
            problems.append(f"{f.name}: patience {cfg['patience']} allows early stopping")
        if not str(prov["git_commit"]).startswith(COMMIT) or prov["git_dirty"]:
            problems.append(f"{f.name}: commit {prov['git_commit']} (dirty: {prov['git_dirty']}), "
                            f"must be {COMMIT}, clean")
        if len(prov["fresh_train"]["seeds_per_epoch"]) != cfg["epochs"]:
            problems.append(f"{f.name}: fresh-data schedule does not cover every epoch")
        for lib, v in VERSIONS.items():
            if prov["library_versions"].get(lib) != v:
                notes.append(f"{f.name}: {lib} {prov['library_versions'].get(lib)}, others used {v}")
        for g in r["arms"]["A"]["lambda_grid"]:
            s = int(g["seed"])
            if g["train"]["epochs_run"] != cfg["epochs"]:
                problems.append(f"{f.name}: seed {s} ran {g['train']['epochs_run']} of "
                                f"{cfg['epochs']} epochs")
            w = f.with_name(f.stem + "_weights") / f"A_seed{s}.pt"
            if not w.exists():
                problems.append(f"{f.name}: weights missing ({w})")
            if s in runs[arm]:
                problems.append(f"{f.name}: {arm} seed {s} appears twice")
            if s not in SEEDS_ALLOWED:
                problems.append(f"{f.name}: seed {s} was not planned")
            wrong = r["big_test"]["arms"]["A"][str(s)]["test_wrong_idx"]
            runs[arm][s] = {"file": str(f), "weights": w, "stored_wrong": np.array(sorted(wrong)),
                            "failed": len(wrong) > FAIL_ERRORS}
    return runs, problems, notes


def choose(runs):
    """The N_RUNS lowest-numbered trained runs per arm, and what is still missing."""
    chosen, missing = {}, []
    for arm, rs in runs.items():
        failed = sorted(s for s, r in rs.items() if r["failed"])
        planned = list(range(N_RUNS + len(failed)))
        trained = [s for s in planned if s in rs and not rs[s]["failed"]]
        chosen[arm] = trained
        lack = [s for s in planned if s not in rs]
        if lack:
            missing.append(f"{arm}: seed(s) {', '.join(map(str, lack))}"
                           + (f" (failed: {failed})" if failed else ""))
        elif len(trained) != N_RUNS:
            missing.append(f"{arm}: {len(trained)} trained runs, need {N_RUNS}")
    return chosen, missing


def report(files):
    runs, problems, notes = read_runs(files)
    chosen, missing = choose(runs)
    for arm in ARMS:
        failed = sorted(s for s, r in runs[arm].items() if r["failed"])
        print(f"{arm:13} trained seeds {chosen[arm]}" + (f", failed {failed}" if failed else ""))
    for title, items in (("PROBLEM", problems), ("MISSING", missing), ("note", notes)):
        for x in items:
            print(f"{title}: {x}")
    return runs, chosen, problems, missing, notes


# ------------------------------------------------------------------ scoring
def load_model(run, arm, device):
    import torch
    import qec_run
    ck = torch.load(run["weights"], weights_only=False, map_location="cpu")
    assert ck["graph"].get("zx_links", "none") == ARMS[arm][0], f"{run['weights']}: wrong graph"
    hp = {k: v for k, v in ck["model"].items() if k != "n_params"}
    model = qec_run.build_model("A", d=D, **hp)
    model.load_state_dict(ck["state_dict"])
    n = sum(p.numel() for p in model.parameters())
    assert n == ARMS[arm][3], f"{run['weights']}: {n} parameters, expected {ARMS[arm][3]}"
    return model.eval().to(device)


def predict(model, spec, dets, device, chunk=1000):
    """Flip prediction per shot. Same graph for every shot; only the fired bits change."""
    import torch
    from torch_geometric.data import Data
    nd, n_nodes, ne = spec.num_detectors, spec.num_nodes, spec.edge_index.shape[1]
    static, ei, ea = (t.to(device) for t in (spec.static_x, spec.edge_index, spec.edge_attr))
    out, cache = [], {}
    with torch.no_grad():
        for s in range(0, len(dets), chunk):
            fired = torch.from_numpy(np.ascontiguousarray(dets[s:s + chunk], np.float32)).to(device)
            b = len(fired)
            if b not in cache:
                off = torch.arange(b, device=device) * n_nodes
                cache[b] = (ei.repeat(1, b) + off.repeat_interleave(ne), ea.repeat(b, 1),
                            torch.arange(b, device=device).repeat_interleave(n_nodes))
            x = static.repeat(b, 1)
            x.view(b, n_nodes, -1)[:, :nd, 0] = fired
            e_i, e_a, batch = cache[b]
            o = model(Data(x=x, edge_index=e_i, edge_attr=e_a, batch=batch))
            logit = (o[0] if isinstance(o, (tuple, list)) else o).reshape(-1)
            out.append((logit > 0).cpu().numpy())
    return np.concatenate(out)


def load_set(path, seed=None):
    import qec_run
    dets, obs, _, meta, sha, _ = qec_run.load_eval_set_arrays(path, D, P)
    if seed is not None and int(meta["seed"]) != seed:
        sys.exit(f"{path}: sampler seed {meta['seed']}, expected {seed}")
    return dets, obs[:, 0].astype(bool), sha


def classical_wrong(dets, y):
    import pymatching
    from qec_zx_dataset import build_circuit
    dem = build_circuit(D, P).detector_error_model(decompose_errors=True)
    mw = pymatching.Matching.from_detector_error_model(dem).decode_batch(dets)
    co = pymatching.Matching.from_detector_error_model(dem, enable_correlations=True) \
        .decode_batch(dets, enable_correlations=True)
    return mw[:, 0].astype(bool) != y, co[:, 0].astype(bool) != y


# ------------------------------------------------------------------ statistics
def perm_p(a, b):
    """Exact one-sided p that arm a has fewer errors than arm b: the share of all ways
    to split the runs in which a's total is at most the one observed."""
    pool = np.concatenate([a, b]).astype(float)
    obs = float(np.sum(a))
    sums = [sum(pool[list(c)]) for c in combinations(range(len(pool)), len(a))]
    return float(np.mean([s <= obs + 1e-9 for s in sums]))


def welch_ci(a, b, level=0.95):
    """Confidence interval for mean(b) - mean(a): errors removed by arm a."""
    from scipy.stats import t
    a, b = np.asarray(a, float), np.asarray(b, float)
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    diff, se = b.mean() - a.mean(), np.sqrt(va + vb)
    if se == 0:
        return diff, diff, diff
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    h = t.ppf(0.5 + level / 2, df) * se
    return diff, diff - h, diff + h


def fixed_sequence(counts):
    """H1, H2, H3 in order; stops counting passes at the first failure."""
    out, going, passed = [], True, 0
    for name, other in TESTS:
        a, b = counts["links"], counts[other]
        diff, lo, hi = welch_ci(a, b)
        p = perm_p(a, b)
        ok = going and p <= ALPHA
        out.append({"test": name, "against": other, "p_one_sided": p, "tested": going,
                    "passed": ok, "errors_removed": diff, "ci95": [lo, hi],
                    "percent_removed": 100 * diff / np.mean(b),
                    "percent_ci95": [100 * lo / np.mean(b), 100 * hi / np.mean(b)]})
        passed += ok
        going = ok
    return out, passed


# ------------------------------------------------------------------ commands
def cmd_check(args):
    *_, problems, missing, _ = report([REPO / f for f in REUSED] + args.runs)
    print("\nready to score" if not problems and not missing else "\nnot ready to score")


def cmd_score(args):
    import graph_variants as gv
    runs, chosen, problems, missing, notes = report([REPO / f for f in REUSED] + args.runs)
    if problems or missing:
        sys.exit("\nNot scoring: the sealed set stays closed until every run is in and valid.")
    if OUT.exists():
        sys.exit(f"\n{OUT} exists: the sealed set has been scored already.")
    absent = [s for s in SEALED_SEEDS if not (REPO / SEALED.format(seed=s)).exists()]
    if absent:
        sys.exit(f"\nsealed files missing for seeds {absent}")
    t0 = time.time()
    specs = {a: gv.build_spec(D, P, zx_links=ARMS[a][0]) for a in ARMS}
    models = {(a, s): load_model(runs[a][s], a, args.device) for a in ARMS for s in chosen[a]}

    # The reloaded models must reproduce what each run stored, before the new set is opened.
    dets, y, _ = load_set(REPO / STORED)
    for (a, s), m in models.items():
        w = np.flatnonzero(predict(m, specs[a], dets, args.device) != y)
        off = len(np.setxor1d(w, runs[a][s]["stored_wrong"]))
        if off > 3:       # a shot exactly on the 0.5 line may flip between machines
            sys.exit(f"{a} seed {s}: differs from its stored result on {off} shots; stopping")
    print(f"all {len(models)} models reproduce their stored results ({time.time() - t0:.0f}s)")

    wrong = {k: [] for k in models}
    mw, co, fired, shas = [], [], [], {}
    for seed in SEALED_SEEDS:
        dets, y, shas[seed] = load_set(REPO / SEALED.format(seed=seed), seed)
        a, b = classical_wrong(dets, y)
        mw.append(a); co.append(b); fired.append(dets.sum(1))
        for (arm, s), m in models.items():
            wrong[arm, s].append(predict(m, specs[arm], dets, args.device) != y)
        print(f"sealed file {seed} scored ({time.time() - t0:.0f}s)", flush=True)
    mw, co, fired = map(np.concatenate, (mw, co, fired))
    wrong = {k: np.concatenate(v) for k, v in wrong.items()}
    n = len(mw)
    counts = {a: [int(wrong[a, s].sum()) for s in chosen[a]] for a in ARMS}
    tests, passed = fixed_sequence(counts)

    regions = {"K: MWPM wrong, correlated right": mw & ~co, "both wrong": mw & co,
               "correlated wrong only": co & ~mw, "both right": ~mw & ~co,
               "under 10 fired": fired < 10, "10 or more fired": fired >= 10}
    where = {r: {"shots": int(m.sum()), "MWPM": int((mw & m).sum()), "correlated": int((co & m).sum()),
                 **{a: float(np.mean([(wrong[a, s] & m).sum() for s in chosen[a]])) for a in ARMS}}
             for r, m in regions.items()}
    import qec_run
    vs = {a: {ref: [qec_run.mcnemar(~wrong[a, s], ~w) for s in chosen[a]]
              for ref, w in (("MWPM", mw), ("correlated", co))} for a in ARMS}

    print(f"\n{n:,} sealed shots. MWPM {mw.sum():,}, correlated matching {co.sum():,}")
    for a in ARMS:
        c = counts[a]
        print(f"{a:13} {' / '.join(f'{x:,}' for x in c)}   mean {np.mean(c):,.1f}, "
              f"SD {np.std(c, ddof=1):.1f}, {np.mean(c) / mw.sum():.3f}x MWPM, "
              f"{np.mean(c) / co.sum():.3f}x correlated")
    print()
    for t in tests:
        print(f"{t['test']} links vs {t['against']}: {t['percent_removed']:+.1f}% errors removed "
              f"(95% CI {t['percent_ci95'][0]:+.1f} to {t['percent_ci95'][1]:+.1f}), "
              f"one-sided p = {t['p_one_sided']:.4f} -> "
              + ("PASSED" if t["passed"] else "not passed" if t["tested"]
                 else "not tested (an earlier test did not pass)"))
    print("\n" + CLAIMS[passed] + "\n\nmean errors by region")
    for r, v in where.items():
        print(f"  {r:32} " + "  ".join(f"{k} {x:,.0f}" for k, x in v.items()))
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps({
        "pre_registered": "results/LOG.md, Phase 3, LF1", "n_shots": n, "alpha_one_sided": ALPHA,
        "sealed_sha256": shas, "seeds": chosen, "counts": counts, "mwpm": int(mw.sum()),
        "correlated": int(co.sum()), "tests": tests, "tests_passed": passed,
        "claim": CLAIMS[passed], "regions": where, "mcnemar": vs, "notes": notes,
        "files": {a: {s: Path(runs[a][s]["file"]).name for s in chosen[a]} for a in ARMS},
        "runtime_s": time.time() - t0}, indent=1, default=float))
    np.savez_compressed(OUT.with_suffix(".npz"), mwpm=np.packbits(mw), correlated=np.packbits(co),
                        fired=fired.astype(np.uint8), n=n,
                        **{f"{a}_seed{s}": np.packbits(w) for (a, s), w in wrong.items()})
    print(f"\nwrote {OUT} and {OUT.with_suffix('.npz').name} (which shots each decoder gets wrong)")


def _tesseract_file(seed):
    from tesseract_decoder import tesseract
    from qec_zx_dataset import build_circuit
    dets, y, _ = load_set(REPO / SEALED.format(seed=seed), seed)
    dem = build_circuit(D, P).detector_error_model()
    dec = tesseract.TesseractConfig(dem=dem, det_beam=15, beam_climbing=True,
                                    num_det_orders=16).compile_decoder()
    return np.asarray(dec.decode_batch(dets)).reshape(len(dets), -1)[:, 0].astype(bool) != y


def cmd_tesseract(args):
    if not OUT.exists():
        sys.exit("score first: the sealed set stays closed until then")
    from multiprocessing import Pool
    with Pool(args.workers) as pool:
        w = np.concatenate(pool.map(_tesseract_file, SEALED_SEEDS, chunksize=1))
    f = OUT.with_name("p9_tesseract.npz")
    np.savez_compressed(f, wrong=np.packbits(w), n=len(w))
    print(f"Tesseract: {w.sum():,} errors on {len(w):,} sealed shots; wrote {f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("check", "score"):
        q = sub.add_parser(name)
        q.add_argument("--runs", nargs="*", default=[], help="run JSONs (not the reused S15 ones)")
        if name == "score":
            q.add_argument("--device", default="cuda")
    q = sub.add_parser("tesseract")
    q.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    {"check": cmd_check, "score": cmd_score, "tesseract": cmd_tesseract}[args.cmd](args)


if __name__ == "__main__":
    main()

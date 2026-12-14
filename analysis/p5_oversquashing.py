"""Is the final model's blind spot over-squashing at the boundary node? (OS1, CPU only)

    python analysis/p5_oversquashing.py

Pre-stated in results/LOG.md ("Phase 3, OS1 pre-stated") before this script was run.
Exploratory: the blind-spot set is chosen from the same runs' errors.

Background: at d=5 the decoding graph's diameter is 4, because the one boundary node
touches 72 of the 120 detectors. So 4 message-passing layers reach every node, and
range cannot explain the blind spot. Over-squashing (Topping et al. 2022) is the
alternative: information between many node pairs must pass through one bottleneck,
here the boundary node, and is compressed there.

Sets on the stored 200,000-shot test set (as gml_final/scripts/build_numbers.py):
  blind     shots all 3 final runs (S15, 180 epochs) get wrong, MWPM and correlated
            matching both right (the "GNN blind spot", 103 shots);
  ambiguous shots all 3 final runs, MWPM and correlated matching get wrong;
  controls  shots no final run, MWPM or correlated matching gets wrong, with the same
            number of fired detectors as a blind-spot shot: 5 per blind-spot shot
            (numpy seed 0, without replacement).

Graph: the model's own graph (decoding graph + ZX links, graph_variants.build_spec).
A detector pair is "hub-dependent" if it is more than 4 hops apart, or unreachable,
once the boundary node is removed: within 4 layers, its information can only meet
through the boundary node.

Check 1 (structure): per shot, the number and share of fired-detector pairs that are
hub-dependent, and the share of fired detectors adjacent to the boundary node.
Check 2 (trained models): S(i, j) = || d h_i / d fired_j ||, h_i = node i's state after
layer 4, by central differences (eps 1e-4, float64; checked against autograd). On the
blind-spot shots and the first control of each, per run:
  (a) mean log10 S by hop distance, hub-dependent pairs vs pairs with a local path;
  (b) per shot, mean log10 S over hub-dependent fired pairs; blind vs controls.

Writes analysis/phase3_results/p5_oversquashing.json.
"""
import json
import sys
import time
from collections import Counter, deque
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import pymatching  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from scipy.stats import mannwhitneyu  # noqa: E402
from torch_geometric.data import Batch  # noqa: E402

import graph_variants as gv  # noqa: E402
import qec_run  # noqa: E402
from gnn_models import _POOLS  # noqa: E402
from qec_zx_dataset import build_circuit  # noqa: E402

D, P = 5, 0.003
EVAL_SET = "data/eval_d5_p0.003_seed12347_200k.npz"
FINAL = ["results/run_20261214T011003Z_d5_p0.003.json",
         "results/run_20261213T232033Z_d5_p0.003.json",
         "results/run_20261214T132612Z_d5_p0.003.json"]
N_CONTROLS = 5
EPS = 1e-4
OUT = HERE / "phase3_results" / "p5_oversquashing.json"


def hops(n, adj):
    Dm = np.full((n, n), -1, dtype=int)
    for s in range(n):
        Dm[s, s] = 0
        q = deque([s])
        while q:
            u = q.popleft()
            for v in adj[u]:
                if Dm[s, v] < 0:
                    Dm[s, v] = Dm[s, u] + 1
                    q.append(v)
    return Dm


def load_model(run_json):
    f = REPO / run_json
    r = json.loads(f.read_text())
    seed = int(next(iter(r["big_test"]["arms"]["A"])))
    ck = torch.load(f.with_name(f.stem + "_weights") / f"A_seed{seed}.pt", weights_only=False)
    assert ck["graph"] == {"boundary": "global", "sublattice_types": False, "zx_links": "zx"}
    hp = {k: v for k, v in ck["model"].items() if k != "n_params"}
    model = qec_run.build_model("A", d=D, **hp)
    model.load_state_dict(ck["state_dict"])
    return model.eval().double(), seed, set(r["big_test"]["arms"]["A"][str(seed)]["test_wrong_idx"])


def node_states(model, x, ei, ea):
    """Node states after the last layer, as GNNBackbone.forward computes them in eval mode."""
    bb = model.backbone
    h0 = bb.node_encoder(x)
    is_link = ea[:, bb.link_col] > 0.5
    dem, link = (ei[:, ~is_link], ea[~is_link]), (ei[:, is_link], ea[is_link])
    h = h0
    for i, conv in enumerate(bb.convs):
        z = conv(h, *dem, *link)
        if bb.norms:
            z = bb.norms[i](z)
        z = F.relu(z)
        h = h + z if bb.residual else z
    return h


def logit_from_states(model, h, batch):
    g = torch.cat([pool(h, batch) for pool in _POOLS[model.backbone.readout]], dim=1)
    return model.flip_head(g).view(-1)


def sensitivity(model, data):
    """S (N, N): S[i, j] = || d h_i / d fired_j || by central differences on fired_j."""
    N = data.num_nodes
    nd = N - 1
    xs = []
    for j in range(nd):
        for sgn in (+1, -1):
            x = data.x.clone()
            x[j, 0] += sgn * EPS
            xs.append(x)
    X = torch.cat(xs)                                            # (2 nd N, F)
    k = len(xs)
    off = (torch.arange(k) * N).repeat_interleave(data.edge_index.shape[1])
    ei = data.edge_index.repeat(1, k) + off
    ea = data.edge_attr.repeat(k, 1)
    with torch.no_grad():
        H = node_states(model, X, ei, ea).view(nd, 2, N, -1)
    J = (H[:, 0] - H[:, 1]) / (2 * EPS)                           # (j, i, hidden)
    S = torch.zeros(N, N, dtype=torch.float64)
    S[:, :nd] = J.norm(dim=2).T
    return S.numpy()


def autograd_check(model, data, i, j):
    x = data.x.clone().requires_grad_(True)
    h = node_states(model, x, data.edge_index, data.edge_attr)
    v = torch.randn(h.shape[1], dtype=torch.float64, generator=torch.Generator().manual_seed(1))
    (g,) = torch.autograd.grad((h[i] * v).sum(), x)
    xp, xm = data.x.clone(), data.x.clone()
    xp[j, 0] += EPS
    xm[j, 0] -= EPS
    with torch.no_grad():
        fd = ((node_states(model, xp, data.edge_index, data.edge_attr)[i]
               - node_states(model, xm, data.edge_index, data.edge_attr)[i]) @ v) / (2 * EPS)
    return float(g[j, 0]), float(fd)


def summary(a):
    a = np.asarray(a, dtype=float)
    return {"n": int(len(a)), "mean": float(a.mean()) if len(a) else None,
            "median": float(np.median(a)) if len(a) else None}


def main():
    t0 = time.time()
    torch.set_num_threads(max(1, torch.get_num_threads()))
    dets, obs, errs, meta, sha, checks = qec_run.load_eval_set_arrays(REPO / EVAL_SET, D, P)
    y = obs[:, 0].astype(int)
    with np.load(REPO / EVAL_SET, allow_pickle=False) as z:
        w_mwpm = set(z["mwpm_wrong_idx"].tolist())
    dem = build_circuit(D, P).detector_error_model(decompose_errors=True)
    corr = pymatching.Matching.from_detector_error_model(dem, enable_correlations=True)
    w_corr = set(np.flatnonzero(corr.decode_batch(dets.astype(np.uint8),
                                                  enable_correlations=True)[:, 0] != y).tolist())
    print(f"eval set loaded, MWPM wrong {len(w_mwpm)}, corr wrong {len(w_corr)} "
          f"({time.time() - t0:.0f}s)")

    models = [load_model(f) for f in FINAL]
    cnt = Counter()
    for _, _, w in models:
        cnt.update(w)
    allw = {i for i, c in cnt.items() if c == len(models)}
    blind = sorted(allw - w_mwpm - w_corr)
    ambiguous = sorted(allw & w_mwpm & w_corr)
    n_fired = dets.sum(1)
    pool = np.array(sorted(set(range(len(dets))) - set(cnt) - w_mwpm - w_corr))
    rng = np.random.default_rng(0)
    by_k = {k: list(rng.permutation(pool[n_fired[pool] == k])) for k in set(n_fired[blind])}
    controls, first_controls = [], []
    for s in blind:
        take = [by_k[n_fired[s]].pop() for _ in range(min(N_CONTROLS, len(by_k[n_fired[s]])))]
        controls += take
        if take:
            first_controls.append(take[0])
    print(f"blind {len(blind)}, ambiguous {len(ambiguous)}, controls {len(controls)}")

    spec = gv.build_spec(D, P, zx_links="zx")
    N, b = spec.num_nodes, spec.num_detectors
    adj = {i: set() for i in range(N)}
    for u, v in spec.edge_index.T.tolist():
        adj[u].add(v)
    Dh = hops(N, adj)
    Dn = hops(b, {i: adj[i] - {b} for i in range(b)})
    hubdep = (Dn > 4) | (Dn < 0)
    np.fill_diagonal(hubdep, False)
    near_b = np.array([b in adj[i] for i in range(b)])
    hubdep_N = np.zeros((N, N), bool)
    hubdep_N[:b, :b] = hubdep

    def structure(idx):
        out = {"n_fired": [], "hubdep_pairs": [], "hubdep_share": [], "share_next_to_boundary": []}
        for s in idx:
            f = np.flatnonzero(dets[s])
            m = hubdep[np.ix_(f, f)]
            n_pairs = len(f) * (len(f) - 1) // 2
            out["n_fired"].append(len(f))
            out["hubdep_pairs"].append(int(m.sum() // 2))
            out["hubdep_share"].append(m.sum() / 2 / n_pairs if n_pairs else 0.0)
            out["share_next_to_boundary"].append(near_b[f].mean() if len(f) else 0.0)
        return out

    st = {name: structure(idx) for name, idx in
          (("blind", blind), ("controls", controls), ("ambiguous", ambiguous))}
    check1 = {name: {k: summary(v) for k, v in d.items()} for name, d in st.items()}
    for k in ("hubdep_pairs", "hubdep_share", "share_next_to_boundary"):
        check1[f"mannwhitney_blind_gt_controls_{k}"] = float(
            mannwhitneyu(st["blind"][k], st["controls"][k], alternative="greater").pvalue)
    print("check 1:", json.dumps({k: v for k, v in check1.items() if "mann" in k}))

    # ---- check 2 ----
    idx2 = blind + first_controls
    base = qec_run._shots_from_samples(D, P, dets[idx2], obs[idx2], errs[idx2])
    shots = gv.transform(base, D, P, zx_links="zx")
    shots = [s.clone() for s in shots]
    for s in shots:
        s.x, s.edge_attr = s.x.double(), s.edge_attr.double()
    check2 = {"runs": {}, "autograd_vs_fd": []}
    is_det = np.zeros(N, bool)
    is_det[:b] = True
    pair_ok = is_det[:, None] & is_det[None, :] & ~np.eye(N, dtype=bool)
    for model, seed, wrong in models:
        tr = time.time()
        bt = Batch.from_data_list(shots[:20])
        with torch.no_grad():
            h = node_states(model, bt.x, bt.edge_index, bt.edge_attr)
            lg = logit_from_states(model, h, bt.batch)
            ref, _ = model(bt)
        assert torch.allclose(lg, ref, atol=1e-6), "replica mismatch"
        pred_wrong = ((lg > 0).numpy().astype(int) != y[idx2[:20]])
        stored_wrong = np.array([s in wrong for s in idx2[:20]])
        assert (pred_wrong == stored_wrong).all(), "reloaded model disagrees with the stored run"
        check2["autograd_vs_fd"].append(autograd_check(model, shots[0], 3, 40))
        sums = {}                                   # (d, hubdep) -> [sum log S, count]
        per_shot = []
        for t, s in enumerate(shots):
            S = np.log10(np.clip(sensitivity(model, s), 1e-12, None))
            for dd in (1, 2, 3, 4):
                for hd in (False, True):
                    m = pair_ok & (Dh == dd) & (hubdep_N == hd)
                    if m.any():
                        a = sums.setdefault((dd, hd), [0.0, 0])
                        a[0] += S[m].sum()
                        a[1] += int(m.sum())
            f = np.flatnonzero(dets[idx2[t]])
            m = hubdep[np.ix_(f, f)]
            per_shot.append(float(S[np.ix_(f, f)][m].mean()) if m.any() else None)
        nb = len(blind)
        pb = [v for v in per_shot[:nb] if v is not None]
        pc = [v for v in per_shot[nb:] if v is not None]
        check2["runs"][str(seed)] = {
            "mean_log10_S_by_distance": {f"d{dd}_{'hubdep' if hd else 'local'}":
                                         {"mean": v[0] / v[1], "pairs": v[1]}
                                         for (dd, hd), v in sorted(sums.items())},
            "hubdep_fired_mean_log10_S": {"blind": summary(pb), "controls": summary(pc),
                                          "mannwhitney_blind_lt_controls": float(
                                              mannwhitneyu(pb, pc, alternative="less").pvalue)},
            "seconds": time.time() - tr}
        print(f"run seed {seed}:", json.dumps(check2["runs"][str(seed)], indent=None)[:900])

    out = {"pre_stated": "results/LOG.md, Phase 3, OS1 pre-stated (2026-12-14)",
           "eval_set_sha256": sha, "final_runs": FINAL,
           "sets": {"blind": len(blind), "ambiguous": len(ambiguous), "controls": len(controls),
                    "controls_check2": len(first_controls)},
           "graph": {"nodes": N, "detectors": b, "boundary_degree": len(adj[b]),
                     "hubdep_detector_pairs_share": float(hubdep[:b, :b].sum() / (b * (b - 1)))},
           "check1": check1, "check2": check2, "seconds": time.time() - t0}
    OUT.write_text(json.dumps(out, indent=1))
    print("wrote", OUT.relative_to(REPO), f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()

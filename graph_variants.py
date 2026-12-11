"""Variants of the DEM decoding graph for the architecture ablation (qec_run.py).

The default graph (qec_zx_dataset.build_dem_graph) is untouched; these options
rewrite a list of PyG Data objects into a variant graph. Every variant keeps the
fired bit in x column 0 and is_boundary in x column 4, keeps the labels and aux
targets as they are, and keeps every DEM edge with its original features.

boundary="global"     the original graph: one boundary node, the last node.
boundary="per-round"  one boundary node per detector round. Each boundary
                      half-edge (u, B) becomes (u, B_r) with r = the round (raw
                      detector t coordinate) of detector u. The new boundary
                      nodes are the last nodes, in increasing r, with static
                      features [0, 0, t_norm(r), 1]. Edge features are copied.
sublattice_types      appends one node feature and one edge feature:
                        x[:, 5]          1 for detectors of the label-carrying
                                         sublattice, 0 otherwise (other
                                         sublattice and boundary nodes)
                        edge_attr[:, 6]  1 for boundary edges whose detector is in
                                         the label-carrying sublattice
                      Without the boundary node the decoding graph splits into
                      two components (the two stabilizer types); the
                      label-carrying one is the one containing the observable-
                      flipping edges. Both sublattices are kept.
zx_links="zx"         adds the links the decomposed DEM cuts. A fault whose
                      propagated footprint flips detectors in BOTH sublattices
                      (a Y error, most two-qubit gate faults) is split by
                      decompose_errors into one edge per sublattice, and the graph
                      keeps no trace that the pieces belong together. Without the
                      boundary node the two sublattices are disconnected, so the
                      GNN can only relate them through that one node. This option
                      adds one undirected edge for every (detector in one
                      sublattice, detector in the other) pair that some single
                      fault of the non-decomposed DEM flips together. Edge
                      features use the DEM-edge layout plus one column:
                        w_norm         -log(p / (1 - p)) of the pair's XOR-combined
                                       fault probability, z-scored with the DEM
                                       edges' own mean and std (same scale)
                        dx, dy, dt     as for DEM edges
                        is_boundary    0
                        flips_obs      probability-weighted fraction of the pair's
                                       faults that also flip the logical
                        is_link        1 (0 on every DEM edge), always the LAST column
zx_links="shuffled"   control for "zx": the same number of links with the same
                      (w_norm, flips_obs) values, but each link (a, b) is moved to
                      a cross-sublattice pair that no fault links: (a, b') with b'
                      in b's sublattice, or (a', b) when no such b' is free, at the
                      same time gap and (as close as possible) the same spatial
                      distance (_shuffle_links). Fixed RNG (seed 0), so the control
                      graph is identical for every model seed. It keeps the number,
                      range and weights of the extra edges and removes only the
                      fault structure.
"""
from dataclasses import dataclass

import numpy as np
import torch

BOUNDARY_CHOICES = ("global", "per-round")
ZX_LINK_CHOICES = ("none", "zx", "shuffled")


def feature_dims(sublattice_types: bool, zx_links: str = "none"):
    """(node_in_dim, edge_in_dim) of graphs built with these options."""
    from gnn_models import EDGE_IN_DIM, NODE_IN_DIM
    ni, ne = (NODE_IN_DIM + 1, EDGE_IN_DIM + 1) if sublattice_types else (NODE_IN_DIM, EDGE_IN_DIM)
    return (ni, ne + 1) if zx_links != "none" else (ni, ne)


def _dem_weight_stats(circ):
    """Mean and std of the raw DEM-edge weights, exactly as build_dem_graph merges
    and z-scores them, so link weights land on the same scale."""
    dem = circ.detector_error_model(decompose_errors=True)
    merged = {}
    for inst in dem.flattened():
        if inst.type != "error":
            continue
        p = inst.args_copy()[0]
        comps, comp = [], []
        for t in inst.targets_copy():
            if t.is_separator():
                comps.append(comp)
                comp = []
            else:
                comp.append(t)
        comps.append(comp)
        for cc in comps:
            dets = frozenset(t.val for t in cc if t.is_relative_detector_id())
            if dets:
                pc = merged.get(dets, 0.0)
                merged[dets] = pc + p - 2 * pc * p
    w = []
    for pc in merged.values():
        pc = min(max(pc, 1e-12), 1 - 1e-12)
        w.append(-np.log(pc / (1 - pc)))
    w = np.array(w)
    return w.mean(), (w.std() or 1.0)


def zx_link_pairs(circ, sub):
    """{(a, b): (p_xor, obs_frac)} for every detector pair a < b in different
    sublattices that some single fault of the non-decomposed DEM flips together.
    sub: (num_detectors,) sublattice labels (sublattice_labels)."""
    dem = circ.detector_error_model(decompose_errors=False, flatten_loops=True)
    acc = {}     # pair -> [p_xor, sum p, sum p * flips_obs]
    for inst in dem.flattened():
        if inst.type != "error":
            continue
        p = inst.args_copy()[0]
        dets = [t.val for t in inst.targets_copy() if t.is_relative_detector_id()]
        obs = sum(1 for t in inst.targets_copy() if t.is_logical_observable_id()) % 2
        s1 = [u for u in dets if sub[u] == 1]
        s0 = [u for u in dets if sub[u] == 0]
        for a in s1:
            for b in s0:
                key = (min(a, b), max(a, b))
                r = acc.setdefault(key, [0.0, 0.0, 0.0])
                r[0] = r[0] + p - 2 * r[0] * p
                r[1] += p
                r[2] += p * obs
    return {k: (r[0], r[2] / r[1]) for k, r in acc.items()}


def _shuffle_links(pairs, coords, sub, seed=0):
    """Move each link (a, b), a in sublattice 1, to a cross-sublattice pair that no
    fault links and that no earlier moved link took. First choice: keep a and
    move b to b' in b's sublattice at the same time gap. Sublattice 0 has fewer
    detectors (the first and last rounds only measure sublattice 1), so when no
    such b' is free, keep b and move a to a' in a's sublattice at the same time
    gap. Only when neither exists is the time gap dropped (both sides again).
    Within the chosen set: nearest spatial distance to the original, random
    among ties. Returns {pair: values}, and stores counts of each case in
    _shuffle_links.last_stats."""
    rng = np.random.default_rng(seed)
    true = set(pairs)
    used = set()
    out = []
    stats = {"same_dt_move_b": 0, "same_dt_move_a": 0, "any_dt": 0}

    def free(keep, side, dt):
        res = []
        for c in np.flatnonzero(sub == side):
            k = (min(keep, c), max(keep, c))
            if k in true or k in used:
                continue
            if dt is not None and not np.isclose(abs(coords[keep, 2] - coords[c, 2]), dt):
                continue
            res.append((keep, int(c)))
        return res

    for (u, v) in sorted(pairs):
        a, b = (u, v) if sub[u] == 1 else (v, u)
        dt = abs(coords[a, 2] - coords[b, 2])
        dist = np.hypot(*(coords[a, :2] - coords[b, :2]))
        for case, cand in (("same_dt_move_b", lambda: free(a, sub[b], dt)),
                           ("same_dt_move_a", lambda: free(b, sub[a], dt)),
                           ("any_dt", lambda: free(a, sub[b], None) + free(b, sub[a], None))):
            cand = cand()
            if cand:
                break
        else:
            raise ValueError(f"shuffled links: no free cross-sublattice pair for link {(u, v)}")
        stats[case] += 1
        gap = np.array([abs(np.hypot(*(coords[k, :2] - coords[c, :2])) - dist) for k, c in cand])
        best = [kc for kc, g in zip(cand, gap) if np.isclose(g, gap.min())]
        k, c = best[int(rng.integers(len(best)))]
        key = (min(k, c), max(k, c))
        used.add(key)
        out.append((key, pairs[(u, v)]))
    _shuffle_links.last_stats = stats
    return dict(out)


def _components(n, edges):
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for u, v in edges:
        ru, rv = find(u), find(v)
        if ru != rv:
            parent[ru] = rv
    roots = [find(a) for a in range(n)]
    uniq = {r: i for i, r in enumerate(dict.fromkeys(roots))}
    return np.array([uniq[r] for r in roots])


def sublattice_labels(edge_index, edge_attr, num_detectors):
    """1 for detectors of the label-carrying sublattice, 0 for the other one.

    edge_index / edge_attr: the default graph (boundary node = num_detectors).
    Raises unless the graph without boundary has exactly two components and the
    observable-flipping edges all touch exactly one of them."""
    ei = np.asarray(edge_index)
    ea = np.asarray(edge_attr)
    nd = num_detectors
    inner = (ei[0] < nd) & (ei[1] < nd)
    comp = _components(nd, ei[:, inner].T)
    if comp.max() != 1:
        raise ValueError(f"expected 2 components without the boundary, got {comp.max() + 1}")
    flips = ea[:, 5] > 0.5
    det_end = np.where(ei[0] < nd, ei[0], ei[1])
    comps_with_obs = set(comp[det_end[flips]].tolist())
    if len(comps_with_obs) != 1:
        raise ValueError(f"observable-flipping edges touch components {comps_with_obs}")
    label = comps_with_obs.pop()
    return (comp == label).astype(np.int64)


@dataclass
class GraphSpec:
    boundary: str
    sublattice_types: bool
    num_detectors: int
    num_nodes: int
    boundary_nodes: list          # node indices of the boundary node(s)
    boundary_rounds: list         # raw detector round of each boundary node (per-round)
    static_x: torch.Tensor        # (num_nodes, node_dim) with x[:, 0] = 0
    edge_index: torch.Tensor
    edge_attr: torch.Tensor
    base_edge_index: np.ndarray   # the default graph's, to check inputs against
    sublattice: np.ndarray        # (num_detectors,) labels, see sublattice_labels
    zx_links: str = "none"
    n_links: int = 0              # undirected link edges added (zx_links != "none")


_SPEC_CACHE = {}


def build_spec(d, p, boundary="global", sublattice_types=False, zx_links="none"):
    if boundary not in BOUNDARY_CHOICES:
        raise ValueError(f"boundary must be one of {BOUNDARY_CHOICES}, got {boundary!r}")
    if zx_links not in ZX_LINK_CHOICES:
        raise ValueError(f"zx_links must be one of {ZX_LINK_CHOICES}, got {zx_links!r}")
    key = (d, p, boundary, sublattice_types, zx_links)
    if key in _SPEC_CACHE:
        return _SPEC_CACHE[key]
    from qec_zx_dataset import build_circuit, build_dem_graph
    circ = build_circuit(d, p)
    g = build_dem_graph(circ)
    nd = circ.num_detectors
    b = g.boundary_index
    ei = g.edge_index.copy()
    ea = g.edge_attr.copy()
    static = g.static_node_feat.copy()           # (nd + 1, 4): x, y, t, is_boundary
    sub = sublattice_labels(g.edge_index, g.edge_attr, nd)

    bnodes, brounds = [b], []
    if boundary == "per-round":
        coords = circ.get_detector_coordinates()
        t = np.array([coords[i][2] for i in range(nd)])
        det_end = np.where(ei[0] == b, ei[1], ei[0])
        touches_b = (ei[0] == b) | (ei[1] == b)
        rounds = sorted({float(x) for x in t[det_end[touches_b]]})
        rank = {r: i for i, r in enumerate(rounds)}
        new_b = np.array([nd + rank[float(t[u])] for u in det_end])
        ei[0] = np.where(ei[0] == b, new_b, ei[0])
        ei[1] = np.where(ei[1] == b, new_b, ei[1])
        rows = np.zeros((len(rounds), 4), np.float32)
        for r, i in rank.items():
            rows[i, 2] = static[:nd, 2][t == r][0]       # normalised t of that round
            rows[i, 3] = 1.0
        static = np.concatenate([static[:nd], rows], axis=0)
        bnodes = list(range(nd, nd + len(rounds)))
        brounds = rounds

    n = static.shape[0]
    x = np.concatenate([np.zeros((n, 1), np.float32), static], axis=1)
    if sublattice_types:
        col = np.zeros((n, 1), np.float32)
        col[:nd, 0] = sub
        x = np.concatenate([x, col], axis=1)
        det_end = np.where(ei[0] < nd, ei[0], ei[1])
        ecol = (ea[:, 4] * sub[det_end]).astype(np.float32)[:, None]
        ea = np.concatenate([ea, ecol], axis=1)
    n_links = 0
    if zx_links != "none":
        pairs = zx_link_pairs(circ, sub)
        coords = static[:nd, :3].astype(np.float64)        # normalised x, y, t
        if zx_links == "shuffled":
            pairs = _shuffle_links(pairs, coords, sub)
        w_mean, w_std = _dem_weight_stats(circ)
        rows, src, dst = [], [], []
        for (u, v), (pc, frac) in sorted(pairs.items()):
            pc = min(max(pc, 1e-12), 1 - 1e-12)
            w_n = (-np.log(pc / (1 - pc)) - w_mean) / w_std
            dd = coords[u] - coords[v]
            feat = [w_n, dd[0], dd[1], dd[2], 0.0, frac] + [0.0] * (ea.shape[1] - 6) + [1.0]
            src += [u, v]
            dst += [v, u]
            rows += [feat, feat]
        ea = np.concatenate([ea, np.zeros((ea.shape[0], 1), np.float32)], axis=1)
        ea = np.concatenate([ea, np.array(rows, np.float32)], axis=0)
        ei = np.concatenate([ei, np.array([src, dst], np.int64)], axis=1)
        n_links = len(pairs)
    spec = GraphSpec(boundary, sublattice_types, nd, n, bnodes, brounds,
                     torch.from_numpy(x), torch.from_numpy(ei), torch.from_numpy(ea),
                     g.edge_index, sub, zx_links, n_links)
    _SPEC_CACHE[key] = spec
    return spec


_DS_CACHE = {}


def transform(ds, d, p, boundary="global", sublattice_types=False, zx_links="none"):
    """Rewrite a list of default-graph Data objects into the variant graph.
    Returns `ds` itself when no option is set."""
    if boundary == "global" and not sublattice_types and zx_links == "none":
        return ds
    key = (id(ds), d, p, boundary, sublattice_types, zx_links)
    if key in _DS_CACHE and _DS_CACHE[key][0] is ds:
        return _DS_CACHE[key][1]
    from torch_geometric.data import Data
    spec = build_spec(d, p, boundary, sublattice_types, zx_links)
    nd = spec.num_detectors
    out = []
    for i, g in enumerate(ds):
        if i == 0 and not np.array_equal(g.edge_index.numpy(), spec.base_edge_index):
            raise ValueError("input graphs are not the default d/p decoding graph")
        x = spec.static_x.clone()
        x[:nd, 0] = g.x[:nd, 0]
        out.append(Data(x=x, edge_index=spec.edge_index, edge_attr=spec.edge_attr,
                        y=g.y, raw_target=g.raw_target, zx_target=g.zx_target))
    _DS_CACHE[key] = (ds, out)         # keep ds alive so its id is not reused
    return out

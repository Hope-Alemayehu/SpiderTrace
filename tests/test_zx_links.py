"""ZX links (graph_variants zx_links) and the gated link layer (--link-gate).

  * d=5 links: 352 of them, each joins the two sublattices, and the link set is
    exactly the cross-sublattice detector pairs some single fault of the
    non-decomposed DEM flips together. is_link is the last edge column (0 on DEM
    edges), the DEM part of the graph is the default graph unchanged, and the
    link features follow the DEM-edge layout and weight scale.
  * Shuffled control: same count and values, cross-sublattice, never a true link,
    no duplicates, same time gap at d=5 and d=7, deterministic; d=3 builds too.
  * GatedLinkGINE equals torch_geometric's GINEConv with copied weights when there
    are no link edges, and with link edges at gate 0 (DEM edges only) and gate 1
    (all edges).
  * Defaults unchanged: transform returns the input, the default model is the
    original one, and run_arm / the CLI / the backbone refuse a gate without links.
  * Forward and backward with --link-gate for every arm, finite gradients.
  * FreshTrainSource batches equal the reference with both link variants.
  * qec_run end to end with --zx-links zx/shuffled --link-gate.

    pytest tests/test_zx_links.py
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_geometric")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import torch.nn as nn  # noqa: E402
from torch_geometric.data import Batch  # noqa: E402
from torch_geometric.nn import GINEConv  # noqa: E402

import fresh_data  # noqa: E402
import gnn_models  # noqa: E402
import graph_variants as gv  # noqa: E402
import qec_run  # noqa: E402
from qec_zx_dataset import build_circuit, build_dem_graph  # noqa: E402

D, P, SPLIT = 5, 0.003, 12345


def pair_set(spec):
    ea, ei = spec.edge_attr.numpy(), spec.edge_index.numpy()
    link = ea[:, -1] > 0.5
    return {(min(u, v), max(u, v)) for u, v in ei[:, link].T}


def true_pairs(d, p):
    """Cross-sublattice detector pairs flipped together by one fault of the
    non-decomposed DEM, computed here directly from stim."""
    circ = build_circuit(d, p)
    g = build_dem_graph(circ)
    sub = gv.sublattice_labels(g.edge_index, g.edge_attr, circ.num_detectors)
    out = set()
    for inst in circ.detector_error_model(decompose_errors=False).flattened():
        if inst.type != "error":
            continue
        dets = [t.val for t in inst.targets_copy() if t.is_relative_detector_id()]
        for a in dets:
            for b in dets:
                if a < b and sub[a] != sub[b]:
                    out.add((a, b))
    return out, sub


@pytest.fixture(scope="module")
def base():
    train, _, _ = qec_run.make_datasets(D, P, 2000, SPLIT)
    return train[:256]


# ---------------------------------------------------------------- the links
def test_zx_links_d5():
    spec = gv.build_spec(D, P, zx_links="zx")
    ref, sub = true_pairs(D, P)
    links = pair_set(spec)
    assert spec.n_links == len(links) == len(ref) == 352
    assert links == ref
    assert all(sub[a] != sub[b] for a, b in links)
    ea, ei = spec.edge_attr.numpy(), spec.edge_index.numpy()
    is_link = ea[:, -1] > 0.5
    assert set(np.unique(ea[:, -1])) == {0.0, 1.0}
    assert is_link.sum() == 2 * 352                # both directions
    # The DEM part is the default graph, unchanged, first and in order.
    g0 = gv.build_spec(D, P)
    n0 = g0.edge_index.shape[1]
    assert not is_link[:n0].any() and is_link[n0:].all()
    assert torch.equal(spec.edge_index[:, :n0], g0.edge_index)
    assert torch.equal(spec.edge_attr[:n0, :-1], g0.edge_attr)
    assert torch.equal(spec.static_x, g0.static_x)
    # Link features: DEM-edge layout, no boundary flag, coords difference.
    coords = g0.static_x[:spec.num_detectors, 1:4].numpy()
    for (u, v), row in zip(ei[:, is_link].T, ea[is_link]):
        a, b = min(u, v), max(u, v)
        assert np.allclose(row[1:4], coords[a] - coords[b], atol=1e-6)
        assert row[4] == 0 and 0 <= row[5] <= 1
    assert gv.feature_dims(False, "zx") == (gnn_models.NODE_IN_DIM, gnn_models.EDGE_IN_DIM + 1)
    assert gv.feature_dims(True, "shuffled") == (gnn_models.NODE_IN_DIM + 1,
                                                 gnn_models.EDGE_IN_DIM + 2)


def test_link_weights_on_the_dem_edge_scale():
    """_dem_weight_stats undoes the DEM edges' z-score: mapping their w_norm back
    gives -log(p / (1 - p)) of the merged decomposed-DEM probabilities."""
    circ = build_circuit(D, P)
    g = build_dem_graph(circ)
    mean, std = gv._dem_weight_stats(circ)
    raw = g.edge_attr[::2, 0].astype(np.float64) * std + mean     # one per undirected edge
    merged = {}
    for inst in circ.detector_error_model(decompose_errors=True).flattened():
        if inst.type != "error":
            continue
        p = inst.args_copy()[0]
        comp = []
        for t in list(inst.targets_copy()) + [None]:
            if t is None or t.is_separator():
                key = frozenset(c.val for c in comp if c.is_relative_detector_id())
                if key:
                    pc = merged.get(key, 0.0)
                    merged[key] = pc + p - 2 * pc * p
                comp = []
            else:
                comp.append(t)
    ref = np.array([-np.log(q / (1 - q)) for q in merged.values()])
    assert np.allclose(np.sort(raw), np.sort(ref), rtol=1e-5)


# ---------------------------------------------------------------- shuffled control
@pytest.mark.parametrize("d", [5, 7])
def test_shuffled_control(d):
    zx = gv.build_spec(d, P, zx_links="zx")
    sh = gv.build_spec(d, P, zx_links="shuffled")
    ref, sub = true_pairs(d, P)
    links = pair_set(sh)
    assert sh.n_links == zx.n_links == len(links)
    assert all(sub[a] != sub[b] for a, b in links)
    assert not links & ref
    ea_z, ea_s = zx.edge_attr.numpy(), sh.edge_attr.numpy()
    lz, ls = ea_z[:, -1] > 0.5, ea_s[:, -1] > 0.5
    # Same multiset of weights and observable fractions, same time gaps.
    for col in (0, 5):
        assert np.array_equal(np.sort(ea_z[lz, col]), np.sort(ea_s[ls, col]))
    assert np.allclose(np.sort(np.abs(ea_z[lz, 3])), np.sort(np.abs(ea_s[ls, 3])), atol=1e-6)
    # DEM part identical to the zx graph.
    n0 = int((~lz).sum())
    assert torch.equal(sh.edge_index[:, :n0], zx.edge_index[:, :n0])
    assert torch.equal(sh.edge_attr[:n0], zx.edge_attr[:n0])


def test_shuffled_is_deterministic_and_builds_at_d3():
    circ = build_circuit(D, P)
    g = build_dem_graph(circ)
    sub = gv.sublattice_labels(g.edge_index, g.edge_attr, circ.num_detectors)
    pairs = gv.zx_link_pairs(circ, sub)
    coords = g.static_node_feat[:circ.num_detectors, :3].astype(np.float64)
    a = gv._shuffle_links(pairs, coords, sub)
    b = gv._shuffle_links(pairs, coords, sub)
    assert a == b and len(a) == len(pairs)
    assert gv._shuffle_links(pairs, coords, sub, seed=1) != a
    s3 = gv.build_spec(3, P, zx_links="shuffled")         # sublattice 0 has 8 detectors
    assert s3.n_links == gv.build_spec(3, P, zx_links="zx").n_links == 40
    assert not pair_set(s3) & true_pairs(3, P)[0]


# ---------------------------------------------------------------- the gated layer
def make_pair(hidden=16, edge_dim=7):
    torch.manual_seed(0)
    mlp = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, hidden))
    ref = GINEConv(mlp, train_eps=True, edge_dim=edge_dim)
    gated = gnn_models.GatedLinkGINE(nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(),
                                                   nn.Linear(hidden, hidden)),
                                     hidden, edge_dim)
    with torch.no_grad():
        ref.eps.fill_(0.3)
    sd = {k: v for k, v in ref.state_dict().items()}
    missing, unexpected = gated.load_state_dict(sd, strict=False)
    assert set(missing) == {"gate.weight", "gate.bias"} and not unexpected
    return ref, gated


def graph(n=30, e=80, l=20, hidden=16, edge_dim=7, seed=1):
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(n, hidden, generator=gen)
    ei = torch.randint(0, n, (2, e), generator=gen)
    ea = torch.randn(e, edge_dim, generator=gen)
    li = torch.randint(0, n, (2, l), generator=gen)
    la = torch.randn(l, edge_dim, generator=gen)
    return x, ei, ea, li, la


def test_gated_equals_gineconv_without_links():
    ref, gated = make_pair()
    x, ei, ea, li, la = graph()
    with torch.no_grad():
        nn.init.normal_(gated.gate.weight)               # gate value cannot matter
        out = gated(x, ei, ea, li[:, :0], la[:0])
    assert torch.allclose(out, ref(x, ei, ea), atol=1e-6)
    assert gated.last_gate.shape == (x.shape[0], 1)


@pytest.mark.parametrize("bias,which", [(-40.0, "dem"), (40.0, "all")])
def test_gated_limits(bias, which):
    ref, gated = make_pair()
    x, ei, ea, li, la = graph()
    with torch.no_grad():
        gated.gate.bias.fill_(bias)
        out = gated(x, ei, ea, li, la)
        want = ref(x, ei, ea) if which == "dem" else \
            ref(x, torch.cat([ei, li], 1), torch.cat([ea, la], 0))
    assert torch.allclose(out, want, atol=1e-5)


def test_gate_starts_at_one_half():
    _, gated = make_pair()
    x, ei, ea, li, la = graph()
    gated(x, ei, ea, li, la)
    assert torch.allclose(gated.last_gate, torch.full_like(gated.last_gate, 0.5))


# ---------------------------------------------------------------- defaults and guards
def test_defaults_unchanged(base):
    assert gv.transform(base, D, P) is base
    assert gv.transform(base, D, P, zx_links="none") is base
    assert gv.feature_dims(False) == (gnn_models.NODE_IN_DIM, gnn_models.EDGE_IN_DIM)
    for kind in ("A", "Raw", "ZX"):
        qec_run._seed_all(0)
        m = qec_run.build_model(kind, d=D)
        qec_run._seed_all(0)
        e = qec_run.build_model(kind, d=D, link_gate=False, link_col=None)
        assert list(m.state_dict()) == list(e.state_dict())
        assert all(torch.equal(v, e.state_dict()[k]) for k, v in m.state_dict().items())
        assert all(type(c) is GINEConv for c in m.backbone.convs)


def test_guards():
    with pytest.raises(ValueError):
        gnn_models.GNNBackbone(link_gate=True)
    with pytest.raises(ValueError):
        gv.build_spec(D, P, zx_links="bogus")
    with pytest.raises(ValueError, match="link_gate"):
        qec_run.run_arm("A", 3, 0.01, 1000, SPLIT, [0], [0.1], 1, "cpu", link_gate=True)


def test_parameter_counts():
    _, ne = gv.feature_dims(False, "zx")
    kw = dict(d=D, residual=True, norm="layer", edge_in_dim=ne)
    c4 = qec_run.build_model("A", d=D, residual=True, norm="layer")
    ungated = qec_run.build_model("A", **kw)
    gated = qec_run.build_model("A", **kw, link_gate=True, link_col=ne - 1)
    n = [sum(t.numel() for t in m.parameters()) for m in (c4, ungated, gated)]
    h, L = gnn_models.HIDDEN, gnn_models.NUM_MP_LAYERS
    assert n[1] - n[0] == L * h               # one more edge input column per layer
    assert n[2] - n[1] == L * (h + 1)         # the gates: 97 per layer
    assert all(isinstance(c, gnn_models.GatedLinkGINE) for c in gated.backbone.convs)


@pytest.mark.parametrize("zx_links", ["zx", "shuffled"])
@pytest.mark.parametrize("kind", ["A", "Raw", "ZX"])
def test_forward_backward(kind, zx_links, base):
    ds = gv.transform(base, D, P, zx_links=zx_links)
    batch = Batch.from_data_list(ds)
    _, ne = gv.feature_dims(False, zx_links)
    qec_run._seed_all(0)
    aux = qec_run._data_qubits_for(D)
    m = qec_run.build_model(kind, d=D, aux_qubits=aux, residual=True, norm="layer",
                            edge_in_dim=ne, link_gate=True, link_col=ne - 1)
    m.train()
    loss = gnn_models.compute_loss(m, batch, nn.BCEWithLogitsLoss(), lambda_aux=0.1)
    loss.backward()
    assert torch.isfinite(loss)
    for name, t in m.named_parameters():
        assert t.grad is not None, f"no gradient for {name}"
        assert torch.isfinite(t.grad).all(), f"non-finite gradient for {name}"
    assert any(t.grad.abs().sum() > 0 for n, t in m.named_parameters() if "gate" in n)
    stats = qec_run.link_gate_stats(m, ds, "cpu")
    assert len(stats["mean_gate_linked_nodes"]) == gnn_models.NUM_MP_LAYERS
    assert qec_run.link_gate_stats(qec_run.build_model("A", d=D), base, "cpu") is None


# ---------------------------------------------------------------- fresh data
FD, FP, FN, FBS = 3, 0.01, 1000, 256
FIELDS = ("x", "edge_index", "edge_attr", "y", "batch", "ptr")


@pytest.mark.parametrize("zx_links", ["zx", "shuffled"])
def test_fresh_batches_equal_reference(zx_links):
    variant = dict(zx_links=zx_links)
    base_seed = fresh_data.resolve_fresh_seed_base(SPLIT)
    _, val, _ = qec_run.make_datasets(FD, FP, 1000, SPLIT)
    template = gv.transform([val[0]], FD, FP, **variant)[0]
    src = fresh_data.FreshTrainSource(FD, FP, FN, base_seed, template, FBS,
                                      aux_key="zx_target", chunk=qec_run._FRESH_SHOT_CHUNK)
    src.set_fresh_epoch(2)
    shots = gv.transform(qec_run._fresh_shots(FD, FP, FN, base_seed + 2), FD, FP, **variant)
    ref = [Batch.from_data_list(shots[a:a + FBS]) for a in range(0, FN, FBS)]
    mine = list(src)
    assert len(mine) == len(ref) == 4
    for b, r in zip(mine, ref):
        for k in FIELDS + ("zx_target",):
            assert b[k].dtype == r[k].dtype, k
            assert torch.equal(b[k], r[k]), k


# ---------------------------------------------------------------- end to end
CLI = ["qec_run.py", "--d", "3", "--p", "0.01", "--shots", "1000", "--seeds", "0",
       "--epochs", "2", "--lambdas", "0.1", "--device", "cpu", "--residual", "--norm", "layer"]


@pytest.mark.parametrize("zx_links,arms", [("zx", ["A"]), ("shuffled", ["A", "ZX"])])
def test_cli(zx_links, arms, tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", CLI + ["--arms", *arms, "--outdir", str(tmp_path),
                                            "--zx-links", zx_links, "--link-gate",
                                            "--big-test-shots", "500"])
    qec_run.main()
    (f,) = Path(tmp_path).glob("run_*.json")
    r = json.loads(f.read_text())
    cfg = r["provenance"]["config"]
    assert cfg["zx_links"] == zx_links and cfg["link_gate"] is True
    _, ne = gv.feature_dims(False, zx_links)
    for arm in arms:
        a = r["arms"][arm]
        assert a["graph"]["zx_links"] == zx_links
        assert a["model"]["link_gate"] is True and a["model"]["link_col"] == ne - 1
        assert a["model"]["edge_in_dim"] == ne
        st = a["selected_per_seed"][0]["link_gate_test"]
        assert all(0 < g < 1 for g in st["mean_gate_linked_nodes"])
        assert "zero_fired" in r["big_test"]["arms"][arm]["0"]


def test_cli_default_records_no_link_keys(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", CLI + ["--arms", "A", "--outdir", str(tmp_path),
                                            "--no-save-models"])
    qec_run.main()
    (f,) = Path(tmp_path).glob("run_*.json")
    r = json.loads(f.read_text())
    a = r["arms"]["A"]
    assert "zx_links" not in a["graph"] and "link_gate" not in a["model"]
    assert "link_gate_test" not in a["selected_per_seed"][0]


def test_cli_link_gate_needs_links(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "argv", CLI + ["--arms", "A", "--outdir", str(tmp_path),
                                            "--link-gate"])
    with pytest.raises(SystemExit):
        qec_run.main()

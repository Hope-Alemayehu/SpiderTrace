"""--conv gcn: GCNConv with the matching weight as edge weight (gnn_models.GatedLinkGCN).

    pytest tests/test_gcn_conv.py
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

import graph_variants as gv  # noqa: E402
import qec_run  # noqa: E402
from gnn_models import GatedLinkGCN  # noqa: E402
from qec_zx_dataset import build_circuit  # noqa: E402

D, P = 3, 0.003


def gcn_model(link_gate=True, seed=0):
    node_in, edge_in = gv.feature_dims(False, "zx")
    w_mean, w_std = gv._dem_weight_stats(build_circuit(D, P))
    torch.manual_seed(seed)
    return qec_run.build_model(
        "A", d=D, norm="layer", residual=True, node_in_dim=node_in, edge_in_dim=edge_in,
        link_gate=link_gate, link_col=edge_in - 1, conv="gcn",
        w_mean=float(w_mean), w_std=float(w_std)).eval()


def a_graph(seed=0):
    from torch_geometric.data import Batch, Data
    spec = gv.build_spec(D, P, zx_links="zx")
    x = spec.static_x.clone()
    rng = np.random.default_rng(seed)
    x[:spec.num_detectors, 0] = torch.from_numpy(
        (rng.random(spec.num_detectors) < 0.15).astype(np.float32))
    return spec, Batch.from_data_list([Data(x=x, edge_index=spec.edge_index,
                                            edge_attr=spec.edge_attr.clone())])


def test_gated_gcn_without_links_is_gcnconv():
    from torch_geometric.nn import GCNConv
    torch.manual_seed(0)
    n, h = 12, 8
    x = torch.randn(n, h)
    ei = torch.randint(0, n, (2, 40))
    w = torch.rand(40) + 0.1
    ref = GCNConv(h, h)
    mine = GatedLinkGCN(h)
    mine.conv.load_state_dict(ref.state_dict())
    empty_ei, empty_w = torch.zeros(2, 0, dtype=torch.long), torch.zeros(0)
    assert torch.allclose(mine(x, ei, w, empty_ei, empty_w), ref(x, ei, w), atol=1e-6)


def test_raw_matching_weights_are_recovered_and_positive():
    spec, _ = a_graph()
    w_mean, w_std = gv._dem_weight_stats(build_circuit(D, P))
    raw = spec.edge_attr[:, 0].double() * w_std + w_mean
    assert (raw > 0).all()
    # Every weight is -log(pc / (1 - pc)) for some pc in (0, 0.5): spot-check range.
    pc = 1 / (1 + torch.exp(raw))
    assert (pc > 0).all() and (pc < 0.5).all()


def test_gcn_ignores_every_edge_feature_but_the_weight():
    """What GCN cannot see: changing dx, dy, dt, is_boundary_edge or flips_obs on
    every edge leaves its output unchanged; GINE's output changes."""
    spec, b = a_graph()
    model = gcn_model()
    with torch.no_grad():
        base = model(b)[0]
        b2 = b.clone()
        b2.edge_attr[:, 1:6] = torch.randn_like(b2.edge_attr[:, 1:6])
        assert torch.equal(model(b2)[0], base)
        b3 = b.clone()
        b3.edge_attr[:, 0] += 0.5                      # the weight itself: visible
        assert not torch.equal(model(b3)[0], base)

    node_in, edge_in = gv.feature_dims(False, "zx")
    torch.manual_seed(0)
    gine = qec_run.build_model("A", d=D, norm="layer", residual=True, node_in_dim=node_in,
                               edge_in_dim=edge_in, link_gate=True,
                               link_col=edge_in - 1).eval()
    with torch.no_grad():
        assert not torch.equal(gine(b2)[0], gine(b)[0])


def test_gcn_gate_reads_links():
    spec, b = a_graph()
    model = gcn_model()
    for c in model.backbone.convs:
        torch.nn.init.constant_(c.gate.bias, 5.0)      # gate open
    with torch.no_grad():
        open_ = model(b)[0]
        for c in model.backbone.convs:
            torch.nn.init.constant_(c.gate.bias, -50.0)  # gate shut
        shut = model(b)[0]
        # Shut gate = the same model on the graph without its link edges.
        is_link = b.edge_attr[:, -1] > 0.5
        b_nolink = b.clone()
        b_nolink.edge_index = b.edge_index[:, ~is_link]
        b_nolink.edge_attr = b.edge_attr[~is_link]
        assert torch.allclose(model(b_nolink)[0], shut, atol=1e-5)
    assert not torch.allclose(open_, shut)


def test_tag_unchanged_by_default_conv():
    """The d=7 180-epoch checkpoint (checkpoint_57cf0cb384e9) was written before
    --conv existed. Its config, adding conv=gine, still gives its tag."""
    cfg = {"arms": ["A"], "aux_class_weight": "none", "aux_data_qubits_only": False,
           "big_test_seed": None, "big_test_shots": None, "boundary": "global", "d": 7,
           "depth": None, "epochs": 180,
           "eval_set": "data/eval_d7_p0.003_seed12347_200k.npz",
           "expect_mwpm_errors": 8, "extra_train_seed": None, "fresh_train": True,
           "fresh_train_seed": None, "grad_clip": 1.0, "head": "linear",
           "lambdas": [0.01, 0.05, 0.1, 0.5, 1.0], "link_gate": True, "lr": 0.001,
           "lr_min": 1e-05, "lr_schedule": "cosine", "no_save_models": False,
           "norm": "layer", "p": 0.003, "patience": 180, "readout": "add-mean-max",
           "residual": True, "seeds": [0], "shots": 50000, "split_seed": 12345,
           "sublattice_types": False, "train_shots": 300000, "zx_links": "zx"}
    assert qec_run.checkpoint_tag(cfg) == "57cf0cb384e9"
    assert qec_run.checkpoint_tag({**cfg, "conv": "gine"}) == "57cf0cb384e9"
    assert qec_run.checkpoint_tag({**cfg, "conv": "gcn"}) != "57cf0cb384e9"


def test_cli_gcn_run(tmp_path, monkeypatch):
    """The full command path at d=3 on CPU: trains, records conv and the weight
    stats in the model config, and the saved weights reload."""
    monkeypatch.setattr(sys, "argv", [
        "qec_run.py", "--d", "3", "--p", "0.003", "--shots", "1000", "--split-seed",
        "12345", "--fresh-train", "--train-shots", "600", "--arms", "A", "--seeds", "0",
        "--residual", "--norm", "layer", "--zx-links", "zx", "--link-gate",
        "--conv", "gcn", "--epochs", "2", "--patience", "2", "--lr-schedule", "cosine",
        "--lr-min", "1e-5", "--grad-clip", "1.0", "--device", "cpu",
        "--outdir", str(tmp_path)])
    qec_run.main()
    (f,) = sorted(Path(tmp_path).glob("run_*.json"))
    r = json.loads(f.read_text())
    m = r["arms"]["A"]["model"]
    assert m["conv"] == "gcn" and m["w_std"] > 0 and m["link_gate"]
    assert r["provenance"]["config"]["conv"] == "gcn"
    ck = torch.load(f.with_name(f.stem + "_weights") / "A_seed0.pt", weights_only=False)
    hp = {k: v for k, v in ck["model"].items() if k != "n_params"}
    model = qec_run.build_model("A", d=3, **hp)
    model.load_state_dict(ck["state_dict"])
    assert any(isinstance(c, GatedLinkGCN) for c in model.backbone.convs)

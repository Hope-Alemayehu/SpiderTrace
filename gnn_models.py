"""
gnn_models.py
=============
Three GNN decoders that share an IDENTICAL message-passing backbone and differ
only in auxiliary supervision, for the GNN-A / GNN-Raw / GNN-ZX study driven by
the data pipeline in ``qec_zx_dataset.py``.

    GNN_A   : backbone -> logical-flip head only            (no aux head)
    GNN_Raw : backbone -> flip head + aux head on raw_target (un-propagated Pauli)
    GNN_ZX  : backbone -> flip head + aux head on zx_target  (ZX-propagated Pauli)

The aux head exists only at training time; it is discarded at inference, so all
three models use the SAME forward path (syndrome graph -> flip logit) at eval.

Inputs (batched torch_geometric.data.Batch from qec_zx_dataset.to_pyg_list).
Each graph is the fixed DEM-derived decoding graph (one node per detector plus
one boundary node); only the ``fired`` node feature varies per shot:
    x          (num_nodes, 5)            [fired, x, y, t, is_boundary]
    edge_index (2, num_edges)
    edge_attr  (num_edges, 6)            [w_norm, dx, dy, dt, is_boundary_edge, flips_obs]
    batch      (num_nodes,)              graph assignment
    y          (B,)                      logical flip label (long, (1,) per graph)
    raw_target (B, num_qubits, 4)        one-hot Pauli {I,X,Y,Z}
    zx_target  (B, num_qubits, 4)        one-hot Pauli {I,X,Y,Z}

CLI:
    python gnn_models.py --dry-run
    python gnn_models.py --d 3 --p 0.01 --shots 20000 --seeds 0 1 2
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import statistics
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import WeightedRandomSampler
from torch_geometric.loader import DataLoader
from torch_geometric.nn import (
    GINEConv,
    global_add_pool,
    global_max_pool,
    global_mean_pool,
)

from qec_zx_dataset import (
    build_circuit,
    build_fault_tables,
    sample_tuples,
    to_pyg_list,
)

NODE_IN_DIM = 5        # [fired, x, y, t, is_boundary]  (DEM decoding graph)
EDGE_IN_DIM = 6        # [w_norm, dx, dy, dt, is_boundary_edge, flips_obs]
HIDDEN = 96
NUM_PAULI = 4          # {I, X, Y, Z}
NUM_MP_LAYERS = 4      # read at backbone-construction time; override via --mp-layers
READOUT_DIM = HIDDEN * 3   # default readout (add + mean + max) -> 288; see GNNBackbone.out_dim

# Backbone options. The first entry of each is the default and the original behaviour.
#   norm:    "none"  -> conv -> ReLU (unnormalized; activations grow with depth)
#            "layer" -> conv -> LayerNorm -> ReLU, one LayerNorm per layer
#   readout: "add-mean-max" -> concat(add, mean, max) pooling (3 * hidden)
#            "mean-max"     -> concat(mean, max) pooling (2 * hidden). Every graph
#                              has the same nodes, so add pool = num_nodes * mean
#                              pool: dropping it loses no information, only scale.
#            "fired"        -> concat(mean, max) over FIRED detector nodes only
#                              (2 * hidden). A shot with no fired detector gets a
#                              learned constant "empty" vector instead.
#   head:    "linear" -> Linear(out_dim, 1) flip head
#            "mlp"    -> out_dim -> 128 -> 64 -> 1 with ReLU (flip head only; the
#                        aux head stays linear)
#   residual: False -> x = relu(norm(conv(x)))
#             True  -> x = x + relu(norm(conv(x)))
NORM_CHOICES = ("none", "layer")
READOUT_CHOICES = ("add-mean-max", "mean-max", "fired")
HEAD_CHOICES = ("linear", "mlp")
CONV_CHOICES = ("gine", "gcn")
_POOLS = {"add-mean-max": (global_add_pool, global_mean_pool, global_max_pool),
          "mean-max": (global_mean_pool, global_max_pool),
          "fired": (global_mean_pool, global_max_pool)}


class GatedLinkGINE(nn.Module):
    """GINEConv on the DEM edges plus a gated sum over the ZX link edges
    (graph_variants zx_links), for --link-gate:

        out_i = mlp((1 + eps) x_i + sum_{DEM j->i} relu(x_j + W e_ji)
                                  + g_i * sum_{link j->i} relu(x_j + W e_ji)),
        g_i   = sigmoid(w . x_i + b)

    With no link edges this is exactly torch_geometric's GINEConv(mlp,
    train_eps=True, edge_dim) (tests/test_zx_links.py checks it with copied
    weights). The gate adds hidden + 1 parameters per layer and starts at 0.5:
    each node learns, from its own state, how much to listen to the faults that
    tie it to the other sublattice.
    """

    def __init__(self, mlp: nn.Module, hidden: int, edge_dim: int):
        super().__init__()
        from torch_geometric.nn import Linear as PygLinear
        self.nn = mlp
        self.eps = nn.Parameter(torch.zeros(1))
        self.lin = PygLinear(edge_dim, hidden)      # as GINEConv builds it
        self.gate = nn.Linear(hidden, 1)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)
        self.last_gate = None                       # (num_nodes, 1) gate of the last forward

    def _agg(self, x, edge_index, edge_attr):
        msg = F.relu(x[edge_index[0]] + self.lin(edge_attr))
        return torch.zeros_like(x).index_add_(0, edge_index[1], msg)

    def forward(self, x, dem_ei, dem_ea, link_ei, link_ea):
        g = torch.sigmoid(self.gate(x))
        self.last_gate = g.detach()
        out = (1 + self.eps) * x + self._agg(x, dem_ei, dem_ea) + g * self._agg(x, link_ei, link_ea)
        return self.nn(out)


class GatedLinkGCN(nn.Module):
    """GCNConv on the DEM edges plus a gated GCN sum over the ZX link edges, for
    --conv gcn --link-gate (the GCN counterpart of GatedLinkGINE):

        out = sum_{DEM j->i, self loop} n_ji W x_j
              + g_i * sum_{link j->i} n'_ji W x_j  + b,      g_i = sigmoid(w . x_i + c)

    n and n' are GCN's symmetric normalisation (gcn_norm) of the scalar edge
    weights, on the DEM edges with self loops and on the link edges without. One
    weight matrix W serves both, as one GCNConv would. With no link edges this is
    exactly torch_geometric's GCNConv(hidden, hidden) (tests/test_gcn_conv.py checks
    it with copied weights). The edge weight is the only thing GCN reads of an edge.
    """

    def __init__(self, hidden: int):
        super().__init__()
        from torch_geometric.nn import GCNConv
        self.conv = GCNConv(hidden, hidden)
        self.gate = nn.Linear(hidden, 1)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)
        self.last_gate = None

    def forward(self, x, dem_ei, dem_w, link_ei, link_w):
        from torch_geometric.nn.conv.gcn_conv import gcn_norm
        g = torch.sigmoid(self.gate(x))
        self.last_gate = g.detach()
        xw = self.conv.lin(x)
        n = x.size(0)
        ei, w = gcn_norm(dem_ei, dem_w, n, add_self_loops=True)
        out = torch.zeros_like(xw).index_add_(0, ei[1], w[:, None] * xw[ei[0]])
        if link_ei.numel():
            lei, lw = gcn_norm(link_ei, link_w, n, add_self_loops=False)
            out = out + g * torch.zeros_like(xw).index_add_(0, lei[1], lw[:, None] * xw[lei[0]])
        return out + self.conv.bias


def make_flip_head(in_dim: int, head: str = "linear") -> nn.Module:
    if head == "linear":
        return nn.Linear(in_dim, 1)
    if head == "mlp":
        return nn.Sequential(nn.Linear(in_dim, 128), nn.ReLU(),
                             nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))
    raise ValueError(f"head must be one of {HEAD_CHOICES}, got {head!r}")


# --------------------------------------------------------------------------- #
# Shared backbone
# --------------------------------------------------------------------------- #
class GNNBackbone(nn.Module):
    """4x GINEConv (hidden=96) + global pooling -> graph vector of size out_dim.

    Defaults (norm="none", readout="add-mean-max", residual=False, the original
    input dims) give the original 288-dim backbone, parameter for parameter.
    node_in_dim / edge_in_dim grow when graph_variants adds feature columns
    (--sublattice-types); the fired bit stays column 0 of x either way.
    """

    def __init__(self, hidden: int = HIDDEN, num_layers: Optional[int] = None,
                 dropout: float = 0.1, norm: str = "none",
                 readout: str = "add-mean-max", residual: bool = False,
                 node_in_dim: int = NODE_IN_DIM, edge_in_dim: int = EDGE_IN_DIM,
                 link_gate: bool = False, link_col: Optional[int] = None,
                 conv: str = "gine", w_mean: Optional[float] = None,
                 w_std: Optional[float] = None):
        super().__init__()
        # conv: "gine" (default, the original model) or "gcn" (--conv gcn): GCNConv
        # with the matching weight -log(p/(1-p)) as its scalar edge weight, and no
        # other edge feature. Edge column 0 holds that weight z-scored, so the raw
        # weight is col0 * w_std + w_mean (graph_variants._dem_weight_stats for the
        # run's d and p; positive for every edge).
        if conv not in CONV_CHOICES:
            raise ValueError(f"conv must be one of {CONV_CHOICES}, got {conv!r}")
        if conv == "gcn" and (w_mean is None or w_std is None):
            raise ValueError("conv='gcn' needs w_mean and w_std")
        self.conv = conv
        self.w_mean, self.w_std = w_mean, w_std
        # link_gate: message passing with GatedLinkGINE, which reads the ZX link
        # edges (edge_attr[:, link_col] == 1) through a learned gate and the DEM
        # edges exactly as GINEConv does. Needs a graph built with zx_links.
        if link_gate and link_col is None:
            raise ValueError("link_gate needs link_col (a graph with zx_links)")
        self.link_gate = link_gate
        self.link_col = link_col
        if norm not in NORM_CHOICES:
            raise ValueError(f"norm must be one of {NORM_CHOICES}, got {norm!r}")
        if readout not in READOUT_CHOICES:
            raise ValueError(f"readout must be one of {READOUT_CHOICES}, got {readout!r}")
        # Read the module global at construction time (not as a default-arg bound
        # at def time) so --mp-layers can set NUM_MP_LAYERS before models are built.
        if num_layers is None:
            num_layers = NUM_MP_LAYERS
        self.dropout = dropout
        self.norm = norm
        self.readout = readout
        self.residual = residual
        self.node_encoder = nn.Linear(node_in_dim, hidden)
        self.convs = nn.ModuleList()
        for _ in range(num_layers):
            # Each GINEConv uses a 2-layer MLP with ReLU.
            mlp = nn.Sequential(
                nn.Linear(hidden, hidden),
                nn.ReLU(),
                nn.Linear(hidden, hidden),
            )
            # edge_dim projects the edge features to `hidden` internally.
            if conv == "gcn":
                from torch_geometric.nn import GCNConv
                self.convs.append(GatedLinkGCN(hidden) if link_gate
                                  else GCNConv(hidden, hidden))
            elif link_gate:
                self.convs.append(GatedLinkGINE(mlp, hidden, edge_in_dim))
            else:
                self.convs.append(GINEConv(mlp, train_eps=True, edge_dim=edge_in_dim))
        # Empty unless norm="layer", so the default model has exactly the original
        # parameters and state_dict keys.
        self.norms = nn.ModuleList(
            [nn.LayerNorm(hidden) for _ in range(num_layers)] if norm == "layer" else [])
        self.out_dim = hidden * len(_POOLS[readout])
        if readout == "fired":
            # Graph vector for shots with no fired detector: learned, starts at 0.
            self.empty = nn.Parameter(torch.zeros(self.out_dim))

    def forward(self, x, edge_index, edge_attr, batch) -> torch.Tensor:
        fired = x[:, 0] > 0.5          # input column 0; the boundary is never fired
        x = self.node_encoder(x)
        if self.link_gate:
            is_link = edge_attr[:, self.link_col] > 0.5
            dem = (edge_index[:, ~is_link], edge_attr[~is_link])
            link = (edge_index[:, is_link], edge_attr[is_link])
        if self.conv == "gcn":
            # GCN reads one scalar per edge: the raw matching weight.
            raw = lambda ea: ea[:, 0] * self.w_std + self.w_mean
            if self.link_gate:
                dem, link = (dem[0], raw(dem[1])), (link[0], raw(link[1]))
            else:
                edge_attr = raw(edge_attr)
        for i, conv in enumerate(self.convs):
            h = conv(x, *dem, *link) if self.link_gate else conv(x, edge_index, edge_attr)
            if self.norms:
                h = self.norms[i](h)
            h = F.relu(h)
            h = F.dropout(h, p=self.dropout, training=self.training)
            x = x + h if self.residual else h
        if self.readout == "fired":
            graph = self._fired_pool(x, batch, fired)
        else:
            graph = torch.cat([pool(x, batch) for pool in _POOLS[self.readout]], dim=1)
        return F.dropout(graph, p=self.dropout, training=self.training)

    def _fired_pool(self, x, batch, fired):
        n_graphs = int(batch.max()) + 1 if batch.numel() else 0
        bf = batch[fired]
        xf = x[fired]
        graph = torch.cat([pool(xf, bf, size=n_graphs) for pool in _POOLS["fired"]], dim=1)
        has = torch.zeros(n_graphs, dtype=torch.bool, device=x.device)
        has[bf] = True
        return torch.where(has[:, None], graph, self.empty.expand_as(graph))


# --------------------------------------------------------------------------- #
# Models
# --------------------------------------------------------------------------- #
class GNN_A(nn.Module):
    """Backbone -> logical-flip head. No auxiliary supervision."""

    has_aux = False

    def __init__(self, num_qubits: int, dropout: float = 0.1, norm: str = "none",
                 readout: str = "add-mean-max", head: str = "linear", **backbone_kw):
        super().__init__()
        self.num_qubits = num_qubits
        self.backbone = GNNBackbone(dropout=dropout, norm=norm, readout=readout,
                                    **backbone_kw)
        self.flip_head = make_flip_head(self.backbone.out_dim, head)

    def forward(self, data):
        g = self.backbone(data.x, data.edge_index, data.edge_attr, data.batch)
        flip_logit = self.flip_head(g).view(-1)        # raw logit (no sigmoid)
        return flip_logit, None


class _GNNWithAux(nn.Module):
    """Backbone + flip head + per-qubit Pauli auxiliary head.

    ``aux_qubits`` optionally restricts the aux head to a SUBSET of qubit slots
    (e.g. data qubits only). When it is None the head covers all ``num_qubits``
    slots, which is the original behaviour. The targets in the dataset always
    carry all ``num_qubits`` slots; the subset is selected inside _aux_loss, so
    the data pipeline does not need to know about this.
    """

    has_aux = True
    aux_key = ""    # "raw_target" or "zx_target"

    def __init__(self, num_qubits: int, dropout: float = 0.1,
                 aux_qubits: Optional[List[int]] = None, norm: str = "none",
                 readout: str = "add-mean-max", head: str = "linear", **backbone_kw):
        super().__init__()
        self.num_qubits = num_qubits
        self.backbone = GNNBackbone(dropout=dropout, norm=norm, readout=readout,
                                    **backbone_kw)
        self.flip_head = make_flip_head(self.backbone.out_dim, head)
        if aux_qubits is None:
            self.aux_slots = num_qubits
        else:
            self.aux_slots = len(aux_qubits)
            # buffer so it follows the model across .to(device) and state_dict
            self.register_buffer(
                "aux_index", torch.as_tensor(list(aux_qubits), dtype=torch.long))
        self.aux_head = nn.Linear(self.backbone.out_dim, self.aux_slots * NUM_PAULI)

    def forward(self, data):
        g = self.backbone(data.x, data.edge_index, data.edge_attr, data.batch)
        flip_logit = self.flip_head(g).view(-1)
        aux_logits = self.aux_head(g).view(-1, self.aux_slots, NUM_PAULI)
        return flip_logit, aux_logits


class GNN_Raw(_GNNWithAux):
    aux_key = "raw_target"


class GNN_ZX(_GNNWithAux):
    aux_key = "zx_target"


MODEL_REGISTRY = {"A": GNN_A, "Raw": GNN_Raw, "ZX": GNN_ZX}


# --------------------------------------------------------------------------- #
# Loss
# --------------------------------------------------------------------------- #
def _aux_loss(aux_logits: torch.Tensor, target_onehot: torch.Tensor,
              num_qubits: int, weight: Optional[torch.Tensor] = None,
              qubit_idx: Optional[torch.Tensor] = None) -> torch.Tensor:
    """(1 / num_slots) * sum_q CrossEntropy(slot q), averaged over the batch.

    Equivalent to the mean per-slot CE; the lambda scaling is applied by the
    caller. target_onehot is (B, num_qubits, 4) one-hot -> argmax to class idx.

    ``qubit_idx`` optionally selects a subset of qubit slots (data qubits only);
    the target always arrives with all num_qubits slots. ``weight`` is an
    optional per-class (I,X,Y,Z) weight vector: with the targets ~96% identity,
    unweighted CE is minimised by predicting "I" everywhere, so a weight vector
    is what makes the rare classes worth learning. Both default to None, which
    reproduces the original unweighted, all-slots loss exactly.
    """
    B = aux_logits.size(0)
    target_idx = target_onehot.view(B, num_qubits, NUM_PAULI).argmax(dim=-1)  # (B,Nq)
    if qubit_idx is not None:
        target_idx = target_idx.index_select(1, qubit_idx)
    assert aux_logits.size(1) == target_idx.size(1), (
        f"aux head has {aux_logits.size(1)} slots but the target has "
        f"{target_idx.size(1)}; aux_qubits and the target subset disagree.")
    # reduction='mean' over B*num_slots == (1/B) * (1/num_slots) * sum_b sum_q CE
    return F.cross_entropy(aux_logits.reshape(-1, NUM_PAULI),
                           target_idx.reshape(-1), weight=weight)


def compute_loss(model, data, bce: nn.BCEWithLogitsLoss,
                 lambda_aux: float,
                 aux_class_weight: Optional[torch.Tensor] = None) -> torch.Tensor:
    y = data.y.view(-1).float()
    flip_logit, aux_logits = model(data)
    loss = bce(flip_logit, y)
    if model.has_aux and lambda_aux > 0:
        target = getattr(data, model.aux_key)
        loss = loss + lambda_aux * _aux_loss(
            aux_logits, target, model.num_qubits,
            weight=aux_class_weight,
            qubit_idx=getattr(model, "aux_index", None))
    return loss


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def _binary_counts(pred: torch.Tensor, y: torch.Tensor) -> Tuple[int, int, int, int]:
    pred = pred.bool(); y = y.bool()
    tp = int((pred & y).sum()); fp = int((pred & ~y).sum())
    fn = int((~pred & y).sum()); tn = int((~pred & ~y).sum())
    return tp, fp, fn, tn


@torch.no_grad()
def evaluate(model, loader, model_type: str) -> Dict[str, float]:
    """Returns logical_error_rate, recall, precision. Aux head is ignored:
    all model types decode from the syndrome graph alone."""
    model.eval()
    device = next(model.parameters()).device
    tp = fp = fn = tn = 0
    wrong = total = 0
    for data in loader:
        data = data.to(device)
        flip_logit, _ = model(data)
        prob = torch.sigmoid(flip_logit)
        pred = (prob > 0.5).long()
        y = data.y.view(-1).long()
        a, b, c, d = _binary_counts(pred, y)
        tp += a; fp += b; fn += c; tn += d
        wrong += int((pred != y).sum()); total += y.numel()
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    logical_error_rate = wrong / total if total else 0.0
    return {"logical_error_rate": logical_error_rate,
            "recall": recall, "precision": precision}


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
def train_model(model, train_loader, val_loader, config: Dict):
    """Adam, early stopping on val loss. Defaults: lr 1e-3 constant, no gradient
    clipping, patience 10 (the original training).

    config: epochs, lambda_aux, pos_weight (None -> 1.0), model_type, and
    optionally aux_class_weight (a length-4 per-Pauli weight vector for the aux
    cross-entropy; None -> unweighted, the original behaviour).
    Optional optimisation keys:
      * lr (1e-3), patience (10)
      * lr_schedule: "constant" (default) or "cosine", which decays from lr to
        lr_min (default 1e-5) over `epochs`, stepped once per epoch. Cosine and
        not a val-loss plateau scheduler: the aux arms' val loss includes
        lambda * aux, so a plateau scheduler would behave differently per lambda.
      * grad_clip: clip the global gradient norm to this value before each
        optimizer step (None, the default: no clipping).
    history["lr"] records the lr used in each epoch. With grad_clip, history also
    records per-epoch grad_norm_mean / grad_norm_max (before clipping) and
    clipped_frac (fraction of steps whose norm exceeded grad_clip).
    Returns (history, best_state_dict).

    Optional checkpointing (both absent by default, which is the original loop):
      * config["on_epoch_end"](state): called after every epoch with the full
        training state (see _training_state). It reads state only: no RNG is
        consumed, so a run with it is identical to one without.
      * config["resume_state"]: such a state, to continue from the epoch after
        it. Model, optimizer, lr scheduler, best-so-far weights, patience
        counter, history and the torch / CUDA / numpy RNG states are restored, so
        on CPU a resumed run reproduces the uninterrupted one exactly.

    NOTE: pos_weight defaults to 1.0 (plain BCE). The logical error rate weighs
    false positives and false negatives EQUALLY (it is a 0-1 loss), so the
    Bayes-optimal rule is to estimate P(flip|syndrome) and threshold at 0.5 --
    which plain BCE learns. A class-balancing pos_weight (~neg/pos) instead
    optimizes a recall-weighted objective and makes the model over-predict
    flips, inflating LER (empirically above the trivial baseline at d=3).
    """
    device = next(model.parameters()).device
    epochs = config["epochs"]
    lambda_aux = config.get("lambda_aux", 0.0)
    patience = config.get("patience", 10)

    pos_weight = config.get("pos_weight")
    if pos_weight is None:
        pos_weight = 1.0
    bce = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(float(pos_weight), device=device))
    print(f"  [{config['model_type']:>3}] pos_weight in use = {float(pos_weight)}  "
          f"| balanced sampler = {config.get('balanced_sampler', True)}")

    aux_class_weight = config.get("aux_class_weight")
    if aux_class_weight is not None:
        aux_class_weight = torch.as_tensor(aux_class_weight, dtype=torch.float32,
                                           device=device)
        print(f"  [{config['model_type']:>3}] aux class weights (I,X,Y,Z) = "
              f"{[round(float(v), 3) for v in aux_class_weight]}"
              f" | aux slots = {getattr(model, 'aux_slots', 'n/a')}")

    opt = torch.optim.Adam(model.parameters(), lr=config.get("lr", 1e-3))
    lr_schedule = config.get("lr_schedule", "constant")
    if lr_schedule == "cosine":
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=epochs, eta_min=config.get("lr_min", 1e-5))
    elif lr_schedule == "constant":
        sched = None       # no scheduler object at all: the original optimizer
    else:
        raise ValueError(f"unknown lr_schedule {lr_schedule!r}")
    grad_clip = config.get("grad_clip")

    # best_epoch: 1-based epoch whose weights best_state holds (0 = the initial
    # weights, if no epoch ever improved on inf). Recorded only, never used.
    history = {"train_loss": [], "val_loss": [], "val_recall": [],
               "val_precision": [], "val_logical_error_rate": [], "best_epoch": 0,
               "lr": []}
    if grad_clip is not None:
        history.update(grad_norm_mean=[], grad_norm_max=[], clipped_frac=[])
    best_val = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    epochs_no_improve = 0

    on_epoch_end = config.get("on_epoch_end")
    start_epoch = 0
    resume = config.get("resume_state")
    if resume is not None:
        model.load_state_dict(resume["model_state"])
        opt.load_state_dict(resume["opt_state"])
        if sched is not None:
            sched.load_state_dict(resume["sched_state"])
        history = resume["history"]
        best_val = resume["best_val"]
        best_state = resume["best_state"]
        epochs_no_improve = resume["epochs_no_improve"]
        start_epoch = resume["epoch"]
        _set_rng_state(resume["rng"])
        print(f"  [{config['model_type']:>3}] resumed after epoch {start_epoch}")
        if resume["stopped"]:
            return history, best_state

    for epoch in range(start_epoch, epochs):
        # ---- train ----
        if hasattr(train_loader, "set_fresh_epoch"):
            # fresh_data.FreshTrainSource (--fresh-train): new shots each epoch, chosen
            # by the 1-based epoch, so a resumed run continues the same schedule.
            # Plain DataLoaders have no such method and are untouched.
            train_loader.set_fresh_epoch(epoch + 1)
        model.train()
        epoch_lr = opt.param_groups[0]["lr"]
        running = 0.0; nb = 0
        norms = []          # pre-clip global grad norms (only with grad_clip)
        for data in train_loader:
            data = data.to(device)
            opt.zero_grad()
            loss = compute_loss(model, data, bce, lambda_aux, aux_class_weight)
            loss.backward()
            if grad_clip is not None:
                norms.append(float(torch.nn.utils.clip_grad_norm_(
                    model.parameters(), grad_clip)))
            opt.step()
            running += loss.item(); nb += 1
        train_loss = running / max(nb, 1)
        if sched is not None:
            sched.step()    # sets the lr for the next epoch

        # ---- validation loss (same objective) ----
        model.eval()
        vrun = 0.0; vnb = 0
        with torch.no_grad():
            for data in val_loader:
                data = data.to(device)
                vrun += compute_loss(model, data, bce, lambda_aux,
                                     aux_class_weight).item(); vnb += 1
        val_loss = vrun / max(vnb, 1)

        m = evaluate(model, val_loader, config["model_type"])
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_recall"].append(m["recall"])
        history["val_precision"].append(m["precision"])
        history["val_logical_error_rate"].append(m["logical_error_rate"])
        history["lr"].append(epoch_lr)
        extra = ""          # empty with the defaults: the original log line
        if sched is not None:
            extra += f"  lr={epoch_lr:.2e}"
        if grad_clip is not None:
            n = np.asarray(norms)
            history["grad_norm_mean"].append(float(n.mean()))
            history["grad_norm_max"].append(float(n.max()))
            history["clipped_frac"].append(float((n > grad_clip).mean()))
            extra += (f"  grad_norm mean={n.mean():.3g} max={n.max():.3g} "
                      f"clipped={(n > grad_clip).mean():.2f}")

        print(f"  [{config['model_type']:>3}] epoch {epoch + 1:>3}/{epochs}  "
              f"train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  "
              f"val_recall={m['recall']:.3f}  val_prec={m['precision']:.3f}{extra}")

        # ---- early stopping on val loss ----
        stop = False
        if val_loss < best_val - 1e-5:
            best_val = val_loss
            best_state = copy.deepcopy(model.state_dict())
            history["best_epoch"] = epoch + 1
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"  [{config['model_type']:>3}] early stop at epoch "
                      f"{epoch + 1} (no val-loss improvement for {patience}).")
                stop = True

        if on_epoch_end is not None:
            on_epoch_end(_training_state(epoch + 1, model, opt, sched, history,
                                         best_val, best_state, epochs_no_improve,
                                         stop))
        if stop:
            break

    return history, best_state


def _training_state(epoch, model, opt, sched, history, best_val, best_state,
                    epochs_no_improve, stopped):
    """Everything train_model needs to continue after `epoch` (1-based)."""
    return {"epoch": epoch, "model_state": model.state_dict(),
            "opt_state": opt.state_dict(),
            "sched_state": sched.state_dict() if sched is not None else None,
            "history": history,
            "best_val": best_val, "best_state": best_state,
            "epochs_no_improve": epochs_no_improve, "stopped": stopped,
            "rng": _get_rng_state()}


def _get_rng_state():
    """torch CPU, CUDA (if present) and numpy RNG states. Reading them consumes
    nothing. The CPU state drives loader shuffling (and dropout on CPU)."""
    return {"torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            "numpy": np.random.get_state()}


def _set_rng_state(rng):
    torch.set_rng_state(rng["torch"])
    if rng["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(rng["cuda"])
    np.random.set_state(rng["numpy"])


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def build_loaders(d: int, p: float, num_shots: int, seed: int,
                  batch_size: int = 256, val_frac: float = 0.2,
                  balanced_sampler: bool = True):
    """Build a fresh dataset for one seed and split into train/val loaders.

    With balanced_sampler=True (default), the TRAIN loader draws samples with a
    WeightedRandomSampler so each batch is ~50/50 flip/no-flip, the standard
    remedy for class imbalance (here ~16% positive at d=5, p=0.003). The loss
    keeps pos_weight=1.0 -- the rebalancing happens in the data, not the loss,
    so we don't double-count the minority class. The VAL loader is left at the
    natural class prior so val loss / metrics reflect the true distribution.

    Returns (train_loader, val_loader, num_qubits).
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    circ = build_circuit(d, p)
    tables, sampler = build_fault_tables(circ)        # reference == SpiderTrace here
    tuples = list(sample_tuples(circ, tables, sampler, num_shots, seed=seed))
    data_list = to_pyg_list(tuples)

    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(data_list), generator=g).tolist()
    data_list = [data_list[i] for i in perm]
    n_val = max(1, int(len(data_list) * val_frac))
    val_list, train_list = data_list[:n_val], data_list[n_val:]

    if balanced_sampler:
        labels = np.array([int(dp.y.item()) for dp in train_list])
        class_count = np.bincount(labels, minlength=2)          # [n_neg, n_pos]
        # per-sample weight = inverse class frequency -> ~uniform class draw
        class_weight = 1.0 / np.maximum(class_count, 1)
        sample_weights = torch.as_tensor(class_weight[labels], dtype=torch.double)
        wrs_gen = torch.Generator().manual_seed(seed)
        sampler_obj = WeightedRandomSampler(
            weights=sample_weights, num_samples=len(train_list),
            replacement=True, generator=wrs_gen)
        train_loader = DataLoader(train_list, batch_size=batch_size,
                                  sampler=sampler_obj)
    else:
        train_loader = DataLoader(train_list, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_list, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader, tables.num_qubits


# --------------------------------------------------------------------------- #
# Experiment driver
# --------------------------------------------------------------------------- #
def _train_one(model_type: str, num_qubits: int, train_loader, val_loader,
               epochs: int, lambda_aux: float, pos_weight: Optional[float],
               device) -> Dict:
    model = MODEL_REGISTRY[model_type](num_qubits).to(device)
    config = {"epochs": epochs, "lambda_aux": lambda_aux,
              "pos_weight": pos_weight, "model_type": model_type}
    history, best_state = train_model(model, train_loader, val_loader, config)
    model.load_state_dict(best_state)
    metrics = evaluate(model, val_loader, model_type)
    best_val_loss = min(history["val_loss"]) if history["val_loss"] else float("inf")
    return {"metrics": metrics, "best_val_loss": best_val_loss,
            "lambda_aux": lambda_aux, "history": history}


def run_experiment(d: int, p: float, num_shots: int, seeds: List[int],
                   lambda_values: List[float], epochs: int = 100,
                   pos_weight: Optional[float] = None,
                   out_dir: str = "results") -> Dict:
    """Train GNN-A, GNN-Raw, GNN-ZX for each seed. GNN-ZX sweeps lambda and the
    best (by val loss) is kept. Saves mean+/-std and per-seed raw results."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    per_seed = {"A": [], "Raw": [], "ZX": []}
    raw_records = []

    for seed in seeds:
        print(f"\n=== seed {seed} (d={d}, p={p}, shots={num_shots}) ===")
        train_loader, val_loader, num_qubits = build_loaders(d, p, num_shots, seed)

        # GNN-A (no aux)
        res_a = _train_one("A", num_qubits, train_loader, val_loader,
                           epochs, 0.0, pos_weight, device)
        # GNN-Raw (single lambda; use the first of the sweep as its weight)
        lam_raw = lambda_values[0]
        res_raw = _train_one("Raw", num_qubits, train_loader, val_loader,
                             epochs, lam_raw, pos_weight, device)
        # GNN-ZX (sweep lambda, pick best by val loss)
        zx_runs = []
        for lam in lambda_values:
            print(f"  -- GNN-ZX lambda={lam} --")
            zx_runs.append(_train_one("ZX", num_qubits, train_loader, val_loader,
                                      epochs, lam, pos_weight, device))
        res_zx = min(zx_runs, key=lambda r: r["best_val_loss"])
        print(f"  GNN-ZX best lambda={res_zx['lambda_aux']} "
              f"(val_loss={res_zx['best_val_loss']:.4f})")

        for key, res in (("A", res_a), ("Raw", res_raw), ("ZX", res_zx)):
            per_seed[key].append(res["metrics"])
        raw_records.append({
            "seed": seed,
            "A": {"metrics": res_a["metrics"], "lambda_aux": 0.0},
            "Raw": {"metrics": res_raw["metrics"], "lambda_aux": lam_raw},
            "ZX": {"metrics": res_zx["metrics"], "lambda_aux": res_zx["lambda_aux"],
                   "lambda_sweep": {str(r["lambda_aux"]): r["best_val_loss"]
                                    for r in zx_runs}},
        })

    # aggregate
    def agg(metric_list, field):
        vals = [m[field] for m in metric_list]
        mean = statistics.fmean(vals)
        std = statistics.stdev(vals) if len(vals) > 1 else 0.0
        return {"mean": mean, "std": std, "values": vals}

    summary = {}
    for key in ("A", "Raw", "ZX"):
        summary[key] = {f: agg(per_seed[key], f)
                        for f in ("logical_error_rate", "recall", "precision")}

    config = {"d": d, "p": p, "num_shots": num_shots, "seeds": seeds,
              "lambda_values": lambda_values, "epochs": epochs}
    results = {
        "config": config,
        "summary": summary,
        "per_seed": raw_records,
    }

    Path(out_dir).mkdir(parents=True, exist_ok=True)
    # Per-seed results in their own files so concurrent runs don't clobber.
    for record in raw_records:
        seed_path = Path(out_dir) / f"gnn_d{d}_p{p}_seed{record['seed']}.json"
        with open(seed_path, "w") as f:
            json.dump({"config": config, "seed": record["seed"],
                       "results": record}, f, indent=2)
        print(f"\nSaved per-seed results to {seed_path}")
    summary_path = Path(out_dir) / f"gnn_d{d}_p{p}_summary.json"
    with open(summary_path, "w") as f:
        json.dump({"config": config, "summary": summary}, f, indent=2)
    print(f"Saved summary to {summary_path}")
    return results


# --------------------------------------------------------------------------- #
# Paired McNemar analysis: GNN-ZX vs GNN-Raw
# --------------------------------------------------------------------------- #
@torch.no_grad()
def _per_shot_correct(model, loader) -> np.ndarray:
    """Boolean array (one entry per shot, in loader order) of (pred == label).
    loader must be shuffle=False so two models align shot-for-shot."""
    model.eval()
    device = next(model.parameters()).device
    out = []
    for data in loader:
        data = data.to(device)
        flip_logit, _ = model(data)
        pred = (torch.sigmoid(flip_logit) > 0.5).long()
        y = data.y.view(-1).long()
        out.append((pred == y).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0, dtype=bool)


def _train_to_best(model_type: str, num_qubits: int, train_loader, val_loader,
                   epochs: int, lambda_aux: float, device):
    """Train one model and load its best-by-val-loss checkpoint. Returns
    (model, best_val_loss)."""
    model = MODEL_REGISTRY[model_type](num_qubits).to(device)
    config = {"epochs": epochs, "lambda_aux": lambda_aux,
              "pos_weight": None, "model_type": model_type}
    history, best_state = train_model(model, train_loader, val_loader, config)
    model.load_state_dict(best_state)
    best_val = min(history["val_loss"]) if history["val_loss"] else float("inf")
    return model, best_val


def mcnemar_test(b: int, c: int) -> Dict[str, float]:
    """McNemar's test on discordant counts b, c (b + c discordant pairs).

    Returns the continuity-corrected chi-square statistic with its p-value
    (chi-square, df=1) and the exact two-sided binomial p-value (preferred when
    b + c is small). b and c are the two discordant cells.
    """
    n = b + c
    if n == 0:
        return {"b": b, "c": c, "n_discordant": 0,
                "chi2_cc": 0.0, "p_chi2_cc": 1.0, "p_exact": 1.0}
    # Edwards continuity-corrected chi-square, df = 1.
    chi2 = (abs(b - c) - 1.0) ** 2 / n
    p_chi2 = math.erfc(math.sqrt(chi2 / 2.0))            # survival fn of chi2_1
    # Exact two-sided binomial (n trials, prob 0.5).
    k = min(b, c)
    cdf = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    p_exact = min(1.0, 2.0 * cdf)
    return {"b": b, "c": c, "n_discordant": n,
            "chi2_cc": chi2, "p_chi2_cc": p_chi2, "p_exact": p_exact}


def run_mcnemar_zx_vs_raw(d: int, p: float, num_shots: int, seeds: List[int],
                          lambda_values: List[float], epochs: int = 100,
                          out_dir: str = "results") -> Dict:
    """Paired McNemar comparison of GNN-ZX vs GNN-Raw.

    For each seed: build ONE dataset, train GNN-Raw (lambda=lambda_values[0]) and
    GNN-ZX (best lambda by val loss, as in run_experiment), then score BOTH on
    the identical natural-distribution val shots. Discordant pairs (exactly one
    model correct) are pooled across all seeds and fed to McNemar's test.

    Cell convention: b = Raw correct & ZX wrong; c = ZX correct & Raw wrong.
    c > b favors ZX.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    b_total = c_total = both = neither = 0
    per_seed = []

    for seed in seeds:
        print(f"\n=== McNemar seed {seed} (d={d}, p={p}, shots={num_shots}) ===")
        train_loader, val_loader, num_qubits = build_loaders(d, p, num_shots, seed)

        print("  -- training GNN-Raw --")
        raw_model, _ = _train_to_best("Raw", num_qubits, train_loader, val_loader,
                                      epochs, lambda_values[0], device)
        zx_best_model, zx_best_val, zx_best_lam = None, float("inf"), None
        for lam in lambda_values:
            print(f"  -- training GNN-ZX lambda={lam} --")
            m, v = _train_to_best("ZX", num_qubits, train_loader, val_loader,
                                  epochs, lam, device)
            if v < zx_best_val:
                zx_best_val, zx_best_model, zx_best_lam = v, m, lam

        raw_ok = _per_shot_correct(raw_model, val_loader)
        zx_ok = _per_shot_correct(zx_best_model, val_loader)
        assert raw_ok.shape == zx_ok.shape, "paired shots misaligned"

        b = int(np.sum(raw_ok & ~zx_ok))      # Raw correct, ZX wrong
        c = int(np.sum(~raw_ok & zx_ok))      # ZX correct, Raw wrong
        bb = int(np.sum(raw_ok & zx_ok))
        nn_ = int(np.sum(~raw_ok & ~zx_ok))
        b_total += b; c_total += c; both += bb; neither += nn_
        print(f"  seed {seed}: n={raw_ok.size}  both_correct={bb}  neither={nn_}  "
              f"Raw-only(b)={b}  ZX-only(c)={c}  zx_lambda={zx_best_lam}")
        per_seed.append({"seed": seed, "n": int(raw_ok.size), "both_correct": bb,
                         "neither_correct": nn_, "b_raw_only": b, "c_zx_only": c,
                         "zx_lambda": zx_best_lam})

    stats = mcnemar_test(b_total, c_total)
    favored = "ZX" if c_total > b_total else ("Raw" if b_total > c_total else "tie")
    print("\n=== McNemar (ZX vs Raw), pooled across seeds ===")
    print(f"  contingency: both_correct={both}  neither_correct={neither}  "
          f"Raw-only(b)={b_total}  ZX-only(c)={c_total}  discordant={stats['n_discordant']}")
    print(f"  chi2 (cont. corrected, df=1) = {stats['chi2_cc']:.4f}  "
          f"p = {stats['p_chi2_cc']:.4g}")
    print(f"  exact two-sided binomial p   = {stats['p_exact']:.4g}")
    print(f"  favored model: {favored}")

    results = {
        "config": {"d": d, "p": p, "num_shots": num_shots, "seeds": seeds,
                   "lambda_values": lambda_values, "epochs": epochs},
        "comparison": "ZX_vs_Raw",
        "cell_convention": "b = Raw correct & ZX wrong; c = ZX correct & Raw wrong",
        "pooled": {"both_correct": both, "neither_correct": neither, **stats,
                   "favored": favored},
        "per_seed": per_seed,
    }
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    out_path = Path(out_dir) / f"mcnemar_zx_vs_raw_d{d}_p{p}.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved McNemar results to {out_path}")
    return results


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _dry_run():
    # Budget chosen so the gate (recall>0.3 AND precision>0.3) is MEANINGFUL:
    # precision>0.3 exceeds the ~0.17 base rate, which requires the model to
    # actually learn discrimination. A 2-epoch/500-shot run (~4 grad steps) can
    # only reproduce the prior (precision ~= base rate), so it can't clear that
    # bar regardless of the fix -- it's a training-budget floor, not a bug.
    print("=== DRY RUN: 20 epochs, d=3, p=0.01, 2000 shots, 1 seed, lambda=0.1, "
          "balanced sampler ===")
    device = torch.device("cpu")
    d, p, shots, seed, lam, epochs = 3, 0.01, 2000, 0, 0.1, 20
    train_loader, val_loader, num_qubits = build_loaders(
        d, p, shots, seed, batch_size=128, balanced_sampler=True)
    print(f"num_qubits={num_qubits}  "
          f"train_batches={len(train_loader)}  val_batches={len(val_loader)}")

    # Report best-by-val-loss-checkpoint metrics (what run_experiment uses).
    final = {}
    finite = True
    epochs_ok = True
    for mt in ("A", "Raw", "ZX"):
        print(f"\n--- training GNN_{mt} ---")
        lam_mt = 0.0 if mt == "A" else lam
        res = _train_one(mt, num_qubits, train_loader, val_loader,
                         epochs, lam_mt, None, device)
        hist = res["history"]
        finite = finite and all(
            np.isfinite(hist[k]).all() for k in ("train_loss", "val_loss"))
        epochs_ok = epochs_ok and len(hist["val_loss"]) >= 1
        final[mt] = res["metrics"]

    print("\n=== DRY-RUN VAL METRICS (best checkpoint) ===")
    recall_ok = prec_ok = True
    for mt in ("A", "Raw", "ZX"):
        m = final[mt]
        print(f"GNN_{mt:>3}:  logical_error_rate={m['logical_error_rate']:.4f}  "
              f"recall={m['recall']:.4f}  precision={m['precision']:.4f}")
        if m["recall"] <= 0.3:
            recall_ok = False
        if m["precision"] <= 0.3:
            prec_ok = False
    print(f"\nrecall>0.3 (all 3): {recall_ok}  | precision>0.3 (all 3): {prec_ok}  "
          f"| no NaN losses: {finite}")
    print(f"PASS: {recall_ok and prec_ok and finite}")


def main():
    ap = argparse.ArgumentParser(description="GNN-A / GNN-Raw / GNN-ZX experiment")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--d", type=int, default=3)
    ap.add_argument("--p", type=float, default=0.01)
    ap.add_argument("--shots", type=int, default=20000)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--lambdas", type=float, nargs="+", default=[0.05, 0.1, 0.5, 1.0])
    ap.add_argument("--mcnemar", action="store_true",
                    help="paired McNemar test (GNN-ZX vs GNN-Raw) instead of the full experiment")
    ap.add_argument("--mp-layers", type=int, default=None,
                    help="override the number of message-passing layers (default NUM_MP_LAYERS=4)")
    args = ap.parse_args()

    if args.mp_layers is not None:
        global NUM_MP_LAYERS
        NUM_MP_LAYERS = args.mp_layers
        print(f"[config] NUM_MP_LAYERS = {NUM_MP_LAYERS}")

    if args.dry_run:
        _dry_run()
        return

    if args.mcnemar:
        run_mcnemar_zx_vs_raw(args.d, args.p, args.shots, args.seeds, args.lambdas,
                              epochs=args.epochs)
        return

    run_experiment(args.d, args.p, args.shots, args.seeds, args.lambdas,
                   epochs=args.epochs)


if __name__ == "__main__":
    main()

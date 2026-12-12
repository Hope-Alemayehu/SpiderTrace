"""Pauli webs: a circuit's fault structure from SpiderTrace's pushing rules.

A detector is a parity of Z-basis measurements. In ZX-calculus terms, its Pauli web
is what you get by drawing each of those measurements as a Z spider and pushing it
BACKWARD through the circuit with the Pauli pushing rules
(spidertrace.engine.apply_gate_rules; H, CX and CZ are their own inverses, so the
backward rule is the forward one). On every wire at every moment, the web is the
Pauli the detector is sensitive to. Going back past a reset clears the wire: nothing
before a reset can reach the detector. The logical observables get webs the same way.

A Pauli fault flips a detector exactly when it anticommutes with the detector's web
at the fault's moment. From the webs alone (no Stim propagation, no Stim DEM) this
module builds:
  * each fault's symptom (detectors and observables it flips);
  * the error model: faults with the same symptom merged, with Stim's probabilities;
  * the ZX links: the cross-sublattice detector pairs of that model, in the format
    of graph_variants.zx_link_pairs.
tests/test_pauli_webs.py checks all three against Stim at d=3 and d=5.

Positions follow qec_zx_dataset: a fault of the noise instruction at flat index i
acts right after instruction i (the noise follows the operation it models).
Supported: H, CX/CNOT, CZ, R, M, MR, DEPOLARIZE1, DEPOLARIZE2, X/Y/Z_ERROR and
annotations. Anything else raises ValueError.
"""
import itertools

from qec_zx_dataset import _flatten_with_paths
from spidertrace.circuit import Gate
from spidertrace.engine import apply_gate_rules

GATES = {"H": "H", "CX": "CNOT", "CNOT": "CNOT", "CZ": "CZ"}
RESETS = {"R", "MR"}
MEASURES = {"M", "MR"}
NOISE = {"DEPOLARIZE1", "DEPOLARIZE2", "X_ERROR", "Y_ERROR", "Z_ERROR"}
ANNOTATIONS = {"TICK", "DETECTOR", "OBSERVABLE_INCLUDE", "QUBIT_COORDS", "SHIFT_COORDS"}
_TIMES_Z = {None: "Z", "Z": None, "X": "Y", "Y": "X"}   # multiply a Pauli by Z
_PCHAR = {1: "X", 2: "Y", 3: "Z"}


def _measurement_membership(flat):
    """{measurement index: [web ids]}, {flat index: [(qubit, measurement index)]},
    and the number of detectors. Web ids: detector index (int) or 'L<k>'."""
    n_meas, n_det = 0, 0
    member, meas_at = {}, {}
    for i, inst in enumerate(flat):
        name = inst.name
        if name in MEASURES:
            if inst.gate_args_copy():
                raise ValueError(f"noisy measurement {inst} is not supported")
            meas_at[i] = []
            for t in inst.targets_copy():
                meas_at[i].append((t.qubit_value, n_meas))
                n_meas += 1
        elif name in ("DETECTOR", "OBSERVABLE_INCLUDE"):
            web = n_det if name == "DETECTOR" else f"L{int(inst.gate_args_copy()[0])}"
            for t in inst.targets_copy():
                member.setdefault(n_meas + t.value, []).append(web)   # rec[-k]
            n_det += name == "DETECTOR"
        elif name not in GATES and name not in RESETS and name not in NOISE \
                and name not in ANNOTATIONS:
            raise ValueError(f"unsupported instruction {name}")
    return member, meas_at, n_det


def detector_webs(circuit):
    """Push every detector and observable backward through the flattened circuit.

    Returns (webs, n_det, flat, index):
      webs   {flat index i of a noise instruction: {web id: {qubit: 'X'|'Y'|'Z'}}},
             the webs right after instruction i
      n_det  number of detectors
      flat, index  as qec_zx_dataset._flatten_with_paths
    """
    flat, index = _flatten_with_paths(circuit)
    member, meas_at, n_det = _measurement_membership(flat)
    cur = {d: {} for d in range(n_det)}
    for ids in member.values():
        for w in ids:
            cur.setdefault(w, {})
    webs = {}
    for i in range(len(flat) - 1, -1, -1):
        inst = flat[i]
        name = inst.name
        if name in NOISE:                      # noise is the identity for webs
            webs[i] = {w: dict(p) for w, p in cur.items()}
            continue
        qs = [t.qubit_value for t in inst.targets_copy()]
        if name in GATES:
            k = 1 if name == "H" else 2
            groups = [tuple(qs[j:j + k]) for j in range(0, len(qs), k)]
            for g in reversed(groups):         # backward: last target group first
                for w, p in cur.items():
                    if any(q in p for q in g):
                        cur[w] = apply_gate_rules(Gate(GATES[name], g), p)
        if name in RESETS:                     # MR is M then R: undo R first
            for p in cur.values():
                for q in qs:
                    p.pop(q, None)
        if name in MEASURES:
            for q, m in meas_at[i]:
                for w in member.get(m, []):
                    new = _TIMES_Z[cur[w].get(q)]
                    if new is None:
                        cur[w].pop(q, None)
                    else:
                        cur[w][q] = new
    return webs, n_det, flat, index


def fault_symptom(webs_at, qubits, paulis):
    """(detectors, observables) a Pauli fault flips, both sorted tuples.
    webs_at: the webs at the fault's moment (one entry of detector_webs' dict);
    paulis: 1=X, 2=Y, 3=Z, as qec_zx_dataset._fault_paulis."""
    dets, obs = [], []
    for w, p in webs_at.items():
        flips = sum(1 for q, pl in zip(qubits, paulis)
                    if q in p and p[q] != _PCHAR[pl]) % 2
        if flips:
            (obs if isinstance(w, str) else dets).append(w)
    return tuple(sorted(dets)), tuple(sorted(int(o[1:]) for o in obs))


def enumerate_faults(flat):
    """Every Pauli fault of every noise instruction: (flat index, qubits, paulis, p).
    Depolarizing channels are split into independent components with Stim's
    conversion, so merged probabilities match Stim's DEM."""
    for i, inst in enumerate(flat):
        if inst.name not in NOISE:
            continue
        p = inst.gate_args_copy()[0]
        qs = [t.qubit_value for t in inst.targets_copy()]
        if inst.name == "DEPOLARIZE1":
            q_ind = 0.5 - 0.5 * (1 - 4 * p / 3) ** 0.5
            for q in qs:
                for pl in (1, 2, 3):
                    yield i, (q,), (pl,), q_ind
        elif inst.name == "DEPOLARIZE2":
            q_ind = 0.5 - 0.5 * (1 - 16 * p / 15) ** (1 / 8)
            for a, b in zip(qs[::2], qs[1::2]):
                for pa, pb in itertools.product((0, 1, 2, 3), repeat=2):
                    if pa or pb:
                        sel = [(q, x) for q, x in ((a, pa), (b, pb)) if x]
                        yield (i, tuple(q for q, _ in sel),
                               tuple(x for _, x in sel), q_ind)
        else:
            pl = {"X_ERROR": 1, "Y_ERROR": 2, "Z_ERROR": 3}[inst.name]
            for q in qs:
                yield i, (q,), (pl,), p


def error_model(circuit):
    """{(detectors, observables): p} from the webs: every fault's symptom, faults
    with the same symptom xor-combined, symptomless faults dropped. The same keys
    and probabilities as Stim's non-decomposed DEM."""
    webs, _, flat, _ = detector_webs(circuit)
    model = {}
    for pos, qs, ps, pr in enumerate_faults(flat):
        key = fault_symptom(webs[pos], qs, ps)
        if not key[0] and not key[1]:
            continue
        old = model.get(key, 0.0)
        model[key] = old + pr - 2 * old * pr
    return model


def link_pairs(model, sub):
    """{(a, b): (p_xor, obs_frac)} from an error_model, in the format and with the
    arithmetic of graph_variants.zx_link_pairs. sub: sublattice labels."""
    acc = {}
    for (dets, obs), p in model.items():
        o = len(obs) % 2
        for a in [u for u in dets if sub[u] == 1]:
            for b in [u for u in dets if sub[u] == 0]:
                r = acc.setdefault((min(a, b), max(a, b)), [0.0, 0.0, 0.0])
                r[0] = r[0] + p - 2 * r[0] * p
                r[1] += p
                r[2] += p * o
    return {k: (r[0], r[2] / r[1]) for k, r in acc.items()}

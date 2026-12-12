"""Pauli webs (pauli_webs.py): the fault structure from SpiderTrace's pushing rules.

  * Per fault, d=3: the detectors and observable a fault flips, read off the webs,
    equal Stim's explanation for every fault location of every DEM error.
  * Error model, d=3 and d=5: the same symptoms as Stim's non-decomposed DEM, with
    the same probabilities.
  * ZX links, d=3 and d=5: the same pairs, weights and L0 shares as
    graph_variants.zx_link_pairs (40 at d=3, 352 at d=5).
  * Worked example (DEM error 81, d=3): the webs of D13 and L0 at the end of tick
    layer 12, and the fault Y11 Y3 there flips D6, D12, D13 and L0.
  * Negative controls: with the gate rules or the reset rule switched off, the links
    no longer match, so the checks above can fail.
  * Unsupported instructions raise.

    pytest tests/test_pauli_webs.py
"""
import os
import sys

import pytest

pytest.importorskip("torch")       # graph_variants imports torch
stim = pytest.importorskip("stim")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import pauli_webs  # noqa: E402
from graph_variants import sublattice_labels, zx_link_pairs  # noqa: E402
from qec_zx_dataset import _fault_paulis, build_circuit, build_dem_graph  # noqa: E402

P = 0.003
REL = 1e-12


def _stim_dem(circ):
    dem = circ.detector_error_model(decompose_errors=False, flatten_loops=True)
    out = {}
    for inst in dem.flattened():
        if inst.type != "error":
            continue
        ts = inst.targets_copy()
        key = (tuple(sorted(t.val for t in ts if t.is_relative_detector_id())),
               tuple(sorted(t.val for t in ts if t.is_logical_observable_id())))
        out[key] = inst.args_copy()[0]
    return out


def _sub(circ):
    g = build_dem_graph(circ)
    return sublattice_labels(g.edge_index, g.edge_attr, circ.num_detectors)


@pytest.fixture(scope="module", params=[3, 5], ids=["d3", "d5"])
def circ(request):
    return build_circuit(request.param, P)


def test_every_fault_symptom_matches_stim_d3():
    c = build_circuit(3, P)
    webs, _, _, index = pauli_webs.detector_webs(c)
    expl = c.explain_detector_error_model_errors(reduce_to_one_representative_error=False)
    n = 0
    for e in expl:
        want = (tuple(sorted(t.dem_target.val for t in e.dem_error_terms
                             if t.dem_target.is_relative_detector_id())),
                tuple(sorted(t.dem_target.val for t in e.dem_error_terms
                             if t.dem_target.is_logical_observable_id())))
        for loc in e.circuit_error_locations:
            qs, ps = _fault_paulis(loc)
            pos = index[tuple((sf.instruction_offset, sf.iteration_index)
                              for sf in loc.stack_frames)]
            assert pauli_webs.fault_symptom(webs[pos], qs, ps) == want, (e, loc)
            n += 1
    assert len(expl) == 219 and n == 1166


def test_error_model_equals_stim_dem(circ):
    ours, theirs = pauli_webs.error_model(circ), _stim_dem(circ)
    assert set(ours) == set(theirs)
    for k, p in theirs.items():
        assert ours[k] == pytest.approx(p, rel=REL), k


def test_links_equal_zx_link_pairs(circ):
    sub = _sub(circ)
    ours = pauli_webs.link_pairs(pauli_webs.error_model(circ), sub)
    theirs = zx_link_pairs(circ, sub)
    assert set(ours) == set(theirs)
    assert len(ours) == {24: 40, 120: 352}[circ.num_detectors]
    for k, (p, frac) in theirs.items():
        assert ours[k][0] == pytest.approx(p, rel=REL), k
        assert ours[k][1] == pytest.approx(frac, abs=1e-12), k


def test_worked_example_dem_error_81_d3():
    c = build_circuit(3, P)
    webs, _, flat, _ = pauli_webs.detector_webs(c)
    ticks = [i for i, inst in enumerate(flat) if inst.name == "TICK"]
    pos = max(i for i in webs if ticks[11] < i < ticks[12])   # end of layer 12
    assert webs[pos][13] == {1: "Z", 3: "Z", 8: "Z", 9: "Z", 10: "Z"}
    assert webs[pos]["L0"] == {1: "Z", 3: "Z", 5: "Z"}
    assert pauli_webs.fault_symptom(webs[pos], (11, 3), (2, 2)) == ((6, 12, 13), (0,))


def test_gate_rules_off_breaks_links(monkeypatch):
    c = build_circuit(3, P)
    sub = _sub(c)
    monkeypatch.setattr(pauli_webs, "apply_gate_rules", lambda gate, errors: dict(errors))
    assert set(pauli_webs.link_pairs(pauli_webs.error_model(c), sub)) != set(zx_link_pairs(c, sub))


def test_reset_rule_off_breaks_links(monkeypatch):
    c = build_circuit(3, P)
    sub = _sub(c)
    # Resets still accepted, but they no longer clear the web.
    monkeypatch.setattr(pauli_webs, "RESETS", set())
    monkeypatch.setattr(pauli_webs, "ANNOTATIONS", pauli_webs.ANNOTATIONS | {"R", "MR"})
    assert set(pauli_webs.link_pairs(pauli_webs.error_model(c), sub)) != set(zx_link_pairs(c, sub))


@pytest.mark.parametrize("text", [
    "R 0\nS 0\nM 0\nDETECTOR rec[-1]",
    "R 0\nX_ERROR(0.1) 0\nM(0.01) 0\nDETECTOR rec[-1]",
])
def test_unsupported_instruction_raises(text):
    with pytest.raises(ValueError):
        pauli_webs.detector_webs(stim.Circuit(text))
